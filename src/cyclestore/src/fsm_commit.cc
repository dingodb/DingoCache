#include "cyclestore/fsm.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <set>
#include <utility>

namespace dfkv::cyclestore {
namespace {

std::uint64_t TtlMillis(TtlClass ttl) {
  switch (ttl) {
    case TtlClass::k5m: return 300000;
    case TtlClass::k1h: return 3600000;
    case TtlClass::kUnspecified: return 0;
  }
  return 0;
}

std::string CommitMapKey(const Bytes& bytes) {
  return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}
std::string CommitOperationKey(const FamilyKey& family, const std::string& operation) {
  return CommitMapKey(EncodeOperationRecordKey(OperationRecordKey{family, operation}));
}

bool AddRetention(std::int64_t time, std::uint64_t retention, std::int64_t* result) {
  if (time < 0 || retention > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
      time > std::numeric_limits<std::int64_t>::max() - static_cast<std::int64_t>(retention)) return false;
  *result = time + static_cast<std::int64_t>(retention);
  return true;
}

}  // namespace

CommitResult CycleStateMachine::ApplyCommit(CommitCommand command) {
  CommitResult result;
  if (recovery_required_) {
    result.result = FsmResult::kUnavailable;
    result.receipt.outcome = static_cast<std::uint32_t>(result.result);
    result.detail = last_error_;
    return result;
  }
  pending_index_writes_.clear();
  pending_index_erases_.clear();
  LookupToken token;
  std::string decode_error;
  if (!DecodeLookupToken(command.canonical_lookup_token, &token, &decode_error)) {
    result.result = FsmResult::kInvalidEvidence;
    result.detail = decode_error;
    result.receipt.outcome = static_cast<std::uint32_t>(result.result);
    result.receipt.apply_index = command.apply_index;
    return result;
  }
  const std::string operation_key = CommitOperationKey(token.family, token.operation_id);
  const auto existing_operation = operations_.find(operation_key);
  FamilyState* family = FindFamily(token.family);
  const std::uint64_t observed_generation = family == nullptr ? 0 : family->fence.current_root_generation;
  Digest path_digest{}, evidence_digest{};
  bool evidence_reused = false;
  const bool capability_only_request =
      command.evidence_capability.has_value() && command.path.pages.empty();
  if (capability_only_request &&
      existing_operation != operations_.end() &&
      existing_operation->second.record.has_final_receipt &&
      existing_operation->second.record.commit_input_semantic_v2 &&
      existing_operation->second.record.canonical_lookup_token_payload ==
          command.canonical_lookup_token) {
    const EvidenceCapabilityRecord& capability = *command.evidence_capability;
    const NodeRefRecord& tip = token.expected_tip;
    const Bytes capability_encoding = EncodeEvidenceCapability(capability);
    const bool operation_bound_capability = HasOperationCapabilityEncoding(
        existing_operation->second.record, capability_encoding);
    const bool matches_token =
        operation_bound_capability && capability.schema_version == 1 &&
        EncodeFamilyKey(capability.family) == EncodeFamilyKey(token.family) &&
        capability.data_epoch == token.data_epoch &&
        capability.family_incarnation == token.family_incarnation &&
        capability.root_generation == token.read_root_generation &&
        capability.root_locked_ttl == token.read_root_locked_ttl &&
        capability.validated_apply_index != 0 &&
        capability.validated_apply_index <= token.read_apply_index &&
        token.has_expected_tip && capability.expected_tip.node_id == tip.node_id &&
        capability.expected_tip.node_incarnation == tip.node_incarnation &&
        capability.expected_tip.page_hash == tip.page_hash &&
        capability.expected_tip.depth == tip.depth &&
        capability.page_count == tip.depth + 1 &&
        (tip.depth != 0 || tip.page_hash == token.family.family_root_hash) &&
        capability.canonical_path_digest == token.canonical_path_digest &&
        capability.complete_page_evidence_digest == token.complete_page_evidence_digest;
    // A retained capability with the exact token/path identity proves the
    // transport form. The FINAL comparison below decides replay versus a real
    // prefill conflict; mutable latest coverage must not turn that conflict
    // into a fallback or a replacement receipt.
    if (matches_token) {
      path_digest = capability.canonical_path_digest;
      evidence_digest = capability.complete_page_evidence_digest;
      evidence_reused = true;
    }
  }
  const bool operation_history_validated = evidence_reused;
  auto finish_final_replay = [&](const std::optional<Digest>& candidate) {
    FsmResult replay_result = static_cast<FsmResult>(existing_operation->second.record.final_receipt.outcome);
    CommitReceiptRecord replay_receipt = existing_operation->second.record.final_receipt;
    bool identical_input = candidate &&
        existing_operation->second.record.commit_input_digest == *candidate;
    if (!identical_input && !evidence_reused) {
      const auto legacy = ComputeCommitInputDigest(
          command.canonical_lookup_token, command.path, command.prefill_completed_at_ms);
      identical_input = legacy && existing_operation->second.record.commit_input_digest == *legacy;
    }
    CommitResult replay;
    if (!identical_input && evidence_reused &&
        !existing_operation->second.record.commit_input_semantic_v2) {
      // Legacy v1 records commit prefill only inside a hash of the complete
      // page vector. Without that vector we cannot prove identical replay;
      // require the caller's full evidence instead of a false terminal conflict.
      replay.result = FsmResult::kInvalidEvidence;
      replay.evidence_fallback_required = true;
      replay.detail = "legacy FINAL replay requires complete page evidence";
      return replay;
    }
    if (capability_only_request && !operation_history_validated && identical_input &&
        replay_result != FsmResult::kEvidenceConflict) {
      // Generic live coverage proves neither this operation's capability
      // history nor its token read watermark. Never let it authorize replay
      // of an existing FINAL receipt or echo an unbound capability.
      replay.result = FsmResult::kInvalidEvidence;
      replay.evidence_fallback_required = true;
      replay.detail = "FINAL replay requires operation-bound evidence capability";
      return replay;
    }
    if (!identical_input || replay_result == FsmResult::kEvidenceConflict) {
      replay_result = FsmResult::kOperationIdConflict;
      replay_receipt = CommitReceiptRecord{};
      replay_receipt.outcome = static_cast<std::uint32_t>(replay_result);
      replay_receipt.root_generation = observed_generation;
      replay_receipt.observed_current_generation = observed_generation;
      replay_receipt.apply_index = command.apply_index;
      replay_receipt.receipt_digest = ComputeReceiptDigest(replay_receipt);
    }
    JournalEntry entry;
    entry.apply_index = command.apply_index;
    entry.term = command.term;
    const StoreStatus status = Persist(std::move(entry));
    if (!status.ok()) {
      replay.result = FsmResult::kUnavailable;
      replay.receipt.outcome = static_cast<std::uint32_t>(replay.result);
      replay.detail = status.detail;
      return replay;
    }
    replay.receipt = replay_receipt;
    replay.result = replay_result;
    replay.receipt_replayed = replay_result != FsmResult::kOperationIdConflict;
    if (replay_result == FsmResult::kOperationIdConflict)
      replay.detail = "final receipt exists with different full commit input";
    else if (evidence_reused)
      replay.evidence_capability = command.evidence_capability;
    return replay;
  };
  const bool replay_full_final = existing_operation != operations_.end() &&
      existing_operation->second.record.has_final_receipt &&
      (!command.evidence_capability.has_value() || !command.path.pages.empty());
  if (replay_full_final) {
    // Complete-evidence retries retain the original idempotent conflict
    // semantics: token/path binding is compared before current live coverage.
    // Malformed or cross-generation full input cannot fabricate a replacement
    // receipt for a durable FINAL operation.
    const auto canonical = ComputeCanonicalPathDigest(command.path);
    const auto complete = ComputeCompletePageEvidenceDigest(command.path);
    std::optional<Digest> full_digest;
    if (canonical && complete) {
      path_digest = *canonical;
      evidence_digest = *complete;
      full_digest = ComputeCommitInputDigest(command.canonical_lookup_token,
          path_digest, evidence_digest, command.prefill_completed_at_ms);
    }
    return finish_final_replay(full_digest);
  }
  LookupResult evidence_failure;
  if (!evidence_reused &&
      !ResolveEvidence(token.family, command.evidence_capability, command.accepted_at_ms,
                       &command.path, &path_digest, &evidence_digest, &evidence_reused,
                       &evidence_failure)) {
    result.result = FsmResult::kInvalidEvidence;
    result.detail = evidence_failure.detail;
    result.evidence_fallback_required = evidence_failure.evidence_fallback_required;
    result.receipt.outcome = static_cast<std::uint32_t>(result.result);
    result.receipt.apply_index = command.apply_index;
    return result;
  }
  const std::optional<Digest> commit_digest = ComputeCommitInputDigest(
      command.canonical_lookup_token, path_digest, evidence_digest,
      command.prefill_completed_at_ms);
  if (existing_operation != operations_.end() && existing_operation->second.record.has_final_receipt)
    return finish_final_replay(commit_digest);
  if (!commit_digest) {
    result.result = FsmResult::kInvalidEvidence;
    result.detail = "commit input encoding failed";
    result.receipt.outcome = static_cast<std::uint32_t>(result.result);
    return result;
  }
  result.receipt.outcome = static_cast<std::uint32_t>(FsmResult::kUnavailable);
  result.receipt.observed_current_generation = observed_generation;
  result.receipt.root_generation = observed_generation;
  result.receipt.accepted_at_ms = command.accepted_at_ms < 0 ? 0 :
                                  static_cast<std::uint64_t>(command.accepted_at_ms);
  result.receipt.apply_index = command.apply_index;
  result.receipt.path_digest = token.canonical_path_digest;
  auto negative = [&](FsmResult code) {
    result.result = code;
    result.receipt.outcome = static_cast<std::uint32_t>(code);
    result.receipt.logical_commit_applied = false;
    result.receipt.billing_eligible_for_new_cycle = false;
    result.receipt.root_generation = family == nullptr ? token.read_root_generation
                                                       : family->fence.current_root_generation;
    result.receipt.observed_current_generation = observed_generation;
    result.receipt.receipt_digest = ComputeReceiptDigest(result.receipt);
    OperationRecord negative_record;
    if (existing_operation != operations_.end()) {
      negative_record = existing_operation->second.record;
    } else {
      const auto lookup_digest = ComputeLookupInputDigest(
          token.family, token.operation_id, path_digest, evidence_digest,
          token.requested_ttl);
      if (!lookup_digest) {
        result.result = FsmResult::kInvalidEvidence;
        result.receipt.outcome = static_cast<std::uint32_t>(result.result);
        result.detail = "stale-token operation evidence cannot be encoded";
        return;
      }
      negative_record.requested_ttl = token.requested_ttl;
      negative_record.canonical_lookup_token_payload = command.canonical_lookup_token;
      negative_record.lookup_input_digest = *lookup_digest;
      negative_record.token_expired = true;
      // token_apply_index remains zero: this is a receipt-only stale terminal,
      // not fabricated token issuance in the logical token set.
    }
    negative_record.state = OperationState::kFinal;
    negative_record.has_final_receipt = true;
    negative_record.commit_input_digest = *commit_digest;
    negative_record.commit_input_semantic_v2 = true;
    if (command.evidence_capability.has_value() && evidence_reused)
      negative_record.final_capability_encoding =
          EncodeEvidenceCapability(*command.evidence_capability);
    negative_record.final_receipt = result.receipt;
    negative_record.receipt_final_state_at_ms = command.accepted_at_ms;
    std::int64_t receipt_gc = 0;
    if (!AddRetention(command.accepted_at_ms, config_.retry_window_ms, &receipt_gc)) {
      result.result = FsmResult::kClockUnavailable;
      result.receipt.outcome = static_cast<std::uint32_t>(result.result);
      result.detail = "receipt retention overflow";
      return;
    }
    negative_record.receipt_gc_at_ms = receipt_gc;
    JournalEntry entry;
    entry.apply_index = command.apply_index;
    entry.term = command.term;
    entry.authoritative_time_ms = command.accepted_at_ms;
    FamilyFence negative_fence;
    if (family != nullptr) {
      negative_fence = family->fence;
    } else {
      // A receipt-only stale family still has an authoritative fence, not a
      // fabricated root cycle or graph. Recovery can bind its terminal record
      // without pretending the stale input created a lease or generation.
      negative_fence.data_epoch = meta_.data_epoch;
      negative_fence.family_incarnation = 1;
    }
    negative_fence.last_accepted_wall_time_ms = std::max(
        negative_fence.last_accepted_wall_time_ms, command.accepted_at_ms);
    negative_fence.receipt_barrier_highwater_ms = std::max(
        negative_fence.receipt_barrier_highwater_ms, receipt_gc);
    entry.mutations.push_back({RecordKind::kFamilyFence, EncodeFamilyFenceKey(token.family), false,
                               EncodeFamilyFence(negative_fence)});
    if (!AddFenceExpiry(token.family, &negative_fence, &entry.mutations, command.apply_index)) {
      result.result = FsmResult::kClockUnavailable;
      result.receipt.outcome = static_cast<std::uint32_t>(result.result);
      result.detail = "negative fence expiry highwater overflow";
      return;
    }
    entry.mutations.front().value = EncodeFamilyFence(negative_fence);
    ExpiryIndexKey operation_expiry;
    operation_expiry.gc_at_ms = receipt_gc;
    operation_expiry.type = ExpiryType::kOperation;
    operation_expiry.family = token.family;
    operation_expiry.object_key = EncodeOperationRecordKey(
        OperationRecordKey{token.family, token.operation_id});
    operation_expiry.incarnation = token.anchor.node_incarnation;
    AddIndexMutation(&entry.mutations, operation_expiry,
                     negative_record.final_receipt.root_generation,
                     negative_fence.data_epoch, command.apply_index);
    entry.mutations.push_back({RecordKind::kOperation,
                               EncodeOperationRecordKey(OperationRecordKey{token.family, token.operation_id}),
                               false, EncodeOperationRecord(negative_record)});
    const StoreStatus status = Persist(std::move(entry));
    if (!status.ok()) {
      result.result = FsmResult::kUnavailable;
      result.receipt.outcome = static_cast<std::uint32_t>(result.result);
      result.detail = status.detail;
      return;
    }
    if (family == nullptr) family = &RequireFamily(token.family)->second;
    family->fence = negative_fence;
    if (existing_operation == operations_.end()) {
      operations_[operation_key] = OperationStateValue{token.family, negative_record, token};
      ++operation_counts_by_family_[CommitMapKey(EncodeFamilyKey(token.family))];
    } else {
      existing_operation->second.record = negative_record;
    }
  };

  if (!clock_healthy_ || command.accepted_at_ms < 0 || command.accepted_at_ms < meta_.last_accepted_wall_time_ms) {
    result.result = FsmResult::kClockUnavailable;
    result.receipt.outcome = static_cast<std::uint32_t>(result.result);
    result.receipt.accepted_at_ms = 0;
    result.detail = "authoritative commit time regression";
    return result;
  }
  if (command.accepted_at_ms < 0 ||
      static_cast<std::uint64_t>(command.accepted_at_ms) < command.prefill_completed_at_ms) {
    // This invalid physical-completion time is still a deterministic FINAL on
    // this family's authoritative operation stream; only clock/transport errors
    // can bypass persisted receipt semantics.
    negative(FsmResult::kInvalidEvidence);
    return result;
  }
  if (existing_operation == operations_.end() || family == nullptr ||
      existing_operation->second.record.canonical_lookup_token_payload != command.canonical_lookup_token) {
    negative(FsmResult::kStaleLookupToken);
    return result;
  }
  const auto key_lookup_input = ComputeLookupInputDigest(
      token.family, token.operation_id, path_digest, evidence_digest,
      existing_operation->second.record.requested_ttl);
  bool same_lookup_input = key_lookup_input &&
      existing_operation->second.record.lookup_input_digest == *key_lookup_input;
  if (!same_lookup_input && !evidence_reused) {
    const auto legacy = ComputeLookupInputDigest(token.family, token.operation_id, command.path,
                                                  existing_operation->second.record.requested_ttl);
    same_lookup_input = legacy && existing_operation->second.record.lookup_input_digest == *legacy;
  }
  if (!same_lookup_input && evidence_reused &&
      path_digest == token.canonical_path_digest &&
      evidence_digest == token.complete_page_evidence_digest)
    same_lookup_input = true;
  if (!same_lookup_input) {
    negative(FsmResult::kEvidenceConflict);
    return result;
  }
  if (path_digest != token.canonical_path_digest || evidence_digest != token.complete_page_evidence_digest) {
    negative(FsmResult::kEvidenceConflict);
    return result;
  }
  if (command.prefill_completed_at_ms > token.prefill_not_after_ms ||
      static_cast<std::uint64_t>(command.accepted_at_ms) > token.commit_not_after_ms) {
    negative(FsmResult::kExpired);
    return result;
  }
  if (token.data_epoch != meta_.data_epoch || token.family_incarnation != family->fence.family_incarnation ||
      family->fence.data_epoch != token.data_epoch) {
    negative(FsmResult::kStaleLookupToken);
    return result;
  }

  const NodeState* anchor = FindNode(*family, token.anchor.node_id);
  const NodeRefRecord expected_root = RootRef(token.family, family->fence);
  const bool virtual_root = token.anchor.node_id == expected_root.node_id &&
                            token.anchor.node_incarnation == expected_root.node_incarnation &&
                            family->live_nodes.empty() && family->fence.current_root_generation == 0;
  if (!virtual_root && (anchor == nullptr || anchor->incarnation != token.anchor.node_incarnation ||
                        anchor->depth != token.anchor.depth)) {
    negative(FsmResult::kStaleLookupToken);
    return result;
  }
  if (token.has_expected_tip) {
    const NodeState* tip = FindNode(*family, token.expected_tip.node_id);
    if (tip == nullptr || tip->incarnation != token.expected_tip.node_incarnation) {
      negative(FsmResult::kStaleLookupToken);
      return result;
    }
  }

  std::uint64_t next_generation = family->fence.current_root_generation;
  TtlClass locked_ttl = family->fence.current_root_locked_ttl;
  FsmResult positive = FsmResult::kPathCoverageCreated;
  if (token.intent == LookupIntent::kCreateNextRoot) {
    if (family->fence.current_root_generation != token.read_root_generation ||
        family->fence.root_expire_at_highwater_ms > command.accepted_at_ms ||
        family->fence.current_root_generation == std::numeric_limits<std::uint64_t>::max()) {
      negative(FsmResult::kConflict);
      return result;
    }
    next_generation += 1;
    locked_ttl = existing_operation->second.record.requested_ttl;
    positive = FsmResult::kRootCycleCreated;
  } else if (token.intent == LookupIntent::kRenewOrExtend) {
    if (family->fence.current_root_generation != token.read_root_generation) {
      negative(FsmResult::kConflict);
      return result;
    }
    if (token.alive_depth == static_cast<std::int32_t>(command.path.pages.size()) - 1)
      positive = FsmResult::kRenewed;
  } else {
    negative(FsmResult::kStaleLookupToken);
    return result;
  }
  const std::uint64_t ttl_ms = TtlMillis(locked_ttl);
  std::int64_t lease_expire = 0;
  if (ttl_ms == 0 || !AddRetention(command.accepted_at_ms, ttl_ms, &lease_expire)) {
    negative(FsmResult::kConflict);
    return result;
  }

  struct PendingNode {
    NodeState state;
    NodeRecord record;
    NodeUniqueIndex unique;
    bool is_new = false;
  };
  std::map<Id128, PendingNode> traversed;
  std::set<Id128> dirty_nodes;
  std::vector<Id128> new_nodes;
  NodeState* current = nullptr;
  const Digest zero_path{};
  for (std::size_t depth = 0; depth < command.path.pages.size(); ++depth) {
    const auto& page = command.path.pages[depth];
    auto live = family->live_nodes.find(page.page_hash);
    const bool exists = live != family->live_nodes.end();
    if (exists) {
      if ((current != nullptr && live->second.parent_id != current->id) || live->second.depth != depth) {
        negative(FsmResult::kEvidenceConflict);
        return result;
      }
      auto inserted = traversed.emplace(live->second.id, PendingNode{live->second, {}, {}, false});
      current = &inserted.first->second.state;
      continue;
    }
    if (depth == 0 && !family->live_nodes.empty()) {
      negative(FsmResult::kStaleLookupToken);
      return result;
    }
    if (depth != 0 && current == nullptr) {
      negative(FsmResult::kEvidenceConflict);
      return result;
    }
    if (meta_.next_command_ordinal + new_nodes.size() > std::numeric_limits<std::uint32_t>::max()) {
      result.result = FsmResult::kUnavailable;
      result.receipt.outcome = static_cast<std::uint32_t>(result.result);
      result.detail = "node birth ordinal exhausted";
      return result;
    }
    const BirthIdentity birth = depth == 0
        ? BirthIdentity{family->fence.data_epoch, family->fence.family_incarnation, 0, 0}
        : BirthIdentity{family->fence.data_epoch, family->fence.family_incarnation,
                        command.apply_index,
                        static_cast<std::uint32_t>(meta_.next_command_ordinal + new_nodes.size())};
    const auto id = DeriveNodeId(token.family, birth, page.page_hash);
    const auto incarnation = DeriveNodeIncarnation(token.family, birth, page.page_hash);
    if (!id || !incarnation || family->hash_by_id.count(*id) != 0) {
      result.result = FsmResult::kUnavailable;
      result.receipt.outcome = static_cast<std::uint32_t>(result.result);
      result.detail = "deterministic node identity collision";
      return result;
    }
    PendingNode pending;
    pending.is_new = true;
    pending.record.family_id = ComputeFamilyId(token.family).value();
    pending.unique.family_id = pending.record.family_id;
    pending.state.id = *id;
    pending.state.incarnation = *incarnation;
    pending.state.page_hash = page.page_hash;
    pending.state.parent_id = current == nullptr ? Id128{} : current->id;
    pending.state.depth = static_cast<std::uint32_t>(depth);
    pending.state.child_count = 0;
    pending.state.path_digest = ComputeNodePathDigest(
        current == nullptr ? zero_path : current->path_digest, page.page_hash).value();
    pending.state.birth_apply_index = birth.apply_index;
    pending.state.birth_command_ordinal = birth.command_ordinal;
    pending.record.node_incarnation = *incarnation;
    pending.record.page_hash = page.page_hash;
    pending.record.parent_node_id = pending.state.parent_id;
    pending.record.parent_incarnation = current == nullptr ? Id128{} : current->incarnation;
    pending.record.depth = pending.state.depth;
    pending.record.child_count = 0;
    pending.record.birth_apply_index = birth.apply_index;
    pending.record.birth_data_epoch = birth.data_epoch;
    pending.record.birth_family_incarnation = birth.family_incarnation;
    pending.record.birth_command_ordinal = birth.command_ordinal;
    pending.record.path_digest = pending.state.path_digest;
    pending.unique.node_id = *id;
    pending.unique.node_incarnation = *incarnation;
    pending.unique.parent_node_id = pending.state.parent_id;
    pending.unique.path_digest = pending.state.path_digest;
    if (current != nullptr) {
      ++current->child_count;
      dirty_nodes.insert(current->id);
    }
    auto inserted = traversed.emplace(*id, std::move(pending));
    current = &inserted.first->second.state;
    new_nodes.push_back(*id);
  }
  if (current == nullptr || (token.has_expected_tip && current->id != token.expected_tip.node_id)) {
    negative(FsmResult::kStaleLookupToken);
    return result;
  }
  const Id128 tip_id = current->id;
  const Id128 tip_incarnation = current->incarnation;
  const NodeId online_tip = token.has_expected_tip
      ? FindOnlineNode(*family, command.path.pages.back().page_hash) : kInvalidNodeId;
  if (token.has_expected_tip && online_tip == kInvalidNodeId) {
    negative(FsmResult::kStaleLookupToken);
    return result;
  }

  const BirthIdentity lease_birth{family->fence.data_epoch, family->fence.family_incarnation,
                                  command.apply_index,
                                  static_cast<std::uint32_t>(meta_.next_command_ordinal)};
  const auto lease_id = DeriveLeaseId(token.family, lease_birth, tip_id, meta_.next_lease_ordinal);
  if (!lease_id) {
    result.result = FsmResult::kUnavailable;
    result.receipt.outcome = static_cast<std::uint32_t>(result.result);
    result.detail = "lease identity encoding failed";
    return result;
  }
  LeaseRecord lease;
  lease.root_generation = next_generation;
  lease.root_locked_ttl = locked_ttl;
  lease.root_locked_ttl_ms = ttl_ms;
  lease.tip_node_id = tip_id;
  lease.tip_node_incarnation = tip_incarnation;
  lease.path_digest = path_digest;
  lease.expire_at_ms = lease_expire;
  lease.accepted_at_ms = command.accepted_at_ms;
  lease.apply_index = command.apply_index;
  if (!AddRetention(lease_expire, config_.retry_window_ms, &lease.lease_gc_at_ms)) {
    result.result = FsmResult::kClockUnavailable;
    result.receipt.outcome = static_cast<std::uint32_t>(result.result);
    result.detail = "lease retention overflow";
    return result;
  }

  FamilyFence changed_fence = family->fence;
  changed_fence.current_root_generation = next_generation;
  changed_fence.highest_generation = std::max(changed_fence.highest_generation, next_generation);
  changed_fence.current_root_locked_ttl = locked_ttl;
  changed_fence.current_root_locked_ttl_ms = ttl_ms;
  changed_fence.root_expire_at_highwater_ms = std::max(changed_fence.root_expire_at_highwater_ms,
                                                       lease_expire);
  changed_fence.last_commit_seq += 1;
  changed_fence.last_accepted_wall_time_ms = std::max(changed_fence.last_accepted_wall_time_ms,
                                                       command.accepted_at_ms);
  changed_fence.lease_barrier_highwater_ms = std::max(changed_fence.lease_barrier_highwater_ms,
                                                       lease.lease_gc_at_ms);

  CommitReceiptRecord receipt;
  receipt.outcome = static_cast<std::uint32_t>(positive);
  receipt.logical_commit_applied = true;
  receipt.billing_eligible_for_new_cycle = positive != FsmResult::kRenewed;
  receipt.root_generation = next_generation;
  receipt.observed_current_generation = observed_generation;
  receipt.accepted_at_ms = static_cast<std::uint64_t>(command.accepted_at_ms);
  receipt.apply_index = command.apply_index;
  receipt.locked_ttl = locked_ttl;
  receipt.lease_id = *lease_id;
  receipt.lease_expire_at_ms = lease_expire;
  receipt.new_node_count = static_cast<std::uint32_t>(new_nodes.size());
  receipt.path_digest = path_digest;
  receipt.receipt_digest = ComputeReceiptDigest(receipt);

  OperationRecord final_operation = existing_operation->second.record;
  final_operation.state = OperationState::kFinal;
  final_operation.has_final_receipt = true;
  final_operation.commit_input_digest = *commit_digest;
  final_operation.commit_input_semantic_v2 = true;
  final_operation.final_receipt = receipt;
  final_operation.receipt_final_state_at_ms = command.accepted_at_ms;
  if (!AddRetention(command.accepted_at_ms, config_.retry_window_ms,
                    &final_operation.receipt_gc_at_ms)) {
    result.result = FsmResult::kClockUnavailable;
    result.receipt.outcome = static_cast<std::uint32_t>(result.result);
    result.detail = "receipt retention overflow";
    return result;
  }
  changed_fence.receipt_barrier_highwater_ms = std::max(
      changed_fence.receipt_barrier_highwater_ms, final_operation.receipt_gc_at_ms);

  EvidenceCapabilityRecord committed_capability;
  committed_capability.family = token.family;
  committed_capability.data_epoch = changed_fence.data_epoch;
  committed_capability.family_incarnation = changed_fence.family_incarnation;
  committed_capability.root_generation = next_generation;
  committed_capability.root_locked_ttl = locked_ttl;
  committed_capability.expected_tip.node_id = tip_id;
  committed_capability.expected_tip.node_incarnation = tip_incarnation;
  committed_capability.expected_tip.page_hash = command.path.pages.back().page_hash;
  committed_capability.expected_tip.depth = static_cast<std::uint32_t>(command.path.pages.size() - 1);
  committed_capability.canonical_path_digest = path_digest;
  committed_capability.complete_page_evidence_digest = evidence_digest;
  committed_capability.validated_apply_index = command.apply_index;
  committed_capability.page_count = static_cast<std::uint32_t>(command.path.pages.size());
  if (evidence_reused) {
    // A reused Δ=0 commit did not validate a new client page vector. Preserve
    // the existing proof so a lostresponse retry with the exact same request
    // reaches FINAL replay instead of being rejected as an old watermark.
    committed_capability = *command.evidence_capability;
  }
  final_operation.final_capability_encoding =
      EncodeEvidenceCapability(committed_capability);

  JournalEntry entry;
  entry.apply_index = command.apply_index;
  entry.term = command.term;
  entry.authoritative_time_ms = command.accepted_at_ms;
  entry.new_node_count = receipt.new_node_count;
  entry.new_lease_count = 1;
  entry.mutations.push_back({RecordKind::kFamilyFence, EncodeFamilyFenceKey(token.family), false,
                             EncodeFamilyFence(changed_fence)});
  for (const auto& item : traversed) {
    const PendingNode& pending = item.second;
    if (!pending.is_new && dirty_nodes.count(item.first) == 0) continue;
    NodeRecord record = pending.record;
    if (!pending.is_new) {
      record.node_incarnation = pending.state.incarnation;
      record.page_hash = pending.state.page_hash;
      record.parent_node_id = pending.state.parent_id;
      const NodeState* parent = FindNode(*family, pending.state.parent_id);
      if (parent != nullptr) record.parent_incarnation = parent->incarnation;
      record.depth = pending.state.depth;
      record.child_count = pending.state.child_count;
      record.birth_apply_index = pending.state.birth_apply_index;
      record.birth_data_epoch = changed_fence.data_epoch;
      record.birth_family_incarnation = pending.is_new ? changed_fence.family_incarnation : record.birth_family_incarnation;
      record.birth_command_ordinal = pending.state.birth_command_ordinal;
      record.path_digest = pending.state.path_digest;
    }
    if (!pending.is_new) {
      NodeState recovered_state = pending.state;
      const Bytes node_key = EncodeNodeRecordKey(NodeRecordKey{token.family, item.first});
      Bytes previous_value;
      const StoreStatus loaded = store_->ReadRecord(RecordKind::kNode, node_key, &previous_value);
      if (!loaded.ok() || !DecodeNodeRecord(previous_value, &record, &decode_error)) {
        result.result = FsmResult::kUnavailable;
        result.receipt.outcome = static_cast<std::uint32_t>(result.result);
        result.detail = loaded.ok() ? decode_error : loaded.detail;
        return result;
      }
      record.child_count = recovered_state.child_count;
    }
    record.child_count = pending.state.child_count;
    if (pending.is_new) record.node_gc_at_ms = lease.expire_at_ms - 1;
    entry.mutations.push_back({RecordKind::kNode,
                               EncodeNodeRecordKey(NodeRecordKey{token.family, item.first}), false,
                               EncodeNodeRecord(record)});
    if (pending.is_new) {
      entry.mutations.push_back({RecordKind::kNodeUniqueIndex,
                                 EncodeNodeUniqueKey(NodeUniqueKey{token.family, pending.state.page_hash}),
                                 false, EncodeNodeUniqueIndex(pending.unique)});
      if (pending.state.depth != 0) {
        ExpiryIndexKey node_expiry;
        node_expiry.gc_at_ms = record.node_gc_at_ms;
        node_expiry.type = ExpiryType::kNode;
        node_expiry.family = token.family;
        node_expiry.object_key = EncodeNodeRecordKey(NodeRecordKey{token.family, pending.state.id});
        node_expiry.incarnation = pending.state.incarnation;
        AddIndexMutation(&entry.mutations, node_expiry, next_generation,
                         changed_fence.data_epoch, command.apply_index);
      }
    }
  }
  entry.mutations.push_back({RecordKind::kLease,
                             EncodeLeaseRecordKey(LeaseRecordKey{token.family, *lease_id}), false,
                             EncodeLeaseRecord(lease)});
  entry.mutations.push_back({RecordKind::kOperation,
                             EncodeOperationRecordKey(OperationRecordKey{token.family, token.operation_id}),
                             false, EncodeOperationRecord(final_operation)});
  entry.mutations.push_back({RecordKind::kEvidenceCapability,
      EncodeEvidenceCapabilityKey(EvidenceCapabilityKey{token.family, path_digest}), false,
      EncodeEvidenceCapability(committed_capability)});
  ExpiryIndexKey expiry_key;
  expiry_key.gc_at_ms = lease.lease_gc_at_ms;
  expiry_key.type = ExpiryType::kLease;
  expiry_key.family = token.family;
  expiry_key.object_key.assign(lease_id->begin(), lease_id->end());
  expiry_key.incarnation = tip_incarnation;
  AddIndexMutation(&entry.mutations, expiry_key, next_generation,
                   changed_fence.data_epoch, command.apply_index);
  expiry_key.gc_at_ms = final_operation.receipt_gc_at_ms;
  expiry_key.type = ExpiryType::kOperation;
  expiry_key.object_key = EncodeOperationRecordKey(OperationRecordKey{token.family, token.operation_id});
  expiry_key.incarnation = token.anchor.node_incarnation;
  AddIndexMutation(&entry.mutations, expiry_key, next_generation,
                   changed_fence.data_epoch, command.apply_index);
  std::int64_t token_gc_at_ms = 0;
  if (!AddRetention(token.commit_not_after_ms, config_.retry_window_ms, &token_gc_at_ms)) {
    result.result = FsmResult::kClockUnavailable;
    result.receipt.outcome = static_cast<std::uint32_t>(result.result);
    result.detail = "token retention overflow";
    return result;
  }
  if (token_gc_at_ms < final_operation.receipt_gc_at_ms) {
    // A FINAL receipt is immutable replay evidence, not a reason to keep its
    // consumed lookup token logically live forever. Preserve both independent
    // lifecycle rows in the same atomic command when their deadlines differ.
    expiry_key.gc_at_ms = token_gc_at_ms;
    AddIndexMutation(&entry.mutations, expiry_key, next_generation,
                     changed_fence.data_epoch, command.apply_index);
  }
  if (!AddFenceExpiry(token.family, &changed_fence, &entry.mutations, command.apply_index)) {
    result.result = FsmResult::kClockUnavailable;
    result.receipt.outcome = static_cast<std::uint32_t>(result.result);
    result.detail = "final fence expiry highwater overflow";
    return result;
  }
  entry.mutations.front().value = EncodeFamilyFence(changed_fence);

  const StoreStatus status = Persist(std::move(entry));
  if (!status.ok()) {
    result.result = FsmResult::kUnavailable;
    result.receipt.outcome = static_cast<std::uint32_t>(result.result);
    result.detail = status.detail;
    return result;
  }

  if (!new_nodes.empty() && store_->ConsumeFailureForTest(StoreFault::kDeriveLink)) {
    result.result = FsmResult::kUnavailable;
    result.receipt.outcome = static_cast<std::uint32_t>(result.result);
    result.detail = "injected post-persist derived Link failure";
    last_error_ = result.detail;
    recovery_required_ = true;
    return result;
  }
  for (auto& item : traversed) {
    if (!item.second.is_new) {
      family->live_nodes.at(item.second.state.page_hash).child_count = item.second.state.child_count;
    }
  }
  for (const Id128& id : new_nodes) {
    PendingNode& pending = traversed.at(id);
    const NodeId parent_online = pending.state.depth == 0
        ? kInvalidNodeId : family->online_by_id.at(pending.state.parent_id);
    const LinkResult linked = pending.state.depth == 0
        ? LinkResult{family->index.root(), family->index.incarnation(family->index.root())}
        : family->index.Link(parent_online);
    if (linked.node == kInvalidNodeId) {
      result.result = FsmResult::kUnavailable;
      result.receipt.outcome = static_cast<std::uint32_t>(result.result);
      result.detail = "local index refused durable graph node";
      last_error_ = result.detail;
      recovery_required_ = true;
      return result;
    }
    pending.state.online_id = linked.node;
    pending.state.online_incarnation = linked.incarnation;
    family->live_nodes.emplace(pending.state.page_hash, pending.state);
    family->online_by_id.emplace(pending.state.id, linked.node);
    family->hash_by_id.emplace(pending.state.id, pending.state.page_hash);
  }
  const NodeId applied_tip = family->online_by_id.at(tip_id);
  family->index.ApplyPathMax(applied_tip, PathMark{lease_expire, next_generation, command.apply_index});
  family->leases.emplace(*lease_id, lease);
  family->fence = changed_fence;
  existing_operation->second.record = final_operation;
  TrackCapability(committed_capability);
  result.result = positive;
  result.receipt = receipt;
  result.evidence_capability = std::move(committed_capability);
  return result;
}

}  // namespace dfkv::cyclestore
