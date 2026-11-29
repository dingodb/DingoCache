#include "cyclestore/fsm.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace dfkv::cyclestore {
namespace {

std::string ExpiryFamilyKey(const FamilyKey& family) {
  const Bytes bytes = EncodeFamilyKey(family);
  return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}
std::string ExpiryOperationKey(const Bytes& bytes) {
  return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

Id128 ExpiryId(const Bytes& bytes, bool* valid) {
  Id128 id{};
  *valid = bytes.size() == id.size();
  if (*valid) std::copy(bytes.begin(), bytes.end(), id.begin());
  return id;
}

}  // namespace

FsmResult CycleStateMachine::Collect(const GcCommand& command) {
  if (recovery_required_) return FsmResult::kUnavailable;
  pending_index_writes_.clear();
  pending_index_erases_.clear();
  if (command.batch_limit == 0 || command.batch_limit > 4096) return FsmResult::kInvalidEvidence;
  if (!clock_healthy_ || command.now_ms < 0 || command.now_ms < meta_.last_accepted_wall_time_ms)
    return FsmResult::kClockUnavailable;
  FamilyState* target = FindFamily(command.family);
  if (target == nullptr) {
    target = &RequireFamily(command.family)->second;
    target->fence.data_epoch = meta_.data_epoch;
  }
  if (command.now_ms <= target->fence.prune_barrier_highwater_ms) {
    FamilyFence held_fence = target->fence;
    held_fence.last_accepted_wall_time_ms = std::max(held_fence.last_accepted_wall_time_ms,
                                                      command.now_ms);
    JournalEntry entry;
    entry.apply_index = command.apply_index;
    entry.term = command.term;
    entry.authoritative_time_ms = command.now_ms;
    entry.mutations.push_back({RecordKind::kFamilyFence, EncodeFamilyFenceKey(command.family), false,
                               EncodeFamilyFence(held_fence)});
    if (!Persist(std::move(entry)).ok()) return FsmResult::kUnavailable;
    target->fence = held_fence;
    return FsmResult::kBarrierHeld;
  }

  std::vector<StoredRecord> due;
  const Bytes after_expiry_key = gc_cursor_;
  const StoreStatus read_status = store_->ReadExpiryDueBatch(
      command.now_ms, command.batch_limit, &due,
      after_expiry_key.empty() ? nullptr : &after_expiry_key, &gc_cursor_);
  if (!read_status.ok()) return FsmResult::kUnavailable;
  JournalEntry entry;
  entry.apply_index = command.apply_index;
  entry.term = command.term;
  entry.authoritative_time_ms = command.now_ms;
  std::map<Id128, FamilyKey> pruned_nodes;
  std::map<std::string, std::set<Id128>> deleted_leases;
  std::set<std::uint64_t> deleted_lease_apply_indices;
  std::map<Bytes, OperationRecord> operation_updates;
  std::set<Bytes> receipt_deletes;
  std::map<Id128, std::pair<FamilyKey, std::uint64_t>> pruned_children;
  std::map<Bytes, NodeRecord> node_updates;
  std::map<std::string, FamilyFence> changed_fences;
  changed_fences.emplace(ExpiryFamilyKey(command.family), target->fence);
  bool fence_dropped = false;

  auto drop_index = [&](const Bytes& key) {
    if (std::find(pending_index_erases_.begin(), pending_index_erases_.end(), key) !=
        pending_index_erases_.end()) return;
    entry.mutations.push_back({RecordKind::kExpiryIndex, key, true, {}});
    pending_index_erases_.push_back(key);
  };
  auto store_error = [&] {
    last_error_ = "GC expiry record validation failed";
    return FsmResult::kUnavailable;
  };
  auto defer_time = [&](std::int64_t* deferred) {
    if (command.now_ms > std::numeric_limits<std::int64_t>::max() -
                             static_cast<std::int64_t>(config_.retry_window_ms)) return false;
    *deferred = command.now_ms + static_cast<std::int64_t>(config_.retry_window_ms);
    return true;
  };

  bool defer_blocked_nodes = false;
  for (int phase = 0; phase < 3; ++phase) {
    for (;;) {
      const std::size_t prunes_before_pass = pruned_nodes.size();
      for (const auto& stored : due) {
    if (fence_dropped) break;
    ExpiryIndexKey key;
    ExpiryIndex index;
    std::string error;
    if (!DecodeExpiryIndexKey(stored.key, &key, &error) ||
        !DecodeExpiryIndex(stored.value, &index, &error) ||
        index.expected_gc_at_ms != key.gc_at_ms)
      return store_error();
    const bool node_phase_row = key.type == ExpiryType::kNode;
    const bool fence_phase_row = key.type == ExpiryType::kFence;
    if ((phase == 0 && (node_phase_row || fence_phase_row)) ||
        (phase == 1 && !node_phase_row) || (phase == 2 && !fence_phase_row)) continue;
    FamilyState* family = FindFamily(key.family);
    if (family == nullptr) {
      drop_index(stored.key);
      continue;
    }
    const std::string family_map = ExpiryFamilyKey(key.family);
    FamilyFence& changed_fence = changed_fences.try_emplace(family_map, family->fence).first->second;
    if (command.now_ms <= family->fence.prune_barrier_highwater_ms) continue;
    if (index.data_epoch != family->fence.data_epoch) {
      drop_index(stored.key);  // Stale epoch: never delete the business object.
      continue;
    }
    switch (key.type) {
      case ExpiryType::kLease: {
        bool valid_id = false;
        const Id128 lease_id = ExpiryId(key.object_key, &valid_id);
        if (!valid_id) return store_error();
        const auto lease = family->leases.find(lease_id);
        if (lease == family->leases.end()) {
          drop_index(stored.key);
          continue;
        }
        if (key.incarnation != lease->second.tip_node_incarnation ||
            index.generation != lease->second.root_generation ||
            key.gc_at_ms != lease->second.lease_gc_at_ms) {
          drop_index(stored.key);
          continue;
        }
        entry.mutations.push_back({RecordKind::kLease,
            EncodeLeaseRecordKey(LeaseRecordKey{key.family, lease_id}), true, {}});
        drop_index(stored.key);
        deleted_leases[family_map].insert(lease_id);
        deleted_lease_apply_indices.insert(lease->second.apply_index);
        break;
      }
      case ExpiryType::kOperation: {
        OperationRecordKey object;
        if (!DecodeOperationRecordKey(key.object_key, &object, &error)) return store_error();
        if (EncodeFamilyKey(object.family) != EncodeFamilyKey(key.family)) {
          drop_index(stored.key);
          continue;
        }
        const auto operation = operations_.find(ExpiryOperationKey(key.object_key));
        if (operation == operations_.end()) {
          drop_index(stored.key);
          continue;
        }
        if (key.incarnation != operation->second.token.anchor.node_incarnation) {
          drop_index(stored.key);
          continue;
        }
        const bool receipt_schedule = operation->second.record.state == OperationState::kFinal &&
            key.gc_at_ms == operation->second.record.receipt_gc_at_ms;
        const std::uint64_t expected_generation = receipt_schedule
            ? operation->second.record.final_receipt.root_generation
            : operation->second.token.read_root_generation;
        if (index.generation != expected_generation) {
          drop_index(stored.key);
          continue;
        }
        const std::uint64_t token_gc = operation->second.token.commit_not_after_ms +
                                       config_.retry_window_ms;
        if (operation->second.record.state == OperationState::kFinal &&
            key.gc_at_ms == operation->second.record.receipt_gc_at_ms) {
          // Token retirement and receipt deletion can be due in the same
          // bounded batch. Coalesce them instead of issuing a duplicate update
          // and delete for one record key; deletion keeps the winning plan.
          receipt_deletes.insert(key.object_key);
        } else if (key.gc_at_ms == static_cast<std::int64_t>(token_gc) &&
                   (operation->second.record.state == OperationState::kTokenIssued ||
                    key.gc_at_ms < operation->second.record.receipt_gc_at_ms)) {
          if (operation->second.record.state == OperationState::kTokenIssued) {
            receipt_deletes.insert(key.object_key);
          } else if (!operation->second.record.token_expired) {
            OperationRecord retired = operation->second.record;
            retired.token_expired = true;
            operation_updates[key.object_key] = retired;
          }
        }
        drop_index(stored.key);  // Old token schedules may coexist with receipt retention.
        break;
      }
      case ExpiryType::kNode: {
        NodeRecordKey object;
        if (!DecodeNodeRecordKey(key.object_key, &object, &error)) return store_error();
        if (EncodeFamilyKey(object.family) != EncodeFamilyKey(key.family)) {
          drop_index(stored.key);
          continue;
        }
        const auto hash = family->hash_by_id.find(object.node_id);
        if (hash == family->hash_by_id.end()) {
          drop_index(stored.key);
          continue;
        }
        const auto current = family->live_nodes.find(hash->second);
        if (current == family->live_nodes.end()) {
          drop_index(stored.key);
          continue;
        }
        const NodeState& state = current->second;
        if (key.incarnation != state.incarnation || index.generation > family->fence.highest_generation) {
          drop_index(stored.key);
          continue;
        }
        if (pruned_nodes.count(state.id) != 0) continue;
        Bytes encoded_node;
        const StoreStatus loaded = store_->ReadRecord(RecordKind::kNode, key.object_key, &encoded_node);
        if (!loaded.ok()) return store_error();
        NodeRecord record;
        if (!DecodeNodeRecord(encoded_node, &record, &error)) return store_error();
        if (record.family_id != ComputeFamilyId(key.family).value() ||
            record.node_gc_at_ms != key.gc_at_ms) {
          drop_index(stored.key);
          continue;
        }
        if (state.depth == 0) {
          // The current family fence owns the root's retention lifecycle.
          drop_index(stored.key);
          continue;
        }
        const Cover projected_cover = family->index.PointQuery(state.online_id);
        const bool alive_after_this_batch = projected_cover.expire_at > command.now_ms &&
            deleted_lease_apply_indices.count(projected_cover.lease_id) == 0;
        std::uint64_t projected_children = family->index.child_count(state.online_id);
        const auto scheduled_children = pruned_children.find(state.id);
        if (scheduled_children != pruned_children.end()) {
          if (projected_children < scheduled_children->second.second) return store_error();
          projected_children -= scheduled_children->second.second;
        }
        if (projected_children != 0 || alive_after_this_batch) {
          if (!defer_blocked_nodes) continue;
          if (command.now_ms == std::numeric_limits<std::int64_t>::max())
            return FsmResult::kClockUnavailable;
          std::int64_t deferred = command.now_ms + 1;
          if (projected_cover.expire_at > 0 && projected_cover.expire_at - 1 > deferred)
            deferred = projected_cover.expire_at - 1;
          record.node_gc_at_ms = deferred;
          node_updates[key.object_key] = record;
          drop_index(stored.key);
          ExpiryIndexKey rescheduled = key;
          rescheduled.gc_at_ms = deferred;
          AddIndexMutation(&entry.mutations, rescheduled, index.generation,
                           index.data_epoch, command.apply_index);
          continue;
        }
        entry.mutations.push_back({RecordKind::kNode, key.object_key, true, {}});
        entry.mutations.push_back({RecordKind::kNodeUniqueIndex,
            EncodeNodeUniqueKey(NodeUniqueKey{key.family, state.page_hash}), true, {}});
        drop_index(stored.key);
        EraseCapabilitiesForTip(key.family, state.id, &entry.mutations, false);
        pruned_nodes.emplace(state.id, key.family);
        pruned_children[state.parent_id].first = key.family;
        ++pruned_children[state.parent_id].second;
        break;
      }
      case ExpiryType::kFence: {
        if (index.generation != family->fence.current_root_generation ||
            key.gc_at_ms != family->fence.final_fence_gc_at_ms) {
          drop_index(stored.key);
          continue;
        }
        const NodeRefRecord root = RootRef(key.family, family->fence);
        if (key.incarnation != root.node_incarnation) {
          drop_index(stored.key);
          continue;
        }
        std::size_t pruned_here = 0;
        for (const auto& pruned : pruned_nodes) {
          if (EncodeFamilyKey(pruned.second) == EncodeFamilyKey(key.family)) ++pruned_here;
        }
        std::size_t deleted_operations = 0;
        for (const Bytes& operation_key : receipt_deletes) {
          OperationRecordKey operation;
          if (DecodeOperationRecordKey(operation_key, &operation, &error) &&
              EncodeFamilyKey(operation.family) == EncodeFamilyKey(key.family)) {
            ++deleted_operations;
          }
        }
        const auto operations = operation_counts_by_family_.find(family_map);
        const std::size_t operation_count = operations == operation_counts_by_family_.end()
            ? 0 : operations->second;
        const auto pending_family = expiry_keys_by_family_.find(family_map);
        if (pending_family == expiry_keys_by_family_.end() ||
            pending_family->second.count(stored.key) == 0) return store_error();
        std::size_t remaining_indices = pending_family->second.size();
        for (const Bytes& encoded : pending_index_erases_) {
          ExpiryIndexKey pending_key;
          if (DecodeExpiryIndexKey(encoded, &pending_key, &error) &&
              ExpiryFamilyKey(pending_key.family) == family_map &&
              pending_family->second.count(encoded) != 0) --remaining_indices;
        }
        for (const Bytes& encoded : pending_index_writes_) {
          ExpiryIndexKey pending_key;
          if (DecodeExpiryIndexKey(encoded, &pending_key, &error) &&
              ExpiryFamilyKey(pending_key.family) == family_map &&
              pending_family->second.count(encoded) == 0) ++remaining_indices;
        }
        const bool can_reset = command.drop_fence &&
            EncodeFamilyKey(command.family) == EncodeFamilyKey(key.family) &&
            deleted_leases[family_map].size() == family->leases.size() &&
            (family->live_nodes.size() == pruned_here ||
             family->live_nodes.size() == pruned_here + 1) &&
            deleted_operations == operation_count && remaining_indices == 1;
        if (!can_reset) {
          std::int64_t deferred = 0;
          if (!defer_time(&deferred)) return FsmResult::kClockUnavailable;
          changed_fence.final_fence_gc_at_ms = deferred;
          drop_index(stored.key);
          ExpiryIndexKey rescheduled = key;
          rescheduled.gc_at_ms = deferred;
          AddIndexMutation(&entry.mutations, rescheduled, index.generation,
                           index.data_epoch, command.apply_index);
          continue;
        }
        FinalFenceResetGuard guard;
        guard.authoritative_now_ms = command.now_ms;
        guard.no_leases = true;
        guard.no_issued_tokens = true;
        guard.no_final_receipts = true;
        guard.root_only_graph = true;
        std::string reset_error;
        changed_fence = family->fence;
        changed_fence.last_accepted_wall_time_ms = std::max(
            changed_fence.last_accepted_wall_time_ms, command.now_ms);
        if (!TryFinalFenceReset(&changed_fence, guard, &reset_error)) return store_error();
        for (const auto& root_node : family->live_nodes) {
          if (pruned_nodes.count(root_node.second.id) != 0) continue;
          if (root_node.second.depth != 0) return store_error();
          entry.mutations.push_back({RecordKind::kNode,
              EncodeNodeRecordKey(NodeRecordKey{key.family, root_node.second.id}), true, {}});
          entry.mutations.push_back({RecordKind::kNodeUniqueIndex,
              EncodeNodeUniqueKey(NodeUniqueKey{key.family, root_node.second.page_hash}), true, {}});
          EraseCapabilitiesForTip(key.family, root_node.second.id, &entry.mutations, false);
        }
        drop_index(stored.key);
        fence_dropped = true;
        break;
      }
    }
      }  // stored due row
      if (phase == 1) {
        if (pruned_nodes.size() != prunes_before_pass) continue;
        if (!defer_blocked_nodes) {
          defer_blocked_nodes = true;
          continue;
        }
      }
      break;
    }
  }

  for (const Bytes& operation_key : receipt_deletes) {
    entry.mutations.push_back({RecordKind::kOperation, operation_key, true, {}});
    operation_updates.erase(operation_key);
  }
  for (const auto& [operation_key, retired] : operation_updates) {
    entry.mutations.push_back({RecordKind::kOperation, operation_key, false,
                               EncodeOperationRecord(retired)});
  }

  for (const auto& item : pruned_children) {
    if (pruned_nodes.count(item.first) != 0) continue;
    FamilyState* parent_family = FindFamily(item.second.first);
    if (parent_family == nullptr) return store_error();
    const NodeState* parent = FindNode(*parent_family, item.first);
    if (parent == nullptr) return store_error();
    if (fence_dropped && parent->depth == 0 &&
        EncodeFamilyKey(item.second.first) == EncodeFamilyKey(command.family)) {
      continue;  // The final reset deletes the root instead of rewriting it.
    }
    const Bytes parent_key = EncodeNodeRecordKey(NodeRecordKey{item.second.first, item.first});
    auto pending_parent = node_updates.find(parent_key);
    if (pending_parent == node_updates.end()) {
      Bytes encoded_parent;
      const StoreStatus loaded = store_->ReadRecord(RecordKind::kNode, parent_key, &encoded_parent);
      if (!loaded.ok()) return store_error();
      NodeRecord parent_record;
      std::string error;
      if (!DecodeNodeRecord(encoded_parent, &parent_record, &error)) return store_error();
      pending_parent = node_updates.emplace(parent_key, std::move(parent_record)).first;
    }
    if (pending_parent->second.child_count < item.second.second) return store_error();
    pending_parent->second.child_count -= item.second.second;
  }
  for (const auto& [key, record] : node_updates) {
    entry.mutations.push_back({RecordKind::kNode, key, false, EncodeNodeRecord(record)});
  }
  for (auto& [family_map, fence] : changed_fences) {
    fence.last_accepted_wall_time_ms = std::max(fence.last_accepted_wall_time_ms, command.now_ms);
    entry.mutations.push_back({RecordKind::kFamilyFence, EncodeFamilyFenceKey(families_.at(family_map).key),
                               false, EncodeFamilyFence(fence)});
  }

  const StoreStatus persisted = Persist(std::move(entry));
  if (!persisted.ok()) return FsmResult::kUnavailable;
  if (!pruned_nodes.empty() && store_->ConsumeFailureForTest(StoreFault::kDerivePrune)) {
    last_error_ = "injected post-persist derived PruneLeaf failure";
    recovery_required_ = true;
    return FsmResult::kUnavailable;
  }
  std::set<Id128> remaining_prunes;
  for (const auto& [id, node_family] : pruned_nodes) remaining_prunes.insert(id);
  while (!remaining_prunes.empty()) {
    bool derived_progress = false;
    for (auto next = remaining_prunes.begin(); next != remaining_prunes.end();) {
      const Id128 id = *next;
      const auto current = next++;
      FamilyState* family = FindFamily(pruned_nodes.at(id));
      if (family == nullptr) {
        last_error_ = "durable prune family is absent from recovered state";
        recovery_required_ = true;
        return FsmResult::kUnavailable;
      }
      const auto hash = family->hash_by_id.at(id);
      const NodeState state = family->live_nodes.at(hash);
      if (family->index.child_count(state.online_id) != 0) continue;
      if (!family->index.PruneLeaf(state.online_id, state.online_incarnation)) {
        last_error_ = "local index refused durable graph prune";
        recovery_required_ = true;
        return FsmResult::kUnavailable;
      }
      EraseCapabilitiesForTip(family->key, id, nullptr, true);
      family->live_nodes.erase(hash);
      family->hash_by_id.erase(id);
      family->online_by_id.erase(id);
      NodeState* parent = FindNode(*family, state.parent_id);
      if (parent != nullptr && parent->child_count > 0) --parent->child_count;
      remaining_prunes.erase(current);
      derived_progress = true;
    }
    if (!derived_progress) {
      last_error_ = "durable graph prune has no live leaf";
      recovery_required_ = true;
      return FsmResult::kUnavailable;
    }
  }
  if (fence_dropped) {
    const std::uint64_t expected = target->index.incarnation(target->index.root());
    if (!target->index.ResetRoot(expected)) {
      last_error_ = "local index refused durable family reset";
      recovery_required_ = true;
      return FsmResult::kUnavailable;
    }
  }

  for (const auto& [family_map, fence] : changed_fences) families_.at(family_map).fence = fence;
  for (const auto& [family_map, leases] : deleted_leases) {
    for (const Id128& id : leases) families_.at(family_map).leases.erase(id);
  }
  for (const Bytes& operation_key : receipt_deletes) {
    const auto operation = operations_.find(ExpiryOperationKey(operation_key));
    if (operation == operations_.end()) {
      last_error_ = "durable operation deletion is missing from recovered state";
      recovery_required_ = true;
      return FsmResult::kUnavailable;
    }
    const std::string family_map = ExpiryFamilyKey(operation->second.family);
    operations_.erase(operation);
    auto count = operation_counts_by_family_.find(family_map);
    if (count == operation_counts_by_family_.end() || count->second == 0) {
      last_error_ = "durable operation family count is inconsistent";
      recovery_required_ = true;
      return FsmResult::kUnavailable;
    }
    --count->second;
  }
  for (const auto& [operation_key, retired] : operation_updates) {
    operations_.at(ExpiryOperationKey(operation_key)).record = retired;
  }
  if (fence_dropped) {
    EraseCapabilitiesForTip(target->key, RootRef(target->key, target->fence).node_id,
                            nullptr, true);
    target->live_nodes.clear();
    target->hash_by_id.clear();
    target->online_by_id.clear();
    target->leases.clear();
    return FsmResult::kFenceDropped;
  }
  return FsmResult::kCollected;
}

}  // namespace dfkv::cyclestore
