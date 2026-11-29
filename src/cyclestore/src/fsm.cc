#include "cyclestore/fsm.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

namespace dfkv::cyclestore {
namespace {

std::string MapKey(const Bytes& bytes) {
  return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}
std::string FamilyMapKey(const FamilyKey& family) { return MapKey(EncodeFamilyKey(family)); }
std::string OperationMapKey(const FamilyKey& family, const std::string& operation) {
  return MapKey(EncodeOperationRecordKey(OperationRecordKey{family, operation}));
}

std::uint64_t TtlMillis(TtlClass ttl) {
  switch (ttl) {
    case TtlClass::k5m: return 300000;
    case TtlClass::k1h: return 3600000;
    case TtlClass::kUnspecified: return 0;
  }
  return 0;
}

bool AddTime(std::uint64_t left, std::uint64_t right, std::uint64_t* output) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) return false;
  *output = left + right;
  return true;
}
bool AddTime(std::int64_t left, std::uint64_t right, std::int64_t* output) {
  if (left < 0 || right > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
      left > std::numeric_limits<std::int64_t>::max() - static_cast<std::int64_t>(right)) return false;
  *output = left + static_cast<std::int64_t>(right);
  return true;
}

class Writer {
 public:
  void U8(std::uint8_t value) { bytes.push_back(value); }
  void Bool(bool value) { U8(value ? 1 : 0); }
  void U32(std::uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8) bytes.push_back(static_cast<std::uint8_t>(value >> shift));
  }
  void U64(std::uint64_t value) {
    for (int shift = 56; shift >= 0; shift -= 8) bytes.push_back(static_cast<std::uint8_t>(value >> shift));
  }
  void I64(std::int64_t value) { U64(static_cast<std::uint64_t>(value) ^ (std::uint64_t{1} << 63)); }
  void LP(const Bytes& value) { U32(static_cast<std::uint32_t>(value.size())); Append(value); }
  void LP(const std::string& value) {
    U32(static_cast<std::uint32_t>(value.size()));
    bytes.insert(bytes.end(), value.begin(), value.end());
  }
  void Append(const Bytes& value) { bytes.insert(bytes.end(), value.begin(), value.end()); }
  void Id(const Id128& id) { bytes.insert(bytes.end(), id.begin(), id.end()); }
  void Hash(const Digest& digest) { bytes.insert(bytes.end(), digest.begin(), digest.end()); }
  void Ttl(TtlClass ttl) { U8(static_cast<std::uint8_t>(ttl)); }
  Bytes bytes;
};

class Reader {
 public:
  explicit Reader(const Bytes& bytes) : bytes_(bytes) {}
  bool U8(std::uint8_t* value) {
    if (pos_ == bytes_.size()) return false;
    *value = bytes_[pos_++];
    return true;
  }
  bool Bool(bool* value) {
    std::uint8_t encoded = 0;
    if (!U8(&encoded) || encoded > 1) return false;
    *value = encoded != 0;
    return true;
  }
  bool U32(std::uint32_t* value) {
    if (bytes_.size() - pos_ < 4) return false;
    *value = 0;
    for (int i = 0; i < 4; ++i) *value = (*value << 8) | bytes_[pos_++];
    return true;
  }
  bool U64(std::uint64_t* value) {
    if (bytes_.size() - pos_ < 8) return false;
    *value = 0;
    for (int i = 0; i < 8; ++i) *value = (*value << 8) | bytes_[pos_++];
    return true;
  }
  bool I64(std::int64_t* value) {
    std::uint64_t encoded = 0;
    if (!U64(&encoded)) return false;
    *value = static_cast<std::int64_t>(encoded ^ (std::uint64_t{1} << 63));
    return true;
  }
  bool LP(Bytes* value) {
    std::uint32_t size = 0;
    if (!U32(&size) || size > bytes_.size() - pos_) return false;
    value->assign(bytes_.begin() + static_cast<std::ptrdiff_t>(pos_),
                  bytes_.begin() + static_cast<std::ptrdiff_t>(pos_ + size));
    pos_ += size;
    return true;
  }
  bool LP(std::string* value) {
    std::uint32_t size = 0;
    if (!U32(&size) || size > bytes_.size() - pos_) return false;
    value->assign(reinterpret_cast<const char*>(bytes_.data() + pos_), size);
    pos_ += size;
    return true;
  }
  bool Id(Id128* id) {
    if (bytes_.size() - pos_ < id->size()) return false;
    std::copy_n(bytes_.begin() + static_cast<std::ptrdiff_t>(pos_), id->size(), id->begin());
    pos_ += id->size();
    return true;
  }
  bool Hash(Digest* digest) {
    if (bytes_.size() - pos_ < digest->size()) return false;
    std::copy_n(bytes_.begin() + static_cast<std::ptrdiff_t>(pos_), digest->size(), digest->begin());
    pos_ += digest->size();
    return true;
  }
  bool Ttl(TtlClass* ttl) {
    std::uint8_t encoded = 0;
    if (!U8(&encoded) || encoded > 2) return false;
    *ttl = static_cast<TtlClass>(encoded);
    return true;
  }
  bool End() const { return pos_ == bytes_.size(); }
 private:
  const Bytes& bytes_;
  std::size_t pos_ = 0;
};

void WriteFamily(Writer* writer, const FamilyKey& family) {
  writer->LP(family.scope_id);
  writer->LP(family.cache_domain_id);
  writer->LP(family.family_root_hash);
}
bool ReadFamily(Reader* reader, FamilyKey* family) {
  return reader->LP(&family->scope_id) && reader->LP(&family->cache_domain_id) &&
         reader->LP(&family->family_root_hash);
}
void WriteNode(Writer* writer, const NodeRefRecord& node) {
  writer->Id(node.node_id);
  writer->Id(node.node_incarnation);
  writer->LP(node.page_hash);
  writer->U32(node.depth);
}
bool ReadNode(Reader* reader, NodeRefRecord* node) {
  return reader->Id(&node->node_id) && reader->Id(&node->node_incarnation) &&
         reader->LP(&node->page_hash) && reader->U32(&node->depth);
}

void WriteReceiptWithoutDigest(Writer* writer, const CommitReceiptRecord& receipt) {
  writer->U32(receipt.outcome);
  writer->Bool(receipt.logical_commit_applied);
  writer->Bool(receipt.billing_eligible_for_new_cycle);
  writer->U64(receipt.root_generation);
  writer->U64(receipt.observed_current_generation);
  writer->U64(receipt.accepted_at_ms);
  writer->U64(receipt.apply_index);
  writer->Ttl(receipt.locked_ttl);
  writer->Id(receipt.lease_id);
  writer->I64(receipt.lease_expire_at_ms);
  writer->U32(receipt.new_node_count);
  writer->Hash(receipt.path_digest);
}

}  // namespace

Bytes EncodeLookupToken(const LookupToken& token) {
  if (token.operation_id.size() > std::numeric_limits<std::uint32_t>::max()) return {};
  Writer writer;
  writer.U32(kRecordSchemaVersion);
  WriteFamily(&writer, token.family);
  writer.LP(token.operation_id);
  writer.U64(token.family_incarnation);
  writer.U64(token.data_epoch);
  writer.Hash(token.canonical_path_digest);
  writer.Hash(token.complete_page_evidence_digest);
  writer.U64(token.read_root_generation);
  writer.I64(token.read_root_expire_at_ms);
  writer.Ttl(token.read_root_locked_ttl);
  writer.U64(token.read_root_locked_ttl_ms);
  writer.Ttl(token.requested_ttl);
  writer.U8(static_cast<std::uint8_t>(token.intent));
  writer.Bool(token.has_expected_tip);
  if (token.has_expected_tip) WriteNode(&writer, token.expected_tip);
  WriteNode(&writer, token.anchor);
  writer.U64(token.read_apply_index);
  writer.U64(token.issued_at_ms);
  writer.U64(token.prefill_not_after_ms);
  writer.U64(token.commit_not_after_ms);
  writer.U32(static_cast<std::uint32_t>(token.alive_depth));
  return std::move(writer.bytes);
}

bool DecodeLookupToken(const Bytes& encoded, LookupToken* token, std::string* error) {
  if (token == nullptr) {
    if (error != nullptr) *error = "null token output";
    return false;
  }
  Reader reader(encoded);
  std::uint32_t version = 0;
  std::uint8_t intent = 0;
  if (!reader.U32(&version) || version != kRecordSchemaVersion ||
      !ReadFamily(&reader, &token->family) || !reader.LP(&token->operation_id) ||
      !reader.U64(&token->family_incarnation) || !reader.U64(&token->data_epoch) ||
      !reader.Hash(&token->canonical_path_digest) ||
      !reader.Hash(&token->complete_page_evidence_digest) ||
      !reader.U64(&token->read_root_generation) ||
      !reader.I64(&token->read_root_expire_at_ms) ||
      !reader.Ttl(&token->read_root_locked_ttl) ||
      !reader.U64(&token->read_root_locked_ttl_ms) || !reader.Ttl(&token->requested_ttl) ||
      !reader.U8(&intent) || intent > 2 ||
      !reader.Bool(&token->has_expected_tip)) {
    if (error != nullptr) *error = "malformed lookup token";
    return false;
  }
  token->intent = static_cast<LookupIntent>(intent);
  if ((token->has_expected_tip && !ReadNode(&reader, &token->expected_tip)) ||
      !ReadNode(&reader, &token->anchor) || !reader.U64(&token->read_apply_index) ||
      !reader.U64(&token->issued_at_ms) || !reader.U64(&token->prefill_not_after_ms) ||
      !reader.U64(&token->commit_not_after_ms)) {
    if (error != nullptr) *error = "truncated lookup token";
    return false;
  }
  std::uint32_t alive_depth = 0;
  if (!reader.U32(&alive_depth) || !reader.End()) {
    if (error != nullptr) *error = "trailing or truncated lookup token";
    return false;
  }
  token->alive_depth = static_cast<std::int32_t>(alive_depth);
  if (!(token->issued_at_ms < token->prefill_not_after_ms &&
        token->prefill_not_after_ms <= token->commit_not_after_ms)) {
    if (error != nullptr) *error = "invalid lookup token deadlines";
    return false;
  }
  return true;
}

Digest ComputeReceiptDigest(const CommitReceiptRecord& receipt) {
  Writer writer;
  writer.U32(kRecordSchemaVersion);
  WriteReceiptWithoutDigest(&writer, receipt);
  const Bytes domain{'c', 'y', 'c', 'l', 'e', 's', 't', 'o', 'r', 'e', '.', 'r', 'e', 'c', 'e', 'i', 'p', 't', '.', 'v', '1'};
  Writer domain_writer;
  domain_writer.LP(domain);
  domain_writer.LP(writer.bytes);
  return Sha256(domain_writer.bytes);
}

CycleStateMachine::CycleStateMachine(std::unique_ptr<Store> store, FsmConfig config)
    : store_(std::move(store)), config_(config) {
  meta_.recovery_state = RecoveryState::kReady;
}

StoreStatus CycleStateMachine::Open(std::unique_ptr<Store> store,
                                    FsmConfig config,
                                    std::unique_ptr<CycleStateMachine>* output) {
  if (output == nullptr) return StoreStatus{StoreError::kInvalidArgument, "null FSM output"};
  output->reset();
  if (store == nullptr) return StoreStatus{StoreError::kInvalidArgument, "null FSM store"};
  if (store->read_only()) return StoreStatus{StoreError::kInvalidArgument, "FSM needs a writable recovered store"};
  std::unique_ptr<CycleStateMachine> machine(new CycleStateMachine(std::move(store), config));
  StoreStatus status = machine->Recover();
  if (!status.ok()) return status;
  *output = std::move(machine);
  return {};
}

void CycleStateMachine::AddIndexMutation(std::vector<RecordMutation>* mutations,
                                         const ExpiryIndexKey& key,
                                         std::uint64_t generation,
                                         std::uint64_t epoch,
                                         std::uint64_t apply_index) {
  ExpiryIndex value;
  value.generation = generation;
  value.data_epoch = epoch;
  value.expected_gc_at_ms = key.gc_at_ms;
  value.object_apply_index = apply_index;
  const Bytes encoded_key = EncodeExpiryIndexKey(key);
  mutations->push_back({RecordKind::kExpiryIndex, encoded_key, false,
                        EncodeExpiryIndex(value)});
  pending_index_writes_.push_back(encoded_key);
}

bool CycleStateMachine::AddFenceExpiry(const FamilyKey& family, FamilyFence* fence,
                                       std::vector<RecordMutation>* mutations,
                                       std::uint64_t apply_index) {
  const std::int64_t latest = std::max({fence->root_expire_at_highwater_ms,
      fence->max_issued_commit_not_after_ms, fence->token_barrier_highwater_ms,
      fence->receipt_barrier_highwater_ms, fence->lease_barrier_highwater_ms,
      fence->prune_barrier_highwater_ms});
  if (!AddTime(latest, config_.retry_window_ms, &fence->final_fence_gc_at_ms)) return false;
  ExpiryIndexKey key;
  key.gc_at_ms = fence->final_fence_gc_at_ms;
  key.type = ExpiryType::kFence;
  key.family = family;
  key.object_key = EncodeFamilyFenceKey(family);
  key.incarnation = RootRef(family, *fence).node_incarnation;
  AddIndexMutation(mutations, key, fence->current_root_generation, fence->data_epoch, apply_index);
  return true;
}

StoreStatus CycleStateMachine::Recover() {
  StoreStatus status = store_->ReadMeta(&meta_);
  if (!status.ok()) return status;
  families_.clear();
  operations_.clear();
  capabilities_.clear();
  capability_keys_by_tip_.clear();
  operation_counts_by_family_.clear();
  gc_cursor_.clear();
  recovery_required_ = false;
  std::vector<StoredRecord> records;
  status = store_->ScanRecords(RecordKind::kFamilyFence, &records);
  if (!status.ok()) return status;
  for (const auto& stored : records) {
    FamilyKey key;
    FamilyFence fence;
    std::string error;
    if (!DecodeFamilyFenceKey(stored.key, &key, &error) ||
        !DecodeFamilyFence(stored.value, &fence, &error))
      return StoreStatus{StoreError::kCorruption, error};
    if (fence.data_epoch != meta_.data_epoch)
      return StoreStatus{StoreError::kCorruption, "family and shard data epochs diverge"};
    auto iterator = RequireFamily(key);
    iterator->second.fence = fence;
  }

  struct PendingNode {
    FamilyKey family;
    Id128 id;
    NodeRecord record;
  };
  std::vector<PendingNode> pending;
  records.clear();
  status = store_->ScanRecords(RecordKind::kNode, &records);
  if (!status.ok()) return status;
  for (const auto& stored : records) {
    NodeRecordKey key;
    NodeRecord node;
    std::string error;
    if (!DecodeNodeRecordKey(stored.key, &key, &error) ||
        !DecodeNodeRecord(stored.value, &node, &error))
      return StoreStatus{StoreError::kCorruption, error};
    const auto family_id = ComputeFamilyId(key.family);
    if (!family_id || node.family_id != *family_id)
      return StoreStatus{StoreError::kCorruption, "node family identity mismatch"};
    pending.push_back(PendingNode{key.family, key.node_id, std::move(node)});
  }
  std::sort(pending.begin(), pending.end(), [](const auto& left, const auto& right) {
    return left.record.depth < right.record.depth;
  });
  std::set<std::string> recovered_roots;
  for (const auto& item : pending) {
    FamilyState* family = FindFamily(item.family);
    if (family == nullptr)
      return StoreStatus{StoreError::kCorruption, "node record is missing its family fence"};
    NodeState state;
    state.id = item.id;
    state.incarnation = item.record.node_incarnation;
    state.page_hash = item.record.page_hash;
    state.parent_id = item.record.parent_node_id;
    state.depth = item.record.depth;
    state.child_count = item.record.child_count;
    state.path_digest = item.record.path_digest;
    state.birth_apply_index = item.record.birth_apply_index;
    state.birth_command_ordinal = item.record.birth_command_ordinal;
    if (item.record.birth_family_incarnation != family->fence.family_incarnation ||
        item.record.birth_data_epoch > family->fence.data_epoch)
      return StoreStatus{StoreError::kCorruption, "node birth epoch or family incarnation is inconsistent"};
    const BirthIdentity birth{item.record.birth_data_epoch, item.record.birth_family_incarnation,
                              state.birth_apply_index, state.birth_command_ordinal};
    const auto expected_id = DeriveNodeId(item.family, birth, state.page_hash);
    const auto expected_incarnation = DeriveNodeIncarnation(item.family, birth, state.page_hash);
    if (!expected_id || !expected_incarnation || state.id != *expected_id ||
        state.incarnation != *expected_incarnation)
      return StoreStatus{StoreError::kCorruption, "node identity does not match its complete birth identity"};
    if (state.depth == 0) {
      const auto root_path = ComputeNodePathDigest(Digest{}, state.page_hash);
      if (state.page_hash != item.family.family_root_hash || birth.apply_index != 0 ||
          birth.command_ordinal != 0 || !root_path || state.path_digest != *root_path ||
          family->hash_by_id.count(state.id) != 0 ||
          !recovered_roots.insert(FamilyMapKey(item.family)).second)
        return StoreStatus{StoreError::kCorruption, "root identity, uniqueness, or lineage is inconsistent"};
      state.online_id = family->index.root();
      state.online_incarnation = family->index.incarnation(state.online_id);
    } else {
      const NodeState* parent = FindNode(*family, state.parent_id);
      const auto expected_path = parent == nullptr ? std::optional<Digest>{}
          : ComputeNodePathDigest(parent->path_digest, state.page_hash);
      if (parent == nullptr || state.depth != parent->depth + 1 ||
          item.record.parent_incarnation != parent->incarnation || !expected_path ||
          state.path_digest != *expected_path)
        return StoreStatus{StoreError::kCorruption, "node parent, incarnation, depth, or lineage is inconsistent"};
      const LinkResult linked = family->index.Link(parent->online_id);
      if (linked.node == kInvalidNodeId)
        return StoreStatus{StoreError::kCorruption, "cannot rebuild coverage node"};
      state.online_id = linked.node;
      state.online_incarnation = linked.incarnation;
    }
    if (!family->live_nodes.emplace(state.page_hash, state).second ||
        !family->online_by_id.emplace(state.id, state.online_id).second ||
        !family->hash_by_id.emplace(state.id, state.page_hash).second)
      return StoreStatus{StoreError::kCorruption, "duplicate live node identity in family"};
  }

  records.clear();
  status = store_->ScanRecords(RecordKind::kNodeUniqueIndex, &records);
  if (!status.ok()) return status;
  for (const auto& stored : records) {
    NodeUniqueKey key;
    NodeUniqueIndex index;
    std::string error;
    if (!DecodeNodeUniqueKey(stored.key, &key, &error) ||
        !DecodeNodeUniqueIndex(stored.value, &index, &error))
      return StoreStatus{StoreError::kCorruption, error};
    FamilyState* family = FindFamily(key.family);
    if (family == nullptr) return StoreStatus{StoreError::kCorruption, "unique index missing fence"};
    const auto node = family->live_nodes.find(key.page_hash);
    const auto family_id = ComputeFamilyId(key.family);
    if (node == family->live_nodes.end() || node->second.id != index.node_id ||
        node->second.incarnation != index.node_incarnation || !family_id ||
        index.family_id != *family_id || index.parent_node_id != node->second.parent_id ||
        index.path_digest != node->second.path_digest)
      return StoreStatus{StoreError::kCorruption, "node unique index does not match graph identity"};
  }

  if (records.size() != pending.size())
    return StoreStatus{StoreError::kCorruption, "node and unique-index cardinalities diverge"};
  records.clear();
  status = store_->ScanRecords(RecordKind::kLease, &records);
  if (!status.ok()) return status;
  for (const auto& stored : records) {
    LeaseRecordKey key;
    LeaseRecord lease;
    std::string error;
    if (!DecodeLeaseRecordKey(stored.key, &key, &error) ||
        !DecodeLeaseRecord(stored.value, &lease, &error))
      return StoreStatus{StoreError::kCorruption, error};
    FamilyState* family = FindFamily(key.family);
    if (family == nullptr) return StoreStatus{StoreError::kCorruption, "lease missing family fence"};
    const auto tip = family->online_by_id.find(lease.tip_node_id);
    if (tip != family->online_by_id.end()) {
      family->index.ApplyPathMax(tip->second, PathMark{lease.expire_at_ms,
                                                       lease.root_generation, lease.apply_index});
    }
    // Tip IDs are stable audit identities. Retain lease history even when safe
    // GC has already removed the corresponding graph tip; old anchors still
    // fail closed at commit validation and derive no Alive evidence here.
    family->leases.emplace(key.lease_id, lease);
  }

  records.clear();
  status = store_->ScanRecords(RecordKind::kOperation, &records);
  if (!status.ok()) return status;
  for (const auto& stored : records) {
    OperationRecordKey key;
    OperationRecord operation;
    LookupToken token;
    std::string error;
    if (!DecodeOperationRecordKey(stored.key, &key, &error) ||
        !DecodeOperationRecord(stored.value, &operation, &error) ||
        !DecodeLookupToken(operation.canonical_lookup_token_payload, &token, &error))
      return StoreStatus{StoreError::kCorruption, error};
    if (FindFamily(key.family) == nullptr)
      return StoreStatus{StoreError::kCorruption, "operation is missing its family fence"};
    if (token.operation_id != key.operation_id ||
        EncodeFamilyKey(token.family) != EncodeFamilyKey(key.family) ||
        (operation.has_final_receipt &&
         ComputeReceiptDigest(operation.final_receipt) != operation.final_receipt.receipt_digest))
      return StoreStatus{StoreError::kCorruption, "operation identity or receipt digest mismatch"};
    operations_[OperationMapKey(key.family, key.operation_id)] =
        OperationStateValue{key.family, operation, token};
    ++operation_counts_by_family_[FamilyMapKey(key.family)];
  }
  records.clear();
  status = store_->ScanRecords(RecordKind::kEvidenceCapability, &records);
  if (!status.ok()) return status;
  for (const auto& stored : records) {
    EvidenceCapabilityKey key;
    EvidenceCapabilityRecord capability;
    std::string error;
    if (!DecodeEvidenceCapabilityKey(stored.key, &key, &error) ||
        !DecodeEvidenceCapability(stored.value, &capability, &error))
      return StoreStatus{StoreError::kCorruption, error};
    if (EncodeFamilyKey(key.family) != EncodeFamilyKey(capability.family) ||
        key.canonical_path_digest != capability.canonical_path_digest)
      return StoreStatus{StoreError::kCorruption, "capability key and value identities diverge"};
    // A snapshot/log tail that cannot prove this validation point must not make
    // the capability usable. It remains harmless durable audit data and every
    // short request falls back to complete evidence.
    if (capability.validated_apply_index <= meta_.last_applied_index)
      TrackCapability(capability);
  }

  records.clear();
  status = store_->ScanRecords(RecordKind::kExpiryIndex, &records);
  if (!status.ok()) return status;
  expiry_keys_by_family_.clear();
  pending_index_writes_.clear();
  pending_index_erases_.clear();
  for (const auto& stored : records) {
    ExpiryIndexKey key;
    std::string error;
    if (!DecodeExpiryIndexKey(stored.key, &key, &error))
      return StoreStatus{StoreError::kCorruption, error};
    expiry_keys_by_family_[FamilyMapKey(key.family)].insert(stored.key);
  }
  for (const auto& item : families_) {
    if (!item.second.index.ValidateInvariants())
      return StoreStatus{StoreError::kCorruption, "rebuilt coverage index invariant failure"};
  }
  return {};
}

CycleStateMachine::FamilyState* CycleStateMachine::FindFamily(const FamilyKey& family) {
  const auto iterator = families_.find(FamilyMapKey(family));
  return iterator == families_.end() ? nullptr : &iterator->second;
}
const CycleStateMachine::FamilyState* CycleStateMachine::FindFamily(const FamilyKey& family) const {
  const auto iterator = families_.find(FamilyMapKey(family));
  return iterator == families_.end() ? nullptr : &iterator->second;
}
bool CycleStateMachine::HasOperationCapabilityEncoding(
    const OperationRecord& operation, const Bytes& capability_encoding) {
  return !capability_encoding.empty() &&
      (operation.issued_capability_encoding == capability_encoding ||
       operation.final_capability_encoding == capability_encoding);
}
std::map<std::string, CycleStateMachine::FamilyState>::iterator
CycleStateMachine::RequireFamily(const FamilyKey& family) {
  return families_.try_emplace(FamilyMapKey(family), family).first;
}

NodeRefRecord CycleStateMachine::RootRef(const FamilyKey& family, const FamilyFence& fence) const {
  NodeRefRecord root;
  const FamilyState* live = FindFamily(family);
  if (live != nullptr) {
    const auto materialized = live->live_nodes.find(family.family_root_hash);
    if (materialized != live->live_nodes.end() && materialized->second.depth == 0) {
      root.node_id = materialized->second.id;
      root.node_incarnation = materialized->second.incarnation;
      root.page_hash = materialized->second.page_hash;
      return root;
    }
  }
  const BirthIdentity birth{fence.data_epoch, fence.family_incarnation, 0, 0};
  root.node_id = DeriveNodeId(family, birth, family.family_root_hash).value();
  root.node_incarnation = DeriveNodeIncarnation(family, birth, family.family_root_hash).value();
  root.page_hash = family.family_root_hash;
  return root;
}

bool CycleStateMachine::ValidateEvidence(const FamilyKey& family,
                                         const PathEvidenceRecord& path,
                                         Digest* path_digest,
                                         Digest* evidence_digest,
                                         LookupResult* failure) const {
  if (path.pages.empty()) {
    failure->result = FsmResult::kInvalidEvidence;
    failure->detail = "empty path";
    return false;
  }
  std::set<Bytes> unique_keys;
  for (std::size_t index = 0; index < path.pages.size(); ++index) {
    const auto& page = path.pages[index];
    if (page.depth != index || page.page_hash.empty() ||
        (index == 0 && page.page_hash != family.family_root_hash)) {
      failure->result = FsmResult::kInvalidEvidence;
      failure->detail = "non-contiguous path or wrong root evidence";
      return false;
    }
    if (!unique_keys.insert(EncodeNodeUniqueKey(NodeUniqueKey{family, page.page_hash})).second) {
      failure->result = FsmResult::kInvalidEvidence;
      failure->detail = "path contains a duplicate persistent unique-index key";
      return false;
    }
  }
  if (path.has_expected_tip) {
    const auto& tip = path.pages.back();
    if (path.expected_tip.page_hash != tip.page_hash || path.expected_tip.depth != tip.depth) {
      failure->result = FsmResult::kInvalidEvidence;
      failure->detail = "expected tip does not match path";
      return false;
    }
  }
  const auto canonical = ComputeCanonicalPathDigest(path);
  const auto complete = ComputeCompletePageEvidenceDigest(path);
  if (!canonical || !complete) {
    failure->result = FsmResult::kInvalidEvidence;
    failure->detail = "path encoding exceeds canonical limits";
    return false;
  }
  *path_digest = *canonical;
  *evidence_digest = *complete;
  return true;
}

bool CycleStateMachine::ResolveEvidence(
    const FamilyKey& family_key,
    const std::optional<EvidenceCapabilityRecord>& capability,
    std::int64_t authoritative_now_ms, PathEvidenceRecord* path,
    Digest* path_digest, Digest* evidence_digest, bool* reused,
    LookupResult* failure) {
  *reused = false;
  // A complete request always takes the legacy validation path, even if a
  // client also echoes a stale capability. This is the explicit wire fallback.
  if (!capability.has_value() || !path->pages.empty())
    return ValidateEvidence(family_key, *path, path_digest, evidence_digest, failure);

  auto fallback = [&](const char* reason) {
    failure->result = FsmResult::kInvalidEvidence;
    failure->evidence_fallback_required = true;
    const std::string prior = std::move(failure->detail);
    failure->detail = std::string("evidence capability rejected (") + reason + ")" +
        (prior.empty() ? "" : "; " + prior) + "; retry with complete page evidence";
    return false;
  };
  if (capability->schema_version != 1 ||
      EncodeFamilyKey(capability->family) != EncodeFamilyKey(family_key))
    return fallback("schema_or_family");
  const Bytes capability_key = EncodeEvidenceCapabilityKey(
      EvidenceCapabilityKey{family_key, capability->canonical_path_digest});
  const auto known = capabilities_.find(capability_key);
  if (known == capabilities_.end()) return fallback("missing_persisted_key");
  if (capability->validated_apply_index == 0 ||
      capability->validated_apply_index > meta_.last_applied_index)
    return fallback("unrecovered_validation_point");
  if (!SameEvidenceCapability(known->second, *capability)) {
    failure->detail = "capability_value_mismatch request_validated=" +
        std::to_string(capability->validated_apply_index) +
        " persisted_validated=" +
        std::to_string(known->second.validated_apply_index) +
        " request_tip=" + HexDigest(Sha256(capability->expected_tip.page_hash)) +
        " request_generation=" + std::to_string(capability->root_generation) +
        " persisted_generation=" + std::to_string(known->second.root_generation);
    return fallback("changed_persisted_value");
  }

  const FamilyState* family = FindFamily(family_key);
  if (family == nullptr || family->fence.data_epoch != meta_.data_epoch ||
      family->fence.data_epoch != capability->data_epoch ||
      family->fence.family_incarnation != capability->family_incarnation ||
      family->fence.current_root_generation != capability->root_generation ||
      family->fence.current_root_locked_ttl != capability->root_locked_ttl)
    return fallback("fence_epoch_generation_or_ttl");
  const NodeState* tip = FindNode(*family, capability->expected_tip.node_id);
  if (tip == nullptr || tip->incarnation != capability->expected_tip.node_incarnation ||
      tip->page_hash != capability->expected_tip.page_hash ||
      tip->depth != capability->expected_tip.depth ||
      tip->depth + 1 != capability->page_count ||
      (capability->expected_tip.page_hash != family_key.family_root_hash &&
       capability->page_count == 1))
    return fallback("tip_identity_or_depth");
  const Cover cover = family->index.PointQuery(tip->online_id);
  if (!cover.alive(authoritative_now_ms) || cover.root_generation != capability->root_generation)
    return fallback("expired_or_old_coverage");

  path->pages.clear();
  path->pages.reserve(capability->page_count);
  const NodeState* current = tip;
  while (current != nullptr) {
    if (current->depth >= capability->page_count)
      return fallback("depth_overflow");
    path->pages.push_back(PageEvidenceRecord{current->page_hash, current->depth, {}});
    if (current->depth == 0) break;
    const NodeState* parent = FindNode(*family, current->parent_id);
    if (parent == nullptr || parent->depth + 1 != current->depth)
      return fallback("missing_or_invalid_parent");
    current = parent;
  }
  if (current == nullptr || current->depth != 0 ||
      current->page_hash != family_key.family_root_hash ||
      path->pages.size() != capability->page_count)
    return fallback("root_lineage");
  std::reverse(path->pages.begin(), path->pages.end());
  path->has_expected_tip = true;
  path->expected_tip = capability->expected_tip;
  *path_digest = capability->canonical_path_digest;
  *evidence_digest = capability->complete_page_evidence_digest;
  *reused = true;
  return true;
}

void CycleStateMachine::TrackCapability(const EvidenceCapabilityRecord& capability) {
  const Bytes key = EncodeEvidenceCapabilityKey(
      EvidenceCapabilityKey{capability.family, capability.canonical_path_digest});
  const auto previous = capabilities_.find(key);
  if (previous != capabilities_.end()) {
    const Bytes previous_tip = EncodeNodeRecordKey(
        NodeRecordKey{previous->second.family, previous->second.expected_tip.node_id});
    auto tips = capability_keys_by_tip_.find(previous_tip);
    if (tips != capability_keys_by_tip_.end()) {
      tips->second.erase(key);
      if (tips->second.empty()) capability_keys_by_tip_.erase(tips);
    }
  }
  capabilities_[key] = capability;
  capability_keys_by_tip_[EncodeNodeRecordKey(
      NodeRecordKey{capability.family, capability.expected_tip.node_id})].insert(key);
}

void CycleStateMachine::EraseCapabilitiesForTip(
    const FamilyKey& family, const Id128& tip,
    std::vector<RecordMutation>* mutations, bool update_memory) {
  const Bytes tip_key = EncodeNodeRecordKey(NodeRecordKey{family, tip});
  const auto indexed = capability_keys_by_tip_.find(tip_key);
  if (indexed == capability_keys_by_tip_.end()) return;
  for (const Bytes& key : indexed->second) {
    if (mutations != nullptr)
      mutations->push_back({RecordKind::kEvidenceCapability, key, true, {}});
    if (update_memory) capabilities_.erase(key);
  }
  if (update_memory) capability_keys_by_tip_.erase(indexed);
}

NodeId CycleStateMachine::FindOnlineNode(const FamilyState& family, const Bytes& page_hash) const {
  const auto iterator = family.live_nodes.find(page_hash);
  return iterator == family.live_nodes.end() ? kInvalidNodeId : iterator->second.online_id;
}

const CycleStateMachine::NodeState* CycleStateMachine::FindNode(const FamilyState& family,
                                                                 const Id128& id) const {
  const auto hash = family.hash_by_id.find(id);
  if (hash == family.hash_by_id.end()) return nullptr;
  const auto node = family.live_nodes.find(hash->second);
  return node == family.live_nodes.end() ? nullptr : &node->second;
}
CycleStateMachine::NodeState* CycleStateMachine::FindNode(FamilyState& family, const Id128& id) {
  return const_cast<NodeState*>(static_cast<const FamilyState&>(family).hash_by_id.count(id) != 0
                                    ? FindNode(static_cast<const FamilyState&>(family), id)
                                    : nullptr);
}

bool CycleStateMachine::NodeMatchesPath(const FamilyState& family,
                                        const NodeState& node,
                                        const PathEvidenceRecord& path,
                                        std::size_t depth) const {
  if (node.depth != depth || depth >= path.pages.size()) return false;
  const NodeState* current = &node;
  for (std::size_t index = depth + 1; index > 0; --index) {
    if (current == nullptr || current->page_hash != path.pages[index - 1].page_hash)
      return false;
    if (index == 1) return current->depth == 0;
    const NodeState* parent = FindNode(family, current->parent_id);
    if (parent == nullptr || parent->depth + 1 != current->depth) return false;
    current = parent;
  }
  return false;
}

int32_t CycleStateMachine::AliveDepth(FamilyState* family,
                                      const PathEvidenceRecord& path,
                                      std::int64_t now,
                                      NodeId* deepest_existing) {
  *deepest_existing = kInvalidNodeId;
  for (std::size_t count = path.pages.size(); count > 0; --count) {
    const auto candidate = family->live_nodes.find(path.pages[count - 1].page_hash);
    if (candidate == family->live_nodes.end()) continue;
    if (!NodeMatchesPath(*family, candidate->second, path, count - 1))
      return std::numeric_limits<std::int32_t>::min();
    *deepest_existing = candidate->second.online_id;
    const std::size_t prefix = family->index.LongestAlivePrefix(candidate->second.online_id, now);
    return prefix == 0 ? -1 : static_cast<int32_t>(prefix - 1);
  }
  return -1;
}

StoreStatus CycleStateMachine::Persist(JournalEntry entry) {
  if (meta_.next_command_ordinal > std::numeric_limits<std::uint32_t>::max())
    return StoreStatus{StoreError::kUnavailable, "deterministic command ordinal exhausted"};
  entry.command_ordinal = static_cast<std::uint32_t>(meta_.next_command_ordinal);
  last_error_.clear();
  StoreStatus status = store_->ApplyLocalBatch(entry);
  if (!status.ok()) {
    pending_index_writes_.clear();
    pending_index_erases_.clear();
    last_error_ = status.detail;
    return status;
  }
  status = store_->ReadMeta(&meta_);
  if (!status.ok()) {
    pending_index_writes_.clear();
    pending_index_erases_.clear();
    last_error_ = status.detail;
    recovery_required_ = true;
    return status;
  }
  for (const Bytes& encoded : pending_index_writes_) {
    if (encoded.empty()) continue;
    ExpiryIndexKey key;
    std::string error;
    if (DecodeExpiryIndexKey(encoded, &key, &error)) {
      expiry_keys_by_family_[FamilyMapKey(key.family)].insert(encoded);
    }
  }
  for (const Bytes& encoded : pending_index_erases_) {
    if (encoded.empty()) continue;
    ExpiryIndexKey key;
    std::string error;
    if (!DecodeExpiryIndexKey(encoded, &key, &error)) continue;
    auto family = expiry_keys_by_family_.find(FamilyMapKey(key.family));
    if (family != expiry_keys_by_family_.end()) family->second.erase(encoded);
  }
  pending_index_writes_.clear();
  pending_index_erases_.clear();
  return status;
}

LookupResult CycleStateMachine::IssueLookup(LookupCommand command) {
  LookupResult result;
  if (recovery_required_) {
    result.result = FsmResult::kUnavailable;
    result.detail = last_error_;
    return result;
  }
  pending_index_writes_.clear();
  pending_index_erases_.clear();
  if (!command.linearizable || !command.leader_known) {
    result.detail = "fresh token requires linearizable leader apply";
    return result;
  }
  if (TtlMillis(command.requested_ttl) == 0) {
    result.result = FsmResult::kInvalidEvidence;
    result.detail = "requested TTL must be explicitly supported";
    return result;
  }
  if (!clock_healthy_ || command.issued_at_ms < 0 || command.issued_at_ms < meta_.last_accepted_wall_time_ms) {
    result.result = FsmResult::kClockUnavailable;
    result.detail = "authoritative time is behind the shard highwater";
    return result;
  }
  const auto existing = operations_.find(OperationMapKey(command.family, command.operation_id));
  if (existing != operations_.end()) {
    if (existing->second.record.token_expired) {
      result.result = existing->second.record.state == OperationState::kTokenIssued
          ? FsmResult::kUnavailable : FsmResult::kExpired;
      result.detail = "previously issued token is expired; no new token is signed";
      result.has_token = false;
      return result;
    }
    return ReadLookup(command);
  }

  Digest path_digest{}, evidence_digest{};
  bool evidence_reused = false;
  if (command.operation_id.empty() ||
      !ResolveEvidence(command.family, command.evidence_capability, command.issued_at_ms,
                       &command.path, &path_digest, &evidence_digest, &evidence_reused,
                       &result)) {
    if (command.operation_id.empty()) result.result = FsmResult::kInvalidEvidence;
    return result;
  }

  FamilyState* family = FindFamily(command.family);
  FamilyFence fence;
  if (family != nullptr) fence = family->fence;
  else {
    fence.data_epoch = meta_.data_epoch;
    fence.family_incarnation = 1;
  }
  if (fence.root_expire_at_highwater_ms > command.issued_at_ms &&
      command.requested_ttl != fence.current_root_locked_ttl) {
    result.result = FsmResult::kTtlConflict;
    result.detail = "active root has a different locked TTL";
    return result;
  }
  if (fence.data_epoch != meta_.data_epoch) {
    result.result = FsmResult::kStaleEpochFence;
    return result;
  }

  LookupToken token;
  token.family = command.family;
  token.operation_id = command.operation_id;
  token.family_incarnation = fence.family_incarnation;
  token.data_epoch = meta_.data_epoch;
  token.canonical_path_digest = path_digest;
  token.complete_page_evidence_digest = evidence_digest;
  token.read_root_generation = fence.current_root_generation;
  token.read_root_expire_at_ms = fence.root_expire_at_highwater_ms;
  token.read_root_locked_ttl = fence.current_root_locked_ttl;
  token.read_root_locked_ttl_ms = fence.current_root_locked_ttl_ms;
  token.requested_ttl = command.requested_ttl;
  token.intent = fence.root_expire_at_highwater_ms <= command.issued_at_ms
                     ? LookupIntent::kCreateNextRoot : LookupIntent::kRenewOrExtend;
  token.read_apply_index = command.apply_index;
  token.issued_at_ms = static_cast<std::uint64_t>(command.issued_at_ms);
  if (!AddTime(token.issued_at_ms, config_.prefill_window_ms, &token.prefill_not_after_ms) ||
      !AddTime(token.issued_at_ms, config_.commit_window_ms, &token.commit_not_after_ms)) {
    result.result = FsmResult::kClockUnavailable;
    result.detail = "token deadline overflow";
    return result;
  }
  if (family != nullptr) {
    NodeId deepest = kInvalidNodeId;
    token.alive_depth = AliveDepth(family, command.path, command.issued_at_ms, &deepest);
    if (token.alive_depth == std::numeric_limits<std::int32_t>::min()) {
      result.result = FsmResult::kEvidenceConflict;
      result.detail = "requested page hash resolves through a different parent path";
      result.alive_depth = -1;
      result.has_token = false;
      return result;
    }
    const auto tip = family->live_nodes.find(command.path.pages.back().page_hash);
    if (tip != family->live_nodes.end() &&
        !NodeMatchesPath(*family, tip->second, command.path, command.path.pages.size() - 1)) {
      result.result = FsmResult::kEvidenceConflict;
      result.detail = "expected tip belongs to a different parent path";
      result.alive_depth = -1;
      result.has_token = false;
      return result;
    }
    if (tip != family->live_nodes.end()) {
      token.has_expected_tip = true;
      token.expected_tip.node_id = tip->second.id;
      token.expected_tip.node_incarnation = tip->second.incarnation;
      token.expected_tip.page_hash = tip->second.page_hash;
      token.expected_tip.depth = tip->second.depth;
    } else {
      result.alive_depth = token.alive_depth;
    }
    token.anchor = RootRef(command.family, fence);
    for (std::size_t count = command.path.pages.size(); count > 0; --count) {
      const auto node = family->live_nodes.find(command.path.pages[count - 1].page_hash);
      if (node != family->live_nodes.end()) {
        token.anchor.node_id = node->second.id;
        token.anchor.node_incarnation = node->second.incarnation;
        token.anchor.page_hash = node->second.page_hash;
        token.anchor.depth = node->second.depth;
        break;
      }
    }
  } else {
    token.alive_depth = -1;
    token.anchor = RootRef(command.family, fence);
  }

  const auto lookup_digest = ComputeLookupInputDigest(
      command.family, command.operation_id, path_digest, evidence_digest,
      command.requested_ttl);
  if (!lookup_digest) {
    result.result = FsmResult::kInvalidEvidence;
    result.detail = "lookup input encoding failed";
    return result;
  }
  std::int64_t prune_barrier = 0;
  if (!AddTime(command.issued_at_ms, config_.retry_window_ms, &prune_barrier) ||
      token.commit_not_after_ms >
          static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) - config_.retry_window_ms) {
    result.result = FsmResult::kClockUnavailable;
    result.detail = "token retention barrier overflow";
    return result;
  }
  prune_barrier = static_cast<std::int64_t>(token.commit_not_after_ms + config_.retry_window_ms);
  fence.max_issued_commit_not_after_ms = std::max(
      fence.max_issued_commit_not_after_ms, static_cast<std::int64_t>(token.commit_not_after_ms));
  fence.prune_barrier_highwater_ms = std::max(fence.prune_barrier_highwater_ms, prune_barrier);
  fence.token_barrier_highwater_ms = std::max(fence.token_barrier_highwater_ms, prune_barrier);
  fence.last_accepted_wall_time_ms = std::max(fence.last_accepted_wall_time_ms, command.issued_at_ms);

  OperationRecord operation;
  operation.state = OperationState::kTokenIssued;
  operation.requested_ttl = command.requested_ttl;
  operation.canonical_lookup_token_payload = EncodeLookupToken(token);
  operation.lookup_input_digest = *lookup_digest;
  operation.receipt_gc_at_ms = prune_barrier;
  operation.token_apply_index = command.apply_index;
  if (operation.canonical_lookup_token_payload.empty()) {
    result.result = FsmResult::kInvalidEvidence;
    result.detail = "lookup token encoding failed";
    return result;
  }
  std::optional<EvidenceCapabilityRecord> issued_capability;
  if (evidence_reused) {
    issued_capability = command.evidence_capability;
  } else if (token.has_expected_tip) {
    EvidenceCapabilityRecord capability;
    capability.family = command.family;
    capability.data_epoch = token.data_epoch;
    capability.family_incarnation = token.family_incarnation;
    capability.root_generation = fence.current_root_generation;
    capability.root_locked_ttl = fence.current_root_locked_ttl;
    capability.expected_tip = token.expected_tip;
    capability.canonical_path_digest = path_digest;
    capability.complete_page_evidence_digest = evidence_digest;
    capability.validated_apply_index = command.apply_index;
    capability.page_count = static_cast<std::uint32_t>(command.path.pages.size());
    issued_capability = std::move(capability);
  }
  if (issued_capability.has_value())
    operation.issued_capability_encoding = EncodeEvidenceCapability(*issued_capability);
  JournalEntry entry;
  entry.apply_index = command.apply_index;
  entry.term = command.term;
  entry.authoritative_time_ms = command.issued_at_ms;
  entry.mutations.push_back({RecordKind::kFamilyFence, EncodeFamilyFenceKey(command.family), false,
                             EncodeFamilyFence(fence)});
  entry.mutations.push_back({RecordKind::kOperation,
                             EncodeOperationRecordKey(OperationRecordKey{command.family, command.operation_id}),
                             false, EncodeOperationRecord(operation)});
  if (issued_capability.has_value() && !evidence_reused) {
    entry.mutations.push_back({RecordKind::kEvidenceCapability,
        EncodeEvidenceCapabilityKey(EvidenceCapabilityKey{
            command.family, issued_capability->canonical_path_digest}), false,
        EncodeEvidenceCapability(*issued_capability)});
  }
  ExpiryIndexKey expiry_key;
  expiry_key.gc_at_ms = prune_barrier;
  expiry_key.type = ExpiryType::kOperation;
  expiry_key.family = command.family;
  expiry_key.object_key = EncodeOperationRecordKey(
      OperationRecordKey{command.family, command.operation_id});
  expiry_key.incarnation = token.anchor.node_incarnation;
  AddIndexMutation(&entry.mutations, expiry_key, fence.current_root_generation,
                   token.data_epoch, command.apply_index);
  if (!AddFenceExpiry(command.family, &fence, &entry.mutations, command.apply_index)) {
    result.result = FsmResult::kClockUnavailable;
    result.detail = "final fence expiry highwater overflow";
    return result;
  }
  entry.mutations.front().value = EncodeFamilyFence(fence);
  const StoreStatus status = Persist(std::move(entry));
  if (!status.ok()) {
    result.result = FsmResult::kUnavailable;
    result.detail = status.detail;
    return result;
  }
  if (family == nullptr) family = &RequireFamily(command.family)->second;
  family->fence = fence;
  operations_[OperationMapKey(command.family, command.operation_id)] =
      OperationStateValue{command.family, operation, token};
  ++operation_counts_by_family_[FamilyMapKey(command.family)];
  if (issued_capability.has_value()) TrackCapability(*issued_capability);
  result.result = FsmResult::kOk;
  result.has_token = true;
  result.token = token;
  result.alive_depth = token.alive_depth;
  result.evidence_capability = std::move(issued_capability);
  return result;
}

LookupResult CycleStateMachine::ReadLookup(LookupCommand command) {
  LookupResult result;
  if (recovery_required_) {
    result.result = FsmResult::kUnavailable;
    result.detail = last_error_;
    return result;
  }
  if (!command.linearizable || !command.leader_known) {
    result.detail = "duplicate lookup lacks a leader read barrier";
    return result;
  }
  if (TtlMillis(command.requested_ttl) == 0) {
    result.result = FsmResult::kInvalidEvidence;
    result.detail = "requested TTL must be explicitly supported";
    return result;
  }
  if (!clock_healthy_ || command.issued_at_ms < meta_.last_accepted_wall_time_ms) {
    result.result = FsmResult::kClockUnavailable;
    return result;
  }
  const auto existing = operations_.find(OperationMapKey(command.family, command.operation_id));
  if (existing == operations_.end()) {
    result.detail = "first lookup must use replicated apply";
    return result;
  }
  if (existing->second.record.token_expired) {
    result.result = existing->second.record.state == OperationState::kTokenIssued
        ? FsmResult::kUnavailable : FsmResult::kExpired;
    result.detail = "read barrier cannot revive an expired token";
    result.has_token = false;
    return result;
  }
  if (command.apply_index < existing->second.token.read_apply_index) {
    result.detail = "read barrier is behind token issuance";
    return result;
  }
  Digest path_digest{}, evidence_digest{};
  bool evidence_reused = false;
  bool capability_history_required = false;
  bool operation_bound_capability = false;
  if (command.evidence_capability.has_value() && command.path.pages.empty() &&
      existing->second.record.canonical_lookup_token_payload ==
          EncodeLookupToken(existing->second.token)) {
    capability_history_required = true;
    const EvidenceCapabilityRecord& capability = *command.evidence_capability;
    operation_bound_capability = HasOperationCapabilityEncoding(
        existing->second.record, EncodeEvidenceCapability(capability));
    const LookupToken& token = existing->second.token;
    const NodeRefRecord& tip = token.expected_tip;
    const bool matches_token =
        capability.schema_version == 1 &&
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
    const auto replay_digest = matches_token ? ComputeLookupInputDigest(
        command.family, command.operation_id, capability.canonical_path_digest,
        capability.complete_page_evidence_digest, command.requested_ttl) : std::nullopt;
    // Read replay is authorized by this operation's exact persisted
    // capability history, not its mutable latest-value capability slot.
    if (replay_digest && *replay_digest == existing->second.record.lookup_input_digest &&
        existing->second.record.requested_ttl == command.requested_ttl &&
        operation_bound_capability) {
      path_digest = capability.canonical_path_digest;
      evidence_digest = capability.complete_page_evidence_digest;
      evidence_reused = true;
    }
  }
  if (!evidence_reused &&
      !ResolveEvidence(command.family, command.evidence_capability, command.issued_at_ms,
                       &command.path, &path_digest, &evidence_digest, &evidence_reused,
                       &result))
    return result;
  const auto input = ComputeLookupInputDigest(
      command.family, command.operation_id, path_digest, evidence_digest,
      command.requested_ttl);
  bool same_input = input && existing->second.record.lookup_input_digest == *input;
  if (!same_input && !evidence_reused) {
    const auto legacy = ComputeLookupInputDigest(command.family, command.operation_id,
                                                  command.path, command.requested_ttl);
    same_input = legacy && existing->second.record.lookup_input_digest == *legacy;
  }
  const bool same_token_evidence =
      existing->second.token.canonical_path_digest == path_digest &&
      existing->second.token.complete_page_evidence_digest == evidence_digest &&
      existing->second.record.requested_ttl == command.requested_ttl;
  if (capability_history_required && evidence_reused && same_token_evidence &&
      !operation_bound_capability) {
    result.result = FsmResult::kInvalidEvidence;
    result.evidence_fallback_required = true;
    result.has_token = false;
    result.detail = "evidence capability rejected (operation_capability_origin); "
                    "retry with complete page evidence";
    return result;
  }
  if ((!same_input && !(evidence_reused && same_token_evidence)) || !same_token_evidence) {
    result.result = FsmResult::kOperationIdConflict;
    result.detail = "lookup retry has different input";
    return result;
  }
  result.result = FsmResult::kOk;
  result.has_token = true;
  result.token = existing->second.token;
  result.alive_depth = result.token.alive_depth;
  if (evidence_reused) result.evidence_capability = command.evidence_capability;
  return result;
}

FsmResult CycleStateMachine::AdvanceDataEpoch(const EpochCommand& command) {
  if (recovery_required_) return FsmResult::kUnavailable;
  pending_index_writes_.clear();
  pending_index_erases_.clear();
  if (command.expected_epoch != meta_.data_epoch) return FsmResult::kStaleEpochFence;
  if (!clock_healthy_ || command.now_ms < meta_.last_accepted_wall_time_ms || command.expected_epoch == std::numeric_limits<std::uint64_t>::max())
    return FsmResult::kClockUnavailable;
  const std::uint64_t next = command.expected_epoch + 1;
  JournalEntry entry;
  entry.apply_index = command.apply_index;
  entry.term = command.term;
  entry.authoritative_time_ms = command.now_ms;
  entry.data_epoch = next;
  std::map<std::string, FamilyFence> changed;
  for (const auto& item : families_) {
    FamilyFence fence = item.second.fence;
    fence.data_epoch = next;
    fence.last_accepted_wall_time_ms = std::max(fence.last_accepted_wall_time_ms, command.now_ms);
    changed.emplace(item.first, fence);
    entry.mutations.push_back({RecordKind::kFamilyFence, EncodeFamilyFenceKey(item.second.key), false,
                               EncodeFamilyFence(fence)});
  }
  for (const auto& queue : expiry_keys_by_family_) {
    for (const Bytes& encoded : queue.second) {
      Bytes raw;
      const StoreStatus loaded = store_->ReadRecord(RecordKind::kExpiryIndex, encoded, &raw);
      if (!loaded.ok()) return FsmResult::kUnavailable;
      ExpiryIndex index;
      std::string error;
      if (!DecodeExpiryIndex(raw, &index, &error)) return FsmResult::kUnavailable;
      index.data_epoch = next;
      index.object_apply_index = command.apply_index;
      entry.mutations.push_back({RecordKind::kExpiryIndex, encoded, false, EncodeExpiryIndex(index)});
      pending_index_writes_.push_back(encoded);
    }
  }
  const StoreStatus status = Persist(std::move(entry));
  if (!status.ok()) return FsmResult::kUnavailable;
  for (auto& item : families_) item.second.fence = changed.at(item.first);
  return FsmResult::kEpochAdvanced;
}

LookupResult CycleStateMachine::LookupForTest(const FamilyKey& family,
                                               const std::string& operation_id) const {
  LookupResult result;
  const auto operation = operations_.find(OperationMapKey(family, operation_id));
  if (operation == operations_.end()) return result;
  if (operation->second.record.token_expired) {
    result.result = operation->second.record.state == OperationState::kTokenIssued
        ? FsmResult::kUnavailable : FsmResult::kExpired;
    result.has_token = false;
    return result;
  }
  result.result = FsmResult::kOk;
  result.has_token = true;
  result.token = operation->second.token;
  result.alive_depth = result.token.alive_depth;
  return result;
}

CommitReceiptRecord CycleStateMachine::ReceiptForTest(const FamilyKey& family,
                                                       const std::string& operation_id,
                                                       bool* found) const {
  if (found != nullptr) *found = false;
  const auto operation = operations_.find(OperationMapKey(family, operation_id));
  if (operation == operations_.end() || !operation->second.record.has_final_receipt) return {};
  if (found != nullptr) *found = true;
  return operation->second.record.final_receipt;
}

ShardMeta CycleStateMachine::MetaForTest() const { return meta_; }
const std::string& CycleStateMachine::LastErrorForTest() const { return last_error_; }

FsmProjection CycleStateMachine::ProjectionForTest(const FamilyKey& family_key) const {
  FsmProjection projection;
  projection.meta = meta_;
  projection.clock_healthy = clock_healthy_;
  const FamilyState* family = FindFamily(family_key);
  if (family == nullptr) return projection;
  projection.present = true;
  projection.fence = family->fence;
  const auto path_of = [family, this](const NodeState& node) {
    std::vector<Bytes> path;
    const NodeState* current = &node;
    for (std::size_t steps = 0; current != nullptr && steps <= node.depth; ++steps) {
      path.push_back(current->page_hash);
      if (current->depth == 0) break;
      current = FindNode(*family, current->parent_id);
    }
    std::reverse(path.begin(), path.end());
    return path;
  };
  for (const auto& item : family->live_nodes) {
    projection.nodes.push_back(FsmNodeProjection{path_of(item.second),
        item.second.birth_apply_index, item.second.birth_command_ordinal});
  }
  if (family->live_nodes.empty()) {
    // The durable graph materializes the root only on its first positive lease;
    // S0 models this same conceptual root eagerly in its constructor/reset.
    projection.nodes.push_back(FsmNodeProjection{{family_key.family_root_hash}, 0, 0});
  }
  for (const auto& item : family->leases) {
    const NodeState* tip = FindNode(*family, item.second.tip_node_id);
    // S0 retains a relative tip path string even after deleting that node while
    // C++ retains only the stable tip identity. Missing tips use the shared
    // differential marker rather than silently dropping audit leases.
    projection.leases.push_back(FsmLeaseProjection{
        tip == nullptr ? std::vector<Bytes>{} : path_of(*tip), item.second});
  }
  for (const auto& item : operations_) {
    if (EncodeFamilyKey(item.second.family) != EncodeFamilyKey(family_key)) continue;
    const bool has_issued_token = !item.second.record.token_expired;
    projection.operations.push_back(FsmOperationProjection{item.second.record, item.second.token,
                                                            has_issued_token});
  }
  const auto path_less = [](const std::vector<Bytes>& left, const std::vector<Bytes>& right) {
    return left < right;
  };
  std::sort(projection.nodes.begin(), projection.nodes.end(),
            [&](const auto& left, const auto& right) { return path_less(left.path, right.path); });
  std::sort(projection.leases.begin(), projection.leases.end(),
            [&](const auto& left, const auto& right) { return path_less(left.tip_path, right.tip_path); });
  std::sort(projection.operations.begin(), projection.operations.end(),
            [](const auto& left, const auto& right) {
              return left.token.operation_id < right.token.operation_id;
            });
  return projection;
}

StoreStatus CycleStateMachine::CorruptDeleteNodeForTest(const FamilyKey& family_key,
                                                         const Bytes& page_hash) {
  FamilyState* family = FindFamily(family_key);
  if (family == nullptr) return StoreStatus{StoreError::kInvalidArgument, "missing fault-injection family"};
  const auto found = family->live_nodes.find(page_hash);
  if (found == family->live_nodes.end() || found->second.depth == 0 ||
      found->second.child_count != 0)
    return StoreStatus{StoreError::kInvalidArgument, "fault injection requires a non-root leaf"};
  const NodeState node = found->second;
  NodeState* parent = FindNode(*family, node.parent_id);
  if (parent == nullptr || parent->child_count == 0)
    return StoreStatus{StoreError::kCorruption, "fault injection parent is inconsistent"};
  JournalEntry entry;
  entry.apply_index = meta_.last_applied_index + 1;
  entry.mutations.push_back({RecordKind::kNode,
      EncodeNodeRecordKey(NodeRecordKey{family_key, node.id}), true, {}});
  entry.mutations.push_back({RecordKind::kNodeUniqueIndex,
      EncodeNodeUniqueKey(NodeUniqueKey{family_key, page_hash}), true, {}});
  NodeRecord parent_record;
  const Bytes parent_key = EncodeNodeRecordKey(NodeRecordKey{family_key, parent->id});
  Bytes encoded_parent;
  StoreStatus status = store_->ReadRecord(RecordKind::kNode, parent_key, &encoded_parent);
  if (!status.ok()) return status;
  std::string error;
  if (!DecodeNodeRecord(encoded_parent, &parent_record, &error))
    return StoreStatus{StoreError::kCorruption, error};
  --parent_record.child_count;
  entry.mutations.push_back({RecordKind::kNode, parent_key, false, EncodeNodeRecord(parent_record)});
  status = Persist(std::move(entry));
  if (!status.ok()) return status;
  if (!family->index.PruneLeaf(node.online_id, node.online_incarnation))
    return StoreStatus{StoreError::kCorruption, "online fault injection prune failed"};
  // Mirror S0's direct `del nodes[path]`: independent historical leases remain
  // and still cover the root, while a token naming the old anchor incarnation
  // must fail closed instead of pretending the node exists.
  for (const auto& lease : family->leases) {
    family->index.ApplyPathMax(family->index.root(),
        PathMark{lease.second.expire_at_ms, lease.second.root_generation, lease.second.apply_index});
  }
  --parent->child_count;
  family->live_nodes.erase(page_hash);
  family->online_by_id.erase(node.id);
  family->hash_by_id.erase(node.id);
  return {};
}

StoreStatus CycleStateMachine::ReadExpiryForTest(std::int64_t now_ms, std::size_t limit,
                                                  std::vector<StoredRecord>* records) const {
  return store_->ReadExpiryDueBatch(now_ms, limit, records);
}

StoreStatus CycleStateMachine::CheckpointForTest(const std::string& path, CheckpointInfo* info) {
  return store_->CreateCheckpoint(path, info);
}

bool CycleStateMachine::ValidateInvariantsForTest() const {
  for (const auto& item : families_) {
    if (!item.second.index.ValidateInvariants()) return false;
    for (const auto& node : item.second.live_nodes) {
      if (!item.second.index.contains(node.second.online_id)) return false;
    }
    for (const auto& lease : item.second.leases) {
      const auto tip = item.second.online_by_id.find(lease.second.tip_node_id);
      if (tip == item.second.online_by_id.end()) continue;
      const Cover cover = item.second.index.PointQuery(tip->second);
      if (cover.expire_at < lease.second.expire_at_ms) return false;
    }
  }
  return true;
}

const char* FsmResultName(FsmResult result) {
  switch (result) {
    case FsmResult::kOk: return "ok";
    case FsmResult::kRootCycleCreated: return "root_cycle_created";
    case FsmResult::kPathCoverageCreated: return "path_coverage_created";
    case FsmResult::kRenewed: return "renewed";
    case FsmResult::kConflict: return "conflict";
    case FsmResult::kExpired: return "expired";
    case FsmResult::kStaleLookupToken: return "stale_lookup_token";
    case FsmResult::kOperationIdConflict: return "operation_id_conflict";
    case FsmResult::kEvidenceConflict: return "evidence_conflict";
    case FsmResult::kTtlConflict: return "ttl_conflict";
    case FsmResult::kInvalidEvidence: return "invalid_evidence";
    case FsmResult::kClockUnavailable: return "clock_unavailable";
    case FsmResult::kUnavailable: return "unavailable";
    case FsmResult::kStaleEpochFence: return "stale_epoch_fence";
    case FsmResult::kEpochAdvanced: return "epoch_advanced";
    case FsmResult::kBarrierHeld: return "barrier_held";
    case FsmResult::kCollected: return "collected";
    case FsmResult::kFenceDropped: return "fence_dropped";
  }
  return "unknown";
}

}  // namespace dfkv::cyclestore
