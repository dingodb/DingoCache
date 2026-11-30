#pragma once

#include "cyclestore/coverage_index.h"
#include "cyclestore/store.h"

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace dfkv::cyclestore {

enum class FsmResult : std::uint32_t {
  kOk = 1,
  kRootCycleCreated = 2,
  kPathCoverageCreated = 3,
  kRenewed = 4,
  kConflict = 10,
  kExpired = 11,
  kStaleLookupToken = 12,
  kOperationIdConflict = 13,
  kEvidenceConflict = 14,
  kTtlConflict = 15,
  kInvalidEvidence = 16,
  kClockUnavailable = 17,
  kUnavailable = 18,
  kStaleEpochFence = 19,
  kEpochAdvanced = 20,
  kBarrierHeld = 21,
  kCollected = 22,
  kFenceDropped = 23,
};

enum class LookupIntent : std::uint8_t {
  kUnspecified = 0,
  kRenewOrExtend = 1,
  kCreateNextRoot = 2,
};

struct LookupToken {
  FamilyKey family;
  std::string operation_id;
  std::uint64_t family_incarnation = 0;
  std::uint64_t data_epoch = 0;
  Digest canonical_path_digest{};
  Digest complete_page_evidence_digest{};
  std::uint64_t read_root_generation = 0;
  std::int64_t read_root_expire_at_ms = 0;
  TtlClass read_root_locked_ttl = TtlClass::kUnspecified;
  std::uint64_t read_root_locked_ttl_ms = 0;
  TtlClass requested_ttl = TtlClass::kUnspecified;
  LookupIntent intent = LookupIntent::kUnspecified;
  bool has_expected_tip = false;
  NodeRefRecord expected_tip;
  NodeRefRecord anchor;
  std::uint64_t read_apply_index = 0;
  std::uint64_t issued_at_ms = 0;
  std::uint64_t prefill_not_after_ms = 0;
  std::uint64_t commit_not_after_ms = 0;
  std::int32_t alive_depth = -1;
};

struct LookupCommand {
  FamilyKey family;
  std::string operation_id;
  PathEvidenceRecord path;
  std::optional<EvidenceCapabilityRecord> evidence_capability;
  TtlClass requested_ttl = TtlClass::kUnspecified;
  std::uint64_t apply_index = 0;
  std::uint64_t term = 0;
  std::int64_t issued_at_ms = 0;
  bool linearizable = true;
  bool leader_known = true;
};

struct LookupResult {
  FsmResult result = FsmResult::kUnavailable;
  bool has_token = false;
  LookupToken token;
  std::int32_t alive_depth = -1;
  std::string detail;
  bool shadow_only = true;
  bool no_replication = true;
  std::optional<EvidenceCapabilityRecord> evidence_capability;
  bool evidence_fallback_required = false;
};

struct CommitCommand {
  Bytes canonical_lookup_token;
  PathEvidenceRecord path;
  std::optional<EvidenceCapabilityRecord> evidence_capability;
  std::uint64_t prefill_completed_at_ms = 0;
  std::uint64_t apply_index = 0;
  std::uint64_t term = 0;
  std::int64_t accepted_at_ms = 0;
};

struct CommitResult {
  CommitReceiptRecord receipt;
  FsmResult result = FsmResult::kUnavailable;
  bool receipt_replayed = false;
  bool shadow_only = true;
  bool no_replication = true;
  std::string detail;
  std::optional<EvidenceCapabilityRecord> evidence_capability;
  bool evidence_fallback_required = false;
};

struct EpochCommand {
  std::uint64_t expected_epoch = 0;
  std::uint64_t apply_index = 0;
  std::uint64_t term = 0;
  std::int64_t now_ms = 0;
};

struct GcCommand {
  FamilyKey family;
  bool drop_fence = false;
  std::uint32_t batch_limit = 64;
  std::uint64_t apply_index = 0;
  std::uint64_t term = 0;
  std::int64_t now_ms = 0;
};

struct FsmConfig {
  std::uint64_t prefill_window_ms = 60000;
  std::uint64_t commit_window_ms = 120000;
  std::uint64_t retry_window_ms = 300000;
};

Bytes EncodeLookupToken(const LookupToken& token);
bool DecodeLookupToken(const Bytes& encoded, LookupToken* token, std::string* error);
Digest ComputeReceiptDigest(const CommitReceiptRecord& receipt);

struct FsmNodeProjection {
  std::vector<Bytes> path;
  std::uint64_t birth_apply_index = 0;
  std::uint32_t birth_command_ordinal = 0;
};

struct FsmLeaseProjection {
  std::vector<Bytes> tip_path;
  LeaseRecord record;
};

struct FsmOperationProjection {
  OperationRecord record;
  LookupToken token;
  bool has_issued_token = false;
};

struct FsmProjection {
  bool present = false;
  bool clock_healthy = true;
  FamilyFence fence;
  ShardMeta meta;
  std::vector<FsmNodeProjection> nodes;
  std::vector<FsmLeaseProjection> leases;
  std::vector<FsmOperationProjection> operations;
};

class CycleStateMachine {
 public:
  static StoreStatus Open(std::unique_ptr<Store> store, FsmConfig config,
                          std::unique_ptr<CycleStateMachine>* output);

  LookupResult IssueLookup(LookupCommand command);
  // Duplicate-only read path. The caller must supply a verified applied read
  // point; no deadlines or records are written and first issuance never uses it.
  LookupResult ReadLookup(LookupCommand command);
  CommitResult ApplyCommit(CommitCommand command);
  FsmResult AdvanceDataEpoch(const EpochCommand& command);
  FsmResult Collect(const GcCommand& command);

  LookupResult LookupForTest(const FamilyKey& family, const std::string& operation_id) const;
  CommitReceiptRecord ReceiptForTest(const FamilyKey& family,
                                     const std::string& operation_id,
                                     bool* found) const;
  ShardMeta MetaForTest() const;
  const std::map<Bytes, EvidenceCapabilityRecord>& CapabilitiesForTest() const {
    return capabilities_;
  }
  const std::string& LastErrorForTest() const;
  FsmProjection ProjectionForTest(const FamilyKey& family) const;
  StoreStatus ReadExpiryForTest(std::int64_t now_ms, std::size_t limit,
                                std::vector<StoredRecord>* records) const;
  StoreStatus CheckpointForTest(const std::string& path, CheckpointInfo* info);
  // Explicit differential-fault injection, mirroring S0's direct del nodes[path].
  StoreStatus CorruptDeleteNodeForTest(const FamilyKey& family, const Bytes& page_hash);
  bool ValidateInvariantsForTest() const;
  void SetClockHealthyForTest(bool healthy) { clock_healthy_ = healthy; }

 private:
  struct NodeState {
    Id128 id{};
    Id128 incarnation{};
    Bytes page_hash;
    Id128 parent_id{};
    std::uint32_t depth = 0;
    std::uint64_t child_count = 0;
    Digest path_digest{};
    NodeId online_id = kInvalidNodeId;
    std::uint64_t online_incarnation = 0;
    std::uint64_t birth_apply_index = 0;
    std::uint32_t birth_command_ordinal = 0;
  };

  struct FamilyState {
    explicit FamilyState(FamilyKey identity) : key(std::move(identity)) {}
    FamilyKey key;
    FamilyFence fence;
    CoverageIndex index;
    std::map<Bytes, NodeState> live_nodes;
    std::map<Id128, LeaseRecord> leases;
    std::map<Id128, NodeId> online_by_id;
    std::map<Id128, Bytes> hash_by_id;
  };

  struct OperationStateValue {
    FamilyKey family;
    OperationRecord record;
    LookupToken token;
  };

  CycleStateMachine(std::unique_ptr<Store> store, FsmConfig config);
  StoreStatus Recover();
  FamilyState* FindFamily(const FamilyKey& family);
  const FamilyState* FindFamily(const FamilyKey& family) const;
  std::map<std::string, FamilyState>::iterator RequireFamily(const FamilyKey& family);
  NodeRefRecord RootRef(const FamilyKey& family, const FamilyFence& fence) const;
  bool ValidateEvidence(const FamilyKey& family, const PathEvidenceRecord& path,
                        Digest* path_digest, Digest* evidence_digest,
                        LookupResult* failure) const;
  bool ResolveEvidence(const FamilyKey& family,
                       const std::optional<EvidenceCapabilityRecord>& capability,
                       std::int64_t authoritative_now_ms, PathEvidenceRecord* path,
                       Digest* path_digest, Digest* evidence_digest, bool* reused,
                       LookupResult* failure);
  static bool HasOperationCapabilityEncoding(const OperationRecord& operation,
                                             const Bytes& capability_encoding);
  void TrackCapability(const EvidenceCapabilityRecord& capability);
  void EraseCapabilitiesForTip(const FamilyKey& family, const Id128& tip,
                               std::vector<RecordMutation>* mutations,
                               bool update_memory);
  bool NodeMatchesPath(const FamilyState& family, const NodeState& node,
                       const PathEvidenceRecord& path, std::size_t depth) const;
  int32_t AliveDepth(FamilyState* family, const PathEvidenceRecord& path,
                     std::int64_t now, NodeId* deepest_existing);
  NodeId FindOnlineNode(const FamilyState& family, const Bytes& page_hash) const;
  const NodeState* FindNode(const FamilyState& family, const Id128& id) const;
  NodeState* FindNode(FamilyState& family, const Id128& id);
  bool EnsureTokenCurrent(const LookupToken& token, LookupResult* failure) const;
  void AddIndexMutation(std::vector<RecordMutation>* mutations, const ExpiryIndexKey& key,
                        std::uint64_t generation, std::uint64_t epoch,
                        std::uint64_t apply_index);
  bool AddFenceExpiry(const FamilyKey& family, FamilyFence* fence,
                      std::vector<RecordMutation>* mutations,
                      std::uint64_t apply_index);
  StoreStatus Persist(JournalEntry entry);

  std::unique_ptr<Store> store_;
  FsmConfig config_;
  ShardMeta meta_;
  bool clock_healthy_ = true;
  bool recovery_required_ = false;  // Latched only after durable-but-underived apply.
  std::map<std::string, std::set<Bytes>> expiry_keys_by_family_;
  std::map<std::string, std::size_t> operation_counts_by_family_;
  Bytes gc_cursor_;  // Performance-only scan cursor; records remain the durable truth.
  std::vector<Bytes> pending_index_writes_;
  std::vector<Bytes> pending_index_erases_;
  std::string last_error_;
  std::map<std::string, FamilyState> families_;
  std::map<std::string, OperationStateValue> operations_;
  std::map<Bytes, EvidenceCapabilityRecord> capabilities_;
  std::map<Bytes, std::set<Bytes>> capability_keys_by_tip_;
};

const char* FsmResultName(FsmResult result);

}  // namespace dfkv::cyclestore
