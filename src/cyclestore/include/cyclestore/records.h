#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace dfkv::cyclestore {

using Bytes = std::vector<std::uint8_t>;
using Id128 = std::array<std::uint8_t, 16>;
using Digest = std::array<std::uint8_t, 32>;

inline constexpr std::uint32_t kRecordSchemaVersion = 1;

enum class TtlClass : std::uint8_t {
  kUnspecified = 0,
  k5m = 1,
  k1h = 2,
};

enum class RecordKind : std::uint8_t {
  kShardMeta = 1,
  kCheckpoint = 2,
  kFamilyFence = 3,
  kNode = 4,
  kNodeUniqueIndex = 5,
  kLease = 6,
  kOperation = 7,
  kExpiryIndex = 8,
  kEvidenceCapability = 9,
};

enum class RecoveryState : std::uint8_t {
  kRecovering = 0,
  kReady = 1,
  kUnavailable = 2,
};

enum class OperationState : std::uint8_t {
  kTokenIssued = 1,
  kFinal = 2,
};

enum class ExpiryType : std::uint8_t {
  kLease = 1,
  kNode = 2,
  kOperation = 3,
  kFence = 4,
};

struct FamilyKey {
  std::string scope_id;
  std::string cache_domain_id;
  Bytes family_root_hash;
};

struct NodeRecordKey {
  FamilyKey family;
  Id128 node_id{};
};

struct NodeUniqueKey {
  FamilyKey family;
  Bytes page_hash;
};

struct LeaseRecordKey {
  FamilyKey family;
  Id128 lease_id{};
};

struct OperationRecordKey {
  FamilyKey family;
  std::string operation_id;
};

struct ExpiryIndexKey {
  std::int64_t gc_at_ms = 0;
  ExpiryType type = ExpiryType::kLease;
  FamilyKey family;
  Bytes object_key;
  Id128 incarnation{};
};

struct ShardMeta {
  std::uint64_t last_applied_index = 0;
  std::uint64_t last_applied_term = 0;
  std::uint64_t data_epoch = 1;
  std::int64_t last_accepted_wall_time_ms = 0;
  std::uint64_t next_command_ordinal = 1;
  std::uint64_t next_node_ordinal = 1;
  std::uint64_t next_lease_ordinal = 1;
  RecoveryState recovery_state = RecoveryState::kRecovering;
};

struct CheckpointManifestEntry {
  std::string path;
  std::uint64_t size_bytes = 0;
  Digest sha256{};
};

struct Checkpoint {
  std::uint64_t shard_id = 0;
  std::uint64_t data_epoch = 0;
  std::uint64_t last_included_index = 0;
  std::uint64_t last_included_term = 0;
  std::int64_t last_accepted_wall_time_ms = 0;
  std::vector<CheckpointManifestEntry> manifest;
  std::uint64_t graph_highwater = 0;
  std::uint64_t lease_highwater = 0;
  std::uint64_t fence_highwater = 0;
  std::uint64_t token_highwater = 0;
  std::uint64_t receipt_highwater = 0;
  std::int64_t prune_highwater_ms = 0;
  Digest index_rebuild_digest{};
};

struct FamilyFence {
  std::uint64_t data_epoch = 1;
  std::uint64_t family_incarnation = 1;
  std::uint64_t current_root_generation = 0;
  std::uint64_t highest_generation = 0;
  TtlClass current_root_locked_ttl = TtlClass::kUnspecified;
  std::uint64_t current_root_locked_ttl_ms = 0;
  std::int64_t root_expire_at_highwater_ms = 0;
  std::uint64_t last_commit_seq = 0;
  std::int64_t last_accepted_wall_time_ms = 0;
  std::int64_t max_issued_commit_not_after_ms = 0;
  std::int64_t token_barrier_highwater_ms = 0;
  std::int64_t receipt_barrier_highwater_ms = 0;
  std::int64_t lease_barrier_highwater_ms = 0;
  std::int64_t prune_barrier_highwater_ms = 0;
  std::int64_t final_fence_gc_at_ms = 0;
};

struct NodeRecord {
  Id128 node_incarnation{};
  Bytes page_hash;
  Id128 parent_node_id{};
  Id128 parent_incarnation{};
  std::uint32_t depth = 0;
  Digest family_id{};
  std::uint64_t child_count = 0;
  std::uint64_t birth_apply_index = 0;
  std::uint64_t birth_data_epoch = 0;
  std::uint64_t birth_family_incarnation = 0;
  std::uint32_t birth_command_ordinal = 0;
  Digest path_digest{};
  std::uint8_t prune_state = 0;
  std::int64_t node_gc_at_ms = 0;
};

struct NodeUniqueIndex {
  Id128 node_id{};
  Id128 node_incarnation{};
  Id128 parent_node_id{};
  Digest family_id{};
  Digest path_digest{};
};

struct LeaseRecord {
  std::uint64_t root_generation = 0;
  TtlClass root_locked_ttl = TtlClass::kUnspecified;
  std::uint64_t root_locked_ttl_ms = 0;
  Id128 tip_node_id{};
  Id128 tip_node_incarnation{};
  Digest path_digest{};
  std::int64_t expire_at_ms = 0;
  std::int64_t accepted_at_ms = 0;
  std::uint64_t apply_index = 0;
  std::int64_t lease_gc_at_ms = 0;
};

struct CommitReceiptRecord {
  std::uint32_t outcome = 0;
  bool logical_commit_applied = false;
  bool billing_eligible_for_new_cycle = false;
  std::uint64_t root_generation = 0;
  std::uint64_t observed_current_generation = 0;
  std::uint64_t accepted_at_ms = 0;
  std::uint64_t apply_index = 0;
  TtlClass locked_ttl = TtlClass::kUnspecified;
  Id128 lease_id{};
  std::int64_t lease_expire_at_ms = 0;
  std::uint32_t new_node_count = 0;
  Digest path_digest{};
  Digest receipt_digest{};
};

struct OperationRecord {
  OperationState state = OperationState::kTokenIssued;
  TtlClass requested_ttl = TtlClass::kUnspecified;
  Bytes canonical_lookup_token_payload;
  Bytes token_auth;
  std::uint32_t auth_key_id = 0;
  Digest lookup_input_digest{};
  Digest commit_input_digest{};
  // Absent in legacy values (false). New FINAL records bind the compact digest
  // independently of transport form, preserving genuine mutation conflicts.
  bool commit_input_semantic_v2 = false;
  // Canonical values issued with this operation's token or returned/persisted
  // with its FINAL. They retain historical replay identity independently of
  // the mutable latest-value capability slot. Empty means absent.
  Bytes issued_capability_encoding;
  Bytes final_capability_encoding;
  bool has_final_receipt = false;
  CommitReceiptRecord final_receipt;
  std::int64_t receipt_final_state_at_ms = 0;
  std::int64_t receipt_gc_at_ms = 0;
  std::uint64_t token_apply_index = 0;
  bool token_expired = false;  // FINAL receipts may outlive their issuance token.
};

struct ExpiryIndex {
  std::uint64_t generation = 0;
  std::uint64_t data_epoch = 0;
  std::int64_t expected_gc_at_ms = 0;
  std::uint64_t object_apply_index = 0;
};

struct BirthIdentity {
  std::uint64_t data_epoch = 0;
  std::uint64_t family_incarnation = 0;
  std::uint64_t apply_index = 0;
  std::uint32_t command_ordinal = 0;
};

struct PageEvidenceRecord {
  Bytes page_hash;
  std::uint32_t depth = 0;
  Bytes physical_evidence_digest;
};

struct NodeRefRecord {
  Id128 node_id{};
  Id128 node_incarnation{};
  Bytes page_hash;
  std::uint32_t depth = 0;
};

struct PathEvidenceRecord {
  std::vector<PageEvidenceRecord> pages;
  bool has_expected_tip = false;
  NodeRefRecord expected_tip;
};

struct EvidenceCapabilityKey {
  FamilyKey family;
  Digest canonical_path_digest{};
};

// Durable proof that this server validated one complete, still materialized
// path. The client may echo it, but it is never itself validation authority.
struct EvidenceCapabilityRecord {
  std::uint32_t schema_version = 1;
  FamilyKey family;
  std::uint64_t data_epoch = 0;
  std::uint64_t family_incarnation = 0;
  std::uint64_t root_generation = 0;
  TtlClass root_locked_ttl = TtlClass::kUnspecified;
  NodeRefRecord expected_tip;
  Digest canonical_path_digest{};
  Digest complete_page_evidence_digest{};
  std::uint64_t validated_apply_index = 0;
  std::uint32_t page_count = 0;
};

struct FinalFenceResetGuard {
  std::int64_t authoritative_now_ms = 0;
  bool no_leases = false;
  bool no_issued_tokens = false;
  bool no_final_receipts = false;
  bool root_only_graph = false;
};

// SHA-256 and CRC-independent canonical primitives. Digests never use protobuf
// serialization bytes as their canonical representation.
Digest Sha256(const std::uint8_t* data, std::size_t size);
Digest Sha256(const Bytes& data);
std::string HexDigest(const Digest& digest);
std::optional<Digest> ComputeFamilyId(const FamilyKey& family);
std::optional<Digest> ComputeNodePathDigest(const Digest& parent_path_digest,
                                            const Bytes& page_hash);

Bytes EncodeFamilyKey(const FamilyKey& family);
bool DecodeFamilyKey(const Bytes& encoded, FamilyKey* family, std::string* error);

Bytes EncodeShardMetaKey();
Bytes EncodeCheckpointKey(std::uint64_t snapshot_index);
Bytes EncodeCheckpointLatestKey();
Bytes EncodeFamilyFenceKey(const FamilyKey& family);
Bytes EncodeNodeRecordKey(const NodeRecordKey& key);
Bytes EncodeNodeUniqueKey(const NodeUniqueKey& key);
Bytes EncodeLeaseRecordKey(const LeaseRecordKey& key);
Bytes EncodeOperationRecordKey(const OperationRecordKey& key);
Bytes EncodeExpiryIndexKey(const ExpiryIndexKey& key);
Bytes EncodeEvidenceCapabilityKey(const EvidenceCapabilityKey& key);

bool DecodeCheckpointKey(const Bytes& encoded, std::uint64_t* snapshot_index,
                         std::string* error);
bool DecodeFamilyFenceKey(const Bytes& encoded, FamilyKey* family,
                          std::string* error);
bool DecodeNodeRecordKey(const Bytes& encoded, NodeRecordKey* key,
                         std::string* error);
bool DecodeNodeUniqueKey(const Bytes& encoded, NodeUniqueKey* key,
                         std::string* error);
bool DecodeLeaseRecordKey(const Bytes& encoded, LeaseRecordKey* key,
                          std::string* error);
bool DecodeOperationRecordKey(const Bytes& encoded, OperationRecordKey* key,
                              std::string* error);
bool DecodeExpiryIndexKey(const Bytes& encoded, ExpiryIndexKey* key,
                          std::string* error);
bool DecodeEvidenceCapabilityKey(const Bytes& encoded, EvidenceCapabilityKey* key,
                                 std::string* error);

Bytes EncodeShardMeta(const ShardMeta& record);
Bytes EncodeCheckpoint(const Checkpoint& record);
Bytes EncodeFamilyFence(const FamilyFence& record);
Bytes EncodeNodeRecord(const NodeRecord& record);
Bytes EncodeNodeUniqueIndex(const NodeUniqueIndex& record);
Bytes EncodeLeaseRecord(const LeaseRecord& record);
Bytes EncodeOperationRecord(const OperationRecord& record);
Bytes EncodeExpiryIndex(const ExpiryIndex& record);
Bytes EncodeEvidenceCapability(const EvidenceCapabilityRecord& record);
bool SameEvidenceCapability(const EvidenceCapabilityRecord& left,
                            const EvidenceCapabilityRecord& right);

bool DecodeShardMeta(const Bytes& encoded, ShardMeta* record, std::string* error);
bool DecodeCheckpoint(const Bytes& encoded, Checkpoint* record, std::string* error);
bool DecodeFamilyFence(const Bytes& encoded, FamilyFence* record, std::string* error);
bool DecodeNodeRecord(const Bytes& encoded, NodeRecord* record, std::string* error);
bool DecodeNodeUniqueIndex(const Bytes& encoded, NodeUniqueIndex* record,
                           std::string* error);
bool DecodeLeaseRecord(const Bytes& encoded, LeaseRecord* record, std::string* error);
bool DecodeOperationRecord(const Bytes& encoded, OperationRecord* record,
                           std::string* error);
bool DecodeExpiryIndex(const Bytes& encoded, ExpiryIndex* record, std::string* error);
bool DecodeEvidenceCapability(const Bytes& encoded, EvidenceCapabilityRecord* record,
                              std::string* error);

Bytes EncodeCanonicalPathEvidence(const PathEvidenceRecord& path);
Bytes EncodeCompletePageEvidence(const PathEvidenceRecord& path);
std::optional<Digest> ComputeCanonicalPathDigest(const PathEvidenceRecord& path);
std::optional<Digest> ComputeCompletePageEvidenceDigest(const PathEvidenceRecord& path);
std::optional<Digest> ComputeLookupInputDigest(const FamilyKey& family,
                                               const std::string& operation_id,
                                               const PathEvidenceRecord& path,
                                               TtlClass requested_ttl);
std::optional<Digest> ComputeCommitInputDigest(const Bytes& canonical_lookup_token_payload,
                                               const PathEvidenceRecord& path,
                                               std::uint64_t prefill_completed_at_ms);
// Versioned semantic input identities avoid re-encoding and re-hashing an
// already validated page vector. Full and capability transport forms share
// these identities; legacy v1 records retain their original fallback codec.
std::optional<Digest> ComputeLookupInputDigest(
    const FamilyKey& family, const std::string& operation_id,
    const Digest& canonical_path_digest, const Digest& complete_page_evidence_digest,
    TtlClass requested_ttl);
std::optional<Digest> ComputeCommitInputDigest(
    const Bytes& canonical_lookup_token_payload, const Digest& canonical_path_digest,
    const Digest& complete_page_evidence_digest, std::uint64_t prefill_completed_at_ms);

std::optional<Id128> DeriveNodeId(const FamilyKey& family, const BirthIdentity& birth,
                                  const Bytes& page_hash);
std::optional<Id128> DeriveNodeIncarnation(const FamilyKey& family, const BirthIdentity& birth,
                                           const Bytes& page_hash);
std::optional<Id128> DeriveLeaseId(const FamilyKey& family, const BirthIdentity& birth,
                                   const Id128& tip_node_id, std::uint64_t lease_ordinal);

// The sole reset exception to FamilyFence non-regression. All guards must pass;
// highest_generation and data_epoch survive, while per-incarnation state resets.
bool TryFinalFenceReset(FamilyFence* fence, const FinalFenceResetGuard& guard,
                        std::string* error);

}  // namespace dfkv::cyclestore
