#include "cyclestore/records.h"
#include "records_test_support.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace dfkv::cyclestore {
namespace {

using test::BytesFromHex;

Digest PatternDigest(std::uint8_t seed) {
  Digest digest{};
  for (std::size_t i = 0; i < digest.size(); ++i) digest[i] = static_cast<std::uint8_t>(seed + i);
  return digest;
}

Id128 PatternId(std::uint8_t seed) {
  Id128 id{};
  for (std::size_t i = 0; i < id.size(); ++i) id[i] = static_cast<std::uint8_t>(seed + i);
  return id;
}

FamilyKey SampleFamily() {
  FamilyKey family;
  family.scope_id = std::string("scope\0x", 7);
  family.cache_domain_id = std::string("domain\xff", 7);
  family.family_root_hash = {0, 0xff, 0, 0x80};
  return family;
}

template <typename T>
void ExpectRoundTrip(const T& original, Bytes (*encode)(const T&),
                     bool (*decode)(const Bytes&, T*, std::string*)) {
  const Bytes encoded = encode(original);
  REQUIRE(!encoded.empty());
  T decoded;
  std::string error;
  REQUIRE(decode(encoded, &decoded, &error));
  CHECK(error.empty());
  CHECK(encode(decoded) == encoded);
}

PathEvidenceRecord SamplePath() {
  PathEvidenceRecord path;
  path.pages.push_back(PageEvidenceRecord{{0x00, 0xff}, 0, {0x10}});
  path.pages.push_back(PageEvidenceRecord{{0x01, 0x00}, 1, {0x11, 0x12}});
  path.has_expected_tip = true;
  path.expected_tip.node_id = PatternId(1);
  path.expected_tip.node_incarnation = PatternId(2);
  path.expected_tip.page_hash = {0x01, 0x00};
  path.expected_tip.depth = 1;
  return path;
}

void TestSha256Vectors() {
  const Bytes empty;
  CHECK(HexDigest(Sha256(empty)) ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  const Bytes abc{'a', 'b', 'c'};
  CHECK(HexDigest(Sha256(abc)) ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  const std::string long_input =
      "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  CHECK(HexDigest(Sha256(Bytes(long_input.begin(), long_input.end()))) ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  const Bytes a(1000, 'a');
  CHECK(Sha256(a) == Sha256(a));
}

void TestGoldenKeysAndFamilyNamespacing() {
  FamilyKey family;
  family.family_root_hash = {0x00};
  const std::string family_hex = "00000000000000000000000100";
  CHECK(EncodeFamilyKey(family) == BytesFromHex(family_hex));
  CHECK(EncodeShardMetaKey() == Bytes{'S'});
  CHECK(EncodeCheckpointLatestKey() == Bytes{'C', 'L', 'A', 'T', 'E', 'S', 'T'});
  CHECK(EncodeCheckpointKey(1) == BytesFromHex("430000000000000001"));
  CHECK(EncodeFamilyFenceKey(family) == BytesFromHex("46" + family_hex));

  NodeRecordKey node_key{family, Id128{}};
  CHECK(EncodeNodeRecordKey(node_key) ==
        BytesFromHex("4e" + family_hex + "00000000000000000000000000000000"));
  NodeUniqueKey unique_key{family, {0xaa}};
  CHECK(EncodeNodeUniqueKey(unique_key) == BytesFromHex("55" + family_hex + "00000001aa"));
  LeaseRecordKey lease_key;
  lease_key.family = family;
  lease_key.lease_id = PatternId(0);
  CHECK(EncodeLeaseRecordKey(lease_key) ==
        BytesFromHex("4c" + family_hex + "000102030405060708090a0b0c0d0e0f"));
  OperationRecordKey operation_key{family, "x"};
  CHECK(EncodeOperationRecordKey(operation_key) ==
        BytesFromHex("4f" + family_hex + "0000000178"));
  ExpiryIndexKey expiry_key;
  expiry_key.gc_at_ms = -1;
  expiry_key.type = ExpiryType::kFence;
  expiry_key.family = family;
  expiry_key.object_key = {0xbb};
  expiry_key.incarnation = PatternId(0);
  CHECK(EncodeExpiryIndexKey(expiry_key) ==
        BytesFromHex("587fffffffffffffff04" + family_hex + "00000001bb000102030405060708090a0b0c0d0e0f"));

  FamilyKey other = family;
  other.family_root_hash = {0x01};
  CHECK(EncodeNodeUniqueKey(NodeUniqueKey{family, {0xaa}}) !=
        EncodeNodeUniqueKey(NodeUniqueKey{other, {0xaa}}));
  FamilyKey embedded;
  embedded.scope_id = std::string("a\0b", 3);
  embedded.cache_domain_id = std::string("\xff", 1);
  embedded.family_root_hash = {0, 0xff};
  FamilyKey decoded;
  std::string error;
  REQUIRE(DecodeFamilyKey(EncodeFamilyKey(embedded), &decoded, &error));
  CHECK(EncodeFamilyKey(decoded) == EncodeFamilyKey(embedded));
}

void TestKeyRoundTripsAndSignedOrdering() {
  const FamilyKey family = SampleFamily();
  std::string error;
  FamilyKey decoded_family;
  REQUIRE(DecodeFamilyFenceKey(EncodeFamilyFenceKey(family), &decoded_family, &error));
  CHECK(EncodeFamilyKey(decoded_family) == EncodeFamilyKey(family));

  NodeRecordKey node{family, PatternId(1)}, decoded_node;
  REQUIRE(DecodeNodeRecordKey(EncodeNodeRecordKey(node), &decoded_node, &error));
  CHECK(EncodeNodeRecordKey(decoded_node) == EncodeNodeRecordKey(node));
  NodeUniqueKey unique{family, {0, 0xff, 0}}, decoded_unique;
  REQUIRE(DecodeNodeUniqueKey(EncodeNodeUniqueKey(unique), &decoded_unique, &error));
  CHECK(EncodeNodeUniqueKey(decoded_unique) == EncodeNodeUniqueKey(unique));
  LeaseRecordKey lease{family, PatternId(2)}, decoded_lease;
  REQUIRE(DecodeLeaseRecordKey(EncodeLeaseRecordKey(lease), &decoded_lease, &error));
  CHECK(EncodeLeaseRecordKey(decoded_lease) == EncodeLeaseRecordKey(lease));
  OperationRecordKey operation{family, std::string("op\0x", 4)}, decoded_operation;
  REQUIRE(DecodeOperationRecordKey(EncodeOperationRecordKey(operation), &decoded_operation, &error));
  CHECK(EncodeOperationRecordKey(decoded_operation) == EncodeOperationRecordKey(operation));
  ExpiryIndexKey expiry;
  expiry.gc_at_ms = -42;
  expiry.type = ExpiryType::kOperation;
  expiry.family = family;
  expiry.object_key = {0, 0xff};
  expiry.incarnation = PatternId(3);
  ExpiryIndexKey decoded_expiry;
  REQUIRE(DecodeExpiryIndexKey(EncodeExpiryIndexKey(expiry), &decoded_expiry, &error));
  CHECK(EncodeExpiryIndexKey(decoded_expiry) == EncodeExpiryIndexKey(expiry));
  std::uint64_t snapshot = 0;
  REQUIRE(DecodeCheckpointKey(EncodeCheckpointKey(99), &snapshot, &error));
  CHECK(snapshot == 99);

  std::vector<std::int64_t> times = {-9223372036854775807LL, -42, -1, 0, 1, 42,
                                     9223372036854775807LL};
  std::vector<ExpiryIndexKey> keys;
  for (const auto time : times) {
    ExpiryIndexKey key = expiry;
    key.gc_at_ms = time;
    keys.push_back(key);
  }
  std::sort(keys.begin(), keys.end(), [](const auto& left, const auto& right) {
    return EncodeExpiryIndexKey(left) < EncodeExpiryIndexKey(right);
  });
  for (std::size_t i = 0; i < times.size(); ++i) CHECK(keys[i].gc_at_ms == times[i]);
}

void TestAllRecordRoundTrips() {
  ShardMeta meta;
  meta.last_applied_index = 91;
  meta.last_applied_term = 7;
  meta.data_epoch = 11;
  meta.last_accepted_wall_time_ms = -10;
  meta.next_command_ordinal = 12;
  meta.next_node_ordinal = 13;
  meta.next_lease_ordinal = 14;
  meta.recovery_state = RecoveryState::kReady;
  ExpectRoundTrip(meta, EncodeShardMeta, DecodeShardMeta);

  Checkpoint checkpoint;
  checkpoint.shard_id = 31;
  checkpoint.data_epoch = 11;
  checkpoint.last_included_index = 91;
  checkpoint.last_included_term = 7;
  checkpoint.last_accepted_wall_time_ms = -10;
  checkpoint.manifest = {{"a.sst", 10, PatternDigest(1)}, {"b.sst", 20, PatternDigest(2)}};
  checkpoint.graph_highwater = 1;
  checkpoint.lease_highwater = 2;
  checkpoint.fence_highwater = 3;
  checkpoint.token_highwater = 4;
  checkpoint.receipt_highwater = 5;
  checkpoint.prune_highwater_ms = -20;
  checkpoint.index_rebuild_digest = PatternDigest(3);
  ExpectRoundTrip(checkpoint, EncodeCheckpoint, DecodeCheckpoint);

  FamilyFence fence;
  fence.data_epoch = 11;
  fence.family_incarnation = 2;
  fence.current_root_generation = 3;
  fence.highest_generation = 9;
  fence.current_root_locked_ttl = TtlClass::k5m;
  fence.current_root_locked_ttl_ms = 300000;
  fence.root_expire_at_highwater_ms = -10;
  fence.last_commit_seq = 4;
  fence.last_accepted_wall_time_ms = -11;
  fence.max_issued_commit_not_after_ms = 100;
  fence.token_barrier_highwater_ms = 101;
  fence.receipt_barrier_highwater_ms = 102;
  fence.lease_barrier_highwater_ms = 103;
  fence.prune_barrier_highwater_ms = 104;
  fence.final_fence_gc_at_ms = 105;
  ExpectRoundTrip(fence, EncodeFamilyFence, DecodeFamilyFence);

  NodeRecord node;
  node.node_incarnation = PatternId(4);
  node.page_hash = {0, 0xff};
  node.parent_node_id = PatternId(5);
  node.parent_incarnation = PatternId(6);
  node.depth = 16000;
  node.family_id = PatternDigest(7);
  node.child_count = 2;
  node.birth_apply_index = 12;
  node.birth_data_epoch = 11;
  node.birth_family_incarnation = 2;
  node.birth_command_ordinal = 8;
  node.path_digest = PatternDigest(8);
  node.prune_state = 1;
  node.node_gc_at_ms = -99;
  ExpectRoundTrip(node, EncodeNodeRecord, DecodeNodeRecord);

  NodeUniqueIndex unique;
  unique.node_id = PatternId(1);
  unique.node_incarnation = PatternId(2);
  unique.parent_node_id = PatternId(3);
  unique.family_id = PatternDigest(4);
  unique.path_digest = PatternDigest(5);
  ExpectRoundTrip(unique, EncodeNodeUniqueIndex, DecodeNodeUniqueIndex);

  LeaseRecord lease;
  lease.root_generation = 3;
  lease.root_locked_ttl = TtlClass::k1h;
  lease.root_locked_ttl_ms = 3600000;
  lease.tip_node_id = PatternId(9);
  lease.tip_node_incarnation = PatternId(10);
  lease.path_digest = PatternDigest(11);
  lease.expire_at_ms = 1000;
  lease.accepted_at_ms = -1000;
  lease.apply_index = 13;
  lease.lease_gc_at_ms = 2000;
  ExpectRoundTrip(lease, EncodeLeaseRecord, DecodeLeaseRecord);

  OperationRecord operation;
  operation.state = OperationState::kFinal;
  operation.canonical_lookup_token_payload = {0, 1, 0xff};
  operation.token_auth = {2, 3};
  operation.auth_key_id = 77;
  operation.lookup_input_digest = PatternDigest(12);
  operation.commit_input_digest = PatternDigest(13);
  operation.has_final_receipt = true;
  operation.final_receipt.outcome = 3;
  operation.final_receipt.logical_commit_applied = true;
  operation.final_receipt.billing_eligible_for_new_cycle = true;
  operation.final_receipt.root_generation = 3;
  operation.final_receipt.observed_current_generation = 3;
  operation.final_receipt.accepted_at_ms = 14;
  operation.final_receipt.apply_index = 13;
  operation.final_receipt.locked_ttl = TtlClass::k1h;
  operation.final_receipt.lease_id = PatternId(14);
  operation.final_receipt.lease_expire_at_ms = 1000;
  operation.final_receipt.new_node_count = 16000;
  operation.final_receipt.path_digest = PatternDigest(15);
  operation.final_receipt.receipt_digest = PatternDigest(16);
  operation.receipt_final_state_at_ms = 17;
  operation.receipt_gc_at_ms = 18;
  operation.token_apply_index = 12;
  ExpectRoundTrip(operation, EncodeOperationRecord, DecodeOperationRecord);

  OperationRecord token_only;
  token_only.canonical_lookup_token_payload = operation.canonical_lookup_token_payload;
  token_only.lookup_input_digest = operation.lookup_input_digest;
  ExpectRoundTrip(token_only, EncodeOperationRecord, DecodeOperationRecord);

  ExpiryIndex expiry;
  expiry.generation = 3;
  expiry.data_epoch = 11;
  expiry.expected_gc_at_ms = -1;
  expiry.object_apply_index = 13;
  ExpectRoundTrip(expiry, EncodeExpiryIndex, DecodeExpiryIndex);

  EvidenceCapabilityRecord capability;
  capability.family = SampleFamily();
  capability.data_epoch = 11;
  capability.family_incarnation = 2;
  capability.root_generation = 3;
  capability.root_locked_ttl = TtlClass::k1h;
  capability.expected_tip.node_id = PatternId(20);
  capability.expected_tip.node_incarnation = PatternId(21);
  capability.expected_tip.page_hash = {0xaa, 0xbb};
  capability.expected_tip.depth = 1;
  capability.canonical_path_digest = PatternDigest(22);
  capability.complete_page_evidence_digest = PatternDigest(23);
  capability.validated_apply_index = 13;
  capability.page_count = 2;
  const Bytes capability_key = EncodeEvidenceCapabilityKey(
      EvidenceCapabilityKey{capability.family, capability.canonical_path_digest});
  EvidenceCapabilityKey decoded_capability_key;
  std::string capability_error;
  REQUIRE(DecodeEvidenceCapabilityKey(capability_key, &decoded_capability_key,
                                      &capability_error));
  CHECK(EncodeFamilyKey(decoded_capability_key.family) ==
        EncodeFamilyKey(capability.family));
  CHECK(decoded_capability_key.canonical_path_digest == capability.canonical_path_digest);
  ExpectRoundTrip(capability, EncodeEvidenceCapability, DecodeEvidenceCapability);
}

void TestMalformedAndVersionedDecoding() {
  FamilyFence value;
  value.current_root_generation = 1;
  const Bytes encoded = EncodeFamilyFence(value);
  std::string error;
  FamilyFence decoded;
  Bytes trailing = encoded;
  trailing.push_back(0);
  CHECK(!DecodeFamilyFence(trailing, &decoded, &error));
  CHECK(!error.empty());
  Bytes bad_version = encoded;
  bad_version[3] = 2;
  CHECK(!DecodeFamilyFence(bad_version, &decoded, &error));
  for (std::size_t size = 0; size < encoded.size(); ++size) {
    Bytes truncated(encoded.begin(), encoded.begin() + static_cast<std::ptrdiff_t>(size));
    CHECK(!DecodeFamilyFence(truncated, &decoded, &error));
  }
  OperationRecord operation;
  operation.state = OperationState::kFinal;
  const Bytes inconsistent = EncodeOperationRecord(operation);
  OperationRecord decoded_operation;
  CHECK(!DecodeOperationRecord(inconsistent, &decoded_operation, &error));
  FamilyKey decoded_family_key;
  CHECK(!DecodeFamilyKey(Bytes{0, 0, 0, 5, 'a'}, &decoded_family_key, &error));
  std::uint64_t snapshot = 0;
  CHECK(!DecodeCheckpointKey(EncodeCheckpointLatestKey(), &snapshot, &error));
}

void TestIndependentValueGoldenRecords() {
  FamilyFence fence;
  fence.data_epoch = 2;
  fence.family_incarnation = 3;
  fence.current_root_generation = 4;
  fence.highest_generation = 5;
  fence.current_root_locked_ttl = TtlClass::k5m;
  fence.current_root_locked_ttl_ms = 300000;
  fence.root_expire_at_highwater_ms = -1;
  fence.last_commit_seq = 6;
  fence.last_accepted_wall_time_ms = -2;
  fence.max_issued_commit_not_after_ms = 7;
  fence.token_barrier_highwater_ms = 8;
  fence.receipt_barrier_highwater_ms = 9;
  fence.lease_barrier_highwater_ms = 10;
  fence.prune_barrier_highwater_ms = 11;
  fence.final_fence_gc_at_ms = 12;
  const std::string fence_golden =
      "00000001"                    // schema v1
      "0000000000000002"            // data_epoch
      "0000000000000003"            // family_incarnation
      "0000000000000004"            // current_root_generation
      "0000000000000005"            // highest_generation
      "01"                        // TTL_5M
      "00000000000493e0"          // locked TTL 300000ms
      "7fffffffffffffff"          // root expire -1 (signed-key encoding)
      "0000000000000006"            // last_commit_seq
      "7ffffffffffffffe"          // last accepted -2
      "8000000000000007"            // max issued commit-not-after
      "8000000000000008"            // token barrier
      "8000000000000009"            // receipt barrier
      "800000000000000a"            // lease barrier
      "800000000000000b"            // prune barrier
      "800000000000000c";           // final fence gc_at
  CHECK(EncodeFamilyFence(fence) == BytesFromHex(fence_golden));

  OperationRecord operation;
  operation.state = OperationState::kFinal;
  operation.requested_ttl = TtlClass::k1h;
  operation.canonical_lookup_token_payload = {0xaa, 0xbb};
  operation.token_auth = {0xcc};
  operation.auth_key_id = 4;
  operation.has_final_receipt = true;
  operation.final_receipt.outcome = 2;
  operation.final_receipt.logical_commit_applied = true;
  operation.final_receipt.billing_eligible_for_new_cycle = true;
  operation.final_receipt.root_generation = 7;
  operation.final_receipt.observed_current_generation = 8;
  operation.final_receipt.accepted_at_ms = 9;
  operation.final_receipt.apply_index = 10;
  operation.final_receipt.locked_ttl = TtlClass::k5m;
  operation.final_receipt.lease_id = PatternId(0);
  operation.final_receipt.lease_expire_at_ms = 11;
  operation.final_receipt.new_node_count = 12;
  operation.receipt_final_state_at_ms = 13;
  operation.receipt_gc_at_ms = 14;
  operation.token_apply_index = 5;
  operation.token_expired = true;
  const std::string zero_32(64, '0');
  const std::string operation_golden =
      "00000001"                    // schema
      "02"                        // FINAL
      "02"                        // TTL_1H
      "00000002aabb"                // canonical token LP32 + bytes
      "00000001cc"                  // token auth LP32 + byte
      "00000004"                    // auth_key_id
      + zero_32 +                   // zero lookup_input_digest
      zero_32 +                     // zero commit_input_digest
      "01"                        // has FINAL receipt
      "00000002"                    // outcome root_cycle_created
      "01"                          // logical_commit_applied
      "01"                          // billing_eligible
      "0000000000000007"            // root generation
      "0000000000000008"            // observed current generation
      "0000000000000009"            // accepted_at
      "000000000000000a"            // apply_index
      "01"                          // locked TTL_5M
      "000102030405060708090a0b0c0d0e0f"  // lease_id
      "800000000000000b"            // lease_expire_at_ms
      "0000000c"                    // new_node_count
      + zero_32 +                   // path digest
      zero_32 +                     // receipt digest
      "800000000000000d"            // final_state_at
      "800000000000000e"            // receipt_gc_at
      "0000000000000005"            // token_apply_index
      "01"                          // token_expired
      "00"                          // legacy commit input digest semantics
      "0000000000000000";           // empty issued and final capability history
  const Bytes encoded_operation = EncodeOperationRecord(operation);
  CHECK(encoded_operation == BytesFromHex(operation_golden));
  Bytes legacy_operation = encoded_operation;
  legacy_operation.resize(legacy_operation.size() - 9);
  OperationRecord decoded_legacy;
  std::string legacy_error;
  REQUIRE(DecodeOperationRecord(legacy_operation, &decoded_legacy, &legacy_error));
  CHECK(!decoded_legacy.commit_input_semantic_v2);
  CHECK(decoded_legacy.issued_capability_encoding.empty());
  CHECK(decoded_legacy.final_capability_encoding.empty());
  operation.commit_input_semantic_v2 = true;
  EvidenceCapabilityRecord capability;
  capability.schema_version = 1;
  capability.validated_apply_index = 15;
  capability.expected_tip.depth = 0;
  capability.page_count = 1;
  operation.final_capability_encoding = EncodeEvidenceCapability(capability);
  OperationRecord decoded_history;
  REQUIRE(DecodeOperationRecord(EncodeOperationRecord(operation),
                                &decoded_history, &legacy_error));
  CHECK(decoded_history.commit_input_semantic_v2);
  CHECK(decoded_history.final_capability_encoding ==
        operation.final_capability_encoding);
}

void TestFieldLevelEvidenceMutation() {
  const FamilyKey family = SampleFamily();
  const PathEvidenceRecord original = SamplePath();
  const auto computed_path_digest = ComputeCanonicalPathDigest(original);
  const auto computed_evidence_digest = ComputeCompletePageEvidenceDigest(original);
  const Bytes token{0, 1, 2, 0xff};
  const auto computed_lookup_digest = ComputeLookupInputDigest(family, "operation", original, TtlClass::k5m);
  const auto computed_commit_digest = ComputeCommitInputDigest(token, original, 1234);
  REQUIRE(computed_path_digest && computed_evidence_digest && computed_lookup_digest && computed_commit_digest);
  const Digest path_digest = *computed_path_digest;
  const Digest evidence_digest = *computed_evidence_digest;
  const Digest lookup_digest = *computed_lookup_digest;
  const Digest commit_digest = *computed_commit_digest;
  CHECK(path_digest != evidence_digest);

  PathEvidenceRecord changed = original;
  changed.pages[1].physical_evidence_digest[0] ^= 0x80;
  CHECK(ComputeCanonicalPathDigest(changed) == path_digest);
  CHECK(ComputeCompletePageEvidenceDigest(changed) != evidence_digest);
  CHECK(ComputeCommitInputDigest(token, changed, 1234) != commit_digest);

  changed = original;
  changed.pages[1].page_hash[0] ^= 1;
  CHECK(ComputeCanonicalPathDigest(changed) != path_digest);
  CHECK(ComputeCompletePageEvidenceDigest(changed) != evidence_digest);
  changed = original;
  ++changed.pages[1].depth;
  CHECK(ComputeCanonicalPathDigest(changed) != path_digest);
  changed = original;
  std::swap(changed.pages[0], changed.pages[1]);
  CHECK(ComputeCanonicalPathDigest(changed) != path_digest);
  changed = original;
  changed.expected_tip.node_incarnation[0] ^= 1;
  CHECK(ComputeCanonicalPathDigest(changed) != path_digest);
  changed = original;
  changed.expected_tip.node_id[0] ^= 1;
  CHECK(ComputeCompletePageEvidenceDigest(changed) != evidence_digest);
  changed = original;
  changed.expected_tip.page_hash[0] ^= 1;
  CHECK(ComputeCanonicalPathDigest(changed) != path_digest);
  changed = original;
  ++changed.expected_tip.depth;
  CHECK(ComputeCompletePageEvidenceDigest(changed) != evidence_digest);
  changed = original;
  changed.has_expected_tip = false;
  CHECK(ComputeCanonicalPathDigest(changed) != path_digest);
  CHECK(ComputeCompletePageEvidenceDigest(changed) != evidence_digest);

  FamilyKey changed_family = family;
  changed_family.scope_id.push_back('x');
  CHECK(ComputeLookupInputDigest(changed_family, "operation", original, TtlClass::k5m) != lookup_digest);
  changed_family = family;
  changed_family.cache_domain_id.push_back('x');
  CHECK(ComputeLookupInputDigest(changed_family, "operation", original, TtlClass::k5m) != lookup_digest);
  changed_family = family;
  changed_family.family_root_hash[0] ^= 1;
  CHECK(ComputeLookupInputDigest(changed_family, "operation", original, TtlClass::k5m) != lookup_digest);
  CHECK(ComputeLookupInputDigest(family, "operation-2", original, TtlClass::k5m) != lookup_digest);
  CHECK(ComputeLookupInputDigest(family, "operation", original, TtlClass::k1h) != lookup_digest);
  Bytes changed_token = token;
  changed_token[1] ^= 1;
  CHECK(ComputeCommitInputDigest(changed_token, original, 1234) != commit_digest);
  CHECK(ComputeCommitInputDigest(token, original, 1235) != commit_digest);
}

void TestDeterministicIdentityDerivation() {
  const FamilyKey family = SampleFamily();
  const BirthIdentity birth{11, 2, 900, 4};
  const auto computed_node = DeriveNodeId(family, birth, {0, 0xff});
  const auto computed_incarnation = DeriveNodeIncarnation(family, birth, {0, 0xff});
  REQUIRE(computed_node && computed_incarnation);
  const Id128 node = *computed_node;
  const Id128 incarnation = *computed_incarnation;
  const auto computed_lease = DeriveLeaseId(family, birth, node, 7);
  REQUIRE(computed_lease);
  const Id128 lease = *computed_lease;
  CHECK(node == DeriveNodeId(family, birth, {0, 0xff}));
  CHECK(node != incarnation);
  CHECK(lease == DeriveLeaseId(family, birth, node, 7));
  CHECK(node != lease);
  BirthIdentity changed = birth;
  ++changed.apply_index;
  CHECK(node != DeriveNodeId(family, changed, {0, 0xff}));
  changed = birth;
  ++changed.command_ordinal;
  CHECK(incarnation != DeriveNodeIncarnation(family, changed, {0, 0xff}));
  FamilyKey other = family;
  other.family_root_hash[0] ^= 1;
  CHECK(node != DeriveNodeId(other, birth, {0, 0xff}));
  CHECK(lease != DeriveLeaseId(family, birth, node, 8));
}

void TestDistinctOversizedInputsFailWithoutIdentity() {
  PathEvidenceRecord oversized = SamplePath();
  oversized.pages[0].page_hash.resize(64 * 1024 * 1024 + 1, 0x5a);
  const auto first_path = ComputeCanonicalPathDigest(oversized);
  const auto first_evidence = ComputeCompletePageEvidenceDigest(oversized);
  const FamilyKey family = SampleFamily();
  const auto first_lookup = ComputeLookupInputDigest(family, "operation", oversized, TtlClass::k5m);
  const auto first_commit = ComputeCommitInputDigest(Bytes{1}, oversized, 1);
  const auto first_node = DeriveNodeId(family, BirthIdentity{1, 1, 1, 1},
                                       oversized.pages[0].page_hash);
  CHECK(!first_path);
  CHECK(!first_evidence);
  CHECK(!first_lookup);
  CHECK(!first_commit);
  CHECK(!first_node);

  oversized.pages[0].page_hash.front() ^= 0xff;
  CHECK(!ComputeCanonicalPathDigest(oversized));
  CHECK(!ComputeCompletePageEvidenceDigest(oversized));
  CHECK(!ComputeLookupInputDigest(family, "operation", oversized, TtlClass::k5m));
  CHECK(!ComputeCommitInputDigest(Bytes{2}, oversized, 2));
  CHECK(!DeriveNodeId(family, BirthIdentity{1, 1, 1, 1}, oversized.pages[0].page_hash));
}

FamilyFence ResettableFence() {
  FamilyFence fence;
  fence.data_epoch = 11;
  fence.family_incarnation = 2;
  fence.current_root_generation = 5;
  fence.highest_generation = 9;
  fence.current_root_locked_ttl = TtlClass::k1h;
  fence.current_root_locked_ttl_ms = 3600000;
  fence.root_expire_at_highwater_ms = 100;
  fence.last_commit_seq = 22;
  fence.last_accepted_wall_time_ms = 90;
  fence.max_issued_commit_not_after_ms = 1000;
  fence.token_barrier_highwater_ms = 1100;
  fence.receipt_barrier_highwater_ms = 1200;
  fence.lease_barrier_highwater_ms = 1300;
  fence.prune_barrier_highwater_ms = 1400;
  fence.final_fence_gc_at_ms = 1900;
  return fence;
}

FinalFenceResetGuard PassingResetGuard() {
  FinalFenceResetGuard guard;
  guard.authoritative_now_ms = 2000;
  guard.no_leases = true;
  guard.no_issued_tokens = true;
  guard.no_final_receipts = true;
  guard.root_only_graph = true;
  return guard;
}

void TestFinalFenceResetIsGuardedException() {
  FamilyFence fence = ResettableFence();
  const FamilyFence original = fence;
  std::string error;
  REQUIRE(TryFinalFenceReset(&fence, PassingResetGuard(), &error));
  CHECK(fence.family_incarnation == 3);
  CHECK(fence.current_root_generation == 0);
  CHECK(fence.highest_generation == 9);
  CHECK(fence.data_epoch == 11);
  CHECK(fence.current_root_locked_ttl == TtlClass::kUnspecified);
  CHECK(fence.current_root_locked_ttl_ms == 0);
  CHECK(fence.root_expire_at_highwater_ms == 0);
  CHECK(fence.prune_barrier_highwater_ms == 0);
  CHECK(fence.last_accepted_wall_time_ms == 2000);

  std::vector<std::function<void(FamilyFence*, FinalFenceResetGuard*)>> bad_cases = {
      [](FamilyFence* f, FinalFenceResetGuard*) { f->root_expire_at_highwater_ms = 2001; },
      [](FamilyFence*, FinalFenceResetGuard* g) { g->authoritative_now_ms = 1400; },
      [](FamilyFence* f, FinalFenceResetGuard*) { f->final_fence_gc_at_ms = 2001; },
      [](FamilyFence*, FinalFenceResetGuard* g) { g->no_leases = false; },
      [](FamilyFence*, FinalFenceResetGuard* g) { g->no_issued_tokens = false; },
      [](FamilyFence*, FinalFenceResetGuard* g) { g->no_final_receipts = false; },
      [](FamilyFence*, FinalFenceResetGuard* g) { g->root_only_graph = false; },
  };
  for (const auto& mutate : bad_cases) {
    fence = original;
    FinalFenceResetGuard guard = PassingResetGuard();
    mutate(&fence, &guard);
    const Bytes before_rejected_reset = EncodeFamilyFence(fence);
    error.clear();
    CHECK(!TryFinalFenceReset(&fence, guard, &error));
    CHECK(!error.empty());
    CHECK(EncodeFamilyFence(fence) == before_rejected_reset);
  }
}

}  // namespace
}  // namespace dfkv::cyclestore

int main() {
  using namespace dfkv::cyclestore;
  test::suite.Case("Sha256Vectors", TestSha256Vectors);
  test::suite.Case("GoldenKeysAndFamilyNamespacing", TestGoldenKeysAndFamilyNamespacing);
  test::suite.Case("KeyRoundTripsAndSignedOrdering", TestKeyRoundTripsAndSignedOrdering);
  test::suite.Case("AllRecordRoundTrips", TestAllRecordRoundTrips);
  test::suite.Case("MalformedAndVersionedDecoding", TestMalformedAndVersionedDecoding);
  test::suite.Case("IndependentValueGoldenRecords", TestIndependentValueGoldenRecords);
  test::suite.Case("FieldLevelEvidenceMutation", TestFieldLevelEvidenceMutation);
  test::suite.Case("DeterministicIdentityDerivation", TestDeterministicIdentityDerivation);
  test::suite.Case("DistinctOversizedInputsFailWithoutIdentity", TestDistinctOversizedInputsFailWithoutIdentity);
  test::suite.Case("FinalFenceResetIsGuardedException", TestFinalFenceResetIsGuardedException);
  return test::suite.Finish();
}
