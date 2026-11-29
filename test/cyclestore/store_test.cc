#include "cyclestore/store.h"
#include "records_test_support.h"

#include <rocksdb/db.h>
#include <rocksdb/options.h>

#include <array>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace dfkv::cyclestore {
namespace {

namespace fs = std::filesystem;

struct TempDirectory {
  explicit TempDirectory(const char* label) {
    path = fs::current_path() / (std::string("dfkv-cyclestore-s2-store-") + label + "-" +
                                 std::to_string(::getpid()));
  }
  ~TempDirectory() {
    std::error_code error;
    fs::remove_all(path, error);
  }
  fs::path path;
};

bool StoreOk(const StoreStatus& status) {
  if (!status.ok()) std::printf("STORE ERROR: %s: %s\n", StoreErrorName(status.error), status.detail.c_str());
  return status.ok();
}

std::unique_ptr<Store> OpenStore(const fs::path& path, bool initialize = false, bool read_only = false) {
  OpenStoreOptions options;
  options.path = path.string();
  options.initialize_new = initialize;
  options.read_only = read_only;
  options.sync_writes = true;
  std::unique_ptr<Store> store;
  if (!StoreOk(Store::Open(options, &store))) return nullptr;
  return store;
}

rocksdb::Slice TestSlice(const Bytes& bytes) {
  return rocksdb::Slice(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

bool PutRawRecordForTest(const fs::path& path, std::size_t column_family,
                         const Bytes& key, const Bytes& value) {
  static constexpr std::array<const char*, 6> names = {
      "meta", "family", "node", "lease", "operation", "expiry",
  };
  if (column_family >= names.size()) return false;
  rocksdb::Options options;
  std::vector<rocksdb::ColumnFamilyDescriptor> descriptors;
  for (const char* name : names)
    descriptors.emplace_back(name, rocksdb::ColumnFamilyOptions());
  descriptors.emplace_back(rocksdb::kDefaultColumnFamilyName, rocksdb::ColumnFamilyOptions());
  rocksdb::DB* raw_db = nullptr;
  std::vector<rocksdb::ColumnFamilyHandle*> handles;
  rocksdb::Status status = rocksdb::DB::Open(options, path.string(), descriptors, &handles, &raw_db);
  std::unique_ptr<rocksdb::DB> db(raw_db);
  if (status.ok()) {
    rocksdb::WriteOptions write_options;
    write_options.sync = true;
    write_options.disableWAL = false;
    status = db->Put(write_options, handles[column_family], TestSlice(key), TestSlice(value));
  }
  for (rocksdb::ColumnFamilyHandle* handle : handles) delete handle;
  db.reset();
  if (!status.ok()) std::printf("RAW ROCKSDB ERROR: %s\n", status.ToString().c_str());
  return status.ok();
}

std::unique_ptr<Store> OpenStoreWithRawKey(const fs::path& path, std::size_t column_family,
                                           const Bytes& key) {
  if (!fs::create_directories(path)) return nullptr;
  auto store = OpenStore(path, true);
  if (store == nullptr) return nullptr;
  store.reset();
  if (!PutRawRecordForTest(path, column_family, key, Bytes{'x'})) return nullptr;
  return OpenStore(path);
}

FamilyKey FixtureFamily() { return FamilyKey{"scope", "domain", {0, 0xff}}; }
Bytes FixtureFamilyKey() { return EncodeFamilyFenceKey(FixtureFamily()); }

FamilyFence FixtureFence(std::uint64_t generation) {
  FamilyFence fence;
  fence.data_epoch = 1;
  fence.family_incarnation = 1;
  fence.current_root_generation = generation;
  fence.highest_generation = generation;
  fence.current_root_locked_ttl = TtlClass::k5m;
  fence.current_root_locked_ttl_ms = 300000;
  fence.root_expire_at_highwater_ms = static_cast<std::int64_t>(generation * 300000);
  fence.last_commit_seq = generation;
  fence.last_accepted_wall_time_ms = static_cast<std::int64_t>(generation * 10);
  fence.prune_barrier_highwater_ms = 100;
  return fence;
}

JournalEntry FixtureEntry(std::uint64_t index) {
  JournalEntry entry;
  entry.apply_index = index;
  entry.term = 7;
  entry.command_ordinal = static_cast<std::uint32_t>(index);
  entry.command = {'c', 'o', 'm', 'm', 'i', 't'};
  const FamilyKey family = FixtureFamily();
  const Bytes family_key = EncodeFamilyFenceKey(family);
  entry.mutations.push_back({RecordKind::kFamilyFence, family_key, false,
                             EncodeFamilyFence(FixtureFence(index))});

  const BirthIdentity birth{1, 1, index, entry.command_ordinal};
  const Id128 node_id = DeriveNodeId(family, birth, {0xaa}).value();
  const Id128 incarnation = DeriveNodeIncarnation(family, birth, {0xaa}).value();
  NodeRecord node;
  node.node_incarnation = incarnation;
  node.page_hash = {0xaa};
  node.depth = 1;
  node.birth_apply_index = index;
  node.birth_data_epoch = 1;
  node.birth_family_incarnation = 1;
  node.birth_command_ordinal = entry.command_ordinal;
  const Bytes node_key = EncodeNodeRecordKey(NodeRecordKey{family, node_id});
  entry.mutations.push_back({RecordKind::kNode, node_key, false, EncodeNodeRecord(node)});
  NodeUniqueIndex unique;
  unique.node_id = node_id;
  unique.node_incarnation = incarnation;
  entry.mutations.push_back({RecordKind::kNodeUniqueIndex,
                             EncodeNodeUniqueKey(NodeUniqueKey{family, {0xaa}}), false,
                             EncodeNodeUniqueIndex(unique)});

  LeaseRecord lease;
  lease.root_generation = index;
  lease.root_locked_ttl = TtlClass::k5m;
  lease.root_locked_ttl_ms = 300000;
  lease.tip_node_id = node_id;
  lease.tip_node_incarnation = incarnation;
  lease.expire_at_ms = static_cast<std::int64_t>(index * 300000);
  lease.accepted_at_ms = static_cast<std::int64_t>(index * 10);
  lease.apply_index = index;
  const Id128 lease_id = DeriveLeaseId(family, birth, node_id, index).value();
  entry.mutations.push_back({RecordKind::kLease,
                             EncodeLeaseRecordKey(LeaseRecordKey{family, lease_id}), false,
                             EncodeLeaseRecord(lease)});

  OperationRecord operation;
  operation.state = OperationState::kFinal;
  operation.has_final_receipt = true;
  operation.canonical_lookup_token_payload = {1, 2, static_cast<std::uint8_t>(index)};
  operation.auth_key_id = 1;
  operation.final_receipt.outcome = index == 1 ? 2 : 3;
  operation.final_receipt.logical_commit_applied = true;
  operation.final_receipt.billing_eligible_for_new_cycle = true;
  operation.final_receipt.root_generation = index;
  operation.final_receipt.observed_current_generation = index;
  operation.final_receipt.accepted_at_ms = index * 10;
  operation.final_receipt.apply_index = index;
  operation.final_receipt.locked_ttl = TtlClass::k5m;
  operation.final_receipt.lease_id = lease_id;
  operation.final_receipt.lease_expire_at_ms = lease.expire_at_ms;
  operation.final_receipt.new_node_count = 1;
  operation.token_apply_index = index - 1;
  entry.mutations.push_back({RecordKind::kOperation,
                             EncodeOperationRecordKey(OperationRecordKey{family, "operation"}),
                             false, EncodeOperationRecord(operation)});

  ExpiryIndexKey expiry_key;
  expiry_key.gc_at_ms = lease.expire_at_ms + 100;
  expiry_key.type = ExpiryType::kLease;
  expiry_key.family = family;
  expiry_key.object_key = Bytes(lease_id.begin(), lease_id.end());
  expiry_key.incarnation = incarnation;
  ExpiryIndex expiry;
  expiry.generation = index;
  expiry.data_epoch = 1;
  expiry.expected_gc_at_ms = expiry_key.gc_at_ms;
  expiry.object_apply_index = index;
  entry.mutations.push_back({RecordKind::kExpiryIndex, EncodeExpiryIndexKey(expiry_key), false,
                             EncodeExpiryIndex(expiry)});
  return entry;
}

void TestAtomicApplyAndConflictRecovery() {
  TempDirectory temp("atomic-recovery");
  REQUIRE(fs::create_directories(temp.path));
  auto store = OpenStore(temp.path, true);
  REQUIRE(store != nullptr);
  ShardMeta meta;
  REQUIRE(StoreOk(store->ReadMeta(&meta)));
  CHECK(meta.last_applied_index == 0);
  CHECK(meta.data_epoch == 1);
  Bytes value;
  StoreStatus status = store->ReadRecord(RecordKind::kFamilyFence, FixtureFamilyKey(), &value);
  CHECK(status.error == StoreError::kNotFound);  // Missing fence is not a cold-generation result.
  Digest empty_digest{};
  REQUIRE(StoreOk(store->CanonicalStateDigest(&empty_digest)));
  REQUIRE(StoreOk(store->ApplyLocalBatch(FixtureEntry(1))));
  REQUIRE(StoreOk(store->ReadMeta(&meta)));
  CHECK(meta.last_applied_index == 1);
  CHECK(meta.last_applied_term == 7);
  CHECK(meta.next_command_ordinal == 2);
  REQUIRE(StoreOk(store->ReadRecord(RecordKind::kFamilyFence, FixtureFamilyKey(), &value)));
  FamilyFence fence;
  std::string error;
  REQUIRE(DecodeFamilyFence(value, &fence, &error));
  CHECK(fence.current_root_generation == 1);
  Digest applied_digest{};
  REQUIRE(StoreOk(store->CanonicalStateDigest(&applied_digest)));
  CHECK(applied_digest != empty_digest);

  status = store->ApplyLocalBatch(FixtureEntry(1));
  CHECK(status.error == StoreError::kApplyIndexConflict);
  status = store->ApplyLocalBatch(FixtureEntry(3));
  CHECK(status.error == StoreError::kApplyIndexConflict);
  JournalEntry invalid = FixtureEntry(2);
  invalid.mutations.push_back({RecordKind::kShardMeta, EncodeShardMetaKey(), false, EncodeShardMeta(meta)});
  status = store->ApplyLocalBatch(invalid);
  CHECK(status.error == StoreError::kInvalidArgument);
  Digest rejected_digest{};
  REQUIRE(StoreOk(store->CanonicalStateDigest(&rejected_digest)));
  CHECK(rejected_digest == applied_digest);
  store.reset();

  store = OpenStore(temp.path);
  REQUIRE(store != nullptr);
  REQUIRE(StoreOk(store->ReadMeta(&meta)));
  CHECK(meta.last_applied_index == 1);
  Digest recovered_digest{};
  REQUIRE(StoreOk(store->CanonicalStateDigest(&recovered_digest)));
  CHECK(recovered_digest == applied_digest);
}

int CrashChildMain(const std::string& path) {
  auto child_store = OpenStore(path);
  if (child_store == nullptr) return 90;
  const StoreStatus applied = child_store->ApplyLocalBatch(FixtureEntry(2));
  if (!applied.ok()) return 91;
  std::printf("CHILD_ATOMIC_WRITE_RETURNED_BEFORE_SIGKILL\n");
  std::fflush(stdout);
  ::raise(SIGKILL);  // Crash after the local batch, before any caller could publish a result.
  return 92;
}

void TestFaultInjectionPreservesWriteBoundaries() {
  TempDirectory temp("fault-injection");
  REQUIRE(fs::create_directories(temp.path));
  auto store = OpenStore(temp.path, true);
  REQUIRE(store != nullptr);
  store->InjectFailureForTest(StoreFault::kWrite);
  StoreStatus status = store->ApplyLocalBatch(FixtureEntry(1));
  CHECK(status.error == StoreError::kIoError);
  CHECK(status.detail.find("injected Store fault: RocksDB Write failed") != std::string::npos);
  ShardMeta meta;
  REQUIRE(StoreOk(store->ReadMeta(&meta)));
  CHECK(meta.last_applied_index == 0);
  Bytes value;
  CHECK(store->ReadRecord(RecordKind::kFamilyFence, FixtureFamilyKey(), &value).error == StoreError::kNotFound);

  REQUIRE(StoreOk(store->ApplyLocalBatch(FixtureEntry(1))));
  store->InjectFailureForTest(StoreFault::kReadMetaAfterWrite);
  status = store->ApplyLocalBatch(FixtureEntry(2));
  REQUIRE(status.ok());
  status = store->ReadMeta(&meta);
  CHECK(status.error == StoreError::kIoError);
  CHECK(status.detail.find("ReadMeta after successful Write") != std::string::npos);
  REQUIRE(StoreOk(store->ReadMeta(&meta)));
  CHECK(meta.last_applied_index == 2);
  REQUIRE(StoreOk(store->ApplyLocalBatch(FixtureEntry(3))));
  REQUIRE(StoreOk(store->ReadMeta(&meta)));
  CHECK(meta.last_applied_index == 3);
  Digest durable{};
  REQUIRE(StoreOk(store->CanonicalStateDigest(&durable)));
  store.reset();
  store = OpenStore(temp.path);
  REQUIRE(store != nullptr);
  Digest recovered{};
  REQUIRE(StoreOk(store->CanonicalStateDigest(&recovered)));
  CHECK(recovered == durable);
  store->InjectFailureForTest(StoreFault::kDeriveLink);
  REQUIRE(StoreOk(store->ApplyLocalBatch(FixtureEntry(4))));
  CHECK(store->ConsumeFailureForTest(StoreFault::kDerivePrune) == false);
  CHECK(store->ConsumeFailureForTest(StoreFault::kDeriveLink));
  CHECK(store->ConsumeFailureForTest(StoreFault::kDeriveLink) == false);
  store->InjectFailureForTest(StoreFault::kDerivePrune);
  REQUIRE(StoreOk(store->ApplyLocalBatch(FixtureEntry(5))));
  CHECK(store->ConsumeFailureForTest(StoreFault::kDerivePrune));
  REQUIRE(StoreOk(store->ApplyLocalBatch(FixtureEntry(6))));
  REQUIRE(StoreOk(store->ReadMeta(&meta)));
  CHECK(meta.last_applied_index == 6);
}

void TestKillNineAfterAtomicBatch() {
  TempDirectory temp("kill-nine");
  REQUIRE(fs::create_directories(temp.path));
  auto store = OpenStore(temp.path, true);
  REQUIRE(store != nullptr);
  REQUIRE(StoreOk(store->ApplyLocalBatch(FixtureEntry(1))));
  store.reset();

  const pid_t child = ::fork();
  REQUIRE(child >= 0);
  if (child == 0) {
    ::execl("/proc/self/exe", "store_test", "--kill-child", temp.path.c_str(), nullptr);
    ::_exit(127);
  }
  int wait_status = 0;
  REQUIRE(::waitpid(child, &wait_status, 0) == child);
  REQUIRE(WIFSIGNALED(wait_status));
  CHECK(WTERMSIG(wait_status) == SIGKILL);
  std::printf("OBSERVED_CHILD_KILLED_BY_SIGNAL=%d\n", WTERMSIG(wait_status));

  store = OpenStore(temp.path);
  REQUIRE(store != nullptr);
  ShardMeta meta;
  REQUIRE(StoreOk(store->ReadMeta(&meta)));
  CHECK(meta.last_applied_index == 2);
  CHECK(meta.last_applied_term == 7);
  Bytes value;
  REQUIRE(StoreOk(store->ReadRecord(RecordKind::kFamilyFence, FixtureFamilyKey(), &value)));
  FamilyFence fence;
  std::string error;
  REQUIRE(DecodeFamilyFence(value, &fence, &error));
  CHECK(fence.current_root_generation == 2);
  OperationRecordKey operation_key{FixtureFamily(), "operation"};
  REQUIRE(StoreOk(store->ReadRecord(RecordKind::kOperation,
                                    EncodeOperationRecordKey(operation_key), &value)));
  OperationRecord operation;
  REQUIRE(DecodeOperationRecord(value, &operation, &error));
  CHECK(operation.final_receipt.apply_index == 2);
  CHECK(operation.final_receipt.root_generation == 2);
  const Bytes unique_key = EncodeNodeUniqueKey(NodeUniqueKey{FixtureFamily(), {0xaa}});
  REQUIRE(StoreOk(store->ReadRecord(RecordKind::kNodeUniqueIndex, unique_key, &value)));
  NodeUniqueIndex unique;
  REQUIRE(DecodeNodeUniqueIndex(value, &unique, &error));
  const NodeRecordKey node_key{FixtureFamily(), unique.node_id};
  REQUIRE(StoreOk(store->ReadRecord(RecordKind::kNode, EncodeNodeRecordKey(node_key), &value)));
}

void TestMissingCurrentNeverColdInitializesExistingContent() {
  TempDirectory temp("missing-current");
  REQUIRE(fs::create_directories(temp.path));
  auto store = OpenStore(temp.path, true);
  REQUIRE(store != nullptr);
  REQUIRE(StoreOk(store->ApplyLocalBatch(FixtureEntry(1))));
  Digest before{};
  REQUIRE(StoreOk(store->CanonicalStateDigest(&before)));
  store.reset();

  std::error_code filesystem_error;
  const fs::path current = temp.path / "CURRENT";
  const fs::path hidden = temp.path / "CURRENT.hidden";
  fs::rename(current, hidden, filesystem_error);
  REQUIRE(!filesystem_error);
  OpenStoreOptions options;
  options.path = temp.path.string();
  options.initialize_new = true;
  std::unique_ptr<Store> attempted;
  const StoreStatus refused = Store::Open(options, &attempted);
  CHECK(refused.error == StoreError::kCorruption);
  CHECK(attempted == nullptr);
  CHECK(!fs::exists(current));
  CHECK(fs::exists(hidden));

  fs::rename(hidden, current, filesystem_error);
  REQUIRE(!filesystem_error);
  store = OpenStore(temp.path);
  REQUIRE(store != nullptr);
  Digest recovered{};
  REQUIRE(StoreOk(store->CanonicalStateDigest(&recovered)));
  CHECK(recovered == before);
}

void TestCheckpointDigestAndTailReplay() {
  TempDirectory temp("checkpoint-tail");
  REQUIRE(fs::create_directories(temp.path));
  auto store = OpenStore(temp.path / "source", true);
  REQUIRE(store != nullptr);
  REQUIRE(StoreOk(store->ApplyLocalBatch(FixtureEntry(1))));
  const std::string checkpoint_path = (temp.path / "checkpoint").string();
  CheckpointInfo checkpoint;
  REQUIRE(StoreOk(store->CreateCheckpoint(checkpoint_path, &checkpoint)));
  CHECK(checkpoint.descriptor.last_included_index == 1);
  CHECK(checkpoint.descriptor.last_included_term == 7);
  CHECK(!checkpoint.manifest.empty());
  REQUIRE(StoreOk(Store::VerifyCheckpoint(checkpoint_path, checkpoint)));
  Digest checkpoint_digest{};
  REQUIRE(StoreOk(store->CanonicalStateDigest(&checkpoint_digest)));
  CHECK(checkpoint_digest == checkpoint.canonical_state_digest);

  auto checkpoint_store = OpenStore(checkpoint_path);
  REQUIRE(checkpoint_store != nullptr);
  Digest reopened_checkpoint_digest{};
  REQUIRE(StoreOk(checkpoint_store->CanonicalStateDigest(&reopened_checkpoint_digest)));
  CHECK(reopened_checkpoint_digest == checkpoint.canonical_state_digest);

  REQUIRE(StoreOk(store->ApplyLocalBatch(FixtureEntry(2))));
  REQUIRE(StoreOk(checkpoint_store->ApplyLocalBatch(FixtureEntry(2))));
  Digest source_tail_digest{};
  Digest checkpoint_tail_digest{};
  REQUIRE(StoreOk(store->CanonicalStateDigest(&source_tail_digest)));
  REQUIRE(StoreOk(checkpoint_store->CanonicalStateDigest(&checkpoint_tail_digest)));
  CHECK(source_tail_digest == checkpoint_tail_digest);
  CHECK(source_tail_digest != checkpoint_digest);
  checkpoint_store.reset();
  store.reset();

  {
    std::ofstream unexpected(checkpoint_path + "/unexpected.txt");
    unexpected << "manifest mutation";
    unexpected.close();
  }
  StoreStatus mutated = Store::VerifyCheckpoint(checkpoint_path, checkpoint);
  CHECK(mutated.error == StoreError::kCorruption);
}

void TestCheckpointBookkeepingOutsideCanonicalState() {
  TempDirectory temp("checkpoint-bookkeeping");
  REQUIRE(fs::create_directories(temp.path));
  auto store = OpenStore(temp.path / "source", true);
  REQUIRE(store != nullptr);
  REQUIRE(StoreOk(store->ApplyLocalBatch(FixtureEntry(1))));
  Digest without_checkpoint{};
  REQUIRE(StoreOk(store->CanonicalStateDigest(&without_checkpoint)));

  const std::string checkpoint_path = (temp.path / "checkpoint").string();
  CheckpointInfo checkpoint;
  REQUIRE(StoreOk(store->CreateCheckpoint(checkpoint_path, &checkpoint)));
  Digest with_checkpoint{};
  REQUIRE(StoreOk(store->CanonicalStateDigest(&with_checkpoint)));
  CHECK(with_checkpoint == without_checkpoint);
  CHECK(checkpoint.canonical_state_digest == without_checkpoint);

  std::vector<StoredRecord> records;
  REQUIRE(StoreOk(store->ScanRecords(RecordKind::kShardMeta, &records)));
  REQUIRE(records.size() == 1);
  CHECK(records[0].kind == RecordKind::kShardMeta);
  CHECK(records[0].key == EncodeShardMetaKey());
  REQUIRE(StoreOk(store->ScanRecords(RecordKind::kCheckpoint, &records)));
  REQUIRE(records.size() == 2);
  bool numbered_checkpoint = false;
  bool latest_checkpoint = false;
  for (const StoredRecord& record : records) {
    CHECK(record.kind == RecordKind::kCheckpoint);
    numbered_checkpoint = numbered_checkpoint || record.key == EncodeCheckpointKey(1);
    latest_checkpoint = latest_checkpoint || record.key == EncodeCheckpointLatestKey();
    Checkpoint decoded;
    std::string error;
    CHECK(DecodeCheckpoint(record.value, &decoded, &error));
  }
  CHECK(numbered_checkpoint);
  CHECK(latest_checkpoint);

  auto exported = OpenStore(checkpoint_path);
  REQUIRE(exported != nullptr);
  Digest exported_digest{};
  REQUIRE(StoreOk(exported->CanonicalStateDigest(&exported_digest)));
  CHECK(exported_digest == without_checkpoint);
  REQUIRE(StoreOk(exported->ScanRecords(RecordKind::kCheckpoint, &records)));
  CHECK(records.empty());
  exported.reset();

  // Local checkpoint history, even a damaged old CLATEST value, cannot change
  // the replicated business digest or poison a shard-meta scan.
  store.reset();
  REQUIRE(PutRawRecordForTest(temp.path / "source", 0, EncodeCheckpointLatestKey(), Bytes{'x'}));
  store = OpenStore(temp.path / "source");
  REQUIRE(store != nullptr);
  Digest corrupt_old_latest{};
  REQUIRE(StoreOk(store->CanonicalStateDigest(&corrupt_old_latest)));
  CHECK(corrupt_old_latest == without_checkpoint);
  REQUIRE(StoreOk(store->ScanRecords(RecordKind::kShardMeta, &records)));
  REQUIRE(records.size() == 1);
  CHECK(records[0].key == EncodeShardMetaKey());
  const StoreStatus corrupt_checkpoint = store->ScanRecords(RecordKind::kCheckpoint, &records);
  CHECK(corrupt_checkpoint.error == StoreError::kCorruption);
  CHECK(records.empty());
}

void TestFailedCheckpointPreservesPublication() {
  TempDirectory temp("checkpoint-publication");
  REQUIRE(fs::create_directories(temp.path));
  auto store = OpenStore(temp.path / "source", true);
  REQUIRE(store != nullptr);
  REQUIRE(StoreOk(store->ApplyLocalBatch(FixtureEntry(1))));
  CheckpointInfo published;
  REQUIRE(StoreOk(store->CreateCheckpoint((temp.path / "checkpoint-1").string(), &published)));
  Bytes old_latest;
  REQUIRE(StoreOk(store->ReadRecord(RecordKind::kCheckpoint,
                                    EncodeCheckpointLatestKey(), &old_latest)));
  REQUIRE(StoreOk(store->ApplyLocalBatch(FixtureEntry(2))));
  Digest before_failure{};
  REQUIRE(StoreOk(store->CanonicalStateDigest(&before_failure)));

  const fs::path blocker = temp.path / "not-a-directory";
  {
    std::ofstream output(blocker);
    output << "force checkpoint export failure";
  }
  CheckpointInfo failed = published;
  const std::string failed_destination = (blocker / "checkpoint-2").string();
  const StoreStatus status = store->CreateCheckpoint(failed_destination, &failed);
  CHECK(!status.ok());
  CHECK(status.detail.find("export RocksDB checkpoint") != std::string::npos);
  CHECK(failed.manifest.empty());
  CHECK(failed.descriptor.last_included_index == 0);
  CHECK(failed.manifest_digest == Digest{});
  CHECK(failed.canonical_state_digest == Digest{});

  // Reopen to inspect the durable publication markers, not an in-memory result.
  store.reset();
  store = OpenStore(temp.path / "source");
  REQUIRE(store != nullptr);
  Bytes current_latest;
  REQUIRE(StoreOk(store->ReadRecord(RecordKind::kCheckpoint,
                                    EncodeCheckpointLatestKey(), &current_latest)));
  CHECK(current_latest == old_latest);
  Bytes value;
  CHECK(store->ReadRecord(RecordKind::kCheckpoint, EncodeCheckpointKey(2), &value).error ==
        StoreError::kNotFound);
  std::vector<StoredRecord> records;
  REQUIRE(StoreOk(store->ScanRecords(RecordKind::kCheckpoint, &records)));
  CHECK(records.size() == 2);
  Digest after_failure{};
  REQUIRE(StoreOk(store->CanonicalStateDigest(&after_failure)));
  CHECK(after_failure == before_failure);
}

void TestScanRejectsEmptyAndMalformedKeys() {
  TempDirectory temp("scan-malformed-keys");
  REQUIRE(fs::create_directories(temp.path));
  std::vector<StoredRecord> records;

  auto empty_meta = OpenStoreWithRawKey(temp.path / "empty-meta", 0, Bytes{});
  REQUIRE(empty_meta != nullptr);
  CHECK(empty_meta->ScanRecords(RecordKind::kShardMeta, &records).error == StoreError::kCorruption);
  CHECK(records.empty());
  CHECK(empty_meta->ScanRecords(RecordKind::kCheckpoint, &records).error == StoreError::kCorruption);
  CHECK(records.empty());

  auto bad_meta = OpenStoreWithRawKey(temp.path / "bad-meta", 0, Bytes{'Z'});
  REQUIRE(bad_meta != nullptr);
  CHECK(bad_meta->ScanRecords(RecordKind::kShardMeta, &records).error == StoreError::kCorruption);
  CHECK(records.empty());
  CHECK(bad_meta->ScanRecords(RecordKind::kCheckpoint, &records).error == StoreError::kCorruption);
  CHECK(records.empty());

  auto empty_node = OpenStoreWithRawKey(temp.path / "empty-node", 2, Bytes{});
  REQUIRE(empty_node != nullptr);
  CHECK(empty_node->ScanRecords(RecordKind::kNode, &records).error == StoreError::kCorruption);
  CHECK(records.empty());
  CHECK(empty_node->ScanRecords(RecordKind::kNodeUniqueIndex, &records).error ==
        StoreError::kCorruption);
  CHECK(records.empty());
}

void TestReadOnlyCheckpointRejectsApply() {
  TempDirectory temp("read-only");
  REQUIRE(fs::create_directories(temp.path));
  auto store = OpenStore(temp.path / "source", true);
  REQUIRE(store != nullptr);
  REQUIRE(StoreOk(store->ApplyLocalBatch(FixtureEntry(1))));
  CheckpointInfo checkpoint;
  REQUIRE(StoreOk(store->CreateCheckpoint((temp.path / "checkpoint").string(), &checkpoint)));
  auto read_only = OpenStore(temp.path / "checkpoint", false, true);
  REQUIRE(read_only != nullptr);
  CHECK(read_only->read_only());
  const StoreStatus status = read_only->ApplyLocalBatch(FixtureEntry(2));
  CHECK(status.error == StoreError::kInvalidArgument);
}

}  // namespace
}  // namespace dfkv::cyclestore

int main(int argc, char** argv) {
  using namespace dfkv::cyclestore;
  if (argc == 3 && std::string(argv[1]) == "--kill-child") return CrashChildMain(argv[2]);
  test::suite.Case("AtomicApplyAndConflictRecovery", TestAtomicApplyAndConflictRecovery);
  test::suite.Case("FaultInjectionPreservesWriteBoundaries", TestFaultInjectionPreservesWriteBoundaries);
  test::suite.Case("KillNineAfterAtomicBatch", TestKillNineAfterAtomicBatch);
  test::suite.Case("MissingCurrentNeverColdInitializesExistingContent", TestMissingCurrentNeverColdInitializesExistingContent);
  test::suite.Case("CheckpointDigestAndTailReplay", TestCheckpointDigestAndTailReplay);
  test::suite.Case("CheckpointBookkeepingOutsideCanonicalState", TestCheckpointBookkeepingOutsideCanonicalState);
  test::suite.Case("FailedCheckpointPreservesPublication", TestFailedCheckpointPreservesPublication);
  test::suite.Case("ScanRejectsEmptyAndMalformedKeys", TestScanRejectsEmptyAndMalformedKeys);
  test::suite.Case("ReadOnlyCheckpointRejectsApply", TestReadOnlyCheckpointRejectsApply);
  return test::suite.Finish();
}
