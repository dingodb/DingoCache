#include "cyclestore/store.h"

#include <openssl/evp.h>
#include <rocksdb/utilities/checkpoint.h>
#include <rocksdb/db.h>
#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/write_batch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <system_error>
#include <utility>

namespace dfkv::cyclestore {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t kColumnFamilyCount = 6;
constexpr std::array<const char*, kColumnFamilyCount> kColumnFamilyNames = {
    "meta", "family", "node", "lease", "operation", "expiry",
};

std::size_t ColumnFamilyIndex(RecordKind kind) {
  switch (kind) {
    case RecordKind::kShardMeta:
    case RecordKind::kCheckpoint: return 0;
    case RecordKind::kFamilyFence: return 1;
    case RecordKind::kNode:
    case RecordKind::kNodeUniqueIndex: return 2;
    case RecordKind::kLease: return 3;
    case RecordKind::kOperation:
    case RecordKind::kEvidenceCapability: return 4;
    case RecordKind::kExpiryIndex: return 5;
  }
  return kColumnFamilyCount;
}

rocksdb::Slice Slice(const Bytes& bytes) {
  return rocksdb::Slice(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

std::string HexForLog(const Bytes& bytes) {
  static const char digits[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (const std::uint8_t byte : bytes) {
    out.push_back(digits[byte >> 4]);
    out.push_back(digits[byte & 15]);
  }
  return out;
}

StoreStatus Failure(StoreError error, std::string detail) {
  return StoreStatus{error, std::move(detail)};
}

StoreStatus FromRocks(const rocksdb::Status& status, const char* operation) {
  if (status.ok()) return {};
  std::string detail = operation;
  detail += ": ";
  detail += status.ToString();
  if (status.IsNotFound()) return Failure(StoreError::kNotFound, std::move(detail));
  if (status.IsCorruption()) return Failure(StoreError::kCorruption, std::move(detail));
  if (status.IsInvalidArgument()) return Failure(StoreError::kInvalidArgument, std::move(detail));
  if (status.IsIOError() || status.IsNoSpace()) return Failure(StoreError::kIoError, std::move(detail));
  return Failure(StoreError::kUnavailable, std::move(detail));
}

bool DecodeRecordKey(RecordKind kind, const Bytes& key, std::string* error) {
  switch (kind) {
    case RecordKind::kShardMeta: {
      if (key == EncodeShardMetaKey()) return true;
      *error = "shard meta key must be S";
      return false;
    }
    case RecordKind::kCheckpoint: {
      std::uint64_t index = 0;
      return DecodeCheckpointKey(key, &index, error) || key == EncodeCheckpointLatestKey();
    }
    case RecordKind::kFamilyFence: {
      FamilyKey decoded;
      return DecodeFamilyFenceKey(key, &decoded, error);
    }
    case RecordKind::kNode: {
      NodeRecordKey decoded;
      return DecodeNodeRecordKey(key, &decoded, error);
    }
    case RecordKind::kNodeUniqueIndex: {
      NodeUniqueKey decoded;
      return DecodeNodeUniqueKey(key, &decoded, error);
    }
    case RecordKind::kLease: {
      LeaseRecordKey decoded;
      return DecodeLeaseRecordKey(key, &decoded, error);
    }
    case RecordKind::kOperation: {
      OperationRecordKey decoded;
      return DecodeOperationRecordKey(key, &decoded, error);
    }
    case RecordKind::kExpiryIndex: {
      ExpiryIndexKey decoded;
      return DecodeExpiryIndexKey(key, &decoded, error);
    }
    case RecordKind::kEvidenceCapability: {
      EvidenceCapabilityKey decoded;
      return DecodeEvidenceCapabilityKey(key, &decoded, error);
    }
  }
  *error = "unknown record kind";
  return false;
}

bool DecodeRecordValue(RecordKind kind, const Bytes& value, std::string* error) {
  switch (kind) {
    case RecordKind::kShardMeta: { ShardMeta v; return DecodeShardMeta(value, &v, error); }
    case RecordKind::kCheckpoint: { Checkpoint v; return DecodeCheckpoint(value, &v, error); }
    case RecordKind::kFamilyFence: { FamilyFence v; return DecodeFamilyFence(value, &v, error); }
    case RecordKind::kNode: { NodeRecord v; return DecodeNodeRecord(value, &v, error); }
    case RecordKind::kNodeUniqueIndex: { NodeUniqueIndex v; return DecodeNodeUniqueIndex(value, &v, error); }
    case RecordKind::kLease: { LeaseRecord v; return DecodeLeaseRecord(value, &v, error); }
    case RecordKind::kOperation: { OperationRecord v; return DecodeOperationRecord(value, &v, error); }
    case RecordKind::kExpiryIndex: { ExpiryIndex v; return DecodeExpiryIndex(value, &v, error); }
    case RecordKind::kEvidenceCapability: {
      EvidenceCapabilityRecord v; return DecodeEvidenceCapability(value, &v, error);
    }
  }
  *error = "unknown record kind";
  return false;
}

void Put32(Bytes* out, std::uint32_t value) {
  for (int shift = 24; shift >= 0; shift -= 8) out->push_back(static_cast<std::uint8_t>(value >> shift));
}

void Put64(Bytes* out, std::uint64_t value) {
  for (int shift = 56; shift >= 0; shift -= 8) out->push_back(static_cast<std::uint8_t>(value >> shift));
}

bool PutLP(Bytes* out, const std::string& value) {
  if (value.size() > std::numeric_limits<std::uint32_t>::max()) return false;
  Put32(out, static_cast<std::uint32_t>(value.size()));
  out->insert(out->end(), value.begin(), value.end());
  return true;
}

StoreStatus HashFile(const fs::path& path, Digest* digest) {
  EVP_MD_CTX* context = EVP_MD_CTX_new();
  if (context == nullptr) return Failure(StoreError::kUnavailable, "EVP_MD_CTX_new failed");
  struct ContextGuard {
    EVP_MD_CTX* context;
    ~ContextGuard() { EVP_MD_CTX_free(context); }
  } guard{context};
  if (EVP_DigestInit_ex(context, EVP_sha256(), nullptr) != 1)
    return Failure(StoreError::kUnavailable, "EVP_DigestInit_ex(SHA-256) failed");
  std::ifstream input(path, std::ios::binary);
  if (!input) return Failure(StoreError::kIoError, "cannot open checkpoint file: " + path.string());
  std::array<char, 1024 * 1024> buffer{};
  for (;;) {
    input.read(buffer.data(), buffer.size());
    const std::streamsize count = input.gcount();
    if (count > 0 && EVP_DigestUpdate(context, buffer.data(), static_cast<std::size_t>(count)) != 1)
      return Failure(StoreError::kUnavailable, "EVP_DigestUpdate failed");
    if (input.eof()) break;
    if (!input) return Failure(StoreError::kIoError, "checkpoint file read failed: " + path.string());
  }
  unsigned int size = 0;
  if (EVP_DigestFinal_ex(context, digest->data(), &size) != 1 || size != digest->size())
    return Failure(StoreError::kUnavailable, "EVP_DigestFinal_ex failed");
  return {};
}

StoreStatus ManifestDigest(const std::vector<CheckpointManifestEntry>& manifest, Digest* digest) {
  Bytes canonical;
  Put32(&canonical, kRecordSchemaVersion);
  Put64(&canonical, manifest.size());
  for (const auto& entry : manifest) {
    if (entry.path.size() > std::numeric_limits<std::uint32_t>::max())
      return Failure(StoreError::kInvalidArgument, "checkpoint manifest path too long");
    Put32(&canonical, static_cast<std::uint32_t>(entry.path.size()));
    canonical.insert(canonical.end(), entry.path.begin(), entry.path.end());
    Put64(&canonical, entry.size_bytes);
    canonical.insert(canonical.end(), entry.sha256.begin(), entry.sha256.end());
  }
  *digest = Sha256(canonical);
  return {};
}

}  // namespace

struct Store::Impl {
  std::string path;
  bool read_only = false;
  bool sync_writes = true;
  std::unique_ptr<rocksdb::DB> db;
  std::vector<rocksdb::ColumnFamilyHandle*> handles;
  mutable std::mutex apply_mutex;
  std::atomic<StoreFault> pending_fault{StoreFault::kNone};

  ~Impl() {
    for (rocksdb::ColumnFamilyHandle* handle : handles) delete handle;
    db.reset();
  }
};

Store::Store(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Store::~Store() = default;

StoreStatus Store::Open(const OpenStoreOptions& options, std::unique_ptr<Store>* output) {
  if (output == nullptr) return Failure(StoreError::kInvalidArgument, "null store output");
  output->reset();
  if (options.path.empty()) return Failure(StoreError::kInvalidArgument, "empty store path");
  if (options.read_only && options.initialize_new)
    return Failure(StoreError::kInvalidArgument, "read-only store cannot initialize");
  const fs::path store_path(options.path);
  const fs::path current = store_path / "CURRENT";
  std::error_code filesystem_error;
  const bool path_exists = fs::exists(store_path, filesystem_error);
  if (filesystem_error) return Failure(StoreError::kIoError, filesystem_error.message());
  bool empty_directory = false;
  if (path_exists) {
    if (!fs::is_directory(store_path, filesystem_error))
      return Failure(StoreError::kInvalidArgument, "store path is not a directory");
    if (filesystem_error) return Failure(StoreError::kIoError, filesystem_error.message());
    empty_directory = fs::directory_iterator(store_path, filesystem_error) ==
                      fs::directory_iterator();
    if (filesystem_error) return Failure(StoreError::kIoError, filesystem_error.message());
  }
  const bool had_current = fs::exists(current, filesystem_error);
  if (filesystem_error) return Failure(StoreError::kIoError, filesystem_error.message());
  const bool allow_new_directory = !path_exists || empty_directory;
  if (options.initialize_new && path_exists && !empty_directory && !had_current)
    return Failure(StoreError::kCorruption,
                   "nonempty store is missing CURRENT; refusing cold initialization over existing content");

  rocksdb::Options db_options;
  db_options.create_if_missing = options.initialize_new && allow_new_directory;
  db_options.create_missing_column_families = options.initialize_new && allow_new_directory;
  std::vector<rocksdb::ColumnFamilyDescriptor> descriptors;
  descriptors.reserve(kColumnFamilyCount + 1);
  for (const char* name : kColumnFamilyNames)
    descriptors.emplace_back(name, rocksdb::ColumnFamilyOptions());
  descriptors.emplace_back(rocksdb::kDefaultColumnFamilyName, rocksdb::ColumnFamilyOptions());
  auto impl = std::make_unique<Impl>();
  impl->path = options.path;
  impl->read_only = options.read_only;
  impl->sync_writes = options.sync_writes;
  rocksdb::DB* raw_db = nullptr;
  rocksdb::Status status;
  if (options.read_only) {
    status = rocksdb::DB::OpenForReadOnly(db_options, options.path, descriptors,
                                         &impl->handles, &raw_db);
  } else {
    status = rocksdb::DB::Open(db_options, options.path, descriptors, &impl->handles, &raw_db);
  }
  if (!status.ok()) {
    for (rocksdb::ColumnFamilyHandle* handle : impl->handles) delete handle;
    impl->handles.clear();
    return FromRocks(status, "open RocksDB column families");
  }
  impl->db.reset(raw_db);
  std::unique_ptr<Store> store(new Store(std::move(impl)));
  ShardMeta meta;
  StoreStatus read = store->ReadMeta(&meta);
  if (read.error == StoreError::kNotFound && options.initialize_new && !had_current) {
    meta.data_epoch = 1;
    meta.recovery_state = RecoveryState::kReady;
    rocksdb::WriteBatch batch;
    const Bytes key = EncodeShardMetaKey();
    const Bytes value = EncodeShardMeta(meta);
    rocksdb::WriteOptions initial_write;
    initial_write.sync = options.sync_writes;
    initial_write.disableWAL = false;
    status = store->impl_->db->Put(initial_write, store->impl_->handles[0],
                                   Slice(key), Slice(value));
    if (!status.ok()) return FromRocks(status, "initialize shard meta");
    read = store->ReadMeta(&meta);
  }
  if (!read.ok()) {
    if (read.error == StoreError::kNotFound)
      return Failure(StoreError::kCorruption, "existing database is missing shard meta; refusing cold initialization");
    return read;
  }
  if (meta.recovery_state != RecoveryState::kReady)
    return Failure(StoreError::kUnavailable, "database recovery state is not ready");
  *output = std::move(store);
  return {};
}

StoreStatus Store::ReadMeta(ShardMeta* meta) const {
  if (meta == nullptr) return Failure(StoreError::kInvalidArgument, "null shard meta output");
  StoreFault expected = StoreFault::kReadMetaAfterWrite;
  if (impl_->pending_fault.compare_exchange_strong(expected, StoreFault::kNone))
    return Failure(StoreError::kIoError, "injected Store fault: ReadMeta after successful Write");
  std::string raw;
  const rocksdb::Status status = impl_->db->Get(rocksdb::ReadOptions(), impl_->handles[0],
                                                 Slice(EncodeShardMetaKey()), &raw);
  if (!status.ok()) return FromRocks(status, "read shard meta");
  Bytes value(raw.begin(), raw.end());
  std::string error;
  if (!DecodeShardMeta(value, meta, &error)) return Failure(StoreError::kCorruption, error);
  return {};
}

StoreStatus Store::ReadRecord(RecordKind kind, const Bytes& key, Bytes* value) const {
  if (value == nullptr) return Failure(StoreError::kInvalidArgument, "null record output");
  value->clear();
  const std::size_t cf = ColumnFamilyIndex(kind);
  if (cf == kColumnFamilyCount) return Failure(StoreError::kInvalidArgument, "unknown record kind");
  std::string decode_error;
  if (!DecodeRecordKey(kind, key, &decode_error))
    return Failure(StoreError::kInvalidArgument, decode_error);
  std::string raw;
  const rocksdb::Status status = impl_->db->Get(rocksdb::ReadOptions(), impl_->handles[cf],
                                                 Slice(key), &raw);
  if (!status.ok()) return FromRocks(status, "read record");
  value->assign(raw.begin(), raw.end());
  if (!DecodeRecordValue(kind, *value, &decode_error)) {
    value->clear();
    return Failure(StoreError::kCorruption, decode_error);
  }
  return {};
}

StoreStatus Store::ScanRecords(RecordKind kind, std::vector<StoredRecord>* records) const {
  if (records == nullptr) return Failure(StoreError::kInvalidArgument, "null scan output");
  records->clear();
  const std::size_t cf = ColumnFamilyIndex(kind);
  if (cf == kColumnFamilyCount) return Failure(StoreError::kInvalidArgument, "unknown record kind");
  std::lock_guard<std::mutex> lock(impl_->apply_mutex);
  std::unique_ptr<rocksdb::Iterator> iterator(
      impl_->db->NewIterator(rocksdb::ReadOptions(), impl_->handles[cf]));
  std::vector<StoredRecord> scanned;
  for (iterator->SeekToFirst(); iterator->Valid(); iterator->Next()) {
    StoredRecord record;
    record.kind = kind;
    const rocksdb::Slice key = iterator->key();
    const rocksdb::Slice value = iterator->value();
    record.key.assign(key.data(), key.data() + key.size());
    record.value.assign(value.data(), value.data() + value.size());
    if (record.key.empty()) return Failure(StoreError::kCorruption, "record key must not be empty");
    if (kind == RecordKind::kShardMeta && record.key != EncodeShardMetaKey()) {
      std::uint64_t snapshot_index = 0;
      std::string checkpoint_error;
      if (DecodeCheckpointKey(record.key, &snapshot_index, &checkpoint_error) ||
          record.key == EncodeCheckpointLatestKey()) continue;
    }
    if (kind == RecordKind::kCheckpoint && record.key == EncodeShardMetaKey()) continue;
    if ((kind == RecordKind::kNode && record.key.front() != 'N') ||
        (kind == RecordKind::kNodeUniqueIndex && record.key.front() != 'U') ||
        (kind == RecordKind::kOperation && record.key.front() != 'O') ||
        (kind == RecordKind::kEvidenceCapability && record.key.front() != 'V')) continue;
    std::string decode_error;
    if (!DecodeRecordKey(kind, record.key, &decode_error) ||
        !DecodeRecordValue(kind, record.value, &decode_error))
      return Failure(StoreError::kCorruption, decode_error);
    scanned.push_back(std::move(record));
  }
  if (!iterator->status().ok()) return FromRocks(iterator->status(), "scan records");
  *records = std::move(scanned);
  return {};
}

StoreStatus Store::ReadExpiryDueBatch(std::int64_t now_ms, std::size_t limit,
                                      std::vector<StoredRecord>* records,
                                      const Bytes* after_key, Bytes* next_key) const {
  if (records == nullptr) return Failure(StoreError::kInvalidArgument, "null expiry batch output");
  records->clear();
  if (next_key != nullptr) next_key->clear();
  if (limit == 0 || limit > 4096)
    return Failure(StoreError::kInvalidArgument, "expiry batch limit must be in [1,4096]");
  std::lock_guard<std::mutex> lock(impl_->apply_mutex);
  std::unique_ptr<rocksdb::Iterator> iterator(
      impl_->db->NewIterator(rocksdb::ReadOptions(), impl_->handles[5]));
  std::vector<StoredRecord> selected;
  selected.reserve(limit);
  if (after_key != nullptr && !after_key->empty()) {
    iterator->Seek(Slice(*after_key));
    if (iterator->Valid() && iterator->key().compare(Slice(*after_key)) == 0) iterator->Next();
  } else {
    iterator->SeekToFirst();
  }
  for (; iterator->Valid() && selected.size() < limit; iterator->Next()) {
    ExpiryIndexKey key;
    std::string decode_error;
    const rocksdb::Slice raw_key = iterator->key();
    const Bytes key_bytes(raw_key.data(), raw_key.data() + raw_key.size());
    if (!DecodeExpiryIndexKey(key_bytes, &key, &decode_error))
      return Failure(StoreError::kCorruption, decode_error);
    // Retention covers the complete retry window; its exact endpoint is not
    // yet collectable. This also agrees with S0's strict gc_at < now rule.
    if (key.gc_at_ms >= now_ms) break;
    ExpiryIndex value;
    const rocksdb::Slice raw_value = iterator->value();
    const Bytes value_bytes(raw_value.data(), raw_value.data() + raw_value.size());
    if (!DecodeExpiryIndex(value_bytes, &value, &decode_error))
      return Failure(StoreError::kCorruption, decode_error);
    selected.push_back(StoredRecord{RecordKind::kExpiryIndex, std::move(key_bytes),
                                    std::move(value_bytes)});
  }
  if (next_key != nullptr && selected.size() == limit && iterator->Valid())
    *next_key = selected.back().key;
  if (!iterator->status().ok()) return FromRocks(iterator->status(), "bounded expiry scan");
  *records = std::move(selected);
  return {};
}

StoreStatus Store::ApplyLocalBatch(const JournalEntry& entry) {
  if (impl_->read_only) return Failure(StoreError::kInvalidArgument, "read-only store cannot apply");
  if (entry.apply_index == 0 || entry.command_ordinal == 0)
    return Failure(StoreError::kInvalidArgument, "apply index and command ordinal must be nonzero");
  std::lock_guard<std::mutex> lock(impl_->apply_mutex);
  // ReadMeta-after-write faults belong to the next caller read, not this
  // mandatory pre-write sequencing read. Keep one-shot injection pending.
  const StoreFault injected = impl_->pending_fault.exchange(StoreFault::kNone);
  ShardMeta meta;
  StoreStatus status = ReadMeta(&meta);
  impl_->pending_fault.store(injected);
  if (!status.ok()) return status;
  if (entry.apply_index != meta.last_applied_index + 1)
    return Failure(StoreError::kApplyIndexConflict,
                   "local apply index must be last_applied_index + 1");
  rocksdb::WriteBatch batch;
  std::set<Bytes> mutation_keys;
  for (const auto& mutation : entry.mutations) {
    Bytes mutation_key{static_cast<std::uint8_t>(mutation.kind)};
    mutation_key.insert(mutation_key.end(), mutation.key.begin(), mutation.key.end());
    if (!mutation_keys.insert(mutation_key).second) {
      return Failure(StoreError::kInvalidArgument,
                     "duplicate record key in atomic batch: kind=" +
                         std::to_string(static_cast<unsigned>(mutation.kind)) + " hex=" + HexForLog(mutation_key));
    }
    const std::size_t cf = ColumnFamilyIndex(mutation.kind);
    if (cf == kColumnFamilyCount || mutation.kind == RecordKind::kShardMeta ||
        mutation.kind == RecordKind::kCheckpoint)
      return Failure(StoreError::kInvalidArgument,
                     "application batches must use business CF mutations only");
    std::string decode_error;
    if (!DecodeRecordKey(mutation.kind, mutation.key, &decode_error))
      return Failure(StoreError::kInvalidArgument, decode_error);
    if (!mutation.erase && !DecodeRecordValue(mutation.kind, mutation.value, &decode_error))
      return Failure(StoreError::kInvalidArgument, decode_error);
    if (mutation.erase) {
      if (!mutation.value.empty()) return Failure(StoreError::kInvalidArgument, "delete mutation has value");
      batch.Delete(impl_->handles[cf], Slice(mutation.key));
    } else {
      batch.Put(impl_->handles[cf], Slice(mutation.key), Slice(mutation.value));
    }
  }
  if (entry.authoritative_time_ms != kNoAuthoritativeTime) {
    if (entry.authoritative_time_ms < meta.last_accepted_wall_time_ms)
      return Failure(StoreError::kInvalidArgument, "authoritative time regression");
    meta.last_accepted_wall_time_ms = entry.authoritative_time_ms;
  }
  if (entry.data_epoch != 0) {
    if (entry.data_epoch <= meta.data_epoch)
      return Failure(StoreError::kInvalidArgument, "data epoch must advance");
    meta.data_epoch = entry.data_epoch;
  }
  if (entry.new_node_count > std::numeric_limits<std::uint64_t>::max() - meta.next_node_ordinal ||
      entry.new_lease_count > std::numeric_limits<std::uint64_t>::max() - meta.next_lease_ordinal)
    return Failure(StoreError::kInvalidArgument, "deterministic identity highwater exhausted");
  meta.next_node_ordinal += entry.new_node_count;
  meta.next_lease_ordinal += entry.new_lease_count;
  meta.last_applied_index = entry.apply_index;
  meta.last_applied_term = entry.term;
  meta.next_command_ordinal = std::max(meta.next_command_ordinal,
                                       static_cast<std::uint64_t>(entry.command_ordinal) + 1);
  const Bytes meta_value = EncodeShardMeta(meta);
  batch.Put(impl_->handles[0], Slice(EncodeShardMetaKey()), Slice(meta_value));
  if (ConsumeFailureForTest(StoreFault::kWrite))
    return Failure(StoreError::kIoError, "injected Store fault: RocksDB Write failed");
  rocksdb::WriteOptions write_options;
  write_options.sync = impl_->sync_writes;
  write_options.disableWAL = false;
  return FromRocks(impl_->db->Write(write_options, &batch),
                   "atomic local business batch");
}

StoreStatus Store::CanonicalStateDigest(Digest* digest) const {
  std::lock_guard<std::mutex> lock(impl_->apply_mutex);
  return CanonicalStateDigestUnlocked(digest);
}

StoreStatus Store::CanonicalStateDigestUnlocked(Digest* digest) const {
  if (digest == nullptr) return Failure(StoreError::kInvalidArgument, "null state digest output");
  Bytes canonical;
  Put32(&canonical, kRecordSchemaVersion);
  for (std::size_t cf = 0; cf < kColumnFamilyCount; ++cf) {
    canonical.push_back(2);
    if (!PutLP(&canonical, kColumnFamilyNames[cf]))
      return Failure(StoreError::kInvalidArgument, "column family name too long");
    std::unique_ptr<rocksdb::Iterator> iterator(
        impl_->db->NewIterator(rocksdb::ReadOptions(), impl_->handles[cf]));
    for (iterator->SeekToFirst(); iterator->Valid(); iterator->Next()) {
      const rocksdb::Slice key = iterator->key();
      const rocksdb::Slice value = iterator->value();
      if (cf == 0) {
        // Checkpoint descriptors are local snapshot bookkeeping, not replicated
        // business state. Reserve the complete C namespace for them, including
        // damaged old values/keys, so replicas with different snapshot history
        // still hash the same canonical business state.
        if (key.size() != 0 && key[0] == 'C') continue;
        if (key.size() != 1 || key[0] != 'S')
          return Failure(StoreError::kCorruption, "invalid shard meta key in canonical state");
      }
      canonical.push_back(1);
      if (key.size() > std::numeric_limits<std::uint32_t>::max() ||
          value.size() > std::numeric_limits<std::uint32_t>::max())
        return Failure(StoreError::kCorruption, "oversized state record");
      Put32(&canonical, static_cast<std::uint32_t>(key.size()));
      canonical.insert(canonical.end(), key.data(), key.data() + key.size());
      Put32(&canonical, static_cast<std::uint32_t>(value.size()));
      canonical.insert(canonical.end(), value.data(), value.data() + value.size());
    }
    if (!iterator->status().ok()) return FromRocks(iterator->status(), "iterate canonical state");
  }
  canonical.push_back(0);
  *digest = Sha256(canonical);
  return {};
}

StoreStatus Store::CreateCheckpoint(const std::string& destination, CheckpointInfo* info) {
  if (info == nullptr) return Failure(StoreError::kInvalidArgument, "null checkpoint output");
  *info = CheckpointInfo{};
  if (impl_->read_only) return Failure(StoreError::kInvalidArgument, "read-only store cannot checkpoint");
  if (destination.empty()) return Failure(StoreError::kInvalidArgument, "empty checkpoint destination");
  std::error_code filesystem_error;
  if (fs::exists(destination, filesystem_error))
    return Failure(StoreError::kInvalidArgument, "checkpoint destination must be absent");
  if (filesystem_error) return Failure(StoreError::kIoError, filesystem_error.message());
  std::lock_guard<std::mutex> lock(impl_->apply_mutex);
  ShardMeta meta;
  StoreStatus status = ReadMeta(&meta);
  if (!status.ok()) return status;
  Digest rebuild_digest{};
  status = CanonicalStateDigestUnlocked(&rebuild_digest);
  if (!status.ok()) return status;
  Checkpoint descriptor;
  descriptor.data_epoch = meta.data_epoch;
  descriptor.last_included_index = meta.last_applied_index;
  descriptor.last_included_term = meta.last_applied_term;
  descriptor.last_accepted_wall_time_ms = meta.last_accepted_wall_time_ms;
  descriptor.graph_highwater = meta.next_node_ordinal;
  descriptor.lease_highwater = meta.next_lease_ordinal;
  descriptor.fence_highwater = meta.next_command_ordinal;
  descriptor.token_highwater = meta.next_command_ordinal;
  descriptor.receipt_highwater = meta.next_command_ordinal;
  descriptor.index_rebuild_digest = rebuild_digest;

  rocksdb::Checkpoint* raw_checkpoint = nullptr;
  status = FromRocks(rocksdb::Checkpoint::Create(impl_->db.get(), &raw_checkpoint),
                     "create RocksDB checkpoint object");
  std::unique_ptr<rocksdb::Checkpoint> checkpoint(raw_checkpoint);
  if (!status.ok()) return status;
  status = FromRocks(checkpoint->CreateCheckpoint(destination, 0), "export RocksDB checkpoint");
  if (!status.ok()) return status;
  CheckpointInfo created;
  status = InspectCheckpointManifest(destination, &created.manifest, &created.manifest_digest);
  if (!status.ok()) return status;
  created.descriptor = descriptor;
  created.descriptor.manifest = created.manifest;
  status = CanonicalStateDigestUnlocked(&created.canonical_state_digest);
  if (!status.ok()) return status;
  status = VerifyCheckpoint(destination, created);
  if (!status.ok()) return status;

  // C<index> and CLATEST are the online publication markers. Persist both in
  // one atomic write only after the exported bytes pass complete verification;
  // failures therefore preserve the previous latest checkpoint (or none).
  const Bytes checkpoint_key = EncodeCheckpointKey(meta.last_applied_index);
  const Bytes descriptor_bytes = EncodeCheckpoint(descriptor);
  rocksdb::WriteBatch descriptor_batch;
  descriptor_batch.Put(impl_->handles[0], Slice(checkpoint_key), Slice(descriptor_bytes));
  descriptor_batch.Put(impl_->handles[0], Slice(EncodeCheckpointLatestKey()), Slice(descriptor_bytes));
  rocksdb::WriteOptions write_options;
  write_options.sync = impl_->sync_writes;
  write_options.disableWAL = false;
  status = FromRocks(impl_->db->Write(write_options, &descriptor_batch),
                     "publish verified checkpoint descriptor");
  if (!status.ok()) return status;
  *info = std::move(created);
  return {};
}

StoreStatus Store::InspectCheckpointManifest(
    const std::string& path, std::vector<CheckpointManifestEntry>* manifest,
    Digest* manifest_digest) {
  if (manifest == nullptr || manifest_digest == nullptr)
    return Failure(StoreError::kInvalidArgument, "null checkpoint manifest output");
  manifest->clear();
  std::error_code error;
  if (!fs::is_directory(path, error))
    return Failure(StoreError::kInvalidArgument, "checkpoint path is not a directory");
  if (error) return Failure(StoreError::kIoError, error.message());
  const fs::path root = fs::absolute(path, error);
  if (error) return Failure(StoreError::kIoError, error.message());
  fs::recursive_directory_iterator iterator(root, fs::directory_options::none, error);
  const fs::recursive_directory_iterator end;
  for (; !error && iterator != end; iterator.increment(error)) {
    if (iterator->is_symlink(error))
      return Failure(StoreError::kCorruption, "checkpoint contains a symlink");
    if (error) return Failure(StoreError::kIoError, error.message());
    if (!iterator->is_regular_file(error)) {
      if (error) return Failure(StoreError::kIoError, error.message());
      continue;
    }
    CheckpointManifestEntry entry;
    entry.path = fs::relative(iterator->path(), root, error).generic_string();
    if (error) return Failure(StoreError::kIoError, error.message());
    entry.size_bytes = iterator->file_size(error);
    if (error) return Failure(StoreError::kIoError, error.message());
    StoreStatus status = HashFile(iterator->path(), &entry.sha256);
    if (!status.ok()) return status;
    manifest->push_back(std::move(entry));
  }
  if (error) return Failure(StoreError::kIoError, error.message());
  std::sort(manifest->begin(), manifest->end(), [](const auto& left, const auto& right) {
    return left.path < right.path;
  });
  return ManifestDigest(*manifest, manifest_digest);
}

StoreStatus Store::VerifyCheckpoint(const std::string& path, const CheckpointInfo& expected) {
  std::vector<CheckpointManifestEntry> actual_manifest;
  Digest actual_manifest_digest{};
  StoreStatus status = InspectCheckpointManifest(path, &actual_manifest, &actual_manifest_digest);
  if (!status.ok()) return status;
  if (actual_manifest_digest != expected.manifest_digest)
    return Failure(StoreError::kCorruption, "checkpoint manifest digest mismatch");
  if (actual_manifest.size() != expected.manifest.size())
    return Failure(StoreError::kCorruption, "checkpoint manifest size mismatch");
  for (std::size_t i = 0; i < actual_manifest.size(); ++i) {
    if (actual_manifest[i].path != expected.manifest[i].path ||
        actual_manifest[i].size_bytes != expected.manifest[i].size_bytes ||
        actual_manifest[i].sha256 != expected.manifest[i].sha256)
      return Failure(StoreError::kCorruption, "checkpoint manifest entry mismatch");
  }
  OpenStoreOptions options;
  options.path = path;
  options.read_only = true;
  std::unique_ptr<Store> checkpoint;
  status = Open(options, &checkpoint);
  if (!status.ok()) return status;
  Digest actual_state{};
  status = checkpoint->CanonicalStateDigest(&actual_state);
  if (!status.ok()) return status;
  if (actual_state != expected.canonical_state_digest)
    return Failure(StoreError::kCorruption, "checkpoint canonical state digest mismatch");
  ShardMeta meta;
  status = checkpoint->ReadMeta(&meta);
  if (!status.ok()) return status;
  if (meta.last_applied_index != expected.descriptor.last_included_index ||
      meta.last_applied_term != expected.descriptor.last_included_term ||
      meta.data_epoch != expected.descriptor.data_epoch)
    return Failure(StoreError::kCorruption, "checkpoint applied position mismatch");
  return {};
}

const std::string& Store::path() const { return impl_->path; }
bool Store::read_only() const { return impl_->read_only; }
void Store::InjectFailureForTest(StoreFault fault) { impl_->pending_fault.store(fault); }
bool Store::ConsumeFailureForTest(StoreFault fault) {
  if (fault == StoreFault::kNone) return false;
  StoreFault expected = fault;
  return impl_->pending_fault.compare_exchange_strong(expected, StoreFault::kNone);
}

const char* StoreErrorName(StoreError error) {
  switch (error) {
    case StoreError::kOk: return "ok";
    case StoreError::kNotFound: return "not_found";
    case StoreError::kInvalidArgument: return "invalid_argument";
    case StoreError::kApplyIndexConflict: return "apply_index_conflict";
    case StoreError::kCorruption: return "corruption";
    case StoreError::kUnavailable: return "unavailable";
    case StoreError::kIoError: return "io_error";
  }
  return "unknown";
}

}  // namespace dfkv::cyclestore
