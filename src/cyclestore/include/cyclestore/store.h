#pragma once

#include "cyclestore/journal.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dfkv::cyclestore {

enum class StoreError {
  kOk,
  kNotFound,
  kInvalidArgument,
  kApplyIndexConflict,
  kCorruption,
  kUnavailable,
  kIoError,
};

struct StoreStatus {
  StoreError error = StoreError::kOk;
  std::string detail;

  bool ok() const { return error == StoreError::kOk; }
  explicit operator bool() const { return ok(); }
};

struct OpenStoreOptions {
  std::string path;
  bool initialize_new = false;
  bool read_only = false;
  bool sync_writes = true;
};

struct CheckpointInfo {
  Checkpoint descriptor;
  std::vector<CheckpointManifestEntry> manifest;
  Digest manifest_digest{};
  Digest canonical_state_digest{};
};

struct StoredRecord {
  RecordKind kind = RecordKind::kShardMeta;
  Bytes key;
  Bytes value;
};

// One local RocksDB replica record layer. ApplyLocalBatch is not a client ack
// and never asserts raft replication; S3 must place it inside on_apply only.
class Store {
 public:
  ~Store();
  Store(const Store&) = delete;
  Store& operator=(const Store&) = delete;

  static StoreStatus Open(const OpenStoreOptions& options,
                          std::unique_ptr<Store>* store);

  StoreStatus ApplyLocalBatch(const JournalEntry& entry);
  StoreStatus ReadMeta(ShardMeta* meta) const;
  StoreStatus ReadRecord(RecordKind kind, const Bytes& key, Bytes* value) const;
  StoreStatus ScanRecords(RecordKind kind, std::vector<StoredRecord>* records) const;
  StoreStatus CanonicalStateDigest(Digest* digest) const;
  StoreStatus CreateCheckpoint(const std::string& destination,
                               CheckpointInfo* info);

  // Verifies every regular checkpoint file before opening RocksDB read-only and
  // comparing its complete CF-state digest. No checkpoint files are repaired.
  static StoreStatus VerifyCheckpoint(const std::string& path,
                                      const CheckpointInfo& expected);
  static StoreStatus InspectCheckpointManifest(
      const std::string& path, std::vector<CheckpointManifestEntry>* manifest,
      Digest* manifest_digest);

  const std::string& path() const;
  bool read_only() const;

 private:
  struct Impl;
  explicit Store(std::unique_ptr<Impl> impl);
  StoreStatus CanonicalStateDigestUnlocked(Digest* digest) const;
  std::unique_ptr<Impl> impl_;
};

const char* StoreErrorName(StoreError error);

}  // namespace dfkv::cyclestore
