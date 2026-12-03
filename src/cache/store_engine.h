/* StoreEngine — the cache-node local storage backend interface.
 *
 * DiskCacheGroup routes a block to one backend per disk and defaults to
 * extent-slab DiskSlabStore on every construction path; file-per-block KVStore
 * is an explicit diagnostic fallback. The RDMA RangeDirect path and its asynchronous
 * RangeDirectPrep split are part of the interface. Prepared reads return one
 * move-only lease carrying descriptor and storage-pin ownership through the
 * asynchronous transport. */
#ifndef DFKV_STORE_ENGINE_H_
#define DFKV_STORE_ENGINE_H_

#include <cstddef>
#include <cstring>
#include <functional>
#include <cstdint>
#include <memory>
#include <utility>
#include <unistd.h>
#include <string>
#include <vector>

#include "cache/retention_stats.h"
#include "common/kv_types.h"
#include "common/status.h"
#include "utils/crc32c.h"

namespace dfkv {

class DiskSlabStore;
class KvNodeServer;
class KVStore;
class LogStore;

// Move-only ownership returned by the cheap prep half of RangeDirect. The lease
// owns the opened descriptor and, for slot-based engines, the storage pin that
// prevents reuse while an asynchronous read is outstanding. Moving transfers
// both resources; destruction closes/releases them exactly once. A lease with a
// storage action must be destroyed before its owning StoreEngine.
class ReadLease {
 public:

  ReadLease() noexcept = default;
  ~ReadLease() { Release(); }
  ReadLease(const ReadLease&) = delete;
  ReadLease& operator=(const ReadLease&) = delete;
  ReadLease(ReadLease&& other) noexcept { MoveFrom(std::move(other)); }
  ReadLease& operator=(ReadLease&& other) noexcept {
    if (this != &other) {
      Release();
      MoveFrom(std::move(other));
    }
    return *this;
  }


  int fd() const noexcept { return fd_; }

  // A whole-value read an engine can check (the log engine's, design §5.3):
  // called with the payload once it is in memory and before anything uses
  // it. False on a checksum mismatch, which the engine then records (the
  // value is a miss from now on). Always true for leases without a check.
  bool Verify(const char* payload) noexcept {
    if (mismatch_ == nullptr || payload == nullptr) return true;
    if (Crc32c(payload, payload_len) == verify_crc_) return true;
    std::exchange(mismatch_, nullptr)(owner_, verify_key_, verify_generation_,
                                      verify_where_);
    return false;
  }

  uint64_t aligned_off = 0;
  size_t aligned_len = 0;
  size_t head = 0;
  size_t payload_len = 0;
  size_t value_len = 0;

 private:
  friend class DiskSlabStore;
  friend class KVStore;
  friend class LogStore;
  using ReleaseFn = void (*)(void* owner, uint64_t token) noexcept;
  // `where`: the engine's own name for the copy the lease reads (the log
  // engine's location), so that a mismatch drops only that copy.
  using MismatchFn = void (*)(void* owner, const BlockKey& key,
                              uint64_t generation, const uint64_t* where) noexcept;
  void SetVerifier(uint32_t crc, const BlockKey& key, uint64_t generation,
                   const uint64_t where[2], MismatchFn mismatch) noexcept {
    verify_crc_ = crc;
    verify_key_ = key;
    verify_generation_ = generation;
    verify_where_[0] = where[0];
    verify_where_[1] = where[1];
    mismatch_ = mismatch;
  }
  static ReadLease Adopt(int fd, void* owner = nullptr, uint64_t token = 0,
                         ReleaseFn release = nullptr) noexcept {
    ReadLease lease;
    lease.fd_ = fd;
    lease.owner_ = owner;
    lease.token_ = token;
    lease.release_ = release;
    return lease;
  }
  void AdoptDescriptor(int fd) noexcept { fd_ = fd; }
  void Release() noexcept {
    const int fd = std::exchange(fd_, -1);
    ReleaseFn release = std::exchange(release_, nullptr);
    void* owner = std::exchange(owner_, nullptr);
    const uint64_t token = std::exchange(token_, 0);
    mismatch_ = nullptr;
    if (fd >= 0) ::close(fd);
    if (release != nullptr) release(owner, token);
  }
  void MoveFrom(ReadLease&& other) noexcept {
    fd_ = std::exchange(other.fd_, -1);
    owner_ = std::exchange(other.owner_, nullptr);
    token_ = std::exchange(other.token_, 0);
    release_ = std::exchange(other.release_, nullptr);
    mismatch_ = std::exchange(other.mismatch_, nullptr);
    verify_crc_ = other.verify_crc_;
    verify_key_ = other.verify_key_;
    verify_generation_ = other.verify_generation_;
    verify_where_[0] = other.verify_where_[0];
    verify_where_[1] = other.verify_where_[1];
    aligned_off = other.aligned_off;
    aligned_len = other.aligned_len;
    head = other.head;
    payload_len = other.payload_len;
    value_len = other.value_len;
    other.aligned_off = 0;
    other.aligned_len = 0;
    other.head = 0;
    other.payload_len = 0;
    other.value_len = 0;
  }

  int fd_ = -1;
  void* owner_ = nullptr;
  uint64_t token_ = 0;
  ReleaseFn release_ = nullptr;
  MismatchFn mismatch_ = nullptr;
  uint32_t verify_crc_ = 0;
  BlockKey verify_key_{};
  uint64_t verify_generation_ = 0;
  uint64_t verify_where_[2] = {0, 0};
};

// One prepared transport read and its complete terminal lifecycle. The owner is
// move-only: storage descriptors/pins, a coalescer flight, a RAM send pin, and
// the caller's staging destination travel together. Commit(), Abort(), or the
// destructor wins exactly once; subsequent terminal calls are harmless.
class PreparedRead {
 public:
  PreparedRead() noexcept = default;
  ~PreparedRead() { Abort(); }
  PreparedRead(const PreparedRead&) = delete;
  PreparedRead& operator=(const PreparedRead&) = delete;
  PreparedRead(PreparedRead&& other) noexcept { MoveFrom(std::move(other)); }
  PreparedRead& operator=(PreparedRead&& other) noexcept {
    if (this != &other) {
      Abort();
      MoveFrom(std::move(other));
    }
    return *this;
  }

  Status status() const noexcept { return status_; }
  bool owns_cleanup() const noexcept { return active_; }
  bool needs_io() const noexcept { return needs_io_; }
  int fd() const noexcept { return lease_.fd(); }
  uint64_t aligned_off() const noexcept { return aligned_off_; }
  size_t aligned_len() const noexcept { return aligned_len_; }
  size_t head() const noexcept { return head_; }
  size_t payload_len() const noexcept { return payload_len_; }
  size_t value_len() const noexcept { return value_len_; }
  char* staging() const noexcept { return staging_; }
  size_t staging_cap() const noexcept { return staging_cap_; }
  // Bytes of the allocation retained by a pinned arena hit, 0 for storage
  // whose ownership is not a RAM slot. A range may expose fewer bytes than this.
  size_t pin_bytes() const noexcept { return pin_bytes_; }
  const char* data() const noexcept { return data_; }
  bool source_registered() const noexcept { return source_registered_; }
  // Checks a completed storage read's bytes where the engine can (see
  // ReadLease::Verify); false means the read is a miss. Call it before
  // Commit and before the bytes are used or published.
  bool Verify() noexcept { return !active_ || lease_.Verify(data_); }
  // Copy a registered source into the owned destination staging when the
  // connection cannot resolve its pool MR. The transaction and its pin remain
  bool Stage() noexcept {
    char* target = fallback_ != nullptr ? fallback_ : staging_;
    const size_t target_cap =
        fallback_ != nullptr ? fallback_cap_ : staging_cap_;
    if (!active_ || !source_registered_ || target == nullptr ||
        payload_len_ > target_cap ||
        (payload_len_ != 0 && data_ == nullptr)) {
      return false;
    }
    if (payload_len_ != 0) std::memcpy(target, data_, payload_len_);
    data_ = target;
    source_registered_ = false;
    return true;
  }

  // Commit a completed storage read or a completed RAM-backed send. `bytes_read`
  // is the exact payload byte count exposed to completion accounting.
  bool Commit(Status result, size_t bytes_read, double elapsed_sec) noexcept {
    if (!active_) {
      // A storage read may retain a post-read source pin until the subsequent
      // SEND completion. Its second terminal call releases that pin.
      post_read_hold_.reset();
      return false;
    }
    active_ = false;
    FinishFn finish = std::exchange(finish_, nullptr);
    void* owner = std::exchange(owner_, nullptr);
    const uint64_t token = std::exchange(token_, 0);
    if (finish != nullptr) {
      finish(owner, token, true, result, bytes_read, elapsed_sec,
             result == Status::kOk ? data_ : nullptr);
    }
    lease_ = ReadLease{};
    return true;
  }

  // Abort preparation/queueing/send teardown. The destructor calls this when a
  // caller leaves any path without choosing a terminal action.
  bool Abort() noexcept {
    if (!active_) {
      post_read_hold_.reset();
      return false;
    }
    active_ = false;
    FinishFn finish = std::exchange(finish_, nullptr);
    void* owner = std::exchange(owner_, nullptr);
    const uint64_t token = std::exchange(token_, 0);
    if (finish != nullptr) {
      finish(owner, token, false, Status::kIOError, 0, 0.0, nullptr);
    }
    lease_ = ReadLease{};
    post_read_hold_.reset();
    return true;
  }

 private:
  friend class KvNodeServer;
  using FinishFn = void (*)(void* owner, uint64_t token, bool committed,
                            Status result, size_t bytes_read,
                            double elapsed_sec, const char* data) noexcept;

  static PreparedRead Result(Status status) noexcept {
    PreparedRead read;
    read.status_ = status;
    return read;
  }
  static PreparedRead Storage(
      ReadLease lease, char* staging, size_t staging_cap, void* owner,
      uint64_t token, FinishFn finish, bool source_registered = false,
      char* fallback = nullptr, size_t fallback_cap = 0,
      std::shared_ptr<void> post_read_hold = {},
      size_t pin_bytes = 0) noexcept {
    PreparedRead read;
    read.status_ = Status::kOk;
    read.needs_io_ = lease.aligned_len != 0;
    read.source_registered_ = source_registered;
    read.aligned_off_ = lease.aligned_off;
    read.aligned_len_ = lease.aligned_len;
    read.head_ = lease.head;
    read.payload_len_ = lease.payload_len;
    read.value_len_ = lease.value_len;
    read.staging_ = staging;
    read.staging_cap_ = staging_cap;
    read.fallback_ = fallback;
    read.fallback_cap_ = fallback_cap;
    read.data_ = staging == nullptr ? nullptr : staging + lease.head;
    read.owner_ = owner;
    read.token_ = token;
    read.finish_ = finish;
    read.active_ = true;
    read.lease_ = std::move(lease);
    read.post_read_hold_ = std::move(post_read_hold);
    read.pin_bytes_ = pin_bytes;
    return read;
  }
  static PreparedRead Ready(const char* data, size_t payload_len,
                            size_t value_len, bool source_registered,
                            char* staging, size_t staging_cap, void* owner,
                            uint64_t token, FinishFn finish,
                            size_t pin_bytes = 0) noexcept {
    PreparedRead read;
    read.status_ = Status::kOk;
    read.payload_len_ = payload_len;
    read.value_len_ = value_len;
    read.staging_ = staging;
    read.staging_cap_ = staging_cap;
    read.data_ = data;
    read.source_registered_ = source_registered;
    read.owner_ = owner;
    read.token_ = token;
    read.finish_ = finish;
    read.active_ = true;
    read.pin_bytes_ = pin_bytes;
    return read;
  }
  void MoveFrom(PreparedRead&& other) noexcept {
    status_ = other.status_;
    active_ = std::exchange(other.active_, false);
    needs_io_ = other.needs_io_;
    source_registered_ = other.source_registered_;
    aligned_off_ = other.aligned_off_;
    aligned_len_ = other.aligned_len_;
    head_ = other.head_;
    payload_len_ = other.payload_len_;
    value_len_ = other.value_len_;
    staging_ = other.staging_;
    staging_cap_ = other.staging_cap_;
    data_ = other.data_;
    owner_ = std::exchange(other.owner_, nullptr);
    fallback_ = other.fallback_;
    fallback_cap_ = other.fallback_cap_;
    token_ = std::exchange(other.token_, 0);
    finish_ = std::exchange(other.finish_, nullptr);
    lease_ = std::move(other.lease_);
    pin_bytes_ = other.pin_bytes_;
    post_read_hold_ = std::move(other.post_read_hold_);
  }

  Status status_ = Status::kInvalid;
  bool active_ = false;
  bool needs_io_ = false;
  bool source_registered_ = false;
  uint64_t aligned_off_ = 0;
  size_t aligned_len_ = 0;
  size_t head_ = 0;
  size_t payload_len_ = 0;
  size_t value_len_ = 0;
  char* staging_ = nullptr;
  size_t staging_cap_ = 0;
  char* fallback_ = nullptr;
  size_t fallback_cap_ = 0;
  const char* data_ = nullptr;
  void* owner_ = nullptr;
  uint64_t token_ = 0;
  FinishFn finish_ = nullptr;
  ReadLease lease_;
  std::shared_ptr<void> post_read_hold_;
  size_t pin_bytes_ = 0;
};
struct ValueMetadata {
  uint64_t value_len = 0;
  // Which value of the key this is: a value written after a REMOVE (or an
  // eviction) has another one. Kept in memory only, so it is not stable
  // across restarts. 0 when the engine does not tell.
  uint64_t generation = 0;
};


// Concurrency contract: callers do not serialize operations on one key. An
// engine orders same-key operations on its own: PUT is keep-first, and a PUT
// that starts after a REMOVE has returned reports kOk only if its value is
// published after that REMOVE.
class StoreEngine {
 public:
  virtual ~StoreEngine() = default;
  // Construction cannot return a Status; startup health is therefore explicit.
  // A node must refuse readiness when any configured engine is unhealthy.
  virtual bool Healthy() const = 0;
  virtual const std::string& StartupError() const = 0;
  // Brings everything the engine holds to disk and records a clean shutdown,
  // without releasing the object. Same precondition as destruction: no call
  // is in flight and none follows, except the destructor (which calls it
  // itself if nobody did). Idempotent. Returns false if the engine could not
  // record a clean shutdown; the next start then treats it as unclean.
  virtual bool Close() { return true; }
  // An engine may come up in two steps: opened (state read, nothing changed
  // on disk, no operation admitted) and activated (serving; an exit without
  // Close() from here on is an unclean one). Called once every disk of a node
  // is open and the node is about to serve. Engines without the distinction
  // are active from construction. False if the engine cannot serve.
  virtual bool Activate() { return true; }
  // Slab's persisted activation epoch, observed before this open could activate
  // it, and its current value after activation. Engines without such an epoch
  // report zero; DiskCacheGroup applies the checks only to slab engines.
  virtual uint64_t OpenRunEpoch() const { return 0; }
  virtual uint64_t CurrentRunEpoch() const { return 0; }

  virtual Status Cache(const BlockKey& key, const void* data, size_t len) = 0;
  virtual Status CacheDirect(const BlockKey& key, char* data, size_t len,
                             size_t cap) = 0;
  // Batched CacheDirect: same per-item semantics/status as CacheDirect, but an
  // engine may amortize its lock round-trips and submit the payload writes
  // together (the RAM-tier flusher's small-object drain is IOPS-bound at one
  // synchronous write per key). Default: per-item loop -- engines without a
  // batch win (file engine) inherit correct behavior.
  struct CacheBatchItem {
    BlockKey key;
    char* data;
    size_t len;
    size_t cap;
    // Optional output: the generation Lookup reports for the key once the
    // item has settled (1 if the engine reports none), 0 if the disk does not
    // hold it (failed, or cancelled by Remove). RamTier compares it with
    // KvNodeServer::DiskGeneration, so the two must agree.
    uint64_t* out_generation = nullptr;
  };
  virtual std::vector<Status> CacheDirectBatch(const std::vector<CacheBatchItem>& items) {
    std::vector<Status> out;
    out.reserve(items.size());
    for (const auto& it : items) {
      const Status st = CacheDirect(it.key, it.data, it.len, it.cap);
      if (it.out_generation != nullptr) {
        ValueMetadata metadata;
        *it.out_generation =
            st == Status::kOk && Lookup(it.key, &metadata) == Status::kOk
                ? (metadata.generation != 0 ? metadata.generation : 1)
                : 0;
      }
      out.push_back(st);
    }
    return out;
  }
  virtual Status Range(const BlockKey& key, uint64_t offset, uint64_t length,
                       std::string* out, size_t* value_len = nullptr) = 0;
  virtual Status RangeInto(const BlockKey& key, uint64_t offset, uint64_t length,
                           char* dst, size_t dst_cap, size_t* out_len,
                           size_t* value_len = nullptr) = 0;
  virtual Status RangeDirect(const BlockKey& key, uint64_t offset,
                             uint64_t length, char* io_buf, size_t io_cap,
                             const char** out_data, size_t* out_len,
                             size_t* value_len = nullptr) = 0;
  virtual Status RangeDirectPrep(const BlockKey& key, uint64_t offset,
                                 uint64_t length, size_t io_cap,
                                 ReadLease* out) = 0;
  virtual bool IsCached(const BlockKey& key) const = 0;
  // Payload-free metadata lookup. kOk means the value is committed/readable;
  // kNotFound also covers a write that has not reached its commit point.
  virtual Status Lookup(const BlockKey& key, ValueMetadata* out) const = 0;
  virtual Status Remove(const BlockKey& key) = 0;
  // Makes the REMOVEs returned so far durable across a power loss. The log
  // engine's REMOVE already is; the slab store does not survive a power loss
  // warm (its run identity resets it). False if it could not.
  virtual bool SyncRemovals() { return true; }
  // Calls `fn` for every committed key, under the engine's own locks: `fn`
  // must not call into the engine. For a pass before the store serves.
  virtual void ForEachKey(
      const std::function<void(const BlockKey&)>& fn) const = 0;
  // Before Activate only: drop every value, durably, so that neither this
  // start nor a later one serves any of them (a crash part-way leaves the
  // store to be reset again by whoever asked). False if it could not; the
  // store is then unhealthy.
  virtual bool ResetBeforeActivation() = 0;

  virtual uint64_t UsedBytes() const = 0;
  // Committed payload bytes owned by one tenant. Implementations that do not
  // support tenant accounting may keep the zero default; production stores
  // override it and rebuild the value from persistent identity metadata.
  virtual uint64_t TenantUsedBytes(uint64_t tenant_hash) const {
    (void)tenant_hash;
    return 0;
  }
  virtual size_t Count() const = 0;
  virtual uint64_t Evictions() const = 0;
  virtual uint64_t EvictedBytes() const = 0;
  virtual const std::string& Dir() const = 0;

  // Minimum-lifetime retention (RETAIN). Engines without it report
  // unsupported; the node then answers kRetain as an unknown op.
  static constexpr uint8_t kRetainUnsupported = 0xff;
  virtual bool RetainEnabled() const { return false; }
  // mode: 0 = SET, 1 = REFRESH. Returns the RetainCode value (0..6).
  virtual uint8_t Retain(const BlockKey& key, uint32_t ttl_s, uint8_t mode,
                         uint32_t now_s) {
    (void)key; (void)ttl_s; (void)mode; (void)now_s;
    return kRetainUnsupported;
  }
  virtual uint32_t RetainHeadroomPct() const { return 0; }
  virtual uint32_t RetainMaxTtl() const { return 0; }
  // The largest value this engine can ever store; a larger PUT is kInvalid.
  virtual uint64_t MaxValueBytes() const { return UINT64_MAX; }

  // Engine-neutral views, so that the disk group and the metrics need not know
  // which engine a disk runs. EngineName: "slab", "file", ...; the name the
  // per-disk engine metric reports.
  virtual const char* EngineName() const { return "unknown"; }
  virtual RetentionStats GetRetentionStats() const { return {}; }
  // Metrics of this engine alone (the log engine's dfkv_lse_* family),
  // reported per disk. Engines with none add nothing.
  struct EngineMetric {
    const char* name;
    const char* type;  // "gauge" or "counter"
    const char* help;
    uint64_t value;
  };
  virtual void EngineMetrics(std::vector<EngineMetric>* out) const {
    (void)out;
  }

  // Pre-read snapshot captured on the routed disk before evaluating RAM,
  // coalescing, or disk state, and committed only when a read finishes as
  // Status::kNotFound. Engines without eviction ghost tracking keep the
  // zero-cost disabled defaults.
  struct EvictionGhostReadWitness {
    enum class Result : unsigned char {
      kDisabled = 0,
      kUnavailable = 1,
      kNoHistory = 2,
      kHistory = 3,
    };
    size_t disk_index = 0;
    Result result = Result::kDisabled;
    uint64_t age_sec = 0;
  };
  virtual bool TracksEvictionGhost() const { return false; }
  virtual EvictionGhostReadWitness CaptureEvictionGhostRead(
      const BlockKey& key) const {
    (void)key;
    return {};
  }
  virtual void RecordEvictionGhostMiss(
      const EvictionGhostReadWitness& witness) {
    (void)witness;
  }
};

}  // namespace dfkv

#endif  // DFKV_STORE_ENGINE_H_
