/* LogStore -- the log-structured storage engine (`log`), as designed in
 * docs/design/log-structured-engine.md. Values are appended to fixed-size
 * segment files as checksummed records; an in-memory index maps keys to
 * records; REMOVE writes durable kill entries to a metadata journal; recovery
 * rebuilds everything from the disk alone.
 *
 * Implemented so far (design §14): the core (stage 3) with one open client
 * segment; sealing with summaries and trailers, summary-based recovery and
 * the clean close (stage 5); the cleaner with second-chance relocation,
 * inline reclaim, shadows, journal compaction and capacity changes (stage 6);
 * RETAIN with a footprint budget (stage 7). The format is frozen at stage 10:
 * new stores carry no development-format bit, and development stores are
 * refused rather than converted. */
#ifndef DFKV_LOG_STORE_H_
#define DFKV_LOG_STORE_H_

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <sys/uio.h>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cache/disk_eviction_ghost.h"
#include "cache/lse_format.h"
#include "cache/lse_io.h"
#include "cache/store_engine.h"
#include "common/block_key_hash.h"

namespace dfkv {

class LogStoreTestPeer;

class LogStore : public StoreEngine {
 public:
  struct Options {
    std::string dir;
    uint64_t capacity_bytes = 1ull << 30;
    // O_DIRECT segment I/O with preallocated segments (the deployment mode);
    // false: buffered, segments sparse (tests, tmpfs).
    bool direct_writes = false;
    // 0: derived from capacity_bytes (design §4.7); otherwise a power of two
    // in [4 MiB, 1 GiB]. Used only when the store is created.
    uint64_t segment_bytes = 0;
    // Leave the store opened but not activated; see Activate().
    bool defer_activation = false;
    // The I/O this store does; null = the real system calls.
    std::shared_ptr<lse::IoBackend> io;
    // Test hook, called at named points (see log_store.cc); a test may _exit
    // there to stage a crash. Called without the store's mutex, except in
    // Activate().
    std::function<void(const char* point)> crash_hook;
    // Test hook: a PUT stored its value with this generation (called with
    // the store's mutex held, on the PUT's thread, just before it returns).
    std::function<void(const BlockKey&, uint64_t)> on_commit;
    // Test hook: a PUT reserved its space (called with the store's mutex
    // held, on the PUT's thread, right after the reservation).
    std::function<void(const BlockKey&)> on_reserve;
    // Test hook: a REMOVE took the store's mutex (called with it held).
    std::function<void(const BlockKey&)> on_remove;
    // Test hook: a key's indexed value was evicted (with its generation).
    // Called with the store's mutex held.
    std::function<void(const BlockKey&, uint64_t)> on_evict;
    // Test hook: true fails the aligned buffer of `bytes` that a record
    // write, a relocation or a seal is about to allocate, as an exhausted
    // heap would.
    std::function<bool(size_t bytes)> fail_alloc;
    // Seconds on the retention clock; null = the system clock.
    std::function<uint32_t()> clock;
    // false: no cleaner thread (tests of the inline reclaim; retention then
    // expires only through ExpireRetention()).
    bool cleaner = true;
    // false: the sealer pre-opens no client segment (§6.7.4), so a PUT that
    // fills its segment always opens the next one itself (tests of that
    // path).
    bool preopen = true;

    // DFKV_LSE_SYNC_MS: open segments are fdatasynced this often (§6.5).
    uint32_t sync_ms = 1000;
    // DFKV_LSE_OPEN_SEGMENTS: open client segments K (§4.7); 0 = derived,
    // segment_count / 32 in [1, 4].
    uint32_t open_segments = 0;
    // DFKV_LSE_PIN_WAIT_MS: how long the cleaner waits for a victim's pins.
    uint32_t pin_wait_ms = 5000;
    // DFKV_LSE_RELOCATE_PCT: relocated bytes of referenced, unprotected
    // records as a share of client bytes written (§7.3). 10: on NVMe with
    // 2.8 MB values under Zipf(0.9), 25 kept 0.2 points more hits but its
    // relocation I/O raised foreground hit p99 9% and admission p99 6% over
    // the (since removed) slab engine; at 10 both stay within 2.2%.
    // Protected records relocate regardless.
    uint32_t relocate_pct = 10;
    // The journal is compacted once it holds more than four times its live
    // entries and at least this many bytes (§4.5).
    uint64_t journal_compact_bytes = 64ull << 20;
    // Retention (DFKV_RETAIN_*).
    bool retain_enabled = true;
    uint32_t retain_max_ttl_s = 3600;
    uint32_t retain_max_pct = 60;  // of the usable capacity, as footprint
    uint32_t retain_persist_min_delta_s = 60;
    // Bounded per-disk eviction ghost history (0 = disabled).
    size_t eviction_ghost_capacity = 0;
  };
  // Reads the DFKV_LSE_* and DFKV_RETAIN_* settings into `o` (a malformed
  // value keeps the default, with a warning, as every setting does).
  static void ApplyEnvironment(Options* o);

  // Geometry the design derives from a capacity (§4.7). False if the
  // capacity is below the minimum.
  struct Geometry {
    uint64_t segment_bytes = 0;
    uint32_t segment_count = 0;
  };
  static bool GeometryFor(uint64_t capacity_bytes, uint64_t segment_override,
                          Geometry* out, std::string* error);

  explicit LogStore(Options opt, bool* ok = nullptr);
  ~LogStore() override;
  LogStore(const LogStore&) = delete;
  LogStore& operator=(const LogStore&) = delete;

  bool Healthy() const override;
  const std::string& StartupError() const override { return startup_error_; }
  bool Activate() override;
  bool Close() override;

  Status Cache(const BlockKey& key, const void* data, size_t len) override;
  Status CacheDirect(const BlockKey& key, char* data, size_t len,
                     size_t cap) override;
  std::vector<Status> CacheDirectBatch(
      const std::vector<CacheBatchItem>& items) override;
  Status Range(const BlockKey& key, uint64_t offset, uint64_t length,
               std::string* out, size_t* value_len = nullptr) override;
  Status RangeInto(const BlockKey& key, uint64_t offset, uint64_t length,
                   char* dst, size_t dst_cap, size_t* out_len,
                   size_t* value_len = nullptr) override;
  Status RangeDirect(const BlockKey& key, uint64_t offset, uint64_t length,
                     char* io_buf, size_t io_cap, const char** out_data,
                     size_t* out_len, size_t* value_len = nullptr) override;
  Status RangeDirectPrep(const BlockKey& key, uint64_t offset, uint64_t length,
                         size_t io_cap, ReadLease* out) override;
  bool IsCached(const BlockKey& key) const override;
  void ForEachKey(
      const std::function<void(const BlockKey&)>& fn) const override;
  // Activate resets the store to empty (design §4.5's reset, the one an
  // unreadable journal gets).
  bool ResetBeforeActivation() override;
  Status Lookup(const BlockKey& key, ValueMetadata* out) const override;
  Status Remove(const BlockKey& key) override;

  uint64_t UsedBytes() const override;
  uint64_t TenantUsedBytes(uint64_t tenant_hash) const override;
  size_t Count() const override;
  uint64_t Evictions() const override;
  uint64_t EvictedBytes() const override;
  const std::string& Dir() const override { return opt_.dir; }
  uint64_t MaxValueBytes() const override;
  const char* EngineName() const override { return "log"; }

  bool RetainEnabled() const override { return opt_.retain_enabled; }
  uint8_t Retain(const BlockKey& key, uint32_t ttl_s, uint8_t mode,
                 uint32_t now_s) override;
  uint32_t RetainHeadroomPct() const override;
  uint32_t RetainMaxTtl() const override {
    return opt_.retain_enabled ? opt_.retain_max_ttl_s : 0;
  }
  RetentionStats GetRetentionStats() const override;
  void EngineMetrics(std::vector<EngineMetric>* out) const override;
  bool TracksEvictionGhost() const override;
  EvictionGhostReadWitness CaptureEvictionGhostRead(
      const BlockKey& key) const override;
  void RecordEvictionGhostMiss(
      const EvictionGhostReadWitness& witness) override;

  struct EvictionGhostObservation {
    DiskEvictionGhost::Snapshot history;
    uint64_t recorded = 0;
    uint64_t dropped = 0;
    uint64_t read_misses = 0;
    uint64_t read_lookup_unavailable = 0;
    uint64_t read_history_matches = 0;
    uint64_t read_entry_snapshot_age_sec = 0;
  };
  EvictionGhostObservation ObserveEvictionGhost() const;
  // Releases protections whose 10 s expiry bucket has fully passed; the
  // cleaner thread calls it about once a second. Returns how many.
  size_t ExpireRetention(uint32_t now_s, size_t max_entries = SIZE_MAX);

  // What the last open recovered (tests, the open log line).
  struct RecoveryStats {
    uint64_t segments_walked = 0;
    uint64_t summaries_loaded = 0;
    uint64_t records_recovered = 0;
    uint64_t records_killed = 0;
    uint64_t records_rejected = 0;   // bad header or payload CRC
    uint64_t records_superseded = 0; // lost to a higher generation
    uint64_t journal_blocks = 0;
    uint64_t retains_restored = 0;
    bool journal_damaged = false;
  };
  RecoveryStats GetRecoveryStats() const { return recovery_; }

  // Counters since the open (the dfkv_lse_* metrics and tests).
  struct Stats {
    uint64_t segments_sealed = 0;
    uint64_t segments_reclaimed = 0;
    uint64_t inline_reclaims = 0;
    uint64_t inline_reclaim_us = 0;     // time PUTs spent reclaiming inline
    // Switch waits count continuous intervals per reason. The intervals
    // for a given writer do not overlap.
    uint64_t sealer_queue_waits = 0;    // the sealer queue was full
    uint64_t sealer_queue_wait_us = 0;
    uint64_t switch_turn_waits = 0;     // only FIFO order blocked the switch
    uint64_t switch_turn_wait_us = 0;
    uint64_t cleaner_waits = 0;         // PUTs that waited for the armed cleaner
    uint64_t cleaner_wait_us = 0;
    uint64_t segment_open_waits = 0;    // waiting for another PUT's opening
    uint64_t segment_open_wait_us = 0;
    uint64_t preopen_waits = 0;         // waiting for a pre-open's header
    uint64_t preopen_wait_us = 0;
    uint64_t preopened_taken = 0;       // openings served by the pre-opened segment
    uint64_t records_relocated = 0;
    uint64_t relocated_bytes = 0;
    uint64_t records_evicted = 0;
    uint64_t evicted_bytes = 0;
    uint64_t evicted_unread = 0;
    uint64_t inline_evicted_records = 0;
    uint64_t relocated_reread = 0;
    uint64_t protected_evictions = 0;
    uint64_t budget_exhausted = 0;
    // Segments the cleaner passed over or gave up on for their pins, each
    // incarnation once however many passes go by it (§7.2).
    uint64_t victims_skipped_pins = 0;
    uint64_t cache_full = 0;
    // Writes, relocations and seals that found no memory for a buffer: the
    // operation failed or did without, the store serves on.
    uint64_t alloc_failures = 0;
    uint64_t read_crc_failures = 0;
    uint64_t journal_compactions = 0;
    // Gatherings of the entries a compaction keeps: each walks the index under
    // the store's mutex, so it happens only for a compaction that goes ahead.
    uint64_t journal_index_walks = 0;
    uint64_t journal_index_walk_us = 0;
    uint64_t journal_index_walk_max_us = 0;
    uint64_t journal_resets = 0;
    uint64_t segments_grown = 0;
    uint64_t segments_shrunk = 0;
    // Current state.
    uint32_t segments_free = 0;
    uint32_t segments_sealed_now = 0;
    uint32_t sealer_queue = 0;
    uint32_t open_segments = 0;
    uint32_t preopened = 0;     // 1 while a pre-opened segment is ready
    uint64_t shadows = 0;
    uint32_t segment_count = 0;
  };
  Stats GetStats() const;

 private:
  friend class LogStoreTestPeer;
  // Every field mixed, seeded per process: keys whose
  // fields are related (digest_hi a multiple of digest_lo, as a client's
  // counters can be) must not collide, and chosen keys cannot either.
  // BlockKeyMixHash: its seed falls back to the clock, an address and the
  // pid where std::random_device throws (no entropy source in a restricted
  // container), instead of ending the process inside the noexcept hash.
  using KeyHash = BlockKeyMixHash;
  // Where a record is: its segment, the incarnation it was written in, and
  // its offset in 4 KiB blocks.
  struct Location {
    uint32_t segment = 0;
    uint64_t incarnation = 0;
    uint32_t offset_blocks = 0;
    bool operator==(const Location& o) const {
      return segment == o.segment && incarnation == o.incarnation &&
             offset_blocks == o.offset_blocks;
    }
  };
  struct Entry {
    Location loc;
    uint64_t value_len = 0;
    uint64_t generation = 0;
    uint32_t payload_crc = 0;
    // Where an inline payload starts in the header block (the record's
    // header_len); 0: the payload follows the header block.
    uint16_t inline_at = 0;
    uint64_t write_lsn = 0;
    bool referenced = false;  // read since written or last relocated (§7.3)
    bool admitted_this_run = false;  // written in this run (not recovered)
    bool ever_read = false;   // read at least once since written
    bool relocated_unread = false;  // relocated since last read
    // Retention (§9.2): deadline (0 = not protected), stored TTL, and the
    // deadline last written to the journal.
    uint32_t retain_until = 0;
    uint32_t retain_ttl = 0;
    uint32_t retain_persisted_until = 0;
  };
  static uint64_t Footprint(const Entry& e);
  struct Shadow {
    Location loc;
    uint64_t generation = 0;
    bool kill_pending = false;  // its KILL is enqueued, durable at `ticket`
    uint64_t ticket = 0;
  };
  // A relocation in progress (§7.4): its destination, for REMOVE's kill set
  // and the shadow rule.
  struct Reloc {
    Location source;
    Location dest;
    uint64_t generation = 0;
    bool dest_shadowed = false;
  };
  // kOpening: taken from the free list, its header being written without the
  // mutex; kPreopened: its header durable, no records, ready for a client
  // (§6.7).
  enum class SegState { kFree, kOpening, kPreopened, kOpen, kRelocation, kSealing,
                        kSealed, kWalked };
  struct Segment {
    SegState state = SegState::kFree;
    bool header_valid = false;  // its current header is durable and ours
    bool reclaiming = false;    // claimed by the cleaner or an inline reclaim
    uint64_t incarnation = 0;
    uint64_t append_off = lse::kBlockBytes;  // next record offset (bytes)
    uint32_t records = 0;       // records placed in this incarnation
    uint32_t live = 0;          // index entries pointing into it
    uint32_t shadows = 0;       // shadows pointing into it
    uint32_t pins = 0;          // reads and writes in flight
    uint32_t writers = 0;       // writes in flight
    bool dirty = false;         // written by this run: synced at Close
    bool unsynced = false;      // written since the last periodic sync
    uint64_t protected_bytes = 0;  // footprint of protected live records
    uint64_t last_lsn = 0;      // highest write_lsn placed (seal order)
    // The incarnation whose pass-over by the cleaner, for its pins or for
    // its protection, is counted already (§7.2).
    uint64_t pins_skip_counted = 0;
    uint64_t protected_skip_counted = 0;
    // Segments holding copies relocated out of this incarnation that may not
    // be synced yet, also by an attempt that gave up: synced before its next
    // header (C20).
    std::vector<uint32_t> copies;
    // Records written in this incarnation: the summary it gets when sealed,
    // and the cleaner's view of the segment.
    std::vector<lse::SummaryEntry> summary;
    int fd = -1;                // buffered descriptor (buffered mode only)
    int dio_fd = -1;            // O_DIRECT descriptor (direct mode)
  };
  // The one descriptor a segment is read, written and synced through.
  static int IoFd(const Segment& s) { return s.dio_fd >= 0 ? s.dio_fd : s.fd; }
  // A PUT in flight, for keep-first joins and the REMOVE fence.
  struct Flight {
    std::condition_variable cv;
    bool done = false;
    bool cancelled = false;  // a REMOVE took the key while it was written
    Status result = Status::kIOError;
    bool has_loc = false;  // space reserved: `loc` names it
    Location loc;
    uint64_t generation = 0;
  };
  class Journal;
  using Lock = std::unique_lock<std::mutex>;

  // ---- open / init / recovery ----
  bool SetError(std::string error);
  bool SetErrno(std::string what, int err);
  bool LockDirectory();
  bool InitStore(const Geometry& g);
  bool OpenStore();
  bool ReadSuperblock();
  bool WriteSuperblock();
  bool OpenSegmentFile(uint32_t index, bool create);
  bool OpenSegmentFiles(bool create);
  bool ReadJournal();
  bool LoadSummary(uint32_t index, std::vector<lse::SummaryEntry>* records,
                   bool* loaded);
  bool WalkSegment(uint32_t index, std::vector<lse::SummaryEntry>* records);
  bool ResetToEmpty();
  bool ChangeCapacityLocked();
  // A new incarnation for the segment, durable. `empty`: also a trailer
  // with no records, so that a free segment is not walked at the next open.
  // Written with mu_ held: for the paths that run before Activate admits
  // anything.
  bool FreshHeader(uint32_t index, bool empty = false);
  // The same in three steps (§6.7): the incarnation is claimed under the
  // mutex, the header written without it, and the segment's state published
  // under it again. The hooks run before and after the write. False if the
  // store failed.
  bool FreshHeaderUnlocked(Lock& lk, uint32_t index, bool empty,
                           const char* before_hook, const char* after_hook);
  bool ClaimIncarnationLocked(uint64_t* inc);
  bool WriteSegmentHeader(uint32_t index, uint64_t inc, bool empty);
  void PublishHeaderLocked(uint32_t index, uint64_t inc);
  uint32_t OpenSegmentCount() const;
  bool SyncDir(const std::string& path);
  std::string SegmentPath(uint32_t index) const;
  bool Serving() const;
  void FailStore(const char* what, int err);
  void Hook(const char* point) const {
    if (opt_.crash_hook) opt_.crash_hook(point);
  }
  uint32_t Now() const;
  uint64_t GhostNowSec() const;
  void RecordEvictionGhostLocked(const BlockKey& key);

  // ---- write path ----
  // A kBlockBytes-aligned I/O buffer; null when none can be had.
  using AlignedPtr = std::unique_ptr<char, void (*)(void*)>;
  AlignedPtr AllocAligned(size_t n) const;
  // What became of a record's write. kNoMemory: no buffer could be
  // allocated for it, so nothing reached the disk and only the operation
  // fails; kFailed fails the store.
  enum class WriteResult { kWritten, kNoMemory, kFailed };
  // A PUT between its reservation and its commit.
  struct PutState {
    BlockKey key;
    size_t len = 0;
    lse::RecordHeader h;
    uint64_t footprint = 0;
    uint32_t segment = 0;
    uint64_t offset = 0;
    std::shared_ptr<Flight> flight;
  };
  template <typename WriteFn>
  Status Put(const BlockKey& key, size_t len, const WriteFn& write,
             uint64_t* out_generation = nullptr);
  bool BeginPutLocked(Lock& lk, const BlockKey& key, size_t len, PutState* ps,
                      Status* st, uint32_t only_segment = UINT32_MAX,
                      bool* defer = nullptr, bool* no_room = nullptr,
                      uint64_t* out_generation = nullptr);
  Status FinishPutLocked(Lock& lk, PutState* ps, WriteResult outcome, int err,
                         uint64_t* out_generation = nullptr);
  Status AbortPutLocked(PutState* ps, Status result);
  Status FinishFlightLocked(PutState* ps, Status result);
  bool AppendRecordIov(const lse::RecordHeader& h, const char* payload,
                       size_t len, char* direct_buf, size_t direct_cap,
                       bool direct, bool pad, std::vector<struct iovec>* iov,
                       std::vector<AlignedPtr>* keep);
  uint32_t BestFitLocked(uint64_t footprint) const;
  bool ReserveLocked(Lock& lk, PutState* ps);
  bool ReserveRelocationLocked(Lock& lk, uint64_t footprint,
                               uint32_t* segment, uint64_t* offset);
  bool PlaceLocked(uint32_t segment, uint64_t footprint, uint64_t* offset);
  // Takes a free segment and gives it a fresh header, written without the
  // mutex (§6.7). `client`: leave the cleaner's reserve alone.
  bool TakeFreeSegment(Lock& lk, bool client, uint32_t* out);
  // The sealer's pre-opened client segment (§6.7.4).
  void PreopenLocked(Lock& lk);
  // Wait before detaching a segment. False means retry placement or exit.
  bool WaitForSwitchLocked(Lock& lk, const PutState* put);
  void HandToSealerLocked(uint32_t segment);
  bool NextLsnLocked(uint64_t* lsn);
  WriteResult WriteRecord(uint32_t segment, uint64_t offset,
                          const lse::RecordHeader& h, const char* payload,
                          size_t len, char* direct_buf, size_t direct_cap);
  void RecordWrittenLocked(uint32_t segment, const BlockKey& key,
                           const lse::RecordHeader& h, uint64_t offset);
  uint64_t EnqueueKillLocked(const BlockKey& key, const Location& loc,
                             uint64_t generation);

  // ---- sealing (§6.3) ----
  bool SealSegment(Lock& lk, uint32_t segment);
  void SealerLoop();

  // ---- cleaning (§7) ----
  void CleanerLoop();
  bool CleanOnce(Lock& lk);
  bool ReclaimVictim(Lock& lk, uint32_t victim);
  // False with *no_memory: nothing moved for want of a buffer, the record
  // stays where it is.
  bool RelocateOne(Lock& lk, const BlockKey& key, const Entry& e,
                   bool* no_memory);
  bool SyncCopiesLocked(Lock& lk, uint32_t victim);
  bool InlineReclaimLocked(Lock& lk, uint32_t* out);
  void EvictLocked(const BlockKey& key, bool protected_eviction,
                   bool corrupt_drop = false, bool inline_reclaim = false);
  void FinishReclaimLocked(uint32_t victim, uint64_t old_incarnation);
  // Counts a segment passed over in `counter`, once for its `incarnation`
  // (`counted` remembers the one counted).
  static void CountSkip(uint64_t incarnation, uint64_t* counted,
                        uint64_t* counter);
  bool RelocationBudgetLocked(uint64_t bytes) const;
  void RemoveFromFifoLocked(uint32_t segment);
  void MaybeFreeLocked(uint32_t segment);
  uint32_t FreeCountLocked() const;
  std::vector<lse::JournalEntry> LiveJournalEntries();
  // LiveJournalEntries().size(), without walking the index.
  size_t LiveJournalCount();

  // ---- retention ----
  void SetRetainTtlLocked(Entry* e, uint32_t ttl);
  void ProtectLocked(Entry* e);
  void UnprotectLocked(Entry* e);
  uint64_t RetainBudget() const;

  // ---- read path ----
  bool AcquireLocked(const BlockKey& key, Entry* out);
  void Unpin(uint32_t segment);
  uint64_t PayloadOffset(const Entry& e) const;
  bool ReadPayload(const Entry& e, uint64_t offset, size_t n, char* dst);
  void DropCorruptLocked(const BlockKey& key, const Entry& e);
  static void ReleaseLeaseThunk(void* owner, uint64_t token) noexcept;
  static void LeaseMismatchThunk(void* owner, const BlockKey& key,
                                 uint64_t generation, const uint64_t* where) noexcept;

  void AddShadowLocked(const BlockKey& key, const Location& loc,
                       uint64_t generation, uint64_t kill_ticket = 0);
  void EraseEntryLocked(const BlockKey& key);

  Options opt_;
  std::shared_ptr<lse::IoBackend> io_;
  std::string startup_error_;
  bool ok_ = false;
  std::atomic<bool> failed_{false};
  std::atomic<bool> activated_{false};
  std::atomic<bool> closed_{false};
  int dir_fd_ = -1;
  int super_fd_ = -1;
  int journal_fd_ = -1;  // owned by journal_ once it exists

  lse::Superblock sb_;
  std::vector<Segment> segments_;
  std::vector<uint32_t> open_;   // open client segments, at most k_open_
  uint32_t k_open_ = 1;
  uint32_t reloc_segment_ = UINT32_MAX;
  // Client segments being opened (or reclaimed inline) by PUTs: with open_,
  // at most k_open_ (§6.7.3).
  uint32_t client_openings_ = 0;
  uint32_t preopened_ = UINT32_MAX;  // §6.7.4
  bool preopening_ = false;          // its header being written
  // Advances whenever a client segment is published or a slot released:
  // what a PUT waiting for another's opening waits for.
  uint64_t open_changes_ = 0;
  std::vector<uint32_t> free_;   // free segments, in the order they are taken
  std::deque<uint32_t> fifo_;    // sealed segments, oldest first (§7.2)
  std::deque<uint32_t> seal_queue_;
  // FIFO for switches, including the cleaner (nullptr). A waiting PUT can
  // leave anywhere in the list if it finds room or a REMOVE cancels it.
  std::list<const PutState*> switch_waiters_;

  mutable std::mutex mu_;
  std::condition_variable state_cv_;  // writers, sealer queue, free segments
  std::unordered_map<BlockKey, Entry, KeyHash> index_;
  std::unordered_multimap<BlockKey, Shadow, KeyHash> shadows_;
  std::unordered_map<BlockKey, std::shared_ptr<Flight>, KeyHash> flights_;
  std::unordered_map<BlockKey, Reloc, KeyHash> relocs_;
  std::unordered_map<uint64_t, uint64_t> tenant_bytes_;
  uint64_t used_bytes_ = 0;
  uint64_t next_lsn_ = 1;
  uint64_t next_incarnation_ = 1;
  // KILL entries in the journal whose segment still has the incarnation
  // they name: what a compaction keeps (§4.5).
  std::unordered_map<uint32_t, std::vector<lse::JournalEntry>> live_kills_;
  // Index entries with a retention TTL: the RETAIN entries a compaction keeps.
  size_t retain_entries_ = 0;
  // Relocation budget window (§7.3).
  uint64_t window_client_bytes_ = 0;
  uint64_t window_relocated_bytes_ = 0;

  // Retention.
  uint64_t protected_bytes_ = 0;
  uint64_t protected_count_ = 0;
  uint32_t retain_now_s_ = 0;
  std::map<uint64_t, std::vector<std::pair<BlockKey, uint64_t>>> wheel_;
  uint64_t wheel_entries_ = 0;
  uint64_t retain_expired_ = 0;
  uint64_t retain_evict_skipped_ = 0;
  uint64_t retain_results_[7] = {0, 0, 0, 0, 0, 0, 0};

  // Recovery results kept until Activate().
  struct KillKey {
    uint32_t segment;
    uint64_t incarnation;
    uint32_t offset_blocks;
    bool operator==(const KillKey& o) const {
      return segment == o.segment && incarnation == o.incarnation &&
             offset_blocks == o.offset_blocks;
    }
  };
  struct KillKeyHash {
    size_t operator()(const KillKey& k) const {
      return static_cast<size_t>(k.incarnation * 0x9e3779b97f4a7c15ULL ^
                                 (uint64_t(k.segment) << 32) ^ k.offset_blocks);
    }
  };
  std::unordered_set<KillKey, KillKeyHash> kills_;
  std::vector<lse::JournalEntry> recovered_kills_;
  std::unordered_map<BlockKey, lse::JournalEntry, KeyHash> recovered_retains_;
  uint64_t journal_stop_offset_ = 0;
  uint64_t journal_next_seq_ = 1;
  uint64_t journal_entries_ = 0;
  bool needs_reset_ = false;
  RecoveryStats recovery_;
  Stats stats_;
  std::unique_ptr<DiskEvictionGhost> eviction_ghost_;
  uint64_t ghost_recorded_ = 0;
  uint64_t ghost_dropped_ = 0;
  uint64_t ghost_read_misses_ = 0;
  uint64_t ghost_read_lookup_unavailable_ = 0;
  uint64_t ghost_read_history_matches_ = 0;
  uint64_t ghost_read_entry_snapshot_age_sec_ = 0;

  std::unique_ptr<Journal> journal_;
  bool stop_threads_ = false;
  // The cleaner reclaims only once a PUT has needed a segment beyond the one
  // Activate opened: a restart keeps everything it recovered until then.
  bool cleaner_armed_ = false;
  // Until then a PUT that finds no space waits for the cleaner just armed
  // (a store reopened full whose segments all hold protected values).
  std::chrono::steady_clock::time_point arm_grace_until_{};
  std::thread sealer_;
  std::thread cleaner_;
};

}  // namespace dfkv

#endif  // DFKV_LOG_STORE_H_
