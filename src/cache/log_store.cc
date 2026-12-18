#include "cache/log_store.h"
#include "cache/disk_ring_record.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <new>
#include <random>

#include "common/config_dump.h"
#include "common/version.h"
#include "utils/crc32c.h"
#include "utils/env_parse.h"
#include "utils/log.h"

namespace fs = std::filesystem;

namespace dfkv {

using lse::kBlockBytes;

namespace {

constexpr uint64_t kIncarnationRange = 1024;
constexpr uint64_t kLsnRange = 1ull << 20;
constexpr uint64_t kMinSegmentBytes = 4ull << 20;
constexpr uint64_t kMaxSegmentBytes = 1ull << 30;
constexpr uint32_t kMinSegments = 8;
// Segments held back (§7.1): K open client segments (k_open_), C for the
// cleaner only, and the relocation segment.
constexpr uint32_t kCleanerReserve = 2;
constexpr uint32_t kMaxOpenSegments = 4;
constexpr size_t kSealerQueue = 2;
// How long after the cleaner is armed a PUT that finds no space waits for it
// (§7.1: a store reopened full, every segment holding a protected value).
constexpr uint32_t kArmGraceMs = 1000;
constexpr uint32_t kWheelTickS = 10;
constexpr const char* kSuperName = "lse_super";
constexpr const char* kJournalName = "lse_journal";
constexpr const char* kMarkerName = "lse_initializing";
constexpr const char* kSegmentsDir = "segments";

uint64_t MicrosSince(std::chrono::steady_clock::time_point t0) {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now() - t0)
                                   .count());
}
uint64_t AlignDown(uint64_t v) { return v & ~(kBlockBytes - 1); }
uint64_t AlignUp(uint64_t v) { return (v + kBlockBytes - 1) & ~(kBlockBytes - 1); }
bool IsPowerOfTwo(uint64_t v) { return v != 0 && (v & (v - 1)) == 0; }

struct AlignedBuf {
  char* p = nullptr;
  explicit AlignedBuf(size_t n) {
    if (::posix_memalign(reinterpret_cast<void**>(&p), kBlockBytes,
                         n == 0 ? kBlockBytes : n) != 0)
      p = nullptr;
  }
  ~AlignedBuf() { std::free(p); }
  AlignedBuf(const AlignedBuf&) = delete;
  AlignedBuf& operator=(const AlignedBuf&) = delete;
};

// Room the summary of a segment with `records` records will take (§6.1); its
// checksum is in the trailer.
uint64_t SummaryRoom(uint64_t records) {
  return AlignUp(records * lse::kSummaryEntryBytes);
}

bool PwriteAll(lse::IoBackend* io, int fd, const struct iovec* iov, int n,
               uint64_t offset, bool dsync) {
  size_t total = 0;
  for (int i = 0; i < n; ++i) total += iov[i].iov_len;
  std::vector<struct iovec> rest(iov, iov + n);
  size_t done = 0;
  while (done < total) {
    const ssize_t w = io->Pwritev(fd, rest.data(), static_cast<int>(rest.size()),
                                  static_cast<off_t>(offset + done), dsync);
    if (w <= 0) {
      if (w == 0) errno = EIO;
      return false;
    }
    done += static_cast<size_t>(w);
    size_t skip = static_cast<size_t>(w);
    while (!rest.empty() && skip >= rest.front().iov_len) {
      skip -= rest.front().iov_len;
      rest.erase(rest.begin());
    }
    if (!rest.empty() && skip != 0) {
      rest.front().iov_base = static_cast<char*>(rest.front().iov_base) + skip;
      rest.front().iov_len -= skip;
    }
  }
  return true;
}

// `data` copied into `buf`, aligned and AlignUp(len) long, padded with
// zeros, and written from there.
bool PwriteCopy(lse::IoBackend* io, int fd, char* buf, const void* data,
                size_t len, uint64_t offset, bool dsync) {
  std::memset(buf, 0, AlignUp(len));
  std::memcpy(buf, data, len);
  struct iovec iov = {buf, static_cast<size_t>(AlignUp(len))};
  return PwriteAll(io, fd, &iov, 1, offset, dsync);
}

bool PwriteBlock(lse::IoBackend* io, int fd, const void* data, size_t len,
                 uint64_t offset, bool dsync) {
  AlignedBuf buf(AlignUp(len));
  if (buf.p == nullptr) {
    errno = ENOMEM;  // posix_memalign returns its error, errno is stale
    return false;
  }
  return PwriteCopy(io, fd, buf.p, data, len, offset, dsync);
}

bool PreadAll(lse::IoBackend* io, int fd, void* buf, size_t n,
              uint64_t offset) {
  size_t done = 0;
  while (done < n) {
    const ssize_t r = io->Pread(fd, static_cast<char*>(buf) + done, n - done,
                                static_cast<off_t>(offset + done));
    if (r < 0) return false;
    if (r == 0) {
      std::memset(static_cast<char*>(buf) + done, 0, n - done);  // past EOF
      return true;
    }
    done += static_cast<size_t>(r);
  }
  return true;
}

lse::Uuid RandomUuid() {
  std::random_device rd;
  lse::Uuid u;
  for (size_t i = 0; i < u.size(); i += 4) {
    const uint32_t v = rd();
    std::memcpy(u.data() + i, &v, 4);
  }
  return u;
}

int OpenJournalFile(lse::IoBackend* io, const std::string& path, int flags) {
  int fd = io->Open(path, flags | O_DIRECT, 0644);
  if (fd < 0 && errno == EINVAL) fd = io->Open(path, flags, 0644);  // tmpfs
  return fd;
}

}  // namespace

// ---- the metadata journal's writer (design §4.5) ---------------------------
// One thread per store. Entries come in through a queue, each with a ticket;
// the thread writes them as 4 KiB blocks, one block per synchronous
// pwritev2(RWF_DSYNC), and advances the durable ticket after each write. It
// takes the store's mutex only to collect the live entries for a compaction,
// and never while holding its own, so the store may enqueue while holding
// its mutex. It owns the journal's descriptor.
class LogStore::Journal {
 public:
  Journal(LogStore* store, int fd, uint64_t offset, uint64_t next_seq,
          uint64_t entries)
      : store_(store),
        io_(store->io_.get()),
        fd_(fd),
        uuid_(store->sb_.store_uuid),
        offset_(offset),
        next_seq_(next_seq),
        entries_(entries),
        compact_bytes_(std::max<uint64_t>(store->opt_.journal_compact_bytes,
                                          kBlockBytes)),
        next_check_(std::max(offset, compact_bytes_)) {
    thread_ = std::thread([this] { Loop(); });
  }
  ~Journal() {
    Stop();
    if (fd_ >= 0) io_->Close(fd_);
  }

  // Called with the store mutex held, so journal order follows store order.
  uint64_t Enqueue(const lse::JournalEntry& e) {
    std::lock_guard<std::mutex> lk(mu_);
    queue_.push_back({e, ++enqueued_});
    cv_.notify_one();
    return enqueued_;
  }
  uint64_t LastTicket() {
    std::lock_guard<std::mutex> lk(mu_);
    return enqueued_;
  }
  bool WaitDurable(uint64_t ticket) {
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] { return durable_ >= ticket || failed_; });
    return durable_ >= ticket;
  }
  bool Failed() {
    std::lock_guard<std::mutex> lk(mu_);
    return failed_;
  }
  uint64_t Compactions() {
    std::lock_guard<std::mutex> lk(mu_);
    return compactions_;
  }
  void WalkStats(Stats* st) {
    std::lock_guard<std::mutex> lk(mu_);
    st->journal_index_walks = walks_;
    st->journal_index_walk_us = walk_us_;
    st->journal_index_walk_max_us = walk_max_us_;
  }
  uint64_t Bytes() {
    std::lock_guard<std::mutex> lk(mu_);
    return offset_;
  }
  // Writes what is queued, then ends the thread.
  void Stop() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      cv_.notify_one();
    }
    if (thread_.joinable()) thread_.join();
  }

 private:
  struct Queued {
    lse::JournalEntry entry;
    uint64_t ticket;
  };
  void Fail(std::unique_lock<std::mutex>& lk, int err) {
    failed_ = true;
    DFKV_LOG_ERROR(std::string("lse: journal write failed: ") +
                   std::strerror(err));
    done_cv_.notify_all();
    // Nothing more is written: an acknowledged kill is never followed by
    // a lost one (design §4.5).
    cv_.wait(lk, [&] { return stop_; });
  }
  void Loop() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
      cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
      if (queue_.empty()) return;  // stopping, nothing left
      if (offset_ >= next_check_) {
        // Compaction (§4.5): no group is taken meanwhile; callers keep
        // waiting for their acknowledgement.
        lk.unlock();
        int err = 0;
        const bool ok = MaybeCompact(&err);
        lk.lock();
        if (!ok) return Fail(lk, err);
      }
      lse::JournalBlock block;
      block.store_uuid = uuid_;
      block.sequence = next_seq_;
      uint64_t last = 0;
      while (!queue_.empty() &&
             block.entries.size() < lse::kJournalEntriesPerBlock) {
        block.entries.push_back(queue_.front().entry);
        last = queue_.front().ticket;
        queue_.pop_front();
      }
      const uint64_t offset = offset_;
      lk.unlock();
      store_->Hook("journal.before_write");
      lse::Block bytes;
      // The loop above never takes more than a block holds.
      bool ok = lse::EncodeJournalBlock(block, &bytes) &&
                PwriteBlock(io_, fd_, bytes.data(), kBlockBytes, offset,
                            /*dsync=*/true);
      const int err = errno;
      lk.lock();
      if (!ok) return Fail(lk, err);
      offset_ += kBlockBytes;
      ++next_seq_;
      entries_ += block.entries.size();
      durable_ = last;
      done_cv_.notify_all();
    }
  }
  // Runs on the writer thread without its mutex. False on an I/O error.
  bool MaybeCompact(int* err) {
    uint64_t written;
    {
      std::lock_guard<std::mutex> lk(mu_);
      written = entries_;
    }
    auto not_yet = [&] {
      std::lock_guard<std::mutex> lk(mu_);
      next_check_ = offset_ + compact_bytes_ / 4 + kBlockBytes;
      return true;
    };
    // What compaction keeps is counted, not gathered: gathering walks the
    // whole index under the store's mutex, which stalls every lookup and
    // write of the disk for as long, so it happens only when compacting.
    if (written <= 4 * store_->LiveJournalCount()) return not_yet();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<lse::JournalEntry> live = store_->LiveJournalEntries();
    const uint64_t us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count());
    {
      std::lock_guard<std::mutex> lk(mu_);
      ++walks_;
      walk_us_ += us;
      walk_max_us_ = std::max(walk_max_us_, us);
    }
    if (us >= 50000)
      DFKV_LOG_WARN("lse: " + store_->opt_.dir + ": journal compaction gathered " +
                    std::to_string(live.size()) + " entries under the store lock in " +
                    std::to_string(us / 1000) + " ms");
    if (written <= 4 * live.size()) return not_yet();
    store_->Hook("compact.begin");
    const fs::path root(store_->opt_.dir);
    const std::string fresh = (root / (std::string(kJournalName) + ".new")).string();
    const int fd = OpenJournalFile(io_, fresh, O_RDWR | O_CREAT | O_TRUNC);
    if (fd < 0) {
      *err = errno;
      return false;
    }
    uint64_t seq = 1, off = 0;
    for (size_t i = 0; i < live.size(); i += lse::kJournalEntriesPerBlock) {
      lse::JournalBlock block;
      block.store_uuid = uuid_;
      block.sequence = seq++;
      const size_t end = std::min(live.size(), i + lse::kJournalEntriesPerBlock);
      block.entries.assign(live.begin() + i, live.begin() + end);
      lse::Block bytes;
      if (!lse::EncodeJournalBlock(block, &bytes) ||
          !PwriteBlock(io_, fd, bytes.data(), kBlockBytes, off, true)) {
        *err = errno;
        io_->Close(fd);
        return false;
      }
      off += kBlockBytes;
    }
    if (io_->Fdatasync(fd) != 0) {
      *err = errno;
      io_->Close(fd);
      return false;
    }
    store_->Hook("compact.after_write");
    if (io_->Rename(fresh, (root / kJournalName).string()) != 0 ||
        io_->Fsync(store_->dir_fd_) != 0) {
      *err = errno;
      io_->Close(fd);
      return false;
    }
    store_->Hook("compact.after_rename");
    io_->Close(fd_);
    std::lock_guard<std::mutex> lk(mu_);
    fd_ = fd;
    offset_ = off;
    next_seq_ = seq;
    entries_ = live.size();
    next_check_ = std::max(offset_ + compact_bytes_ / 4 + kBlockBytes,
                           compact_bytes_);
    ++compactions_;
    return true;
  }

  LogStore* const store_;
  lse::IoBackend* io_;
  int fd_;
  const lse::Uuid uuid_;
  std::mutex mu_;
  std::condition_variable cv_, done_cv_;
  std::deque<Queued> queue_;
  uint64_t enqueued_ = 0;
  uint64_t durable_ = 0;
  uint64_t offset_;
  uint64_t next_seq_;
  uint64_t entries_;
  const uint64_t compact_bytes_;
  uint64_t next_check_;
  uint64_t compactions_ = 0;
  uint64_t walks_ = 0, walk_us_ = 0, walk_max_us_ = 0;
  bool failed_ = false;
  bool stop_ = false;
  std::thread thread_;
};

// ---- settings and geometry -------------------------------------------------
void LogStore::ApplyEnvironment(Options* o) {
  auto env = [](const char* name, uint64_t dflt, uint64_t lo, uint64_t hi) {
    envparse::U64Spec spec;
    spec.fallback = dflt;
    spec.min = lo;
    spec.max = hi;
    return envparse::EnvU64(name, spec);
  };
  o->sync_ms = static_cast<uint32_t>(env("DFKV_LSE_SYNC_MS", o->sync_ms, 1, 3600000));
  o->open_segments = static_cast<uint32_t>(
      env("DFKV_LSE_OPEN_SEGMENTS", o->open_segments, 0, kMaxOpenSegments));
  o->pin_wait_ms =
      static_cast<uint32_t>(env("DFKV_LSE_PIN_WAIT_MS", o->pin_wait_ms, 0, 600000));
  o->relocate_pct =
      static_cast<uint32_t>(env("DFKV_LSE_RELOCATE_PCT", o->relocate_pct, 0, 100));
  // The retention settings (DFKV_RETAIN_*), with their defaults and bounds.
  o->retain_enabled = env("DFKV_RETAIN_ENABLE", 1, 0, 1) == 1;
  o->retain_max_ttl_s =
      static_cast<uint32_t>(env("DFKV_RETAIN_MAX_TTL_S", 3600, 1, 7 * 86400));
  o->retain_max_pct = static_cast<uint32_t>(env("DFKV_RETAIN_MAX_PCT", 60, 0, 95));
  o->retain_persist_min_delta_s =
      static_cast<uint32_t>(env("DFKV_RETAIN_PERSIST_MIN_DELTA_S", 60, 0, 86400));
  {
    envparse::U64Spec spec;
    spec.fallback = o->eviction_ghost_capacity;
    spec.max = std::numeric_limits<size_t>::max();
    spec.zero_means = "eviction ghost off";
    o->eviction_ghost_capacity = static_cast<size_t>(
        envparse::EnvU64("DFKV_EVICTION_GHOST_CAPACITY_PER_DISK", spec));
    config_dump::RecordResolved("DFKV_EVICTION_GHOST_CAPACITY_PER_DISK",
                                std::to_string(o->eviction_ghost_capacity));
  }
}

bool LogStore::GeometryFor(uint64_t capacity, uint64_t segment_override,
                           Geometry* out, std::string* error) {
  uint64_t seg = segment_override;
  if (seg != 0) {
    if (!IsPowerOfTwo(seg) || seg < kMinSegmentBytes || seg > kMaxSegmentBytes) {
      *error = "segment size must be a power of two in [4 MiB, 1 GiB]";
      return false;
    }
  } else {
    seg = kMaxSegmentBytes;
    while (seg > kMinSegmentBytes && seg > capacity / 32) seg >>= 1;
  }
  const uint64_t count = capacity / seg;
  if (count < kMinSegments) {
    *error = "capacity " + std::to_string(capacity) +
             " is below the log engine's minimum of 8 segments of " +
             std::to_string(seg) + " bytes";
    return false;
  }
  if (count > UINT32_MAX) {
    *error = "capacity too large";
    return false;
  }
  out->segment_bytes = seg;
  out->segment_count = static_cast<uint32_t>(count);
  return true;
}

// ---- construction, init and recovery ---------------------------------------
LogStore::LogStore(Options opt, bool* ok) : opt_(std::move(opt)) {
  io_ = opt_.io ? opt_.io : std::shared_ptr<lse::IoBackend>(
                                lse::MakeSystemIoBackend());
  ok_ = [&] {
    if (opt_.dir.empty()) return SetError("no directory");
    std::error_code ec;
    fs::create_directories(opt_.dir, ec);
    if (ec) return SetError("cannot create " + opt_.dir + ": " + ec.message());
    if (!LockDirectory()) return false;
    // Re-checked under the lock (design §10.1): what the directory holds.
    const fs::path root(opt_.dir);
    bool foreign = false, marker = false, super = false;
    std::string first_foreign;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end;
         it.increment(ec)) {
      const std::string name = it->path().filename().string();
      if (name == "lost+found") {
        // A file system check put files there: refused like foreign
        // content (design §10.1), the directory left as it is.
        std::error_code lf_ec;
        if (!it->is_directory(lf_ec) || lf_ec ||
            !fs::is_empty(it->path(), lf_ec) || lf_ec) {
          foreign = true;
          if (first_foreign.empty()) first_foreign = "lost+found (not empty)";
        }
        continue;
      }
      if (IsDiskRingRecordName(name)) continue;
      if (name == kMarkerName) {
        marker = true;
        continue;
      }
      if (name == kSuperName) super = true;
      if (name == kSuperName || name == kJournalName || name == kSegmentsDir ||
          name == std::string(kJournalName) + ".new")
        continue;
      foreign = true;
      if (first_foreign.empty()) first_foreign = name;
    }
    if (ec) return SetError("cannot list " + opt_.dir + ": " + ec.message());
    if (foreign)
      return SetError("cache directory holds files of no log store (" +
                      first_foreign +
                      "); inspect them, nothing was changed");
    if (super && !marker) return OpenStore();
    if (super && marker) {
      // InitStore truncates the marker, journal and superblock. Before any of
      // those writes, reject a real development-format superblock from an
      // interrupted initialization. Malformed final-format remnants retain
      // the previous init/recovery behavior; an I/O failure never falls
      // through to destructive reinitialization.
      const std::string path = (root / kSuperName).string();
      const int fd = io_->Open(path, O_RDONLY, 0);
      if (fd < 0)
        return SetErrno("cannot open lse_super before initialization", errno);
      AlignedBuf buf(2 * kBlockBytes);
      if (buf.p == nullptr) {
        io_->Close(fd);
        return SetError("out of memory");
      }
      if (!PreadAll(io_.get(), fd, buf.p, 2 * kBlockBytes, 0)) {
        const int saved_errno = errno;
        io_->Close(fd);
        return SetErrno("cannot read lse_super before initialization",
                        saved_errno);
      }
      bool development = false;
      for (int copy = 0; copy < 2; ++copy) {
        lse::Superblock ignored;
        development |= lse::DecodeSuperblock(
                           reinterpret_cast<const uint8_t*>(buf.p) +
                               copy * kBlockBytes,
                           /*allow_development=*/false, &ignored) ==
                       lse::DecodeError::kDevelopmentFormat;
      }
      io_->Close(fd);
      if (development)
        return SetError("lse_super is not usable: development format");
    }
    if (!marker && (fs::exists(root / kJournalName, ec) ||
                    fs::exists(root / kSegmentsDir, ec)))
      return SetError(
          "log store without lse_super; inspect it, nothing was changed");
    Geometry g;
    std::string error;
    if (!GeometryFor(opt_.capacity_bytes, opt_.segment_bytes, &g, &error))
      return SetError(error);
    return InitStore(g);
  }();
  if (ok_ && opt_.eviction_ghost_capacity != 0) {
    eviction_ghost_ = std::make_unique<DiskEvictionGhost>(
        opt_.eviction_ghost_capacity, GhostNowSec());
  }
  if (ok_ && !opt_.defer_activation) ok_ = Activate();
  if (ok) *ok = ok_;
}

LogStore::~LogStore() {
  if (activated_.load() && !closed_.load()) Close();
  journal_.reset();
  for (auto& s : segments_) {
    if (s.fd >= 0) io_->Close(s.fd);
    if (s.dio_fd >= 0) io_->Close(s.dio_fd);
  }
  if (super_fd_ >= 0) io_->Close(super_fd_);
  if (journal_fd_ >= 0) io_->Close(journal_fd_);
  if (dir_fd_ >= 0) ::close(dir_fd_);  // releases the lock
}

bool LogStore::SetError(std::string error) {
  if (startup_error_.empty()) startup_error_ = std::move(error);
  return false;
}
bool LogStore::SetErrno(std::string what, int err) {
  return SetError(what + ": " + std::strerror(err));
}

bool LogStore::LockDirectory() {
  dir_fd_ = ::open(opt_.dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (dir_fd_ < 0) return SetErrno("cannot open " + opt_.dir, errno);
  if (::flock(dir_fd_, LOCK_EX | LOCK_NB) != 0) {
    if (errno == EWOULDBLOCK)
      return SetError(opt_.dir + " is in use by another process");
    return SetErrno("cannot lock " + opt_.dir, errno);
  }
  return true;
}

uint32_t LogStore::Now() const {
  if (opt_.clock) return opt_.clock();
  return static_cast<uint32_t>(
      std::chrono::duration_cast<std::chrono::seconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}

uint64_t LogStore::GhostNowSec() const {
  if (opt_.clock) return static_cast<uint64_t>(opt_.clock());
  static const std::chrono::steady_clock::time_point kEpoch =
      std::chrono::steady_clock::now();
  const std::chrono::steady_clock::duration elapsed =
      std::chrono::steady_clock::now() - kEpoch;
  if (elapsed <= std::chrono::steady_clock::duration::zero()) return 0;
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::seconds>(elapsed).count());
}

void LogStore::RecordEvictionGhostLocked(const BlockKey& key) {
  if (!eviction_ghost_) return;
  const uint64_t settled_at_sec = GhostNowSec();
  // Eviction ghost history is optional observability metadata; contain STL node
  // allocation failure here so segment reclaim and inline eviction never abort
  // or propagate std::bad_alloc into storage paths.
  try {
    if (eviction_ghost_->RecordEviction(key, settled_at_sec)) {
      ++ghost_recorded_;
    } else {
      eviction_ghost_->NoteDroppedEviction(std::nullopt);
      ++ghost_dropped_;
    }
  } catch (const std::bad_alloc&) {
    eviction_ghost_->NoteDroppedEviction(settled_at_sec);
    ++ghost_dropped_;
  }
}

std::string LogStore::SegmentPath(uint32_t index) const {
  char name[32];
  std::snprintf(name, sizeof(name), "G%06u", index);
  return (fs::path(opt_.dir) / kSegmentsDir / name).string();
}

bool LogStore::SyncDir(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (fd < 0) return false;
  const bool ok = io_->Fsync(fd) == 0;
  ::close(fd);
  return ok;
}

bool LogStore::WriteSuperblock() {
  ++sb_.sequence;
  const lse::Block b = lse::EncodeSuperblock(sb_);
  return PwriteBlock(io_.get(), super_fd_, b.data(), kBlockBytes,
                     (sb_.sequence % 2) * kBlockBytes, /*dsync=*/true);
}

bool LogStore::OpenSegmentFile(uint32_t i, bool create) {
  const std::string path = SegmentPath(i);
  Segment& s = segments_[i];
  s.fd = io_->Open(path, O_RDWR | (create ? O_CREAT : 0), 0644);
  if (s.fd < 0) return SetErrno("cannot open segment " + path, errno);
  struct stat st {};
  if (::fstat(s.fd, &st) != 0) return SetErrno("cannot inspect " + path, errno);
  if (create) {
    const int rc =
        opt_.direct_writes
            ? io_->Fallocate(s.fd, 0, static_cast<off_t>(sb_.segment_bytes))
            : io_->Ftruncate(s.fd, static_cast<off_t>(sb_.segment_bytes));
    if (rc != 0) return SetErrno("cannot size segment " + path, errno);
    // The size is metadata: durable only with the file's own sync.
    if (io_->Fdatasync(s.fd) != 0)
      return SetErrno("cannot sync segment " + path, errno);
  } else if (static_cast<uint64_t>(st.st_size) != sb_.segment_bytes) {
    return SetError("segment " + path + " has the wrong size");
  }
  if (opt_.direct_writes) {
    s.dio_fd = io_->Open(path, O_RDWR | O_DIRECT, 0);
    if (s.dio_fd < 0 && errno == EINVAL) {
      // The filesystem takes no O_DIRECT (tmpfs): buffered.
      DFKV_LOG_WARN("lse: " + opt_.dir +
                    ": O_DIRECT not supported here; writing buffered");
      opt_.direct_writes = false;
      return true;
    }
    if (s.dio_fd < 0) return SetErrno("cannot open " + path + " for O_DIRECT", errno);
    // The barrier (design §8.3 step 2): fallocate waits for direct I/O a
    // killed predecessor may still have in flight on this file.
    if (!create &&
        io_->Fallocate(s.fd, 0, static_cast<off_t>(sb_.segment_bytes)) != 0)
      return SetErrno("cannot fallocate segment " + path, errno);
    // Every later read, write and sync goes through the O_DIRECT descriptor
    // (fdatasync covers the file whichever descriptor it is called on): one
    // descriptor per segment, not two.
    io_->Close(s.fd);
    s.fd = -1;
  }
  return true;
}

bool LogStore::OpenSegmentFiles(bool create) {
  segments_.assign(sb_.segment_count, Segment{});
  for (uint32_t i = 0; i < sb_.segment_count; ++i)
    if (!OpenSegmentFile(i, create)) return false;
  return true;
}

bool LogStore::InitStore(const Geometry& g) {
  const fs::path root(opt_.dir);
  const std::string marker = (root / kMarkerName).string();
  int fd = io_->Open(marker, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return SetErrno("cannot create " + marker, errno);
  io_->Close(fd);
  if (io_->Fsync(dir_fd_) != 0) return SetErrno("cannot sync " + opt_.dir, errno);
  Hook("init.after_marker");
  const std::string segdir = (root / kSegmentsDir).string();
  if (io_->Mkdir(segdir, 0755) != 0 && errno != EEXIST)
    return SetErrno("cannot create " + segdir, errno);

  sb_ = lse::Superblock{};
  // Format frozen at stage 10: new stores carry no development bit.
  sb_.store_uuid = RandomUuid();
  sb_.segment_bytes = g.segment_bytes;
  sb_.segment_count = g.segment_count;
  sb_.incarnation_reserved = uint64_t(g.segment_count) + 1 + kIncarnationRange;
  sb_.lsn_reserved = 1 + kLsnRange;
  sb_.created_by = Version();
  if (!OpenSegmentFiles(/*create=*/true)) return false;
  next_incarnation_ = 1;
  for (uint32_t i = 0; i < g.segment_count; ++i)
    if (!FreshHeader(i, /*empty=*/true))
      return SetErrno("cannot write a segment header", errno);
  if (!SyncDir(segdir)) return SetErrno("cannot sync " + segdir, errno);

  journal_fd_ = OpenJournalFile(io_.get(), (root / kJournalName).string(),
                                O_RDWR | O_CREAT | O_TRUNC);
  if (journal_fd_ < 0) return SetErrno("cannot create the journal", errno);
  if (io_->Fdatasync(journal_fd_) != 0)
    return SetErrno("cannot sync the journal", errno);
  super_fd_ = io_->Open((root / kSuperName).string(),
                        O_RDWR | O_CREAT | O_TRUNC, 0644);
  if (super_fd_ < 0) return SetErrno("cannot create lse_super", errno);
  if (!WriteSuperblock() || !WriteSuperblock())  // both copies
    return SetErrno("cannot write lse_super", errno);
  if (io_->Fsync(dir_fd_) != 0) return SetErrno("cannot sync " + opt_.dir, errno);
  Hook("init.after_super");
  if (io_->Unlink(marker) != 0) return SetErrno("cannot remove " + marker, errno);
  if (io_->Fsync(dir_fd_) != 0) return SetErrno("cannot sync " + opt_.dir, errno);

  next_incarnation_ = sb_.incarnation_reserved;
  next_lsn_ = sb_.lsn_reserved;
  for (uint32_t i = 0; i < g.segment_count; ++i) free_.push_back(i);
  return true;
}

bool LogStore::ReadSuperblock() {
  AlignedBuf buf(2 * kBlockBytes);
  if (buf.p == nullptr) return SetError("out of memory");
  if (!PreadAll(io_.get(), super_fd_, buf.p, 2 * kBlockBytes, 0))
    return SetErrno("cannot read lse_super", errno);
  bool have = false;
  bool development = false;
  lse::DecodeError why = lse::DecodeError::kBadMagic;
  for (int copy = 0; copy < 2; ++copy) {
    lse::Superblock sb;
    const auto e = lse::DecodeSuperblock(
        reinterpret_cast<const uint8_t*>(buf.p) + copy * kBlockBytes,
        /*allow_development=*/false, &sb);
    if (e == lse::DecodeError::kDevelopmentFormat) development = true;
    if (e != lse::DecodeError::kOk) {
      if (why == lse::DecodeError::kBadMagic) why = e;
      continue;
    }
    if (!have || sb.sequence > sb_.sequence) sb_ = sb;
    have = true;
  }
  // A store is development format if either durable copy still says so; one
  // externally edited final-looking copy must not bypass the stage-10 gate.
  if (development)
    return SetError("lse_super is not usable: development format");
  if (!have)
    return SetError(std::string("lse_super is not usable: ") +
                    lse::DecodeErrorName(why));
  return true;
}

bool LogStore::ReadJournal() {
  struct stat st {};
  if (::fstat(journal_fd_, &st) != 0) {
    needs_reset_ = true;  // an unreadable journal resets (design §4.5)
    return true;
  }
  const uint64_t size = static_cast<uint64_t>(st.st_size);
  AlignedBuf buf(kBlockBytes);
  if (buf.p == nullptr) return SetError("out of memory");
  uint64_t offset = 0, seq = 1;
  bool stopped = false;
  for (; offset + kBlockBytes <= size; offset += kBlockBytes) {
    if (!PreadAll(io_.get(), journal_fd_, buf.p, kBlockBytes, offset)) {
      DFKV_LOG_ERROR("lse: " + opt_.dir + ": journal read error; resetting");
      needs_reset_ = true;
      recovery_.journal_damaged = true;
      return true;
    }
    lse::JournalBlock jb;
    const auto e = lse::DecodeJournalBlock(
        reinterpret_cast<const uint8_t*>(buf.p), sb_.store_uuid, &jb);
    if (!stopped) {
      if (e != lse::DecodeError::kOk || jb.sequence != seq) {
        stopped = true;
        journal_stop_offset_ = offset;
        journal_next_seq_ = seq;
        continue;
      }
      ++recovery_.journal_blocks;
      ++seq;
      journal_entries_ += jb.entries.size();
      for (const auto& entry : jb.entries) {
        if (entry.type == lse::kJournalKill) {
          kills_.insert({entry.segment_index, entry.incarnation,
                         entry.offset_blocks});
          recovered_kills_.push_back(entry);
        } else if (entry.type == lse::kJournalRetain) {
          recovered_retains_[entry.key] = entry;  // the latest wins
        }
      }
    } else if (e == lse::DecodeError::kOk && jb.sequence >= seq) {
      // A valid block beyond the stopping point: a block inside the durable
      // range was damaged after it was written.
      DFKV_LOG_ERROR("lse: " + opt_.dir +
                     ": journal damaged inside its durable range; the store "
                     "will be reset to empty");
      needs_reset_ = true;
      recovery_.journal_damaged = true;
      return true;
    }
  }
  if (!stopped) {
    journal_stop_offset_ = offset;
    journal_next_seq_ = seq;
  }
  return true;
}

// The trailer and summary of a sealed segment (§8.3 step 4): `*loaded` false
// when there is none valid for the current incarnation (the caller walks).
bool LogStore::LoadSummary(uint32_t index,
                           std::vector<lse::SummaryEntry>* records,
                           bool* loaded) {
  *loaded = false;
  Segment& s = segments_[index];
  const int fd = IoFd(s);
  AlignedBuf tb(kBlockBytes);
  if (tb.p == nullptr) return SetError("out of memory");
  if (!PreadAll(io_.get(), fd, tb.p, kBlockBytes, sb_.segment_bytes - kBlockBytes))
    return SetErrno("cannot read segment " + SegmentPath(index), errno);
  lse::Trailer t;
  if (lse::DecodeTrailer(reinterpret_cast<const uint8_t*>(tb.p), sb_.store_uuid,
                         s.incarnation, sb_.segment_bytes,
                         &t) != lse::DecodeError::kOk)
    return true;
  std::vector<lse::SummaryEntry> entries;
  if (t.summary_length != 0) {
    AlignedBuf sbuf(AlignUp(t.summary_length));
    if (sbuf.p == nullptr) return SetError("out of memory");
    if (!PreadAll(io_.get(), fd, sbuf.p, AlignUp(t.summary_length),
                  t.summary_offset))
      return SetErrno("cannot read segment " + SegmentPath(index), errno);
    const auto* bytes = reinterpret_cast<const uint8_t*>(sbuf.p);
    if (Crc32c(bytes, t.summary_length) != t.summary_crc) return true;  // C10
    if (!lse::DecodeSummary(bytes, t.summary_length, sb_.segment_bytes, &entries))
      return true;
    for (const auto& e : entries)
      if (uint64_t(e.offset_blocks) * kBlockBytes >= t.summary_offset)
        return true;  // a record after the summary: not ours to trust
  } else if (Crc32c(nullptr, 0) != t.summary_crc) {
    return true;
  }
  *records = std::move(entries);
  s.append_off = t.summary_offset;
  s.last_lsn = t.last_write_lsn;
  *loaded = true;
  return true;
}

bool LogStore::WalkSegment(uint32_t index,
                           std::vector<lse::SummaryEntry>* records) {
  Segment& s = segments_[index];
  const int fd = IoFd(s);
  const uint64_t end = sb_.segment_bytes - kBlockBytes;  // the trailer block
  AlignedBuf header(kBlockBytes);
  if (header.p == nullptr) return SetError("out of memory");
  // One payload buffer for the walk, grown to the largest value met.
  std::unique_ptr<AlignedBuf> data;
  size_t data_cap = 0;
  uint64_t off = kBlockBytes;
  uint64_t last_end = kBlockBytes;
  bool resync = false;
  while (off + kBlockBytes <= end) {
    if (!PreadAll(io_.get(), fd, header.p, kBlockBytes, off))
      return SetErrno("cannot read segment " + SegmentPath(index), errno);
    lse::RecordHeader h;
    const auto e = lse::DecodeRecordHeader(
        reinterpret_cast<const uint8_t*>(header.p), sb_.store_uuid,
        s.incarnation, sb_.segment_bytes, &h);
    if (e != lse::DecodeError::kOk) {
      off += kBlockBytes;  // resynchronize block by block (design §8.3)
      resync = true;
      continue;
    }
    const uint64_t footprint = lse::RecordFootprint(h);
    if (h.value_len == 0 || off + footprint > end) {
      off += kBlockBytes;
      resync = true;
      continue;
    }
    bool payload_ok = false;
    if (h.flags & lse::kRecordFlagInline) {
      payload_ok = Crc32c(header.p + h.header_len, h.value_len) == h.payload_crc;
    } else {
      if (AlignUp(h.value_len) > data_cap) {
        data_cap = AlignUp(h.value_len);
        data = std::make_unique<AlignedBuf>(data_cap);
        if (data->p == nullptr) return SetError("out of memory");
      }
      if (!PreadAll(io_.get(), fd, data->p, AlignUp(h.value_len),
                    off + kBlockBytes))
        return SetErrno("cannot read segment " + SegmentPath(index), errno);
      payload_ok = Crc32c(data->p, h.value_len) == h.payload_crc;
    }
    if (!payload_ok) {
      ++recovery_.records_rejected;
      if (resync) {  // a resynchronized header must also verify its payload
        off += kBlockBytes;
        continue;
      }
      off += footprint;  // the header's length is trustworthy (its CRC passed)
      continue;
    }
    resync = false;
    lse::SummaryEntry r;
    r.key = h.key;
    r.value_len = h.value_len;
    r.generation = h.generation;
    r.write_lsn = h.write_lsn;
    r.offset_blocks = static_cast<uint32_t>(off / kBlockBytes);
    r.payload_crc = h.payload_crc;
    r.flags = h.flags;
    r.header_len = h.header_len;
    records->push_back(r);
    s.last_lsn = std::max(s.last_lsn, h.write_lsn);
    off += footprint;
    last_end = off;
  }
  s.append_off = last_end;
  return true;
}

bool LogStore::OpenStore() {
  const fs::path root(opt_.dir);
  super_fd_ = io_->Open((root / kSuperName).string(), O_RDWR, 0);
  if (super_fd_ < 0) return SetErrno("cannot open lse_super", errno);
  if (!ReadSuperblock()) return false;
  if (!OpenSegmentFiles(/*create=*/false)) return false;
  journal_fd_ = OpenJournalFile(io_.get(), (root / kJournalName).string(), O_RDWR);
  if (journal_fd_ < 0) return SetErrno("cannot open the journal", errno);
  if (!ReadJournal()) return false;
  if (sb_.reset_in_progress) needs_reset_ = true;

  // Segment headers; then each segment's summary, or its records by a walk.
  AlignedBuf buf(kBlockBytes);
  if (buf.p == nullptr) return SetError("out of memory");
  for (uint32_t i = 0; i < sb_.segment_count; ++i) {
    Segment& s = segments_[i];
    const int fd = IoFd(s);
    if (!PreadAll(io_.get(), fd, buf.p, kBlockBytes, 0))
      return SetErrno("cannot read the header of " + SegmentPath(i), errno);
    lse::SegmentHeader h;
    const auto e = lse::DecodeSegmentHeader(
        reinterpret_cast<const uint8_t*>(buf.p), sb_.store_uuid, &h);
    if (e == lse::DecodeError::kForeignStore)
      return SetError(SegmentPath(i) + " belongs to another store");
    s.header_valid = e == lse::DecodeError::kOk && h.segment_index == i;
    s.incarnation = s.header_valid ? h.incarnation : 0;
  }
  std::vector<bool> walked(sb_.segment_count, false);
  if (!needs_reset_) {
    for (uint32_t i = 0; i < sb_.segment_count; ++i) {
      Segment& s = segments_[i];
      if (!s.header_valid) continue;
      std::vector<lse::SummaryEntry> records;
      bool loaded = false;
      if (!LoadSummary(i, &records, &loaded)) return false;
      if (loaded) {
        ++recovery_.summaries_loaded;
      } else {
        records.clear();
        s.last_lsn = 0;
        if (!WalkSegment(i, &records)) return false;
        ++recovery_.segments_walked;
        walked[i] = true;
      }
      s.records = static_cast<uint32_t>(records.size());
      for (const auto& r : records) {
        const Location loc{i, s.incarnation, r.offset_blocks};
        if (kills_.count({i, s.incarnation, r.offset_blocks})) {
          ++recovery_.records_killed;
          continue;
        }
        Entry entry;
        entry.loc = loc;
        entry.value_len = r.value_len;
        entry.generation = r.generation;
        entry.payload_crc = r.payload_crc;
        entry.inline_at =
            (r.flags & lse::kRecordFlagInline) ? r.header_len : uint16_t(0);
        entry.write_lsn = r.write_lsn;
        auto it = index_.find(r.key);
        if (it == index_.end()) {
          index_.emplace(r.key, entry);
          ++s.live;
          continue;
        }
        // Newest wins; at equal generation, the later write (a relocated
        // copy). The loser stays accounted for as a shadow (design §8.3).
        Entry& cur = it->second;
        const bool newer = r.generation > cur.generation ||
                           (r.generation == cur.generation &&
                            r.write_lsn > cur.write_lsn);
        if (newer) {
          AddShadowLocked(r.key, cur.loc, cur.generation);
          --segments_[cur.loc.segment].live;
          cur = entry;
          ++s.live;
        } else {
          AddShadowLocked(r.key, loc, r.generation);
        }
        ++recovery_.records_superseded;
      }
      s.summary = std::move(records);
    }
    k_open_ = OpenSegmentCount();  // the retention budget leaves them out
    // Retention from the journal, matched on key and generation (§8.3 step
    // 5), re-clamped to the configured cap.
    const uint32_t now = Now();
    retain_now_s_ = now;
    for (const auto& kv : recovered_retains_) {
      auto it = index_.find(kv.first);
      if (!opt_.retain_enabled || it == index_.end() ||
          it->second.generation != kv.second.generation)
        continue;
      Entry& e = it->second;
      SetRetainTtlLocked(&e, std::min(kv.second.retain_ttl, opt_.retain_max_ttl_s));
      const uint64_t cap = uint64_t(now) + opt_.retain_max_ttl_s;
      const uint32_t until = static_cast<uint32_t>(
          std::min<uint64_t>(kv.second.retain_until, cap));
      if (until > now && protected_bytes_ + Footprint(e) <= RetainBudget()) {
        e.retain_until = until;
        e.retain_persisted_until = until;
        ProtectLocked(&e);
        wheel_[until / kWheelTickS].push_back({kv.first, e.generation});
        ++wheel_entries_;
        ++recovery_.retains_restored;
      }
    }
    for (auto& kv : index_) {
      used_bytes_ += Footprint(kv.second);
      tenant_bytes_[kv.first.tenant_hash] += kv.second.value_len;
    }
    recovery_.records_recovered = index_.size();
  }
  // A segment is free when nothing in it is live or shadowed; it gets a
  // fresh header before its first new record. Anything else holds records
  // of its current incarnation and is never appended to again (§8.3 step 9):
  // sealed already, or sealed at Activate() if it was walked.
  for (uint32_t i = 0; i < sb_.segment_count; ++i) {
    Segment& s = segments_[i];
    if (needs_reset_ || !s.header_valid || (s.live == 0 && s.shadows == 0)) {
      s.state = SegState::kFree;
      free_.push_back(i);
    } else if (walked[i]) {
      s.state = SegState::kWalked;
    } else {
      s.state = SegState::kSealed;
      fifo_.push_back(i);
    }
  }
  std::sort(fifo_.begin(), fifo_.end(), [&](uint32_t a, uint32_t b) {
    return segments_[a].last_lsn < segments_[b].last_lsn;
  });
  next_incarnation_ = sb_.incarnation_reserved;
  next_lsn_ = sb_.lsn_reserved;
  return true;
}

bool LogStore::ClaimIncarnationLocked(uint64_t* inc) {
  if (next_incarnation_ >= sb_.incarnation_reserved) {
    sb_.incarnation_reserved = next_incarnation_ + kIncarnationRange;
    if (!WriteSuperblock()) return false;
  }
  *inc = next_incarnation_++;
  return true;
}

// Only the thread that claimed the segment writes to it until it is
// published; its descriptors do not change while the store is open.
bool LogStore::WriteSegmentHeader(uint32_t index, uint64_t inc, bool empty) {
  const Segment& s = segments_[index];
  const int fd = IoFd(s);
  const lse::Block b = lse::EncodeSegmentHeader({sb_.store_uuid, index, inc});
  if (!PwriteBlock(io_.get(), fd, b.data(), kBlockBytes, 0, /*dsync=*/true))
    return false;
  // The new header is durable: the old incarnation's records are rejected
  // from now on, and the kills naming it are garbage (§4.5).
  if (empty) {
    lse::Trailer t;
    t.store_uuid = sb_.store_uuid;
    t.incarnation = inc;
    t.summary_offset = kBlockBytes;
    const lse::Block tb = lse::EncodeTrailer(t);
    if (!PwriteBlock(io_.get(), fd, tb.data(), kBlockBytes,
                     sb_.segment_bytes - kBlockBytes, true))
      return false;
  }
  return true;
}

// Every field a fresh incarnation resets, at once (§6.7.1).
void LogStore::PublishHeaderLocked(uint32_t index, uint64_t inc) {
  Segment& s = segments_[index];
  s.incarnation = inc;
  s.header_valid = true;
  s.append_off = kBlockBytes;
  s.records = 0;
  s.last_lsn = 0;
  s.summary.clear();
  s.copies.clear();
  s.unsynced = false;
  s.dirty = false;
  s.protected_bytes = 0;
  // Only now that the header is durable may compaction drop the kills that
  // name the old incarnation (§4.5).
  live_kills_.erase(index);
}

bool LogStore::FreshHeader(uint32_t index, bool empty) {
  uint64_t inc = 0;
  if (!ClaimIncarnationLocked(&inc) || !WriteSegmentHeader(index, inc, empty))
    return false;
  PublishHeaderLocked(index, inc);
  return true;
}

bool LogStore::FreshHeaderUnlocked(Lock& lk, uint32_t index, bool empty,
                                   const char* before_hook,
                                   const char* after_hook) {
  uint64_t inc = 0;
  if (!ClaimIncarnationLocked(&inc)) {
    FailStore("cannot write lse_super", errno);
    return false;
  }
  lk.unlock();
  Hook(before_hook);
  const bool ok = WriteSegmentHeader(index, inc, empty);
  const int err = errno;
  if (ok) Hook(after_hook);
  lk.lock();
  if (!ok) {
    FailStore("cannot write a segment header", err);
    return false;
  }
  PublishHeaderLocked(index, inc);
  return !failed_.load();
}

bool LogStore::ResetToEmpty() {
  sb_.reset_in_progress = 1;
  sb_.incarnation_reserved = next_incarnation_ + sb_.segment_count +
                             kIncarnationRange;
  if (!WriteSuperblock()) return false;
  Hook("reset.after_flag");
  for (uint32_t i = 0; i < sb_.segment_count; ++i)
    if (!FreshHeader(i, /*empty=*/true)) return false;
  Hook("reset.after_headers");
  const fs::path root(opt_.dir);
  const std::string fresh = (root / (std::string(kJournalName) + ".new")).string();
  int fd = io_->Open(fresh, O_RDWR | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  const bool synced = io_->Fdatasync(fd) == 0;
  io_->Close(fd);
  if (!synced || io_->Rename(fresh, (root / kJournalName).string()) != 0 ||
      io_->Fsync(dir_fd_) != 0)
    return false;
  Hook("reset.after_rename");
  io_->Close(journal_fd_);
  journal_fd_ = OpenJournalFile(io_.get(), (root / kJournalName).string(), O_RDWR);
  if (journal_fd_ < 0) return false;
  journal_stop_offset_ = 0;
  journal_next_seq_ = 1;
  journal_entries_ = 0;
  sb_.reset_in_progress = 0;
  if (!WriteSuperblock()) return false;
  index_.clear();
  shadows_.clear();
  tenant_bytes_.clear();
  recovered_kills_.clear();
  live_kills_.clear();
  retain_entries_ = 0;
  wheel_.clear();
  wheel_entries_ = 0;
  protected_bytes_ = protected_count_ = 0;
  used_bytes_ = 0;
  free_.clear();
  fifo_.clear();
  // Every segment is free again, a pre-opened one too. Runs before the
  // sealer starts (Activate) or with no pre-open possible, so nothing is
  // being pre-opened; the state is cleared so that it cannot name a freed
  // segment whatever the caller.
  preopened_ = UINT32_MAX;
  preopening_ = false;
  for (uint32_t i = 0; i < sb_.segment_count; ++i) {
    Segment& s = segments_[i];
    s.state = SegState::kFree;
    s.live = s.shadows = 0;
    s.protected_bytes = 0;
    free_.push_back(i);
  }
  if (opt_.eviction_ghost_capacity != 0) {
    eviction_ghost_ = std::make_unique<DiskEvictionGhost>(
        opt_.eviction_ghost_capacity, GhostNowSec());
  }
  ++stats_.journal_resets;
  DFKV_LOG_WARN("lse: " + opt_.dir + ": store reset to empty");
  return true;
}

// Capacity changes at activation (§7.6): the segment size stays, the count
// follows the configured capacity.
bool LogStore::ChangeCapacityLocked() {
  const uint64_t want64 = opt_.capacity_bytes / sb_.segment_bytes;
  if (want64 < kMinSegments || want64 > UINT32_MAX ||
      want64 == sb_.segment_count) {
    if (want64 != sb_.segment_count)
      DFKV_LOG_WARN("lse: " + opt_.dir + ": configured capacity " +
                    std::to_string(opt_.capacity_bytes) +
                    " is below 8 segments of the store's size; keeping " +
                    std::to_string(sb_.segment_count) + " segments");
    return true;
  }
  const uint32_t want = static_cast<uint32_t>(want64);
  const uint32_t have = sb_.segment_count;
  const std::string segdir = (fs::path(opt_.dir) / kSegmentsDir).string();
  if (want > have) {
    // Grow: new files (or an interrupted grow's leftovers, which get a fresh
    // header like any other), synced, then the superblock.
    segments_.resize(want);
    for (uint32_t i = have; i < want; ++i) {
      if (!OpenSegmentFile(i, /*create=*/true) || !FreshHeader(i, /*empty=*/true))
        return false;
      segments_[i].state = SegState::kFree;
    }
    if (!SyncDir(segdir) || io_->Fsync(dir_fd_) != 0) return false;
    Hook("grow.after_files");
    sb_.segment_count = want;
    if (!WriteSuperblock()) return false;
    for (uint32_t i = have; i < want; ++i) free_.push_back(i);
    stats_.segments_grown += want - have;
    DFKV_LOG_INFO("lse: " + opt_.dir + ": grown from " + std::to_string(have) +
                  " to " + std::to_string(want) + " segments");
    return true;
  }
  // Shrink: the highest-numbered segments' values are evicted (nothing is
  // admitted yet, so no PUT can store a key meanwhile), the superblock is
  // lowered, then the files go.
  for (auto it = index_.begin(); it != index_.end();) {
    if (it->second.loc.segment >= want) {
      const BlockKey key = it->first;
      ++it;
      if (opt_.on_evict) opt_.on_evict(key, index_[key].generation);
      EraseEntryLocked(key);
      ++stats_.records_evicted;
    } else {
      ++it;
    }
  }
  sb_.segment_count = want;
  if (!WriteSuperblock()) return false;
  Hook("shrink.after_super");
  for (auto it = shadows_.begin(); it != shadows_.end();) {
    if (it->second.loc.segment >= want) it = shadows_.erase(it);
    else ++it;
  }
  free_.erase(std::remove_if(free_.begin(), free_.end(),
                             [&](uint32_t i) { return i >= want; }),
              free_.end());
  fifo_.erase(std::remove_if(fifo_.begin(), fifo_.end(),
                             [&](uint32_t i) { return i >= want; }),
              fifo_.end());
  for (uint32_t i = want; i < have; ++i) {
    Segment& s = segments_[i];
    if (s.fd >= 0) io_->Close(s.fd);
    if (s.dio_fd >= 0) io_->Close(s.dio_fd);
    s.fd = s.dio_fd = -1;
    live_kills_.erase(i);
    if (io_->Unlink(SegmentPath(i)) != 0 && errno != ENOENT) return false;
  }
  segments_.resize(want);
  if (!SyncDir(segdir)) return false;
  stats_.segments_shrunk += have - want;
  DFKV_LOG_INFO("lse: " + opt_.dir + ": shrunk from " + std::to_string(have) +
                " to " + std::to_string(want) + " segments");
  return true;
}

// K open client segments (§4.7): segment_count / 32 in [1, 4], or the
// configured number.
uint32_t LogStore::OpenSegmentCount() const {
  if (opt_.open_segments != 0) return opt_.open_segments;
  return std::max<uint32_t>(
      1, std::min<uint32_t>(kMaxOpenSegments, uint32_t(segments_.size() / 32)));
}

bool LogStore::Activate() {
  if (!ok_ || failed_.load()) return false;
  if (activated_.load()) return true;
  Lock lk(mu_);
  uint64_t headers = 0;
  for (const auto& s : segments_)
    if (!s.header_valid) ++headers;
  if (needs_reset_) headers = sb_.segment_count;
  const uint64_t want = opt_.capacity_bytes / sb_.segment_bytes;
  if (want > sb_.segment_count && want <= UINT32_MAX) headers += want - sb_.segment_count;
  // One durable write first (design §8.3 step 7).
  sb_.clean = 0;
  sb_.incarnation_reserved = next_incarnation_ + headers + kIncarnationRange;
  sb_.lsn_reserved = next_lsn_ + kLsnRange;
  if (!WriteSuperblock()) {
    FailStore("cannot write lse_super", errno);
    return false;
  }
  Hook("activate.after_clean");
  if (needs_reset_) {
    if (!ResetToEmpty()) {
      FailStore("cannot reset the store", errno);
      return false;
    }
  } else if (io_->Ftruncate(journal_fd_,
                            static_cast<off_t>(journal_stop_offset_)) != 0 ||
             io_->Fdatasync(journal_fd_) != 0) {
    FailStore("cannot truncate the journal", errno);
    return false;
  }
  if (!ChangeCapacityLocked()) {
    FailStore("cannot change the store's capacity", errno);
    return false;
  }
  // Seal every walked segment as it is (step 9): never appended to again.
  for (uint32_t i = 0; i < segments_.size(); ++i) {
    if (segments_[i].state != SegState::kWalked) continue;
    segments_[i].state = SegState::kSealing;
    if (!SealSegment(lk, i)) return false;
  }
  std::sort(fifo_.begin(), fifo_.end(), [&](uint32_t a, uint32_t b) {
    return segments_[a].last_lsn < segments_[b].last_lsn;
  });
  Hook("activate.after_seal");
  // Fresh headers where they were invalid (step 10); the kills still naming
  // a current incarnation are what a compaction keeps.
  for (uint32_t i = 0; i < segments_.size(); ++i)
    if (!segments_[i].header_valid && !FreshHeader(i, /*empty=*/true)) {
      FailStore("cannot write a segment header", errno);
      return false;
    }
  for (const auto& k : recovered_kills_)
    if (k.segment_index < segments_.size() &&
        segments_[k.segment_index].incarnation == k.incarnation)
      live_kills_[k.segment_index].push_back(k);
  kills_.clear();
  recovered_kills_.clear();
  recovered_retains_.clear();
  journal_ = std::make_unique<Journal>(this, journal_fd_, journal_stop_offset_,
                                       journal_next_seq_, journal_entries_);
  journal_fd_ = -1;
  k_open_ = OpenSegmentCount();
  for (uint32_t n = 0; n < k_open_; ++n) {
    uint32_t next = 0;
    if (!TakeFreeSegment(lk, /*client=*/true, &next)) break;
    open_.push_back(next);
    segments_[next].state = SegState::kOpen;
  }
  if (failed_.load()) return false;
  sealer_ = std::thread([this] { SealerLoop(); });
  if (opt_.cleaner) cleaner_ = std::thread([this] { CleanerLoop(); });
  activated_.store(true);
  return true;
}

bool LogStore::Close() {
  if (closed_.exchange(true)) return true;
  if (!activated_.load()) return ok_;
  {
    Lock lk(mu_);
    stop_threads_ = true;
    state_cv_.notify_all();
  }
  if (cleaner_.joinable()) cleaner_.join();
  if (sealer_.joinable()) sealer_.join();
  Lock lk(mu_);
  // Operations already admitted finish; none is admitted any more.
  state_cv_.wait(lk, [&] {
    if (!flights_.empty() || !relocs_.empty()) return false;
    for (const auto& s : segments_)
      if (s.writers != 0) return false;
    return true;
  });
  // Seal what is still open or queued (§8.5).
  std::vector<uint32_t> to_seal(seal_queue_.begin(), seal_queue_.end());
  seal_queue_.clear();
  to_seal.insert(to_seal.end(), open_.begin(), open_.end());
  open_.clear();
  if (reloc_segment_ != UINT32_MAX) to_seal.push_back(reloc_segment_);
  reloc_segment_ = UINT32_MAX;
  bool ok = Healthy();
  for (uint32_t i : to_seal) {
    segments_[i].state = SegState::kSealing;
    if (ok && !SealSegment(lk, i)) ok = false;
  }
  // The pre-opened segment gets the empty trailer of its incarnation, so
  // that the next open does not walk it (§6.7.4); not on a failed store.
  if (preopened_ != UINT32_MAX) {
    Segment& s = segments_[preopened_];
    if (ok) {
      lse::Trailer t;
      t.store_uuid = sb_.store_uuid;
      t.incarnation = s.incarnation;
      t.summary_offset = kBlockBytes;
      const lse::Block tb = lse::EncodeTrailer(t);
      Hook("close.preopen_trailer");
      if (!PwriteBlock(io_.get(), IoFd(s), tb.data(),
                       kBlockBytes, sb_.segment_bytes - kBlockBytes, true))
        ok = false;
    }
    s.state = SegState::kFree;
    free_.push_back(preopened_);
    preopened_ = UINT32_MAX;
  }
  lk.unlock();
  Hook("close.after_seal");
  if (journal_) journal_->Stop();
  lk.lock();
  ok = ok && Healthy() && !(journal_ && journal_->Failed());
  // Only the segments this run wrote can hold unsynced records.
  for (auto& s : segments_)
    if (s.dirty && IoFd(s) >= 0 && io_->Fdatasync(IoFd(s)) != 0) ok = false;
  if (ok) {
    sb_.clean = 1;
    ok = WriteSuperblock();
  }
  return ok;
}

bool LogStore::Healthy() const { return ok_ && !failed_.load(); }

bool LogStore::Serving() const {
  return Healthy() && activated_.load() && !closed_.load();
}

void LogStore::FailStore(const char* what, int err) {
  if (!failed_.exchange(true))
    DFKV_LOG_ERROR("lse: " + opt_.dir + ": " + what + ": " +
                   std::strerror(err) + "; the store stops serving");
  state_cv_.notify_all();
}

uint64_t LogStore::MaxValueBytes() const {
  return sb_.segment_bytes > 4 * kBlockBytes
             ? sb_.segment_bytes - 4 * kBlockBytes
             : 0;
}

// ---- bookkeeping -------------------------------------------------------------
// `kill_ticket` != 0: the location's KILL is already enqueued at that ticket.
void LogStore::AddShadowLocked(const BlockKey& key, const Location& loc,
                               uint64_t generation, uint64_t kill_ticket) {
  shadows_.emplace(key, Shadow{loc, generation, kill_ticket != 0, kill_ticket});
  ++segments_[loc.segment].shadows;
}

void LogStore::EraseEntryLocked(const BlockKey& key) {
  auto it = index_.find(key);
  if (it == index_.end()) return;
  Entry e = it->second;
  UnprotectLocked(&e);
  // A relocation of this value in progress: its destination may come to hold
  // a copy, which is accounted for from now on (I5). Killing a location
  // before it is written is harmless.
  auto r = relocs_.find(key);
  if (r != relocs_.end() && r->second.generation == e.generation &&
      !r->second.dest_shadowed) {
    AddShadowLocked(key, r->second.dest, e.generation);
    r->second.dest_shadowed = true;
  }
  index_.erase(it);
  if (e.retain_ttl != 0) --retain_entries_;
  used_bytes_ -= Footprint(e);
  auto t = tenant_bytes_.find(key.tenant_hash);
  if (t != tenant_bytes_.end()) t->second -= e.value_len;
  --segments_[e.loc.segment].live;
  MaybeFreeLocked(e.loc.segment);
}

void LogStore::MaybeFreeLocked(uint32_t index) {
  if (index >= segments_.size()) return;
  Segment& s = segments_[index];
  if (s.state != SegState::kSealed || s.reclaiming || s.live != 0 ||
      s.shadows != 0 || s.pins != 0 || s.writers != 0)
    return;
  // Every record in it is killed: it can be reused as it is.
  RemoveFromFifoLocked(index);
  s.state = SegState::kFree;
  free_.push_back(index);
  state_cv_.notify_all();
}

void LogStore::RemoveFromFifoLocked(uint32_t index) {
  auto it = std::find(fifo_.begin(), fifo_.end(), index);
  if (it != fifo_.end()) fifo_.erase(it);
}

uint32_t LogStore::FreeCountLocked() const {
  return static_cast<uint32_t>(free_.size());
}

uint64_t LogStore::EnqueueKillLocked(const BlockKey& key, const Location& loc,
                                     uint64_t generation) {
  lse::JournalEntry e;
  e.type = lse::kJournalKill;
  e.segment_index = loc.segment;
  e.incarnation = loc.incarnation;
  e.offset_blocks = loc.offset_blocks;
  e.key = key;
  e.generation = generation;
  if (loc.segment < segments_.size() &&
      segments_[loc.segment].incarnation == loc.incarnation)
    live_kills_[loc.segment].push_back(e);
  return journal_->Enqueue(e);
}

size_t LogStore::LiveJournalCount() {
  std::lock_guard<std::mutex> lk(mu_);
  size_t n = retain_entries_;
  for (const auto& kv : live_kills_) n += kv.second.size();
  return n;
}

std::vector<lse::JournalEntry> LogStore::LiveJournalEntries() {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<lse::JournalEntry> out;
  for (const auto& kv : live_kills_)
    out.insert(out.end(), kv.second.begin(), kv.second.end());
  for (const auto& kv : index_) {
    const Entry& e = kv.second;
    if (e.retain_ttl == 0) continue;
    lse::JournalEntry r;
    r.type = lse::kJournalRetain;
    r.key = kv.first;
    r.generation = e.generation;
    r.retain_until = e.retain_persisted_until;
    r.retain_ttl = e.retain_ttl;
    out.push_back(r);
  }
  return out;
}

// ---- write path --------------------------------------------------------------
bool LogStore::NextLsnLocked(uint64_t* lsn) {
  if (failed_.load()) return false;
  // Extend the range on its last number. Only hand it out if the bump
  // succeeds, even though the number itself is below the old bound.
  const uint64_t bound = sb_.lsn_reserved;
  if (next_lsn_ + 1 >= bound) {
    sb_.lsn_reserved = next_lsn_ + 1 + kLsnRange;
    if (!WriteSuperblock()) {
      sb_.lsn_reserved = bound;
      FailStore("cannot write lse_super", errno);
      return false;
    }
  }
  *lsn = next_lsn_++;
  return true;
}

bool LogStore::TakeFreeSegment(Lock& lk, bool client, uint32_t* out) {
  const uint32_t reserve = client ? kCleanerReserve : 0;
  state_cv_.notify_all();  // the cleaner keeps the free count up
  if (FreeCountLocked() <= reserve) return false;
  const uint32_t next = free_.front();
  free_.erase(free_.begin());
  segments_[next].state = SegState::kOpening;
  if (!FreshHeaderUnlocked(lk, next, /*empty=*/false, "open.before_header",
                           "open.after_header"))
    return false;
  *out = next;
  return true;
}

// §6.7.4: one client segment with its header already durable, so that a
// PUT that fills its segment normally switches without any I/O. Prepared by
// the sealer, from the free list above the cleaner's reserve.
void LogStore::PreopenLocked(Lock& lk) {
  const uint32_t next = free_.front();
  free_.erase(free_.begin());
  segments_[next].state = SegState::kOpening;
  preopening_ = true;  // the cleaner counts it from now on
  const bool ok = FreshHeaderUnlocked(lk, next, /*empty=*/false,
                                      "preopen.before_header",
                                      "preopen.after_header");
  preopening_ = false;
  // A failed header write failed the store: the segment stays kOpening,
  // which is harmless, as nothing is admitted or written any more.
  if (!ok) {
    state_cv_.notify_all();  // a PUT waiting for this pre-open
    return;
  }
  segments_[next].state = SegState::kPreopened;
  preopened_ = next;
  ++open_changes_;
  state_cv_.notify_all();
}

bool LogStore::WaitForSwitchLocked(Lock& lk, const PutState* put) {
  enum class Wait { kReady, kRetry, kOpening, kPreopen, kSealer, kTurn };
  auto seen = open_changes_;
  auto next = [&] {
    if (failed_.load() || stop_threads_) return Wait::kRetry;
    if (put != nullptr) {
      if (put->flight->cancelled) return Wait::kRetry;
      // A newly published segment may satisfy several waiters even while
      // the sealer queue is full. Only switches compete for a turn.
      if (open_changes_ != seen) {
        seen = open_changes_;
        if (BestFitLocked(put->footprint) != UINT32_MAX) return Wait::kRetry;
      }
      // Clients need a slot for the replacement (§6.7.3) and prefer the
      // pre-open in progress (§6.7.4). The cleaner has a dedicated slot.
      if (open_.size() < k_open_ && open_.size() + client_openings_ >= k_open_)
        return Wait::kOpening;
      if (preopening_) return Wait::kPreopen;
    }
    if ((put == nullptr || open_.size() >= k_open_) &&
        seal_queue_.size() >= kSealerQueue)
      return Wait::kSealer;
    // The switch could proceed except for an earlier waiter.
    if (!switch_waiters_.empty() && switch_waiters_.front() != put)
      return Wait::kTurn;
    return Wait::kReady;
  };
  Wait reason = next();
  if (reason == Wait::kReady || reason == Wait::kRetry) return reason == Wait::kReady;

  // Leave the segment open while waiting: another PUT may still fit, and
  // no unqueued kSealing segments can accumulate outside the bound (§6.3).
  const auto me = switch_waiters_.insert(switch_waiters_.end(), put);
  do {
    // Count one interval per continuous wait reason. A wakeup that
    // changes nothing leaves the timer and the FIFO position intact.
    const Wait previous = reason;
    const auto t0 = std::chrono::steady_clock::now();
    state_cv_.wait(lk, [&] {
      reason = next();
      return reason != previous;
    });
    if (previous == Wait::kOpening) {
      ++stats_.segment_open_waits;
      stats_.segment_open_wait_us += MicrosSince(t0);
    } else if (previous == Wait::kPreopen) {
      ++stats_.preopen_waits;
      stats_.preopen_wait_us += MicrosSince(t0);
    } else if (previous == Wait::kSealer) {
      ++stats_.sealer_queue_waits;
      stats_.sealer_queue_wait_us += MicrosSince(t0);
    } else {
      ++stats_.switch_turn_waits;
      stats_.switch_turn_wait_us += MicrosSince(t0);
    }
  } while (reason != Wait::kReady && reason != Wait::kRetry);
  const bool head = me == switch_waiters_.begin();
  switch_waiters_.erase(me);
  // On kReady the caller still holds mu_ and notifies when it hands off
  // the segment or claims an opening. A retry may do neither.
  if (head && reason == Wait::kRetry) state_cv_.notify_all();
  return reason == Wait::kReady;
}

void LogStore::HandToSealerLocked(uint32_t segment) {
  segments_[segment].state = SegState::kSealing;
  seal_queue_.push_back(segment);
  state_cv_.notify_all();
}

bool LogStore::PlaceLocked(uint32_t segment, uint64_t footprint,
                           uint64_t* offset) {
  Segment& s = segments_[segment];
  if (s.append_off + footprint + SummaryRoom(s.records + 1) + kBlockBytes >
      sb_.segment_bytes)
    return false;
  *offset = s.append_off;
  s.append_off += footprint;
  ++s.records;
  ++s.pins;
  ++s.writers;
  s.dirty = true;
  return true;
}

// Best fit (§6.1): the open segment with the least room that still
// takes the record and one more summary entry.
uint32_t LogStore::BestFitLocked(uint64_t footprint) const {
  uint32_t best = UINT32_MAX;
  uint64_t best_room = UINT64_MAX;
  for (uint32_t i : open_) {
    const Segment& s = segments_[i];
    const uint64_t need = s.append_off + footprint + SummaryRoom(s.records + 1) +
                          kBlockBytes;
    if (need > sb_.segment_bytes) continue;
    const uint64_t room = sb_.segment_bytes - need;
    if (room < best_room) {
      best_room = room;
      best = i;
    }
  }
  return best;
}

bool LogStore::ReserveLocked(Lock& lk, PutState* ps) {
  auto interrupted = [&] {
    return failed_.load() || stop_threads_ || ps->flight->cancelled;
  };
  // Count attempts to obtain a segment, not waits. Always try placement
  // once more after a successful opening, even on the last attempt.
  int attempts = 0;
  while (!interrupted()) {
    const uint32_t best = BestFitLocked(ps->footprint);
    if (best != UINT32_MAX && PlaceLocked(best, ps->footprint, &ps->offset)) {
      ps->segment = best;
      return true;
    }
    if (attempts >= 64) return false;
    if (!cleaner_armed_) {  // clients need space from here on
      cleaner_armed_ = true;
      arm_grace_until_ = std::chrono::steady_clock::now() +
                         std::chrono::milliseconds(kArmGraceMs);
    }
    if (!WaitForSwitchLocked(lk, ps)) continue;
    ++attempts;
    if (open_.size() >= k_open_) {
      // None fits: the fullest goes to the sealer, a fresh one replaces it.
      auto fullest = std::max_element(
          open_.begin(), open_.end(), [&](uint32_t a, uint32_t b) {
            return segments_[a].append_off < segments_[b].append_off;
          });
      const uint32_t full = *fullest;
      open_.erase(fullest);
      HandToSealerLocked(full);
    }
    // Still holding mu_: claim the slot before another writer can take it.
    if (preopened_ != UINT32_MAX) {  // no I/O: its header is durable
      const uint32_t ready = preopened_;
      preopened_ = UINT32_MAX;
      segments_[ready].state = SegState::kOpen;
      open_.push_back(ready);
      ++stats_.preopened_taken;
      ++open_changes_;
      state_cv_.notify_all();  // the sealer prepares the next one
      continue;
    }
    // Take a slot: a free segment, or one reclaimed inline, with its header
    // written without the mutex. The slot is given back on every exit.
    ++client_openings_;
    uint32_t next = UINT32_MAX;
    bool got = TakeFreeSegment(lk, /*client=*/true, &next);
    if (!got && !interrupted()) {
      const auto inline_t0 = std::chrono::steady_clock::now();
      got = InlineReclaimLocked(lk, &next);
      if (got) stats_.inline_reclaim_us += MicrosSince(inline_t0);
    }
    --client_openings_;
    ++open_changes_;
    if (got) {
      segments_[next].state = SegState::kOpen;
      open_.push_back(next);
    }
    state_cv_.notify_all();
    if (got) continue;
    // Nothing to reclaim inline (every sealed segment holds a protected
    // value or is pinned): right after the cleaner was armed, wait for it
    // instead of answering kCacheFull at once.
    if (interrupted() || !opt_.cleaner ||
        std::chrono::steady_clock::now() >= arm_grace_until_)
      return false;
    const uint64_t seen = open_changes_;
    const auto grace_t0 = std::chrono::steady_clock::now();
    state_cv_.wait_until(lk, arm_grace_until_, [&] {
      return FreeCountLocked() > kCleanerReserve || open_changes_ != seen ||
             preopened_ != UINT32_MAX || interrupted();
    });
    ++stats_.cleaner_waits;
    stats_.cleaner_wait_us += MicrosSince(grace_t0);
  }
  return false;
}

bool LogStore::ReserveRelocationLocked(Lock& lk, uint64_t footprint,
                                       uint32_t* segment, uint64_t* offset) {
  for (int attempt = 0; attempt < 8 && !failed_.load() && !stop_threads_; ++attempt) {
    if (reloc_segment_ != UINT32_MAX) {
      if (PlaceLocked(reloc_segment_, footprint, offset)) {
        *segment = reloc_segment_;
        return true;
      }
      if (!WaitForSwitchLocked(lk, nullptr)) return false;
      const uint32_t full = reloc_segment_;
      reloc_segment_ = UINT32_MAX;
      HandToSealerLocked(full);
      continue;
    }
    uint32_t next = 0;
    if (!TakeFreeSegment(lk, /*client=*/false, &next)) return false;
    reloc_segment_ = next;
    segments_[next].state = SegState::kRelocation;
  }
  return false;
}

// The iovecs of one record at its reserved place: the header block, then
// (unless inline) the payload padded to 4 KiB, written from the caller's
// aligned buffer when direct I/O allows it. `pad`: buffered writes too carry
// the padding (a batch writes its records back to back in one call).
// False with errno ENOMEM when a buffer cannot be allocated; it writes
// nothing either way.
bool LogStore::AppendRecordIov(const lse::RecordHeader& h, const char* payload,
                               size_t len, char* direct_buf, size_t direct_cap,
                               bool direct, bool pad,
                               std::vector<struct iovec>* iov,
                               std::vector<AlignedPtr>* keep) {
  static const char kZeros[kBlockBytes] = {};
  const bool is_inline = (h.flags & lse::kRecordFlagInline) != 0;
  lse::Block header;
  if (!lse::EncodeRecordHeader(h, is_inline ? payload : nullptr, &header)) {
    errno = EINVAL;
    return false;
  }
  auto aligned = [&](size_t n) -> char* {
    AlignedPtr p = AllocAligned(n);
    if (p == nullptr) {
      errno = ENOMEM;
      return nullptr;
    }
    keep->push_back(std::move(p));
    return keep->back().get();
  };
  char* hb = aligned(kBlockBytes);
  if (hb == nullptr) return false;
  std::memcpy(hb, header.data(), kBlockBytes);
  iov->push_back({hb, kBlockBytes});
  if (is_inline) return true;
  const size_t padded = AlignUp(len);
  if (!direct) {
    iov->push_back({const_cast<char*>(payload), len});
    if (pad && padded != len)
      iov->push_back({const_cast<char*>(kZeros), padded - len});
  } else if (direct_buf != nullptr &&
             (reinterpret_cast<uintptr_t>(direct_buf) & (kBlockBytes - 1)) == 0 &&
             direct_cap >= padded) {
    std::memset(direct_buf + len, 0, padded - len);
    iov->push_back({direct_buf, padded});
  } else {
    char* bounce = aligned(padded);
    if (bounce == nullptr) return false;
    std::memcpy(bounce, payload, len);
    std::memset(bounce + len, 0, padded - len);
    iov->push_back({bounce, padded});
  }
  return true;
}

LogStore::AlignedPtr LogStore::AllocAligned(size_t n) const {
  void* p = nullptr;
  if ((opt_.fail_alloc && opt_.fail_alloc(n)) ||
      ::posix_memalign(&p, kBlockBytes, n) != 0)
    return AlignedPtr(nullptr, &std::free);
  return AlignedPtr(static_cast<char*>(p), &std::free);
}

LogStore::WriteResult LogStore::WriteRecord(uint32_t segment, uint64_t offset,
                                            const lse::RecordHeader& h,
                                            const char* payload, size_t len,
                                            char* direct_buf,
                                            size_t direct_cap) {
  const Segment& s = segments_[segment];
  const bool direct = s.dio_fd >= 0;
  std::vector<struct iovec> iov;
  std::vector<AlignedPtr> keep;
  if (!AppendRecordIov(h, payload, len, direct_buf, direct_cap, direct,
                       /*pad=*/false, &iov, &keep))
    return errno == ENOMEM ? WriteResult::kNoMemory : WriteResult::kFailed;
  return PwriteAll(io_.get(), direct ? s.dio_fd : s.fd, iov.data(),
                   static_cast<int>(iov.size()), offset, /*dsync=*/false)
             ? WriteResult::kWritten
             : WriteResult::kFailed;
}

void LogStore::RecordWrittenLocked(uint32_t segment, const BlockKey& key,
                                   const lse::RecordHeader& h, uint64_t offset) {
  Segment& s = segments_[segment];
  lse::SummaryEntry e;
  e.key = key;
  e.value_len = h.value_len;
  e.generation = h.generation;
  e.write_lsn = h.write_lsn;
  e.offset_blocks = static_cast<uint32_t>(offset / kBlockBytes);
  e.payload_crc = h.payload_crc;
  e.flags = h.flags;
  e.header_len = h.header_len;
  s.summary.push_back(e);
  s.last_lsn = std::max(s.last_lsn, h.write_lsn);
}

// The first half of a PUT, under the mutex (§6.1): keep-first and flights,
// then space. True when space is reserved and the caller writes the record;
// otherwise *st is the answer. `only_segment`: place the record in that open
// segment, right after what was placed last, or not at all (*no_room); a key
// with a PUT in flight is then left to the single-item path (*defer).
bool LogStore::BeginPutLocked(Lock& lk, const BlockKey& key, size_t len,
                              PutState* ps, Status* st, uint32_t only_segment,
                              bool* defer, bool* no_room,
                              uint64_t* out_generation) {
  if (out_generation != nullptr) *out_generation = 0;
  if (only_segment == UINT32_MAX) {
    for (;;) {
      const auto existing = index_.find(key);
      if (existing != index_.end()) {  // keep-first
        if (out_generation != nullptr)
          *out_generation = existing->second.generation;
        *st = Status::kOk;
        return false;
      }
      auto f = flights_.find(key);
      if (f == flights_.end()) break;
      std::shared_ptr<Flight> flight = f->second;
      if (!flight->cancelled) {  // join the PUT in flight
        flight->cv.wait(lk, [&] { return flight->done; });
        if (out_generation != nullptr && flight->result == Status::kOk &&
            !flight->cancelled) {
          *out_generation = flight->generation;
        }
        *st = flight->result;
        return false;
      }
      // A REMOVE took the key while that PUT was written: this PUT, which
      // arrived after the REMOVE, must not share its result. Wait, then
      // judge again.
      flight->cv.wait(lk, [&] { return flight->done; });
    }
  } else {
    const auto existing = index_.find(key);
    if (existing != index_.end()) {
      if (out_generation != nullptr)
        *out_generation = existing->second.generation;
      *st = Status::kOk;
      return false;
    }
    if (flights_.count(key) != 0) {
      *defer = true;
      return false;
    }
  }
  ps->key = key;
  ps->len = len;
  ps->h = lse::RecordHeader{};
  ps->h.flags = lse::RecordFitsInline(len) ? lse::kRecordFlagInline : 0;
  ps->h.value_len = len;
  ps->footprint = lse::RecordFootprint(ps->h);
  if (only_segment != UINT32_MAX) {
    if (!PlaceLocked(only_segment, ps->footprint, &ps->offset)) {
      *no_room = true;
      return false;
    }
    ps->segment = only_segment;
  }
  // The flight is registered before a reservation that may wait (for the
  // sealer, or an inline reclaim): joiners and REMOVEs see it meanwhile.
  ps->flight = std::make_shared<Flight>();
  flights_[key] = ps->flight;
  if (only_segment == UINT32_MAX && !ReserveLocked(lk, ps)) {
    if (!Serving()) {
      *st = FinishFlightLocked(ps, Status::kIOError);
    } else if (ps->flight->cancelled) {
      // A REMOVE cancelled the PUT before it reserved any space. The PUT
      // began first, so it and its joiners still receive kOk.
      *st = FinishFlightLocked(ps, Status::kOk);
    } else {
      ++stats_.cache_full;
      *st = FinishFlightLocked(ps, Status::kCacheFull);
    }
    return false;
  }
  if (opt_.on_reserve) opt_.on_reserve(key);
  Segment& seg = segments_[ps->segment];
  uint64_t generation = 0;
  if (!NextLsnLocked(&generation)) {
    *st = AbortPutLocked(ps, Status::kIOError);
    return false;
  }
  ps->flight->loc = {ps->segment, seg.incarnation,
                     static_cast<uint32_t>(ps->offset / kBlockBytes)};
  ps->flight->has_loc = true;
  ps->flight->generation = generation;
  ps->h.store_uuid = sb_.store_uuid;
  ps->h.incarnation = ps->flight->loc.incarnation;
  ps->h.key = key;
  ps->h.generation = generation;
  ps->h.write_lsn = generation;
  window_client_bytes_ += ps->footprint;
  if (window_client_bytes_ > opt_.capacity_bytes) {  // a sliding window
    window_client_bytes_ /= 2;
    window_relocated_bytes_ /= 2;
  }
  return true;
}

// No record was written. Leave the reserved space as a hole (§8.2, C3).
Status LogStore::AbortPutLocked(PutState* ps, Status result) {
  --segments_[ps->segment].pins;
  --segments_[ps->segment].writers;
  MaybeFreeLocked(ps->segment);
  return FinishFlightLocked(ps, result);
}

Status LogStore::FinishFlightLocked(PutState* ps, Status result) {
  ps->flight->result = result;
  ps->flight->done = true;
  auto it = flights_.find(ps->key);
  if (it != flights_.end() && it->second == ps->flight) flights_.erase(it);
  ps->flight->cv.notify_all();
  state_cv_.notify_all();
  return result;
}

// The second half, under the mutex again once the record is written.
Status LogStore::FinishPutLocked(Lock& lk, PutState* ps, WriteResult outcome,
                                 int err, uint64_t* out_generation) {
  if (out_generation != nullptr) *out_generation = 0;
  const BlockKey& key = ps->key;
  const uint32_t segment = ps->segment;
  const bool written = outcome == WriteResult::kWritten;
  --segments_[segment].pins;
  --segments_[segment].writers;
  // Marked for the periodic sync only now that the write is complete: a
  // sync pass between the reservation and the write must not clear it.
  if (written) segments_[segment].unsynced = true;
  state_cv_.notify_all();
  Status result = Status::kOk;
  if (outcome == WriteResult::kNoMemory) {
    // Nothing reached the disk: the reserved space stays a hole, which the
    // summary leaves out and a walk passes over, as a cancelled PUT's does.
    // A REMOVE's kill of the hole is harmless. Only this PUT fails, as one
    // the store had no room for: kIOError would make clients avoid the node,
    // and the RAM tier retries kCacheFull flushes.
    ++stats_.alloc_failures;
    result = Status::kCacheFull;
  } else if (!written) {
    FailStore("cannot write a record", err);
    result = Status::kIOError;
  } else {
    RecordWrittenLocked(segment, key, ps->h, ps->offset);
  }
  if (written && !ps->flight->cancelled) {
    // Older values of the key that a crash could bring back are killed
    // durably before this one is acknowledged (design §6.1, I3).
    auto range = shadows_.equal_range(key);
    if (range.first != range.second) {
      uint64_t ticket = 0;
      for (auto it = range.first; it != range.second; ++it) {
        if (!it->second.kill_pending) {
          it->second.ticket =
              EnqueueKillLocked(key, it->second.loc, it->second.generation);
          it->second.kill_pending = true;
        }
        ticket = std::max(ticket, it->second.ticket);
      }
      lk.unlock();
      Hook("put.after_shadow_enqueue");
      const bool durable = journal_->WaitDurable(ticket);
      lk.lock();
      if (!durable) {
        FailStore("cannot write the journal", EIO);
        result = Status::kIOError;
      } else {
        auto again = shadows_.equal_range(key);
        std::vector<uint32_t> segs;
        for (auto it = again.first; it != again.second;) {
          if (it->second.kill_pending && it->second.ticket <= ticket) {
            segs.push_back(it->second.loc.segment);
            --segments_[it->second.loc.segment].shadows;
            it = shadows_.erase(it);
          } else {
            ++it;
          }
        }
        for (uint32_t s : segs) MaybeFreeLocked(s);
      }
    }
    if (result == Status::kOk && !ps->flight->cancelled) {
      Entry e;
      e.loc = ps->flight->loc;
      e.value_len = ps->len;
      e.generation = ps->h.generation;
      e.payload_crc = ps->h.payload_crc;
      e.inline_at =
          (ps->h.flags & lse::kRecordFlagInline) ? ps->h.header_len : uint16_t(0);
      e.write_lsn = ps->h.generation;
      e.admitted_this_run = true;
      index_[key] = e;
      ++segments_[segment].live;
      used_bytes_ += ps->footprint;
      tenant_bytes_[key.tenant_hash] += ps->len;
      if (out_generation != nullptr) *out_generation = ps->h.generation;
      if (opt_.on_commit) opt_.on_commit(key, ps->h.generation);
    }
  }
  // A PUT that a REMOVE cancelled while it was written is answered kOk (it
  // started before the REMOVE) and not published.
  MaybeFreeLocked(segment);
  return FinishFlightLocked(ps, result);
}

template <typename WriteFn>
Status LogStore::Put(const BlockKey& key, size_t len, const WriteFn& write,
                     uint64_t* out_generation) {
  if (out_generation != nullptr) *out_generation = 0;
  if (!Serving()) return Status::kIOError;
  if (len == 0 || len > MaxValueBytes()) return Status::kInvalid;
  Lock lk(mu_);
  PutState ps;
  Status st = Status::kOk;
  if (!BeginPutLocked(lk, key, len, &ps, &st, UINT32_MAX, nullptr, nullptr,
                      out_generation))
    return st;
  lk.unlock();
  Hook("put.after_reserve");
  const WriteResult written = write(&ps.h, ps.segment, ps.offset);
  const int err = errno;
  Hook("put.after_write");
  lk.lock();
  return FinishPutLocked(lk, &ps, written, err, out_generation);
}

Status LogStore::Cache(const BlockKey& key, const void* data, size_t len) {
  if (data == nullptr) return Status::kInvalid;
  return Put(key, len, [&](lse::RecordHeader* h, uint32_t segment,
                           uint64_t offset) {
    h->payload_crc = Crc32c(data, len);
    return WriteRecord(segment, offset, *h, static_cast<const char*>(data),
                       len, nullptr, 0);
  });
}

Status LogStore::CacheDirect(const BlockKey& key, char* data, size_t len,
                             size_t cap) {
  if (data == nullptr) return Status::kInvalid;
  return Put(key, len, [&](lse::RecordHeader* h, uint32_t segment,
                           uint64_t offset) {
    h->payload_crc = Crc32c(data, len);
    return WriteRecord(segment, offset, *h, data, len, data, cap);
  });
}

// §6.4: the fresh items go to one open segment back to back and are written
// with one call, then committed one by one; keep-first, flights, kInvalid
// and kCacheFull are those of CacheDirect. An item whose key is in flight,
// or repeats an earlier item's key, takes the single-item path afterwards.
std::vector<Status> LogStore::CacheDirectBatch(
    const std::vector<CacheBatchItem>& items) {
  constexpr size_t kBatchRecords = 256;  // iovecs stay far below IOV_MAX
  std::vector<Status> out(items.size(), Status::kOk);
  if (!Serving()) {
    for (const auto& it : items)
      if (it.out_generation != nullptr) *it.out_generation = 0;
    std::fill(out.begin(), out.end(), Status::kIOError);
    return out;
  }
  std::vector<bool> settled(items.size(), false);
  std::vector<size_t> single;
  std::unordered_set<BlockKey, KeyHash> seen;
  for (size_t i = 0; i < items.size(); ++i) {
    const auto& it = items[i];
    if (it.out_generation != nullptr) *it.out_generation = 0;
    if (it.data == nullptr || it.len == 0 || it.len > MaxValueBytes()) {
      out[i] = Status::kInvalid;
      settled[i] = true;
    } else if (!seen.insert(it.key).second) {
      single.push_back(i);
      settled[i] = true;
    }
  }
  Lock lk(mu_);
  size_t next = 0;
  for (;;) {
    while (next < items.size() && settled[next]) ++next;
    if (next >= items.size() || failed_.load()) break;
    std::vector<std::pair<size_t, PutState>> chunk;
    {
      PutState ps;
      Status st = Status::kOk;
      settled[next] = true;
      const auto& it = items[next];
      if (!BeginPutLocked(lk, it.key, it.len, &ps, &st, UINT32_MAX, nullptr,
                          nullptr, it.out_generation)) {
        out[next] = st;
        continue;
      }
      chunk.emplace_back(next, std::move(ps));
    }
    const uint32_t segment = chunk.front().second.segment;
    for (size_t j = next + 1; j < items.size() && chunk.size() < kBatchRecords;
         ++j) {
      if (settled[j]) continue;
      PutState ps;
      Status st = Status::kOk;
      bool defer = false, no_room = false;
      const auto& it = items[j];
      if (!BeginPutLocked(lk, it.key, it.len, &ps, &st, segment, &defer,
                          &no_room, it.out_generation)) {
        if (no_room) break;  // the rest go to the next chunk
        settled[j] = true;
        if (defer) single.push_back(j);
        else out[j] = st;
        if (failed_.load()) break;
        continue;
      }
      settled[j] = true;
      chunk.emplace_back(j, std::move(ps));
    }
    if (failed_.load()) {
      // A failed LSN reservation leaves a hole. Never append past it in
      // the contiguous write, or submit the pending prefix after failure.
      for (auto& c : chunk)
        out[c.first] = AbortPutLocked(&c.second, Status::kIOError);
      break;
    }
    const Segment& seg = segments_[segment];
    const bool direct = seg.dio_fd >= 0;
    const int fd = direct ? seg.dio_fd : seg.fd;
    lk.unlock();
    std::vector<struct iovec> iov;
    std::vector<AlignedPtr> keep;
    // A buffer that cannot be allocated fails the chunk before anything is
    // written: its PUTs fail, the store serves on.
    WriteResult written = WriteResult::kWritten;
    for (auto& c : chunk) {
      const auto& it = items[c.first];
      c.second.h.payload_crc = Crc32c(it.data, it.len);
      if (written == WriteResult::kWritten &&
          !AppendRecordIov(c.second.h, it.data, it.len, it.data, it.cap, direct,
                           /*pad=*/true, &iov, &keep))
        written = errno == ENOMEM ? WriteResult::kNoMemory : WriteResult::kFailed;
    }
    Hook("batch.before_write");
    // Placed back to back by PlaceLocked: one write covers them all.
    if (written == WriteResult::kWritten &&
        !PwriteAll(io_.get(), fd, iov.data(), static_cast<int>(iov.size()),
                   chunk.front().second.offset, false))
      written = WriteResult::kFailed;
    const int err = errno;
    Hook("batch.after_write");
    lk.lock();
    for (auto& c : chunk)
      out[c.first] = FinishPutLocked(lk, &c.second, written, err,
                                     items[c.first].out_generation);
  }
  for (size_t i = 0; i < items.size(); ++i)
    if (!settled[i]) out[i] = Status::kIOError;  // the store failed meanwhile
  lk.unlock();
  for (size_t i : single) {
    const auto& it = items[i];
    out[i] = Put(
        it.key, it.len,
        [&](lse::RecordHeader* h, uint32_t segment, uint64_t offset) {
          h->payload_crc = Crc32c(it.data, it.len);
          return WriteRecord(segment, offset, *h, it.data, it.len, it.data,
                             it.cap);
        },
        it.out_generation);
  }
  return out;
}

// ---- sealing (§6.3) ----------------------------------------------------------
// With `lk` held; released for the I/O. The segment is in kSealing.
bool LogStore::SealSegment(Lock& lk, uint32_t index) {
  Segment& s = segments_[index];
  state_cv_.wait(lk, [&] { return s.writers == 0 || failed_.load(); });
  if (failed_.load()) return false;
  const uint64_t summary_off = s.append_off;
  // A walked segment's summary always fits (its room was reserved with its
  // records); if it did not, it stays without a trailer and is walked again.
  // So does a segment whose summary finds no memory: its records are as
  // durable, only the next open walks it.
  const bool fits =
      summary_off + SummaryRoom(s.summary.size()) + kBlockBytes <= sb_.segment_bytes;
  bool no_memory = false;
  // Copied under the lock, sorted outside it: a segment of small records
  // holds a few hundred thousand entries, and every disk operation waits on
  // `mu_`.
  std::vector<lse::SummaryEntry> entries;
  if (fits) {
    try {
      entries = s.summary;
    } catch (const std::bad_alloc&) {
      no_memory = true;
    }
  }
  const int fd = IoFd(s);
  lse::Trailer t;
  t.store_uuid = sb_.store_uuid;
  t.incarnation = s.incarnation;
  t.record_count = static_cast<uint32_t>(entries.size());
  t.summary_offset = summary_off;
  t.summary_length = entries.size() * lse::kSummaryEntryBytes;
  t.last_write_lsn = s.last_lsn;
  lk.unlock();
  bool ok = io_->Fdatasync(fd) == 0;  // step 1: every record durable
  if (ok && fits && !no_memory) {
    std::sort(entries.begin(), entries.end(),
              [](const lse::SummaryEntry& a, const lse::SummaryEntry& b) {
                return a.offset_blocks < b.offset_blocks;
              });
    std::vector<uint8_t> bytes;
    AlignedPtr buf(nullptr, &std::free);
    try {
      bytes = lse::EncodeSummary(entries);
    } catch (const std::bad_alloc&) {
      no_memory = true;
    }
    if (!no_memory && !bytes.empty()) {
      buf = AllocAligned(AlignUp(bytes.size()));
      no_memory = buf == nullptr;
    }
    AlignedPtr trailer_buf(nullptr, &std::free);
    if (!no_memory) {
      trailer_buf = AllocAligned(kBlockBytes);
      no_memory = trailer_buf == nullptr;
    }
    // Nothing is written without the summary's and the trailer's buffers.
    if (!no_memory) {
      t.summary_crc = Crc32c(bytes.data(), bytes.size());
      if (!bytes.empty())
        ok = PwriteCopy(io_.get(), fd, buf.get(), bytes.data(), bytes.size(),
                        summary_off, false) &&
             io_->Fdatasync(fd) == 0;  // step 2
      Hook("seal.after_summary");
      const lse::Block tb = lse::EncodeTrailer(t);
      ok = ok && PwriteCopy(io_.get(), fd, trailer_buf.get(), tb.data(),
                            kBlockBytes, sb_.segment_bytes - kBlockBytes,
                            true);  // step 3
      Hook("seal.after_trailer");
    }
  }
  const int err = errno;
  lk.lock();
  if (!ok) {
    FailStore("cannot seal a segment", err);
    return false;
  }
  if (no_memory) ++stats_.alloc_failures;
  s.state = SegState::kSealed;
  fifo_.push_back(index);
  ++stats_.segments_sealed;
  MaybeFreeLocked(index);
  state_cv_.notify_all();
  return true;
}

void LogStore::SealerLoop() {
  Lock lk(mu_);
  auto next_sync = std::chrono::steady_clock::now() +
                   std::chrono::milliseconds(opt_.sync_ms);
  while (!failed_.load()) {
    if (!seal_queue_.empty()) {
      const uint32_t index = seal_queue_.front();
      if (!SealSegment(lk, index)) break;
      seal_queue_.pop_front();  // only now: the queue bounds the unsealed
      state_cv_.notify_all();
      continue;
    }
    if (stop_threads_) break;
    if (opt_.preopen && preopened_ == UINT32_MAX &&
        FreeCountLocked() > kCleanerReserve) {
      PreopenLocked(lk);
      continue;
    }
    if (std::chrono::steady_clock::now() >= next_sync) {
      // Bounds what a power loss can take of acknowledged writes (§6.5):
      // every segment written since the previous pass, the one just left
      // behind as well. A failed fdatasync fails the store (C19): Linux
      // reports the error once, so a later sync could succeed with the
      // writes lost.
      std::vector<int> fds;
      for (auto& seg : segments_)
        if (seg.unsynced && IoFd(seg) >= 0) {
          seg.unsynced = false;
          fds.push_back(IoFd(seg));
        }
      lk.unlock();
      int err = 0;
      for (int fd : fds)
        if (io_->Fdatasync(fd) != 0) err = errno ? errno : EIO;
      lk.lock();
      if (err != 0) {
        FailStore("cannot sync a segment", err);
        break;
      }
      next_sync = std::chrono::steady_clock::now() +
                  std::chrono::milliseconds(opt_.sync_ms);
      continue;
    }
    state_cv_.wait_until(lk, next_sync);
  }
}

// ---- cleaning (§7) -----------------------------------------------------------
bool LogStore::RelocationBudgetLocked(uint64_t bytes) const {
  // One segment of allowance, so that a quiet store still keeps what is read.
  const uint64_t allowed =
      (window_client_bytes_ + sb_.segment_bytes) / 100 * opt_.relocate_pct;
  return window_relocated_bytes_ + bytes <= allowed;
}

void LogStore::EvictLocked(const BlockKey& key, bool protected_eviction,
                           bool corrupt_drop, bool inline_reclaim) {
  auto it = index_.find(key);
  if (it == index_.end()) return;
  const Entry e = it->second;
  if (opt_.on_evict) opt_.on_evict(key, e.generation);
  // Still recoverable until its segment is reused: a shadow (§7.5).
  AddShadowLocked(key, e.loc, e.generation);
  EraseEntryLocked(key);
  ++stats_.records_evicted;
  stats_.evicted_bytes += e.value_len;
  if (protected_eviction) ++stats_.protected_evictions;
  if (!corrupt_drop) {
    if (e.admitted_this_run && !e.ever_read) ++stats_.evicted_unread;
    if (inline_reclaim) ++stats_.inline_evicted_records;
    RecordEvictionGhostLocked(key);
  }
}

void LogStore::CountSkip(uint64_t incarnation, uint64_t* counted,
                         uint64_t* counter) {
  if (*counted == incarnation) return;
  *counted = incarnation;
  ++*counter;
}

void LogStore::FinishReclaimLocked(uint32_t victim, uint64_t old_incarnation) {
  Segment& s = segments_[victim];
  for (auto it = shadows_.begin(); it != shadows_.end();) {
    if (it->second.loc.segment == victim &&
        it->second.loc.incarnation == old_incarnation) {
      --s.shadows;
      it = shadows_.erase(it);
    } else {
      ++it;
    }
  }
  s.reclaiming = false;
  RemoveFromFifoLocked(victim);
}

bool LogStore::RelocateOne(Lock& lk, const BlockKey& key, const Entry& e,
                           bool* no_memory) {
  *no_memory = false;
  const uint64_t fp = Footprint(e);
  uint32_t dseg = 0;
  uint64_t doff = 0;
  if (!ReserveRelocationLocked(lk, fp, &dseg, &doff)) return false;
  auto it = index_.find(key);
  if (it == index_.end() || !(it->second.loc == e.loc) ||
      it->second.generation != e.generation) {
    // Gone while space was found: the reserved space stays a hole.
    --segments_[dseg].pins;
    --segments_[dseg].writers;
    state_cv_.notify_all();
    return true;
  }
  uint64_t lsn = 0;
  if (!NextLsnLocked(&lsn)) {
    --segments_[dseg].pins;
    --segments_[dseg].writers;
    state_cv_.notify_all();
    return false;
  }
  const Location dest{dseg, segments_[dseg].incarnation,
                      static_cast<uint32_t>(doff / kBlockBytes)};
  relocs_[key] = Reloc{e.loc, dest, e.generation, false};
  Segment& src = segments_[e.loc.segment];
  ++src.pins;
  const int src_fd = IoFd(src);
  const uint64_t src_off = uint64_t(e.loc.offset_blocks) * kBlockBytes;
  const uint64_t src_inc = e.loc.incarnation;
  lk.unlock();

  // Read and verify the record, then append it with its generation, a new
  // write_lsn and the relocated flag (§7.4).
  bool read_ok = false;
  bool io_error = false;
  lse::RecordHeader h;
  AlignedPtr data(nullptr, &std::free);
  {
    AlignedPtr hb = AllocAligned(kBlockBytes);
    lse::RecordHeader src_h;
    if (hb == nullptr) {
      *no_memory = true;
    } else if (!PreadAll(io_.get(), src_fd, hb.get(), kBlockBytes, src_off)) {
      io_error = true;
    } else if (lse::DecodeRecordHeader(reinterpret_cast<const uint8_t*>(hb.get()),
                                       sb_.store_uuid, src_inc,
                                       sb_.segment_bytes,
                                       &src_h) == lse::DecodeError::kOk &&
               src_h.key == key && src_h.generation == e.generation &&
               src_h.value_len == e.value_len) {
      data = AllocAligned(AlignUp(e.value_len) + kBlockBytes);
      if (data == nullptr) {
        *no_memory = true;
      } else if (src_h.flags & lse::kRecordFlagInline) {
        std::memcpy(data.get(), hb.get() + src_h.header_len, e.value_len);
      } else if (!PreadAll(io_.get(), src_fd, data.get(), AlignUp(e.value_len),
                           src_off + kBlockBytes)) {
        io_error = true;
      }
      read_ok = data != nullptr && !io_error &&
                Crc32c(data.get(), e.value_len) == e.payload_crc;
    }
  }
  bool written = false;
  if (read_ok) {
    h.flags = static_cast<uint8_t>(
        (lse::RecordFitsInline(e.value_len) ? lse::kRecordFlagInline : 0) |
        lse::kRecordFlagRelocated);
    h.store_uuid = sb_.store_uuid;
    h.incarnation = dest.incarnation;
    h.key = key;
    h.value_len = e.value_len;
    h.generation = e.generation;
    h.write_lsn = lsn;
    h.payload_crc = e.payload_crc;
    const WriteResult w = WriteRecord(dseg, doff, h, data.get(), e.value_len,
                                      data.get(),
                                      AlignUp(e.value_len) + kBlockBytes);
    written = w == WriteResult::kWritten;
    io_error = w == WriteResult::kFailed;
    *no_memory = w == WriteResult::kNoMemory;
  }
  const int err = errno;
  Hook("relocate.after_copy");
  lk.lock();
  --src.pins;
  --segments_[dseg].pins;
  --segments_[dseg].writers;
  if (written) segments_[dseg].unsynced = true;
  state_cv_.notify_all();
  const Reloc r = relocs_[key];
  relocs_.erase(key);
  if (io_error) {
    FailStore("cannot relocate a record", err ? err : EIO);
    return false;
  }
  if (*no_memory) {
    // Nothing was written: the reserved space stays a hole, as when the key
    // is gone meanwhile, and the record stays in its source.
    ++stats_.alloc_failures;
    return false;
  }
  if (!read_ok) {
    // A relocation read that fails its check evicts the record, whose
    // location stays a shadow (§7.3).
    auto cur = index_.find(key);
    if (cur != index_.end() && cur->second.loc == e.loc) {
      ++stats_.read_crc_failures;
      DFKV_LOG_WARN("lse: " + opt_.dir + ": relocation read of segment " +
                    std::to_string(e.loc.segment) + " block " +
                    std::to_string(e.loc.offset_blocks) +
                    " failed its check; evicted");
      EvictLocked(key, false, /*corrupt_drop=*/true);
    }
    return true;
  }
  RecordWrittenLocked(dseg, key, h, doff);
  auto cur = index_.find(key);
  if (cur != index_.end() && cur->second.generation == r.generation &&
      cur->second.loc == r.source) {
    // Switched: the source becomes a shadow until the victim is reused.
    Entry& ent = cur->second;
    const uint64_t old_fp = Footprint(ent);
    if (ent.retain_until != 0) segments_[r.source.segment].protected_bytes -= old_fp;
    --segments_[r.source.segment].live;
    AddShadowLocked(key, r.source, r.generation);
    ent.loc = dest;
    ent.write_lsn = lsn;
    ent.inline_at = (h.flags & lse::kRecordFlagInline) ? h.header_len : uint16_t(0);
    ent.relocated_unread = true;
    const uint64_t new_fp = Footprint(ent);
    used_bytes_ = used_bytes_ - old_fp + new_fp;
    if (ent.retain_until != 0) {
      protected_bytes_ = protected_bytes_ - old_fp + new_fp;
      segments_[dseg].protected_bytes += new_fp;
    }
    ++segments_[dseg].live;
    ++stats_.records_relocated;
    stats_.relocated_bytes += new_fp;
    window_relocated_bytes_ += new_fp;
    auto& copies = segments_[r.source.segment].copies;
    if (std::find(copies.begin(), copies.end(), dseg) == copies.end())
      copies.push_back(dseg);
  } else if (!r.dest_shadowed) {
    // The copy turned out dead: it is a shadow of the key (§7.4).
    AddShadowLocked(key, dest, r.generation);
  }
  return true;
}

// C20: the copies taken from `victim`, by this attempt or by earlier ones
// that gave up on its pins, are durable before its new header gives up its
// records. Nothing adds to the list meanwhile: only a reclaim of the victim,
// which holds `reclaiming`, relocates out of it.
bool LogStore::SyncCopiesLocked(Lock& lk, uint32_t victim) {
  std::vector<int> fds;
  for (uint32_t d : segments_[victim].copies)
    if (IoFd(segments_[d]) >= 0) fds.push_back(IoFd(segments_[d]));
  if (fds.empty()) return true;
  lk.unlock();
  int err = 0;
  for (int fd : fds)
    if (io_->Fdatasync(fd) != 0) err = errno ? errno : EIO;
  lk.lock();
  if (err != 0) {
    FailStore("cannot sync the relocation segment", err);
    return false;
  }
  segments_[victim].copies.clear();
  return true;
}

bool LogStore::ReclaimVictim(Lock& lk, uint32_t victim) {
  Segment& s = segments_[victim];
  s.reclaiming = true;
  // Step 1: no pins (bounded wait), before anything is given up: a victim
  // that cannot be reused keeps its values. Reads that start meanwhile are
  // waited for again below.
  auto unpinned = [&] {
    if (state_cv_.wait_for(lk, std::chrono::milliseconds(opt_.pin_wait_ms),
                           [&] { return s.pins == 0 || failed_.load(); }) &&
        !failed_.load())
      return true;
    CountSkip(s.incarnation, &s.pins_skip_counted, &stats_.victims_skipped_pins);
    s.reclaiming = false;
    return false;
  };
  if (!unpinned()) return false;
  // The records whose index entry still points here (§7.3).
  std::vector<std::pair<BlockKey, Entry>> live;
  for (const auto& r : s.summary) {
    auto it = index_.find(r.key);
    if (it != index_.end() &&
        it->second.loc == Location{victim, s.incarnation, r.offset_blocks})
      live.emplace_back(r.key, it->second);
  }
  for (const auto& kv : live) {
    auto it = index_.find(kv.first);
    if (it == index_.end() || !(it->second.loc == kv.second.loc)) continue;
    Entry& e = it->second;
    const bool is_protected = e.retain_until != 0;
    const uint64_t fp = Footprint(e);
    bool relocate = is_protected;
    if (!is_protected && e.referenced) {
      if (RelocationBudgetLocked(fp)) relocate = true;
      else ++stats_.budget_exhausted;
    }
    if (!relocate) {
      EvictLocked(kv.first, false);
      continue;
    }
    if (!is_protected) e.referenced = false;
    const Entry copy = e;
    bool no_memory = false;
    if (!RelocateOne(lk, kv.first, copy, &no_memory)) {
      if (failed_.load() || stop_threads_) {
        s.reclaiming = false;
        return false;
      }
      if (no_memory) {
        // Given up as for pins: the victim keeps what it still holds and is
        // tried again at a later pass; what was copied stays in `copies`.
        // The record keeps its second chance.
        auto again = index_.find(kv.first);
        if (!is_protected && again != index_.end() && again->second.loc == copy.loc)
          again->second.referenced = true;
        s.reclaiming = false;
        return false;
      }
      // No room to relocate: the last resort of §7.3.
      auto again = index_.find(kv.first);
      if (again != index_.end() && again->second.loc == copy.loc)
        EvictLocked(kv.first, again->second.retain_until != 0);
    }
  }
  if (s.live != 0) {  // cannot happen: nothing new points into a victim
    s.reclaiming = false;
    return false;
  }
  if (!unpinned()) return false;
  // Step 2: every relocated copy durable before the victim's records are
  // given up (C20).
  if (!SyncCopiesLocked(lk, victim)) return false;
  if (failed_.load()) return false;
  // Steps 3, 4, 6; the header written without the mutex (§6.7).
  const uint64_t old_incarnation = s.incarnation;
  if (!FreshHeaderUnlocked(lk, victim, /*empty=*/true, "reclaim.before_header",
                           "reclaim.after_header"))
    return false;
  FinishReclaimLocked(victim, old_incarnation);
  s.state = SegState::kFree;
  free_.push_back(victim);
  ++stats_.segments_reclaimed;
  state_cv_.notify_all();
  return true;
}

bool LogStore::CleanOnce(Lock& lk) {
  // The oldest sealed segment, past those mostly protected while another
  // choice exists, and past those still pinned (§7.2).
  // A fallback not pinned comes first: a long lease on the oldest segment
  // must not stall the cleaner while unpinned ones could be reclaimed.
  uint32_t pick = UINT32_MAX, unpinned = UINT32_MAX, pinned = UINT32_MAX;
  std::vector<uint32_t> passed;
  for (uint32_t i : fifo_) {
    const Segment& s = segments_[i];
    if (s.state != SegState::kSealed || s.reclaiming) continue;
    uint32_t& fallback = s.pins != 0 ? pinned : unpinned;
    if (s.protected_bytes * 2 > sb_.segment_bytes) {
      if (fallback == UINT32_MAX) fallback = i;
      passed.push_back(i);
      continue;
    }
    if (s.pins != 0) {  // passed over for now, retried at the next pass
      if (pinned == UINT32_MAX) pinned = i;
      passed.push_back(i);
      continue;
    }
    pick = i;
    break;
  }
  if (pick == UINT32_MAX) pick = unpinned != UINT32_MAX ? unpinned : pinned;
  if (pick == UINT32_MAX) return false;
  // What was passed over for another victim counts once per incarnation: a
  // segment that stays pinned or protected is passed again at every pass,
  // several a second while the cleaner is short of space.
  for (uint32_t i : passed) {
    if (i == pick) continue;
    Segment& s = segments_[i];
    if (s.protected_bytes * 2 > sb_.segment_bytes)
      CountSkip(s.incarnation, &s.protected_skip_counted, &retain_evict_skipped_);
    else
      CountSkip(s.incarnation, &s.pins_skip_counted, &stats_.victims_skipped_pins);
  }
  return ReclaimVictim(lk, pick);
}

void LogStore::CleanerLoop() {
  Lock lk(mu_);
  uint32_t last_expiry = 0;
  while (!stop_threads_ && !failed_.load()) {
    const uint32_t now = Now();
    if (now != last_expiry) {
      last_expiry = now;
      lk.unlock();
      ExpireRetention(now, 1024);
      lk.lock();
      continue;
    }
    // Keeps K + C segments free (§7.1); a pass that gained nothing (a
    // victim full of protected records) waits before the next.
    // The pre-opened segment is one of the K held back for clients (§6.7.4).
    const uint32_t before = FreeCountLocked();
    // Counted while its header is written as well: taking a free segment
    // to pre-open it must not make the cleaner reclaim one more.
    const uint32_t ready =
        before + (preopened_ != UINT32_MAX || preopening_ ? 1 : 0);
    if (cleaner_armed_ && ready < k_open_ + kCleanerReserve && CleanOnce(lk) &&
        FreeCountLocked() > before)
      continue;
    state_cv_.wait_for(lk, std::chrono::milliseconds(200));
  }
}

// §7.7: a PUT that finds no free segment reclaims the oldest sealed segment
// with no pins and no protected records itself, evict-only, and takes it as
// its open segment.
bool LogStore::InlineReclaimLocked(Lock& lk, uint32_t* out) {
  uint32_t victim = UINT32_MAX;
  for (uint32_t i : fifo_) {
    const Segment& s = segments_[i];
    if (s.state == SegState::kSealed && !s.reclaiming && s.pins == 0 &&
        s.writers == 0 && s.protected_bytes == 0) {
      victim = i;
      break;
    }
  }
  if (victim == UINT32_MAX) return false;
  Segment& s = segments_[victim];
  s.reclaiming = true;
  std::vector<BlockKey> keys;
  for (const auto& r : s.summary) {
    auto it = index_.find(r.key);
    if (it != index_.end() &&
        it->second.loc == Location{victim, s.incarnation, r.offset_blocks})
      keys.push_back(r.key);
  }
  for (const BlockKey& k : keys) {
    EvictLocked(k, false, /*corrupt_drop=*/false, /*inline_reclaim=*/true);
  }
  if (!SyncCopiesLocked(lk, victim)) return false;
  if (failed_.load()) return false;
  const uint64_t old_incarnation = s.incarnation;
  if (!FreshHeaderUnlocked(lk, victim, /*empty=*/false,
                           "inline_reclaim.before_header",
                           "inline_reclaim.after_header"))
    return false;
  FinishReclaimLocked(victim, old_incarnation);
  ++stats_.inline_reclaims;
  ++stats_.segments_reclaimed;
  // The caller holds a client slot for it (§6.7.3) and opens it.
  s.state = SegState::kOpening;
  *out = victim;
  return true;
}

// ---- REMOVE ------------------------------------------------------------------
Status LogStore::Remove(const BlockKey& key) {
  if (!Serving()) return Status::kIOError;
  Lock lk(mu_);
  if (opt_.on_remove) opt_.on_remove(key);
  bool had = false;
  // Until its KILL is durable, a killed record could come back after a power
  // loss: it stays a kill-pending shadow, which a PUT of the key waits for
  // before it is acknowledged (I3), and which keeps its segment in use.
  auto it = index_.find(key);
  if (it != index_.end()) {
    const Entry e = it->second;
    AddShadowLocked(key, e.loc, e.generation,
                    EnqueueKillLocked(key, e.loc, e.generation));
    EraseEntryLocked(key);  // also accounts for a relocation's destination
    had = true;
  }
  auto f = flights_.find(key);
  if (f != flights_.end() && !f->second->cancelled) {
    f->second->cancelled = true;
    if (f->second->has_loc) {
      const Location loc = f->second->loc;
      const uint64_t generation = f->second->generation;
      AddShadowLocked(key, loc, generation, EnqueueKillLocked(key, loc, generation));
    } else {
      state_cv_.notify_all();  // cancel a reservation waiting for space
    }
    had = true;
  }
  auto range = shadows_.equal_range(key);
  for (auto s = range.first; s != range.second; ++s) {
    if (!s->second.kill_pending) {
      s->second.ticket = EnqueueKillLocked(key, s->second.loc, s->second.generation);
      s->second.kill_pending = true;
    }
  }
  // Every kill enqueued before this point, by this REMOVE or anyone else,
  // is durable before it returns (design §4.5, I2).
  const uint64_t ticket = journal_->LastTicket();
  lk.unlock();
  Hook("remove.after_enqueue");
  if (!journal_->WaitDurable(ticket)) {
    lk.lock();
    FailStore("cannot write the journal", EIO);
    return Status::kIOError;
  }
  Hook("remove.after_wait");
  lk.lock();
  auto again = shadows_.equal_range(key);
  std::vector<uint32_t> segs;
  for (auto s = again.first; s != again.second;) {
    if (s->second.kill_pending && s->second.ticket <= ticket) {
      segs.push_back(s->second.loc.segment);
      --segments_[s->second.loc.segment].shadows;
      s = shadows_.erase(s);
    } else {
      ++s;
    }
  }
  for (uint32_t seg : segs) MaybeFreeLocked(seg);
  lk.unlock();
  Hook("remove.after_durable");
  return had ? Status::kOk : Status::kNotFound;
}

// ---- retention (§9.2) ----------------------------------------------------------
uint64_t LogStore::RetainBudget() const {
  if (!opt_.retain_enabled) return 0;
  const uint64_t usable =
      segments_.size() > k_open_ + kCleanerReserve + 1
          ? uint64_t(segments_.size() - k_open_ - kCleanerReserve - 1) *
                sb_.segment_bytes
          : 0;
  return usable / 100 * opt_.retain_max_pct;
}

void LogStore::SetRetainTtlLocked(Entry* e, uint32_t ttl) {
  if (e->retain_ttl == 0 && ttl != 0) ++retain_entries_;
  if (e->retain_ttl != 0 && ttl == 0) --retain_entries_;
  e->retain_ttl = ttl;
}

void LogStore::ProtectLocked(Entry* e) {
  const uint64_t fp = Footprint(*e);
  protected_bytes_ += fp;
  ++protected_count_;
  segments_[e->loc.segment].protected_bytes += fp;
}

void LogStore::UnprotectLocked(Entry* e) {
  if (e->retain_until == 0) return;
  const uint64_t fp = Footprint(*e);
  protected_bytes_ -= fp;
  --protected_count_;
  segments_[e->loc.segment].protected_bytes -= fp;
  e->retain_until = 0;
}

uint8_t LogStore::Retain(const BlockKey& key, uint32_t ttl_s, uint8_t mode,
                         uint32_t now_s) {
  enum : uint8_t { kMiss = 0, kHitUnprotected, kProtectedNew, kRefreshed,
                   kUpgraded, kUnchanged, kDenied };
  if (!opt_.retain_enabled) return kRetainUnsupported;
  if (!Serving()) return kMiss;
  const bool refresh = mode == 1;
  std::lock_guard<std::mutex> lk(mu_);
  // A stepped-back clock must not shorten anything already granted.
  if (now_s > retain_now_s_) retain_now_s_ = now_s;
  const uint32_t now = retain_now_s_;
  auto count = [&](uint8_t code) {
    ++retain_results_[code];
    return code;
  };
  // Only a committed value can be protected, as a reader would see it.
  auto it = index_.find(key);
  if (it == index_.end()) return count(kMiss);
  Entry& m = it->second;
  // A REFRESH is a hit served from a higher tier: it counts as a read.
  if (refresh) m.referenced = true;
  const uint32_t stored = std::min(m.retain_ttl, opt_.retain_max_ttl_s);
  const uint32_t requested = std::min(ttl_s, opt_.retain_max_ttl_s);
  const uint32_t eff = refresh ? stored : std::max(stored, requested);
  if (eff == 0) return count(kHitUnprotected);
  const bool was_protected = m.retain_until != 0;
  if (!was_protected && protected_bytes_ + Footprint(m) > RetainBudget())
    return count(kDenied);
  const uint64_t candidate = uint64_t(now) + eff;
  const uint32_t new_until = static_cast<uint32_t>(std::max<uint64_t>(
      m.retain_until, std::min<uint64_t>(candidate, UINT32_MAX)));
  uint8_t code;
  if (!was_protected) code = kProtectedNew;
  else if (eff > stored) code = kUpgraded;
  else if (new_until > m.retain_until) code = kRefreshed;
  else code = kUnchanged;
  if (!was_protected) {
    m.retain_until = new_until;
    ProtectLocked(&m);
    // Only a new protection goes on the wheel.
    wheel_[new_until / kWheelTickS].push_back({key, m.generation});
    ++wheel_entries_;
  }
  SetRetainTtlLocked(&m, eff);
  m.retain_until = new_until;
  // Persisted for a new or raised TTL, and for renewals once the deadline
  // moved far enough that losing it matters; the call does not wait (C17).
  const uint32_t delta_floor = std::max(opt_.retain_persist_min_delta_s, eff / 4);
  if (code == kProtectedNew || code == kUpgraded ||
      uint64_t(m.retain_until) >= uint64_t(m.retain_persisted_until) + delta_floor) {
    m.retain_persisted_until = m.retain_until;
    lse::JournalEntry e;
    e.type = lse::kJournalRetain;
    e.key = key;
    e.generation = m.generation;
    e.retain_until = m.retain_until;
    e.retain_ttl = m.retain_ttl;
    journal_->Enqueue(e);
  }
  return count(code);
}

size_t LogStore::ExpireRetention(uint32_t now_s, size_t max_entries) {
  std::lock_guard<std::mutex> lk(mu_);
  if (now_s > retain_now_s_) retain_now_s_ = now_s;
  const uint64_t current = retain_now_s_ / kWheelTickS;
  size_t released = 0, looked = 0;
  // A bucket is drained only once its whole 10 s window lies in the past, so
  // protection may outlive its deadline by < 10 s, never end early.
  while (!wheel_.empty() && wheel_.begin()->first < current &&
         looked < max_entries) {
    auto& bucket = wheel_.begin()->second;
    while (!bucket.empty() && looked < max_entries) {
      const auto item = bucket.back();
      bucket.pop_back();
      --wheel_entries_;
      ++looked;
      auto it = index_.find(item.first);
      if (it == index_.end() || it->second.generation != item.second ||
          it->second.retain_until == 0)
        continue;  // removed, replaced or released: harmless
      Entry& e = it->second;
      if (e.retain_until / kWheelTickS >= current) {
        wheel_[e.retain_until / kWheelTickS].push_back(item);  // renewed
        ++wheel_entries_;
        continue;
      }
      UnprotectLocked(&e);
      ++released;
      ++retain_expired_;
    }
    if (bucket.empty()) wheel_.erase(wheel_.begin());
  }
  return released;
}

uint32_t LogStore::RetainHeadroomPct() const {
  std::lock_guard<std::mutex> lk(mu_);
  const uint64_t budget = RetainBudget();
  if (budget == 0) return 0;
  const uint64_t used = std::min(protected_bytes_, budget);
  return static_cast<uint32_t>((budget - used) * 100 / budget);
}

RetentionStats LogStore::GetRetentionStats() const {
  std::lock_guard<std::mutex> lk(mu_);
  RetentionStats st;
  st.enabled = opt_.retain_enabled;
  st.budget_bytes = RetainBudget();
  st.protected_bytes = protected_bytes_;
  st.protected_slots = protected_count_;
  for (const auto& s : segments_)
    if (s.protected_bytes != 0) ++st.extents_pinned;
  st.expired = retain_expired_;
  st.evict_skipped = retain_evict_skipped_;
  st.wheel_entries = wheel_entries_;
  st.max_ttl_s = opt_.retain_enabled ? opt_.retain_max_ttl_s : 0;
  if (st.budget_bytes != 0) {
    const uint64_t used = std::min(protected_bytes_, st.budget_bytes);
    st.headroom_pct =
        static_cast<uint32_t>((st.budget_bytes - used) * 100 / st.budget_bytes);
  }
  for (size_t i = 0; i < 7; ++i) st.results[i] = retain_results_[i];
  return st;
}

// ---- stats and metrics -------------------------------------------------------
LogStore::Stats LogStore::GetStats() const {
  std::lock_guard<std::mutex> lk(mu_);
  Stats st = stats_;
  // The pre-opened segment counts as free: a client takes it as it would a
  // free one (§6.7.4). So does one being pre-opened, as the cleaner counts
  // it: the count does not change while its header is written.
  st.segments_free = static_cast<uint32_t>(
      free_.size() + (preopened_ != UINT32_MAX || preopening_ ? 1 : 0));
  st.segments_sealed_now = static_cast<uint32_t>(fifo_.size());
  st.sealer_queue = static_cast<uint32_t>(seal_queue_.size());
  st.open_segments = static_cast<uint32_t>(open_.size());
  st.preopened = preopened_ != UINT32_MAX ? 1 : 0;
  st.shadows = shadows_.size();
  st.segment_count = static_cast<uint32_t>(segments_.size());
  if (journal_) {
    st.journal_compactions = journal_->Compactions();
    journal_->WalkStats(&st);
  }
  return st;
}

uint64_t LogStore::Evictions() const {
  std::lock_guard<std::mutex> lk(mu_);
  return stats_.records_evicted;
}

uint64_t LogStore::EvictedBytes() const {
  std::lock_guard<std::mutex> lk(mu_);
  return stats_.evicted_bytes;
}

bool LogStore::TracksEvictionGhost() const {
  return eviction_ghost_ != nullptr;
}

StoreEngine::EvictionGhostReadWitness LogStore::CaptureEvictionGhostRead(
    const BlockKey& key) const {
  EvictionGhostReadWitness witness;
  if (!eviction_ghost_) return witness;
  const std::lock_guard<std::mutex> lk(mu_);
  if (!Serving()) {
    witness.result = EvictionGhostReadWitness::Result::kUnavailable;
    return witness;
  }
  // A currently indexed key cannot be an eviction miss; returning kNoHistory
  // avoids hashing into eviction_ghost_ on disk hits and prevents a re-inserted
  // key that later drops on payload CRC mismatch from matching older history.
  if (index_.find(key) != index_.end()) {
    witness.result = EvictionGhostReadWitness::Result::kNoHistory;
    return witness;
  }
  const uint64_t now_sec = GhostNowSec();
  const DiskEvictionGhost::Snapshot snap = eviction_ghost_->GetSnapshot();
  if (snap.newest_evicted_at_sec.has_value() &&
      now_sec < *snap.newest_evicted_at_sec) {
    witness.result = EvictionGhostReadWitness::Result::kUnavailable;
    return witness;
  }
  const std::optional<uint64_t> age =
      eviction_ghost_->LookupEvictionAge(key, now_sec);
  witness.result = age.has_value()
                       ? EvictionGhostReadWitness::Result::kHistory
                       : EvictionGhostReadWitness::Result::kNoHistory;
  witness.age_sec = age.value_or(0);
  return witness;
}

void LogStore::RecordEvictionGhostMiss(
    const EvictionGhostReadWitness& witness) {
  if (!eviction_ghost_ ||
      witness.result == EvictionGhostReadWitness::Result::kDisabled) {
    return;
  }
  const std::lock_guard<std::mutex> lk(mu_);
  ++ghost_read_misses_;
  if (witness.result == EvictionGhostReadWitness::Result::kUnavailable) {
    ++ghost_read_lookup_unavailable_;
  } else if (witness.result == EvictionGhostReadWitness::Result::kHistory) {
    ++ghost_read_history_matches_;
    ghost_read_entry_snapshot_age_sec_ += witness.age_sec;
  }
}

LogStore::EvictionGhostObservation LogStore::ObserveEvictionGhost() const {
  const std::lock_guard<std::mutex> lk(mu_);
  EvictionGhostObservation obs;
  if (eviction_ghost_) {
    std::optional<uint64_t> through;
    if (Serving()) through = GhostNowSec();
    obs.history = eviction_ghost_->GetSnapshot(through);
  }
  obs.recorded = ghost_recorded_;
  obs.dropped = ghost_dropped_;
  obs.read_misses = ghost_read_misses_;
  obs.read_lookup_unavailable = ghost_read_lookup_unavailable_;
  obs.read_history_matches = ghost_read_history_matches_;
  obs.read_entry_snapshot_age_sec = ghost_read_entry_snapshot_age_sec_;
  return obs;
}

void LogStore::EngineMetrics(std::vector<EngineMetric>* out) const {
  const Stats st = GetStats();
  const EvictionGhostObservation ghost = ObserveEvictionGhost();
  uint64_t journal_bytes = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (journal_) journal_bytes = journal_->Bytes();
  }
  auto add = [&](const char* name, const char* type, const char* help,
                 uint64_t v) { out->push_back({name, type, help, v}); };
  add("dfkv_lse_segments", "gauge", "Segments of the log store", st.segment_count);
  add("dfkv_lse_segments_free", "gauge", "Free segments", st.segments_free);
  add("dfkv_lse_segments_sealed", "gauge", "Sealed segments", st.segments_sealed_now);
  add("dfkv_lse_sealer_queue", "gauge", "Segments waiting to be sealed", st.sealer_queue);
  add("dfkv_lse_shadows", "gauge", "Recoverable copies that are not indexed", st.shadows);
  add("dfkv_lse_segments_sealed_total", "counter", "Segments sealed", st.segments_sealed);
  add("dfkv_lse_segments_reclaimed_total", "counter", "Segments reclaimed", st.segments_reclaimed);
  add("dfkv_lse_inline_reclaims_total", "counter",
      "Segments a PUT reclaimed itself for want of a free one", st.inline_reclaims);
  add("dfkv_lse_inline_reclaim_microseconds_total", "counter",
      "Time PUTs spent reclaiming segments themselves", st.inline_reclaim_us);
  add("dfkv_lse_sealer_queue_waits_total", "counter",
      "Wait intervals caused by a full sealer queue", st.sealer_queue_waits);
  add("dfkv_lse_sealer_queue_wait_microseconds_total", "counter",
      "Time writers waited for room in the sealer's queue", st.sealer_queue_wait_us);
  add("dfkv_lse_switch_turn_waits_total", "counter",
      "Wait intervals caused solely by an earlier segment switch waiter",
      st.switch_turn_waits);
  add("dfkv_lse_switch_turn_wait_microseconds_total", "counter",
      "Time writers waited solely for their turn to switch segments",
      st.switch_turn_wait_us);
  add("dfkv_lse_cleaner_waits_total", "counter",
      "PUTs that found no space and waited for the cleaner just armed",
      st.cleaner_waits);
  add("dfkv_lse_cleaner_wait_microseconds_total", "counter",
      "Time PUTs waited for the cleaner just armed", st.cleaner_wait_us);
  add("dfkv_lse_segment_open_waits_total", "counter",
      "Wait intervals for another PUT's segment opening", st.segment_open_waits);
  add("dfkv_lse_segment_open_wait_microseconds_total", "counter",
      "Time PUTs waited for another PUT's segment opening", st.segment_open_wait_us);
  add("dfkv_lse_preopen_waits_total", "counter",
      "Wait intervals for the pre-opened segment's header", st.preopen_waits);
  add("dfkv_lse_preopen_wait_microseconds_total", "counter",
      "Time PUTs waited for the pre-opened segment's header", st.preopen_wait_us);
  add("dfkv_lse_preopened_taken_total", "counter",
      "Segment openings served by the pre-opened segment", st.preopened_taken);
  add("dfkv_lse_records_relocated_total", "counter", "Records the cleaner relocated",
      st.records_relocated);
  add("dfkv_lse_relocated_bytes_total", "counter", "Footprint bytes relocated",
      st.relocated_bytes);
  add("dfkv_lse_relocated_reread_total", "counter",
      "Relocated records subsequently read at least once", st.relocated_reread);
  add("dfkv_lse_records_evicted_total", "counter", "Records evicted", st.records_evicted);
  add("dfkv_lse_evicted_unread_total", "counter",
      "Records admitted in this run and evicted without having been read",
      st.evicted_unread);
  add("dfkv_lse_inline_evicted_records_total", "counter",
      "Records evicted by foreground inline segment reclaim",
      st.inline_evicted_records);
  add("dfkv_lse_protected_evictions_total", "counter",
      "Protected records evicted as the cleaner's last resort", st.protected_evictions);
  add("dfkv_lse_relocate_budget_exhausted_total", "counter",
      "Referenced records evicted because the relocation budget was used up",
      st.budget_exhausted);
  add("dfkv_lse_victims_skipped_pins_total", "counter",
      "Victims skipped because their pins did not clear in time",
      st.victims_skipped_pins);
  add("dfkv_lse_cache_full_total", "counter", "PUTs answered kCacheFull", st.cache_full);
  add("dfkv_lse_alloc_failures_total", "counter",
      "Writes, relocations and seals that found no memory for a buffer",
      st.alloc_failures);
  add("dfkv_lse_read_crc_failures_total", "counter",
      "Reads and relocation reads that failed the payload checksum",
      st.read_crc_failures);
  add("dfkv_lse_journal_compactions_total", "counter", "Journal compactions",
      st.journal_compactions);
  add("dfkv_lse_journal_integrity_resets_total", "counter",
      "Stores reset to empty after journal damage", st.journal_resets);
  add("dfkv_lse_journal_bytes", "gauge", "Size of the metadata journal", journal_bytes);
  add("dfkv_lse_journal_index_walks_total", "counter",
      "Index walks under the store lock to gather a journal compaction",
      st.journal_index_walks);
  add("dfkv_lse_journal_index_walk_microseconds_total", "counter",
      "Time the store lock was held for those index walks", st.journal_index_walk_us);
  add("dfkv_lse_journal_index_walk_max_microseconds", "gauge",
      "Longest of those index walks", st.journal_index_walk_max_us);
  add("dfkv_lse_recovery_segments_walked", "gauge", "Segments the last open walked",
      recovery_.segments_walked);
  add("dfkv_lse_recovery_records_rejected", "gauge",
      "Records the last open rejected (header or payload checksum)",
      recovery_.records_rejected);
  // The ghost series exist only while the ghost is on: off (the default) they
  // would be a dozen all-zero series per disk on every node.
  if (ghost.history.capacity == 0) return;
  add("dfkv_lse_eviction_ghost_capacity", "gauge",
      "Configured per-disk retained eviction ghost entries (0 = disabled)",
      ghost.history.capacity);
  add("dfkv_lse_eviction_ghost_retained", "gauge",
      "Unique evicted keys currently retained in the ghost history",
      ghost.history.retained);
  add("dfkv_lse_eviction_ghost_capacity_limited", "gauge",
      "Sticky flag once an older retained ghost key was discarded at capacity",
      ghost.history.capacity_limited ? 1 : 0);
  add("dfkv_lse_eviction_ghost_recorded_total", "counter",
      "Accepted successful eviction events recorded in ghost history",
      ghost.recorded);
  add("dfkv_lse_eviction_ghost_dropped_total", "counter",
      "Eviction events missing clock or allocation evidence", ghost.dropped);
  add("dfkv_lse_eviction_ghost_read_misses_total", "counter",
      "Final GET misses evaluated while eviction ghost tracking is enabled",
      ghost.read_misses);
  add("dfkv_lse_eviction_ghost_read_lookup_unavailable_total", "counter",
      "GET misses whose pre-read ghost snapshot was unavailable",
      ghost.read_lookup_unavailable);
  add("dfkv_lse_eviction_ghost_read_history_matches_total", "counter",
      "GET misses matching a retained eviction ghost entry at pre-read capture",
      ghost.read_history_matches);
  add("dfkv_lse_eviction_ghost_read_entry_snapshot_age_seconds_total",
      "counter",
      "Sum of pre-read snapshot ages in seconds for ghost-matched GET misses",
      ghost.read_entry_snapshot_age_sec);
  const bool window_available = ghost.history.window_after_sec.has_value() &&
                                ghost.history.window_through_sec.has_value();
  add("dfkv_lse_eviction_ghost_window_available", "gauge",
      "Whether a complete settled-prefix key-membership window is available",
      window_available ? 1 : 0);
  if (window_available) {
    add("dfkv_lse_eviction_ghost_window_after_sec", "gauge",
        "Exclusive lower monotonic clock offset of the ghost membership window",
        *ghost.history.window_after_sec);
    add("dfkv_lse_eviction_ghost_window_through_sec", "gauge",
        "Inclusive upper monotonic clock offset of the ghost membership window",
        *ghost.history.window_through_sec);
  }
  if (ghost.history.oldest_evicted_at_sec.has_value()) {
    add("dfkv_lse_eviction_ghost_oldest_settled_at_sec", "gauge",
        "Oldest retained eviction monotonic clock offset",
        *ghost.history.oldest_evicted_at_sec);
  }
  if (ghost.history.newest_evicted_at_sec.has_value()) {
    add("dfkv_lse_eviction_ghost_newest_settled_at_sec", "gauge",
        "Newest retained eviction monotonic clock offset",
        *ghost.history.newest_evicted_at_sec);
  }
}

// ---- read path ---------------------------------------------------------------
bool LogStore::AcquireLocked(const BlockKey& key, Entry* out) {
  auto it = index_.find(key);
  if (it == index_.end()) return false;
  it->second.referenced = true;  // second chance at the next reclaim (§7.3)
  it->second.ever_read = true;
  if (it->second.relocated_unread) {
    it->second.relocated_unread = false;
    ++stats_.relocated_reread;
  }
  *out = it->second;
  ++segments_[out->loc.segment].pins;
  return true;
}

void LogStore::Unpin(uint32_t segment) {
  std::lock_guard<std::mutex> lk(mu_);
  Segment& s = segments_[segment];
  if (s.pins > 0) --s.pins;
  if (s.pins != 0) return;
  MaybeFreeLocked(segment);  // wakes the waiters itself when it frees
  if (s.reclaiming) state_cv_.notify_all();  // the cleaner waits for no pins
}

uint64_t LogStore::Footprint(const Entry& e) {
  return e.inline_at != 0 ? kBlockBytes : kBlockBytes + AlignUp(e.value_len);
}

uint64_t LogStore::PayloadOffset(const Entry& e) const {
  const uint64_t record = uint64_t(e.loc.offset_blocks) * kBlockBytes;
  return e.inline_at != 0 ? record + e.inline_at : record + kBlockBytes;
}

bool LogStore::ReadPayload(const Entry& e, uint64_t offset, size_t n,
                           char* dst) {
  const Segment& s = segments_[e.loc.segment];
  const uint64_t pos = PayloadOffset(e) + offset;
  if (s.dio_fd < 0) return PreadAll(io_.get(), s.fd, dst, n, pos);
  const uint64_t start = AlignDown(pos);
  const uint64_t len = AlignUp(pos + n) - start;
  AlignedBuf buf(len);
  if (buf.p == nullptr) return false;
  if (!PreadAll(io_.get(), s.dio_fd, buf.p, len, start)) return false;
  std::memcpy(dst, buf.p + (pos - start), n);
  return true;
}

void LogStore::DropCorruptLocked(const BlockKey& key, const Entry& e) {
  auto it = index_.find(key);
  if (it == index_.end() || it->second.generation != e.generation) return;
  ++stats_.read_crc_failures;
  DFKV_LOG_WARN("lse: " + opt_.dir + ": payload checksum mismatch in segment " +
                std::to_string(e.loc.segment) + " at block " +
                std::to_string(e.loc.offset_blocks) + "; served as a miss");
  // The record on disk may be intact (the damage may have been in memory or
  // in transfer): it stays accounted for as a shadow (design §5.2). The
  // shadow is added first, so the segment does not become free meanwhile.
  AddShadowLocked(key, e.loc, e.generation);
  EraseEntryLocked(key);
}

Status LogStore::Range(const BlockKey& key, uint64_t offset, uint64_t length,
                       std::string* out, size_t* value_len) {
  if (!Serving()) return Status::kIOError;
  Entry e;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!AcquireLocked(key, &e)) return Status::kNotFound;
  }
  struct Unpinner {
    LogStore* store;
    uint32_t segment;
    ~Unpinner() { store->Unpin(segment); }
  } unpin{this, e.loc.segment};
  if (offset > e.value_len) return Status::kInvalid;
  if (value_len) *value_len = static_cast<size_t>(e.value_len);
  const uint64_t remainder = e.value_len - offset;
  const uint64_t n = std::min(length == 0 ? remainder : length, remainder);
  if (n == e.value_len) {  // the whole value: verified
    std::string all(e.value_len, '\0');
    if (!ReadPayload(e, 0, all.size(), &all[0])) return Status::kIOError;
    if (Crc32c(all.data(), all.size()) != e.payload_crc) {
      std::lock_guard<std::mutex> lk(mu_);
      DropCorruptLocked(key, e);
      return Status::kNotFound;
    }
    *out = std::move(all);
    return Status::kOk;
  }
  out->resize(n);
  if (n != 0 && !ReadPayload(e, offset, n, &(*out)[0])) return Status::kIOError;
  return Status::kOk;
}

Status LogStore::RangeInto(const BlockKey& key, uint64_t offset,
                           uint64_t length, char* dst, size_t dst_cap,
                           size_t* out_len, size_t* value_len) {
  *out_len = 0;
  if (!Serving()) return Status::kIOError;
  std::string bytes;
  size_t total = 0;
  Status st = Range(key, offset, length, &bytes, &total);
  if (st != Status::kOk) return st;
  if (value_len) *value_len = total;
  const size_t n = std::min(bytes.size(), dst_cap);
  if (n) std::memcpy(dst, bytes.data(), n);
  *out_len = n;
  return Status::kOk;
}

Status LogStore::RangeDirect(const BlockKey& key, uint64_t offset,
                             uint64_t length, char* io_buf, size_t io_cap,
                             const char** out_data, size_t* out_len,
                             size_t* value_len) {
  *out_data = nullptr;
  *out_len = 0;
  if (!Serving()) return Status::kIOError;
  if (io_buf == nullptr ||
      (reinterpret_cast<uintptr_t>(io_buf) & (kBlockBytes - 1)) != 0)
    return Status::kIOError;
  Entry e;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!AcquireLocked(key, &e)) return Status::kNotFound;
  }
  struct Unpinner {
    LogStore* store;
    uint32_t segment;
    ~Unpinner() { store->Unpin(segment); }
  } unpin{this, e.loc.segment};
  if (offset > e.value_len) return Status::kInvalid;
  if (value_len) *value_len = static_cast<size_t>(e.value_len);
  const uint64_t remainder = e.value_len - offset;
  const uint64_t n = std::min(length == 0 ? remainder : length, remainder);
  if (n == 0) {
    *out_data = io_buf;
    return Status::kOk;
  }
  const uint64_t pos = PayloadOffset(e) + offset;
  const uint64_t start = AlignDown(pos);
  const uint64_t alen = AlignUp(pos + n) - start;
  if (alen > io_cap) return Status::kIOError;
  const Segment& s = segments_[e.loc.segment];
  if (!PreadAll(io_.get(), IoFd(s), io_buf, alen, start))
    return Status::kIOError;
  const char* data = io_buf + (pos - start);
  if (n == e.value_len && Crc32c(data, n) != e.payload_crc) {
    std::lock_guard<std::mutex> lk(mu_);
    DropCorruptLocked(key, e);
    return Status::kNotFound;
  }
  *out_data = data;
  *out_len = static_cast<size_t>(n);
  return Status::kOk;
}

void LogStore::ReleaseLeaseThunk(void* owner, uint64_t token) noexcept {
  static_cast<LogStore*>(owner)->Unpin(static_cast<uint32_t>(token - 1));
}

Status LogStore::RangeDirectPrep(const BlockKey& key, uint64_t offset,
                                 uint64_t length, size_t io_cap,
                                 ReadLease* out) {
  if (out == nullptr) return Status::kInvalid;
  *out = ReadLease{};
  if (!Serving()) return Status::kIOError;
  Entry e;
  int fd = -1;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!AcquireLocked(key, &e)) return Status::kNotFound;
    fd = IoFd(segments_[e.loc.segment]);
  }
  // The lease owns the segment pin from here on; the descriptor stays open
  // for the store's lifetime, which the lease's must end before.
  ReadLease lease = ReadLease::Adopt(fd, this, uint64_t(e.loc.segment) + 1,
                                     &LogStore::ReleaseLeaseThunk);
  lease.generation = e.generation;
  if (offset > e.value_len) return Status::kInvalid;
  const uint64_t remainder = e.value_len - offset;
  const uint64_t n = std::min(length == 0 ? remainder : length, remainder);
  if (n == 0) {
    lease = ReadLease{};
    lease.value_len = static_cast<size_t>(e.value_len);
    *out = std::move(lease);
    return Status::kOk;
  }
  const uint64_t pos = PayloadOffset(e) + offset;
  const uint64_t start = AlignDown(pos);
  const uint64_t alen = AlignUp(pos + n) - start;
  if (alen > io_cap) return Status::kIOError;
  lease.aligned_off = start;
  lease.aligned_len = static_cast<size_t>(alen);
  lease.head = static_cast<size_t>(pos - start);
  lease.payload_len = static_cast<size_t>(n);
  lease.value_len = static_cast<size_t>(e.value_len);
  // The whole value: whoever reads it checks it before use (§5.3).
  if (n == e.value_len) {
    const uint64_t where[2] = {
        (uint64_t(e.loc.segment) << 32) | e.loc.offset_blocks, e.loc.incarnation};
    lease.SetVerifier(e.payload_crc, key, e.generation, where,
                      &LogStore::LeaseMismatchThunk);
  }
  *out = std::move(lease);
  return Status::kOk;
}

// Drops the value only if the index still points at the copy the lease
// read: after a relocation (same generation, a new location verified when
// it was copied) the failed read was of the old copy, already a shadow.
void LogStore::LeaseMismatchThunk(void* owner, const BlockKey& key,
                                  uint64_t generation,
                                  const uint64_t* where) noexcept {
  LogStore* store = static_cast<LogStore*>(owner);
  const Location loc{static_cast<uint32_t>(where[0] >> 32), where[1],
                     static_cast<uint32_t>(where[0])};
  std::lock_guard<std::mutex> lk(store->mu_);
  auto it = store->index_.find(key);
  if (it != store->index_.end() && it->second.generation == generation &&
      it->second.loc == loc)
    store->DropCorruptLocked(key, it->second);
}

// The reset itself (ResetToEmpty) runs in Activate, before the sealer
// thread exists: no pre-open can be under way while the store is emptied.
bool LogStore::ResetBeforeActivation() {
  if (!ok_ || failed_.load() || activated_.load()) return false;
  Lock lk(mu_);
  needs_reset_ = true;
  return true;
}

void LogStore::ForEachKey(
    const std::function<void(const BlockKey&)>& fn) const {
  std::lock_guard<std::mutex> lk(mu_);
  for (const auto& entry : index_) fn(entry.first);
}

bool LogStore::IsCached(const BlockKey& key) const {
  if (!Serving()) return false;
  std::lock_guard<std::mutex> lk(mu_);
  return index_.count(key) != 0;
}

Status LogStore::Lookup(const BlockKey& key, ValueMetadata* out) const {
  if (!Serving()) return Status::kIOError;
  if (out == nullptr) return Status::kInvalid;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = index_.find(key);
  if (it == index_.end()) return Status::kNotFound;
  out->value_len = it->second.value_len;
  out->generation = it->second.generation;
  return Status::kOk;
}

uint64_t LogStore::UsedBytes() const {
  std::lock_guard<std::mutex> lk(mu_);
  return used_bytes_;
}

uint64_t LogStore::TenantUsedBytes(uint64_t tenant_hash) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = tenant_bytes_.find(tenant_hash);
  return it == tenant_bytes_.end() ? 0 : it->second;
}

size_t LogStore::Count() const {
  std::lock_guard<std::mutex> lk(mu_);
  return index_.size();
}

}  // namespace dfkv
