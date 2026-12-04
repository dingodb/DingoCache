#include "utils/env_parse.h"
#include "cache/disk_slab_store.h"
#include "cache/disk_ring_record.h"

#include "common/config_dump.h"

#ifdef DFKV_WITH_URING
#include <liburing.h>
#endif

#include <fcntl.h>
#include <sys/file.h>
#include <sys/statfs.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <system_error>
#include <sys/stat.h>
#include <sys/mman.h>
#include <vector>

#include "utils/crc32.h"
#include "utils/crc32c.h"
#include "utils/log.h"
#include "utils/net_util.h"
#include "utils/thread_name.h"  // PutU32/PutU64/GetU32/GetU64 (host-endian codec)

namespace fs = std::filesystem;

namespace dfkv {
namespace {
// slots.tbl record flags (rec[9]); unknown bits are ignored by older versions.
constexpr uint8_t kRecFlagPayloadCrc = 0x01;  // bytes 52..55: payload CRC32C
}  // namespace

namespace {
// Production records use only the v3 tenant-scoped native-digest magic. Any
// other nonzero record magic is rejected during rebuild rather than decoded.
constexpr uint32_t kRecMagic = 0x334C5453u;  // "STL3"
constexpr uint32_t kMetaMagic = 0x424C534Du;  // "SLBM"
constexpr uint32_t kFormatVersion = 3;
constexpr uint32_t kInitMagic = 0x49424C53u;  // "SLBI", init-in-progress
constexpr uint32_t kStateMagic = 0x53424C53u;  // "SLBS"
constexpr uint32_t kStateClean = 1;
constexpr uint32_t kStateDirty = 2;
// slab_state record: magic(0) version(4) epoch(8) state(16) boot_id(20..35)
// mount_id(36..43) dir_ino(44..51) zero(52..59) crc(60). The identity fields
// live in bytes that were always zero and CRC-covered, so releases that
// predate them read the record unchanged; what those releases write carries
// no identity, which this one treats as "reset the table".
constexpr size_t kStateBootIdOffset = 20;
constexpr size_t kStateMountIdOffset = 36;
constexpr size_t kStateDirInoOffset = 44;
const std::array<uint8_t, 16> kNoBootId{};

// The kernel's boot id: constant until the next boot, which is exactly the
// lifetime of the page cache.
std::array<uint8_t, 16> ReadBootId() {
  std::array<uint8_t, 16> id{};
  const int fd = ::open("/proc/sys/kernel/random/boot_id", O_RDONLY | O_CLOEXEC);
  if (fd < 0) return id;
  char text[64];
  const ssize_t n = ::read(fd, text, sizeof(text));
  ::close(fd);
  size_t nibbles = 0;
  for (ssize_t i = 0; i < n && nibbles < 32; ++i) {
    const char c = text[i];
    uint8_t value;
    if (c >= '0' && c <= '9') value = static_cast<uint8_t>(c - '0');
    else if (c >= 'a' && c <= 'f') value = static_cast<uint8_t>(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F') value = static_cast<uint8_t>(c - 'A' + 10);
    else continue;  // the dashes and the newline
    id[nibbles / 2] = static_cast<uint8_t>((id[nibbles / 2] << 4) | value);
    ++nibbles;
  }
  if (nibbles != 32) id.fill(0);
  return id;
}

// STATX_MNT_ID_UNIQUE (Linux 6.8): a 64-bit mount id that is never reused
// within a boot, unlike the older mount id. It changes when the filesystem is
// mounted again, which is the one way the page cache can lose record writes
// while the boot id stays the same. 0 = the kernel does not provide it.
// The raw syscall and field offsets keep this independent of libc headers.
uint64_t ReadUniqueMountId(int dir_fd) {
#ifdef SYS_statx
  constexpr unsigned kStatxMntIdUnique = 0x00004000u;
  constexpr size_t kMaskOffset = 0, kMntIdOffset = 144;
  alignas(8) unsigned char stx[256];
  std::memset(stx, 0, sizeof(stx));
  if (::syscall(SYS_statx, dir_fd, "", AT_EMPTY_PATH, kStatxMntIdUnique, stx) != 0)
    return 0;
  uint32_t mask = 0;
  uint64_t mount_id = 0;
  std::memcpy(&mask, stx + kMaskOffset, sizeof(mask));
  std::memcpy(&mount_id, stx + kMntIdOffset, sizeof(mount_id));
  return (mask & kStatxMntIdUnique) != 0 ? mount_id : 0;
#else
  (void)dir_fd;
  return 0;
#endif
}

uint64_t ElapsedUs(std::chrono::steady_clock::time_point from,
                   std::chrono::steady_clock::time_point to) {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(to - from).count());
}

// True only for a slab_state that is readable, intact and says "clean": the
// run that last opened this directory finished Close() with its payloads and
// table synced. Anything else -- missing, short, damaged, dirty -- is false.
bool StateFileSaysClean(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return false;
  uint8_t record[65];
  ssize_t got;
  do {
    got = ::pread(fd, record, sizeof(record), 0);
  } while (got < 0 && errno == EINTR);
  ::close(fd);
  return got == 64 &&
         net::GetU32(reinterpret_cast<char*>(record)) == kStateMagic &&
         net::GetU32(reinterpret_cast<char*>(record) + 4) == kFormatVersion &&
         net::GetU32(reinterpret_cast<char*>(record) + 60) ==
             Crc32(record, 60) &&
         net::GetU32(reinterpret_cast<char*>(record) + 16) == kStateClean;
}

// Filesystems whose file contents, once written, stay with this kernel until
// they reach the disk: the premise of keeping a table after a kill. A network
// or FUSE filesystem buffers in places a local kernel knows nothing about.
bool PageCacheLivesWithKernel(int fd) {
  struct statfs fs_info {};
  if (::fstatfs(fd, &fs_info) != 0) return false;
  switch (static_cast<uint32_t>(fs_info.f_type)) {
    case 0x58465342u:  // xfs
    case 0x0000EF53u:  // ext2/3/4
    case 0x01021994u:  // tmpfs
      return true;
    default:
      return false;
  }
}

// A token directory is usable if it exists and -- unless the caller chose it
// explicitly -- is a tmpfs, i.e. is wiped exactly when the page cache is.
bool TokenDirUsable(const std::string& dir, bool chosen_explicitly) {
  struct stat st {};
  if (::stat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
  if (chosen_explicitly) return true;
  struct statfs fs_info {};
  return ::statfs(dir.c_str(), &fs_info) == 0 &&
         static_cast<uint32_t>(fs_info.f_type) == 0x01021994u;
}

void EncodeEpochState(uint8_t* record, uint32_t state, uint64_t epoch,
                      const std::array<uint8_t, 16>* boot_id,
                      uint64_t mount_id, uint64_t dir_ino) {
  std::memset(record, 0, 64);
  net::PutU32(reinterpret_cast<char*>(record), kStateMagic);
  net::PutU32(reinterpret_cast<char*>(record) + 4, kFormatVersion);
  net::PutU64(reinterpret_cast<char*>(record) + 8, epoch);
  net::PutU32(reinterpret_cast<char*>(record) + 16, state);
  if (boot_id != nullptr) {
    std::memcpy(record + kStateBootIdOffset, boot_id->data(), boot_id->size());
    net::PutU64(reinterpret_cast<char*>(record) + kStateMountIdOffset, mount_id);
    net::PutU64(reinterpret_cast<char*>(record) + kStateDirInoOffset, dir_ino);
  }
  net::PutU32(reinterpret_cast<char*>(record) + 60, Crc32(record, 60));
}

// Token paths a fatal-signal handler unlinks
// (DiskSlabStore::RevokeAllTrustForCrash). state: 0 free, 1 being filled or
// cleared, 2 armed with `path`.
struct CrashSlot {
  std::atomic<int> state{0};
  char path[192];
};
constexpr int kCrashSlots = 256;
CrashSlot g_crash_slots[kCrashSlots];
// Set by the fatal-signal handler: no token may be (re)created any more, even
// by a thread that is still finishing a table sync while the process dies.
std::atomic<bool> g_crashing{false};

int ArmCrashSlot(const std::string& path) {
  if (path.empty() || path.size() >= sizeof(g_crash_slots[0].path)) return -1;
  for (int i = 0; i < kCrashSlots; ++i) {
    int expected = 0;
    if (!g_crash_slots[i].state.compare_exchange_strong(expected, 1)) continue;
    std::memcpy(g_crash_slots[i].path, path.c_str(), path.size() + 1);
    g_crash_slots[i].state.store(2);
    return i;
  }
  return -1;  // more stores than slots: those simply are not marked on a crash
}

void DisarmCrashSlot(int slot) {
  if (slot >= 0) g_crash_slots[slot].state.store(0);
}

// Bound on a re-PUT waiting out a deferred-remove window. The window lasts
// one in-flight read/write of the slot -- I/O time, even for MiB-scale direct
// reads -- so this is generous; but a request-serving thread must never park
// behind a stuck holder, so on expiry the PUT is answered kCacheFull (not
// stored; the store is healthy) instead of blocking forever.
constexpr auto kDeferredRemoveWaitMax = std::chrono::seconds(5);

bool PwriteAll(int fd, const void* buf, size_t n, uint64_t off) {
  const char* p = static_cast<const char*>(buf);
  size_t done = 0;
  while (done < n) {
    ssize_t w = ::pwrite(fd, p + done, n - done, static_cast<off_t>(off + done));
    if (w < 0) { if (errno == EINTR) continue; return false; }
    if (w == 0) { errno = EIO; return false; }
    done += static_cast<size_t>(w);
  }
  return true;
}

bool PreadAll(int fd, void* buf, size_t n, uint64_t off) {
  char* p = static_cast<char*>(buf);
  size_t done = 0;
  while (done < n) {
    ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
    if (r < 0) { if (errno == EINTR) continue; return false; }
    if (r == 0) { errno = EIO; return false; }  // short/EOF
    done += static_cast<size_t>(r);
  }
  return true;
}

#ifdef DFKV_WITH_URING
// Per-thread batched-write submission ring. DiskCacheGroup may invoke batches
// from transient per-disk workers, so thread exit must retire the ring instead
// of leaking its mappings and descriptor.
struct ThreadUring {
  ~ThreadUring() { Reset(); }
  void Reset() noexcept {
    if (ring == nullptr) return;
    io_uring_queue_exit(ring);
    delete ring;
    ring = nullptr;
  }
  io_uring* ring = nullptr;
};
thread_local ThreadUring tls_uring_w;

// Best-effort drain of `outstanding` batch writes the kernel has already
// accepted, after a reap hard failure and BEFORE the ring is retired:
// io_uring_queue_exit does NOT cancel in-flight requests (the contract
// UringReader's Drain documents), so an undrained zombie write keeps
// referencing its caller buffer (RAM arena slot / client recv segment) and
// can land AFTER the flush returned -- by then the failed item's slot may be
// rolled back and reused by a DIFFERENT key (slot payloads carry no CRC;
// write order is the only correctness argument). Each completion is reaped
// with the NON-BLOCKING peek and immediately seen; results are discarded --
// every item of the failed batch is rewritten by the sequential path anyway.
// The test hook, when installed, replaces the peek so a dropped-CQE kernel
// can be simulated. Bounded to ~1 s of 1 ms polls (in-flight NVMe writes
// complete in I/O time; beyond that the kernel has lost the CQEs and grinding
// longer only parks the flush worker). Returns false with CQEs still missing:
// the caller must then fail closed, because a zombie write may still land.
bool DrainBatchWrites(io_uring* ring, size_t outstanding,
                      const std::function<int(void*, void*)>& hook) {
  int polls = 0;
  while (outstanding > 0 && polls < 1000) {
    io_uring_cqe* cqe = nullptr;
    const int prc =
        hook ? hook(ring, &cqe) : io_uring_peek_cqe(ring, &cqe);
    if (prc == 0 && cqe != nullptr) {
      io_uring_cqe_seen(ring, cqe);
      --outstanding;
      continue;
    }
    if (prc != -EAGAIN && prc != -EINTR) break;  // ring itself is dead: stop
    ++polls;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return outstanding == 0;
}
#endif
uint32_t RetainNowS() {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  return static_cast<uint32_t>(
      std::chrono::duration_cast<std::chrono::seconds>(now).count());
}
}  // namespace

uint64_t DiskSlabStore::BlockKeyHash::Seed() noexcept {
  try {
    std::random_device device;
    return (static_cast<uint64_t>(device()) << 32) | device();
  } catch (...) {
    // No entropy source: still differs between processes and runs.
    const int local = 0;
    return static_cast<uint64_t>(
               std::chrono::steady_clock::now().time_since_epoch().count()) ^
           reinterpret_cast<uintptr_t>(&local);
  }
}

DiskSlabStore::DiskSlabStore(Options opt, bool* ok) : opt_(std::move(opt)) {
  const auto open_started = std::chrono::steady_clock::now();
  if (!ValidateOptions()) {
    if (ok) *ok = false;
    return;
  }
  zero_extent_records_.assign(
      static_cast<size_t>(max_slots_per_extent_) * kRecBytes, 0);

  SlabAllocator::Options ao;
  ao.extent_bytes = opt_.extent_bytes;
  ao.num_extents = num_extents_;
  ao.align = static_cast<uint32_t>(opt_.slot_granularity);  // slot_size is a granularity multiple
  ao.max_waste = 0.25;
  // Runtime (re)bind of an extent -- initial, steal, or pool re-bind -- must
  // destroy the previous binding's records BEFORE any new-slot use: a
  // stale-but-CRC-valid record at a slot-grid position the new class never
  // writes would otherwise survive to the next rebuild and resurrect its old
  // key over the new occupant's bytes (cross-class poisoning).
  //
  // The wipe is written here, under the store's and the allocator's locks,
  // before the extent is used; its durability is left to the table syncs
  // that follow anyway (every table_sync_ms, and Close; with table_sync_ms=0
  // only Close syncs, as for record writes). No sync is needed in between,
  // because a table is read back after an unclean exit only by a warm
  // restart, and only under the same boot id and mount: the kernel's page
  // cache then still holds the wipe, in order before every later record
  // write, and that is what the restart reads. A power loss or a kernel crash
  // gives a new boot id, and the table is discarded. A kill in the middle of
  // the wipe leaves what a kill in the middle of any record write leaves.
  // The wipe shares the record writes' remaining exposure, no more: a
  // writeback error before the next table sync while the trust token is
  // held, and a boot-only warm restart across an umount and remount whose
  // writeback failed silently.
  // The inline fdatasync this replaced held every read and write of the disk
  // for about 0.4-1.7 ms per bind, once per extent on a first fill (STO-11).
  ao.on_extent_bind = [this](uint32_t e) {
    if (!MayMutate()) return false;
    if (!PwriteAll(table_fd_, zero_extent_records_.data(),
                   zero_extent_records_.size(), TableOffset(e, 0)))
      return FailMetadata("clear slots.tbl records of a rebound extent");
    bind_wipes_.fetch_add(1, std::memory_order_relaxed);  // the next sync
    if (bind_hook_for_test_) bind_hook_for_test_(e);
    return true;
  };
  ao.on_extent_evict =
      [this](uint32_t extent, uint32_t, uint32_t residents) {
        if (!MayMutate()) return false;
        if (!PwriteAll(table_fd_, zero_extent_records_.data(),
                       zero_extent_records_.size(),
                       TableOffset(extent, 0)))
          return FailMetadata("clear slots.tbl records of an evicted extent");
        record_writes_.fetch_add(std::max<uint32_t>(residents, 1),
                                 std::memory_order_relaxed);
        eviction_record_clears_.fetch_add(residents,
                                          std::memory_order_relaxed);
        watermark_extent_clears_.fetch_add(1,
                                           std::memory_order_relaxed);
        if (watermark_selector_call_)
          watermark_record_clear_bytes_.fetch_add(
              zero_extent_records_.size(), std::memory_order_relaxed);
        return true;
      };
  ao.on_slot_evict = [this](const SlabAllocator::SlotRef& ref) {
    if (!MayMutate()) return false;
    const uint8_t zero[kRecBytes] = {0};
    if (!PwriteAll(table_fd_, zero, sizeof(zero),
                   TableOffset(ref.extent, ref.slot)))
      return FailMetadata("clear the slots.tbl record of an evicted slot");
    record_writes_.fetch_add(1, std::memory_order_relaxed);
    eviction_record_clears_.fetch_add(1, std::memory_order_relaxed);
    if (watermark_selector_call_) {
      watermark_slot_record_clears_.fetch_add(1, std::memory_order_relaxed);
      watermark_record_clear_bytes_.fetch_add(sizeof(zero),
                                              std::memory_order_relaxed);
    }
    return true;
  };
  alloc_ = std::make_unique<SlabAllocator>(ao);

  // Reclaim globally oldest read/write slots toward low water, with bounded
  // victim and scan work per tick. Pins and durable invalidation gate removal.
  // DFKV_SLAB_EVICT_HIGH_PCT / _LOW_PCT (of capacity); high=0 disables.
  auto env_pct = [](const char* name, unsigned dflt) -> unsigned {
    envparse::U64Spec spec;
    spec.fallback = dflt;
    spec.max = 100;
    spec.legacy = envparse::Legacy::kPrefixOrZero;
    spec.representable_max = envparse::kSignedMax;  // read with strtol
    return static_cast<unsigned>(envparse::EnvU64(name, spec));
  };
  const unsigned high_pct = env_pct("DFKV_SLAB_EVICT_HIGH_PCT", 92);
  unsigned low_pct = env_pct("DFKV_SLAB_EVICT_LOW_PCT", 88);
  if (low_pct >= high_pct && high_pct > 0) low_pct = high_pct - 1;
  evict_high_bytes_ = high_pct ? opt_.capacity_bytes / 100 * high_pct : 0;
  evict_low_bytes_ = opt_.capacity_bytes / 100 * low_pct;
  // DFKV_SLAB_EVICT_HEADROOM_BYTES (unset/0 = off) puts the high water at a
  // fixed distance below capacity instead of a share of it, and
  // DFKV_SLAB_EVICT_BAND_BYTES (default a quarter of the headroom) the low
  // water that far below high; when set they take precedence over the
  // percentages. The band is at least one extent (the largest slot, so one
  // drain frees at least one whole slot of any class) and the headroom at
  // least two bands (INFO when a clamp raised either). The headroom is meant
  // to hold back less than the percentages do: if the resolved high is below
  // the percentage high, or below the band (on a small disk the clamps can
  // leave almost nothing), the percentages apply, with a WARN.
  {
    envparse::U64Spec spec;
    spec.legacy = envparse::Legacy::kFull;
    spec.negative = envparse::Negative::kWraps;
    spec.fallback = 0;
    const uint64_t asked = envparse::EnvU64("DFKV_SLAB_EVICT_HEADROOM_BYTES", spec);
    uint64_t applied_headroom = 0, applied_band = 0;
    if (asked != 0) {
      spec.fallback = asked / 4;
      const uint64_t asked_band = envparse::EnvU64("DFKV_SLAB_EVICT_BAND_BYTES", spec);
      const uint64_t band = std::min(std::max<uint64_t>(asked_band, opt_.extent_bytes),
                                     opt_.capacity_bytes);
      const uint64_t headroom = std::max(asked, 2 * band);
      if (band != asked_band || headroom != asked)
        DFKV_LOG_INFO("slab " + opt_.dir + ": eviction band " + std::to_string(band) +
                      " (asked " + std::to_string(asked_band) + ", at least one extent)" +
                      " and headroom " + std::to_string(headroom) + " (asked " +
                      std::to_string(asked) + ", at least two bands)");
      const uint64_t high =
          headroom < opt_.capacity_bytes ? opt_.capacity_bytes - headroom : 0;
      if (high == 0 || high < band || high < evict_high_bytes_) {
        DFKV_LOG_WARN("slab " + opt_.dir + ": DFKV_SLAB_EVICT_HEADROOM_BYTES gives a high "
                      "water of " + std::to_string(high) + " bytes (headroom " +
                      std::to_string(headroom) + ", band " + std::to_string(band) +
                      ", capacity " + std::to_string(opt_.capacity_bytes) +
                      "), below the percentage high of " +
                      std::to_string(evict_high_bytes_) + " or below the band; "
                      "the percentage watermarks apply");
      } else {
        if (high_pct == 0 && std::getenv("DFKV_SLAB_EVICT_HIGH_PCT") != nullptr)
          DFKV_LOG_WARN("slab " + opt_.dir + ": DFKV_SLAB_EVICT_HEADROOM_BYTES turns the "
                        "watermark on despite DFKV_SLAB_EVICT_HIGH_PCT=0");
        evict_high_bytes_ = high;
        evict_low_bytes_ = high - band;
        applied_headroom = headroom;
        applied_band = band;
      }
    }
    // The resolved values (0: the percentages apply); the per-disk high and
    // low bytes are the dfkv_slab_disk_watermark_{high,low}_bytes gauges.
    config_dump::RecordResolved("DFKV_SLAB_EVICT_HEADROOM_BYTES",
                                std::to_string(applied_headroom));
    config_dump::RecordResolved("DFKV_SLAB_EVICT_BAND_BYTES",
                                std::to_string(applied_band));
  }
  {
    envparse::U64Spec spec;
    spec.legacy = envparse::Legacy::kFull;
    spec.negative = envparse::Negative::kWraps;
    spec.fallback = evict_max_victims_per_tick_;
    spec.min = 1;
    spec.max = 1024;
    evict_max_victims_per_tick_ = static_cast<size_t>(
        envparse::EnvU64("DFKV_SLAB_EVICT_MAX_VICTIMS_PER_TICK", spec));
  }
  config_dump::RecordResolved(
      "DFKV_SLAB_EVICT_MAX_VICTIMS_PER_TICK",
      std::to_string(evict_max_victims_per_tick_));
  if (evict_high_bytes_ != 0)
    watermark_evicted_.reserve(evict_max_victims_per_tick_);

  // Retention (minimum lifetime for RETAIN-protected objects). Inert until a
  // client sends kRetain; DFKV_RETAIN_ENABLE=0 makes the node answer kRetain
  // as an unknown op and restores no persisted protection.
  {
    auto env_u32 = [](const char* name, uint32_t dflt, uint32_t lo,
                      uint32_t hi) -> uint32_t {
      envparse::U64Spec spec;
      spec.fallback = dflt;
      spec.min = lo;
      spec.max = hi;
      spec.legacy = envparse::Legacy::kFull;
      spec.negative = envparse::Negative::kWraps;
      return static_cast<uint32_t>(envparse::EnvU64(name, spec));
    };
    SlabAllocator::RetainOptions ro;
    ro.enabled = env_u32("DFKV_RETAIN_ENABLE", 1, 0, 1) == 1;
    ro.max_ttl_s = env_u32("DFKV_RETAIN_MAX_TTL_S", 3600, 1, 7 * 86400);
    const uint32_t pct = env_u32("DFKV_RETAIN_MAX_PCT", 60, 0, 95);
    ro.budget_bytes = opt_.capacity_bytes / 100 * pct;
    ro.class_pct = env_u32("DFKV_RETAIN_MAX_CLASS_PCT", 80, 0, 100);
    ro.persist_min_delta_s =
        env_u32("DFKV_RETAIN_PERSIST_MIN_DELTA_S", 60, 0, 86400);
    retain_enabled_ = ro.enabled;
    retain_max_ttl_s_ = ro.max_ttl_s;
    alloc_->ConfigureRetention(ro, RetainNowS());
    config_dump::RecordResolved("DFKV_RETAIN_ENABLE", ro.enabled ? "1" : "0");
    config_dump::RecordResolved("DFKV_RETAIN_MAX_TTL_S",
                                std::to_string(ro.max_ttl_s));
    config_dump::RecordResolved("DFKV_RETAIN_MAX_PCT", std::to_string(pct));
    config_dump::RecordResolved("DFKV_RETAIN_MAX_CLASS_PCT",
                                std::to_string(ro.class_pct));
    config_dump::RecordResolved("DFKV_RETAIN_PERSIST_MIN_DELTA_S",
                                std::to_string(ro.persist_min_delta_s));
  }

  ok_ = OpenOrInit();
  if (ok_) {
    boot_id_ = opt_.boot_id ? *opt_.boot_id : ReadBootId();
    mount_id_ = opt_.mount_id ? *opt_.mount_id : ReadUniqueMountId(dir_fd_);
    const bool explicit_dir = !opt_.trust_token_dir.empty();
    const std::string token_dir =
        explicit_dir ? opt_.trust_token_dir : std::string("/dev/shm");
    if (TokenDirUsable(token_dir, explicit_dir)) {
      char name[80];
      std::snprintf(name, sizeof(name), "/dfkv-slab-trusted.%llx.%llx",
                    static_cast<unsigned long long>(dir_dev_),
                    static_cast<unsigned long long>(dir_ino_));
      token_path_ = token_dir + name;
    }
  }
  if (ok_) ok_ = unclean_start_ ? RecoverUnclean() : Rebuild();
  // Everything a first initialization created is in place and slab_state is
  // durable: the marker's job is done, whether or not this run goes on to
  // serve.
  if (ok_) ok_ = ClearInitMarker();
  if (ok_) {
    // Only direct mode allocates extents at open, so only there is there
    // something to say about allocations left out.
    char allocation[64] = "";
    if (!extent_dio_fds_.empty())
      std::snprintf(allocation, sizeof(allocation),
                    ", allocation skipped for %u of %u",
                    open_fallocate_skipped_, num_extents_);
    char text[256];
    std::snprintf(
        text, sizeof(text),
        ": opened in %.1f ms, %llu objects restored (extents %.1f ms%s; "
        "table scan %.1f ms; restore %.1f ms)",
        ElapsedUs(open_started, std::chrono::steady_clock::now()) / 1000.0,
        static_cast<unsigned long long>(table_rebuilt_),
        open_extents_us_ / 1000.0, allocation, open_scan_us_ / 1000.0,
        open_restore_us_ / 1000.0);
    DFKV_LOG_INFO("slab " + opt_.dir + text);
  }
  // Batched-write submit path (io_uring). Only meaningful with a DFKV_WITH_URING
  // build AND direct mode; DFKV_SLAB_URING_WRITE=0 is the kill switch.
#ifdef DFKV_WITH_URING
  {
    uring_write_enabled_ = envparse::EnvSwitch(
        "DFKV_SLAB_URING_WRITE", true, envparse::OffWhen::kStartsWithZero);
    config_dump::RecordResolved("DFKV_SLAB_URING_WRITE",
                                uring_write_enabled_ ? "on" : "off");
  }
#endif
  // Up to here nothing the previous run left has been changed, apart from
  // what an open always may do again (allocate missing blocks, clear records
  // that fail their checks): the state file is as found. A store found clean
  // stays that way until Activate(), so a process that is killed before it
  // serves costs nothing. A store found dirty has just been recovered or
  // reset, which rewrote the state and took the previous run's token away;
  // nothing is gained by leaving it without a token of its own, so it is
  // activated at once, as it always was.
  if (ok_ && (!opt_.defer_activation || unclean_start_)) Activate();
  if (ok) *ok = Healthy();
}

bool DiskSlabStore::Activate() {
  if (activated_.load(std::memory_order_acquire)) return Healthy();
  if (!Healthy() || closed_) return false;
  // Durably dirty first (MarkDirtyEpoch syncs the state file), and only then
  // anything that can change the table or the extents: the two threads below
  // and, through `activated_`, every operation.
  if (!MarkDirtyEpoch()) {
    ok_ = false;
    return false;
  }
  activated_.store(true, std::memory_order_release);
  if (opt_.table_sync_ms > 0 &&
      !StartThread(&sync_thread_, 1, "slab-sync", [this] {
      NameThisThread("slab-sync");
      std::unique_lock<std::mutex> lk(sync_mu_);
      for (;;) {
        sync_cv_.wait_for(lk, std::chrono::milliseconds(opt_.table_sync_ms),
                          [this] { return sync_stop_; });
        if (sync_stop_) return;
        const uint64_t seen = TableWriteStamp();
        if (seen == synced_marker_) continue;
        lk.unlock();
        const bool synced = SyncTable(seen);
        lk.lock();
        if (!synced) return;
      }
    }))
    return false;
  if (opt_.reclaim_interval_ms > 0 &&
      !StartThread(&reclaim_thread_, 2, "slab-reclaim", [this] {
      NameThisThread("slab-reclaim");
      std::unique_lock<std::mutex> lk(reclaim_mu_);
      for (;;) {
        reclaim_cv_.wait_for(lk, std::chrono::milliseconds(opt_.reclaim_interval_ms),
                             [this] { return reclaim_stop_; });
        if (reclaim_stop_) return;
        lk.unlock();
        ReclaimTick();
        lk.lock();
      }
    })) {
    StopThreads();
    return false;
  }
  return true;
}

// A refused thread (std::system_error, e.g. EAGAIN at the process or cgroup
// thread limit) must not escape: thrown from the constructor's activation it
// would leave a joinable sync_thread_ behind (std::terminate) or skip the
// destructor that closes the descriptors and releases the directory lock.
// The store fails instead. It is dirty by now, so the next start treats this
// one as an unclean exit, as it would a crash.
template <typename Body>
bool DiskSlabStore::StartThread(std::thread* thread, int which,
                                const char* name, Body body) {
  try {
    if (opt_.fail_thread_start_for_test == which)
      throw std::system_error(
          std::make_error_code(std::errc::resource_unavailable_try_again));
    *thread = std::thread(std::move(body));
    return true;
  } catch (const std::system_error& e) {
    ok_ = false;
    SetStartupError(std::string("cannot start the ") + name +
                    " thread: " + e.what());
    DFKV_LOG_ERROR("slab " + opt_.dir + ": " + startup_error_);
    return false;
  }
}

// Stops and joins whichever background threads run (Close() and a failed
// Activate()).
void DiskSlabStore::StopThreads() {
  if (reclaim_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(reclaim_mu_);
      reclaim_stop_ = true;
    }
    reclaim_cv_.notify_all();
    reclaim_thread_.join();
  }
  if (sync_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(sync_mu_);
      sync_stop_ = true;
    }
    sync_cv_.notify_all();
    sync_thread_.join();
  }
}

DiskSlabStore::~DiskSlabStore() {
  Close();
  DisarmCrashSlot(crash_slot_);  // still armed if Close() found writers
  for (int fd : extent_fds_)
    if (fd >= 0) ::close(fd);
  for (int fd : extent_dio_fds_)
    if (fd >= 0) ::close(fd);
  if (table_fd_ >= 0) ::close(table_fd_);
  if (state_fd_ >= 0) ::close(state_fd_);
  if (dir_fd_ >= 0) ::close(dir_fd_);  // releases the directory lock, last
}

bool DiskSlabStore::Close() {
  if (closed_) return closed_clean_;
  closed_ = true;
  StopThreads();
  if (!activated_.load(std::memory_order_acquire)) {
    // Never activated: this run changed nothing a previous run left, wrote
    // no state and holds no token, so there is nothing to record. What the
    // open itself may have written (a first initialization, cleared records)
    // is made durable; the state file stays byte for byte as found, which is
    // clean -- a store found dirty is activated by its open.
    closed_clean_ = Healthy() && SyncPayloads() &&
                    (::fdatasync(table_fd_) == 0 ||
                     FailMetadata("sync slots.tbl of a store that never served"));
    return closed_clean_;
  }
  bool clean = Healthy();
  // Extents only hold dirty pages if this run wrote payloads buffered; then
  // their sync can consume a writeback error just as the table's can.
  if (clean && buffered_payload_written_.load(std::memory_order_acquire))
    RevokeTrust(/*forfeit=*/true, /*withdraw=*/true);
  if (clean) clean = SyncPayloads();
  if (clean)
    clean = SyncTable(TableWriteStamp());
  // A store that failed makes sure its token is gone (and retries a revoke
  // that did not work the first time).
  // Only a run that got as far as recording its identity may touch the
  // state: a start that failed on a clean state leaves it as it found it.
  if (!Healthy())
    RevokeTrust(/*forfeit=*/true,
                /*withdraw=*/identity_recorded_.load(std::memory_order_acquire));
  // A clean state promises the next start that no payload write of this run
  // is still on its way: that start then opens the extents without the
  // fallocate that would wait for one. A caller that has not stopped its
  // writers gets a dirty state instead, as if the process had been killed.
  const uint32_t writers = payload_writers_.load();
  const bool writers_remain = clean && writers != 0;
  if (writers_remain) {
    DFKV_LOG_WARN("slab " + opt_.dir + ": closed with " +
                  std::to_string(writers) +
                  " payload write call(s) still in flight; not recording a "
                  "clean shutdown, the next start treats it as an unclean "
                  "exit");
    clean = false;
  }
  // From here a crash no longer touches the token: the table and payloads are
  // synced, so whichever state ends up on disk is true. Not so with writers
  // still running: the state stays dirty and they go on changing the store,
  // so a fatal signal must still be able to take the token back. That slot
  // is released by the destructor.
  if (!writers_remain) {
    DisarmCrashSlot(crash_slot_);
    crash_slot_ = -1;
  }
  // A clean start needs no token. The state is clean now and stays so: a
  // token that will not go away is harmless, the next run has another epoch.
  if (clean && MarkCleanEpoch()) {
    RevokeTrust(/*forfeit=*/true, /*withdraw=*/false);
    closed_clean_ = true;
  }
  // The descriptors, and with them the directory lock, stay until the
  // destructor: nothing else may open this directory while the object lives.
  return closed_clean_;
}

bool DiskSlabStore::SetStartupError(std::string error) {
  if (startup_error_.empty()) startup_error_ = std::move(error);
  return false;
}

bool DiskSlabStore::SetStartupErrno(std::string error, int saved_errno) {
  error += ": " + std::error_code(saved_errno, std::generic_category()).message() +
           " (errno " + std::to_string(saved_errno) + ")";
  if (saved_errno == EMFILE)
    error += "; raise the process soft RLIMIT_NOFILE (systemd LimitNOFILE) "
             "above the resident extent descriptor count";
  return SetStartupError(std::move(error));
}

bool DiskSlabStore::ClearInitMarker() {
  if (!initializing_) return true;
  const fs::path marker = fs::path(opt_.dir) / "slab_initializing";
  if (::unlink(marker.c_str()) != 0)
    return SetStartupErrno("cannot remove slab initialization marker", errno);
  int dfd = ::open(opt_.dir.c_str(), O_RDONLY | O_DIRECTORY);
  if (dfd < 0) return SetStartupErrno("cannot open cache directory for sync", errno);
  const int rc = ::fsync(dfd);
  const int saved_errno = errno;
  ::close(dfd);
  if (rc != 0)
    return SetStartupErrno("cannot sync cache directory after initialization",
                           saved_errno);
  initializing_ = false;
  return true;
}

bool DiskSlabStore::ValidateOptions() {
  if (opt_.dir.empty()) return SetStartupError("cache directory is empty");
  if (opt_.capacity_bytes == 0)
    return SetStartupError("capacity_bytes must be non-zero");
  if (opt_.extent_bytes == 0 ||
      opt_.extent_bytes > std::numeric_limits<uint32_t>::max())
    return SetStartupError("extent_bytes must fit uint32 and be non-zero");
  if (opt_.slot_granularity < 4096 ||
      opt_.slot_granularity > std::numeric_limits<uint32_t>::max() ||
      (opt_.slot_granularity % 4096) != 0)
    return SetStartupError(
        "slot_granularity must be a non-zero 4 KiB multiple fitting uint32");
  if ((opt_.extent_bytes % opt_.slot_granularity) != 0)
    return SetStartupError(
        "extent_bytes must be divisible by slot_granularity");
  if (opt_.capacity_bytes < opt_.extent_bytes ||
      (opt_.capacity_bytes % opt_.extent_bytes) != 0)
    return SetStartupError(
        "capacity_bytes must be an exact positive multiple of extent_bytes");

  const uint64_t extents = opt_.capacity_bytes / opt_.extent_bytes;
  const uint64_t slots = opt_.extent_bytes / opt_.slot_granularity;
  if (extents > std::numeric_limits<uint32_t>::max() || slots == 0 ||
      slots > std::numeric_limits<uint32_t>::max())
    return SetStartupError("slab geometry exceeds uint32 limits");
  if (extents > static_cast<uint64_t>(
                    std::numeric_limits<off_t>::max()) /
                    slots / kRecBytes)
    return SetStartupError("slots.tbl geometry exceeds off_t");

  num_extents_ = static_cast<uint32_t>(extents);
  max_slots_per_extent_ = static_cast<uint32_t>(slots);
  return true;
}

bool DiskSlabStore::OpenOrInit() {
  std::error_code ec;
  const fs::path root(opt_.dir);
  const fs::path extents_dir = root / "extents";
  fs::create_directories(root, ec);
  if (ec) return SetStartupError("cannot create cache directory: " + ec.message());
  ec.clear();
  if (!fs::is_directory(root, ec) || ec)
    return SetStartupError("cannot access cache directory: " + ec.message());
  if (!LockDirectory()) return false;

  const std::string meta_path = (root / "slab_meta").string();
  const std::string tbl_path = (root / "slots.tbl").string();
  const std::string marker_path = (root / "slab_initializing").string();
  const uint64_t tbl_bytes =
      static_cast<uint64_t>(num_extents_) * max_slots_per_extent_ * kRecBytes;
  uint8_t expected_meta[64] = {0};
  net::PutU32(reinterpret_cast<char*>(expected_meta), kMetaMagic);
  net::PutU32(reinterpret_cast<char*>(expected_meta) + 4, kFormatVersion);
  net::PutU64(reinterpret_cast<char*>(expected_meta) + 8, opt_.extent_bytes);
  net::PutU64(reinterpret_cast<char*>(expected_meta) + 16, opt_.slot_granularity);
  net::PutU32(reinterpret_cast<char*>(expected_meta) + 24, num_extents_);
  uint8_t marker_record[64];
  std::memcpy(marker_record, expected_meta, sizeof(marker_record));
  net::PutU32(reinterpret_cast<char*>(marker_record), kInitMagic);

  int marker_fd = ::open(marker_path.c_str(), O_RDONLY | O_NOFOLLOW);
  if (marker_fd >= 0) {
    uint8_t persisted[64];
    struct stat st {};
    if (::fstat(marker_fd, &st) != 0) {
      const int saved_errno = errno;
      ::close(marker_fd);
      return SetStartupErrno("cannot inspect slab initialization marker", saved_errno);
    }
    if (!S_ISREG(st.st_mode) ||
        st.st_size != static_cast<off_t>(sizeof(persisted))) {
      ::close(marker_fd);
      return SetStartupError("slab initialization marker size/type invalid");
    }
    const bool read_ok = PreadAll(marker_fd, persisted, sizeof(persisted), 0);
    const int read_errno = errno;
    ::close(marker_fd);
    if (!read_ok)
      return SetStartupErrno("cannot read slab initialization marker", read_errno);
    if (std::memcmp(persisted, marker_record, sizeof(persisted)) != 0)
      return SetStartupError("slab initialization marker geometry mismatch");
    initializing_ = true;
  } else if (errno != ENOENT) {
    return SetStartupErrno("cannot open slab initialization marker", errno);
  }

  // Only a marker created before any layout file can distinguish an interrupted
  // first initialization from a pre-epoch populated store whose state is missing.
  // A marker never survives into request serving; slab_state is persisted first.
  int state_check = ::open((root / "slab_state").c_str(), O_RDONLY | O_NOFOLLOW);
  const bool state_exists = state_check >= 0;
  if (state_exists) ::close(state_check);
  else if (errno != ENOENT)
    return SetStartupErrno("cannot inspect slab_state", errno);
  const bool resume = initializing_ && !state_exists;
  if (resume) {
    if (fs::symlink_status(root, ec).type() != fs::file_type::directory || ec)
      return SetStartupError("cannot safely resume through cache directory symlink");
    ec.clear();
    for (fs::directory_iterator it(root, ec), end; !ec && it != end;
         it.increment(ec)) {
      const auto name = it->path().filename().string();
      if (name != "slab_initializing" && name != "slab_meta" &&
          name != "slots.tbl" && name != "extents" &&
          !IsDiskRingRecordName(name))
        return SetStartupError("cannot resume incomplete slab: unexpected file " + name);
    }
    if (ec) return SetStartupError("cannot inspect cache directory: " + ec.message());
    ec.clear();
    const auto type = fs::symlink_status(extents_dir, ec).type();
    if (type != fs::file_type::not_found && type != fs::file_type::directory)
      return SetStartupError("cannot resume incomplete slab: extents is not a directory");
    if (ec && ec != std::errc::no_such_file_or_directory)
      return SetStartupError("cannot inspect extents directory: " + ec.message());
    ec.clear();
    if (type == fs::file_type::directory) {
      for (fs::directory_iterator it(extents_dir, ec), end; !ec && it != end;
           it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.size() < 6 || name.size() > 11 || name[0] != 'E')
          return SetStartupError("cannot resume incomplete slab: unexpected extent " +
                                 name);
        uint32_t index = 0;
        const auto [parse_end, parse_error] =
            std::from_chars(name.data() + 1, name.data() + name.size(), index);
        if (parse_error != std::errc{} ||
            parse_end != name.data() + name.size())
          return SetStartupError("cannot resume incomplete slab: unexpected extent " +
                                 name);
        char canonical[32];
        std::snprintf(canonical, sizeof(canonical), "E%05u", index);
        if (index >= num_extents_ || name != canonical)
          return SetStartupError("cannot resume incomplete slab: unexpected extent " +
                                 name);
        struct stat st {};
        if (::lstat(it->path().c_str(), &st) != 0)
          return SetStartupErrno("cannot inspect extent " + name, errno);
        if (!S_ISREG(st.st_mode) ||
            st.st_size != static_cast<off_t>(opt_.extent_bytes))
          return SetStartupError("cannot resume incomplete slab: extent size/type "
                                 "differs from geometry: " + name);
      }
      if (ec) return SetStartupError("cannot inspect extents: " + ec.message());
    }
  }

  uint8_t meta[64];
  bool fresh = false;
  int mfd = ::open(meta_path.c_str(), O_RDONLY | (resume ? O_NOFOLLOW : 0));
  if (mfd >= 0) {
    struct stat st {};
    if (::fstat(mfd, &st) != 0) {
      const int saved_errno = errno;
      ::close(mfd);
      return SetStartupErrno("cannot inspect slab_meta", saved_errno);
    }
    if (!S_ISREG(st.st_mode) ||
        st.st_size != static_cast<off_t>(sizeof(meta))) {
      ::close(mfd);
      return SetStartupError("slab_meta size/type invalid (truncated or unknown)");
    }
    const bool read_ok = PreadAll(mfd, meta, sizeof(meta), 0);
    const int read_errno = errno;
    ::close(mfd);
    if (!read_ok) return SetStartupErrno("cannot read slab_meta", read_errno);
    if (net::GetU32(reinterpret_cast<char*>(meta)) != kMetaMagic)
      return SetStartupError("slab_meta magic mismatch");
    if (std::memcmp(meta, expected_meta, 28) != 0)
      return SetStartupError("existing slab layout differs from requested geometry");
    if (!resume) {
      ec.clear();
      if (!fs::is_directory(extents_dir, ec) || ec)
        return SetStartupError("extents directory is missing or unreadable: " +
                               ec.message());
    }
  } else {
    const int saved_errno = errno;
    if (saved_errno != ENOENT)
      return SetStartupErrno("cannot open slab_meta", saved_errno);
    if (state_exists)
      return SetStartupError("slab_meta missing from an existing store; no automatic "
                             "reinitialization");
    fresh = true;
    if (!initializing_) {
      for (fs::directory_iterator root_it(root, ec), end; !ec && root_it != end;
           root_it.increment(ec)) {
        if (!IsDiskRingRecordName(root_it->path().filename().string()))
          return SetStartupError(
              "cache directory contains a different or incomplete store layout; "
              "inspect the files, do not delete existing data automatically");
      }
      if (ec) return SetStartupError("cannot inspect cache directory: " + ec.message());
      int fd = ::open(marker_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW,
                      0644);
      if (fd < 0)
        return SetStartupErrno("cannot create slab initialization marker", errno);
      const bool wrote = PwriteAll(fd, marker_record, sizeof(marker_record), 0) &&
                         ::fdatasync(fd) == 0;
      const int write_errno = errno;
      ::close(fd);
      if (!wrote)
        return SetStartupErrno("cannot persist slab initialization marker", write_errno);
      initializing_ = true;
      int dfd = ::open(root.c_str(), O_RDONLY | O_DIRECTORY);
      if (dfd < 0) return SetStartupErrno("cannot open cache directory for sync", errno);
      const int rc = ::fsync(dfd);
      const int sync_errno = errno;
      ::close(dfd);
      if (rc != 0)
        return SetStartupErrno("cannot sync slab initialization marker", sync_errno);
    }
  }

  if (resume) {
    // No request can run before slab_state exists. A nonzero table proves this
    // is not a pristine initialization, even if a marker happens to be present.
    table_fd_ = ::open(tbl_path.c_str(), O_RDWR | O_NOFOLLOW);
    if (table_fd_ < 0 && errno != ENOENT)
      return SetStartupErrno("cannot open incomplete slots.tbl", errno);
    if (table_fd_ >= 0) {
      struct stat st {};
      if (::fstat(table_fd_, &st) != 0)
        return SetStartupErrno("cannot inspect incomplete slots.tbl", errno);
      if (!S_ISREG(st.st_mode) || st.st_size != static_cast<off_t>(tbl_bytes))
        return SetStartupError("cannot resume incomplete slab: slots.tbl size/type "
                               "differs from geometry");
      char chunk[4096];
      for (uint64_t off = 0; off < tbl_bytes; off += sizeof(chunk)) {
        const size_t n = std::min<uint64_t>(sizeof(chunk), tbl_bytes - off);
        if (!PreadAll(table_fd_, chunk, n, off))
          return SetStartupErrno("cannot read incomplete slots.tbl", errno);
        if (std::any_of(chunk, chunk + n, [](char c) { return c != 0; }))
          return SetStartupError("cannot resume incomplete slab: slots.tbl contains "
                                 "data; preserve the existing store");
      }
    }
  }
  if (table_fd_ < 0 && initializing_ && !state_exists) {
    table_fd_ = ::open(tbl_path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW,
                       0644);
    if (table_fd_ < 0) return SetStartupErrno("cannot create slots.tbl", errno);
    if (::ftruncate(table_fd_, static_cast<off_t>(tbl_bytes)) != 0)
      return SetStartupErrno("cannot size slots.tbl", errno);
    if (::fdatasync(table_fd_) != 0)
      return SetStartupErrno("cannot persist slots.tbl", errno);
  } else if (table_fd_ < 0) {
    table_fd_ = ::open(tbl_path.c_str(), O_RDWR);
    if (table_fd_ < 0) return SetStartupErrno("cannot open slots.tbl", errno);
    struct stat st {};
    if (::fstat(table_fd_, &st) != 0)
      return SetStartupErrno("cannot inspect slots.tbl", errno);
    if (st.st_size != static_cast<off_t>(tbl_bytes))
      return SetStartupError("slots.tbl size differs from slab geometry");
  }
  // Fresh or resumed initialisation: nothing is in the table yet.
  if (!ReserveTable(tbl_bytes, /*creating=*/initializing_ && !state_exists))
    return false;
  if (fresh) {
    int wfd = ::open(meta_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW,
                     0644);
    if (wfd < 0) return SetStartupErrno("cannot create slab_meta", errno);
    const bool meta_ok = PwriteAll(wfd, expected_meta, sizeof(expected_meta), 0) &&
                         ::fdatasync(wfd) == 0;
    const int saved_errno = errno;
    ::close(wfd);
    if (!meta_ok) return SetStartupErrno("cannot persist slab_meta", saved_errno);
  }
  if (initializing_ && !state_exists) {
    ec.clear();
    fs::create_directories(extents_dir, ec);
    if (ec) return SetStartupError("cannot create extents directory: " + ec.message());
  }

  // Whether the per-extent fallocate below may be left out; see there. The
  // directory lock makes this answer the one OpenEpochState reads afterwards:
  // only the lock holder writes slab_state.
  const bool closed_clean = !fresh && !resume && dir_locked_ &&
                            StateFileSaysClean((root / "slab_state").string());
  const auto extents_started = std::chrono::steady_clock::now();

  // Open every extent file once and keep its descriptor resident.
  extent_fds_.assign(num_extents_, -1);
  if (opt_.direct_writes) extent_dio_fds_.assign(num_extents_, -1);
  for (uint32_t e = 0; e < num_extents_; ++e) {
    char name[32];
    std::snprintf(name, sizeof(name), "E%05u", e);
    const std::string ep = (extents_dir / name).string();
    int fd = ::open(ep.c_str(), O_RDWR | (resume ? O_NOFOLLOW : 0));
    bool created = false;
    if (fd < 0 && (fresh || resume) && errno == ENOENT) {
      fd = ::open(ep.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW, 0644);
      created = fd >= 0;
    }
    if (fd < 0) return SetStartupErrno("cannot open extent " + ep, errno);
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
      const int saved_errno = errno;
      ::close(fd);
      return SetStartupErrno("cannot inspect extent " + ep, saved_errno);
    }
    if (!S_ISREG(st.st_mode)) {
      ::close(fd);
      return SetStartupError("extent is not a regular file: " + ep);
    }
    if (created && ::ftruncate(fd, static_cast<off_t>(opt_.extent_bytes)) != 0) {
      const int saved_errno = errno;
      ::close(fd);
      return SetStartupErrno("cannot size extent " + ep, saved_errno);
    }
    if (!created && st.st_size != static_cast<off_t>(opt_.extent_bytes)) {
      ::close(fd);
      return SetStartupError("extent size differs from slab geometry: " + ep);
    }
    // Materialize each fresh extent idempotently. Direct overwrites of allocated
    // unwritten ranges parallelize on XFS; allocating writes into ftruncate
    // holes serialize on the exclusive inode lock (measured 4.2 vs 2.0 GB/s at
    // 8 writers).
    // This call does a second job, on every start: XFS and ext4 wait in
    // fallocate for the file's in-flight direct I/O. io_uring writes of a
    // killed predecessor can outlive its descriptors (and so the directory
    // lock); nothing of theirs may land after this run starts reusing slots
    // in a table it kept. Do not make this conditional on the extent being
    // new without putting another barrier in its place.
    //
    // The one case in which neither job exists, and the call is left out
    // (on XFS it costs a transaction per extent file even when it allocates
    // nothing; with thousands of extents that was a third of a disk's open
    // time): the previous run closed clean AND the file already has every
    // block. Close() runs after the callers have stopped writing, and inside
    // the store every io_uring write is reaped by the batch that submitted
    // it; a batch that cannot reap fails the store, which then never records
    // a clean close; and Close() itself refuses to record clean while a
    // payload write is in flight. So a clean state leaves no direct I/O to
    // wait for. After an unclean exit the call always runs, whether the table
    // is kept or reset.
    //
    // st_blocks is a count, not a map of holes: metadata blocks and
    // preallocation rounding count too, so a file with a hole smaller than
    // that passes. The cost is direct writes that allocate into the hole
    // (slower; on a full filesystem a failed PUT), never a wrong read: the
    // barrier above depends on the clean close alone.
    const bool fully_allocated =
        !created && static_cast<uint64_t>(st.st_blocks) * 512 >=
                        static_cast<uint64_t>(st.st_size);
    if (opt_.direct_writes && !extent_dio_fds_.empty()) {
      if (closed_clean && fully_allocated) {
        ++open_fallocate_skipped_;
      } else if (::fallocate(fd, 0, 0, static_cast<off_t>(opt_.extent_bytes)) !=
                     0 &&
                 errno != EOPNOTSUPP && errno != ENOSYS && errno != EINVAL) {
        const int saved_errno = errno;
        ::close(fd);
        return SetStartupErrno("cannot materialize extent " + ep, saved_errno);
      }
    }
    extent_fds_[e] = fd;
    if (opt_.direct_writes && !extent_dio_fds_.empty()) {
      // O_RDWR because this descriptor serves direct writes and aligned
      // RangeDirect/prepared reads. If the filesystem rejects O_DIRECT (for
      // example tmpfs), demote the whole store to buffered I/O; callers observe
      // the resolved mode through DirectWritesActive().
      int dfd = ::open(ep.c_str(), O_RDWR | O_DIRECT);
      if (dfd < 0) {
        const int saved_errno = errno;
        if (saved_errno != EINVAL && saved_errno != EOPNOTSUPP &&
            saved_errno != ENOSYS)
          return SetStartupErrno("cannot open direct extent " + ep,
                                 saved_errno);
        for (int direct_fd : extent_dio_fds_)
          if (direct_fd >= 0) ::close(direct_fd);
        extent_dio_fds_.clear();
      } else {
        extent_dio_fds_[e] = dfd;
      }
    }
  }
  open_extents_us_ =
      ElapsedUs(extents_started, std::chrono::steady_clock::now());
  return OpenEpochState(fresh || resume);
}

// Gives slots.tbl every block it will ever need.
//
// The table is created with ftruncate and written through the page cache, so
// without this its blocks are allocated as slots are first used -- at a time
// when the filesystem may have filled up. A record write that then fails with
// ENOSPC fails the store for good (FailMetadata). With the table reserved, a
// record write needs no new block once the store is up. Checked on every
// open, not only at creation: a table written by an earlier release is
// sparse.
//
// No room for a table that is being created is a startup error: nothing is
// lost by refusing, and the alternative is a store that fails later. No room
// to complete an existing table is not: that directory served until now and
// holds a cache, so it keeps starting with the lazy allocation it had, and
// says at every start how much is missing.
//
// Mode 0 keeps the file's size and content: ranges never written still read
// as zeros, which is what Rebuild's scan relies on -- not on their being
// holes. Whether SEEK_DATA skips them only decides how much of an empty table
// the scan reads. Measured: xfs reports allocated but unwritten ranges as
// holes as long as they are not in the page cache, so the scan of a mostly
// empty table costs what it cost on a sparse one. tmpfs does the same after
// one fallocate, but a second one over the same pages turns them into data
// (the scan then reads the whole table, 0.2 s per GiB). That, and not the
// cost of the call, is why a table that already has its blocks is left alone.
//
// st_blocks is a count, not a map of holes (see the extents in OpenOrInit):
// a table with a hole smaller than the filesystem's rounding passes, and
// keeps the old exposure for the slots in that hole.
//
// A filesystem without fallocate keeps the lazy allocation it had before.
bool DiskSlabStore::ReserveTable(uint64_t bytes, bool creating) {
  struct stat before {};
  if (::fstat(table_fd_, &before) != 0)
    return SetStartupErrno("cannot inspect slots.tbl", errno);
  const uint64_t had = static_cast<uint64_t>(before.st_blocks) * 512;
  if (had >= bytes) return true;
  int rc;
  do {
    rc = opt_.table_allocate_for_test
             ? opt_.table_allocate_for_test(table_fd_, bytes)
             : ::fallocate(table_fd_, 0, 0, static_cast<off_t>(bytes));
  } while (rc != 0 && errno == EINTR);
  if (rc != 0) {
    const int saved_errno = errno;
    if (saved_errno == EOPNOTSUPP || saved_errno == ENOSYS ||
        saved_errno == EINVAL) {
      DFKV_LOG_WARN("slab " + opt_.dir +
                    ": the filesystem cannot preallocate slots.tbl; its "
                    "blocks are allocated as slots are first used, and the "
                    "store fails if the filesystem is full by then");
      return true;
    }
    if (!creating && (saved_errno == ENOSPC || saved_errno == EDQUOT)) {
      DFKV_LOG_WARN(
          "slab " + opt_.dir + ": no room to reserve slots.tbl, " +
          std::to_string(bytes - had) + " of " + std::to_string(bytes) +
          " bytes are not allocated (errno " + std::to_string(saved_errno) +
          "). The store starts as it did before; it fails for good if the "
          "filesystem is full when a new extent is first used. Free that "
          "much space on the cache filesystem and restart.");
      return true;
    }
    return SetStartupErrno(
        "cannot reserve " + std::to_string(bytes) +
            " bytes for slots.tbl (the cache filesystem needs room for the "
            "slot table in addition to the extents)",
        saved_errno);
  }
  struct stat after {};
  if (::fstat(table_fd_, &after) != 0)
    return SetStartupErrno("cannot inspect slots.tbl", errno);
  if (static_cast<uint64_t>(after.st_blocks) * 512 >= bytes) {
    DFKV_LOG_INFO("slab " + opt_.dir + ": reserved slots.tbl, " +
                  std::to_string(bytes) + " bytes (" + std::to_string(had) +
                  " were allocated)");
  } else {
    DFKV_LOG_WARN(
        "slab " + opt_.dir + ": the filesystem accepted the reservation of "
        "slots.tbl but shows " +
        std::to_string(static_cast<uint64_t>(after.st_blocks) * 512) + " of " +
        std::to_string(bytes) +
        " bytes allocated; its blocks may still be allocated as slots are "
        "first used");
  }
  return true;
}

bool DiskSlabStore::WriteEpochState(uint32_t state, uint64_t epoch,
                                    bool with_identity) {
  if (state_fd_ < 0) return false;
  uint8_t record[64];
  EncodeEpochState(record, state, epoch, with_identity ? &boot_id_ : nullptr,
                   mount_id_, dir_ino_);
  std::lock_guard<std::mutex> lk(state_mu_);
  return PwriteAll(state_fd_, record, sizeof(record), 0) &&
         ::fdatasync(state_fd_) == 0;
}

// The trust token: an 8-byte file on a tmpfs, named after the directory,
// holding the epoch of the run that vouches for the table. Keeping a table
// requires the token of the run that wrote the dirty state. It is granted once
// the table has been rebuilt and the identity is durable, and taken back
// - when a metadata operation fails: what the page cache holds may no longer
//   match the disk, and the kernel reports a writeback error only once;
// - around every sync of the table, for the same reason: a process killed
//   inside fdatasync consumes the error without ever seeing it;
// - when a start begins to keep a table, until that recovery is complete;
// - by the server's fatal-signal handler.
// A tmpfs is wiped exactly when the page cache is, and does not depend on the
// cache disk. Because the token must be PRESENT, losing the tmpfs contents for
// any reason (a private /dev/shm of a recreated container, a cleanup) only
// ever costs a reset.
bool DiskSlabStore::GrantTrust() {
  std::lock_guard<std::mutex> lk(trust_mu_);
  if (token_path_.empty() || trust_forfeited_ || table_syncs_in_flight_ > 0 ||
      g_crashing.load())
    return false;
  // Always a file of our own making: whatever sits at the path goes first, and
  // O_EXCL refuses anything that could not be removed.
  ::unlink(token_path_.c_str());
  const int fd = ::open(token_path_.c_str(),
                        O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC,
                        0600);
  bool written = false;
  if (fd >= 0) {
    char epoch[8];
    net::PutU64(epoch, run_epoch_);
    written = PwriteAll(fd, epoch, sizeof(epoch), 0);
    ::close(fd);
  }
  // The handler sets the flag before it unlinks, so whichever of the two ran
  // last, the token is gone.
  if (fd >= 0 && (!written || g_crashing.load())) {
    ::unlink(token_path_.c_str());
    written = false;
  }
  if (!written && !trust_failure_logged_) {
    trust_failure_logged_ = true;
    DFKV_LOG_WARN("slab " + opt_.dir + ": cannot create the trust token " +
                  token_path_ + " (" + std::strerror(errno) +
                  "); an unclean exit of this run will reset the cache");
  }
  trust_token_held_ = written;
  return written;
}

bool DiskSlabStore::RevokeTrust(bool forfeit, bool withdraw_identity_if_stuck) {
  std::lock_guard<std::mutex> lk(trust_mu_);
  return RevokeTrustLocked(forfeit, withdraw_identity_if_stuck);
}

bool DiskSlabStore::RevokeTrustLocked(bool forfeit,
                                      bool withdraw_identity_if_stuck) {
  if (forfeit) trust_forfeited_ = true;
  trust_token_held_ = false;
  if (token_path_.empty() || ::unlink(token_path_.c_str()) == 0 ||
      errno == ENOENT)
    return true;
  // Something sits at the token path that cannot be removed (it never should
  // on a tmpfs: a foreign file in the sticky directory, a directory). It is
  // not a token of ours -- TrustTokenMatches checks the owner -- but be sure:
  // take the identity out of slab_state, where that state still carries one.
  const bool withdrawn =
      withdraw_identity_if_stuck &&
      WriteEpochState(kStateDirty, run_epoch_, /*with_identity=*/false);
  if (!trust_failure_logged_) {
    trust_failure_logged_ = true;
    DFKV_LOG_ERROR("slab " + opt_.dir + ": cannot remove " + token_path_ +
                   "; remove it by hand, the cache cannot be kept across an "
                   "unclean exit while it is there");
  }
  return withdrawn;
}

// Only a regular file of this user that nobody else can write counts: the
// name and the epoch can be worked out by anyone who can read the directory.
bool DiskSlabStore::TrustTokenMatches(uint64_t epoch) const {
  if (token_path_.empty()) return false;
  const int fd = ::open(token_path_.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat st {};
  char stored[8];
  const bool matches =
      ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
      st.st_uid == ::geteuid() && (st.st_mode & (S_IWGRP | S_IWOTH)) == 0 &&
      st.st_size == static_cast<off_t>(sizeof(stored)) &&
      PreadAll(fd, stored, sizeof(stored), 0) && net::GetU64(stored) == epoch;
  ::close(fd);
  return matches;
}

bool DiskSlabStore::SyncTableFile() {
  // Before the identity is recorded (startup) there is no token to manage.
  const bool vouching = identity_recorded_.load(std::memory_order_acquire);
  if (vouching) {
    std::lock_guard<std::mutex> lk(trust_mu_);
    // The state on disk is this run's dirty one, so a token that will not go
    // away costs the identity (and the rest of this run's vouching) instead.
    if (table_syncs_in_flight_++ == 0 &&
        !RevokeTrustLocked(/*forfeit=*/false, /*withdraw=*/true))
      trust_forfeited_ = true;
  }
  if (table_sync_hook_for_test_) table_sync_hook_for_test_();
  const bool synced = ::fdatasync(table_fd_) == 0;
  if (vouching) {
    bool last = false;
    {
      std::lock_guard<std::mutex> lk(trust_mu_);
      // A failed sync is final right here, not when the caller gets around to
      // FailMetadata: another sync finishing in between must not re-grant.
      if (!synced) trust_forfeited_ = true;
      last = --table_syncs_in_flight_ == 0;
    }
    if (last && synced) GrantTrust();
  }
  return synced;
}

// One process per cache directory, taken before any file in it is opened. The
// lock is on the directory itself, so it does not depend on a file an operator
// might remove. Its release also orders a restart after its predecessor: that
// process's synchronous writes end before its descriptors close. (io_uring
// writes can outlive the descriptors; they exist only with direct writes,
// where opening the extents fallocates them, which waits for in-flight direct
// I/O on XFS and ext4 -- see the fallocate in OpenOrInit. The one start that
// leaves the fallocate out is the one after a clean close, and Close() does
// not record clean while a payload write is in flight.)
bool DiskSlabStore::LockDirectory() {
  dir_fd_ = ::open(opt_.dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (dir_fd_ < 0)
    return SetStartupErrno("cannot open cache directory", errno);
  struct stat st {};
  if (::fstat(dir_fd_, &st) != 0)
    return SetStartupErrno("cannot inspect cache directory", errno);
  dir_dev_ = static_cast<uint64_t>(st.st_dev);
  dir_ino_ = static_cast<uint64_t>(st.st_ino);
  if (::flock(dir_fd_, LOCK_EX | LOCK_NB) == 0) {
    dir_locked_ = true;
    return true;
  }
  if (errno == EWOULDBLOCK)
    return SetStartupError(
        "cache directory is in use by another process (it is locked)");
  // A filesystem without flock: start as before, but never keep a table.
  return true;
}

void DiskSlabStore::RevokeAllTrustForCrash() noexcept {
  g_crashing.store(true);
  for (CrashSlot& slot : g_crash_slots)
    if (slot.state.load() == 2) ::unlink(slot.path);
}

bool DiskSlabStore::OpenEpochState(bool fresh) {
  open_run_epoch_ = 0;
  const std::string path = (fs::path(opt_.dir) / "slab_state").string();
  if (fresh) {
    state_fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW,
                       0644);
    if (state_fd_ < 0)
      return SetStartupErrno("cannot create clean slab_state", errno);
    if (!WriteEpochState(kStateClean, 0, /*with_identity=*/false))
      return SetStartupErrno("cannot persist clean slab_state", errno);
    run_epoch_ = 0;
    return true;
  }

  state_fd_ = ::open(path.c_str(), O_RDWR);
  if (state_fd_ < 0 && errno == ENOENT) {
    // Safe migration from the pre-epoch format: assume the prior process died
    // uncleanly, persist that fact first, then cold-reset slots.tbl.
    state_fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0644);
    if (state_fd_ < 0)
      return SetStartupErrno("cannot create migration slab_state", errno);
    run_epoch_ = 1;
    unclean_start_ = true;
    // No identity: this table predates the epoch state and must be reset.
    if (!WriteEpochState(kStateDirty, run_epoch_, /*with_identity=*/false))
      return SetStartupErrno("cannot persist migration slab_state", errno);
    return true;
  }
  if (state_fd_ < 0) return SetStartupErrno("cannot open slab_state", errno);

  struct stat st {};
  uint8_t record[64] = {0};
  if (::fstat(state_fd_, &st) != 0)
    return SetStartupErrno("cannot inspect slab_state", errno);
  if (st.st_size != static_cast<off_t>(sizeof(record)))
    return SetStartupError("slab_state is truncated or has unexpected size");
  if (!PreadAll(state_fd_, record, sizeof(record), 0))
    return SetStartupErrno("cannot read slab_state", errno);
  if (net::GetU32(reinterpret_cast<char*>(record)) != kStateMagic ||
      net::GetU32(reinterpret_cast<char*>(record) + 4) != kFormatVersion ||
      net::GetU32(reinterpret_cast<char*>(record) + 60) != Crc32(record, 60))
    return SetStartupError("slab_state checksum or format mismatch");
  const uint32_t state =
      net::GetU32(reinterpret_cast<char*>(record) + 16);
  if (state != kStateClean && state != kStateDirty)
    return SetStartupError("slab_state contains an invalid epoch state");
  run_epoch_ = net::GetU64(reinterpret_cast<char*>(record) + 8);
  open_run_epoch_ = run_epoch_;
  unclean_start_ = state == kStateDirty;
  std::memcpy(stored_boot_id_.data(), record + kStateBootIdOffset,
              stored_boot_id_.size());
  stored_mount_id_ =
      net::GetU64(reinterpret_cast<char*>(record) + kStateMountIdOffset);
  stored_dir_ino_ =
      net::GetU64(reinterpret_cast<char*>(record) + kStateDirInoOffset);
  return true;
}

const char* DiskSlabStore::WhyNotWarm() const {
  using WarmRestart = Options::WarmRestart;
  if (opt_.warm_restart == WarmRestart::kOff)
    return "DFKV_SLAB_WARM_RESTART is off";
  if (!dir_locked_) return "the cache directory could not be locked";
  if (token_path_.empty()) return "no tmpfs for the trust token (/dev/shm)";
  // run_epoch_ still is the epoch read from slab_state: the previous run's.
  if (!TrustTokenMatches(run_epoch_))
    return "the previous run's trust token is gone (a storage failure, a "
           "crash, a table sync or a recovery in progress when it died, or "
           "the tmpfs was cleared)";
  if (stored_boot_id_ == kNoBootId)
    return "the previous run left no boot id (an older release, a storage "
           "failure, or an interrupted reset)";
  if (boot_id_ == kNoBootId) return "this system's boot id is unavailable";
  if (stored_boot_id_ != boot_id_) return "the system has been rebooted";
  if (stored_dir_ino_ != dir_ino_)
    return "this is not the directory the state was written in";
  if (stored_mount_id_ != 0) {
    // In a fresh mount namespace (a container start, a sandboxed unit) every
    // mount has a new id, which is indistinguishable from a remount.
    if (stored_mount_id_ != mount_id_)
      return "the mount is not the one the state was written on (remounted, "
             "or a new mount namespace)";
  } else if (opt_.warm_restart != WarmRestart::kBootOnly) {
    return "the previous run had no unique mount id (needs Linux 6.8); "
           "DFKV_SLAB_WARM_RESTART=boot accepts the boot id alone";
  }
  if (opt_.require_local_filesystem && !PageCacheLivesWithKernel(table_fd_))
    return "not a filesystem known to keep written data with the kernel "
           "(xfs, ext4, tmpfs)";
  return nullptr;
}

// The previous process is gone but the kernel is not, so its record and
// payload writes are in the page cache or on disk. Push them out now: a
// writeback error nobody has seen yet surfaces here instead of serving stale
// data later, and the table is durable before anything new builds on it.
// Everything has to be on the directory's own filesystem, the one whose mount
// was checked.
bool DiskSlabStore::SyncForWarmRestart() {
  const auto on_dir_filesystem = [this](int fd) {
    if (!opt_.require_local_filesystem) return true;
    struct stat st {};
    return ::fstat(fd, &st) == 0 && static_cast<uint64_t>(st.st_dev) == dir_dev_;
  };
  if (!on_dir_filesystem(table_fd_) || ::fdatasync(table_fd_) != 0)
    return false;
  for (int fd : extent_fds_)
    if (fd >= 0 && (!on_dir_filesystem(fd) || ::fdatasync(fd) != 0))
      return false;
  return true;
}

bool DiskSlabStore::RecoverUnclean() {
  const char* why_reset = WhyNotWarm();
  if (why_reset == nullptr) {
    // From here until MarkDirtyEpoch this run may consume a writeback error or
    // die half-way; either must leave the next start with a reset. So the
    // token goes before the first sync; a finished recovery grants a new one.
    if (!RevokeTrust(/*forfeit=*/false, /*withdraw=*/true)) {
      why_reset = "the trust token could not be taken back";
    } else {
      const auto started = std::chrono::steady_clock::now();
      if (!SyncForWarmRestart()) {
        metadata_io_errors_.fetch_add(1, std::memory_order_relaxed);
        why_reset = "the table or an extent failed to sync, or is on another "
                    "filesystem";
      } else {
        bool inconsistent = false;
        if (Rebuild(&inconsistent)) {
          warm_restarts_.fetch_add(1, std::memory_order_relaxed);
          DFKV_LOG_INFO(
              "slab " + opt_.dir +
              ": previous run did not shut down cleanly, same boot; kept " +
              std::to_string(alloc_->Count()) + " objects (sync+rebuild " +
              std::to_string(
                  std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - started)
                      .count()) +
              " ms)");
          return true;
        }
        if (!inconsistent) return false;  // I/O failure: fails startup as always
        why_reset = "slots.tbl is not self-consistent";
        startup_error_.clear();
      }
    }
  }
  unclean_reset_reason_ = why_reset;
  DFKV_LOG_WARN("slab " + opt_.dir +
                ": previous run did not shut down cleanly; cache reset (" +
                why_reset + ")");
  return ResetUncleanEpoch() && Rebuild();
}

bool DiskSlabStore::ResetUncleanEpoch() {
  if (!ResetTable()) return false;
  unclean_resets_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

// Before activation: the cache directory's group asks for an empty store
// (its disk failed in an earlier run). The table is reset as after an unclean
// exit, durably, and nothing is restored from it. An unclean start has
// activated the store already; it serves nothing before the group does. On
// such a store the reset takes the trust token back and writes a dirty state
// without identity: this run then has no warm-restart identity, and an
// unclean exit of it resets the table again.
bool DiskSlabStore::ResetBeforeActivation() {
  if (!Healthy()) return false;
  std::lock_guard<std::mutex> lk(mu_);
  if (!ResetTable()) {
    ok_ = false;
    return false;
  }
  // The table is zero on the disk; free the slots it no longer names.
  for (const auto& entry : payload_len_) alloc_->Remove(entry.first);
  payload_len_.clear();
  tenant_used_bytes_.clear();
  committed_payload_bytes_ = 0;
  DFKV_LOG_WARN("slab " + opt_.dir + ": reset to empty (its disk failed in "
                "an earlier run)");
  return true;
}

bool DiskSlabStore::ResetTable() {
  // The table is about to be destroyed piecemeal. Take the token back and
  // withdraw the identity first, so that a process killed half-way never has
  // the remainder mistaken for a table worth keeping.
  RevokeTrust(/*forfeit=*/false, /*withdraw=*/false);
  if (!WriteEpochState(kStateDirty, run_epoch_, /*with_identity=*/false)) {
    const int saved_errno = errno;
    FailMetadata("persist the reset marker in slab_state", saved_errno);
    return SetStartupErrno("cannot persist the reset marker in slab_state",
                           saved_errno);
  }
  const uint64_t bytes =
      static_cast<uint64_t>(num_extents_) * max_slots_per_extent_ * kRecBytes;
  const size_t chunk_bytes =
      static_cast<size_t>(std::min<uint64_t>(bytes, 1ull << 20));
  const std::vector<char> zeros(chunk_bytes, 0);
  for (uint64_t offset = 0; offset < bytes; offset += chunk_bytes) {
    const size_t n =
        static_cast<size_t>(std::min<uint64_t>(chunk_bytes, bytes - offset));
    if (!PwriteAll(table_fd_, zeros.data(), n, offset)) {
      const int saved_errno = errno;
      FailMetadata("reset slots.tbl", saved_errno);
      return SetStartupErrno("cannot reset slots.tbl after unclean shutdown",
                             saved_errno);
    }
  }
  if (::fdatasync(table_fd_) != 0) {
    const int saved_errno = errno;
    FailMetadata("sync the slots.tbl reset", saved_errno);
    return SetStartupErrno("cannot persist unclean slots.tbl reset", saved_errno);
  }
  return true;
}

bool DiskSlabStore::MarkDirtyEpoch() {
  if (run_epoch_ == std::numeric_limits<uint64_t>::max())
    return SetStartupError("slab_state epoch exhausted");
  ++run_epoch_;
  // The table has just been rebuilt (or reset), so this is the one state that
  // may carry the identity. It is recorded whatever warm_restart says: the
  // policy is applied by the run that finds the state, not the one that wrote it.
  if (WriteEpochState(kStateDirty, run_epoch_, /*with_identity=*/true)) {
    identity_recorded_.store(true, std::memory_order_release);
    // The table this state describes is one this run rebuilt or reset in
    // full: from here on it vouches for it.
    crash_slot_ = ArmCrashSlot(token_path_);
    GrantTrust();
    return true;
  }
  const int saved_errno = errno;
  FailMetadata("persist dirty slab_state", saved_errno);
  return SetStartupErrno("cannot persist dirty slab_state", saved_errno);
}

bool DiskSlabStore::MarkCleanEpoch() {
  if (WriteEpochState(kStateClean, run_epoch_, /*with_identity=*/false))
    return true;
  return FailMetadata("persist clean slab_state");
}

bool DiskSlabStore::SyncPayloads() {
  for (int fd : extent_fds_) {
    if (fd >= 0 && ::fdatasync(fd) != 0) return FailMetadata("sync an extent file");
  }
  return true;
}

bool DiskSlabStore::Rebuild(bool* inconsistent) {
  constexpr size_t kScanChunkBytes = 1u << 20;
  const auto scan_started = std::chrono::steady_clock::now();
  enum class ScanResult { kDone, kUnsupported, kError };

  std::vector<SlabAllocator::RestoreEntry> entries;
  std::vector<PayloadInfo> entry_info;  // entries' payload length and CRC
  std::vector<std::pair<uint32_t, uint32_t>> rejected;
  // Startup memory follows live metadata, never the configured table geometry.
  // These small reserves avoid churn for ordinary stores without materializing
  // capacity-sized vectors on a fresh sparse table.
  entries.reserve(4096);
  rejected.reserve(256);

  const uint64_t table_slots =
      static_cast<uint64_t>(num_extents_) * max_slots_per_extent_;
  const uint64_t table_bytes = table_slots * kRecBytes;
  struct Mapping {
    void* data = MAP_FAILED;
    size_t bytes = 0;
    ~Mapping() {
      if (data != MAP_FAILED) ::munmap(data, bytes);
    }
  } mapping;
  if (table_bytes <= std::numeric_limits<size_t>::max()) {
    mapping.bytes = static_cast<size_t>(table_bytes);
    mapping.data =
        ::mmap(nullptr, mapping.bytes, PROT_READ, MAP_SHARED, table_fd_, 0);
  }
  const auto* mapped =
      mapping.data == MAP_FAILED
          ? nullptr
          : static_cast<const uint8_t*>(mapping.data);
  rebuild_mmap_scans_ = mapped == nullptr ? 0 : 1;
  std::vector<uint8_t> buffer;
  if (mapped == nullptr) {
    buffer.resize(
        static_cast<size_t>(std::min<uint64_t>(table_bytes, kScanChunkBytes)));
  }

  uint64_t corrupt_records = 0;
  uint64_t rejected_records = 0;
  uint64_t scanned_bytes = 0;
  uint64_t scan_chunks = 0;
  uint64_t sparse_ranges = 0;
  bool read_failed = false;
  bool seek_failed = false;

  auto parse_record = [&](const uint8_t* rec, uint64_t record_offset) {
    const uint64_t record_index = record_offset / kRecBytes;
    const uint32_t e =
        static_cast<uint32_t>(record_index / max_slots_per_extent_);
    const uint32_t s =
        static_cast<uint32_t>(record_index % max_slots_per_extent_);
    const uint32_t magic = net::GetU32(reinterpret_cast<const char*>(rec));
    if (magic != kRecMagic) {
      if (magic != 0) {
        ++rejected_records;
        rejected.emplace_back(e, s);
      }
      return;
    }
    const uint32_t crc =
        net::GetU32(reinterpret_cast<const char*>(rec) + 4);
    if (Crc32(rec + 8, kRecBytes - 8) != crc) {
      ++corrupt_records;
      rejected.emplace_back(e, s);
      return;
    }
    if (rec[8] != 1) return;
    const uint32_t slot_size =
        net::GetU32(reinterpret_cast<const char*>(rec) + 12);
    BlockKey key;
    key.digest_hi = net::GetU64(reinterpret_cast<const char*>(rec) + 16);
    key.digest_lo = net::GetU64(reinterpret_cast<const char*>(rec) + 24);
    key.tenant_hash = net::GetU64(reinterpret_cast<const char*>(rec) + 36);
    const uint32_t payload_len =
        net::GetU32(reinterpret_cast<const char*>(rec) + 32);
    const bool geometry_ok =
        slot_size >= opt_.slot_granularity &&
        (slot_size % opt_.slot_granularity) == 0 &&
        slot_size <= opt_.extent_bytes && payload_len <= slot_size &&
        s < opt_.extent_bytes / slot_size;
    if (!geometry_ok) {
      ++rejected_records;
      rejected.emplace_back(e, s);
      return;
    }
    const uint32_t retain_until =
        net::GetU32(reinterpret_cast<const char*>(rec) + 44);
    const uint32_t retain_ttl_s =
        net::GetU32(reinterpret_cast<const char*>(rec) + 48);
    entries.push_back(
        {key, slot_size, e, s, payload_len, retain_until, retain_ttl_s});
    PayloadInfo info;
    info.len = payload_len;
    info.has_crc = (rec[9] & kRecFlagPayloadCrc) != 0;
    if (info.has_crc) info.crc = net::GetU32(reinterpret_cast<const char*>(rec) + 52);
    entry_info.push_back(info);
  };

  auto scan_range = [&](uint64_t begin, uint64_t end) {
    begin -= begin % kRecBytes;
    end = std::min<uint64_t>(
        table_bytes, ((end + kRecBytes - 1) / kRecBytes) * kRecBytes);
    for (uint64_t offset = begin; offset < end;) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(
          mapped == nullptr ? buffer.size() : kScanChunkBytes, end - offset));
      const uint8_t* chunk = nullptr;
      if (mapped != nullptr) {
        chunk = mapped + static_cast<size_t>(offset);
      } else {
        if (!PreadAll(table_fd_, buffer.data(), n, offset)) {
          read_failed = true;
          return false;
        }
        chunk = buffer.data();
      }
      ++scan_chunks;
      scanned_bytes += n;
      for (size_t pos = 0; pos < n; pos += kRecBytes)
        parse_record(chunk + pos, offset + pos);
      offset += n;
    }
    return true;
  };

  auto seek_unsupported = [](int error) {
    return error == EINVAL || error == ENOTSUP || error == EOPNOTSUPP ||
           error == ENOSYS;
  };

  auto sparse_scan = [&]() {
#if defined(SEEK_DATA) && defined(SEEK_HOLE)
    uint64_t cursor = 0;
    uint64_t scanned_until = 0;
    while (cursor < table_bytes) {
      errno = 0;
      const off_t data =
          ::lseek(table_fd_, static_cast<off_t>(cursor), SEEK_DATA);
      if (data < 0) {
        if (errno == ENXIO) return ScanResult::kDone;
        if (seek_unsupported(errno)) return ScanResult::kUnsupported;
        seek_failed = true;
        return ScanResult::kError;
      }
      if (static_cast<uint64_t>(data) >= table_bytes)
        return ScanResult::kDone;

      errno = 0;
      off_t hole = ::lseek(table_fd_, data, SEEK_HOLE);
      if (hole < 0) {
        if (errno == ENXIO) {
          hole = static_cast<off_t>(table_bytes);
        } else if (seek_unsupported(errno)) {
          return ScanResult::kUnsupported;
        } else {
          seek_failed = true;
          return ScanResult::kError;
        }
      }
      if (hole <= data) {
        seek_failed = true;
        return ScanResult::kError;
      }

      uint64_t begin =
          static_cast<uint64_t>(data) -
          static_cast<uint64_t>(data) % kRecBytes;
      begin = std::max(begin, scanned_until);
      const uint64_t hole_offset =
          std::min<uint64_t>(static_cast<uint64_t>(hole), table_bytes);
      const uint64_t end = std::min<uint64_t>(
          table_bytes,
          ((hole_offset + kRecBytes - 1) / kRecBytes) * kRecBytes);
      if (begin < end) {
        if (!scan_range(begin, end)) return ScanResult::kError;
        ++sparse_ranges;
        scanned_until = end;
      }
      cursor = static_cast<uint64_t>(hole);
    }
    return ScanResult::kDone;
#else
    return ScanResult::kUnsupported;
#endif
  };

  ScanResult result = sparse_scan();
  if (result == ScanResult::kUnsupported) {
    // A filesystem can reject either sparse-seek operation. Discard any partial
    // pass and restart from byte zero so validation counters and RestoreBulk
    // input remain identical to a single sequential scan.
    entries.clear();
    rejected.clear();
    corrupt_records = 0;
    rejected_records = 0;
    scanned_bytes = 0;
    scan_chunks = 0;
    sparse_ranges = 0;
    read_failed = false;
    ++rebuild_sequential_fallbacks_;
    if (mapping.data != MAP_FAILED)
      ::madvise(mapping.data, mapping.bytes, MADV_SEQUENTIAL);
    if (!scan_range(0, table_bytes)) result = ScanResult::kError;
    else result = ScanResult::kDone;
  }
  if (result == ScanResult::kError) {
    FailMetadata("scan slots.tbl", 0);
    if (read_failed)
      return SetStartupError("cannot read slots.tbl during rebuild");
    if (seek_failed)
      return SetStartupError("cannot seek slots.tbl during rebuild");
    return SetStartupError("cannot scan slots.tbl during rebuild");
  }

  rebuild_scanned_bytes_ = scanned_bytes;
  rebuild_scan_chunks_ = scan_chunks;
  rebuild_sparse_ranges_ = sparse_ranges;
  rebuild_corrupt_records_ = corrupt_records;
  rebuild_rejected_records_ = rejected_records;
  const auto restore_started = std::chrono::steady_clock::now();
  open_scan_us_ = ElapsedUs(scan_started, restore_started);

  if (!alloc_->RestoreBulk(entries)) {
    if (inconsistent != nullptr) *inconsistent = true;
    return SetStartupError("inconsistent slots.tbl records during bulk rebuild");
  }

  // One bucket array for the whole table instead of a rehash at every
  // doubling on the way there.
  payload_len_.reserve(payload_len_.size() + entries.size());
  for (size_t i = 0; i < entries.size(); ++i)
    CommitPayloadLocked(entries[i].key, entry_info[i]);
  table_rebuilt_ += entries.size();
  open_restore_us_ = ElapsedUs(restore_started, std::chrono::steady_clock::now());

  uint8_t zero[kRecBytes] = {0};
  for (const auto& location : rejected) {
    if (!PwriteAll(table_fd_, zero, kRecBytes,
                   TableOffset(location.first, location.second))) {
      FailMetadata("clear a rejected slots.tbl record");
      return SetStartupError("cannot clear rejected slots.tbl record");
    }
  }
  if (!rejected.empty() && ::fdatasync(table_fd_) != 0) {
    FailMetadata("sync slots.tbl rebuild repairs");
    return SetStartupError("cannot persist slots.tbl rebuild repairs");
  }
  return true;
}

// The last line of defence behind `Serving()`: every write to the table or
// to an extent after the open passes through here. A store that is not
// activated has a clean state file on disk; a write under it would be taken
// for part of a cleanly closed table by the next start. No caller gets this
// far (they are refused at their entry), so getting here is a defect, and
// the store fails for good without having written.
bool DiskSlabStore::MayMutate() {
  if (activated_.load(std::memory_order_acquire)) return true;
  return FailMetadata("change the store before it was activated");
}

bool DiskSlabStore::FailMetadata(const char* op, int err) {
  metadata_io_errors_.fetch_add(1, std::memory_order_relaxed);
  if (!metadata_failed_.exchange(true, std::memory_order_acq_rel)) {
    DFKV_LOG_ERROR(
        "slab " + opt_.dir + ": disk store failed for good: cannot " + op +
        (err != 0 ? ": errno=" + std::to_string(err) + " (" +
                        std::strerror(err) + ")"
                  : std::string()) +
        "; it stores and reads nothing more until the process is restarted");
  }
  // Only a run that recorded its identity has a token to take back; before
  // that the state on disk already leads to a reset (or was clean, and a
  // failed startup changes nothing).
  if (identity_recorded_.load(std::memory_order_acquire))
    RevokeTrust(/*forfeit=*/true, /*withdraw=*/true);
  return false;
}

bool DiskSlabStore::SyncTable(uint64_t seen) {
  if (!Serving()) return false;
  if (!SyncTableFile()) return FailMetadata("sync slots.tbl");
  synced_marker_ = seen;
  table_syncs_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool DiskSlabStore::WriteRecord(const SlabAllocator::SlotRef& r,
                                const BlockKey& key, uint32_t payload_len,
                                bool valid, uint32_t retain_until,
                                uint32_t retain_ttl_s,
                                const PayloadInfo* checksum) {
  if (!Healthy() || !MayMutate()) return false;
  if (record_write_hook_for_test_ && !record_write_hook_for_test_())
    return FailMetadata("write a slots.tbl record", 0);
  uint8_t rec[kRecBytes];
  std::memset(rec, 0, sizeof(rec));
  net::PutU32(reinterpret_cast<char*>(rec), kRecMagic);
  rec[8] = valid ? 1 : 0;
  if (valid && checksum != nullptr && checksum->has_crc) {
    rec[9] = kRecFlagPayloadCrc;
    net::PutU32(reinterpret_cast<char*>(rec) + 52, checksum->crc);
  }
  net::PutU32(reinterpret_cast<char*>(rec) + 12, r.slot_size);
  net::PutU64(reinterpret_cast<char*>(rec) + 16, key.digest_hi);
  net::PutU64(reinterpret_cast<char*>(rec) + 24, key.digest_lo);
  net::PutU32(reinterpret_cast<char*>(rec) + 32, payload_len);
  net::PutU64(reinterpret_cast<char*>(rec) + 36, key.tenant_hash);
  net::PutU32(reinterpret_cast<char*>(rec) + 44, retain_until);
  net::PutU32(reinterpret_cast<char*>(rec) + 48, retain_ttl_s);
  const uint32_t crc = Crc32(rec + 8, kRecBytes - 8);
  net::PutU32(reinterpret_cast<char*>(rec) + 4, crc);
  if (!PwriteAll(table_fd_, rec, kRecBytes, TableOffset(r.extent, r.slot)))
    return FailMetadata("write a slots.tbl record");
  record_writes_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool DiskSlabStore::WritePayload(const SlabAllocator::SlotRef& r, const void* data,
                                 size_t len) {
  if (!MayMutate()) return false;
  if (payload_write_hook_for_test_ && !payload_write_hook_for_test_())
    return false;
  if (len == 0) return true;
  buffered_payload_written_.store(true, std::memory_order_release);
  return PwriteAll(extent_fds_[r.extent], data, len, r.offset);
}

bool DiskSlabStore::WritePayloadDirect(const SlabAllocator::SlotRef& r, char* data,
                                       size_t len) {
  if (!MayMutate()) return false;
  if (payload_write_hook_for_test_ && !payload_write_hook_for_test_())
    return false;
  const size_t alen = (len + 4095) & ~static_cast<size_t>(4095);
  std::memset(data + len, 0, alen - len);  // caller's cap covers the padding
  // Slot offsets are slot_granularity (>= 4 KiB) aligned, so offset + alen stay
  // inside the slot; the tail padding lands in bytes payload_len_ gates off.
  return PwriteAll(extent_dio_fds_[r.extent], data, alen, r.offset);
}

void DiskSlabStore::CommitPayloadLocked(const BlockKey& key,
                                        const PayloadInfo& info) {
  const uint32_t payload_len = info.len;
  auto [it, inserted] = payload_len_.try_emplace(key, info);
  if (inserted) {
    committed_payload_bytes_ += payload_len;
    tenant_used_bytes_[key.tenant_hash] += payload_len;
    return;
  }
  uint64_t& tenant_bytes = tenant_used_bytes_[key.tenant_hash];
  tenant_bytes -= it->second.len;
  tenant_bytes += payload_len;
  committed_payload_bytes_ -= it->second.len;
  it->second = info;
  committed_payload_bytes_ += payload_len;
}

uint32_t DiskSlabStore::ErasePayloadLocked(const BlockKey& key) {
  const auto it = payload_len_.find(key);
  if (it == payload_len_.end()) return 0;
  const uint32_t payload_len = it->second.len;
  committed_payload_bytes_ -= payload_len;
  auto tenant = tenant_used_bytes_.find(key.tenant_hash);
  if (tenant != tenant_used_bytes_.end()) {
    tenant->second -= payload_len;
    if (tenant->second == 0) tenant_used_bytes_.erase(tenant);
  }
  payload_len_.erase(it);
  return payload_len;
}

void DiskSlabStore::CompletePut(const std::shared_ptr<PutFlight>& flight,
                                Status result) {
  {
    std::lock_guard<std::mutex> lk(flight->mu);
    if (flight->done) return;
    flight->result = result;
    flight->done = true;
  }
  flight->cv.notify_all();
}

Status DiskSlabStore::WaitPut(const std::shared_ptr<PutFlight>& flight) {
  std::unique_lock<std::mutex> lk(flight->mu);
  flight->cv.wait(lk, [&flight] { return flight->done; });
  return flight->result;
}

// mu_ guards the in-memory maps and the 64 B slots.tbl record writes (commit,
// invalidation, eviction clears); the MB-scale payload I/O runs OUTSIDE it
// (same discipline as KVStore::Cache and RamTier::Put), so concurrent ops to one
// disk overlap in the kernel instead of serializing behind the store lock. The
// slot bytes are protected across the unlocked window by a write-pin (a pinned
// slot is never evicted/reused), and payload_len_ -- installed only after the
// I/O lands -- is the commit point readers gate on, so an in-flight key reads
// as a clean miss, never as torn bytes.
// What a PUT is told when the allocator gave it no slot. The allocator
// refuses for one of two reasons. Either there is no slot to be had: every
// slot of the class is pinned by a read or write in flight or protected by
// retention, and no extent can be taken from another class. The store is
// healthy and merely cannot take this value now, which is kCacheFull: a
// client counts the value as not stored and keeps using the node. Or making
// room failed on the way (an eviction's table record, an extent rebind), in
// which case that write has failed the store for good, and the answer is the
// I/O error it is. `resident`: the key still holds a slot from an earlier
// operation that has not let go. The store is healthy and cannot take this
// PUT yet, which is kCacheFull as well, but not a missing slot.
// kCacheFull for a PUT of a key the store cannot take yet, counted: a pin or
// slot that never lets go shows as a counter that keeps rising.
Status DiskSlabStore::BusyStatus() {
  put_busy_.fetch_add(1, std::memory_order_relaxed);
  return Status::kCacheFull;
}

Status DiskSlabStore::NoSlotStatusLocked(bool resident) {
  if (!Serving()) return Status::kIOError;
  if (resident) return BusyStatus();
  put_no_slot_.fetch_add(1, std::memory_order_relaxed);
  return Status::kCacheFull;
}

template <typename WriteFn>
Status DiskSlabStore::CacheImpl(const BlockKey& key, size_t len,
                                const WriteFn& write_payload) {
  if (!Serving()) return Status::kIOError;
  // Larger than an extent can never be stored: not a full cache, not an I/O
  // error, and the same answer however often it is asked.
  if (len > opt_.extent_bytes) return Status::kInvalid;
  const std::string fn = key.Filename();
  SlabAllocator::SlotRef ref;
  std::shared_ptr<PutFlight> flight;
  bool leader = false;
  {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
      if (!Serving()) return Status::kIOError;
      if (payload_len_.count(key) != 0) return Status::kOk;  // keep-first
      // A Remove that already returned outranks an in-flight write of the
      // same key: this PUT arrived after it and must not share the result of
      // the write that Remove cancelled (that leader reports kOk without
      // publishing). Judge the removal window before joining any flight.
      const bool removal_pending = deferred_remove_.count(fn) != 0;
      auto existing = put_flights_.find(fn);
      if (existing != put_flights_.end() && !removal_pending) {
        flight = existing->second;  // follower of the in-flight PUT
        break;
      }
      if (removal_pending) {
        // Deferred-remove window, NOT a duplicate write: a Remove already
        // erased this key's commit state, but an in-flight read/write still
        // pins its slot, so the allocator would still report Contains(key)
        // and the leader path below would hard-fail. Wait (bounded -- a
        // serving thread must never park behind a stuck holder) for the last
        // releaser to perform the real Remove, which it signals on
        // remove_cv_, then re-judge from scratch. A genuine duplicate (no
        // deferred remove in play) keeps the existing semantics below.
        if (remove_cv_.wait_for(lk, kDeferredRemoveWaitMax, [&] {
              return deferred_remove_.count(fn) == 0 || !Serving();
            }))
          continue;  // window closed: the slot is gone; fresh judgment
        // The pin outlived the bound. The store is healthy and cannot take
        // the key yet: kCacheFull, not stored, the node is fine.
        return Serving() ? BusyStatus() : Status::kIOError;
      }
      flight = std::make_shared<PutFlight>();
      put_flights_.emplace(fn, flight);
      leader = true;
      std::vector<BlockKey> evicted;
      const bool resident = alloc_->Contains(key);
      if (resident || !alloc_->Put(key, len, &ref, &evicted)) {
        const Status refused = NoSlotStatusLocked(resident);
        put_flights_.erase(fn);
        CompletePut(flight, refused);
        return refused;
      }
      alloc_->Pin(key);  // write-pin for the unlocked I/O below
      inflight_[fn]++;
      for (const BlockKey& ev : evicted)
        evicted_bytes_ += ErasePayloadLocked(ev);
      break;
    }
  }
  if (!leader) return WaitPut(flight);

  payload_writers_.fetch_add(1);
  PayloadInfo info;
  info.len = static_cast<uint32_t>(len);
  info.has_crc = opt_.payload_crc;
  bool io_ok = write_payload(ref, info.has_crc ? &info.crc : nullptr);
  payload_writers_.fetch_sub(1);

  Status result = Status::kIOError;
  {
    std::lock_guard<std::mutex> lk(mu_);
    // A Remove that arrived during the write was deferred to the sole in-flight
    // owner. ReleaseInflightLocked executes it, so this writer must not publish
    // the key afterwards.
    const bool removed_while_writing = deferred_remove_.count(fn) > 0;
    // The record is written here, under mu_ and after the Remove check, never
    // before: once a Remove has returned, slots.tbl must not hold a valid
    // record for the key again until a later PUT commits. Written ahead of the
    // lock, the record of a cancelled write stayed valid on disk until this
    // point, and a process killed in between would have brought the removed
    // key back on a restart that keeps the table.
    if (io_ok && !removed_while_writing)
      io_ok = WriteRecord(ref, key, static_cast<uint32_t>(len), /*valid=*/true,
                          0, 0, &info);
    const bool release_ok = ReleaseInflightLocked(key, fn);
    if (!io_ok || !release_ok || !Serving()) {
      if (!removed_while_writing) alloc_->Remove(key);
    } else {
      if (!removed_while_writing) {
        CommitPayloadLocked(key, info);
        new_put_bytes_since_tick_ += ref.slot_size;
      }
      result = Status::kOk;
    }
    put_flights_.erase(fn);
  }
  CompletePut(flight, result);
  return result;
}

Status DiskSlabStore::Cache(const BlockKey& key, const void* data, size_t len) {
  if (len == 0 || data == nullptr) return Status::kInvalid;
  return CacheImpl(key, len, [&](const SlabAllocator::SlotRef& r, uint32_t* crc) {
    if (crc) *crc = Crc32c(data, len);
    return WritePayload(r, data, len);
  });
}

Status DiskSlabStore::CacheDirect(const BlockKey& key, char* data, size_t len,
                                  size_t cap) {
  if (len == 0 || data == nullptr) return Status::kInvalid;
  return CacheImpl(key, len, [&](const SlabAllocator::SlotRef& r, uint32_t* crc) {
    if (crc) *crc = Crc32c(data, len);
    // O_DIRECT when enabled and the caller's buffer qualifies (RDMA recv buffers
    // are 4 KiB-aligned with padded cap); anything else falls back to buffered.
    const size_t alen = (len + 4095) & ~static_cast<size_t>(4095);
    if (!extent_dio_fds_.empty() && len != 0 &&
        (reinterpret_cast<uintptr_t>(data) & 4095) == 0 &&
        alen <= cap && alen <= r.slot_size)
      return WritePayloadDirect(r, data, len);
    if (!extent_dio_fds_.empty() && len != 0)
      dio_write_fallbacks_.fetch_add(1, std::memory_order_relaxed);
    return WritePayload(r, data, len);
  });
}


// Batched CacheDirect. Three phases mirror CacheImpl exactly, amortized:
//   L1 (one mu_): dedup + allocate + write-pin + inflight for every item;
//   IO (unlocked): zero-pad + payload writes -- ONE io_uring submit when the
//     build has uring and DFKV_SLAB_URING_WRITE isn't 0 (small-object flushing
//     is IOPS-bound at one synchronous DIO write per key), else a loop;
//   L2 (one mu_): per-item deferred-remove check, the 64 B record (a buffered
//     pwrite, skipped for a write that a Remove cancelled), inflight release,
//     failure rollback, payload_len_ commit.
std::vector<Status> DiskSlabStore::CacheDirectBatch(
    const std::vector<CacheBatchItem>& items) {
  const size_t N = items.size();
  std::vector<Status> out(N, Status::kIOError);
  if (!Serving() || N == 0) return out;
  struct Slot {
    std::string fn;
    SlabAllocator::SlotRef ref;
    std::shared_ptr<PutFlight> flight;
    bool active = false;
    bool io_ok = false;
    bool direct = false;
    uint32_t crc = 0;
  };
  std::vector<Slot> st(N);
  // -- L1: allocate leaders and attach followers under one lock --
  {
    std::unique_lock<std::mutex> lk(mu_);
    for (size_t i = 0; i < N; ++i) {
      const auto& it = items[i];
      if (it.len == 0 || it.data == nullptr || it.len > opt_.extent_bytes) {
        out[i] = Status::kInvalid;
        continue;
      }
      st[i].fn = it.key.Filename();
      // Per-item judgment, re-run (once per closed window) when the item sat
      // out a deferred-remove window.
      for (;;) {
        if (!Serving()) {
          out[i] = Status::kIOError;
          break;
        }
        if (payload_len_.count(it.key) != 0) {
          if (it.out_generation != nullptr)
            *it.out_generation = alloc_->Generation(it.key);
          out[i] = Status::kOk;
          break;
        }
        // Same ordering as CacheImpl: a returned Remove outranks an in-flight
        // write, except for a flight this very batch leads -- waiting for our
        // own unwritten leader would only time out.
        bool removal_pending = deferred_remove_.count(st[i].fn) != 0;
        for (size_t j = 0; removal_pending && j < i; ++j)
          if (st[j].active && st[j].fn == st[i].fn) removal_pending = false;
        auto existing = put_flights_.find(st[i].fn);
        if (existing != put_flights_.end() && !removal_pending) {
          st[i].flight = existing->second;  // follower: wait after leader L2
          break;
        }
        if (removal_pending) {
          // Same deferred-remove window as CacheImpl: the Remove already raced
          // (commit state erased, slot still pinned by in-flight I/O), so this
          // re-PUT must wait the window out -- bounded, see remove_cv_ --
          // instead of hard-failing on the allocator's still-resident slot.
          if (remove_cv_.wait_for(lk, kDeferredRemoveWaitMax, [&] {
                return deferred_remove_.count(st[i].fn) == 0 || !Serving();
              }))
            continue;  // window closed: re-judge this item from scratch
          // The pin outlived the bound: kCacheFull, as in CacheImpl.
          out[i] = Serving() ? BusyStatus() : Status::kIOError;
          break;
        }
        st[i].flight = std::make_shared<PutFlight>();
        put_flights_.emplace(st[i].fn, st[i].flight);
        std::vector<BlockKey> evicted;
        const bool resident = alloc_->Contains(it.key);
        if (resident || !alloc_->Put(it.key, it.len, &st[i].ref, &evicted)) {
          out[i] = NoSlotStatusLocked(resident);
          put_flights_.erase(st[i].fn);
          CompletePut(st[i].flight, out[i]);
          break;
        }
        alloc_->Pin(it.key);
        inflight_[st[i].fn]++;
        for (const BlockKey& ev : evicted)
          evicted_bytes_ += ErasePayloadLocked(ev);
        st[i].active = true;
        // Same alignment and padded-capacity eligibility as CacheDirect.
        const size_t alen = (it.len + 4095) & ~static_cast<size_t>(4095);
        st[i].direct = !extent_dio_fds_.empty() && it.len != 0 &&
                       (reinterpret_cast<uintptr_t>(it.data) & 4095) == 0 &&
                       alen <= it.cap && alen <= st[i].ref.slot_size;
        break;
      }
    }
  }
  // -- IO: payloads (uring one-submit when possible); records follow in L2 --
  // Counted from before the first write is issued until the last has
  // completed or failed (Close() looks at it). A batch that leaves a write
  // behind in the kernel has failed the store by then.
  for (size_t i = 0; i < N; ++i)
    if (st[i].active && opt_.payload_crc)
      st[i].crc = Crc32c(items[i].data, items[i].len);
  payload_writers_.fetch_add(1);
#ifdef DFKV_WITH_URING
  size_t direct_n = 0;
  for (size_t i = 0; i < N; ++i) if (st[i].active && st[i].direct) direct_n++;
  bool did_uring = false;
  // MayMutate: the writes submitted here do not pass through WritePayload*.
  if (uring_write_enabled_ && direct_n >= 2 && MayMutate()) {
    // One submission ring PER THREAD: the previous single shared ring + mutex
    // serialized every flush worker behind one lock held ACROSS the blocking
    // CQE wait — at any instant only one worker was doing uring IO, which
    // capped the batched path's gain over plain pwrite at ~10% (measured
    // 45.0k -> 50.6k ops/s saturated 64 KiB PUT, 16 workers, B200 3xNVMe). A
    // ring is only a submission channel (fds ride in SQEs), so it is
    // thread-local and store-agnostic: no lock and no cross-disk convoy.
    // ThreadUring retires it when a transient disk worker exits.
    if (!tls_uring_w.ring) {
      auto* r = new io_uring;
      if (io_uring_queue_init(256, r, 0) == 0)
        tls_uring_w.ring = r;
      else
        delete r;
    }
    if (tls_uring_w.ring) {
      auto* ring = tls_uring_w.ring;
      size_t submitted = 0;
      for (size_t i = 0; i < N; ++i) {
        if (!st[i].active || !st[i].direct) continue;
        const auto& it = items[i];
        const size_t alen = (it.len + 4095) & ~static_cast<size_t>(4095);
        std::memset(it.data + it.len, 0, alen - it.len);
        io_uring_sqe* sqe = io_uring_get_sqe(ring);
        if (!sqe) break;  // SQ full: leave the rest to the loop path
        io_uring_prep_write(sqe, extent_dio_fds_[st[i].ref.extent], it.data,
                            static_cast<unsigned>(alen), st[i].ref.offset);
        io_uring_sqe_set_data(sqe, reinterpret_cast<void*>(static_cast<uintptr_t>(i)));  // set_data64 needs liburing>=2.2; CI ships 2.1
        st[i].io_ok = false;  // set true on CQE
        ++submitted;
      }
      if (submitted) {
        // io_uring_submit returns how many SQEs the kernel actually consumed.
        // On a short submit (rc < submitted, or rc < 0) the tail SQEs stay
        // queued in the SQ and would be pushed by the NEXT batch's submit —
        // by then their iovecs point at arena slots this flush has released.
        // Likewise, a CQE left unreaped here would be handed to the next batch
        // under a same-range user_data index and could mark an unwritten item
        // io_ok (a stale/short slot then serves reads). Invariant: a batch
        // either fully reaps the completions it submitted, or the ring is
        // retired with them; nothing may leak across batches.
        const int rc = io_uring_submit(ring);
        const size_t expect = rc > 0 ? static_cast<size_t>(rc) : 0;
        size_t done = 0;
        bool reap_ok = true;
        while (done < expect) {
          io_uring_cqe* cqe = nullptr;
          const int wrc =
              uring_reap_hook_for_test_
                  ? uring_reap_hook_for_test_(ring, &cqe)
                  : io_uring_wait_cqe(ring, &cqe);
          if (wrc == -EINTR) continue;         // signal: just retry the wait
          if (wrc != 0) { reap_ok = false; break; }
          // Bounds-check the completion's index BEFORE touching items[i]: a
          // corrupt/foreign user_data must not become an out-of-bounds read.
          const size_t i = static_cast<size_t>(
              reinterpret_cast<uintptr_t>(io_uring_cqe_get_data(cqe)));
          if (i < N && st[i].active && st[i].direct) {
            const auto& it = items[i];
            const size_t alen = (it.len + 4095) & ~static_cast<size_t>(4095);
            if (cqe->res == static_cast<int>(alen)) st[i].io_ok = true;
          }
          io_uring_cqe_seen(ring, cqe);
          ++done;
        }
        if (!reap_ok) {
          // Reap HARD FAILURE: `expect - done` writes the kernel already
          // accepted are still un-reaped and reference this batch's caller
          // buffers (see DrainBatchWrites for the zombie-write model). Drain
          // them first; only retire the ring afterwards. If the drain comes
          // up short the kernel has dropped CQEs -- a zombie write may still
          // be in flight against a slot this flush is about to roll back and
          // hand to another key -- so fail closed rather than risk serving
          // bytes a late landing wrote over a committed payload.
          if (!DrainBatchWrites(ring, expect - done,
                                uring_reap_hook_for_test_))
            FailMetadata("reap io_uring write completions", 0);
          tls_uring_w.Reset();
        } else if (expect != submitted) {
          // Short submit is the SAFE half: `expect` counts exactly the SQEs
          // the kernel consumed, so the unsubmitted tail never owned a write
          // -- no in-flight request references this batch's buffers and
          // retiring the ring just drops the dormant SQEs (this thread's next
          // batch re-inits a fresh one). The affected items keep io_ok=false
          // and are rewritten by the sequential path below (their slots are
          // exclusively owned by this flush, so the rewrite is idempotent).
          tls_uring_w.Reset();
        }
        did_uring = true;
        size_t batch_ok = 0;
        for (size_t i = 0; i < N; ++i)
          if (st[i].active && st[i].io_ok) ++batch_ok;
        if (batch_ok) {
          uring_write_batches_.fetch_add(1, std::memory_order_relaxed);
          // Count only CQE-confirmed writes: submitted-but-failed items fall
          // through to the sequential path and are tallied there (previously
          // they were double-counted as both batched and dio-fallback).
          batched_writes_.fetch_add(batch_ok, std::memory_order_relaxed);
        }
      }
    }
  }
  (void)did_uring;
#endif
  for (size_t i = 0; i < N; ++i) {
    if (!st[i].active) continue;
    const auto& it = items[i];
    if (!st[i].io_ok) {  // not written by uring (loop path / fallback / uring failure)
      bool w;
      if (st[i].direct) {
        w = WritePayloadDirect(st[i].ref, it.data, it.len);
      } else {
        if (!extent_dio_fds_.empty() && it.len != 0)
          dio_write_fallbacks_.fetch_add(1, std::memory_order_relaxed);
        w = WritePayload(st[i].ref, it.data, it.len);
      }
      st[i].io_ok = w;
    }
  }
  payload_writers_.fetch_sub(1);
  // -- L2: commit leaders under one lock, publish their exact result, then let
  // followers observe it without holding the store mutex.
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < N; ++i) {
      if (!st[i].active) continue;
      const bool removed = deferred_remove_.count(st[i].fn) > 0;
      // Same rule as the scalar path: the record is written under mu_, and
      // not at all for a write that a Remove cancelled.
      PayloadInfo info;
      info.len = static_cast<uint32_t>(items[i].len);
      info.crc = st[i].crc;
      info.has_crc = opt_.payload_crc;
      if (st[i].io_ok && !removed)
        st[i].io_ok = WriteRecord(st[i].ref, items[i].key, info.len,
                                  /*valid=*/true, 0, 0, &info);
      const bool release_ok =
          ReleaseInflightLocked(items[i].key, st[i].fn);
      if (!st[i].io_ok || !release_ok || !Serving()) {
        if (!removed) alloc_->Remove(items[i].key);
        if (items[i].out_generation != nullptr) *items[i].out_generation = 0;
        out[i] = Status::kIOError;
      } else {
        if (!removed) {
          CommitPayloadLocked(items[i].key, info);
          new_put_bytes_since_tick_ += st[i].ref.slot_size;
          if (items[i].out_generation != nullptr)
            *items[i].out_generation = alloc_->Generation(items[i].key);
        } else if (items[i].out_generation != nullptr) {
          *items[i].out_generation = 0;
        }
        out[i] = Status::kOk;
      }
      put_flights_.erase(st[i].fn);
      CompletePut(st[i].flight, out[i]);
    }
  }
  for (size_t i = 0; i < N; ++i) {
    if (!st[i].active && st[i].flight) {
      out[i] = WaitPut(st[i].flight);
      if (items[i].out_generation != nullptr) {
        if (out[i] == Status::kOk) {
          std::lock_guard<std::mutex> lk(mu_);
          *items[i].out_generation = alloc_->Generation(items[i].key);
        } else {
          *items[i].out_generation = 0;
        }
      }
    }
  }
  return out;
}

Status DiskSlabStore::RangeDirect(
    const BlockKey& key, uint64_t offset, uint64_t length, char* io_buf,
    size_t io_cap, const char** out_data, size_t* out_len, size_t* value_len) {
  if (out_data) *out_data = nullptr;
  if (out_len) *out_len = 0;
  // Direct mode + aligned io_buf (the RDMA path's contract): O_DIRECT read of
  // the slot-absolute aligned window, payload pointer trimmed by head -- the
  // GET path stays page-cache-free. Anything else: buffered RangeInto.
  if (!extent_dio_fds_.empty() && Serving() &&
      (reinterpret_cast<uintptr_t>(io_buf) & 4095) == 0) {
    const std::string fn = key.Filename();
    SlabAllocator::SlotRef ref;
    uint32_t plen = 0;
    PayloadInfo info;
    uint64_t generation = 0;
    if (!AcquireForRead(key, fn, &ref, &plen, &info, &generation))
      return Serving() ? Status::kNotFound : Status::kIOError;
    Status st = Status::kOk;
    size_t got = 0, head = 0;
    if (offset > plen) {
      st = Status::kInvalid;
    } else if (offset < plen) {
      const uint64_t n = std::min(length ? length : (plen - offset),
                                  static_cast<uint64_t>(plen - offset));
      const uint64_t abs = ref.offset + offset;
      const uint64_t aoff = abs & ~static_cast<uint64_t>(4095);
      head = static_cast<size_t>(abs - aoff);
      const size_t alen =
          (head + static_cast<size_t>(n) + 4095) & ~static_cast<size_t>(4095);
      if (alen <= io_cap) {
        if (PreadAll(extent_dio_fds_[ref.extent], io_buf, alen, aoff))
          got = static_cast<size_t>(n);
        else
          st = Status::kIOError;
      } else {  // window larger than the caller's buffer: buffered exact read
        dio_read_fallbacks_.fetch_add(1, std::memory_order_relaxed);
        if (!PreadAll(extent_fds_[ref.extent], io_buf,
                      static_cast<size_t>(std::min<uint64_t>(n, io_cap)),
                      ref.offset + offset))
          st = Status::kIOError;
        else { got = static_cast<size_t>(std::min<uint64_t>(n, io_cap)); head = 0; }
      }
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!ReleaseInflightLocked(key, fn)) st = Status::kIOError;
    }
    if (st != Status::kOk) return st;
    if (offset == 0 && got == plen && info.has_crc &&
        Crc32c(io_buf + head, got) != info.crc) {
      DropCorrupt(key, ref, generation);
      return Status::kNotFound;
    }
    if (value_len) *value_len = plen;
    if (out_data) *out_data = io_buf + head;
    if (out_len) *out_len = got;
    return Status::kOk;
  }
  if (!extent_dio_fds_.empty() && Serving())
    dio_read_fallbacks_.fetch_add(1, std::memory_order_relaxed);  // unaligned io_buf
  size_t got = 0;
  Status st = RangeInto(key, offset, length, io_buf, io_cap, &got, value_len);
  if (st == Status::kOk) { if (out_data) *out_data = io_buf; if (out_len) *out_len = got; }
  return st;
}

Status DiskSlabStore::RangeDirectPrep(const BlockKey& key, uint64_t offset,
                                      uint64_t length, size_t io_cap,
                                      ReadLease* out) {
  if (out == nullptr) return Status::kInvalid;
  *out = ReadLease{};
  if (!Serving()) return Status::kIOError;
  const std::string fn = key.Filename();
  SlabAllocator::SlotRef ref;
  uint32_t plen = 0;
  PayloadInfo info;
  uint64_t generation = 0;
  if (!AcquireForRead(key, fn, &ref, &plen, &info, &generation))
    return Serving() ? Status::kNotFound : Status::kIOError;
  auto bail = [&](Status status) {
    std::lock_guard<std::mutex> lk(mu_);
    return ReleaseInflightLocked(key, fn) ? status : Status::kIOError;
  };
  if (offset > plen) return bail(Status::kInvalid);
  if (offset == plen) {
    ReadLease lease;
    lease.value_len = plen;
    *out = std::move(lease);
    return bail(Status::kOk);
  }
  const uint64_t n = std::min(length ? length : (plen - offset),
                              static_cast<uint64_t>(plen - offset));
  const uint64_t abs = ref.offset + offset;
  const uint64_t aoff = abs & ~static_cast<uint64_t>(4095);
  const size_t head = static_cast<size_t>(abs - aoff);
  const size_t alen =
      (head + static_cast<size_t>(n) + 4095) & ~static_cast<size_t>(4095);
  if (alen > io_cap) return bail(Status::kInvalid);
  // Install the internal hold first, then immediately bind it to a storage-only
  // lease. From that point every descriptor-open error is destructor-safe.
  uint64_t token = 0;
  try {
    std::lock_guard<std::mutex> lk(mu_);
    do {
      token = ++prep_token_seq_;
    } while (token == 0 || prep_holds_.count(token) != 0);
    prep_holds_.emplace(token, PrepHold{key, fn});
  } catch (...) {
    return bail(Status::kIOError);
  }
  ReadLease lease = ReadLease::Adopt(
      -1, this, token, &DiskSlabStore::ReleaseReadLeaseThunk);
  int fd = ::dup(extent_dio_fds_.empty() ? extent_fds_[ref.extent]
                                         : extent_dio_fds_[ref.extent]);
  if (fd < 0) return Status::kIOError;
  lease.AdoptDescriptor(fd);
  lease.aligned_off = aoff;
  lease.aligned_len = alen;
  lease.head = head;
  lease.payload_len = static_cast<size_t>(n);
  lease.value_len = plen;
  // The whole value: whoever reads it checks it before use (STO-15).
  if (offset == 0 && n == plen && info.has_crc) {
    const uint64_t where[2] = {(uint64_t(ref.extent) << 32) | ref.slot, ref.offset};
    lease.SetVerifier(info.crc, key, generation, where,
                      &DiskSlabStore::LeaseMismatchThunk);
  }
  *out = std::move(lease);
  return Status::kOk;
}

void DiskSlabStore::ReleaseReadLeaseThunk(void* owner,
                                         uint64_t token) noexcept {
  static_cast<DiskSlabStore*>(owner)->ReleaseReadLease(token);
}

uint8_t DiskSlabStore::Retain(const BlockKey& key, uint32_t ttl_s,
                              uint8_t mode, uint32_t now_s) {
  using Code = SlabAllocator::RetainCode;
  if (!retain_enabled_) return kRetainUnsupported;
  if (!Serving()) return static_cast<uint8_t>(Code::kMiss);
  const auto retain_mode = mode == 1 ? SlabAllocator::RetainMode::kRefresh
                                     : SlabAllocator::RetainMode::kSet;
  std::lock_guard<std::mutex> lk(mu_);
  // Only a committed value can be protected: an in-flight PUT or a removed
  // key is a miss, exactly as a reader would observe it.
  auto it = payload_len_.find(key);
  if (it == payload_len_.end()) return static_cast<uint8_t>(Code::kMiss);
  const SlabAllocator::RetainOutcome out =
      alloc_->Retain(key, ttl_s, retain_mode, now_s);
  if (out.persist &&
      !WriteRecord(out.ref, key, it->second.len, /*valid=*/true, out.until,
                   out.ttl_s, &it->second)) {
    return static_cast<uint8_t>(Code::kMiss);
  }
  return static_cast<uint8_t>(out.code);
}

void DiskSlabStore::ReleaseReadLease(uint64_t token) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = prep_holds_.find(token);
  if (it == prep_holds_.end()) return;
  ReleaseInflightLocked(it->second.key, it->second.fn);
  prep_holds_.erase(it);
}

// Reads take the lock only to resolve the slot + commit length and acquire the
// key (pin + inflight count), then pread OUTSIDE the lock. The pin keeps the
// slot away from eviction or explicit-remove reuse; the inflight count orders a
// concurrent Remove's durable invalidation before the slot becomes reusable.
bool DiskSlabStore::AcquireForRead(const BlockKey& key, const std::string& fn,
                                   SlabAllocator::SlotRef* ref,
                                   uint32_t* plen, PayloadInfo* info,
                                   uint64_t* generation) {
  if (!Serving()) return false;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = payload_len_.find(key);
  if (it == payload_len_.end()) return false;  // in-flight write / removed: no commit
  if (!alloc_->GetAndPin(key, ref)) return false;
  *plen = it->second.len;
  if (info) {
    *info = it->second;
    // Switched off: no read checks a CRC, whoever recorded it.
    if (!opt_.payload_crc) info->has_crc = false;
  }
  if (generation) *generation = alloc_->Generation(key);
  inflight_[fn]++;
  return true;
}

bool DiskSlabStore::ReleaseInflightLocked(const BlockKey& key,
                                          const std::string& fn) {
  alloc_->Unpin(key);
  auto it = inflight_.find(fn);
  if (it == inflight_.end()) return true;
  if (--it->second > 0) return true;
  inflight_.erase(it);
  if (!deferred_remove_.erase(fn)) return true;
  // The deferred Remove executes NOW (record invalidation, then physical
  // removal). Wake any re-PUT waiting out the window on BOTH exits so it
  // re-judges promptly instead of burning its full wait bound.
  SlabAllocator::SlotRef ref;
  bool release_ok = true;
  if (alloc_->Get(key, &ref)) {
    if (!WriteRecord(ref, key, 0, /*valid=*/false))
      release_ok = false;
    else
      alloc_->Remove(key);
  }
  ErasePayloadLocked(key);
  remove_cv_.notify_all();
  return release_ok;
}

namespace {
bool SameSlot(const SlabAllocator::SlotRef& a, const SlabAllocator::SlotRef& b) {
  return a.extent == b.extent && a.slot == b.slot && a.offset == b.offset;
}
}  // namespace

// STO-15: the bytes read back do not match the CRC32C their PUT recorded
// (damage on the disk or on the way, a torn or lost payload write, a record
// that points at another value's bytes). The value is a miss from now on and
// is removed as a REMOVE would remove it -- record invalidated first -- if
// the key still lives in the slot that was read.
void DiskSlabStore::DropCorrupt(const BlockKey& key,
                                const SlabAllocator::SlotRef& read_ref,
                                uint64_t generation) {
  if (drop_corrupt_hook_for_test_) drop_corrupt_hook_for_test_();
  std::lock_guard<std::mutex> lk(mu_);
  SlabAllocator::SlotRef ref;
  if (payload_len_.count(key) == 0 || !alloc_->Get(key, &ref) ||
      !SameSlot(ref, read_ref) || alloc_->Generation(key) != generation)
    return;
  payload_crc_failures_.fetch_add(1, std::memory_order_relaxed);
  DFKV_LOG_WARN("slab " + opt_.dir + ": payload checksum mismatch in extent " +
                std::to_string(ref.extent) + " slot " + std::to_string(ref.slot) +
                "; served as a miss and removed");
  RemoveLocked(key, key.Filename());
}

void DiskSlabStore::LeaseMismatchThunk(void* owner, const BlockKey& key,
                                       uint64_t generation,
                                       const uint64_t* where) noexcept {
  auto* store = static_cast<DiskSlabStore*>(owner);
  SlabAllocator::SlotRef ref;
  ref.extent = static_cast<uint32_t>(where[0] >> 32);
  ref.slot = static_cast<uint32_t>(where[0]);
  ref.offset = where[1];
  store->DropCorrupt(key, ref, generation);
}

Status DiskSlabStore::Range(const BlockKey& key, uint64_t offset,
                            uint64_t length, std::string* out,
                            size_t* value_len) {
  if (!Serving()) return Status::kIOError;
  const std::string fn = key.Filename();
  SlabAllocator::SlotRef ref;
  uint32_t plen = 0;
  PayloadInfo info;
  uint64_t generation = 0;
  if (!AcquireForRead(key, fn, &ref, &plen, &info, &generation))
    return Serving() ? Status::kNotFound : Status::kIOError;
  Status st = Status::kOk;
  bool corrupt = false;
  if (offset > plen) {
    st = Status::kInvalid;
    out->clear();
  } else if (offset == plen) {
    out->clear();
  } else {
    const uint64_t avail = plen - offset;
    const uint64_t n = std::min(length ? length : avail, avail);
    out->resize(static_cast<size_t>(n));
    if (n && !PreadAll(extent_fds_[ref.extent], &(*out)[0], static_cast<size_t>(n),
                       ref.offset + offset))
      st = Status::kIOError;
    // A whole value is checked; a slice cannot be.
    else if (offset == 0 && n == plen && info.has_crc)
      corrupt = Crc32c(out->data(), out->size()) != info.crc;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!ReleaseInflightLocked(key, fn)) st = Status::kIOError;
  }
  if (st == Status::kOk && corrupt) {
    out->clear();
    DropCorrupt(key, ref, generation);
    return Status::kNotFound;
  }
  if (st == Status::kOk && value_len) *value_len = plen;
  return st;
}

Status DiskSlabStore::RangeInto(const BlockKey& key, uint64_t offset,
                                uint64_t length, char* dst, size_t dst_cap,
                                size_t* out_len, size_t* value_len) {
  if (out_len) *out_len = 0;
  if (!Serving()) return Status::kIOError;
  const std::string fn = key.Filename();
  SlabAllocator::SlotRef ref;
  uint32_t plen = 0;
  PayloadInfo info;
  uint64_t generation = 0;
  if (!AcquireForRead(key, fn, &ref, &plen, &info, &generation))
    return Serving() ? Status::kNotFound : Status::kIOError;
  Status st = Status::kOk;
  size_t got = 0;
  if (offset > plen) {
    st = Status::kInvalid;
  } else if (offset < plen) {
    uint64_t n = std::min(length ? length : (plen - offset), static_cast<uint64_t>(plen - offset));
    if (n > dst_cap) n = dst_cap;
    if (n && !PreadAll(extent_fds_[ref.extent], dst, static_cast<size_t>(n), ref.offset + offset))
      st = Status::kIOError;
    else got = static_cast<size_t>(n);
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!ReleaseInflightLocked(key, fn)) st = Status::kIOError;
  }
  if (st == Status::kOk && offset == 0 && got == plen && info.has_crc &&
      Crc32c(dst, got) != info.crc) {
    DropCorrupt(key, ref, generation);
    return Status::kNotFound;
  }
  if (st == Status::kOk && out_len) *out_len = got;
  if (st == Status::kOk && value_len) *value_len = plen;
  return st;
}

void DiskSlabStore::ForEachKey(
    const std::function<void(const BlockKey&)>& fn) const {
  std::lock_guard<std::mutex> lk(mu_);
  for (const auto& entry : payload_len_) fn(entry.first);
}

bool DiskSlabStore::IsCached(const BlockKey& key) const {
  if (!Serving()) return false;
  std::lock_guard<std::mutex> lk(mu_);
  // Commit-gated (matches what a Range would hit): an in-flight write or a
  // deferred-removed key reads as absent.
  return payload_len_.count(key) > 0;
}
Status DiskSlabStore::Lookup(const BlockKey& key, ValueMetadata* out) const {
  if (!Serving()) return Status::kIOError;
  if (out == nullptr) return Status::kInvalid;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = payload_len_.find(key);
  if (it == payload_len_.end()) return Status::kNotFound;
  out->value_len = it->second.len;
  out->generation = alloc_->Generation(key);
  return Status::kOk;
}


Status DiskSlabStore::Remove(const BlockKey& key) {
  if (!Serving()) return Status::kIOError;
  const std::string fn = key.Filename();
  std::lock_guard<std::mutex> lk(mu_);
  return RemoveLocked(key, fn);
}

Status DiskSlabStore::RemoveLocked(const BlockKey& key, const std::string& fn) {
  SlabAllocator::SlotRef ref;
  if (!alloc_->Get(key, &ref)) return Status::kNotFound;
  if (inflight_.count(fn)) {
    // An unlocked pread/pwrite holds this slot, so its physical removal is
    // deferred to the last releaser; readers gate off immediately via the
    // payload_len_ erase. The record is invalidated before this Remove is
    // acknowledged: a committed key (readers in flight) has a valid record in
    // slots.tbl, and leaving it there until the last reader finished meant a
    // process killed in that window kept a key whose removal it had confirmed.
    // An uncommitted key (a write in flight) has no record yet; its writer
    // sees the deferral and never writes one. SlabAllocator's own
    // deferred-remove state remains a final defense for callers that miss this
    // higher-level ordering.
    if (payload_len_.count(key) != 0 &&
        !WriteRecord(ref, key, 0, /*valid=*/false))
      return Status::kIOError;
    deferred_remove_.insert(fn);
    ++deferred_remove_total_;
    ErasePayloadLocked(key);
    return Status::kOk;
  }
  if (!WriteRecord(ref, key, 0, /*valid=*/false))
    return Status::kIOError;
  alloc_->Remove(key);
  ErasePayloadLocked(key);
  return Status::kOk;
}

size_t DiskSlabStore::Count() const { return alloc_ ? alloc_->Count() : 0; }
uint64_t DiskSlabStore::UsedBytes() const {
  return alloc_ ? alloc_->UsedBytes() : 0;
}
uint64_t DiskSlabStore::TenantUsedBytes(uint64_t tenant_hash) const {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = tenant_used_bytes_.find(tenant_hash);
  return it == tenant_used_bytes_.end() ? 0 : it->second;
}
uint64_t DiskSlabStore::Capacity() const {
  return alloc_ ? alloc_->Capacity() : 0;
}
uint64_t DiskSlabStore::Evictions() const {
  return alloc_ ? alloc_->Evictions() : 0;
}
uint64_t DiskSlabStore::EvictedBytes() const {
  std::lock_guard<std::mutex> lk(mu_);
  return evicted_bytes_;
}

// One reclaimer pass, two phases per hot class (new inserts since last pass):
//
// GROW: on a demand shift over a full store, the hot class should absorb
// capacity from cold classes instead of eating itself -- Put's inline order
// (EvictOneFrom before StealExtentFor) keeps a new class at its current size
// forever (self-eviction always succeeds once it has any unpinned resident),
// so a workload's new value size retains only a sliver of its writes. Move up
// to kGrowExtentsPerTick extents per tick from the coldest donors (no recent
// inserts, or 4x less demand). A donor that is being written keeps its
// striping width (StripeWays) of extents; an idle one (no insert since the
// last pass) gives any, its empty ones first. StealFrom still refuses an
// extent whose residents are not much colder than the hot class's own.
//
// RECLAIM: then top free slots up to the demand-driven watermark
// (SlabAllocator::FreeSlotTarget: ~2 intervals of the insert rate, between
// 64 MiB and 1 GiB of slots, at most 1/4 of the class) in bounded batches per
// lock hold, so Put never waits behind an inline CLOCK sweep.
void DiskSlabStore::ReclaimTick(
    const std::function<void()>& after_watermark_evict) {
  if (!Serving()) return;
  if (retain_enabled_) {
    // In batches, letting go of the allocator's lock in between: a bucket can
    // hold every resident that was protected with one deadline, and reads
    // and writes wait for that lock. The pause is what lets them have it: a
    // thread that unlocks and locks again at once, or merely yields, takes
    // the mutex back before a waiter has woken up (measured: batches without
    // a pause kept a reader waiting as long as one unbroken hold did). The
    // price: a large bucket now takes longer to expire in wall time, and the
    // duties below (watermark eviction, rebalancing) wait that much longer.
    const uint32_t now_s = RetainNowS();
    bool more = false;
    do {
      alloc_->ExpireRetention(now_s, kRetainExpireBatch, &more);
      if (more) std::this_thread::sleep_for(kRetainExpirePause);
    } while (more);
  }
  // Successful NEW commits renew pressure eligibility. Inactive history
  // expires after 128 quiet observations; required active drain is preserved.
  // Sampling and composite mutation share mu_.
  if (evict_high_bytes_ != 0) {
    const auto started = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t used = alloc_->UsedBytes();
    // Retain the exact input of the unchanged high predicate before eviction.
    if (used > evict_high_bytes_) {
      ++watermark_high_observations_;
      watermark_last_high_bytes_ = used;
      watermark_peak_high_bytes_ = std::max(watermark_peak_high_bytes_, used);
    }
    watermark_latch_.BeginTick(used, evict_high_bytes_,
                              evict_low_bytes_, new_put_bytes_since_tick_);
    new_put_bytes_since_tick_ = 0;
    watermark_active_.store(watermark_latch_.active, std::memory_order_relaxed);
    if (watermark_latch_.active) {
      auto& evicted = watermark_evicted_;
      evicted.clear();
      const uint64_t used_before = alloc_->UsedBytes();
      watermark_selector_call_ = true;
      alloc_->EvictColdToTarget(evict_low_bytes_,
                               evict_max_victims_per_tick_, &evicted);
      watermark_selector_call_ = false;
      const uint64_t used_after = alloc_->UsedBytes();
      if (used_after < used_before)
        watermark_freed_slot_bytes_.fetch_add(used_before - used_after,
                                               std::memory_order_relaxed);
      if (!evicted.empty()) {
        if (after_watermark_evict) after_watermark_evict();
        for (const BlockKey& key : evicted)
          evicted_bytes_ += ErasePayloadLocked(key);
      }
      watermark_latch_.EndTick(alloc_->UsedBytes(), evict_low_bytes_);
      watermark_active_.store(watermark_latch_.active, std::memory_order_relaxed);
      const uint64_t elapsed = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - started)
              .count());
      watermark_ticks_.fetch_add(1, std::memory_order_relaxed);
      watermark_last_tick_us_.store(elapsed, std::memory_order_relaxed);
      uint64_t observed =
          watermark_max_tick_us_.load(std::memory_order_relaxed);
      while (elapsed > observed &&
             !watermark_max_tick_us_.compare_exchange_weak(
                 observed, elapsed, std::memory_order_relaxed)) {
      }
    } else {
      // Inactive observations must complete too; expiry itself does no work.
      watermark_latch_.EndTick(alloc_->UsedBytes(), evict_low_bytes_);
    }
  }
  if (opt_.balance) {
    std::vector<BlockKey> evicted;
    size_t moved = 0;
    std::chrono::steady_clock::time_point started, released;
    {
      std::lock_guard<std::mutex> lk(mu_);
      started = std::chrono::steady_clock::now();  // the hold, not the wait
      moved = alloc_->BalanceTailAges(opt_.balance_ratio_pct,
                                      opt_.balance_moves_per_tick, &evicted);
      for (const BlockKey& key : evicted)
        evicted_bytes_ += ErasePayloadLocked(key);
      released = std::chrono::steady_clock::now();
    }
    if (moved > 0) {
      const uint64_t held = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(released -
                                                                started)
              .count());
      uint64_t seen = balance_max_hold_us_.load(std::memory_order_relaxed);
      while (held > seen && !balance_max_hold_us_.compare_exchange_weak(
                                seen, held, std::memory_order_relaxed)) {
      }
    }
  }
  const auto classes = alloc_->Classes();
  if (reclaim_last_puts_.size() < classes.size())
    reclaim_last_puts_.resize(classes.size(), 0);
  std::vector<uint64_t> delta(classes.size(), 0);
  std::vector<uint32_t> extents(classes.size(), 0);
  for (size_t i = 0; i < classes.size(); ++i) {
    delta[i] = classes[i].puts - reclaim_last_puts_[i];
    reclaim_last_puts_[i] = classes[i].puts;
    extents[i] = classes[i].extents;
  }
  for (size_t i = 0; i < classes.size(); ++i) {
    if (delta[i] == 0) continue;  // no write demand on this class
    const auto& c = classes[i];
    size_t free_now = c.free_slots;
    // Growth aims at the free-slot target without its quarter-of-the-class
    // bound: a class too small for its writers is what growth is for.
    const size_t want = SlabAllocator::FreeSlotTarget(
        delta[i], c.slot_size, std::numeric_limits<size_t>::max());
    // -- GROW --
    if (free_now < want && c.slots_per_extent > 0 && alloc_->PoolExtents() == 0) {
      size_t need_ext =
          (want - free_now + c.slots_per_extent - 1) / c.slots_per_extent;
      need_ext = std::min<size_t>(need_ext, kGrowExtentsPerTick);
      while (need_ext > 0) {
        const size_t donor =
            SlabAllocator::ColdestGrowDonor(classes, delta, extents, i,
                                            alloc_->StripeWays());
        if (donor == classes.size()) break;
        std::vector<BlockKey> evicted;
        bool ok;
        {
          std::lock_guard<std::mutex> lk(mu_);
          ok = alloc_->StealFrom(donor, i, &evicted);
          for (const BlockKey& key : evicted)
            evicted_bytes_ += ErasePayloadLocked(key);
        }
        if (!ok) { extents[donor] = 0; continue; }  // donor all pinned: try next
        extents[donor]--;
        rebalanced_.fetch_add(1, std::memory_order_relaxed);
        free_now += c.slots_per_extent;
        --need_ext;
      }
    }
    // -- RECLAIM --
    const size_t target = SlabAllocator::FreeSlotTarget(
        delta[i], c.slot_size, c.resident + free_now);
    if (free_now >= target) continue;
    size_t budget = 4096;  // per-tick per-class bound
    for (;;) {
      std::vector<BlockKey> evicted;
      const size_t batch = std::min<size_t>(128, budget);
      size_t got;
      {
        std::lock_guard<std::mutex> lk(mu_);
        got = alloc_->ReclaimClass(i, target, batch, &evicted);
        for (const BlockKey& key : evicted)
          evicted_bytes_ += ErasePayloadLocked(key);
      }
      if (got > 0) reclaimed_.fetch_add(got, std::memory_order_relaxed);
      budget -= std::min(budget, got);
      // A partial batch means ReclaimClass stopped for an internal reason --
      // target reached, everything pinned, or an extent went back to the pool
      // (its cascade-shrink guard). Re-invoking would defeat that guard.
      if (got < batch || budget == 0) break;
    }
  }
}

std::vector<SlabAllocator::ClassStat> DiskSlabStore::ClassStats() const {
  return alloc_ ? alloc_->Classes()
                : std::vector<SlabAllocator::ClassStat>{};
}

DiskSlabStore::Stats DiskSlabStore::GetStats() const {
  Stats st;
  st.dio_write_fallbacks =
      dio_write_fallbacks_.load(std::memory_order_relaxed);
  st.put_no_slot = put_no_slot_.load(std::memory_order_relaxed);
  st.put_busy = put_busy_.load(std::memory_order_relaxed);
  st.dio_read_fallbacks =
      dio_read_fallbacks_.load(std::memory_order_relaxed);
  st.table_syncs = table_syncs_.load(std::memory_order_relaxed);
  st.bind_wipes = bind_wipes_.load(std::memory_order_relaxed);
  st.payload_crc_failures = payload_crc_failures_.load(std::memory_order_relaxed);
  st.metadata_io_errors =
      metadata_io_errors_.load(std::memory_order_relaxed);
  st.unclean_resets = unclean_resets_.load(std::memory_order_relaxed);
  st.warm_restarts = warm_restarts_.load(std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> lk(trust_mu_);
    st.trust_tokens_held = trust_token_held_ ? 1 : 0;
  }
  st.eviction_record_clears =
      eviction_record_clears_.load(std::memory_order_relaxed);
  st.record_writes = record_writes_.load(std::memory_order_relaxed);
  st.table_rebuilt = table_rebuilt_;
  st.rebuild_corrupt_records = rebuild_corrupt_records_;
  st.rebuild_rejected_records = rebuild_rejected_records_;
  st.rebuild_scanned_bytes = rebuild_scanned_bytes_;
  st.rebuild_scan_chunks = rebuild_scan_chunks_;
  st.rebuild_sparse_ranges = rebuild_sparse_ranges_;
  st.rebuild_sequential_fallbacks = rebuild_sequential_fallbacks_;
  st.rebuild_mmap_scans = rebuild_mmap_scans_;
  st.open_fallocate_skipped = open_fallocate_skipped_;
  st.open_extents_us = open_extents_us_;
  st.open_scan_us = open_scan_us_;
  st.open_restore_us = open_restore_us_;
  st.capacity_bytes =
      static_cast<uint64_t>(opt_.extent_bytes) * num_extents_;
  st.failed = !Healthy();
  st.failed_disks = st.failed ? 1 : 0;
  if (alloc_) {
    st.steals = alloc_->Steals();
    st.cold_steals = alloc_->ColdSteals();
    st.watermark_evictions = alloc_->WatermarkEvictions();
    st.watermark_extent_clears =
        watermark_extent_clears_.load(std::memory_order_relaxed);
    st.watermark_slot_removals = alloc_->WatermarkEvictions();
    st.watermark_slot_record_clears =
        watermark_slot_record_clears_.load(std::memory_order_relaxed);
    st.watermark_record_clear_bytes =
        watermark_record_clear_bytes_.load(std::memory_order_relaxed);
    st.watermark_freed_slot_bytes =
        watermark_freed_slot_bytes_.load(std::memory_order_relaxed);
    st.watermark_scan_visits = alloc_->WatermarkScanVisits();
    st.watermark_max_victims_per_tick = evict_max_victims_per_tick_;
    st.watermark_max_visits_per_tick = 4 * evict_max_victims_per_tick_;
    st.watermark_ticks =
        watermark_ticks_.load(std::memory_order_relaxed);
    st.watermark_active =
        watermark_active_.load(std::memory_order_relaxed) ? 1 : 0;
    st.watermark_last_tick_us =
        watermark_last_tick_us_.load(std::memory_order_relaxed);
    st.watermark_max_tick_us =
        watermark_max_tick_us_.load(std::memory_order_relaxed);
    st.balance_moves = alloc_->BalanceMoves();
    st.balance_max_hold_us =
        balance_max_hold_us_.load(std::memory_order_relaxed);
    st.extent_returns = alloc_->ExtentReturns();
    st.allocated_bytes = alloc_->UsedBytes();
    st.allocator_objects = alloc_->Count();
    const auto classes = alloc_->Classes();
    st.class_count = classes.size();
    for (const auto& cls : classes) st.bound_extents += cls.extents;
    st.pool_extents = alloc_->PoolExtents();
  }
  std::lock_guard<std::mutex> lk(mu_);
  st.payload_bytes = committed_payload_bytes_;
  st.committed_objects = payload_len_.size();
  st.deferred_removes = deferred_remove_total_;
  st.inflight = inflight_.size();
  st.prep_holds = prep_holds_.size();
  st.reclaimed_slots = reclaimed_.load(std::memory_order_relaxed);
  st.rebalanced_extents = rebalanced_.load(std::memory_order_relaxed);
  st.batched_writes = batched_writes_.load(std::memory_order_relaxed);
  st.uring_write_batches =
      uring_write_batches_.load(std::memory_order_relaxed);
  return st;
}

}  // namespace dfkv
