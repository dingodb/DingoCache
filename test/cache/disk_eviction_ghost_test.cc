#include "cache/disk_eviction_ghost.h"

#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// Third-party headers.
#include <gtest/gtest.h>

#include "cache/disk_cache_group.h"
#include "cache/kv_node_server.h"
#include "cache/log_store.h"
#include "cache/ram_tier.h"
#include "cache/store_engine.h"
#include "common/kv_types.h"
#include "common/status.h"
#include "transport/wire.h"

namespace dfkv {

class KvNodeServerTestPeer {
 public:
  static std::unique_ptr<KvNodeServer> Make(DiskCacheGroup::Options options) {
    return std::unique_ptr<KvNodeServer>(new KvNodeServer(std::move(options)));
  }

  static void EnableWriteAroundRam(KvNodeServer* server) {
    RamTier::Options opt;
    opt.bytes = 16ULL * 4096ULL;
    opt.large_reserve_bytes = 0;
    opt.reclaim_interval_ms = 0;
    opt.is_persisted = [server](const BlockKey& key) {
      return server->group_.IsCached(key);
    };
    opt.disk_generation = [server](const BlockKey& key) {
      return server->DiskGeneration(key);
    };
    server->ram_ = std::make_unique<RamTier>(
        opt, [server](const BlockKey& key, char* data, size_t len, size_t cap) {
          return server->group_.CacheDirect(key, data, len, cap);
        });
    server->ram_write_back_ = false;
    server->ram_ack_enabled_ = false;
  }
};

namespace {

namespace fs = std::filesystem;

static_assert(!std::is_copy_constructible_v<DiskEvictionGhost>);
static_assert(!std::is_move_constructible_v<DiskEvictionGhost>);
static_assert(!std::is_copy_assignable_v<DiskEvictionGhost>);
static_assert(!std::is_move_assignable_v<DiskEvictionGhost>);

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    const char* prev = std::getenv(name);
    if (prev != nullptr) {
      had_prev_ = true;
      prev_ = prev;
    }
    if (value != nullptr) {
      ::setenv(name, value, 1);
    } else {
      ::unsetenv(name);
    }
  }
  ~ScopedEnv() {
    if (had_prev_) {
      ::setenv(name_.c_str(), prev_.c_str(), 1);
    } else {
      ::unsetenv(name_.c_str());
    }
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  std::string name_;
  bool had_prev_ = false;
  std::string prev_;
};

class ScopedTempDir {
 public:
  explicit ScopedTempDir(const char* tag) {
    const fs::path base = fs::temp_directory_path();
    path_ = base / (std::string("dfkv_ghost_") + tag + "_" +
                    std::to_string(static_cast<long>(::getpid())));
    std::error_code ec;
    fs::remove_all(path_, ec);
    fs::create_directories(path_, ec);
  }
  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }
  const fs::path& path() const { return path_; }

 private:
  fs::path path_;
};

BlockKey TestKey(uint64_t id, uint64_t tenant = 1) {
  return BlockKey{0xabc0000000000000ULL ^ id, id + 1, tenant};
}

std::string MakePayload(uint64_t id, size_t len) {
  std::string out(len, '\0');
  for (size_t i = 0; i < len; ++i) {
    out[i] = static_cast<char>((id * 131 + i * 17) & 0xff);
  }
  return out;
}

TEST(DiskEvictionGhostTest, ZeroCapacityIsDisabled) {
  DiskEvictionGhost ghost(0);
  EXPECT_FALSE(ghost.RecordEviction({1, 2, 3}, 0));
  EXPECT_FALSE(ghost.LookupEvictionAge({1, 2, 3}, 1).has_value());
  const DiskEvictionGhost::Snapshot snapshot = ghost.GetSnapshot();
  EXPECT_EQ(snapshot.capacity, 0U);
  EXPECT_EQ(snapshot.retained, 0U);
  EXPECT_FALSE(snapshot.capacity_limited);
  EXPECT_FALSE(snapshot.oldest_evicted_at_sec.has_value());
  EXPECT_FALSE(snapshot.newest_evicted_at_sec.has_value());
}

TEST(DiskEvictionGhostTest, EmptyAndZeroTimestampAreDistinct) {
  DiskEvictionGhost ghost(2);
  EXPECT_FALSE(ghost.GetSnapshot().oldest_evicted_at_sec.has_value());
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 0));
  EXPECT_EQ(ghost.LookupEvictionAge({1, 0}, 0), 0U);
  EXPECT_EQ(ghost.LookupEvictionAge({1, 0}, 7), 7U);
  const DiskEvictionGhost::Snapshot snapshot = ghost.GetSnapshot();
  EXPECT_EQ(snapshot.capacity, 2U);
  EXPECT_EQ(snapshot.retained, 1U);
  EXPECT_FALSE(snapshot.capacity_limited);
  EXPECT_EQ(snapshot.oldest_evicted_at_sec, 0U);
  EXPECT_EQ(snapshot.newest_evicted_at_sec, 0U);
}

TEST(DiskEvictionGhostTest, FullCapacityDiscardsOldestNotMostRecentlyQueried) {
  DiskEvictionGhost ghost(2);
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 10));
  ASSERT_TRUE(ghost.RecordEviction({2, 0}, 20));
  EXPECT_EQ(ghost.LookupEvictionAge({1, 0}, 25), 15U);
  ASSERT_TRUE(ghost.RecordEviction({3, 0}, 30));
  EXPECT_FALSE(ghost.LookupEvictionAge({1, 0}, 40).has_value());
  EXPECT_EQ(ghost.LookupEvictionAge({2, 0}, 40), 20U);
  EXPECT_EQ(ghost.LookupEvictionAge({3, 0}, 40), 10U);
  const DiskEvictionGhost::Snapshot snapshot = ghost.GetSnapshot();
  EXPECT_EQ(snapshot.retained, 2U);
  EXPECT_TRUE(snapshot.capacity_limited);
  EXPECT_EQ(snapshot.oldest_evicted_at_sec, 20U);
  EXPECT_EQ(snapshot.newest_evicted_at_sec, 30U);
}

TEST(DiskEvictionGhostTest, DuplicateEvictionRefreshesWithoutCapacityLoss) {
  DiskEvictionGhost ghost(2);
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 10));
  ASSERT_TRUE(ghost.RecordEviction({2, 0}, 20));
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 30));
  EXPECT_EQ(ghost.GetSnapshot().retained, 2U);
  EXPECT_FALSE(ghost.GetSnapshot().capacity_limited);
  EXPECT_EQ(ghost.GetSnapshot().oldest_evicted_at_sec, 20U);
  EXPECT_EQ(ghost.LookupEvictionAge({1, 0}, 35), 5U);
  ASSERT_TRUE(ghost.RecordEviction({3, 0}, 40));
  EXPECT_FALSE(ghost.LookupEvictionAge({2, 0}, 50).has_value());
  EXPECT_EQ(ghost.LookupEvictionAge({1, 0}, 50), 20U);
}

TEST(DiskEvictionGhostTest, EveryKeyWordIncludingTenantParticipatesInIdentity) {
  DiskEvictionGhost ghost(4);
  const BlockKey keys[] = {{1, 2, 3}, {2, 2, 3}, {1, 3, 3}, {1, 2, 4}};
  for (size_t i = 0; i < 4; ++i) {
    ASSERT_TRUE(ghost.RecordEviction(keys[i], i));
  }
  EXPECT_EQ(ghost.GetSnapshot().retained, 4U);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(ghost.LookupEvictionAge(keys[i], 10), 10 - i);
  }
  EXPECT_FALSE(ghost.LookupEvictionAge({1, 2, 5}, 10).has_value());
}

TEST(DiskEvictionGhostTest, RegressingRecordDoesNotChangeHistoryOrDiscard) {
  DiskEvictionGhost ghost(1);
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 20));
  EXPECT_FALSE(ghost.RecordEviction({2, 0}, 19));
  EXPECT_FALSE(ghost.RecordEviction({1, 0}, 19));
  EXPECT_EQ(ghost.LookupEvictionAge({1, 0}, 30), 10U);
  EXPECT_FALSE(ghost.LookupEvictionAge({2, 0}, 30).has_value());
  EXPECT_FALSE(ghost.LookupEvictionAge({1, 0}, 19).has_value());
  const DiskEvictionGhost::Snapshot snapshot = ghost.GetSnapshot();
  EXPECT_EQ(snapshot.retained, 1U);
  EXPECT_FALSE(snapshot.capacity_limited);
  EXPECT_EQ(snapshot.oldest_evicted_at_sec, 20U);
  EXPECT_EQ(snapshot.newest_evicted_at_sec, 20U);
  EXPECT_FALSE(snapshot.lost_through_sec.has_value());
  EXPECT_FALSE(snapshot.loss_time_unknown);
}

TEST(DiskEvictionGhostTest, EqualTimesStillExposeCapacityTruncation) {
  DiskEvictionGhost ghost(1);
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 5));
  ASSERT_TRUE(ghost.RecordEviction({2, 0}, 5));
  const DiskEvictionGhost::Snapshot snapshot = ghost.GetSnapshot();
  EXPECT_EQ(snapshot.oldest_evicted_at_sec, 5U);
  EXPECT_EQ(snapshot.newest_evicted_at_sec, 5U);
  EXPECT_TRUE(snapshot.capacity_limited);
  EXPECT_FALSE(ghost.LookupEvictionAge({1, 0}, 5).has_value());
  EXPECT_EQ(ghost.LookupEvictionAge({2, 0}, 5), 0U);
}

TEST(DiskEvictionGhostTest, QueriesDoNotConsumeOrInventDemandEvidence) {
  DiskEvictionGhost ghost(1);
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 10));
  for (unsigned int i = 0; i < 10; ++i) {
    EXPECT_EQ(ghost.LookupEvictionAge({1, 0}, 20), 10U);
  }
  EXPECT_FALSE(ghost.LookupEvictionAge({2, 0}, 20).has_value());
  EXPECT_EQ(ghost.GetSnapshot().retained, 1U);
  EXPECT_EQ(ghost.GetSnapshot().newest_evicted_at_sec, 10U);
}

TEST(DiskEvictionGhostTest, MaximumTimeDoesNotOverflowAge) {
  DiskEvictionGhost ghost(2);
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 0));
  ASSERT_TRUE(ghost.RecordEviction({2, 0}, kMax));
  EXPECT_EQ(ghost.LookupEvictionAge({1, 0}, kMax), kMax);
  EXPECT_EQ(ghost.LookupEvictionAge({2, 0}, kMax), 0U);
  EXPECT_FALSE(ghost.RecordEviction({3, 0}, kMax - 1));
  EXPECT_EQ(ghost.GetSnapshot().retained, 2U);
}

TEST(DiskEvictionGhostTest, DisabledAndFreshOwnersHaveNoLossBoundary) {
  DiskEvictionGhost disabled(0);
  disabled.NoteDroppedEviction(0);
  disabled.NoteDroppedEviction(std::nullopt);
  EXPECT_FALSE(disabled.GetSnapshot().lost_through_sec.has_value());
  EXPECT_FALSE(disabled.GetSnapshot().loss_time_unknown);
  DiskEvictionGhost enabled(1);
  ASSERT_TRUE(enabled.RecordEviction({1, 0}, 0));
  ASSERT_TRUE(enabled.RecordEviction({1, 0}, 10));
  EXPECT_FALSE(enabled.GetSnapshot().lost_through_sec.has_value());
  EXPECT_FALSE(enabled.GetSnapshot().loss_time_unknown);
}

TEST(DiskEvictionGhostTest, CapacityLossUsesRemovedTimeNotIncomingTime) {
  DiskEvictionGhost ghost(2);
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 0));
  ASSERT_TRUE(ghost.RecordEviction({2, 0}, 5));
  ASSERT_TRUE(ghost.RecordEviction({3, 0}, 10));
  EXPECT_EQ(ghost.GetSnapshot().lost_through_sec, 0U);
  ASSERT_TRUE(ghost.RecordEviction({2, 0}, 20));
  EXPECT_EQ(ghost.GetSnapshot().lost_through_sec, 0U);
  ASSERT_TRUE(ghost.RecordEviction({4, 0}, 30));
  EXPECT_EQ(ghost.GetSnapshot().lost_through_sec, 10U);
  EXPECT_FALSE(ghost.GetSnapshot().loss_time_unknown);
}

TEST(DiskEvictionGhostTest, EqualTimeLossBoundaryExcludesTheEntireSecond) {
  DiskEvictionGhost ghost(1);
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 5));
  ASSERT_TRUE(ghost.RecordEviction({2, 0}, 5));
  EXPECT_EQ(ghost.GetSnapshot().lost_through_sec, 5U);
  EXPECT_EQ(ghost.GetSnapshot().oldest_evicted_at_sec, 5U);
  EXPECT_FALSE(ghost.LookupEvictionAge({1, 0}, 5));
  EXPECT_EQ(ghost.LookupEvictionAge({2, 0}, 5), 0U);
}

TEST(DiskEvictionGhostTest, KnownDropsAdvanceByMaximumWithoutChangingHistory) {
  DiskEvictionGhost ghost(1);
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 0));
  ghost.NoteDroppedEviction(0);
  EXPECT_EQ(ghost.GetSnapshot().lost_through_sec, 0U);
  ghost.NoteDroppedEviction(50);
  ghost.NoteDroppedEviction(3);
  ASSERT_TRUE(ghost.RecordEviction({2, 0}, 10));
  EXPECT_EQ(ghost.GetSnapshot().lost_through_sec, 50U);
  ghost.NoteDroppedEviction(std::nullopt);
  EXPECT_EQ(ghost.GetSnapshot().lost_through_sec, 50U);
  EXPECT_TRUE(ghost.GetSnapshot().loss_time_unknown);
  EXPECT_EQ(ghost.GetSnapshot().retained, 1U);
  EXPECT_EQ(ghost.LookupEvictionAge({2, 0}, 10), 0U);
  EXPECT_EQ(ghost.GetSnapshot().lost_through_sec, 50U);
}

TEST(DiskEvictionGhostTest, UnknownTimeLossStaysStickyUntilReconstruction) {
  DiskEvictionGhost ghost(1);
  ghost.NoteDroppedEviction(std::nullopt);
  EXPECT_TRUE(ghost.GetSnapshot().loss_time_unknown);
  EXPECT_FALSE(ghost.GetSnapshot().lost_through_sec.has_value());
  ghost.NoteDroppedEviction(7);
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 20));
  ASSERT_TRUE(ghost.RecordEviction({2, 0}, 30));
  EXPECT_TRUE(ghost.GetSnapshot().loss_time_unknown);
  EXPECT_EQ(ghost.GetSnapshot().lost_through_sec, 20U);
  const DiskEvictionGhost reconstructed(1);
  EXPECT_FALSE(reconstructed.GetSnapshot().loss_time_unknown);
  EXPECT_FALSE(reconstructed.GetSnapshot().lost_through_sec.has_value());
}

TEST(DiskEvictionGhostTest, MaximumLossTimeNeedsNoIncrementOrWrapping) {
  DiskEvictionGhost ghost(1);
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, kMax));
  ASSERT_TRUE(ghost.RecordEviction({2, 0}, kMax));
  EXPECT_EQ(ghost.GetSnapshot().lost_through_sec, kMax);
  ghost.NoteDroppedEviction(0);
  EXPECT_EQ(ghost.GetSnapshot().lost_through_sec, kMax);
  EXPECT_EQ(ghost.LookupEvictionAge({2, 0}, kMax), 0U);
}

TEST(DiskEvictionGhostTest, WindowRequiresEnabledOwnerAndBothKnownBounds) {
  const DiskEvictionGhost disabled(0, 0);
  EXPECT_FALSE(disabled.GetSnapshot(1).window_after_sec);
  EXPECT_FALSE(disabled.GetSnapshot(1).window_through_sec);
  const DiskEvictionGhost unknown_start(2);
  EXPECT_FALSE(unknown_start.GetSnapshot(1).window_after_sec);
  EXPECT_FALSE(unknown_start.GetSnapshot(1).window_through_sec);
  const DiskEvictionGhost known_start(2, 0);
  EXPECT_FALSE(known_start.GetSnapshot().window_after_sec);
  EXPECT_FALSE(known_start.GetSnapshot().window_through_sec);
  EXPECT_EQ(known_start.GetSnapshot(0).window_after_sec, 0U);
  EXPECT_EQ(known_start.GetSnapshot(0).window_through_sec, 0U);
}

TEST(DiskEvictionGhostTest,
     EmptyWindowUsesOwnerStartAndResetsOnReconstruction) {
  DiskEvictionGhost ghost(2, 13);
  EXPECT_EQ(ghost.GetSnapshot(13).window_after_sec, 13U);
  EXPECT_EQ(ghost.GetSnapshot(13).window_through_sec, 13U);
  EXPECT_FALSE(ghost.GetSnapshot(13).oldest_evicted_at_sec);
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 14));
  ghost.NoteDroppedEviction(std::nullopt);
  EXPECT_FALSE(ghost.GetSnapshot(15).window_after_sec);
  const DiskEvictionGhost reconstructed(2, 15);
  EXPECT_EQ(reconstructed.GetSnapshot(17).window_after_sec, 15U);
  EXPECT_EQ(reconstructed.GetSnapshot(17).window_through_sec, 17U);
  EXPECT_EQ(reconstructed.GetSnapshot(17).retained, 0U);
}

TEST(DiskEvictionGhostTest, WindowExcludesLostSecondNotOldestRetainedRecord) {
  DiskEvictionGhost ghost(2, 0);
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 5));
  ASSERT_TRUE(ghost.RecordEviction({2, 0}, 7));
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 9));
  EXPECT_EQ(ghost.GetSnapshot(10).oldest_evicted_at_sec, 7U);
  EXPECT_EQ(ghost.GetSnapshot(10).window_after_sec, 0U);
  ASSERT_TRUE(ghost.RecordEviction({3, 0}, 12));
  EXPECT_EQ(ghost.GetSnapshot(12).window_after_sec, 7U);
  EXPECT_EQ(ghost.GetSnapshot(12).window_through_sec, 12U);
  ASSERT_TRUE(ghost.RecordEviction({4, 0}, 12));
  EXPECT_EQ(ghost.GetSnapshot(12).window_after_sec, 9U);
  ASSERT_TRUE(ghost.RecordEviction({5, 0}, 12));
  EXPECT_EQ(ghost.GetSnapshot(12).window_after_sec, 12U);
  EXPECT_EQ(ghost.GetSnapshot(12).window_through_sec, 12U);
}

TEST(DiskEvictionGhostTest,
     WindowKnownLossCanAdvanceButUnknownLossStaysSticky) {
  DiskEvictionGhost ghost(2, 2);
  ghost.NoteDroppedEviction(5);
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 6));
  EXPECT_EQ(ghost.GetSnapshot(6).window_after_sec, 5U);
  EXPECT_EQ(ghost.GetSnapshot(6).window_through_sec, 6U);
  ghost.NoteDroppedEviction(std::nullopt);
  ASSERT_TRUE(ghost.RecordEviction({2, 0}, 7));
  EXPECT_FALSE(ghost.GetSnapshot(8).window_after_sec);
  EXPECT_FALSE(ghost.GetSnapshot(8).window_through_sec);
  EXPECT_EQ(ghost.GetSnapshot(8).retained, 2U);
  EXPECT_EQ(ghost.LookupEvictionAge({1, 0}, 8), 2U);
}

TEST(DiskEvictionGhostTest, WindowRejectsEndBeforeStartLossOrLatestRecord) {
  DiskEvictionGhost ghost(2, 10);
  EXPECT_FALSE(ghost.GetSnapshot(9).window_after_sec);
  EXPECT_FALSE(ghost.GetSnapshot(9).window_through_sec);
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, 15));
  EXPECT_FALSE(ghost.GetSnapshot(14).window_after_sec);
  EXPECT_FALSE(ghost.GetSnapshot(14).window_through_sec);
  ghost.NoteDroppedEviction(20);
  EXPECT_FALSE(ghost.GetSnapshot(19).window_after_sec);
  EXPECT_FALSE(ghost.GetSnapshot(19).window_through_sec);
  EXPECT_EQ(ghost.GetSnapshot(20).window_after_sec, 20U);
  EXPECT_EQ(ghost.GetSnapshot(20).window_through_sec, 20U);
  EXPECT_EQ(ghost.GetSnapshot().lost_through_sec, 20U);
  EXPECT_FALSE(ghost.GetSnapshot().loss_time_unknown);
}

TEST(DiskEvictionGhostTest, MaximumWindowBoundaryNeverAddsOrWrapsSeconds) {
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  const DiskEvictionGhost late_owner(1, kMax);
  EXPECT_EQ(late_owner.GetSnapshot(kMax).window_after_sec, kMax);
  EXPECT_EQ(late_owner.GetSnapshot(kMax).window_through_sec, kMax);
  DiskEvictionGhost ghost(1, 0);
  ASSERT_TRUE(ghost.RecordEviction({1, 0}, kMax));
  ASSERT_TRUE(ghost.RecordEviction({2, 0}, kMax));
  EXPECT_EQ(ghost.GetSnapshot(kMax).window_after_sec, kMax);
  EXPECT_EQ(ghost.GetSnapshot(kMax).window_through_sec, kMax);
  EXPECT_FALSE(ghost.GetSnapshot(kMax - 1).window_after_sec);
  EXPECT_FALSE(ghost.GetSnapshot(kMax - 1).window_through_sec);
}

TEST(DiskEvictionGhostTest, LongTraceRemainsBoundedAndRefreshesLatestEvidence) {
  constexpr size_t kCapacity = 3;
  DiskEvictionGhost ghost(kCapacity);
  for (uint64_t time = 0; time < 1000; ++time) {
    const BlockKey key{time % 5, 0};
    ASSERT_TRUE(ghost.RecordEviction(key, time));
    ASSERT_TRUE(ghost.RecordEviction(key, time));
    EXPECT_LE(ghost.GetSnapshot().retained, kCapacity);
    EXPECT_EQ(ghost.LookupEvictionAge(key, time), 0U);
  }
  const DiskEvictionGhost::Snapshot snapshot = ghost.GetSnapshot();
  EXPECT_EQ(snapshot.retained, kCapacity);
  EXPECT_EQ(snapshot.oldest_evicted_at_sec, 997U);
  EXPECT_EQ(snapshot.newest_evicted_at_sec, 999U);
  EXPECT_TRUE(snapshot.capacity_limited);
  EXPECT_FALSE(ghost.LookupEvictionAge({1, 0}, 999).has_value());
}

TEST(LogStoreEvictionGhostTest, DefaultDisabledRecordsNothing) {
  ScopedTempDir tmp("disabled");
  constexpr uint64_t kCapBytes = 32ULL << 20;
  constexpr size_t kValBytes = 900000;
  LogStore::Options opt;
  opt.dir = tmp.path().string();
  opt.capacity_bytes = kCapBytes;
  opt.segment_bytes = 4ULL << 20;
  opt.direct_writes = false;
  bool ok = false;
  LogStore store(opt, &ok);
  ASSERT_TRUE(ok) << store.StartupError();
  EXPECT_FALSE(store.TracksEvictionGhost());

  for (uint64_t id = 0; id < 48; ++id) {
    const std::string payload = MakePayload(id, kValBytes);
    ASSERT_EQ(store.Cache(TestKey(id), payload.data(), payload.size()),
              Status::kOk);
  }
  ASSERT_GT(store.Evictions(), 0U);
  const LogStore::EvictionGhostObservation obs = store.ObserveEvictionGhost();
  EXPECT_EQ(obs.history.capacity, 0U);
  EXPECT_EQ(obs.history.retained, 0U);
  EXPECT_EQ(obs.recorded, 0U);
  EXPECT_EQ(obs.dropped, 0U);
  EXPECT_FALSE(obs.history.window_after_sec.has_value());
}

TEST(LogStoreEvictionGhostTest,
     InlineAndCleanerEvictionsRecordWhileRemoveAndResetBehaveCleanly) {
  ScopedTempDir tmp("inline_and_cleaner");
  constexpr uint64_t kCapBytes = 32ULL << 20;
  constexpr size_t kValBytes = 900000;
  std::atomic<uint32_t> now_s{100};

  // Phase 1: inline reclaim (cleaner disabled) + explicit Remove.
  {
    LogStore::Options opt;
    opt.dir = tmp.path().string();
    opt.capacity_bytes = kCapBytes;
    opt.segment_bytes = 4ULL << 20;
    opt.direct_writes = false;
    opt.cleaner = false;
    opt.preopen = false;
    opt.eviction_ghost_capacity = 64;
    opt.clock = [&now_s]() { return now_s.load(std::memory_order_relaxed); };
    bool ok = false;
    LogStore store(opt, &ok);
    ASSERT_TRUE(ok) << store.StartupError();
    EXPECT_TRUE(store.TracksEvictionGhost());

    const std::string removed_val = MakePayload(9999, kValBytes);
    ASSERT_EQ(
        store.Cache(TestKey(9999), removed_val.data(), removed_val.size()),
        Status::kOk);
    ASSERT_EQ(store.Remove(TestKey(9999)), Status::kOk);
    EXPECT_EQ(store.ObserveEvictionGhost().recorded, 0U);

    now_s.store(120, std::memory_order_relaxed);
    for (uint64_t id = 0; id < 40; ++id) {
      const std::string payload = MakePayload(id, kValBytes);
      ASSERT_EQ(store.Cache(TestKey(id), payload.data(), payload.size()),
                Status::kOk);
    }
    ASSERT_GT(store.GetStats().inline_reclaims, 0U);
    ASSERT_GT(store.Evictions(), 0U);

    now_s.store(135, std::memory_order_relaxed);
    // Removed key must never appear as an eviction ghost match.
    const StoreEngine::EvictionGhostReadWitness removed_witness =
        store.CaptureEvictionGhostRead(TestKey(9999));
    EXPECT_EQ(removed_witness.result,
              StoreEngine::EvictionGhostReadWitness::Result::kNoHistory);

    // Key 0 was evicted during inline reclaim at t=120 -> age 15s at t=135.
    ASSERT_FALSE(store.IsCached(TestKey(0)));
    const StoreEngine::EvictionGhostReadWitness evicted_witness =
        store.CaptureEvictionGhostRead(TestKey(0));
    EXPECT_EQ(evicted_witness.result,
              StoreEngine::EvictionGhostReadWitness::Result::kHistory);
    EXPECT_EQ(evicted_witness.age_sec, 15U);
    store.RecordEvictionGhostMiss(evicted_witness);

    const LogStore::EvictionGhostObservation obs = store.ObserveEvictionGhost();
    EXPECT_EQ(obs.recorded, store.Evictions());
    EXPECT_EQ(obs.dropped, 0U);
    EXPECT_EQ(obs.read_misses, 1U);
    EXPECT_EQ(obs.read_history_matches, 1U);
    EXPECT_EQ(obs.read_entry_snapshot_age_sec, 15U);
    EXPECT_EQ(obs.history.window_after_sec, 100U);
    EXPECT_EQ(obs.history.window_through_sec, 135U);
  }

  // Phase 2: reopen with defer_activation + ResetBeforeActivation resets ghost.
  now_s.store(200, std::memory_order_relaxed);
  {
    LogStore::Options opt;
    opt.dir = tmp.path().string();
    opt.capacity_bytes = kCapBytes;
    opt.segment_bytes = 4ULL << 20;
    opt.direct_writes = false;
    opt.defer_activation = true;
    opt.eviction_ghost_capacity = 64;
    opt.clock = [&now_s]() { return now_s.load(std::memory_order_relaxed); };
    bool ok = false;
    LogStore store(opt, &ok);
    ASSERT_TRUE(ok) << store.StartupError();
    ASSERT_TRUE(store.ResetBeforeActivation());
    now_s.store(210, std::memory_order_relaxed);
    ASSERT_TRUE(store.Activate());
    const LogStore::EvictionGhostObservation obs = store.ObserveEvictionGhost();
    EXPECT_EQ(obs.history.retained, 0U);
    EXPECT_EQ(obs.history.window_after_sec, 210U);
    EXPECT_EQ(obs.history.window_through_sec, 210U);
  }
}

TEST(LogStoreEvictionGhostTest,
     KvNodeServerCorrelatesMissesAcrossAllReadPathsAndRendersPrometheus) {
  ScopedTempDir tmp("node_paths");
  ScopedEnv env_ram("DFKV_RAM_TIER", "off");
  constexpr uint64_t kCapBytes = 32ULL << 20;
  constexpr size_t kValBytes = 900000;
  std::atomic<uint32_t> now_s{500};
  LogStore* raw_log = nullptr;

  DiskCacheGroup::Options group_opt;
  group_opt.cache_dirs = {tmp.path().string()};
  group_opt.capacity_bytes = kCapBytes;
  group_opt.engine_factory = [&now_s, &raw_log](
                                 const std::string& dir,
                                 uint64_t cap) -> std::unique_ptr<StoreEngine> {
    LogStore::Options lo;
    lo.dir = dir;
    lo.capacity_bytes = cap;
    lo.segment_bytes = 4ULL << 20;
    lo.direct_writes = false;
    lo.defer_activation = true;
    lo.eviction_ghost_capacity = 64;
    lo.clock = [&now_s]() { return now_s.load(std::memory_order_relaxed); };
    std::unique_ptr<LogStore> ls = std::make_unique<LogStore>(lo);
    raw_log = ls.get();
    return ls;
  };

  std::unique_ptr<KvNodeServer> srv =
      KvNodeServerTestPeer::Make(std::move(group_opt));
  ASSERT_TRUE(srv->Healthy());
  ASSERT_NE(raw_log, nullptr);

  now_s.store(510, std::memory_order_relaxed);
  for (uint64_t id = 0; id < 48; ++id) {
    const std::string payload = MakePayload(id, kValBytes);
    std::string ignored;
    ASSERT_EQ(srv->ProcessRequestForKey(static_cast<uint8_t>(WireOp::kCache),
                                        TestKey(id), 0, 0, payload.data(),
                                        payload.size(), &ignored),
              Status::kOk);
  }
  ASSERT_GT(raw_log->Evictions(), 0U);

  // Find one evicted key (evicted at t=510) and one live key.
  BlockKey evicted_key{};
  bool found_evicted = false;
  for (uint64_t id = 0; id < 48; ++id) {
    if (!raw_log->IsCached(TestKey(id))) {
      evicted_key = TestKey(id);
      found_evicted = true;
      break;
    }
  }
  ASSERT_TRUE(found_evicted);
  const BlockKey never_seen_key = TestKey(999999);

  // Advance clock to t=530 -> age for evicted_key is 20s.
  now_s.store(530, std::memory_order_relaxed);

  // 1. LookupForGet (RDMA unstaged miss path): match (+20s)
  EXPECT_EQ(srv->LookupForGet(evicted_key), Status::kNotFound);
  // 2. WireOp::kRange (TCP miss path): match (+20s)
  std::string out_str;
  EXPECT_EQ(srv->ProcessRequestForKey(static_cast<uint8_t>(WireOp::kRange),
                                      evicted_key, 0, 0, nullptr, 0, &out_str),
            Status::kNotFound);
  // 3. RangeIntoForKey: match (+20s)
  std::vector<char> dst(4096, 0);
  size_t out_len = 0;
  EXPECT_EQ(srv->RangeIntoForKey(evicted_key, 0, 4096, dst.data(), dst.size(),
                                 &out_len),
            Status::kNotFound);
  // 4. RangeDirectForKey: match (+20s)
  void* raw_aligned = nullptr;
  ASSERT_EQ(::posix_memalign(&raw_aligned, 4096, 8192), 0);
  std::unique_ptr<char, void (*)(void*)> aligned_buf(
      static_cast<char*>(raw_aligned), &std::free);
  const char* out_ptr = nullptr;
  EXPECT_EQ(srv->RangeDirectForKey(evicted_key, 0, 4096, aligned_buf.get(),
                                   8192, &out_ptr, &out_len),
            Status::kNotFound);
  // 5. PrepareReadForKey (io_uring async GET miss path): match (+20s)
  {
    PreparedRead prep =
        srv->PrepareReadForKey(evicted_key, 0, 4096, aligned_buf.get(), 8192);
    EXPECT_EQ(prep.status(), Status::kNotFound);
  }
  // 6. Never-seen miss: increments read_misses but NOT read_history_matches.
  EXPECT_EQ(srv->LookupForGet(never_seen_key), Status::kNotFound);

  const LogStore::EvictionGhostObservation obs =
      raw_log->ObserveEvictionGhost();
  EXPECT_EQ(obs.read_misses, 6U);
  EXPECT_EQ(obs.read_lookup_unavailable, 0U);
  EXPECT_EQ(obs.read_history_matches, 5U);
  EXPECT_EQ(obs.read_entry_snapshot_age_sec, 100U);

  const std::string metrics = srv->MetricsText();
  EXPECT_NE(metrics.find("dfkv_lse_eviction_ghost_capacity{"),
            std::string::npos);
  EXPECT_NE(metrics.find("dfkv_lse_eviction_ghost_read_misses_total{"),
            std::string::npos);
  EXPECT_NE(metrics.find("dfkv_lse_eviction_ghost_read_history_matches_total{"),
            std::string::npos);
  EXPECT_NE(
      metrics.find(
          "dfkv_lse_eviction_ghost_read_entry_snapshot_age_seconds_total{"),
      std::string::npos);
  EXPECT_NE(metrics.find("dfkv_lse_eviction_ghost_window_after_sec{"),
            std::string::npos);
  ASSERT_TRUE(srv->Shutdown());
}

TEST(LogStoreEvictionGhostTest,
     InvalidEnvironmentValueKeepsDefaultOffWithoutFailingStartup) {
  for (const char* bad_val : {"not-a-number", "-1", ""}) {
    SCOPED_TRACE(bad_val);
    ScopedTempDir tmp("bad_env");
    ScopedEnv env_engine("DFKV_STORE_ENGINE", "log");
    ScopedEnv env_ghost("DFKV_EVICTION_GHOST_CAPACITY_PER_DISK", bad_val);
    DiskCacheGroup::Options opt;
    opt.cache_dirs = {tmp.path().string()};
    opt.capacity_bytes = 64ULL << 20;
    DiskCacheGroup group(opt);
    ASSERT_TRUE(group.Healthy()) << group.StartupError();
    EXPECT_FALSE(group.TracksEvictionGhost());
    std::vector<StoreEngine::EngineMetric> metrics;
    group.DiskEngineMetrics(0, &metrics);
    ASSERT_FALSE(metrics.empty());
    // Off, the disk exports no ghost series at all.
    for (const StoreEngine::EngineMetric& m : metrics) {
      EXPECT_EQ(std::string(m.name).rfind("dfkv_lse_eviction_ghost_", 0),
                std::string::npos)
          << m.name;
    }
  }
}

TEST(LogStoreEvictionGhostTest,
     ReinsertedResidentKeyAndRamHitsDoNotMatchStaleGhostHistory) {
  ScopedTempDir tmp("ram_and_reinsert");
  constexpr uint64_t kCapBytes = 32ULL << 20;
  std::atomic<uint32_t> now_s{1000};
  LogStore* raw_log = nullptr;

  DiskCacheGroup::Options group_opt;
  group_opt.cache_dirs = {tmp.path().string()};
  group_opt.capacity_bytes = kCapBytes;
  group_opt.engine = "log";
  group_opt.engine_factory = [&](const std::string& dir,
                                 uint64_t cap) -> std::unique_ptr<StoreEngine> {
    LogStore::Options opt;
    opt.dir = dir;
    opt.capacity_bytes = cap;
    opt.segment_bytes = 4ULL << 20;
    opt.cleaner = false;
    opt.preopen = false;
    opt.relocate_pct = 0;
    opt.eviction_ghost_capacity = 64;
    opt.clock = [&]() { return now_s.load(std::memory_order_relaxed); };
    bool ok = false;
    std::unique_ptr<LogStore> store = std::make_unique<LogStore>(opt, &ok);
    raw_log = store.get();
    return store;
  };

  std::unique_ptr<KvNodeServer> srv =
      KvNodeServerTestPeer::Make(std::move(group_opt));
  ASSERT_TRUE(srv->Healthy());
  ASSERT_NE(raw_log, nullptr);
  KvNodeServerTestPeer::EnableWriteAroundRam(srv.get());

  // Seed key 0 into LogStore and promote it into RAM via RangeDirectForKey.
  const BlockKey target = TestKey(0);
  const std::string small_val(4096, 'r');
  std::string out;
  ASSERT_EQ(
      srv->ProcessRequestForKey(static_cast<uint8_t>(WireOp::kCache), target, 0,
                                0, small_val.data(), small_val.size(), &out),
      Status::kOk);
  void* raw_aligned = nullptr;
  ASSERT_EQ(::posix_memalign(&raw_aligned, 4096, 8192), 0);
  const std::unique_ptr<char, void (*)(void*)> aligned_buf(
      static_cast<char*>(raw_aligned), &std::free);
  const char* out_ptr = nullptr;
  size_t out_len = 0;
  ASSERT_EQ(srv->RangeDirectForKey(target, 0, small_val.size(),
                                   aligned_buf.get(), 8192, &out_ptr, &out_len),
            Status::kOk);

  // Evict key 0 on LogStore via filler writes while its promoted copy stays in
  // RAM. Ghost records key 0 at t=1010.
  now_s.store(1010, std::memory_order_relaxed);
  const std::string filler(900000, 'f');
  for (uint64_t id = 1; id < 48 && raw_log->IsCached(target); ++id) {
    ASSERT_EQ(raw_log->Cache(TestKey(id), filler.data(), filler.size()),
              Status::kOk);
  }
  ASSERT_FALSE(raw_log->IsCached(target));
  ASSERT_GT(raw_log->ObserveEvictionGhost().recorded, 0U);

  // RAM hits across all read entry points must return kOk without recording
  // ghost misses or matches.
  now_s.store(1025, std::memory_order_relaxed);
  EXPECT_EQ(srv->LookupForGet(target), Status::kOk);
  out.clear();
  EXPECT_EQ(srv->ProcessRequestForKey(static_cast<uint8_t>(WireOp::kRange),
                                      target, 0, 0, nullptr, 0, &out),
            Status::kOk);
  std::vector<char> dst(4096, 0);
  EXPECT_EQ(srv->RangeIntoForKey(target, 0, small_val.size(), dst.data(),
                                 dst.size(), &out_len),
            Status::kOk);
  EXPECT_EQ(srv->RangeDirectForKey(target, 0, small_val.size(),
                                   aligned_buf.get(), 8192, &out_ptr, &out_len),
            Status::kOk);
  {
    PreparedRead prep = srv->PrepareReadForKey(target, 0, small_val.size(),
                                               aligned_buf.get(), 8192);
    EXPECT_EQ(prep.status(), Status::kOk);
  }
  const LogStore::EvictionGhostObservation after_ram_hits =
      raw_log->ObserveEvictionGhost();
  EXPECT_EQ(after_ram_hits.read_misses, 0U);
  EXPECT_EQ(after_ram_hits.read_history_matches, 0U);

  // While target is absent from LogStore, CaptureEvictionGhostRead sees
  // kHistory; once re-inserted into LogStore, CaptureEvictionGhostRead returns
  // kNoHistory so a resident key never matches pre-reinsertion history.
  EXPECT_EQ(raw_log->CaptureEvictionGhostRead(target).result,
            StoreEngine::EvictionGhostReadWitness::Result::kHistory);
  ASSERT_EQ(raw_log->Cache(target, small_val.data(), small_val.size()),
            Status::kOk);
  EXPECT_EQ(raw_log->CaptureEvictionGhostRead(target).result,
            StoreEngine::EvictionGhostReadWitness::Result::kNoHistory);

  ASSERT_TRUE(srv->Shutdown());
}

}  // namespace
}  // namespace dfkv
