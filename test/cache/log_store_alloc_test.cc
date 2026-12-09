// LogStore, the log-structured engine (docs/design/log-structured-engine.md):
// a buffer the write path cannot allocate fails only the operation that
// wanted it. A PUT, a batch, a relocation or a seal that finds no memory
// writes nothing it cannot finish; the store keeps serving, and what is on
// the disk stays what a later open reads back.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "cache/log_store.h"
#include "log_store_test_util.h"

using namespace dfkv;      // NOLINT
using namespace lse_test;  // NOLINT
namespace fs = std::filesystem;

namespace {

constexpr size_t kBlock = 4096;

// Fails the next aligned allocation once it is armed.
struct OneShot {
  std::shared_ptr<std::atomic<bool>> armed = std::make_shared<std::atomic<bool>>(false);
  std::function<bool(size_t)> Hook() const {
    auto a = armed;
    return [a](size_t) { return a->exchange(false); };
  }
};

}  // namespace

// The PUT fails, alone: the store stays healthy, the key can be written
// again, and the space it had reserved is a hole a walk passes over.
TEST(LogStoreAlloc, APutWithoutMemoryFailsAloneAndLeavesAHole) {
  const fs::path dir = TestDir("allocput");
  constexpr size_t kLen = 100000;
  ASSERT_EQ(InChild([&]() -> int {
              OneShot fail;
              auto o = Quiet(dir);
              o.fail_alloc = fail.Hook();
              bool ok = false;
              LogStore s(o, &ok);
              if (!ok) return 2;
              const std::string v0 = Val(0, kLen), v1 = Val(1, kLen),
                                v2 = Val(2, kLen);
              if (s.Cache(Key(0), v0.data(), v0.size()) != Status::kOk) return 3;
              *fail.armed = true;
              if (s.Cache(Key(1), v1.data(), v1.size()) != Status::kCacheFull) return 4;
              if (!s.Healthy()) return 5;
              if (s.GetStats().alloc_failures != 1) return 6;
              if (s.IsCached(Key(1))) return 7;
              if (s.Cache(Key(2), v2.data(), v2.size()) != Status::kOk) return 8;
              if (s.Cache(Key(1), v1.data(), v1.size()) != Status::kOk) return 9;
              if (!Has(s, 0, kLen) || !Has(s, 1, kLen) || !Has(s, 2, kLen)) return 10;
              Kill(0);  // killed: the open segment, hole and all, is walked
            }),
            0);
  bool ok = false;
  LogStore s(Quiet(dir), &ok);
  ASSERT_TRUE(ok) << s.StartupError();
  const auto r = s.GetRecoveryStats();
  EXPECT_GE(r.segments_walked, 1u);
  EXPECT_EQ(r.records_rejected, 0u) << "the hole holds no record";
  EXPECT_EQ(s.Count(), 3u);
  for (uint64_t id = 0; id < 3; ++id) EXPECT_TRUE(Has(s, id, kLen)) << id;
  fs::remove_all(dir);
}

// A batch whose buffers cannot be had writes none of its chunk: every item
// fails, the store serves on, and the same batch succeeds afterwards.
TEST(LogStoreAlloc, ABatchWithoutMemoryFailsItsChunkOnly) {
  const fs::path dir = TestDir("allocbatch");
  constexpr size_t kLen = 50000;
  OneShot fail;
  auto o = Quiet(dir);
  o.fail_alloc = fail.Hook();
  bool ok = false;
  LogStore s(o, &ok);
  ASSERT_TRUE(ok) << s.StartupError();
  std::vector<std::string> values;
  for (uint64_t id = 0; id < 3; ++id) values.push_back(Val(id, kLen));
  std::vector<StoreEngine::CacheBatchItem> items;
  for (uint64_t id = 0; id < 3; ++id)
    items.push_back({Key(id), values[id].data(), kLen, kLen, nullptr});
  *fail.armed = true;
  for (const Status st : s.CacheDirectBatch(items)) EXPECT_EQ(st, Status::kCacheFull);
  EXPECT_TRUE(s.Healthy());
  EXPECT_EQ(s.Count(), 0u);
  for (const Status st : s.CacheDirectBatch(items)) EXPECT_EQ(st, Status::kOk);
  for (uint64_t id = 0; id < 3; ++id) EXPECT_TRUE(Has(s, id, kLen)) << id;
  std::vector<StoreEngine::EngineMetric> m;
  s.EngineMetrics(&m);
  std::map<std::string, uint64_t> by_name;
  for (const auto& e : m) by_name[e.name] = e.value;
  // One failed allocation, three PUTs failed: the counter counts operations.
  EXPECT_EQ(by_name["dfkv_lse_alloc_failures_total"], 3u);
  ASSERT_TRUE(s.Close());
  fs::remove_all(dir);
}

// A relocation without memory gives the reclaim up: the protected value
// stays where it is (not evicted as a last resort), the store serves on, and
// a later pass relocates it.
TEST(LogStoreAlloc, ARelocationWithoutMemoryKeepsTheRecord) {
  const fs::path dir = TestDir("allocreloc");
  constexpr size_t kLen = 500000;
  auto fail = std::make_shared<std::atomic<bool>>(true);
  auto o = Opts(dir);
  // Only the relocation's payload buffer is larger than a block here: PUT
  // headers and these segments' summaries take one block each.
  o.fail_alloc = [fail](size_t n) { return n > kBlock && fail->load(); };
  bool ok = false;
  LogStore s(o, &ok);
  ASSERT_TRUE(ok) << s.StartupError();
  const uint32_t now = static_cast<uint32_t>(::time(nullptr));
  const std::string hot = Val(0, kLen);
  ASSERT_EQ(s.Cache(Key(0), hot.data(), hot.size()), Status::kOk);
  ASSERT_EQ(s.Retain(Key(0), 600, 0, now), kProtectedNew);
  uint64_t id = 1;
  for (; id < 400 && s.GetStats().alloc_failures == 0; ++id) {
    const std::string v = Val(id, kLen);
    const Status st = s.Cache(Key(id), v.data(), v.size());
    ASSERT_TRUE(st == Status::kOk || st == Status::kCacheFull) << id;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_GT(s.GetStats().alloc_failures, 0u) << "the cleaner never relocated";
  EXPECT_TRUE(s.Healthy());
  EXPECT_TRUE(Has(s, 0, kLen));
  EXPECT_EQ(s.GetStats().protected_evictions, 0u);
  EXPECT_EQ(s.GetStats().records_relocated, 0u);
  fail->store(false);
  for (const uint64_t end = id + 400;
       id < end && s.GetStats().records_relocated == 0; ++id) {
    const std::string v = Val(id, kLen);
    const Status st = s.Cache(Key(id), v.data(), v.size());
    ASSERT_TRUE(st == Status::kOk || st == Status::kCacheFull) << id;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_GT(s.GetStats().records_relocated, 0u);
  EXPECT_TRUE(s.Healthy());
  EXPECT_TRUE(Has(s, 0, kLen));
  EXPECT_EQ(s.GetStats().protected_evictions, 0u);
  ASSERT_TRUE(s.Close());
  fs::remove_all(dir);
}

// A seal whose summary finds no memory seals the segment without a trailer:
// the store serves on, and the next open walks that segment and loses
// nothing.
TEST(LogStoreAlloc, ASealWithoutMemoryLeavesTheSegmentToWalk) {
  const fs::path dir = TestDir("allocseal");
  constexpr uint64_t kCount = 600;
  constexpr size_t kLen = 8000;  // ~340 to a segment: a summary of 6 blocks
  {
    auto fail = std::make_shared<std::atomic<bool>>(true);
    auto o = Quiet(dir);
    // PUT headers are one block; only a summary is larger.
    o.fail_alloc = [fail](size_t n) { return n > kBlock && fail->load(); };
    bool ok = false;
    LogStore s(o, &ok);
    ASSERT_TRUE(ok) << s.StartupError();
    for (uint64_t id = 0; id < kCount; ++id) {
      const std::string v = Val(id, kLen);
      ASSERT_EQ(s.Cache(Key(id), v.data(), v.size()), Status::kOk) << id;
    }
    for (int i = 0; i < 5000 && s.GetStats().segments_sealed == 0; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ASSERT_GE(s.GetStats().segments_sealed, 1u);
    EXPECT_GE(s.GetStats().alloc_failures, 1u);
    EXPECT_TRUE(s.Healthy());
    for (uint64_t id = 0; id < kCount; id += 7) EXPECT_TRUE(Has(s, id, kLen)) << id;
    fail->store(false);
    ASSERT_TRUE(s.Close());
  }
  bool ok = false;
  LogStore s(Quiet(dir), &ok);
  ASSERT_TRUE(ok) << s.StartupError();
  EXPECT_GE(s.GetRecoveryStats().segments_walked, 1u)
      << "the segment sealed without its summary";
  EXPECT_EQ(s.Count(), kCount);
  for (uint64_t id = 0; id < kCount; id += 7) EXPECT_TRUE(Has(s, id, kLen)) << id;
  fs::remove_all(dir);
}
