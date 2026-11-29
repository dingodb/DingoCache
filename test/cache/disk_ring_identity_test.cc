#include "cache/disk_cache_group.h"
#include "cache/disk_ring_record.h"
#include "utils/crc32c.h"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace dfkv;
namespace {

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const std::string& value) : name_(name) {
    if (const char* old = std::getenv(name)) {
      had_old_ = true;
      old_ = old;
    }
    ::setenv(name, value.c_str(), 1);
  }
  ~ScopedEnv() {
    if (had_old_) ::setenv(name_.c_str(), old_.c_str(), 1);
    else ::unsetenv(name_.c_str());
  }

 private:
  std::string name_;
  std::string old_;
  bool had_old_ = false;
};

std::string RingPath(const std::string& dir) {
  return DiskRingRecordPath(DiskCacheGroup::CanonicalDiskId(dir));
}

bool StoreRing(const std::string& dir, DiskRingRecord record) {
  std::string error;
  return WriteDiskRingRecord(DiskCacheGroup::CanonicalDiskId(dir), record,
                             &error);
}

void PutLe32(std::string* bytes, size_t at, uint32_t value) {
  for (unsigned shift = 0; shift < 32; shift += 8)
    (*bytes)[at++] = static_cast<char>((value >> shift) & 0xff);
}

uint32_t GetLe32(const std::string& bytes, size_t at) {
  uint32_t value = 0;
  for (unsigned shift = 0; shift < 32; shift += 8)
    value |= static_cast<uint32_t>(static_cast<unsigned char>(bytes[at++]))
             << shift;
  return value;
}

void FixRingCrc(std::string* bytes) {
  PutLe32(bytes, bytes->size() - 4, Crc32c(bytes->data(), bytes->size() - 4));
}

std::string ReadBytes(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(input),
                     std::istreambuf_iterator<char>());
}

void WriteBytes(const fs::path& path, const std::string& bytes) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output.write(bytes.data(), bytes.size());
}

std::unique_ptr<DiskSlabStore> OpenSmallSlab(const std::string& dir,
                                             uint64_t capacity) {
  DiskSlabStore::Options options;
  options.dir = dir;
  options.capacity_bytes = capacity;
  options.extent_bytes = 1 << 20;
  options.slot_granularity = 4096;
  options.table_sync_ms = 0;
  options.reclaim_interval_ms = 0;
  options.defer_activation = true;
  return std::make_unique<DiskSlabStore>(options);
}

class DiskRingIdentityTest : public ::testing::Test {
 protected:
  void SetUp() override {
    base_ = fs::temp_directory_path() /
            ("dfkv_sto36_" + std::to_string(getpid()) + "_" +
             std::to_string(::testing::UnitTest::GetInstance()
                                ->current_test_info()->line()));
    ASSERT_FALSE(fs::exists(base_)) << "fixture must own a fresh path: " << base_;
    ASSERT_TRUE(fs::create_directory(base_));
  }
  void TearDown() override {
    if (!base_.empty() && base_.parent_path() == fs::temp_directory_path() &&
        base_.filename().string().rfind("dfkv_sto36_", 0) == 0)
      fs::remove_all(base_);
  }

  std::vector<std::string> Dirs(size_t n) {
    std::vector<std::string> dirs;
    for (size_t i = 0; i < n; ++i) {
      const std::string dir = (base_ / ("disk" + std::to_string(i))).string();
      EXPECT_TRUE(fs::create_directory(dir));
      dirs.push_back(dir);
    }
    return dirs;
  }

  std::unique_ptr<DiskCacheGroup> Open(
      const std::vector<std::string>& dirs, const char* engine = "file") {
    DiskCacheGroup::Options options;
    options.cache_dirs = dirs;
    options.capacity_bytes = dirs.size() * (32ull << 20);
    options.engine = engine;
    return std::make_unique<DiskCacheGroup>(std::move(options));
  }

  std::unique_ptr<DiskCacheGroup> OpenSlabs(
      const std::vector<std::string>& dirs) {
    DiskCacheGroup::Options options;
    options.cache_dirs = dirs;
    options.capacity_bytes = dirs.size() * (16ull << 20);
    options.engine_factory = [](const std::string& dir, uint64_t capacity) {
      return OpenSmallSlab(dir, capacity);
    };
    return std::make_unique<DiskCacheGroup>(std::move(options));
  }

  BlockKey KeyOn(DiskCacheGroup* group, size_t disk) {
    for (uint64_t id = 1; id != 100000; ++id) {
      const BlockKey key{id, 0};
      if (group->DiskIndexOf(key) == disk) return key;
    }
    ADD_FAILURE() << "no key found on disk " << disk;
    return BlockKey{};
  }

  void Put(DiskCacheGroup* group, const BlockKey& key, char value) {
    const std::string bytes(4096, value);
    ASSERT_EQ(group->Cache(key, bytes.data(), bytes.size()), Status::kOk);
  }

  char Get(DiskCacheGroup* group, const BlockKey& key) {
    std::string out;
    const Status status = group->Range(key, 0, 4096, &out);
    if (status == Status::kNotFound) return 0;
    EXPECT_EQ(status, Status::kOk);
    return out.empty() ? '?' : out[0];
  }

  fs::path base_;
};

TEST_F(DiskRingIdentityTest, CanonicalDuplicatesAreRefused) {
  const auto dirs = Dirs(1);
  const fs::path alias = base_ / "alias";
  fs::create_directory_symlink(base_, alias);
  DiskCacheGroup group({{dirs[0], (alias / "disk0").string()},
                        32ull << 20, "file"});
  EXPECT_FALSE(group.Healthy());
  EXPECT_NE(group.StartupError().find("after canonicalization"), std::string::npos)
      << group.StartupError();
}

TEST_F(DiskRingIdentityTest, UpgradeWithoutRecordsKeepsCanonicalHomeData) {
  const auto dirs = Dirs(2);
  const BlockKey a{11, 0}, b{12, 0};
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    Put(group.get(), a, 'a');
    Put(group.get(), b, 'b');
  }
  // Simulate upgrade from a release which predates placement records.
  ASSERT_EQ(::unlink(RingPath(dirs[0]).c_str()), 0);
  ASSERT_EQ(::unlink(RingPath(dirs[1]).c_str()), 0);
  auto group = Open(dirs);
  ASSERT_TRUE(group->Healthy()) << group->StartupError();
  EXPECT_EQ(group->OpenRingResetKeys(), 0u);
  EXPECT_EQ(group->Count(), 2u);
  EXPECT_EQ(Get(group.get(), a), 'a');
  EXPECT_EQ(Get(group.get(), b), 'b');
}

TEST_F(DiskRingIdentityTest, MissingRecordAndRecordTieResetAllData) {
  const auto dirs = Dirs(2);
  BlockKey a, b;
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    a = KeyOn(group.get(), 0);
    b = KeyOn(group.get(), 1);
    Put(group.get(), a, 'a');
    Put(group.get(), b, 'b');
  }
  // One id and one "none": no strict majority, so no disk can be trusted.
  ASSERT_EQ(::unlink(RingPath(dirs[0]).c_str()), 0);
  auto group = Open(dirs);
  ASSERT_TRUE(group->Healthy()) << group->StartupError();
  EXPECT_EQ(group->OpenRingResetKeys(), 2u);
  EXPECT_EQ(group->Count(), 0u);
  EXPECT_EQ(Get(group.get(), a), 0);
  EXPECT_EQ(Get(group.get(), b), 0);
}

TEST_F(DiskRingIdentityTest, ForeignHighEpochCannotTakeOverNodeHistory) {
  const auto dirs = Dirs(3);
  BlockKey a, b, c;
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    a = KeyOn(group.get(), 0);
    b = KeyOn(group.get(), 1);
    c = KeyOn(group.get(), 2);
    Put(group.get(), a, 'a');
    Put(group.get(), b, 'b');
    Put(group.get(), c, 'c');
  }
  DiskRingRecord foreign = ReadDiskRingRecord(
      DiskCacheGroup::CanonicalDiskId(dirs[0]));
  ASSERT_TRUE(foreign.valid) << foreign.error;
  foreign.node_id.fill(0xab);
  foreign.epoch = 50;
  ASSERT_TRUE(StoreRing(dirs[0], foreign));

  auto group = Open(dirs);
  ASSERT_TRUE(group->Healthy()) << group->StartupError();
  EXPECT_EQ(group->OpenRingResetKeys(), 1u);
  EXPECT_EQ(Get(group.get(), a), 0);
  EXPECT_EQ(Get(group.get(), b), 'b');
  EXPECT_EQ(Get(group.get(), c), 'c');
  const DiskRingRecord current = ReadDiskRingRecord(
      DiskCacheGroup::CanonicalDiskId(dirs[0]));
  ASSERT_TRUE(current.valid) << current.error;
  EXPECT_LT(current.epoch, 50u);
  EXPECT_EQ(current.node_id,
            ReadDiskRingRecord(DiskCacheGroup::CanonicalDiskId(dirs[1])).node_id);
}

TEST_F(DiskRingIdentityTest, MemberRemovalAndReturnResetsTheAbsentDisk) {
  const auto dirs = Dirs(3);
  const std::vector<std::string> without = {dirs[0], dirs[1]};
  BlockKey key;
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    key = KeyOn(group.get(), 2);
    Put(group.get(), key, '1');
  }
  {
    auto group = Open(without);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    // This run cannot reach the old copy on the absent disk.
    EXPECT_EQ(group->Remove(key), Status::kNotFound);
  }
  const uint64_t old_epoch = ReadDiskRingRecord(
      DiskCacheGroup::CanonicalDiskId(dirs[2])).epoch;
  const uint64_t newer_epoch = ReadDiskRingRecord(
      DiskCacheGroup::CanonicalDiskId(dirs[0])).epoch;
  ASSERT_GT(newer_epoch, old_epoch);
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    EXPECT_GE(group->OpenRingResetKeys(), 1u);
    EXPECT_EQ(Get(group.get(), key), 0)
        << "the disk which missed REMOVE served its old value";
  }
}

TEST_F(DiskRingIdentityTest, PartialEpochAdvanceDoesNotResetMembers) {
  const auto dirs = Dirs(2);
  BlockKey a, b;
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    a = KeyOn(group.get(), 0);
    b = KeyOn(group.get(), 1);
    Put(group.get(), a, 'a');
    Put(group.get(), b, 'b');
  }
  // Outcome of a kill after one record write: no start served, both records
  // list both members, and neither disk may be treated as behind.
  DiskRingRecord advanced = ReadDiskRingRecord(
      DiskCacheGroup::CanonicalDiskId(dirs[0]));
  ASSERT_TRUE(advanced.valid) << advanced.error;
  ++advanced.epoch;
  ASSERT_TRUE(StoreRing(dirs[0], advanced));
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    EXPECT_EQ(group->OpenRingResetKeys(), 0u);
    EXPECT_EQ(Get(group.get(), a), 'a');
    EXPECT_EQ(Get(group.get(), b), 'b');
  }
  EXPECT_EQ(ReadDiskRingRecord(DiskCacheGroup::CanonicalDiskId(dirs[0])).epoch,
            ReadDiskRingRecord(DiskCacheGroup::CanonicalDiskId(dirs[1])).epoch);
}

TEST_F(DiskRingIdentityTest, IncompletePassIsPublishedAndRetried) {
  const auto dirs = Dirs(3);
  const std::vector<std::string> without = {dirs[0], dirs[1]};
  BlockKey moving;
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    for (uint64_t id = 1; id < 10000; ++id) {
      const BlockKey candidate{id, 0};
      if (group->DiskIndexOf(candidate) == 2) {
        moving = candidate;
        break;
      }
    }
    Put(group.get(), moving, '1');
  }
  {
    auto group = Open(without);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    Put(group.get(), moving, '2');
    ASSERT_EQ(group->Remove(moving), Status::kOk);
    Put(group.get(), moving, '3');  // not-home when disk 2 returns
    // Keep the moved fraction below one half. Otherwise the approved bulk
    // optimization resets the holder outright and no REMOVE remains to refuse.
    ConHash restored;
    for (const auto& dir : dirs)
      restored.AddNode(DiskCacheGroup::CanonicalDiskId(dir), 10);
    restored.Build();
    size_t homed[2] = {0, 0};
    for (uint64_t id = 100000; homed[0] < 2 || homed[1] < 2; ++id) {
      const BlockKey stable{id, 0};
      const size_t home = group->DiskIndexOf(stable);
      std::string restored_home;
      ASSERT_TRUE(restored.Lookup(stable.Filename(), &restored_home));
      const size_t full_home =
          restored_home == DiskCacheGroup::CanonicalDiskId(dirs[0])
              ? 0
              : restored_home == DiskCacheGroup::CanonicalDiskId(dirs[1]) ? 1 : 2;
      if (home >= 2 || home != full_home ||
          (stable.digest_lo == moving.digest_lo &&
           stable.digest_hi == moving.digest_hi) ||
          homed[home] >= 2)
        continue;
      Put(group.get(), stable, 's');
      ++homed[home];
    }
  }
  {
    DiskCacheGroup::Options options;
    options.cache_dirs = dirs;
    options.capacity_bytes = dirs.size() * (32ull << 20);
    options.engine = "file";
    options.misplaced_remove_for_test = [](size_t, const BlockKey&) {
      return Status::kIOError;
    };
    DiskCacheGroup group(std::move(options));
    ASSERT_TRUE(group.Healthy()) << group.StartupError();
    EXPECT_GE(group.OpenRingResetKeys(), 1u);
    EXPECT_EQ(group.OpenMisplacedKeys(), 0u);
  }
  ASSERT_TRUE(ReadDiskRingRecord(
                  DiskCacheGroup::CanonicalDiskId(dirs[0])).pass_incomplete);
  ASSERT_TRUE(ReadDiskRingRecord(
                  DiskCacheGroup::CanonicalDiskId(dirs[1])).pass_incomplete);
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    EXPECT_EQ(Get(group.get(), moving), 0);
  }
  EXPECT_FALSE(ReadDiskRingRecord(
                   DiskCacheGroup::CanonicalDiskId(dirs[0])).pass_incomplete);
}

TEST_F(DiskRingIdentityTest, KillAfterDurablePublicationIsSafeOnRingReturn) {
  ScopedEnv weight("DFKV_DISK_HASH_WEIGHT", "10");
  const auto dirs = Dirs(2);
  ConHash first, second;
  for (const auto& dir : dirs) {
    const std::string id = DiskCacheGroup::CanonicalDiskId(dir);
    first.AddNode(id, 10);
    second.AddNode(id, 20);
  }
  first.Build();
  second.Build();
  BlockKey key;
  bool moving = false;
  for (uint64_t id = 1; id < 10000; ++id) {
    const BlockKey candidate{id, 0};
    std::string a, b;
    ASSERT_TRUE(first.Lookup(candidate.Filename(), &a));
    ASSERT_TRUE(second.Lookup(candidate.Filename(), &b));
    if (a != b) {
      key = candidate;
      moving = true;
      break;
    }
  }
  ASSERT_TRUE(moving);
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    Put(group.get(), key, '1');
  }

  const pid_t child = ::fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    ::setenv("DFKV_DISK_HASH_WEIGHT", "20", 1);
    auto group = Open(dirs);
    if (!group->Healthy()) _exit(90);
    const std::string bytes(4096, '2');
    if (group->Cache(key, bytes.data(), bytes.size()) != Status::kOk) _exit(91);
    ::kill(getpid(), SIGKILL);  // no Close, no ring-record deletion
    _exit(92);
  }
  int status = 0;
  while (::waitpid(child, &status, 0) < 0 && errno == EINTR) {}
  ASSERT_TRUE(WIFSIGNALED(status)) << status;
  EXPECT_EQ(WTERMSIG(status), SIGKILL);

  {
    auto group = Open(dirs);  // weight 10 again
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    EXPECT_EQ(Get(group.get(), key), 0);
  }
  {
    ScopedEnv second_ring("DFKV_DISK_HASH_WEIGHT", "20");
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    EXPECT_EQ(Get(group.get(), key), 0);
  }
}

TEST_F(DiskRingIdentityTest, TempRecordIsAcceptedAndReplacedOnEveryEngine) {
  for (const char* engine : {"file", "log", "slab"}) {
    const fs::path root = base_ / engine;
    ASSERT_TRUE(fs::create_directory(root));
    const std::string dir = root.string();
    {
      std::unique_ptr<DiskCacheGroup> group =
          std::strcmp(engine, "slab") == 0 ? OpenSlabs({dir}) : Open({dir}, engine);
      ASSERT_TRUE(group->Healthy()) << engine << ": " << group->StartupError();
    }
    const fs::path temp = fs::path(RingPath(dir)).replace_filename(kDiskRingTempName);
    std::ofstream(temp) << "interrupted temporary write";
    {
      std::unique_ptr<DiskCacheGroup> group =
          std::strcmp(engine, "slab") == 0 ? OpenSlabs({dir}) : Open({dir}, engine);
      ASSERT_TRUE(group->Healthy()) << engine << ": " << group->StartupError();
    }
    EXPECT_FALSE(fs::exists(temp)) << engine;
    EXPECT_TRUE(ReadDiskRingRecord(DiskCacheGroup::CanonicalDiskId(dir)).valid)
        << engine;
  }
}

TEST_F(DiskRingIdentityTest, ResetModeIsExplicitAndChecked) {
  const auto dirs = Dirs(1);
  const BlockKey key{17, 0};
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    Put(group.get(), key, 'x');
  }
  ASSERT_EQ(::unlink(RingPath(dirs[0]).c_str()), 0);
  {
    ScopedEnv mode("DFKV_DISK_RING_CHANGE", "reset");
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    EXPECT_EQ(group->OpenRingResetKeys(), 1u);
    EXPECT_EQ(Get(group.get(), key), 0);
  }
  {
    ScopedEnv mode("DFKV_DISK_RING_CHANGE", "skip");
    auto group = Open(dirs);
    EXPECT_FALSE(group->Healthy());
    EXPECT_NE(group->StartupError().find("DFKV_DISK_RING_CHANGE"),
              std::string::npos);
  }
}

TEST_F(DiskRingIdentityTest, OlderSlabRunIsDetectedBeforeServing) {
  const auto dirs = Dirs(3);
  BlockKey moving;
  {
    auto group = OpenSlabs(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    moving = KeyOn(group.get(), 2);
    Put(group.get(), moving, '1');
  }

  // Simulate an older binary running only the first two slab disks: its
  // activations advance slab_state without touching placement records. A PUT
  // followed by REMOVE cannot reach the old value left on the third disk.
  size_t reduced_home = 0;
  {
    ConHash reduced;
    for (size_t i = 0; i < 2; ++i)
      reduced.AddNode(DiskCacheGroup::CanonicalDiskId(dirs[i]), 10);
    reduced.Build();
    std::string home;
    ASSERT_TRUE(reduced.Lookup(moving.Filename(), &home));
    reduced_home = home == DiskCacheGroup::CanonicalDiskId(dirs[0]) ? 0 : 1;
  }
  {
    auto old_store = OpenSmallSlab(dirs[reduced_home], 16ull << 20);
    ASSERT_TRUE(old_store->Healthy()) << old_store->StartupError();
    ASSERT_TRUE(old_store->Activate()) << old_store->StartupError();
    const std::string bytes(4096, '2');
    ASSERT_EQ(old_store->Cache(moving, bytes.data(), bytes.size()), Status::kOk);
    ASSERT_EQ(old_store->Remove(moving), Status::kOk);
    ASSERT_TRUE(old_store->Close());
  }
  {
    auto group = OpenSlabs(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    EXPECT_GE(group->OpenRingResetKeys(), 1u);
    EXPECT_EQ(Get(group.get(), moving), 0);
  }
}

TEST_F(DiskRingIdentityTest, UnreadableRecordCannotPreserveAnUnverifiedHistory) {
  const auto dirs = Dirs(2);
  BlockKey a, b;
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    a = KeyOn(group.get(), 0);
    b = KeyOn(group.get(), 1);
    Put(group.get(), a, 'a');
    Put(group.get(), b, 'b');
  }
  std::ofstream(RingPath(dirs[0]), std::ios::trunc) << "DFKR corrupt";
  auto group = Open(dirs);
  ASSERT_TRUE(group->Healthy()) << group->StartupError();
  EXPECT_EQ(group->OpenRingResetKeys(), 2u);
  EXPECT_EQ(Get(group.get(), a), 0);
  EXPECT_EQ(Get(group.get(), b), 0);
}

TEST_F(DiskRingIdentityTest, RecordWriteFailureFailsClosedAndRecoversOnRestart) {
  ScopedEnv minimum("DFKV_DEGRADED_MIN_DISKS", "2");
  const auto dirs = Dirs(2);
  BlockKey failed_disk_key;
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    failed_disk_key = KeyOn(group.get(), 1);
    Put(group.get(), failed_disk_key, 'x');
  }
  const DiskRingRecord before = ReadDiskRingRecord(
      DiskCacheGroup::CanonicalDiskId(dirs[1]));
  ASSERT_TRUE(before.valid) << before.error;
  {
    DiskCacheGroup::Options options;
    options.cache_dirs = dirs;
    options.capacity_bytes = dirs.size() * (32ull << 20);
    options.engine = "file";
    options.ring_record_write_for_test = [&](size_t disk,
                                             const DiskRingRecord& record) {
      if (disk == 1) return false;
      std::string error;
      return WriteDiskRingRecord(
          DiskCacheGroup::CanonicalDiskId(dirs[disk]), record, &error);
    };
    DiskCacheGroup group(std::move(options));
    EXPECT_FALSE(group.Healthy());
    EXPECT_FALSE(group.DiskHealthy(1));
    EXPECT_TRUE(group.OpenRingResetKeys() == 0);
  }
  EXPECT_EQ(ReadDiskRingRecord(DiskCacheGroup::CanonicalDiskId(dirs[1])).epoch,
            before.epoch) << "a failed publication deleted the prior epoch";
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    EXPECT_EQ(Get(group.get(), failed_disk_key), 0);
    EXPECT_EQ(group->FailedDisks(), 0u);
  }
}

TEST_F(DiskRingIdentityTest, RemovalSyncPrecedesEveryRecordPublication) {
  const auto dirs = Dirs(2);
  BlockKey moving;
  {
    ScopedEnv first_weight("DFKV_DISK_HASH_WEIGHT", "10");
    auto first = Open(dirs);
    ASSERT_TRUE(first->Healthy()) << first->StartupError();
    ConHash other;
    for (const auto& dir : dirs)
      other.AddNode(DiskCacheGroup::CanonicalDiskId(dir), 20);
    other.Build();
    for (uint64_t id = 1; id < 10000; ++id) {
      const BlockKey candidate{id, 0};
      std::string new_home;
      ASSERT_TRUE(other.Lookup(candidate.Filename(), &new_home));
      const size_t new_disk = new_home == DiskCacheGroup::CanonicalDiskId(dirs[0])
                                  ? 0
                                  : 1;
      if (first->DiskIndexOf(candidate) != new_disk) {
        moving = candidate;
        break;
      }
    }
    Put(first.get(), moving, 'x');
    size_t stable_on[2] = {0, 0};
    for (uint64_t id = 100000; stable_on[0] < 2 || stable_on[1] < 2; ++id) {
      const BlockKey stable{id, 0};
      const size_t old_disk = first->DiskIndexOf(stable);
      std::string new_home;
      ASSERT_TRUE(other.Lookup(stable.Filename(), &new_home));
      const size_t new_disk = new_home == DiskCacheGroup::CanonicalDiskId(dirs[0])
                                  ? 0
                                  : 1;
      if (old_disk != new_disk || stable_on[old_disk] >= 2) continue;
      Put(first.get(), stable, 's');
      ++stable_on[old_disk];
    }
  }
  ScopedEnv second_weight("DFKV_DISK_HASH_WEIGHT", "20");
  std::vector<std::string> events;
  DiskCacheGroup::Options options;
  options.cache_dirs = dirs;
  options.capacity_bytes = dirs.size() * (32ull << 20);
  options.engine = "file";
  options.sync_removals_for_test = [&](size_t) {
    events.push_back("sync");
    return true;
  };
  options.ring_record_write_for_test = [&](size_t disk,
                                           const DiskRingRecord& record) {
    events.push_back("publish");
    std::string error;
    return WriteDiskRingRecord(DiskCacheGroup::CanonicalDiskId(dirs[disk]),
                               record, &error);
  };
  DiskCacheGroup group(std::move(options));
  ASSERT_TRUE(group.Healthy()) << group.StartupError();
  ASSERT_FALSE(events.empty());
  EXPECT_EQ(events.front(), "sync");
  EXPECT_EQ(group.OpenRingMisplacedKeys(), 1u);
  EXPECT_FALSE(ReadDiskRingRecord(
                   DiskCacheGroup::CanonicalDiskId(dirs[0])).pass_incomplete);
}

TEST_F(DiskRingIdentityTest, IncompleteChangeResetsInsteadOfResurrectingOnReturn) {
  const auto dirs = Dirs(2);
  BlockKey moving;
  {
    ScopedEnv first_weight("DFKV_DISK_HASH_WEIGHT", "10");
    auto first = Open(dirs);
    ASSERT_TRUE(first->Healthy()) << first->StartupError();
    ConHash other;
    for (const auto& dir : dirs)
      other.AddNode(DiskCacheGroup::CanonicalDiskId(dir), 20);
    other.Build();
    for (uint64_t id = 1; id < 10000; ++id) {
      const BlockKey candidate{id, 0};
      std::string new_home;
      ASSERT_TRUE(other.Lookup(candidate.Filename(), &new_home));
      const size_t new_disk = new_home == DiskCacheGroup::CanonicalDiskId(dirs[0])
                                  ? 0
                                  : 1;
      if (first->DiskIndexOf(candidate) != new_disk) {
        moving = candidate;
        break;
      }
    }
    Put(first.get(), moving, '0');
    // Two keys per disk stay home under both rings, preventing bulk reset so
    // the moving value really reaches the refused-removal seam.
    size_t stable[2] = {0, 0};
    for (uint64_t id = 100000; stable[0] < 2 || stable[1] < 2; ++id) {
      const BlockKey candidate{id, 0};
      const size_t old_disk = first->DiskIndexOf(candidate);
      std::string new_home;
      ASSERT_TRUE(other.Lookup(candidate.Filename(), &new_home));
      const size_t new_disk = new_home == DiskCacheGroup::CanonicalDiskId(dirs[0])
                                  ? 0
                                  : 1;
      if (old_disk != new_disk || stable[old_disk] >= 2) continue;
      Put(first.get(), candidate, 's');
      ++stable[old_disk];
    }
  }
  {
    ScopedEnv second_weight("DFKV_DISK_HASH_WEIGHT", "20");
    DiskCacheGroup::Options options;
    options.cache_dirs = dirs;
    options.capacity_bytes = dirs.size() * (32ull << 20);
    options.engine = "file";
    options.misplaced_remove_for_test = [](size_t, const BlockKey&) {
      return Status::kIOError;
    };
    DiskCacheGroup group(std::move(options));
    ASSERT_TRUE(group.Healthy()) << group.StartupError();
    Put(&group, moving, '1');  // newer value on the other ring's home
  }
  ASSERT_TRUE(ReadDiskRingRecord(
                  DiskCacheGroup::CanonicalDiskId(dirs[0])).pass_incomplete);
  ASSERT_TRUE(ReadDiskRingRecord(
                  DiskCacheGroup::CanonicalDiskId(dirs[1])).pass_incomplete);
  {
    ScopedEnv first_weight("DFKV_DISK_HASH_WEIGHT", "10");
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    EXPECT_EQ(group->OpenRingResetKeys(), 6u);
    EXPECT_EQ(Get(group.get(), moving), 0)
        << "incomplete R1 cleanup allowed v0 to replace the R1 value";
  }
}

TEST_F(DiskRingIdentityTest, MissingSlabRecordDoesNotExemptSatOutDisk) {
  const auto dirs = Dirs(3);
  BlockKey moving, participating;
  {
    auto group = OpenSlabs(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    moving = KeyOn(group.get(), 2);
    Put(group.get(), moving, '1');
    // Retain data on the participating disks so their ids still hold the
    // strict majority after the third disk's record is lost.
    participating = KeyOn(group.get(), 0);
    Put(group.get(), participating, 'p');
    Put(group.get(), KeyOn(group.get(), 1), 'h');
  }
  ConHash reduced;
  for (size_t i = 0; i < 2; ++i)
    reduced.AddNode(DiskCacheGroup::CanonicalDiskId(dirs[i]), 10);
  reduced.Build();
  std::string home;
  ASSERT_TRUE(reduced.Lookup(moving.Filename(), &home));
  const size_t reduced_home =
      home == DiskCacheGroup::CanonicalDiskId(dirs[0]) ? 0 : 1;
  {
    auto old_store = OpenSmallSlab(dirs[reduced_home], 16ull << 20);
    ASSERT_TRUE(old_store->Healthy()) << old_store->StartupError();
    ASSERT_TRUE(old_store->Activate()) << old_store->StartupError();
    const std::string bytes(4096, '2');
    ASSERT_EQ(old_store->Cache(moving, bytes.data(), bytes.size()), Status::kOk);
    ASSERT_EQ(old_store->Remove(moving), Status::kOk);
    ASSERT_TRUE(old_store->Close());
  }
  // The two participating records form a majority, but the possibly sat-out
  // disk has no record left to prove what it missed.
  ASSERT_EQ(::unlink(RingPath(dirs[2]).c_str()), 0);
  {
    auto group = OpenSlabs(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    EXPECT_GE(group->OpenRingResetKeys(), 1u);
    EXPECT_EQ(Get(group.get(), moving), 0);
  }
}

TEST_F(DiskRingIdentityTest, AmbiguousInterruptedPublicationResetsSlabs) {
  const auto dirs = Dirs(2);
  BlockKey a, b;
  {
    auto group = OpenSlabs(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    a = KeyOn(group.get(), 0);
    b = KeyOn(group.get(), 1);
    Put(group.get(), a, 'a');
    Put(group.get(), b, 'b');
  }
  // Both activations persisted, then disk 0 published and the process died
  // before disk 1's publication. No service occurred between those writes.
  uint64_t activated_epoch = 0;
  for (size_t i = 0; i < 2; ++i) {
    auto store = OpenSmallSlab(dirs[i], 16ull << 20);
    ASSERT_TRUE(store->Healthy()) << store->StartupError();
    ASSERT_TRUE(store->Activate()) << store->StartupError();
    activated_epoch = store->CurrentRunEpoch();
    ASSERT_TRUE(store->Close());
  }
  DiskRingRecord published = ReadDiskRingRecord(
      DiskCacheGroup::CanonicalDiskId(dirs[0]));
  ASSERT_TRUE(published.valid) << published.error;
  ++published.epoch;
  published.slab_epoch = activated_epoch;
  ASSERT_TRUE(StoreRing(dirs[0], published));
  {
    auto group = OpenSlabs(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    // The record layout alone cannot distinguish this from an additional older
    // activation after the partial publication. Fail closed rather than using
    // membership/odd-even epoch predicates to bless it as an isolated kill.
    EXPECT_EQ(group->OpenRingResetKeys(), 2u);
    EXPECT_EQ(Get(group.get(), a), 0);
    EXPECT_EQ(Get(group.get(), b), 0);
  }
}

TEST_F(DiskRingIdentityTest, OlderRunAfterPartialPublicationCannotPreserveStaleHome) {
  const auto dirs = Dirs(3);
  BlockKey key;
  {
    auto group = OpenSlabs(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    key = KeyOn(group.get(), 0);  // disk 0 is an unchanged full-ring member
    Put(group.get(), key, '0');
  }
  // Full-ring activation followed by publication on disk 0 only.
  uint64_t activated_epochs[3] = {0, 0, 0};
  for (size_t i = 0; i < dirs.size(); ++i) {
    auto store = OpenSmallSlab(dirs[i], 16ull << 20);
    ASSERT_TRUE(store->Healthy()) << store->StartupError();
    ASSERT_TRUE(store->Activate()) << store->StartupError();
    activated_epochs[i] = store->CurrentRunEpoch();
    ASSERT_TRUE(store->Close());
  }
  DiskRingRecord published = ReadDiskRingRecord(
      DiskCacheGroup::CanonicalDiskId(dirs[0]));
  ASSERT_TRUE(published.valid) << published.error;
  ++published.epoch;
  published.slab_epoch = activated_epochs[0];
  ASSERT_TRUE(StoreRing(dirs[0], published));
  const uint64_t old_slab_epoch = ReadDiskRingRecord(
      DiskCacheGroup::CanonicalDiskId(dirs[2])).slab_epoch;

  // A real older-release-style single-disk run: another activation (so its
  // slab epoch advances twice since its last record) and a served overwrite.
  {
    auto old_store = OpenSmallSlab(dirs[2], 16ull << 20);
    ASSERT_TRUE(old_store->Healthy()) << old_store->StartupError();
    ASSERT_TRUE(old_store->Activate()) << old_store->StartupError();
    EXPECT_EQ(old_store->CurrentRunEpoch(), old_slab_epoch + 2);
    const std::string bytes(4096, '1');
    ASSERT_EQ(old_store->Cache(key, bytes.data(), bytes.size()), Status::kOk);
    ASSERT_TRUE(old_store->Close());
  }
  {
    auto group = OpenSlabs(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    EXPECT_EQ(group->OpenRingResetKeys(), 2u);
    EXPECT_EQ(Get(group.get(), key), 0)
        << "partial publication hid the older activation and served stale home data";
  }
}

TEST_F(DiskRingIdentityTest, ForeignDiskCannotElectItselfOverEmptyCurrentRecords) {
  const auto dirs = Dirs(2);
  BlockKey key;
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    key = KeyOn(group.get(), 0);
    Put(group.get(), key, 'f');  // disk 1 remains empty but has a node record
  }
  DiskRingRecord foreign = ReadDiskRingRecord(
      DiskCacheGroup::CanonicalDiskId(dirs[0]));
  ASSERT_TRUE(foreign.valid) << foreign.error;
  foreign.node_id.fill(0xab);
  foreign.epoch = 50;
  ASSERT_TRUE(StoreRing(dirs[0], foreign));
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    EXPECT_EQ(group->OpenRingResetKeys(), 1u);
    EXPECT_EQ(Get(group.get(), key), 0)
        << "the foreign data disk elected its own id over the empty current disk";
  }
}

TEST_F(DiskRingIdentityTest, OnlyMovedRecordLossFailsClosedForEveryEngine) {
  for (const char* engine : {"file", "slab"}) {
    for (const char* damage : {"missing", "crc", "version", "flags", "member_length"}) {
      SCOPED_TRACE(std::string(engine) + "/" + damage);
      const fs::path root = base_ / (std::string(engine) + "-" + damage);
      ASSERT_TRUE(fs::create_directory(root));
      std::vector<std::string> dirs;
      for (size_t i = 0; i < 3; ++i) {
        const std::string dir = (root / ("disk" + std::to_string(i))).string();
        ASSERT_TRUE(fs::create_directory(dir));
        dirs.push_back(dir);
      }
      BlockKey key;
      {
        std::unique_ptr<DiskCacheGroup> group =
            std::strcmp(engine, "slab") == 0 ? OpenSlabs(dirs) : Open(dirs);
        ASSERT_TRUE(group->Healthy()) << group->StartupError();
        key = KeyOn(group.get(), 0);
        Put(group.get(), key, '0');
        Put(group.get(), KeyOn(group.get(), 1), 'b');
      }
      const std::string original = ReadBytes(RingPath(dirs[2]));
      ASSERT_EQ(::unlink(RingPath(dirs[2]).c_str()), 0);
      // The older one-disk run actually writes and removes K. Its record is
      // absent during that operation, just as it would be on an older release.
      if (std::strcmp(engine, "slab") == 0) {
        auto store = OpenSmallSlab(dirs[2], 16ull << 20);
        ASSERT_TRUE(store->Healthy()) << store->StartupError();
        ASSERT_TRUE(store->Activate()) << store->StartupError();
        const std::string bytes(4096, '1');
        ASSERT_EQ(store->Cache(key, bytes.data(), bytes.size()), Status::kOk);
        ASSERT_EQ(store->Remove(key), Status::kOk);
        ASSERT_TRUE(store->Close());
      } else {
        KVStore store({dirs[2], 16ull << 20});
        ASSERT_TRUE(store.Healthy()) << store.StartupError();
        const std::string bytes(4096, '1');
        ASSERT_EQ(store.Cache(key, bytes.data(), bytes.size()), Status::kOk);
        ASSERT_EQ(store.Remove(key), Status::kOk);
        ASSERT_TRUE(store.Close());
      }
      if (std::strcmp(damage, "missing") != 0) {
        std::string bad = original;
        if (std::strcmp(damage, "crc") == 0) {
          bad[68] ^= 1;
        } else if (std::strcmp(damage, "version") == 0) {
          PutLe32(&bad, 4, 999);
          FixRingCrc(&bad);
        } else if (std::strcmp(damage, "flags") == 0) {
          PutLe32(&bad, 40, 0x80000000);
          FixRingCrc(&bad);
        } else {
          PutLe32(&bad, 64, 0xffffffffu);
          FixRingCrc(&bad);
        }
        WriteBytes(RingPath(dirs[2]), bad);
      }
      {
        std::unique_ptr<DiskCacheGroup> group =
            std::strcmp(engine, "slab") == 0 ? OpenSlabs(dirs) : Open(dirs);
        ASSERT_TRUE(group->Healthy()) << group->StartupError();
        EXPECT_EQ(group->OpenRingResetKeys(), 2u) << engine << "/" << damage;
        EXPECT_EQ(Get(group.get(), key), 0)
            << engine << "/" << damage
            << ": the unchanged home retained its pre-old-run value";
      }
    }
  }
}

TEST_F(DiskRingIdentityTest, UnseenFreshEmptyMemberDoesNotColdResetExistingData) {
  auto dirs = Dirs(2);
  std::array<BlockKey, 4> stable{};
  size_t found = 0;
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    ConHash expanded;
    for (size_t i = 0; i < 2; ++i)
      expanded.AddNode(DiskCacheGroup::CanonicalDiskId(dirs[i]), 10);
    const std::string third = (base_ / "disk2").string();
    ASSERT_TRUE(fs::create_directory(third));
    expanded.AddNode(DiskCacheGroup::CanonicalDiskId(third), 10);
    expanded.Build();
    for (uint64_t id = 1000; found < stable.size(); ++id) {
      const BlockKey candidate{id, 0};
      const size_t old_home = group->DiskIndexOf(candidate);
      std::string home;
      ASSERT_TRUE(expanded.Lookup(candidate.Filename(), &home));
      const size_t new_home = home == DiskCacheGroup::CanonicalDiskId(dirs[0])
                                  ? 0
                                  : home == DiskCacheGroup::CanonicalDiskId(dirs[1]) ? 1 : 2;
      if (old_home != new_home || old_home >= 2) continue;
      stable[found++] = candidate;
      Put(group.get(), candidate, static_cast<char>('a' + found));
    }
    dirs.push_back(third);
  }
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
    EXPECT_EQ(group->OpenRingResetKeys(), 0u);
    for (size_t i = 0; i < stable.size(); ++i)
      EXPECT_EQ(Get(group.get(), stable[i]), static_cast<char>('a' + i + 1));
  }
}

TEST_F(DiskRingIdentityTest, CodecRejectsMalformedAndUnsafeRecords) {
  const auto dirs = Dirs(2);
  {
    auto group = Open(dirs);
    ASSERT_TRUE(group->Healthy()) << group->StartupError();
  }
  const fs::path path = RingPath(dirs[0]);
  const std::string valid = ReadBytes(path);
  ASSERT_GT(valid.size(), 72u);
  ASSERT_EQ(valid.compare(0, 4, "DFKR"), 0);
  ASSERT_EQ(GetLe32(valid, 44), 2u);
  auto reject = [&](const char* name, const std::string& bytes) {
    SCOPED_TRACE(name);
    WriteBytes(path, bytes);
    const DiskRingRecord record = ReadDiskRingRecord(
        DiskCacheGroup::CanonicalDiskId(dirs[0]));
    EXPECT_TRUE(record.present);
    EXPECT_FALSE(record.valid) << record.error;
  };
  auto mutate = [&](const char* name,
                    const std::function<void(std::string*)>& change) {
    std::string bytes = valid;
    change(&bytes);
    FixRingCrc(&bytes);
    reject(name, bytes);
  };
  mutate("version", [](std::string* b) { PutLe32(b, 4, 999); });
  mutate("forbidden flags", [](std::string* b) { PutLe32(b, 40, 0x80000000); });
  mutate("reserved", [](std::string* b) { PutLe32(b, 56, 1); });
  mutate("zero weight", [](std::string* b) { PutLe32(b, 12, 0); });
  mutate("excess weight", [](std::string* b) { PutLe32(b, 12, 65); });
  mutate("zero epoch", [](std::string* b) {
    std::fill(b->begin() + 16, b->begin() + 24, 0);
  });
  mutate("zero members", [](std::string* b) { PutLe32(b, 44, 0); });
  mutate("extra member", [](std::string* b) { PutLe32(b, 44, 3); });
  mutate("member length truncation", [](std::string* b) {
    PutLe32(b, 64, 0xffffffffu);
  });
  mutate("inconsistent total length", [&](std::string* b) {
    PutLe32(b, 8, static_cast<uint32_t>(valid.size() - 1));
  });
  mutate("trailing member bytes", [&](std::string* b) {
    b->push_back('X');
    PutLe32(b, 8, static_cast<uint32_t>(b->size()));
  });
  mutate("NUL member", [](std::string* b) { (*b)[68] = '\0'; });
  mutate("duplicate member", [&](std::string* b) {
    const uint32_t first_len = GetLe32(*b, 64);
    const size_t second_len_at = 68 + first_len;
    ASSERT_EQ(GetLe32(*b, second_len_at), first_len);
    const size_t second_at = second_len_at + 4;
    ASSERT_EQ(second_at + first_len + 4, b->size());
    std::copy_n(b->begin() + 68, first_len, b->begin() + second_at);
  });
  {
    std::string bytes = valid;
    bytes[68] ^= 1;
    reject("CRC mismatch", bytes);
  }
  reject("short header", "DFKR");
  {
    std::ofstream oversize(path, std::ios::binary | std::ios::trunc);
    oversize.seekp(16ull << 20);
    oversize.put('\0');
    oversize.close();
    const DiskRingRecord record = ReadDiskRingRecord(
        DiskCacheGroup::CanonicalDiskId(dirs[0]));
    EXPECT_TRUE(record.present);
    EXPECT_FALSE(record.valid);
  }
  ASSERT_EQ(::unlink(path.c_str()), 0);
  ASSERT_TRUE(fs::create_directory(path));
  {
    const DiskRingRecord record = ReadDiskRingRecord(
        DiskCacheGroup::CanonicalDiskId(dirs[0]));
    EXPECT_TRUE(record.present);
    EXPECT_FALSE(record.valid);
  }
  ASSERT_TRUE(fs::remove(path));
  fs::create_symlink(RingPath(dirs[1]), path);
  {
    const DiskRingRecord record = ReadDiskRingRecord(
        DiskCacheGroup::CanonicalDiskId(dirs[0]));
    EXPECT_TRUE(record.present);
    EXPECT_FALSE(record.valid);
  }
  ASSERT_EQ(::unlink(path.c_str()), 0);

  // A complete temporary record is never promoted in place of a missing main
  // record; a valid main record remains authoritative while the temp exists.
  const fs::path temp = path.parent_path() / kDiskRingTempName;
  WriteBytes(path, valid);
  WriteBytes(temp, valid);
  EXPECT_TRUE(ReadDiskRingRecord(DiskCacheGroup::CanonicalDiskId(dirs[0])).valid);
  ASSERT_EQ(::unlink(path.c_str()), 0);
  {
    const DiskRingRecord record = ReadDiskRingRecord(
        DiskCacheGroup::CanonicalDiskId(dirs[0]));
    EXPECT_FALSE(record.present);
    EXPECT_FALSE(record.valid);
  }
  WriteBytes(path, valid);
  EXPECT_TRUE(ReadDiskRingRecord(DiskCacheGroup::CanonicalDiskId(dirs[0])).valid);
}

TEST_F(DiskRingIdentityTest, SingleDiskPublicationFailureIsAnIOError) {
  const auto dirs = Dirs(1);
  DiskCacheGroup::Options options;
  options.cache_dirs = dirs;
  options.capacity_bytes = 32ull << 20;
  options.engine = "file";
  options.ring_record_write_for_test = [](size_t, const DiskRingRecord&) {
    return false;
  };
  DiskCacheGroup group(std::move(options));
  ASSERT_FALSE(group.Healthy());
  const BlockKey key{71, 0};
  const std::string value(4096, 'x');
  EXPECT_EQ(group.Cache(key, value.data(), value.size()), Status::kIOError);
  EXPECT_EQ(group.Remove(key), Status::kIOError);
  EXPECT_EQ(group.Count(), 0u);
  EXPECT_TRUE(group.DiskFailedFor(key));
}

}  // namespace
