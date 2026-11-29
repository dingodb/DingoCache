#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <braft/snapshot.h>
#include <braft/storage.h>
#include <braft/util.h>

#include "cyclestore/fsm_raft.h"

namespace {

namespace fs = std::filesystem;
using dfkv::cyclestore::CycleRaftFsm;
using dfkv::cyclestore::FsmConfig;

class TestReader final : public braft::SnapshotReader {
 public:
  TestReader(fs::path path, std::vector<std::string> files,
             std::int64_t index, std::int64_t term)
      : path_(std::move(path)), files_(std::move(files)) {
    meta_.set_last_included_index(index);
    meta_.set_last_included_term(term);
  }

  int load_meta(braft::SnapshotMeta* output) override {
    output->CopyFrom(meta_);
    return 0;
  }
  std::string get_path() override { return path_.string(); }
  std::string generate_uri_for_copy() override { return {}; }
  void list_files(std::vector<std::string>* output) override { *output = files_; }

 private:
  fs::path path_;
  std::vector<std::string> files_;
  braft::SnapshotMeta meta_;
};

fs::path SnapshotPath(const fs::path& storage_root, std::int64_t index) {
  std::ostringstream name;
  name << "snapshot_" << std::setw(20) << std::setfill('0') << index;
  return storage_root / name.str();
}

bool Save(CycleRaftFsm* fsm, braft::LocalSnapshotStorage* storage,
          const fs::path& storage_root, std::int64_t index, std::int64_t term,
          fs::path* snapshot, std::vector<std::string>* files,
          std::string* output) {
  braft::SnapshotWriter* writer = storage->create();
  if (writer == nullptr) {
    *output = "create LocalSnapshotWriter failed";
    return false;
  }
  braft::SnapshotMeta meta;
  meta.set_last_included_index(index);
  meta.set_last_included_term(term);
  braft::SynchronizedClosure done;
  fsm->on_snapshot_save(writer, &done);
  // braft installs its SnapshotMeta only after the FSM callback succeeds.
  if (writer->save_meta(meta) != 0) {
    *output = "save outer snapshot metadata failed";
    storage->close(writer);
    return false;
  }
  writer->list_files(files);
  const int closed = storage->close(writer);
  if (!done.status().ok()) {
    *output = done.status().error_cstr();
    return false;
  }
  if (closed != 0) {
    *output = "close LocalSnapshotWriter failed";
    return false;
  }
  *snapshot = SnapshotPath(storage_root, index);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: raft_snapshot_binding_test <absent-evidence-dir>\n";
    return 2;
  }
  std::error_code error;
  const fs::path root(argv[1]);
  if (fs::exists(root, error)) {
    std::cerr << "evidence root already exists\n";
    return 2;
  }
  fs::create_directories(root, error);
  if (error) return 1;

  CycleRaftFsm fsm(FsmConfig{});
  const auto opened = fsm.Open((root / "business").string());
  if (!opened.ok()) {
    std::cerr << "open failed: " << opened.detail << "\n";
    return 1;
  }
  braft::NodeStatus applied;
  fsm.SetNodeStatusProvider([&applied] { return applied; });
  const fs::path storage_root = root / "raft-snapshots";
  braft::LocalSnapshotStorage storage(storage_root.string());
  if (storage.init() != 0) {
    std::cerr << "initialize LocalSnapshotStorage failed\n";
    return 1;
  }

  // No business DATA has been applied. braft's first committed leader no-op
  // is sufficient to save and restore a correctly bound empty business state.
  fsm.on_leader_start(1);
  applied.known_applied_index = 1;
  applied.term = 1;
  fs::path first_snapshot;
  std::vector<std::string> files;
  std::string detail;
  if (!Save(&fsm, &storage, storage_root, 1, 1, &first_snapshot, &files, &detail)) {
    std::cerr << "first-noop save failed: " << detail << "\n";
    return 1;
  }
  TestReader first_matching(first_snapshot, files, 1, 1);
  if (fsm.on_snapshot_load(&first_matching) != 0) {
    std::cerr << "first-noop snapshot was rejected\n";
    return 1;
  }
  std::cout << "ACCEPT_FIRST_NOOP outer_index=1 outer_term=1 business_index=1 business_term=1\n";

  // A second leader/no-op transition still needs no intervening business
  // command. The live applied-status view supplies index 2, term 3.
  fsm.on_leader_start(3);
  applied.known_applied_index = 2;
  applied.term = 3;
  fs::path second_snapshot;
  if (!Save(&fsm, &storage, storage_root, 2, 3, &second_snapshot, &files, &detail)) {
    std::cerr << "later-noop save failed: " << detail << "\n";
    return 1;
  }
  TestReader mismatch(second_snapshot, files, 3, 3);
  if (fsm.on_snapshot_load(&mismatch) == 0) {
    std::cerr << "outer N=3, business M=2 was incorrectly accepted\n";
    return 1;
  }
  std::cout << "REJECT_MISMATCH outer_index=3 business_index=2\n";
  TestReader matching(second_snapshot, files, 2, 3);
  if (fsm.on_snapshot_load(&matching) != 0) {
    std::cerr << "later-noop bound snapshot was rejected\n";
    return 1;
  }
  std::cout << "ACCEPT_LATER_NOOP outer_index=2 outer_term=3 business_index=2 business_term=3\n";
  std::cout << "SNAPSHOT_BINDING PASS=5 SKIP=0 FAIL=0 evidence_root=" << root << "\n";
  return 0;
}
