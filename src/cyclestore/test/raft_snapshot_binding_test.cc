#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <braft/storage.h>
#include <braft/util.h>

#include "cyclestore/fsm_raft.h"

namespace {

namespace fs = std::filesystem;
using dfkv::cyclestore::CycleRaftFsm;
using dfkv::cyclestore::FsmConfig;

class TestWriter final : public braft::SnapshotWriter {
 public:
  explicit TestWriter(fs::path path) : path_(std::move(path)) {
    fs::create_directories(path_);
  }

  int save_meta(const braft::SnapshotMeta&) override { return 0; }
  int add_file(const std::string& filename,
               const google::protobuf::Message*) override {
    if (!fs::is_regular_file(path_ / filename)) return -1;
    files.push_back(filename);
    return 0;
  }
  int remove_file(const std::string& filename) override {
    files.erase(std::remove(files.begin(), files.end(), filename), files.end());
    return 0;
  }
  std::string get_path() override { return path_.string(); }
  void list_files(std::vector<std::string>* output) override { *output = files; }

  fs::path path_;
  std::vector<std::string> files;
};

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

bool Save(CycleRaftFsm* fsm, const fs::path& path,
          std::vector<std::string>* files, std::string* output) {
  TestWriter writer(path);
  braft::SynchronizedClosure done;
  fsm->on_snapshot_save(&writer, &done);
  if (!done.status().ok()) {
    *output = done.status().error_cstr();
    return false;
  }
  writer.list_files(files);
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
  fsm.on_leader_start(1);
  braft::Configuration conf;
  fsm.on_configuration_committed(conf, 1);
  std::vector<std::string> files;
  std::string detail;
  if (!Save(&fsm, root / "snapshot-1", &files, &detail)) {
    std::cerr << "initial save failed: " << detail << "\n";
    return 1;
  }
  // A legitimate configuration index can be ahead of the durable user DATA
  // index. The snapshot callback must close only that non-DATA gap.
  fsm.on_configuration_committed(conf, 2);
  fsm.on_leader_start(3);
  if (!Save(&fsm, root / "snapshot-2", &files, &detail)) {
    std::cerr << "configuration-gap save failed: " << detail << "\n";
    return 1;
  }
  TestReader mismatch(root / "snapshot-2", files, 3, 3);
  if (fsm.on_snapshot_load(&mismatch) == 0) {
    std::cerr << "outer N=3, business M=2 was incorrectly accepted\n";
    return 1;
  }
  std::cout << "REJECT_MISMATCH outer_index=3 business_index=2\n";
  TestReader matching(root / "snapshot-2", files, 2, 3);
  if (fsm.on_snapshot_load(&matching) != 0) {
    std::cerr << "bound snapshot was rejected\n";
    return 1;
  }
  std::cout << "ACCEPT_MATCH outer_index=2 outer_term=3 business_index=2 business_term=3\n";
  std::cout << "SNAPSHOT_BINDING PASS=3 SKIP=0 FAIL=0 evidence_root=" << root << "\n";
  return 0;
}
