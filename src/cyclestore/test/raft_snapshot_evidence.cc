#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

#include <braft/local_storage.pb.h>
#include <braft/protobuf_file.h>
#include <braft/snapshot.h>

#include "cyclestore/records.h"

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: raft_snapshot_evidence <actual-snapshot-directory>\n";
    return 2;
  }
  const std::filesystem::path snapshot(argv[1]);
  braft::LocalSnapshotPbMeta outer;
  braft::ProtoBufFile outer_file((snapshot / "__raft_snapshot_meta").string());
  if (outer_file.load(&outer) != 0) {
    std::cerr << "cannot load actual braft SnapshotMeta\n";
    return 1;
  }
  std::ifstream input(snapshot / "business_checkpoint.bin", std::ios::binary);
  if (!input) {
    std::cerr << "missing actual business_checkpoint.bin\n";
    return 1;
  }
  dfkv::cyclestore::Bytes bytes{
      std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
  dfkv::cyclestore::Checkpoint checkpoint;
  std::string error;
  if (!dfkv::cyclestore::DecodeCheckpoint(bytes, &checkpoint, &error)) {
    std::cerr << "cannot decode business checkpoint: " << error << "\n";
    return 1;
  }
  const bool match =
      static_cast<std::uint64_t>(outer.meta().last_included_index()) ==
          checkpoint.last_included_index &&
      static_cast<std::uint64_t>(outer.meta().last_included_term()) ==
          checkpoint.last_included_term;
  std::cout << "ACTUAL_OUTER last_included_index=" << outer.meta().last_included_index()
            << " last_include_log_term=" << outer.meta().last_included_term() << "\n";
  std::cout << "BUSINESS_DESCRIPTOR last_included_index="
            << checkpoint.last_included_index
            << " last_included_term=" << checkpoint.last_included_term
            << " column_families=meta,family,node,lease,operation,expiry,default\n";
  std::cout << "IDENTITY_MATCH=" << (match ? 1 : 0)
            << " evidence_root=" << snapshot << "\n";
  return match ? 0 : 1;
}
