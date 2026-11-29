#ifndef DFKV_CYCLESTORE_FSM_RAFT_H_
#define DFKV_CYCLESTORE_FSM_RAFT_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

#include <braft/raft.h>

#include "cycle_store.pb.h"
#include "cyclestore/fsm.h"
#include "cyclestore/raft_node.h"

namespace dfkv::cyclestore {

// Owns the S2 deterministic core and exposes it only through braft callbacks.
// S2 business records/journal/store implementation files remain untouched.
class CycleRaftFsm final : public braft::StateMachine {
 public:
  explicit CycleRaftFsm(FsmConfig config);
  ~CycleRaftFsm() override;

  StoreStatus Open(const std::string& db_path);
  void SetNodeStatusProvider(std::function<braft::NodeStatus()> provider);

  static std::string EncodeLookup(const v1::LookupRequest& request,
                                  std::int64_t issued_at_ms);
  static std::string EncodeCommit(const v1::CommitRequest& request,
                                  std::int64_t accepted_at_ms);
  static std::string EncodeGc(const v1::FamilyKey& family, bool drop_fence,
                              std::int64_t now_ms);

  bool HasOperation(const FamilyKey& family, const std::string& operation_id) const;
  std::string DebugForTest(const FamilyKey& family,
                           const std::string& operation_id) const;
  std::int64_t SnapshotLoadsForTest() const;
#ifndef DFKV_CYCLESTORE_STORE_FAULT_API
#define DFKV_CYCLESTORE_STORE_FAULT_API 1
#endif
#if DFKV_CYCLESTORE_STORE_FAULT_API
  void InjectFailureForTest(StoreFault fault);
#endif

  void on_apply(braft::Iterator& iter) override;
  void on_snapshot_save(braft::SnapshotWriter* writer,
                        braft::Closure* done) override;
  int on_snapshot_load(braft::SnapshotReader* reader) override;
  void on_leader_start(std::int64_t term) override;
  void on_leader_stop(const butil::Status& status) override;
  void on_start_following(const braft::LeaderChangeContext& ctx) override;
  void on_configuration_committed(const braft::Configuration& conf,
                                  std::int64_t index) override;
  void on_error(const braft::Error& error) override;
  void on_shutdown() override;

 private:
  StoreStatus OpenCore(const std::string& db_path, bool initialize_new);
  StoreStatus PersistCommandBoundary(std::uint64_t index, std::uint64_t term);

  FsmConfig config_;
  std::function<braft::NodeStatus()> node_status_provider_;
  std::int64_t latest_raft_term_ = -1;
  std::string db_path_;
  Store* store_ = nullptr;  // Non-owning; core_ is the sole owner.
  std::unique_ptr<CycleStateMachine> core_;
  mutable std::mutex mutex_;
  std::int64_t snapshot_saves_ = 0;
  std::int64_t snapshot_loads_ = 0;
  std::int64_t last_snapshot_index_ = 0;
};

struct CycleRaftServerOptions {
  std::string group_id;
  std::string peer_id;
  std::string initial_conf;
  std::string data_path;
  int election_timeout_ms = 500;
  int catchup_timeout_ms = 3000;
  FsmConfig fsm_config;
  bool enable_test_clock = false;
  std::int64_t initial_test_now_ms = 1000000;
};

// Separate application entry for the same controller binary. The legacy test
// FSM harness remains available when --business=false.
int RunCycleRaftServer(const CycleRaftServerOptions& options, int port);

}  // namespace dfkv::cyclestore

#endif  // DFKV_CYCLESTORE_FSM_RAFT_H_
