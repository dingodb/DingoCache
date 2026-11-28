#ifndef DFKV_CYCLESTORE_RAFT_TEST_FSM_H_
#define DFKV_CYCLESTORE_RAFT_TEST_FSM_H_

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <braft/raft.h>
#include <rocksdb/db.h>

namespace dfkv {
namespace cyclestore {
namespace test {

struct RaftTestState {
    RaftTestState();

    std::string history;
    int64_t record_count;
    int64_t barrier_count;
    int64_t last_applied_index;
    int64_t last_applied_term;
    int64_t snapshot_saves;
    int64_t snapshot_loads;

    std::string summary() const;
};

// Deterministic S3-only FSM. Its persistent business state is a sequence of
// opaque apply payloads in records plus a history projection in meta.
class RaftTestFsm final : public braft::StateMachine {
public:
    explicit RaftTestFsm(std::string db_path);
    ~RaftTestFsm() override;

    int open();
    RaftTestState state() const;

    void on_apply(braft::Iterator& iter) override;
    void on_snapshot_save(braft::SnapshotWriter* writer,
                          braft::Closure* done) override;
    int on_snapshot_load(braft::SnapshotReader* reader) override;
    void on_leader_start(int64_t term) override;
    void on_leader_stop(const butil::Status& status) override;
    void on_error(const braft::Error& error) override;
    void on_shutdown() override;

private:
    int open_database_locked();
    void close_database_locked();
    int load_meta_locked();

    const std::string db_path_;
    std::unique_ptr<rocksdb::DB> db_;
    std::vector<rocksdb::ColumnFamilyHandle*> handles_;
    mutable std::mutex mutex_;
    RaftTestState state_;
};

}  // namespace test
}  // namespace cyclestore
}  // namespace dfkv

#endif  // DFKV_CYCLESTORE_RAFT_TEST_FSM_H_
