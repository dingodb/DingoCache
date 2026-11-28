#ifndef DFKV_CYCLESTORE_RAFT_NODE_H_
#define DFKV_CYCLESTORE_RAFT_NODE_H_

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include <braft/raft.h>
#include <butil/iobuf.h>
#include <butil/status.h>

namespace dfkv {
namespace cyclestore {

enum class RaftCommandType : uint8_t {
    kApply = 1,
    kReadBarrier = 2,
};

struct RaftResult {
    RaftResult() : apply_index(-1), apply_term(-1) {}

    butil::Status status;
    int64_t apply_index;
    int64_t apply_term;
    butil::IOBuf response;
};

struct RaftCompletion {
    RaftCompletion() : completed(false) {}

    std::mutex mutex;
    std::condition_variable cv;
    bool completed;
    RaftResult result;
};

// Completion delivered by braft. The FSM attaches the immutable response while
// it is exactly at the corresponding on_apply position, then lets the async
// guard invoke Run outside the state-machine callback stack.
class RaftClosure final : public braft::Closure {
public:
    explicit RaftClosure(std::shared_ptr<RaftCompletion> completion);

    void complete_applied(int64_t index, int64_t term,
                          const butil::IOBuf& response);
    void Run() override;

private:
    std::shared_ptr<RaftCompletion> completion_;
};

// A command consists of a one-byte RaftCommandType followed by opaque bytes.
// This is S3 scaffold framing, not the future CycleStore business wire format.
bool decode_raft_command(const butil::IOBuf& encoded,
                         RaftCommandType* type,
                         butil::IOBuf* payload);

struct RaftNodeOptions {
    RaftNodeOptions();

    std::string group_id;
    std::string peer_id;
    std::string initial_conf;
    std::string data_path;
    braft::StateMachine* fsm;
    int election_timeout_ms;
    int catchup_timeout_ms;
    int snapshot_interval_s;
};

// Owns only braft::Node; the caller owns the FSM and the brpc::Server.
class RaftNode {
public:
    RaftNode();
    ~RaftNode();

    RaftNode(const RaftNode&) = delete;
    RaftNode& operator=(const RaftNode&) = delete;

    int init(const RaftNodeOptions& options);
    void shutdown();
    void join();

    // These calls wait only on RPC/control threads. Never call them from
    // on_apply: doing so can deadlock braft's serial FSM queue.
    int apply(const std::string& payload, int64_t expected_term,
              int timeout_ms, RaftResult* result);
    int read_barrier(const std::string& query, int64_t expected_term,
                     int timeout_ms, RaftResult* result);
    int save(int timeout_ms, RaftResult* result);

    braft::NodeStatus get_status() const;
    int64_t leader_term() const;
    braft::PeerId leader_id() const;
    bool initialized() const { return node_ != nullptr; }

private:
    int submit(RaftCommandType type, const std::string& payload,
               int64_t expected_term, int timeout_ms, RaftResult* result);
    int wait_completion(const std::shared_ptr<RaftCompletion>& completion,
                        int timeout_ms, RaftResult* result) const;

    braft::Node* node_;
};

}  // namespace cyclestore
}  // namespace dfkv

#endif  // DFKV_CYCLESTORE_RAFT_NODE_H_
