#include "cyclestore/raft_node.h"

#include <cerrno>
#include <chrono>
#include <memory>

#include <braft/util.h>

namespace dfkv {
namespace cyclestore {

RaftClosure::RaftClosure(std::shared_ptr<RaftCompletion> completion)
    : completion_(std::move(completion)) {}

void RaftClosure::complete_applied(int64_t index, int64_t term,
                                   const butil::IOBuf& response) {
    std::lock_guard<std::mutex> lock(completion_->mutex);
    completion_->result.apply_index = index;
    completion_->result.apply_term = term;
    completion_->result.response = response;
}

void RaftClosure::Run() {
    std::unique_ptr<RaftClosure> self(this);
    {
        std::lock_guard<std::mutex> lock(completion_->mutex);
        completion_->result.status = status();
        completion_->completed = true;
    }
    completion_->cv.notify_all();
}

bool decode_raft_command(const butil::IOBuf& encoded,
                         RaftCommandType* type,
                         butil::IOBuf* payload) {
    if (encoded.size() < 1 || type == nullptr || payload == nullptr) {
        return false;
    }
    butil::IOBuf remainder = encoded;
    uint8_t raw_type = 0;
    if (remainder.cutn(&raw_type, sizeof(raw_type)) != sizeof(raw_type)) {
        return false;
    }
    if (raw_type != static_cast<uint8_t>(RaftCommandType::kApply) &&
        raw_type != static_cast<uint8_t>(RaftCommandType::kReadBarrier)) {
        return false;
    }
    *type = static_cast<RaftCommandType>(raw_type);
    *payload = remainder;
    return true;
}

RaftNodeOptions::RaftNodeOptions()
    : fsm(nullptr),
      election_timeout_ms(1000),
      catchup_timeout_ms(1000),
      snapshot_interval_s(0) {}

RaftNode::RaftNode() : node_(nullptr) {}

RaftNode::~RaftNode() {
    shutdown();
    join();
    delete node_;
    node_ = nullptr;
}

int RaftNode::init(const RaftNodeOptions& options) {
    if (node_ != nullptr || options.fsm == nullptr) {
        return EINVAL;
    }
    braft::PeerId peer;
    if (peer.parse(options.peer_id) != 0) {
        return EINVAL;
    }
    braft::NodeOptions node_options;
    if (node_options.initial_conf.parse_from(options.initial_conf) != 0) {
        return EINVAL;
    }
    node_options.fsm = options.fsm;
    node_options.node_owns_fsm = false;
    // The S2 checkpoint file hasher has a 1 MiB stack buffer. Run user
    // callbacks on pthread stacks instead of braft's smaller bthread stacks.
    node_options.usercode_in_pthread = true;
    node_options.election_timeout_ms = options.election_timeout_ms;
    node_options.catchup_timeout_ms = options.catchup_timeout_ms;
    node_options.snapshot_interval_s = options.snapshot_interval_s;
    const std::string prefix = "local://" + options.data_path;
    node_options.log_uri = prefix + "/log";
    node_options.raft_meta_uri = prefix + "/raft_meta";
    node_options.snapshot_uri = prefix + "/snapshot";

    std::unique_ptr<braft::Node> node(
        new braft::Node(options.group_id, peer));
    const int rc = node->init(node_options);
    if (rc != 0) {
        return rc;
    }
    node_ = node.release();
    return 0;
}

void RaftNode::shutdown() {
    if (node_ != nullptr) {
        node_->shutdown(nullptr);
    }
}

void RaftNode::join() {
    if (node_ != nullptr) {
        node_->join();
    }
}

int RaftNode::apply(const std::string& payload, int64_t expected_term,
                    int timeout_ms, RaftResult* result) {
    return submit(RaftCommandType::kApply, payload, expected_term,
                  timeout_ms, result);
}

int RaftNode::read_barrier(const std::string& query, int64_t expected_term,
                           int timeout_ms, RaftResult* result) {
    return submit(RaftCommandType::kReadBarrier, query, expected_term,
                  timeout_ms, result);
}

int RaftNode::save(int timeout_ms, RaftResult* result) {
    if (node_ == nullptr || result == nullptr || timeout_ms <= 0) {
        return EINVAL;
    }
    auto completion = std::make_shared<RaftCompletion>();
    node_->snapshot(new RaftClosure(completion));
    return wait_completion(completion, timeout_ms, result);
}

braft::NodeStatus RaftNode::get_status() const {
    braft::NodeStatus status;
    if (node_ != nullptr) {
        node_->get_status(&status);
    }
    return status;
}

int64_t RaftNode::leader_term() const {
    if (node_ == nullptr || !node_->is_leader()) {
        return -1;
    }
    return get_status().term;
}

braft::PeerId RaftNode::leader_id() const {
    return node_ == nullptr ? braft::PeerId() : node_->leader_id();
}

int RaftNode::submit(RaftCommandType type, const std::string& payload,
                     int64_t expected_term, int timeout_ms,
                     RaftResult* result) {
    if (node_ == nullptr || result == nullptr || timeout_ms <= 0 ||
        expected_term < 0) {
        return EINVAL;
    }
    const uint8_t raw_type = static_cast<uint8_t>(type);
    butil::IOBuf data;
    data.append(&raw_type, sizeof(raw_type));
    data.append(payload);

    auto completion = std::make_shared<RaftCompletion>();
    braft::Task task;
    task.data = &data;
    task.done = new RaftClosure(completion);
    task.expected_term = expected_term;
    node_->apply(task);
    return wait_completion(completion, timeout_ms, result);
}

int RaftNode::wait_completion(
        const std::shared_ptr<RaftCompletion>& completion,
        int timeout_ms, RaftResult* result) const {
    std::unique_lock<std::mutex> lock(completion->mutex);
    if (!completion->cv.wait_for(
            lock, std::chrono::milliseconds(timeout_ms),
            [&completion] { return completion->completed; })) {
        *result = RaftResult();
        result->status.set_error(
            ETIMEDOUT, "raft completion timed out; outcome is unknown");
        return ETIMEDOUT;
    }
    *result = completion->result;
    return result->status.ok() ? 0 : result->status.error_code();
}

}  // namespace cyclestore
}  // namespace dfkv
