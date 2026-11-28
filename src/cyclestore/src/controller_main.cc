#include <cerrno>
#include <iostream>
#include <string>
#include <unistd.h>

#include <brpc/channel.h>
#include <brpc/closure_guard.h>
#include <brpc/controller.h>
#include <brpc/server.h>
#include <braft/raft.h>
#include <butil/at_exit.h>
#include <butil/logging.h>
#include <gflags/gflags.h>
#include <google/protobuf/util/json_util.h>

#include "cyclestore/cycle_service.h"
#include "cyclestore/fsm_raft.h"
#include "cyclestore/raft_node.h"
#include "raft_control.pb.h"
#include "raft_test_fsm.h"

DEFINE_string(mode, "serve", "serve or client");
DEFINE_string(group, "CycleStoreS3", "raft group id");
DEFINE_string(peer, "", "this PeerId, for example 127.0.0.1:28100:0");
DEFINE_string(conf, "", "comma-separated three-peer initial configuration");
DEFINE_string(data_path, "", "isolated replica data directory");
DEFINE_int32(port, 0, "brpc/raft listen port");
DEFINE_int32(election_timeout_ms, 500, "test election timeout");
DEFINE_int32(catchup_timeout_ms, 2000, "test catch-up timeout");
DEFINE_string(address, "", "client target 127.0.0.1:port");
DEFINE_string(operation, "status", "status, debug, propose, read, snapshot");
DEFINE_string(payload, "", "opaque apply payload or read query");
DEFINE_int64(expected_term, 0, "0 selects the current observed leader term");
DEFINE_int32(timeout_ms, 10000, "raft completion timeout");
DEFINE_int32(rpc_timeout_ms, 15000, "control RPC transport timeout");
DEFINE_bool(business, false, "run replicated S2 CycleStore instead of legacy test FSM");
DEFINE_bool(enable_test_clock, false, "enable admin-controlled test-only authoritative clock");
DEFINE_int64(initial_test_now_ms, 1000000, "initial test clock timestamp");
DEFINE_uint64(prefill_window_ms, 60000, "lookup prefill retention window");
DEFINE_uint64(commit_window_ms, 120000, "lookup commit retention window");
DEFINE_uint64(retry_window_ms, 300000, "receipt/prune retention window");
DEFINE_string(scope, "s3-test", "admin debug family scope");
DEFINE_string(domain, "s3-test-domain", "admin debug family domain");
DEFINE_string(family_root_hash, "root-hash", "admin family root bytes");
DEFINE_bool(drop_fence, false, "request final fence reset during admin GC");
DEFINE_uint64(now_ms, 0, "test clock or GC timestamp; zero uses clock");
DEFINE_string(request_file, "", "LookupRequest/CommitRequest JSON input");

namespace dfkv {
namespace cyclestore {
namespace {

namespace control = dfkv::cyclestore::raft::test;

void FillStatus(const RaftNode& node, control::ControlResponse* response) {
    const braft::NodeStatus status = node.get_status();
    response->set_peer(status.peer_id.to_string());
    response->set_leader(status.leader_id.to_string());
    response->set_node_state(braft::state2str(status.state));
    response->set_term(status.term);
    response->set_committed_index(status.committed_index);
    response->set_known_applied_index(status.known_applied_index);
    response->set_first_index(status.first_index);
    response->set_last_index(status.last_index);
}

void FillUnavailable(control::ControlResponse* response, int code,
                     const std::string& text) {
    response->set_ok(false);
    response->set_outcome("UNAVAILABLE");
    response->set_error_code(code);
    response->set_error_text("UNAVAILABLE: " + text);
}

class ControlServiceImpl final : public control::RaftControl {
public:
    ControlServiceImpl(RaftNode* node, test::RaftTestFsm* fsm)
        : node_(node), fsm_(fsm) {}

    void Control(google::protobuf::RpcController*,
                 const control::ControlRequest* request,
                 control::ControlResponse* response,
                 google::protobuf::Closure* done) override {
        brpc::ClosureGuard guard(done);
        FillStatus(*node_, response);
        const std::string& operation = request->operation();
        if (operation == "status") {
            response->set_ok(true);
            response->set_outcome("OK");
            return;
        }
        if (operation == "debug") {
            response->set_ok(true);
            response->set_outcome("OK");
            response->set_debug_state(fsm_->state().summary());
            return;
        }
        if (operation != "propose" && operation != "read" &&
            operation != "snapshot") {
            response->set_ok(false);
            response->set_outcome("INVALID_ARGUMENT");
            response->set_error_code(EINVAL);
            response->set_error_text("unknown control operation");
            return;
        }
        if (node_->leader_term() < 0) {
            FillUnavailable(response, EPERM, "node is not leader");
            return;
        }

        const braft::NodeStatus before = node_->get_status();
        const int64_t expected_term = request->expected_term() == 0
            ? before.term : request->expected_term();
        const int timeout_ms = request->timeout_ms() > 0
            ? request->timeout_ms() : 10000;
        RaftResult result;
        int rc = EINVAL;
        if (operation == "propose") {
            rc = node_->apply(request->payload(), expected_term,
                              timeout_ms, &result);
        } else if (operation == "read") {
            rc = node_->read_barrier(request->payload(), expected_term,
                                     timeout_ms, &result);
        } else {
            rc = node_->save(timeout_ms, &result);
        }
        if (rc != 0) {
            FillUnavailable(response, rc, result.status.error_cstr());
        } else {
            response->set_ok(true);
            response->set_outcome("OK");
        }
        response->set_apply_index(result.apply_index);
        response->set_apply_term(result.apply_term);
        response->set_response_payload(result.response.to_string());
        FillStatus(*node_, response);
    }

private:
    RaftNode* node_;
    test::RaftTestFsm* fsm_;
};

int RunClient() {
    brpc::Channel channel;
    brpc::ChannelOptions options;
    if (channel.Init(FLAGS_address.c_str(), &options) != 0) {
        LOG(ERROR) << "cannot initialize control channel";
        return 1;
    }
    control::ControlRequest request;
    request.set_operation(FLAGS_operation);
    request.set_payload(FLAGS_payload);
    request.set_expected_term(FLAGS_expected_term);
    request.set_timeout_ms(FLAGS_timeout_ms);
    request.set_now_ms(FLAGS_now_ms);
    request.set_drop_fence(FLAGS_drop_fence);
    request.mutable_family()->set_scope_id(FLAGS_scope);
    request.mutable_family()->set_cache_domain_id(FLAGS_domain);
    request.mutable_family()->set_family_root_hash(FLAGS_family_root_hash);
    control::ControlResponse response;
    brpc::Controller controller;
    controller.set_timeout_ms(FLAGS_rpc_timeout_ms);
    control::RaftControl_Stub stub(&channel);
    stub.Control(&controller, &request, &response, nullptr);
    if (controller.Failed()) {
        FillUnavailable(&response, controller.ErrorCode(),
                        controller.ErrorText());
    }
    google::protobuf::util::JsonPrintOptions print_options;
    print_options.add_whitespace = false;
    print_options.always_print_primitive_fields = true;
    std::string json;
    const auto status = google::protobuf::util::MessageToJsonString(
        response, &json, print_options);
    if (!status.ok()) {
        LOG(ERROR) << "cannot serialize control response: " << status;
        return 1;
    }
    std::cout << json << "\n";
    return 0;
}

int RunServer() {
    if (FLAGS_peer.empty() || FLAGS_conf.empty() || FLAGS_data_path.empty() ||
        FLAGS_port <= 0) {
        LOG(ERROR) << "serve requires --peer --conf --data_path --port";
        return 2;
    }
    test::RaftTestFsm fsm(FLAGS_data_path + "/rocksdb");
    if (fsm.open() != 0) {
        return 1;
    }
    RaftNode node;
    ControlServiceImpl service(&node, &fsm);
    brpc::Server server;
    if (server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE) != 0 ||
        braft::add_service(&server, FLAGS_port) != 0) {
        LOG(ERROR) << "failed to register control/raft services";
        return 1;
    }
    if (server.Start(FLAGS_port, nullptr) != 0) {
        LOG(ERROR) << "failed to start brpc server";
        return 1;
    }

    RaftNodeOptions options;
    options.group_id = FLAGS_group;
    options.peer_id = FLAGS_peer;
    options.initial_conf = FLAGS_conf;
    options.data_path = FLAGS_data_path;
    options.fsm = &fsm;
    options.election_timeout_ms = FLAGS_election_timeout_ms;
    options.catchup_timeout_ms = FLAGS_catchup_timeout_ms;
    options.snapshot_interval_s = 0;
    if (node.init(options) != 0) {
        LOG(ERROR) << "failed to initialize raft node";
        server.Stop(0);
        server.Join();
        return 1;
    }
    LOG(INFO) << "CYCLE_CONTROLLER_READY peer=" << FLAGS_peer
              << " pid=" << getpid()
              << " data_path=" << FLAGS_data_path
              << " column_families=default,meta,records";
    while (!brpc::IsAskedToQuit()) {
        usleep(100000);
    }
    LOG(INFO) << "CYCLE_CONTROLLER_STOP peer=" << FLAGS_peer;
    node.shutdown();
    server.Stop(0);
    node.join();
    server.Join();
    return 0;
}

}  // namespace
}  // namespace cyclestore
}  // namespace dfkv

int main(int argc, char* argv[]) {
    google::ParseCommandLineFlags(&argc, &argv, true);
    butil::AtExitManager exit_manager;
    if (FLAGS_mode == "client") {
        return dfkv::cyclestore::RunClient();
    }
    if (FLAGS_mode == "lookup" || FLAGS_mode == "commit") {
        dfkv::cyclestore::CycleClientOptions options;
        options.address = FLAGS_address;
        options.operation = FLAGS_mode;
        options.request_json_path = FLAGS_request_file;
        options.timeout_ms = FLAGS_rpc_timeout_ms;
        return dfkv::cyclestore::RunCycleClient(options);
    }
    if (FLAGS_mode == "serve" && FLAGS_business) {
        dfkv::cyclestore::CycleRaftServerOptions options;
        options.group_id = FLAGS_group;
        options.peer_id = FLAGS_peer;
        options.initial_conf = FLAGS_conf;
        options.data_path = FLAGS_data_path;
        options.election_timeout_ms = FLAGS_election_timeout_ms;
        options.catchup_timeout_ms = FLAGS_catchup_timeout_ms;
        options.fsm_config.prefill_window_ms = FLAGS_prefill_window_ms;
        options.fsm_config.commit_window_ms = FLAGS_commit_window_ms;
        options.fsm_config.retry_window_ms = FLAGS_retry_window_ms;
        options.enable_test_clock = FLAGS_enable_test_clock;
        options.initial_test_now_ms = FLAGS_initial_test_now_ms;
        return dfkv::cyclestore::RunCycleRaftServer(options, FLAGS_port);
    }
    if (FLAGS_mode == "serve") {
        return dfkv::cyclestore::RunServer();
    }
    LOG(ERROR) << "--mode must be serve or client";
    return 2;
}
