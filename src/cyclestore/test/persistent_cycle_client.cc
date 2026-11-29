#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <unistd.h>

#include <brpc/channel.h>
#include <brpc/controller.h>
#include <butil/at_exit.h>
#include <butil/logging.h>
#include <gflags/gflags.h>
#include <google/protobuf/util/json_util.h>

#include "cycle_store.pb.h"
#include "raft_control.pb.h"
#include "cyclestore/fsm_raft.h"

DEFINE_string(address, "", "leader 127.0.0.1:port");
DEFINE_int32(rpc_timeout_ms, 30000, "per-RPC timeout");
DEFINE_bool(single_status, false, "execute one status RPC and exit");
DEFINE_bool(instrument_payload, false, "measure JSON/proto/business-frame sizes and serialization outside Stub RTT");

namespace dfkv::cyclestore {
namespace {

using Clock = std::chrono::steady_clock;
namespace control = dfkv::cyclestore::raft::test;

std::int64_t Nanos(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

std::string JsonEscape(const std::string& input) {
  std::string output;
  output.reserve(input.size() + 8);
  for (const unsigned char value : input) {
    switch (value) {
      case '\\': output += "\\\\"; break;
      case '"': output += "\\\""; break;
      case '\n': output += "\\n"; break;
      case '\r': output += "\\r"; break;
      case '\t': output += "\\t"; break;
      default:
        if (value < 0x20) {
          constexpr char kHex[] = "0123456789abcdef";
          output += "\\u00";
          output.push_back(kHex[value >> 4]);
          output.push_back(kHex[value & 0xf]);
        } else {
          output.push_back(static_cast<char>(value));
        }
    }
  }
  return output;
}

void PrintFailure(std::uint64_t sequence, const std::string& operation,
                  std::int64_t prepare_ns, const std::string& error) {
  std::cout << "{\"sequence\":" << sequence << ",\"operation\":\""
            << operation << "\",\"prepare_latency_ns\":" << prepare_ns
            << ",\"latency_ns\":0,\"ok\":false,\"error\":\""
            << JsonEscape(error) << "\"}\n";
  std::cout.flush();
}

template <typename Response>
std::string ResponseJson(const Response& response) {
  google::protobuf::util::JsonPrintOptions options;
  options.add_whitespace = false;
  options.always_print_primitive_fields = true;
  std::string output;
  const auto status = google::protobuf::util::MessageToJsonString(response, &output, options);
  return status.ok() ? output : std::string();
}

class PersistentClient {
 public:
  PersistentClient(std::string address, int timeout_ms)
      : address_(std::move(address)), timeout_ms_(timeout_ms),
        cycle_stub_(&channel_), control_stub_(&channel_) {}

  int Init() {
    const auto started = Clock::now();
    if (channel_.Init(address_.c_str(), nullptr) != 0) return -1;
    channel_init_ns_ = Nanos(started, Clock::now());
    return 0;
  }

  std::int64_t channel_init_ns() const { return channel_init_ns_; }

  bool Status(std::uint64_t sequence) {
    control::ControlRequest request;
    request.set_operation("status");
    control::ControlResponse response;
    brpc::Controller controller;
    controller.set_timeout_ms(timeout_ms_);
    const auto started = Clock::now();
    control_stub_.Control(&controller, &request, &response, nullptr);
    const auto elapsed = Nanos(started, Clock::now());
    if (controller.Failed()) {
      PrintFailure(sequence, "status", 0, controller.ErrorText());
      return false;
    }
    const std::string json = ResponseJson(response);
    if (json.empty()) {
      PrintFailure(sequence, "status", 0, "status response JSON serialization failed");
      return false;
    }
    PrintSuccess(sequence, "status", 0, elapsed, json);
    return true;
  }

  bool Lookup(std::uint64_t sequence, const std::string& path) {
    const auto prepare_started = Clock::now();
    std::ifstream input(path);
    if (!input) {
      PrintFailure(sequence, "lookup", 0, "cannot open request JSON " + path);
      return false;
    }
    const std::string source((std::istreambuf_iterator<char>(input)),
                             std::istreambuf_iterator<char>());
    v1::LookupRequest request;
    const auto parse = google::protobuf::util::JsonStringToMessage(source, &request);
    const auto prepare_ns = Nanos(prepare_started, Clock::now());
    if (!parse.ok()) {
      PrintFailure(sequence, "lookup", prepare_ns, std::string(parse.ToString()));
      return false;
    }
    std::string instrumentation;
    if (FLAGS_instrument_payload) {
      const auto serialize_started = Clock::now();
      std::string wire;
      if (!request.SerializeToString(&wire)) {
        PrintFailure(sequence, "lookup", prepare_ns, "lookup request protobuf serialization failed");
        return false;
      }
      const auto serialize_ns = Nanos(serialize_started, Clock::now());
      instrumentation = ",\"request_json_bytes\":" + std::to_string(source.size()) +
          ",\"request_proto_bytes\":" + std::to_string(wire.size()) +
          ",\"protobuf_serialize_ns\":" + std::to_string(serialize_ns);
    }
    v1::LookupResponse response;
    brpc::Controller controller;
    controller.set_timeout_ms(timeout_ms_);
    const auto started = Clock::now();
    cycle_stub_.Lookup(&controller, &request, &response, nullptr);
    const auto elapsed = Nanos(started, Clock::now());
    if (controller.Failed()) {
      PrintFailure(sequence, "lookup", prepare_ns, controller.ErrorText());
      return false;
    }
    if (FLAGS_instrument_payload) {
        const auto entry_started = Clock::now();
        const std::string entry = CycleRaftFsm::EncodeLookup(request, response.authoritative_now_ms());
        const auto entry_ns = Nanos(entry_started, Clock::now());
        if (entry.empty()) {
          PrintFailure(sequence, "lookup", prepare_ns, "lookup business frame serialization failed");
          return false;
        }
        instrumentation += ",\"response_proto_bytes\":" + std::to_string(response.ByteSizeLong()) +
            ",\"raft_business_command_bytes\":" + std::to_string(entry.size()) +
            ",\"braft_task_payload_bytes\":" + std::to_string(entry.size() + 1) +
            ",\"business_frame_encode_ns\":" + std::to_string(entry_ns);
    }
    const auto response_json_started = Clock::now();
    const std::string json = ResponseJson(response);
    const auto response_json_ns = Nanos(response_json_started, Clock::now());
    if (json.empty()) {
      PrintFailure(sequence, "lookup", prepare_ns, "lookup response JSON serialization failed");
      return false;
    }
    if (FLAGS_instrument_payload)
      instrumentation += ",\"response_json_serialize_ns\":" + std::to_string(response_json_ns);
    PrintSuccess(sequence, "lookup", prepare_ns, elapsed, json, instrumentation);
    return true;
  }

  bool Commit(std::uint64_t sequence, const std::string& path) {
    const auto prepare_started = Clock::now();
    std::ifstream input(path);
    if (!input) {
      PrintFailure(sequence, "commit", 0, "cannot open request JSON " + path);
      return false;
    }
    const std::string source((std::istreambuf_iterator<char>(input)),
                             std::istreambuf_iterator<char>());
    v1::CommitRequest request;
    const auto parse = google::protobuf::util::JsonStringToMessage(source, &request);
    const auto prepare_ns = Nanos(prepare_started, Clock::now());
    if (!parse.ok()) {
      PrintFailure(sequence, "commit", prepare_ns, std::string(parse.ToString()));
      return false;
    }
    std::string instrumentation;
    if (FLAGS_instrument_payload) {
      const auto serialize_started = Clock::now();
      std::string wire;
      if (!request.SerializeToString(&wire)) {
        PrintFailure(sequence, "commit", prepare_ns, "commit request protobuf serialization failed");
        return false;
      }
      const auto serialize_ns = Nanos(serialize_started, Clock::now());
      instrumentation = ",\"request_json_bytes\":" + std::to_string(source.size()) +
          ",\"request_proto_bytes\":" + std::to_string(wire.size()) +
          ",\"protobuf_serialize_ns\":" + std::to_string(serialize_ns);
    }
    v1::CommitResponse response;
    brpc::Controller controller;
    controller.set_timeout_ms(timeout_ms_);
    const auto started = Clock::now();
    cycle_stub_.Commit(&controller, &request, &response, nullptr);
    const auto elapsed = Nanos(started, Clock::now());
    if (controller.Failed()) {
      PrintFailure(sequence, "commit", prepare_ns, controller.ErrorText());
      return false;
    }
    if (FLAGS_instrument_payload) {
        if (!response.has_receipt() && !response.evidence_fallback_required()) {
          PrintFailure(sequence, "commit", prepare_ns, "commit receipt missing; cannot reproduce accepted_at frame");
          return false;
        }
        instrumentation += ",\"response_proto_bytes\":" + std::to_string(response.ByteSizeLong());
        if (response.has_receipt()) {
          const auto entry_started = Clock::now();
          const std::string entry = CycleRaftFsm::EncodeCommit(
              request, static_cast<std::int64_t>(response.receipt().accepted_at_ms()));
          const auto entry_ns = Nanos(entry_started, Clock::now());
          if (entry.empty()) {
            PrintFailure(sequence, "commit", prepare_ns, "commit business frame serialization failed");
            return false;
          }
          instrumentation += ",\"raft_business_command_bytes\":" + std::to_string(entry.size()) +
              ",\"braft_task_payload_bytes\":" + std::to_string(entry.size() + 1) +
              ",\"business_frame_encode_ns\":" + std::to_string(entry_ns);
        }
    }
    const auto response_json_started = Clock::now();
    const std::string json = ResponseJson(response);
    const auto response_json_ns = Nanos(response_json_started, Clock::now());
    if (json.empty()) {
      PrintFailure(sequence, "commit", prepare_ns, "commit response JSON serialization failed");
      return false;
    }
    if (FLAGS_instrument_payload)
      instrumentation += ",\"response_json_serialize_ns\":" + std::to_string(response_json_ns);
    PrintSuccess(sequence, "commit", prepare_ns, elapsed, json, instrumentation);
    return true;
  }

 private:
  static void PrintSuccess(std::uint64_t sequence, const std::string& operation,
                           std::int64_t prepare_ns, std::int64_t latency_ns,
                           const std::string& response_json,
                           const std::string& instrumentation = {}) {
    std::cout << "{\"sequence\":" << sequence << ",\"operation\":\"" << operation
              << "\",\"prepare_latency_ns\":" << prepare_ns
              << ",\"latency_ns\":" << latency_ns << ",\"ok\":true"
              << instrumentation << ",\"response\":" << response_json << "}\n";
    std::cout.flush();
  }

  std::string address_;
  int timeout_ms_;
  brpc::Channel channel_;
  v1::CycleStore_Stub cycle_stub_;
  control::RaftControl_Stub control_stub_;
  std::int64_t channel_init_ns_ = 0;
};

int Run(int argc, char** argv) {
  google::ParseCommandLineFlags(&argc, &argv, true);
  if (FLAGS_address.empty()) {
    LOG(ERROR) << "--address is required";
    return 2;
  }
  PersistentClient client(FLAGS_address, FLAGS_rpc_timeout_ms);
  if (client.Init() != 0) {
    LOG(ERROR) << "cannot initialize brpc channel";
    return 1;
  }
  if (FLAGS_single_status) return client.Status(1) ? 0 : 1;

  std::cout << "{\"ready\":true,\"pid\":" << getpid()
            << ",\"channel_init_ns\":" << client.channel_init_ns() << "}\n";
  std::cout.flush();
  std::string line;
  std::uint64_t sequence = 0;
  while (std::getline(std::cin, line)) {
    const std::size_t split = line.find('\t');
    if (split == std::string::npos) {
      PrintFailure(++sequence, "invalid", 0, "input must be operation<TAB>request_path");
      continue;
    }
    const std::string operation = line.substr(0, split);
    const std::string path = line.substr(split + 1);
    if (operation == "quit") {
      std::cout << "{\"done\":true,\"sequence\":" << sequence << "}\n";
      std::cout.flush();
      return 0;
    }
    ++sequence;
    if (operation == "status") {
      client.Status(sequence);
    } else if (operation == "lookup") {
      client.Lookup(sequence, path);
    } else if (operation == "commit") {
      client.Commit(sequence, path);
    } else {
      PrintFailure(sequence, operation, 0, "unknown operation " + operation);
    }
  }
  return 0;
}

}  // namespace
}  // namespace dfkv::cyclestore

int main(int argc, char** argv) {
  butil::AtExitManager exit_manager;
  return dfkv::cyclestore::Run(argc, argv);
}
