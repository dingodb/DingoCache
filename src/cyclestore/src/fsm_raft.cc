#include "cyclestore/fsm_raft.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <system_error>
#include <utility>

#include <brpc/closure_guard.h>
#include <brpc/server.h>
#include <braft/storage.h>
#include <braft/util.h>
#include <butil/logging.h>
#include <unistd.h>

#include "cyclestore/cycle_service.h"
#include "raft_control.pb.h"

namespace dfkv::cyclestore {
namespace {

namespace fs = std::filesystem;
namespace control = dfkv::cyclestore::raft::test;

constexpr std::uint8_t kBusinessLogVersion = 1;
enum class BusinessOperation : std::uint8_t {
  kLookup = 1,
  kCommit = 2,
  kGc = 3,
};

void Append64(std::string* output, std::uint64_t value) {
  for (int shift = 56; shift >= 0; shift -= 8) {
    output->push_back(static_cast<char>((value >> shift) & 0xff));
  }
}

bool Read64(const std::string& input, std::size_t offset, std::uint64_t* value) {
  if (offset + 8 > input.size()) return false;
  *value = 0;
  for (std::size_t i = 0; i < 8; ++i) {
    *value = (*value << 8) | static_cast<std::uint8_t>(input[offset + i]);
  }
  return true;
}

std::string Frame(BusinessOperation operation, std::int64_t now_ms,
                  const google::protobuf::MessageLite& message,
                  bool flag = false) {
  std::string output;
  output.push_back(static_cast<char>(kBusinessLogVersion));
  output.push_back(static_cast<char>(operation));
  output.push_back(flag ? '\1' : '\0');
  Append64(&output, static_cast<std::uint64_t>(now_ms));
  std::string serialized;
  if (!message.SerializeToString(&serialized)) return {};
  output += serialized;
  return output;
}

struct BusinessFrame {
  BusinessOperation operation = BusinessOperation::kLookup;
  bool flag = false;
  std::int64_t now_ms = 0;
  std::string message;
};

bool Unframe(const butil::IOBuf& input, BusinessFrame* frame) {
  const std::string bytes = input.to_string();
  std::uint64_t now_ms = 0;
  if (bytes.size() < 11 || static_cast<std::uint8_t>(bytes[0]) != kBusinessLogVersion ||
      !Read64(bytes, 3, &now_ms)) {
    return false;
  }
  const auto operation = static_cast<std::uint8_t>(bytes[1]);
  if (operation < static_cast<std::uint8_t>(BusinessOperation::kLookup) ||
      operation > static_cast<std::uint8_t>(BusinessOperation::kGc)) {
    return false;
  }
  frame->operation = static_cast<BusinessOperation>(operation);
  frame->flag = bytes[2] != 0;
  frame->now_ms = static_cast<std::int64_t>(now_ms);
  frame->message.assign(bytes.begin() + 11, bytes.end());
  return true;
}

bool WriteFile(const fs::path& path, const std::uint8_t* data, std::size_t size) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output.write(reinterpret_cast<const char*>(data), size);
  return output.good();
}

bool ReadFile(const fs::path& path, Bytes* bytes) {
  std::ifstream input(path, std::ios::binary);
  if (!input) return false;
  bytes->assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
  return input.good() || input.eof();
}

std::string BytesHex(const Bytes& bytes) {
  std::ostringstream output;
  output << std::hex << std::setfill('0');
  for (std::uint8_t value : bytes) {
    output << std::setw(2) << static_cast<unsigned>(value);
  }
  return output.str();
}

bool ParseDigest(const std::string& input, Digest* digest) {
  if (input.size() != digest->size() * 2) return false;
  auto nibble = [](char value) -> int {
    if (value >= '0' && value <= '9') return value - '0';
    if (value >= 'a' && value <= 'f') return value - 'a' + 10;
    if (value >= 'A' && value <= 'F') return value - 'A' + 10;
    return -1;
  };
  for (std::size_t i = 0; i < digest->size(); ++i) {
    const int high = nibble(input[i * 2]);
    const int low = nibble(input[i * 2 + 1]);
    if (high < 0 || low < 0) return false;
    (*digest)[i] = static_cast<std::uint8_t>((high << 4) | low);
  }
  return true;
}

void Complete(braft::Closure* raw, braft::Iterator& iter,
              const google::protobuf::MessageLite& response) {
  auto* completion = dynamic_cast<RaftClosure*>(raw);
  if (completion == nullptr) return;
  std::string encoded;
  if (!response.SerializeToString(&encoded)) return;
  butil::IOBuf buffer;
  buffer.append(encoded);
  completion->complete_applied(iter.index(), iter.term(), buffer);
}

void CompleteText(braft::Closure* raw, braft::Iterator& iter,
                  const std::string& response) {
  auto* completion = dynamic_cast<RaftClosure*>(raw);
  if (completion == nullptr) return;
  butil::IOBuf buffer;
  buffer.append(response);
  completion->complete_applied(iter.index(), iter.term(), buffer);
}

class TestAuthoritativeClock {
 public:
  TestAuthoritativeClock(bool enabled, std::int64_t initial)
      : enabled_(enabled), fixed_ms_(initial) {}

  std::int64_t Now() const {
    if (enabled_) return fixed_ms_.load(std::memory_order_acquire);
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
  }

  bool Set(std::int64_t value) {
    if (!enabled_ || value < 0) return false;
    fixed_ms_.store(value, std::memory_order_release);
    return true;
  }

 private:
  bool enabled_;
  std::atomic<std::int64_t> fixed_ms_;
};

void FillNodeStatus(const RaftNode& node, control::ControlResponse* response) {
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

void Fail(control::ControlResponse* response, int error, const std::string& detail) {
  response->set_ok(false);
  response->set_outcome("UNAVAILABLE");
  response->set_error_code(error);
  response->set_error_text("UNAVAILABLE: " + detail);
}

class CycleAdminService final : public control::RaftControl {
 public:
  CycleAdminService(RaftNode* node, CycleRaftFsm* fsm,
                    std::shared_ptr<TestAuthoritativeClock> clock)
      : node_(node), fsm_(fsm), clock_(std::move(clock)) {}

  void Control(google::protobuf::RpcController*,
               const control::ControlRequest* request,
               control::ControlResponse* response,
               google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    FillNodeStatus(*node_, response);
    const std::string& operation = request->operation();
    if (operation == "status") {
      response->set_ok(true);
      response->set_outcome("OK");
      return;
    }
    if (operation == "debug") {
      response->set_ok(true);
      response->set_outcome("OK");
      response->set_debug_state(fsm_->DebugForTest(
          FamilyFromProto(request->family()), request->payload()));
      return;
    }
    if (operation == "clock") {
      if (!clock_->Set(static_cast<std::int64_t>(request->now_ms()))) {
        Fail(response, EINVAL, "test clock is disabled or timestamp invalid");
        return;
      }
      response->set_ok(true);
      response->set_outcome("OK");
      response->set_debug_state("{\"now_ms\":" +
                                std::to_string(request->now_ms()) + "}");
      return;
    }
#if DFKV_CYCLESTORE_STORE_FAULT_API
    if (operation == "fault") {
      StoreFault fault;
      if (request->payload() == "write") {
        fault = StoreFault::kWrite;
      } else if (request->payload() == "read_meta") {
        fault = StoreFault::kReadMetaAfterWrite;
      } else if (request->payload() == "derive_link") {
        fault = StoreFault::kDeriveLink;
      } else if (request->payload() == "derive_prune") {
        fault = StoreFault::kDerivePrune;
      } else {
        Fail(response, EINVAL, "unknown Store fault");
        return;
      }
      fsm_->InjectFailureForTest(fault);
      response->set_ok(true);
      response->set_outcome("OK");
      response->set_debug_state("{\"fault_armed\":\"" + request->payload() + "\"}");
      return;
    }
#endif
    if (node_->leader_term() < 0) {
      Fail(response, EPERM, "node is not leader");
      return;
    }
    const braft::NodeStatus status = node_->get_status();
    RaftResult result;
    int rc = 0;
    if (operation == "gc") {
      const std::int64_t now_ms = request->now_ms() == 0
          ? clock_->Now() : static_cast<std::int64_t>(request->now_ms());
      const std::string payload = CycleRaftFsm::EncodeGc(
          request->family(), request->drop_fence(), now_ms);
      rc = node_->apply(payload, status.term, 10000, &result);
    } else if (operation == "snapshot") {
      rc = node_->save(10000, &result);
    } else {
      Fail(response, EINVAL, "unknown business admin operation");
      return;
    }
    if (rc != 0) {
      Fail(response, rc, result.status.error_cstr());
      return;
    }
    response->set_response_payload(result.response.to_string());
    if (operation == "gc") {
      const std::string& reply = result.response.to_string();
      const bool ok = reply.compare(0, 6, "GC:21:") == 0 ||
                      reply.compare(0, 6, "GC:22:") == 0 ||
                      reply.compare(0, 6, "GC:23:") == 0;
      if (!ok) {
        Fail(response, EIO, reply);
        return;
      }
      response->set_debug_state("{\"replicated_gc\":\"" + reply + "\"}");
    } else {
      response->set_debug_state(fsm_->DebugForTest(
          FamilyFromProto(request->family()), request->payload()));
    }
    response->set_ok(true);
    response->set_outcome("OK");
  }

 private:
  RaftNode* node_;
  CycleRaftFsm* fsm_;
  std::shared_ptr<TestAuthoritativeClock> clock_;
};

}  // namespace

CycleRaftFsm::CycleRaftFsm(FsmConfig config) : config_(std::move(config)) {}

CycleRaftFsm::~CycleRaftFsm() {
  std::lock_guard<std::mutex> lock(mutex_);
  core_.reset();
  store_ = nullptr;
}

StoreStatus CycleRaftFsm::OpenCore(const std::string& db_path, bool initialize_new) {
  OpenStoreOptions options;
  options.path = db_path;
  options.initialize_new = initialize_new;
  options.sync_writes = true;
  std::unique_ptr<Store> store;
  StoreStatus status = Store::Open(options, &store);
  if (!status.ok()) return status;
  Store* raw_store = store.get();
  std::unique_ptr<CycleStateMachine> core;
  status = CycleStateMachine::Open(std::move(store), config_, &core);
  if (!status.ok()) return status;
  core_ = std::move(core);
  store_ = raw_store;
  db_path_ = db_path;
  return {};
}

StoreStatus CycleRaftFsm::Open(const std::string& db_path) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (core_ != nullptr) return StoreStatus{StoreError::kInvalidArgument, "already open"};
  return OpenCore(db_path, true);
}

void CycleRaftFsm::SetNodeStatusProvider(
    std::function<braft::NodeStatus()> provider) {
  std::lock_guard<std::mutex> lock(mutex_);
  node_status_provider_ = std::move(provider);
}

std::string CycleRaftFsm::EncodeLookup(const v1::LookupRequest& request,
                                        std::int64_t issued_at_ms) {
  return Frame(BusinessOperation::kLookup, issued_at_ms, request);
}

std::string CycleRaftFsm::EncodeCommit(const v1::CommitRequest& request,
                                        std::int64_t accepted_at_ms) {
  return Frame(BusinessOperation::kCommit, accepted_at_ms, request);
}

std::string CycleRaftFsm::EncodeGc(const v1::FamilyKey& family, bool drop_fence,
                                    std::int64_t now_ms) {
  return Frame(BusinessOperation::kGc, now_ms, family, drop_fence);
}

StoreStatus CycleRaftFsm::PersistCommandBoundary(std::uint64_t index,
                                                  std::uint64_t term) {
  ShardMeta meta;
  StoreStatus status = store_->ReadMeta(&meta);
  if (!status.ok()) return status;
  if (meta.last_applied_index == index && meta.last_applied_term == term) {
    return {};
  }
  if (meta.last_applied_index + 1 != index) {
    return StoreStatus{StoreError::kApplyIndexConflict,
                       "replicated command is not the next durable boundary"};
  }
  JournalEntry boundary;
  boundary.apply_index = index;
  boundary.term = term;
  boundary.command_ordinal = 1;
  return store_->ApplyLocalBatch(boundary);
}

bool CycleRaftFsm::HasOperation(const FamilyKey& family,
                                const std::string& operation_id) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return core_->LookupForTest(family, operation_id).has_token;
}

std::string CycleRaftFsm::DebugForTest(const FamilyKey& family,
                                        const std::string& operation_id) const {
  std::lock_guard<std::mutex> lock(mutex_);
  ShardMeta meta;
  const StoreStatus meta_status = store_->ReadMeta(&meta);
  const LookupResult lookup = core_->LookupForTest(family, operation_id);
  bool receipt_found = false;
  const CommitReceiptRecord receipt = core_->ReceiptForTest(
      family, operation_id, &receipt_found);
  Bytes fence_bytes;
  FamilyFence fence;
  std::string fence_error;
  const bool fence_found =
      store_->ReadRecord(RecordKind::kFamilyFence,
                         EncodeFamilyFenceKey(family), &fence_bytes).ok() &&
      DecodeFamilyFence(fence_bytes, &fence, &fence_error);
  Digest canonical_digest{};
  const StoreStatus canonical_status =
      store_->CanonicalStateDigest(&canonical_digest);
  std::ostringstream out;
  out << "{\"meta\":{\"last_applied_index\":" << meta.last_applied_index
      << ",\"last_applied_term\":" << meta.last_applied_term
      << ",\"data_epoch\":" << meta.data_epoch
      << ",\"last_accepted_wall_time_ms\":" << meta.last_accepted_wall_time_ms
      << "},\"invariants\":" <<
      (meta_status.ok() && core_->ValidateInvariantsForTest() ? "true" : "false")
      << ",\"snapshot_saves\":" << snapshot_saves_
      << ",\"snapshot_loads\":" << snapshot_loads_
      << ",\"last_snapshot_index\":" << last_snapshot_index_
      << ",\"canonical_state_digest\":\"" << HexDigest(canonical_digest)
      << "\",\"canonical_state_ok\":" << (canonical_status.ok() ? "true" : "false")
      << ",\"fence\":{";
  if (fence_found) {
    out << "\"found\":true"
        << ",\"data_epoch\":" << fence.data_epoch
        << ",\"family_incarnation\":" << fence.family_incarnation
        << ",\"current_root_generation\":" << fence.current_root_generation
        << ",\"highest_generation\":" << fence.highest_generation
        << ",\"current_root_locked_ttl\":" <<
            static_cast<unsigned>(fence.current_root_locked_ttl)
        << ",\"current_root_locked_ttl_ms\":" << fence.current_root_locked_ttl_ms
        << ",\"root_expire_at_highwater_ms\":" << fence.root_expire_at_highwater_ms
        << ",\"last_commit_seq\":" << fence.last_commit_seq
        << ",\"last_accepted_wall_time_ms\":" << fence.last_accepted_wall_time_ms
        << ",\"max_issued_commit_not_after_ms\":" << fence.max_issued_commit_not_after_ms
        << ",\"token_barrier_highwater_ms\":" << fence.token_barrier_highwater_ms
        << ",\"receipt_barrier_highwater_ms\":" << fence.receipt_barrier_highwater_ms
        << ",\"lease_barrier_highwater_ms\":" << fence.lease_barrier_highwater_ms
        << ",\"prune_barrier_highwater_ms\":" << fence.prune_barrier_highwater_ms;
  } else {
    out << "\"found\":false";
  }
  out << "},\"token\":{";
  if (lookup.has_token) {
    out << "\"found\":true"
        << ",\"canonical_hex\":\"" << BytesHex(EncodeLookupToken(lookup.token)) << "\""
        << ",\"family_incarnation\":" << lookup.token.family_incarnation
        << ",\"data_epoch\":" << lookup.token.data_epoch
        << ",\"read_root_generation\":" << lookup.token.read_root_generation
        << ",\"read_root_expire_at_ms\":" << lookup.token.read_root_expire_at_ms
        << ",\"read_apply_index\":" << lookup.token.read_apply_index
        << ",\"issued_at_ms\":" << lookup.token.issued_at_ms
        << ",\"prefill_not_after_ms\":" << lookup.token.prefill_not_after_ms
        << ",\"commit_not_after_ms\":" << lookup.token.commit_not_after_ms
        << ",\"alive_depth\":" << lookup.token.alive_depth
        << ",\"intent\":" << static_cast<unsigned>(lookup.token.intent);
  } else {
    out << "\"found\":false";
  }
  out << "},\"receipt\":{";
  if (receipt_found) {
    out << "\"found\":true"
        << ",\"outcome\":" << receipt.outcome
        << ",\"logical_commit_applied\":" << (receipt.logical_commit_applied ? "true" : "false")
        << ",\"root_generation\":" << receipt.root_generation
        << ",\"accepted_at_ms\":" << receipt.accepted_at_ms
        << ",\"apply_index\":" << receipt.apply_index
        << ",\"lease_expire_at_ms\":" << receipt.lease_expire_at_ms
        << ",\"new_node_count\":" << receipt.new_node_count
        << ",\"receipt_digest\":\"" << HexDigest(receipt.receipt_digest) << "\"";
  } else {
    out << "\"found\":false";
  }
  out << "}}";
  return out.str();
}

std::int64_t CycleRaftFsm::SnapshotLoadsForTest() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return snapshot_loads_;
}

#if DFKV_CYCLESTORE_STORE_FAULT_API
void CycleRaftFsm::InjectFailureForTest(StoreFault fault) {
  std::lock_guard<std::mutex> lock(mutex_);
  store_->InjectFailureForTest(fault);
}
#endif

void CycleRaftFsm::on_apply(braft::Iterator& iter) {
  std::lock_guard<std::mutex> lock(mutex_);
  for (; iter.valid(); iter.next()) {
    braft::AsyncClosureGuard guard(iter.done());
    RaftCommandType command_type;
    butil::IOBuf payload;
    BusinessFrame frame;
    if (!decode_raft_command(iter.data(), &command_type, &payload) ||
        !Unframe(payload, &frame)) {
      butil::Status status(EINVAL, "invalid business raft command");
      iter.set_error_and_rollback(1, &status);
      return;
    }
    ShardMeta persisted;
    const StoreStatus persisted_status = store_->ReadMeta(&persisted);
    if (!persisted_status.ok()) {
      butil::Status status(EIO, "read business applied identity: %s",
                            persisted_status.detail.c_str());
      iter.set_error_and_rollback(1, &status);
      return;
    }
    const std::uint64_t raft_index = static_cast<std::uint64_t>(iter.index());
    const std::uint64_t raft_term = static_cast<std::uint64_t>(iter.term());
    if (raft_index <= persisted.last_applied_index) {
      if (raft_index == persisted.last_applied_index &&
          raft_term != persisted.last_applied_term) {
        butil::Status status(EIO, "business apply identity mismatch");
        iter.set_error_and_rollback(1, &status);
        return;
      }
      LOG(INFO) << "CYCLE_BUSINESS_IDEMPOTENT_SKIP index=" << iter.index()
                << " persisted=" << persisted.last_applied_index;
      continue;
    }
    // braft configuration/no-op entries never reach StateMachine::on_apply.
    // Advance only non-business metadata across those physical-log gaps so S2's
    // contiguous ApplyLocalBatch contract remains intact. The current DATA
    // entry below is always advanced by the real CycleStateMachine with its
    // exact braft index/term. No token, lease, receipt or graph record is added.
    for (std::uint64_t next = persisted.last_applied_index + 1;
         next < raft_index; ++next) {
      JournalEntry gap;
      gap.apply_index = next;
      gap.term = next == 1 ? 1 : raft_term;
      gap.command_ordinal = 1;  // Does not advance an established highwater.
      const StoreStatus status = store_->ApplyLocalBatch(gap);
      if (!status.ok()) {
        butil::Status raft_status(EIO, "advance non-data raft metadata: %s",
                                  status.detail.c_str());
        iter.set_error_and_rollback(1, &raft_status);
        return;
      }
      LOG(INFO) << "CYCLE_BUSINESS_NON_DATA_INDEX index=" << next;
    }

    if (frame.operation == BusinessOperation::kLookup) {
      v1::LookupRequest request;
      if (!request.ParseFromString(frame.message)) {
        butil::Status status(EINVAL, "invalid LookupRequest in raft log");
        iter.set_error_and_rollback(1, &status);
        return;
      }
      if (command_type != RaftCommandType::kReadBarrier &&
          command_type != RaftCommandType::kApply) {
        continue;
      }
      LookupCommand command = LookupCommandFromProto(
          request, iter.index(), iter.term(), frame.now_ms);
      const LookupResult result = command_type == RaftCommandType::kReadBarrier
          ? core_->ReadLookup(command) : core_->IssueLookup(command);
      if (result.result == FsmResult::kUnavailable) {
        butil::Status status(EIO, "lookup storage failure: %s",
                              core_->LastErrorForTest().c_str());
        iter.set_error_and_rollback(1, &status);
        return;
      }
      const StoreStatus boundary = PersistCommandBoundary(raft_index, raft_term);
      if (!boundary.ok()) {
        butil::Status status(EIO, "lookup command boundary failure: %s",
                              boundary.detail.c_str());
        iter.set_error_and_rollback(1, &status);
        return;
      }
      const v1::LookupResponse response = LookupResponseFromFsm(
          result, command.requested_ttl);
      Complete(iter.done(), iter, response);
      LOG(INFO) << "CYCLE_BUSINESS_LOOKUP mode="
                << (command_type == RaftCommandType::kReadBarrier
                        ? "READ_BARRIER" : "FIRST_APPLY")
                << " index=" << iter.index()
                << " result=" << FsmResultName(result.result)
                << " issued_at_ms=" << result.token.issued_at_ms
                << " detail=" << result.detail
                << " no_replication=false";
    } else if (frame.operation == BusinessOperation::kCommit) {
      v1::CommitRequest request;
      if (command_type != RaftCommandType::kApply ||
          !request.ParseFromString(frame.message)) {
        butil::Status status(EINVAL, "invalid CommitRequest raft command");
        iter.set_error_and_rollback(1, &status);
        return;
      }
      const CommitResult result = core_->ApplyCommit(CommitCommandFromProto(
          request, iter.index(), iter.term(), frame.now_ms));
      if (result.result == FsmResult::kUnavailable) {
        butil::Status status(EIO, "commit storage failure: %s",
                              core_->LastErrorForTest().c_str());
        iter.set_error_and_rollback(1, &status);
        return;
      }
      LookupToken token;
      std::string decode_error;
      const std::string& canonical = request.token().canonical_payload();
      const Bytes token_bytes(canonical.begin(), canonical.end());
      bool has_final_receipt = false;
      if (DecodeLookupToken(token_bytes, &token, &decode_error)) {
        (void)core_->ReceiptForTest(token.family, token.operation_id,
                                    &has_final_receipt);
      }
      const StoreStatus boundary = PersistCommandBoundary(raft_index, raft_term);
      if (!boundary.ok()) {
        butil::Status status(EIO, "commit command boundary failure: %s",
                              boundary.detail.c_str());
        iter.set_error_and_rollback(1, &status);
        return;
      }
      const v1::CommitResponse response = CommitResponseFromFsm(
          result, has_final_receipt);
      Complete(iter.done(), iter, response);
      LOG(INFO) << "CYCLE_BUSINESS_COMMIT index=" << iter.index()
                << " result=" << FsmResultName(result.result)
                << " apply_index=" << result.receipt.apply_index
                << " logical_applied=" << result.receipt.logical_commit_applied
                << " replayed=" << result.receipt_replayed
                << " no_replication=false";
    } else {
      v1::FamilyKey family;
      if (command_type != RaftCommandType::kApply ||
          !family.ParseFromString(frame.message)) {
        butil::Status status(EINVAL, "invalid GC raft command");
        iter.set_error_and_rollback(1, &status);
        return;
      }
      GcCommand command;
      command.family = FamilyFromProto(family);
      command.drop_fence = frame.flag;
      command.apply_index = iter.index();
      command.term = iter.term();
      command.now_ms = frame.now_ms;
      const FsmResult result = core_->Collect(command);
      if (result == FsmResult::kUnavailable) {
        butil::Status status(EIO, "GC storage failure: %s",
                              core_->LastErrorForTest().c_str());
        iter.set_error_and_rollback(1, &status);
        return;
      }
      const StoreStatus boundary = PersistCommandBoundary(raft_index, raft_term);
      if (!boundary.ok()) {
        butil::Status status(EIO, "GC command boundary failure: %s",
                              boundary.detail.c_str());
        iter.set_error_and_rollback(1, &status);
        return;
      }
      const std::string response = "GC:" + std::to_string(
          static_cast<std::uint32_t>(result)) + ":" + FsmResultName(result);
      CompleteText(iter.done(), iter, response);
      LOG(INFO) << "CYCLE_BUSINESS_GC index=" << iter.index()
                << " result=" << response
                << " drop_fence=" << frame.flag;
    }
  }
}

void CycleRaftFsm::on_snapshot_save(braft::SnapshotWriter* writer,
                                     braft::Closure* done) {
  brpc::ClosureGuard guard(done);
  std::lock_guard<std::mutex> lock(mutex_);
  if (!node_status_provider_) {
    done->status().set_error(EIO, "braft applied identity is unavailable");
    return;
  }
  const braft::NodeStatus outer = node_status_provider_();
  if (outer.known_applied_index < 0) {
    done->status().set_error(EIO, "invalid braft applied identity");
    return;
  }
  const std::uint64_t outer_index =
      static_cast<std::uint64_t>(outer.known_applied_index);
  ShardMeta before;
  StoreStatus before_status = store_->ReadMeta(&before);
  if (!before_status.ok() || before.last_applied_index > outer_index) {
    done->status().set_error(EIO, "business checkpoint is ahead of braft or unreadable: %s",
                             before_status.detail.c_str());
    return;
  }
  // An unchanged durable index already has the exact term from its DATA apply
  // or snapshot load. Otherwise braft's applied index proves a non-DATA suffix;
  // the ordered leader/follower callback term binds its final no-op without
  // sampling a newer election that cannot execute during this FSM callback.
  if (before.last_applied_index < outer_index && latest_raft_term_ < 0) {
    done->status().set_error(EIO, "non-DATA suffix has no known leadership term");
    return;
  }
  const std::uint64_t outer_term = before.last_applied_index == outer_index
      ? before.last_applied_term : static_cast<std::uint64_t>(latest_raft_term_);
  // braft has committed and skipped non-DATA entries through this exact
  // identity. Close only the now-proven non-DATA suffix; add no business state.
  while (before.last_applied_index < outer_index) {
    JournalEntry gap;
    gap.apply_index = before.last_applied_index + 1;
    gap.term = gap.apply_index == outer_index ? outer_term :
               (gap.apply_index == 1 ? 1 : before.last_applied_term);
    gap.command_ordinal = 1;
    before_status = store_->ApplyLocalBatch(gap);
    if (!before_status.ok()) break;
    ++before.last_applied_index;
    before.last_applied_term = gap.term;
  }
  if (!before_status.ok() || before.last_applied_index != outer_index ||
      before.last_applied_term != outer_term) {
    done->status().set_error(EIO,
        "cannot bind checkpoint to braft applied index/term: %s",
        before_status.detail.c_str());
    return;
  }
  CheckpointInfo info;
  const std::string db_destination = writer->get_path() + "/db";
  const StoreStatus status = store_->CreateCheckpoint(db_destination, &info);
  if (!status.ok()) {
    done->status().set_error(EIO, "business checkpoint failed: %s",
                             status.detail.c_str());
    return;
  }
  if (info.descriptor.last_included_index != outer_index ||
      info.descriptor.last_included_term != outer_term) {
    done->status().set_error(EIO, "braft/business snapshot identity mismatch");
    return;
  }
  for (const CheckpointManifestEntry& entry : info.manifest) {
    if (writer->add_file("db/" + entry.path) != 0) {
      done->status().set_error(EIO, "add business checkpoint file %s",
                               entry.path.c_str());
      return;
    }
    LOG(INFO) << "CYCLE_BUSINESS_SNAPSHOT_FILE path=db/" << entry.path
              << " size=" << entry.size_bytes
              << " sha256=" << HexDigest(entry.sha256);
  }
  const Bytes descriptor = EncodeCheckpoint(info.descriptor);
  const fs::path root(writer->get_path());
  const std::string canonical_digest = HexDigest(info.canonical_state_digest);
  if (descriptor.empty() ||
      !WriteFile(root / "business_checkpoint.bin", descriptor.data(), descriptor.size()) ||
      !WriteFile(root / "canonical_digest.txt",
                 reinterpret_cast<const std::uint8_t*>(canonical_digest.data()),
                 canonical_digest.size()) ||
      writer->add_file("business_checkpoint.bin") != 0 ||
      writer->add_file("canonical_digest.txt") != 0) {
    done->status().set_error(EIO, "register business checkpoint descriptors");
    return;
  }
  ++snapshot_saves_;
  last_snapshot_index_ = info.descriptor.last_included_index;
  LOG(INFO) << "CYCLE_BUSINESS_SNAPSHOT_SAVE index=" << last_snapshot_index_
            << " term=" << info.descriptor.last_included_term
            << " column_families=meta,family,node,lease,operation,expiry,default"
            << " files=" << (info.manifest.size() + 2)
            << " canonical_digest=" << canonical_digest;
}

int CycleRaftFsm::on_snapshot_load(braft::SnapshotReader* reader) {
  std::lock_guard<std::mutex> lock(mutex_);
  braft::SnapshotMeta outer_meta;
  if (reader->load_meta(&outer_meta) != 0) {
    LOG(ERROR) << "CYCLE_BUSINESS_SNAPSHOT_OUTER_META_INVALID";
    return -1;
  }
  std::vector<std::string> files;
  reader->list_files(&files);
  const auto has = [&files](const std::string& name) {
    return std::find(files.begin(), files.end(), name) != files.end();
  };
  if (!has("business_checkpoint.bin") || !has("canonical_digest.txt") ||
      !has("db/CURRENT")) {
    LOG(ERROR) << "CYCLE_BUSINESS_SNAPSHOT_MISSING_FILES";
    return -1;
  }
  const fs::path root(reader->get_path());
  Bytes descriptor_bytes;
  Bytes canonical_bytes;
  CheckpointInfo expected;
  std::string error;
  if (!ReadFile(root / "business_checkpoint.bin", &descriptor_bytes) ||
      !ReadFile(root / "canonical_digest.txt", &canonical_bytes) ||
      !DecodeCheckpoint(descriptor_bytes, &expected.descriptor, &error) ||
      !ParseDigest(std::string(canonical_bytes.begin(), canonical_bytes.end()),
                   &expected.canonical_state_digest)) {
    LOG(ERROR) << "CYCLE_BUSINESS_SNAPSHOT_DESCRIPTOR_INVALID error=" << error;
    return -1;
  }
  if (expected.descriptor.last_included_index !=
          static_cast<std::uint64_t>(outer_meta.last_included_index()) ||
      expected.descriptor.last_included_term !=
          static_cast<std::uint64_t>(outer_meta.last_included_term())) {
    LOG(ERROR) << "CYCLE_BUSINESS_SNAPSHOT_IDENTITY_MISMATCH braft_index="
               << outer_meta.last_included_index()
               << " braft_term=" << outer_meta.last_included_term()
               << " business_index=" << expected.descriptor.last_included_index
               << " business_term=" << expected.descriptor.last_included_term;
    return -1;
  }
  expected.manifest = expected.descriptor.manifest;
  StoreStatus status = Store::InspectCheckpointManifest(
      (root / "db").string(), &expected.manifest, &expected.manifest_digest);
  if (!status.ok()) {
    LOG(ERROR) << "CYCLE_BUSINESS_SNAPSHOT_MANIFEST_INVALID detail=" << status.detail;
    return -1;
  }
  // Inspect gives the received file list; descriptor entries independently pin
  // the expected paths/sizes/hashes for VerifyCheckpoint.
  expected.manifest = expected.descriptor.manifest;
  status = Store::VerifyCheckpoint((root / "db").string(), expected);
  if (!status.ok()) {
    LOG(ERROR) << "CYCLE_BUSINESS_SNAPSHOT_VERIFY_FAILED detail=" << status.detail;
    return -1;
  }
  core_.reset();
  store_ = nullptr;
  std::error_code filesystem_error;
  if (fs::exists(db_path_, filesystem_error)) {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::string backup = db_path_ + ".pre_business_snapshot." +
                               std::to_string(nonce);
    fs::rename(db_path_, backup, filesystem_error);
    if (filesystem_error) {
      LOG(ERROR) << "CYCLE_BUSINESS_SNAPSHOT_BACKUP_FAILED error="
                 << filesystem_error.message();
      return -1;
    }
    LOG(INFO) << "CYCLE_BUSINESS_SNAPSHOT_BACKUP path=" << backup;
  }
  fs::create_directories(db_path_, filesystem_error);
  fs::copy(root / "db", fs::path(db_path_),
           fs::copy_options::recursive | fs::copy_options::overwrite_existing,
           filesystem_error);
  if (filesystem_error) {
    LOG(ERROR) << "CYCLE_BUSINESS_SNAPSHOT_COPY_FAILED error="
               << filesystem_error.message();
    return -1;
  }
  status = OpenCore(db_path_, false);
  if (!status.ok()) {
    LOG(ERROR) << "CYCLE_BUSINESS_SNAPSHOT_OPEN_FAILED detail=" << status.detail;
    return -1;
  }
  const ShardMeta restored = core_->MetaForTest();
  if (restored.last_applied_index != expected.descriptor.last_included_index ||
      restored.last_applied_term != expected.descriptor.last_included_term ||
      !core_->ValidateInvariantsForTest()) {
    LOG(ERROR) << "CYCLE_BUSINESS_SNAPSHOT_APPLY_IDENTITY_FAILED";
    return -1;
  }
  ++snapshot_loads_;
  last_snapshot_index_ = expected.descriptor.last_included_index;
  LOG(INFO) << "CYCLE_BUSINESS_SNAPSHOT_LOAD index=" << last_snapshot_index_
            << " term=" << expected.descriptor.last_included_term
            << " data_epoch=" << restored.data_epoch
            << " loads=" << snapshot_loads_;
  return 0;
}

void CycleRaftFsm::on_leader_start(std::int64_t term) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (term >= 0) latest_raft_term_ = term;
  }
  LOG(INFO) << "CYCLE_BUSINESS_LEADER_START term=" << term;
}

void CycleRaftFsm::on_leader_stop(const butil::Status& status) {
  LOG(INFO) << "CYCLE_BUSINESS_LEADER_STOP status=" << status;
}

void CycleRaftFsm::on_start_following(const braft::LeaderChangeContext& ctx) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (ctx.term() >= 0) latest_raft_term_ = ctx.term();
}

void CycleRaftFsm::on_configuration_committed(const braft::Configuration&,
                                               std::int64_t) {}

void CycleRaftFsm::on_error(const braft::Error& error) {
  LOG(ERROR) << "CYCLE_BUSINESS_RAFT_ERROR " << error;
}

void CycleRaftFsm::on_shutdown() {
  LOG(INFO) << "CYCLE_BUSINESS_FSM_SHUTDOWN";
}

int RunCycleRaftServer(const CycleRaftServerOptions& options, int port) {
  CycleRaftFsm fsm(options.fsm_config);
  const StoreStatus open = fsm.Open(options.data_path + "/business_rocksdb");
  if (!open.ok()) {
    LOG(ERROR) << "business store open failed: " << open.detail;
    return 1;
  }
  auto clock = std::make_shared<TestAuthoritativeClock>(
      options.enable_test_clock, options.initial_test_now_ms);
  RaftNode node;
  CycleServiceImpl cycle_service(&node, &fsm, [clock] { return clock->Now(); });
  CycleAdminService admin_service(&node, &fsm, clock);
  brpc::Server server;
  if (server.AddService(&cycle_service, brpc::SERVER_DOESNT_OWN_SERVICE) != 0 ||
      server.AddService(&admin_service, brpc::SERVER_DOESNT_OWN_SERVICE) != 0 ||
      braft::add_service(&server, port) != 0) {
    LOG(ERROR) << "failed to register business/control/raft services";
    return 1;
  }
  if (server.Start(port, nullptr) != 0) {
    LOG(ERROR) << "failed to start business brpc server";
    return 1;
  }
  RaftNodeOptions raft_options;
  raft_options.group_id = options.group_id;
  raft_options.peer_id = options.peer_id;
  raft_options.initial_conf = options.initial_conf;
  raft_options.data_path = options.data_path;
  raft_options.fsm = &fsm;
  raft_options.election_timeout_ms = options.election_timeout_ms;
  raft_options.catchup_timeout_ms = options.catchup_timeout_ms;
  raft_options.snapshot_interval_s = 0;
  fsm.SetNodeStatusProvider([&node] { return node.get_status(); });
  if (node.init(raft_options) != 0) {
    server.Stop(0);
    server.Join();
    return 1;
  }
  LOG(INFO) << "CYCLE_BUSINESS_CONTROLLER_READY peer=" << options.peer_id
            << " pid=" << getpid() << " data_path=" << options.data_path
            << " test_clock=" << options.enable_test_clock;
  while (!brpc::IsAskedToQuit()) usleep(100000);
  node.shutdown();
  server.Stop(0);
  node.join();
  server.Join();
  return 0;
}

}  // namespace dfkv::cyclestore
