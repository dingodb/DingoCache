#include "cyclestore/fsm.h"

#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

namespace dfkv::cyclestore {
namespace {
namespace fs = std::filesystem;

struct Workspace {
  Workspace() : path(fs::current_path() / ("dfkv-cyclestore-s2-fsm-diff-" + std::to_string(getpid()))) {
    if (!fs::create_directories(path)) throw std::runtime_error("cannot create FSM diff workspace");
  }
  ~Workspace() { std::error_code error; fs::remove_all(path, error); }
  fs::path path;
};

std::string Quote(const std::string& input) {
  std::string out = "\"";
  for (unsigned char c : input) {
    switch (c) {
      case '\\': out += "\\\\"; break;
      case '"': out += "\\\""; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          const char* hex = "0123456789abcdef";
          out += "\\u00";
          out.push_back(hex[c >> 4]);
          out.push_back(hex[c & 15]);
        } else out.push_back(static_cast<char>(c));
    }
  }
  return out + "\"";
}

std::string Name(const Bytes& bytes) { return std::string(bytes.begin(), bytes.end()); }
std::string PathName(const std::vector<Bytes>& path) {
  std::string out;
  for (const Bytes& page : path) {
    if (!out.empty()) out += "/";
    out += Name(page);
  }
  return out;
}
Bytes ParsePage(const std::string& value) { return Bytes(value.begin(), value.end()); }

PathEvidenceRecord ParsePath(const std::string& input, const Bytes& root) {
  if (input.empty()) throw std::runtime_error("empty path in trace");
  PathEvidenceRecord path;
  std::size_t offset = 0;
  while (offset <= input.size()) {
    const std::size_t slash = input.find('/', offset);
    const std::string label = input.substr(offset, slash == std::string::npos ? slash : slash - offset);
    if (label.empty()) throw std::runtime_error("empty path label");
    const std::uint32_t depth = static_cast<std::uint32_t>(path.pages.size());
    Bytes page = ParsePage(label);
    if (depth == 0 && page != root) throw std::runtime_error("path is outside family root");
    if (depth == 0) page = root;
    path.pages.push_back(PageEvidenceRecord{page, depth, {0x70, static_cast<std::uint8_t>(depth)}});
    if (slash == std::string::npos) break;
    offset = slash + 1;
  }
  return path;
}

std::unique_ptr<CycleStateMachine> OpenMachine(const fs::path& path, bool initialize) {
  OpenStoreOptions options;
  options.path = path.string();
  options.initialize_new = initialize;
  options.sync_writes = true;
  std::unique_ptr<Store> store;
  StoreStatus status = Store::Open(options, &store);
  if (!status.ok()) throw std::runtime_error(status.detail);
  std::unique_ptr<CycleStateMachine> machine;
  status = CycleStateMachine::Open(std::move(store), FsmConfig{}, &machine);
  if (!status.ok()) throw std::runtime_error(status.detail);
  return machine;
}

FamilyKey TestFamily() { return FamilyKey{"scope", "domain", {'r', 'o', 'o', 't'}}; }

struct Case {
  Case(const fs::path& root, std::string name, std::size_t ordinal)
      : path(root / (std::to_string(ordinal) + "-" + name)), machine(OpenMachine(path, true)) {}
  fs::path path;
  std::unique_ptr<CycleStateMachine> machine;
  std::map<std::string, LookupToken> tokens;
  std::uint64_t next_apply_index = 1;
};

void NormalizeProjection(FsmProjection* projection) {
  projection->meta.data_epoch = projection->meta.data_epoch == 0 ? 1 : projection->meta.data_epoch;
  if (projection->present) return;
  projection->fence.data_epoch = projection->meta.data_epoch;
  projection->fence.family_incarnation = 1;
  projection->fence.last_accepted_wall_time_ms = projection->meta.last_accepted_wall_time_ms;
  projection->nodes.push_back(FsmNodeProjection{{TestFamily().family_root_hash}, 0, 0});
}

std::uint64_t TtlMs(TtlClass ttl);

template <std::size_t N>
std::string HexArray(const std::array<std::uint8_t, N>& value) {
  static const char* digits = "0123456789abcdef";
  std::string out;
  out.reserve(N * 2);
  for (const std::uint8_t byte : value) {
    out.push_back(digits[byte >> 4]);
    out.push_back(digits[byte & 15]);
  }
  return out;
}

std::string ReceiptJson(const CommitReceiptRecord& receipt) {
  std::ostringstream out;
  out << "{\"outcome\":" << receipt.outcome
      << ",\"logical_commit_applied\":" << (receipt.logical_commit_applied ? "true" : "false")
      << ",\"billing\":" << (receipt.billing_eligible_for_new_cycle ? "true" : "false")
      << ",\"root_generation\":" << receipt.root_generation
      << ",\"observed_current_generation\":" << receipt.observed_current_generation
      << ",\"accepted_at_ms\":" << receipt.accepted_at_ms
      << ",\"apply_index\":" << receipt.apply_index
      << ",\"locked_ttl_ms\":" << TtlMs(receipt.locked_ttl)
      << ",\"lease_id\":" << Quote(HexArray(receipt.lease_id))
      << ",\"lease_expire_at_ms\":" << receipt.lease_expire_at_ms
      << ",\"new_node_count\":" << receipt.new_node_count
      << ",\"path_digest\":" << Quote(HexArray(receipt.path_digest))
      << ",\"receipt_digest\":" << Quote(HexArray(receipt.receipt_digest)) << "}";
  return out.str();
}

std::uint64_t TtlMs(TtlClass ttl) {
  switch (ttl) {
    case TtlClass::k5m: return 300000;
    case TtlClass::k1h: return 3600000;
    case TtlClass::kUnspecified: return 0;
  }
  return 0;
}

std::string TokenJson(const FsmOperationProjection& operation) {
  const LookupToken& token = operation.token;
  std::ostringstream out;
  out << "{\"operation_id\":" << Quote(token.operation_id)
      << ",\"has_issued_token\":" << (operation.has_issued_token ? "true" : "false")
      << ",\"token_expired\":" << (operation.record.token_expired ? "true" : "false")
      << ",\"token_apply_index\":" << operation.record.token_apply_index
      << ",\"receipt_gc_at_ms\":" << operation.record.receipt_gc_at_ms
      << ",\"final\":" << (operation.record.has_final_receipt ? "true" : "false")
      << ",\"requested_ttl_ms\":" << TtlMs(operation.record.requested_ttl)
      << ",\"read_root_generation\":" << token.read_root_generation
      << ",\"read_root_expire_at_ms\":" << token.read_root_expire_at_ms
      << ",\"read_root_locked_ttl_ms\":" << TtlMs(token.read_root_locked_ttl)
      << ",\"intent\":"
      << Quote(token.intent == LookupIntent::kCreateNextRoot ? "create_next_root" :
               token.intent == LookupIntent::kRenewOrExtend ? "renew" : "unspecified")
      << ",\"alive_depth\":" << token.alive_depth
      << ",\"issued_at_ms\":" << token.issued_at_ms
      << ",\"prefill_not_after_ms\":" << token.prefill_not_after_ms
      << ",\"commit_not_after_ms\":" << token.commit_not_after_ms
      << ",\"read_apply_index\":" << token.read_apply_index
      << ",\"has_expected_tip\":" << (token.has_expected_tip ? "true" : "false")
      << ",\"receipt\":";
  if (operation.record.has_final_receipt) out << ReceiptJson(operation.record.final_receipt);
  else out << "null";
  out << "}";
  return out.str();
}

std::string StateJson(FsmProjection projection) {
  NormalizeProjection(&projection);
  std::ostringstream out;
  out << "{\"clock_healthy\":" << (projection.clock_healthy ? "true" : "false")
      << ",\"root_generation\":" << projection.fence.current_root_generation
      << ",\"highest_generation\":" << projection.fence.highest_generation
      << ",\"root_expire_at_ms\":" << projection.fence.root_expire_at_highwater_ms
      << ",\"locked_ttl_ms\":" << projection.fence.current_root_locked_ttl_ms
      << ",\"family_incarnation\":" << projection.fence.family_incarnation
      << ",\"data_epoch\":" << projection.fence.data_epoch
      << ",\"last_accepted_at_ms\":" << projection.fence.last_accepted_wall_time_ms
      << ",\"prune_barrier_ms\":" << projection.fence.prune_barrier_highwater_ms
      << ",\"apply_index\":" << projection.meta.last_applied_index
      << ",\"nodes\":[";
  for (std::size_t i = 0; i < projection.nodes.size(); ++i) {
    if (i != 0) out << ",";
    out << Quote(PathName(projection.nodes[i].path));
  }
  out << "],\"node_births\":[";
  for (std::size_t i = 0; i < projection.nodes.size(); ++i) {
    if (i != 0) out << ",";
    out << "{\"path\":" << Quote(PathName(projection.nodes[i].path))
        << ",\"apply_index\":" << projection.nodes[i].birth_apply_index
        << ",\"command_ordinal\":" << projection.nodes[i].birth_command_ordinal << "}";
  }
  out << "],\"leases\":[";
  for (std::size_t i = 0; i < projection.leases.size(); ++i) {
    const auto& lease = projection.leases[i];
    if (i != 0) out << ",";
    out << "{\"tip\":" << Quote(lease.tip_path.empty() ? "<pruned>" : PathName(lease.tip_path))
        << ",\"root_generation\":" << lease.record.root_generation
        << ",\"locked_ttl_ms\":" << lease.record.root_locked_ttl_ms
        << ",\"expire_at_ms\":" << lease.record.expire_at_ms
        << ",\"accepted_at_ms\":" << lease.record.accepted_at_ms << "}";
  }
  out << "],\"operations\":[";
  for (std::size_t i = 0; i < projection.operations.size(); ++i) {
    if (i != 0) out << ",";
    out << TokenJson(projection.operations[i]);
  }
  out << "]}";
  return out.str();
}

std::string Reply(const std::string& result, std::int64_t alive, bool include_receipt,
                  const CommitReceiptRecord& receipt, FsmProjection projection,
                  bool receipt_replayed = false) {
  std::ostringstream out;
  out << "{\"result\":" << Quote(result) << ",\"alive_depth\":" << alive
      << ",\"receipt_replayed\":" << (receipt_replayed ? "true" : "false")
      << ",\"receipt\":";
  if (include_receipt) out << ReceiptJson(receipt);
  else out << "null";
  out << ",\"state\":" << StateJson(std::move(projection)) << "}";
  return out.str();
}

TtlClass ParseTtl(std::uint64_t ttl_ms) {
  if (ttl_ms == 300000) return TtlClass::k5m;
  if (ttl_ms == 3600000) return TtlClass::k1h;
  return TtlClass::kUnspecified;
}

int Run() {
  Workspace workspace;
  std::unique_ptr<Case> current;
  std::size_t case_ordinal = 0;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line.front() == '#') continue;
    std::istringstream input(line);
    std::string verb;
    input >> verb;
    if (verb == "CASE") {
      std::string name;
      input >> name;
      if (name.empty()) throw std::runtime_error("CASE requires a name");
      current = std::make_unique<Case>(workspace.path, name, case_ordinal++);
      std::cout << Reply("case", -2, false, {}, current->machine->ProjectionForTest(TestFamily())) << std::endl;
      continue;
    }
    if (current == nullptr) throw std::runtime_error("command before CASE");
    if (verb == "LOOKUP") {
      std::string operation, path;
      std::uint64_t ttl = 0, linear = 1, leader = 1, duplicate = 0;
      std::int64_t now = 0;
      input >> operation >> path >> ttl >> now >> linear >> leader >> duplicate;
      LookupCommand command;
      command.family = TestFamily();
      command.operation_id = operation;
      command.path = ParsePath(path, command.family.family_root_hash);
      command.requested_ttl = ParseTtl(ttl);
      command.apply_index = current->next_apply_index;
      command.term = 7;
      command.issued_at_ms = now;
      command.linearizable = linear != 0;
      command.leader_known = leader != 0;
      const bool replay = duplicate != 0 && current->tokens.count(operation) != 0;
      LookupResult result = replay ? current->machine->ReadLookup(command)
                                   : current->machine->IssueLookup(command);
      if (result.result == FsmResult::kOk && result.has_token) current->tokens[operation] = result.token;
      if (result.result == FsmResult::kOk && !replay) ++current->next_apply_index;
      const std::int64_t projected_alive = result.has_token || result.result == FsmResult::kOk
          ? result.alive_depth : -2;
      std::cout << Reply(FsmResultName(result.result), projected_alive, false, {},
                         current->machine->ProjectionForTest(command.family)) << std::endl;
      continue;
    }
    if (verb == "MUTATE") {
      std::string operation, field;
      input >> operation >> field;
      auto token = current->tokens.find(operation);
      if (token == current->tokens.end()) throw std::runtime_error("unknown mutation token_ref");
      if (field == "read_root_generation") ++token->second.read_root_generation;
      else if (field == "requested_ttl") {
        // requested_ttl is part of S0 dataclass equality and the canonical C++
        // token, so this exercises a non-path authentication mismatch directly.
        token->second.requested_ttl = token->second.requested_ttl == TtlClass::k5m
            ? TtlClass::k1h : TtlClass::k5m;
      } else throw std::runtime_error("unknown token mutation field");
      std::cout << Reply("mutated", -2, false, {},
                         current->machine->ProjectionForTest(TestFamily())) << std::endl;
      continue;
    }
    if (verb == "COMMIT") {
      std::string operation, path;
      std::uint64_t prefill = 0;
      std::int64_t accepted = 0;
      input >> operation >> path >> prefill >> accepted;
      const auto token = current->tokens.find(operation);
      if (token == current->tokens.end()) throw std::runtime_error("unknown token_ref: " + operation);
      CommitCommand command;
      command.canonical_lookup_token = EncodeLookupToken(token->second);
      command.path = ParsePath(path, TestFamily().family_root_hash);
      command.prefill_completed_at_ms = prefill;
      command.apply_index = current->next_apply_index;
      command.term = 7;
      command.accepted_at_ms = accepted;
      const CommitResult result = current->machine->ApplyCommit(command);
      if (result.result != FsmResult::kClockUnavailable) ++current->next_apply_index;
      std::cout << Reply(FsmResultName(result.result), -2, true, result.receipt,
                         current->machine->ProjectionForTest(token->second.family),
                         result.receipt_replayed) << std::endl;
      continue;
    }
    if (verb == "EPOCH") {
      std::uint64_t expected = 0;
      std::int64_t now = 0;
      input >> expected >> now;
      EpochCommand command;
      command.expected_epoch = expected;
      command.apply_index = current->next_apply_index;
      command.term = 7;
      command.now_ms = now;
      const FsmResult result = current->machine->AdvanceDataEpoch(command);
      if (result == FsmResult::kEpochAdvanced) ++current->next_apply_index;
      std::cout << Reply(FsmResultName(result), -2, false, {},
                         current->machine->ProjectionForTest(TestFamily())) << std::endl;
      continue;
    }
    if (verb == "COLLECT") {
      std::int64_t now = 0;
      std::uint64_t drop = 0, budget = 1;
      input >> now >> drop >> budget;
      GcCommand command;
      command.family = TestFamily();
      command.apply_index = current->next_apply_index;
      command.term = 7;
      command.now_ms = now;
      command.drop_fence = drop != 0;
      command.batch_limit = static_cast<std::size_t>(budget);
      const FsmResult result = current->machine->Collect(command);
      if (result != FsmResult::kClockUnavailable) ++current->next_apply_index;
      if (result == FsmResult::kUnavailable) {
        const std::string detail = current->machine->LastErrorForTest();
        throw std::runtime_error("GC failed: " + (detail.empty() ? std::string("record validation failed") : detail));
      }
      std::cout << Reply(FsmResultName(result), -2, false, {},
                         current->machine->ProjectionForTest(TestFamily())) << std::endl;
      continue;
    }
    if (verb == "CLOCK") {
      std::uint64_t healthy = 0;
      input >> healthy;
      current->machine->SetClockHealthyForTest(healthy != 0);
      std::cout << Reply("clock_changed", -2, false, {},
                         current->machine->ProjectionForTest(TestFamily())) << std::endl;
      continue;
    }
    if (verb == "CORRUPT") {
      std::string path;
      input >> path;
      const auto corrupted = ParsePath(path, TestFamily().family_root_hash);
      const StoreStatus status = current->machine->CorruptDeleteNodeForTest(
          TestFamily(), corrupted.pages.back().page_hash);
      if (!status.ok()) throw std::runtime_error(status.detail);
      ++current->next_apply_index;
      std::cout << Reply("corrupted", -2, false, {},
                         current->machine->ProjectionForTest(TestFamily())) << std::endl;
      continue;
    }
    if (verb == "RECOVER") {
      current->machine.reset();
      current->machine = OpenMachine(current->path, false);
      std::cout << Reply("recovered", -2, false, {},
                         current->machine->ProjectionForTest(TestFamily())) << std::endl;
      continue;
    }
    if (verb == "CHECKPOINT") {
      CheckpointInfo info;
      const fs::path destination = current->path.parent_path() /
          (current->path.filename().string() + "-checkpoint-" + std::to_string(current->next_apply_index));
      StoreStatus status = current->machine->CheckpointForTest(destination.string(), &info);
      if (!status.ok()) throw std::runtime_error(status.detail);
      auto checkpoint_machine = OpenMachine(destination, false);
      auto projection = checkpoint_machine->ProjectionForTest(TestFamily());
      checkpoint_machine.reset();
      std::cout << Reply("checkpoint", -2, false, {}, std::move(projection)) << std::endl;
      continue;
    }
    throw std::runtime_error("unknown command: " + verb);
  }
  return 0;
}

}  // namespace
}  // namespace dfkv::cyclestore

int main() {
  try {
    return dfkv::cyclestore::Run();
  } catch (const std::exception& error) {
    std::cerr << "fsm_diff_main: " << error.what() << std::endl;
    return 1;
  }
}
