#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "cyclestore/store.h"

namespace dfkv::cyclestore {
namespace {

int Fail(const std::string& stage, const StoreStatus& status) {
  std::cerr << "{" << "\"ok\":false,\"stage\":\"" << stage
            << "\",\"error\":\"" << status.detail << "\"}\n";
  return 1;
}

}  // namespace
}  // namespace dfkv::cyclestore

int main(int argc, char** argv) {
  using namespace dfkv::cyclestore;
  std::string path;
  std::int64_t now_ms = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (argument.rfind("--db=", 0) == 0) {
      path = argument.substr(5);
    } else if (argument.rfind("--now_ms=", 0) == 0) {
      try {
        now_ms = std::stoll(argument.substr(9));
      } catch (...) {
        std::cerr << "invalid --now_ms\n";
        return 2;
      }
    } else {
      std::cerr << "usage: store_perf_audit_main --db=PATH [--now_ms=MS]\n";
      return 2;
    }
  }
  if (path.empty()) {
    std::cerr << "missing --db\n";
    return 2;
  }

  OpenStoreOptions options;
  options.path = path;
  options.read_only = true;
  std::unique_ptr<Store> store;
  StoreStatus status = Store::Open(options, &store);
  if (!status.ok()) return Fail("open", status);

  ShardMeta meta;
  status = store->ReadMeta(&meta);
  if (!status.ok()) return Fail("read_meta", status);
  std::vector<StoredRecord> nodes;
  std::vector<StoredRecord> unique_nodes;
  std::vector<StoredRecord> leases;
  std::vector<StoredRecord> operations;
  std::vector<StoredRecord> capabilities;
  std::vector<StoredRecord> expiry;
  status = store->ScanRecords(RecordKind::kNode, &nodes);
  if (!status.ok()) return Fail("scan_nodes", status);
  status = store->ScanRecords(RecordKind::kNodeUniqueIndex, &unique_nodes);
  if (!status.ok()) return Fail("scan_unique_nodes", status);
  status = store->ScanRecords(RecordKind::kLease, &leases);
  if (!status.ok()) return Fail("scan_leases", status);
  status = store->ScanRecords(RecordKind::kOperation, &operations);
  if (!status.ok()) return Fail("scan_operations", status);
  status = store->ScanRecords(RecordKind::kEvidenceCapability, &capabilities);
  if (!status.ok()) return Fail("scan_capabilities", status);
  status = store->ScanRecords(RecordKind::kExpiryIndex, &expiry);
  if (!status.ok()) return Fail("scan_expiry", status);

  std::uint64_t due_leases = 0;
  std::int64_t oldest_lease_gc_at = 0;
  std::string decode_error;
  for (const StoredRecord& stored : leases) {
    LeaseRecord lease;
    if (!DecodeLeaseRecord(stored.value, &lease, &decode_error)) {
      std::cerr << "cannot decode lease: " << decode_error << "\n";
      return 1;
    }
    if (lease.lease_gc_at_ms < now_ms) {
      ++due_leases;
      if (oldest_lease_gc_at == 0 || lease.lease_gc_at_ms < oldest_lease_gc_at)
        oldest_lease_gc_at = lease.lease_gc_at_ms;
    }
  }
  const std::int64_t gc_lag_ms = oldest_lease_gc_at == 0 ? 0 : now_ms - oldest_lease_gc_at;
  std::cout << "{\"ok\":true"
            << ",\"last_applied_index\":" << meta.last_applied_index
            << ",\"last_applied_term\":" << meta.last_applied_term
            << ",\"data_epoch\":" << meta.data_epoch
            << ",\"last_accepted_wall_time_ms\":" << meta.last_accepted_wall_time_ms
            << ",\"graph_highwater\":" << (meta.next_node_ordinal - 1)
            << ",\"lease_highwater\":" << (meta.next_lease_ordinal - 1)
            << ",\"next_command_ordinal\":" << meta.next_command_ordinal
            << ",\"node_records\":" << nodes.size()
            << ",\"node_unique_records\":" << unique_nodes.size()
            << ",\"lease_records\":" << leases.size()
            << ",\"operation_records\":" << operations.size()
            << ",\"evidence_capability_records\":" << capabilities.size()
            << ",\"expiry_records\":" << expiry.size()
            << ",\"now_ms\":" << now_ms
            << ",\"due_lease_records\":" << due_leases
            << ",\"gc_lag_ms\":" << gc_lag_ms << "}\n";
  return 0;
}
