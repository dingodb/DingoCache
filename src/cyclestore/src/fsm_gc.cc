#include "cyclestore/fsm.h"

#include <algorithm>
#include <map>
#include <vector>

namespace dfkv::cyclestore {

FsmResult CycleStateMachine::Collect(const GcCommand& command) {
  if (!clock_healthy_ || command.now_ms < meta_.last_accepted_wall_time_ms) return FsmResult::kClockUnavailable;
  FamilyState* family = FindFamily(command.family);
  if (family == nullptr) {
    family = &RequireFamily(command.family)->second;
    family->fence.data_epoch = meta_.data_epoch;
  }
  if (command.now_ms <= family->fence.prune_barrier_highwater_ms) {
    FamilyFence held_fence = family->fence;
    held_fence.last_accepted_wall_time_ms = std::max(held_fence.last_accepted_wall_time_ms,
                                                      command.now_ms);
    JournalEntry entry;
    entry.apply_index = command.apply_index;
    entry.term = command.term;
    entry.authoritative_time_ms = command.now_ms;
    entry.mutations.push_back({RecordKind::kFamilyFence, EncodeFamilyFenceKey(command.family), false,
                               EncodeFamilyFence(held_fence)});
    if (!Persist(std::move(entry)).ok()) return FsmResult::kUnavailable;
    family->fence = held_fence;
    return FsmResult::kBarrierHeld;
  }

  std::vector<Id128> expired_leases;
  for (const auto& item : family->leases) {
    if (item.second.lease_gc_at_ms < command.now_ms) expired_leases.push_back(item.first);
  }
  std::vector<std::string> expired_operations;
  std::vector<std::string> retired_tokens;
  for (const auto& item : operations_) {
    if (EncodeFamilyKey(item.second.family) != EncodeFamilyKey(command.family)) continue;
    if (item.second.record.receipt_gc_at_ms < command.now_ms) {
      expired_operations.push_back(item.first);
    } else if (!item.second.record.token_expired &&
               item.second.token.commit_not_after_ms + config_.retry_window_ms <
                   static_cast<std::uint64_t>(command.now_ms)) {
      retired_tokens.push_back(item.first);
    }
  }

  std::vector<NodeState> candidates;
  for (const auto& item : family->live_nodes) candidates.push_back(item.second);
  std::sort(candidates.begin(), candidates.end(), [](const auto& left, const auto& right) {
    return left.depth > right.depth;
  });
  std::map<Id128, std::uint64_t> remaining_children;
  for (const auto& item : family->live_nodes) remaining_children[item.second.id] = item.second.child_count;
  std::vector<NodeState> pruned;
  for (const auto& node : candidates) {
    if (node.depth == 0 || remaining_children[node.id] != 0 ||
        family->index.PointQuery(node.online_id).expire_at > command.now_ms) continue;
    pruned.push_back(node);
    if (node.depth != 0) {
      auto parent = remaining_children.find(node.parent_id);
      if (parent == remaining_children.end() || parent->second == 0) return FsmResult::kUnavailable;
      --parent->second;
    }
  }

  const bool no_leases = expired_leases.size() == family->leases.size();
  const bool no_operations = expired_operations.size() == operations_.size();
  std::size_t remaining_nodes = family->live_nodes.size() - pruned.size();
  bool drop = false;
  FamilyFence changed_fence = family->fence;
  changed_fence.last_accepted_wall_time_ms = std::max(changed_fence.last_accepted_wall_time_ms,
                                                       command.now_ms);
  if (command.drop_fence && no_leases && no_operations && remaining_nodes <= 1) {
    FinalFenceResetGuard guard;
    guard.authoritative_now_ms = command.now_ms;
    guard.no_leases = true;
    guard.no_issued_tokens = true;
    guard.no_final_receipts = true;
    guard.root_only_graph = true;
    std::string error;
    if (TryFinalFenceReset(&changed_fence, guard, &error)) drop = true;
  }

  JournalEntry entry;
  entry.apply_index = command.apply_index;
  entry.term = command.term;
  entry.authoritative_time_ms = command.now_ms;
  for (const Id128& id : expired_leases) {
    const LeaseRecord& lease = family->leases.at(id);
    entry.mutations.push_back({RecordKind::kLease,
                               EncodeLeaseRecordKey(LeaseRecordKey{command.family, id}), true, {}});
    (void)lease;
  }
  for (const std::string& key : expired_operations) {
    const OperationStateValue& operation = operations_.at(key);
    entry.mutations.push_back({RecordKind::kOperation,
                               EncodeOperationRecordKey(OperationRecordKey{
                                   operation.family, operation.token.operation_id}), true, {}});
  }
  for (const std::string& key : retired_tokens) {
    OperationRecord retired = operations_.at(key).record;
    retired.token_expired = true;
    entry.mutations.push_back({RecordKind::kOperation,
                               EncodeOperationRecordKey(OperationRecordKey{command.family,
                                   operations_.at(key).token.operation_id}), false, EncodeOperationRecord(retired)});
  }
  for (const auto& node : pruned) {
    entry.mutations.push_back({RecordKind::kNode,
                               EncodeNodeRecordKey(NodeRecordKey{command.family, node.id}), true, {}});
    entry.mutations.push_back({RecordKind::kNodeUniqueIndex,
                               EncodeNodeUniqueKey(NodeUniqueKey{command.family, node.page_hash}), true, {}});
  }
  std::map<Id128, std::uint64_t> pruned_children;
  for (const auto& node : pruned) ++pruned_children[node.parent_id];
  for (const auto& item : pruned_children) {
    if (drop) continue;  // The remaining root is deleted with the final fence reset.
    const auto parent_is_pruned = std::find_if(pruned.begin(), pruned.end(), [&](const NodeState& node) {
      return node.id == item.first;
    });
    if (parent_is_pruned != pruned.end()) continue;  // Do not resurrect it with a later update.
    const NodeState* parent = FindNode(*family, item.first);
    if (parent == nullptr) return FsmResult::kUnavailable;
    Bytes previous;
    const Bytes key = EncodeNodeRecordKey(NodeRecordKey{command.family, item.first});
    const StoreStatus loaded = store_->ReadRecord(RecordKind::kNode, key, &previous);
    if (!loaded.ok()) return FsmResult::kUnavailable;
    NodeRecord record;
    std::string error;
    if (!DecodeNodeRecord(previous, &record, &error) || record.child_count < item.second)
      return FsmResult::kUnavailable;
    record.child_count -= item.second;
    entry.mutations.push_back({RecordKind::kNode, key, false, EncodeNodeRecord(record)});
  }
  if (drop) {
    for (const auto& node : family->live_nodes) {
      if (node.second.depth != 0) continue;
      entry.mutations.push_back({RecordKind::kNode,
                                 EncodeNodeRecordKey(NodeRecordKey{command.family, node.second.id}), true, {}});
      entry.mutations.push_back({RecordKind::kNodeUniqueIndex,
                                 EncodeNodeUniqueKey(NodeUniqueKey{command.family, node.second.page_hash}), true, {}});
    }
  }
  entry.mutations.push_back({RecordKind::kFamilyFence, EncodeFamilyFenceKey(command.family), false,
                             EncodeFamilyFence(changed_fence)});
  if (!Persist(std::move(entry)).ok()) return FsmResult::kUnavailable;

  for (const Id128& id : expired_leases) family->leases.erase(id);
  for (const std::string& key : expired_operations) operations_.erase(key);
  for (const std::string& key : retired_tokens) operations_.at(key).record.token_expired = true;
  for (const auto& node : pruned) {
    if (!family->index.PruneLeaf(node.online_id, node.online_incarnation)) return FsmResult::kUnavailable;
    family->live_nodes.erase(node.page_hash);
    family->online_by_id.erase(node.id);
    family->hash_by_id.erase(node.id);
    NodeState* parent = FindNode(*family, node.parent_id);
    if (parent != nullptr && parent->child_count > 0) --parent->child_count;
  }
  if (drop) {
    const std::uint64_t expected_root_incarnation = family->index.incarnation(family->index.root());
    if (!family->index.ResetRoot(expected_root_incarnation)) return FsmResult::kUnavailable;
    family->live_nodes.clear();
    family->online_by_id.clear();
    family->hash_by_id.clear();
  }
  family->fence = changed_fence;
  return drop ? FsmResult::kFenceDropped : FsmResult::kCollected;
}

}  // namespace dfkv::cyclestore
