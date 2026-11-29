#include "cyclestore/coverage_index.h"

#include <algorithm>
#include <limits>

namespace dfkv::cyclestore {
namespace {

Cover MaxCover(const Cover& left, const Cover& right) {
  if (left.expire_at != right.expire_at) {
    return left.expire_at > right.expire_at ? left : right;
  }
  if (left.lease_id != right.lease_id) {
    return left.lease_id > right.lease_id ? left : right;
  }
  return left.root_generation >= right.root_generation ? left : right;
}

Cover AsCover(const PathMark& mark) {
  return Cover{mark.expire_at, mark.root_generation, mark.lease_id};
}

bool SameCover(const Cover& left, const Cover& right) {
  return left.expire_at == right.expire_at &&
         left.root_generation == right.root_generation &&
         left.lease_id == right.lease_id;
}

}  // namespace

CoverageIndex::CoverageIndex() {
  auto root_node = std::make_unique<Node>();
  root_node->incarnation = next_incarnation_++;
  root_node->ancestors.fill(kInvalidNodeId);
  nodes_.push_back(std::move(root_node));
  const SequenceId begin = add_sequence_node(root(), true);
  const SequenceId end = add_sequence_node(root(), false);
  nodes_[root()]->begin = begin;
  nodes_[root()]->end = end;
  sequence_root_ = merge(merge(kInvalidSequenceId, begin), end);
  node_count_ = 1;
}

const CoverageIndex::Node* CoverageIndex::get(NodeId node) const {
  if (node >= nodes_.size()) {
    return nullptr;
  }
  return nodes_[node].get();
}

CoverageIndex::Node* CoverageIndex::get(NodeId node) {
  if (node >= nodes_.size()) {
    return nullptr;
  }
  return nodes_[node].get();
}

const CoverageIndex::SequenceNode* CoverageIndex::sequence(
    SequenceId node) const {
  if (node >= sequence_nodes_.size()) {
    return nullptr;
  }
  return sequence_nodes_[node].get();
}

CoverageIndex::SequenceNode* CoverageIndex::sequence(SequenceId node) {
  if (node >= sequence_nodes_.size()) {
    return nullptr;
  }
  return sequence_nodes_[node].get();
}

std::size_t CoverageIndex::node_count() const {
  ReadDomain domain(*this);
  return domain.valid() ? node_count_ : 0;
}

std::size_t CoverageIndex::allocated_identity_count() const {
  ReadDomain domain(*this);
  return domain.valid() ? nodes_.size() : 0;
}

bool CoverageIndex::contains(NodeId node) const {
  ReadDomain domain(*this);
  return domain.valid() && get(node) != nullptr;
}

std::uint64_t CoverageIndex::incarnation(NodeId node) const {
  ReadDomain domain(*this);
  if (!domain.valid()) {
    return 0;
  }
  const Node* value = get(node);
  return value == nullptr ? 0 : value->incarnation;
}

NodeId CoverageIndex::parent(NodeId node) const {
  ReadDomain domain(*this);
  if (!domain.valid()) {
    return kInvalidNodeId;
  }
  const Node* value = get(node);
  return value == nullptr ? kInvalidNodeId : value->parent;
}

std::size_t CoverageIndex::depth(NodeId node) const {
  ReadDomain domain(*this);
  if (!domain.valid()) {
    return 0;
  }
  const Node* value = get(node);
  return value == nullptr ? 0 : value->depth;
}

std::size_t CoverageIndex::child_count(NodeId node) const {
  ReadDomain domain(*this);
  if (!domain.valid()) {
    return 0;
  }
  const Node* value = get(node);
  return value == nullptr ? 0 : value->child_count;
}

std::size_t CoverageIndex::sequence_size(SequenceId node) const {
  const SequenceNode* value = sequence(node);
  return value == nullptr ? 0 : value->size;
}

std::size_t CoverageIndex::position(SequenceId node) const {
  std::size_t result = sequence_size(sequence(node)->left);
  while (node != sequence_root_) {
    const SequenceNode* value = sequence(node);
    const SequenceId parent = value->parent;
    const SequenceNode* parent_value = sequence(parent);
    if (parent_value->right == node) {
      result += sequence_size(parent_value->left) + 1;
    }
    node = parent;
  }
  return result;
}

CoverageIndex::SequenceId CoverageIndex::add_sequence_node(NodeId owner,
                                                            bool is_begin) {
  const SequenceId id = static_cast<SequenceId>(sequence_nodes_.size());
  auto value = std::make_unique<SequenceNode>();
  value->priority = priority_for(id);
  value->owner = owner;
  value->is_begin = is_begin;
  sequence_nodes_.push_back(std::move(value));
  pull(id);
  return id;
}

NodeId CoverageIndex::ancestor_at_depth(NodeId tip,
                                        std::size_t target_depth) const {
  const Node* value = get(tip);
  if (value == nullptr || target_depth > value->depth) {
    return kInvalidNodeId;
  }
  std::size_t distance = value->depth - target_depth;
  NodeId node = tip;
  for (std::size_t level = 0; distance != 0 && level < kAncestorLevels;
       ++level, distance >>= 1) {
    if ((distance & 1U) != 0) {
      node = get(node)->ancestors[level];
      if (node == kInvalidNodeId) {
        return kInvalidNodeId;
      }
    }
  }
  return distance == 0 ? node : kInvalidNodeId;
}

void CoverageIndex::pull(SequenceId node) {
  SequenceNode* value = sequence(node);
  value->size = sequence_size(value->left) + sequence_size(value->right) + 1;
  const Node* owner = get(value->owner);
  value->subtree_max =
      value->is_begin && owner != nullptr ? AsCover(owner->mark) : Cover{};
  if (value->left != kInvalidSequenceId) {
    value->subtree_max =
        MaxCover(value->subtree_max, sequence(value->left)->subtree_max);
  }
  if (value->right != kInvalidSequenceId) {
    value->subtree_max =
        MaxCover(value->subtree_max, sequence(value->right)->subtree_max);
  }
}

CoverageIndex::SequenceId CoverageIndex::merge(SequenceId left,
                                                SequenceId right) {
  if (left == kInvalidSequenceId) {
    if (right != kInvalidSequenceId) {
      sequence(right)->parent = kInvalidSequenceId;
    }
    return right;
  }
  if (right == kInvalidSequenceId) {
    sequence(left)->parent = kInvalidSequenceId;
    return left;
  }
  SequenceId result;
  if (sequence(left)->priority > sequence(right)->priority) {
    SequenceNode* left_value = sequence(left);
    left_value->right = merge(left_value->right, right);
    sequence(left_value->right)->parent = left;
    result = left;
  } else {
    SequenceNode* right_value = sequence(right);
    right_value->left = merge(left, right_value->left);
    sequence(right_value->left)->parent = right;
    result = right;
  }
  sequence(result)->parent = kInvalidSequenceId;
  pull(result);
  return result;
}

std::pair<CoverageIndex::SequenceId, CoverageIndex::SequenceId>
CoverageIndex::split(SequenceId root, std::size_t left_count) {
  if (root == kInvalidSequenceId) {
    return {kInvalidSequenceId, kInvalidSequenceId};
  }
  SequenceNode* root_value = sequence(root);
  const std::size_t left_size = sequence_size(root_value->left);
  std::pair<SequenceId, SequenceId> parts;
  if (left_count <= left_size) {
    parts = split(root_value->left, left_count);
    root_value->left = parts.second;
    if (parts.second != kInvalidSequenceId) {
      sequence(parts.second)->parent = root;
    }
    parts.second = root;
  } else {
    parts = split(root_value->right, left_count - left_size - 1);
    root_value->right = parts.first;
    if (parts.first != kInvalidSequenceId) {
      sequence(parts.first)->parent = root;
    }
    parts.first = root;
  }
  pull(root);
  if (parts.first != kInvalidSequenceId) {
    sequence(parts.first)->parent = kInvalidSequenceId;
  }
  if (parts.second != kInvalidSequenceId) {
    sequence(parts.second)->parent = kInvalidSequenceId;
  }
  return parts;
}

LinkResult CoverageIndex::Link(NodeId parent) {
  WriteDomain domain(*this);
  if (!domain.valid()) {
    return {};
  }
  Node* parent_value = get(parent);
  if (parent_value == nullptr || nodes_.size() >= kInvalidNodeId ||
      sequence_nodes_.size() + 2 >= kInvalidSequenceId) {
    return {};
  }

  const NodeId node = static_cast<NodeId>(nodes_.size());
  auto value = std::make_unique<Node>();
  value->incarnation = next_incarnation_++;
  value->parent = parent;
  value->depth = parent_value->depth + 1;
  value->ancestors.fill(kInvalidNodeId);
  for (std::size_t level = 0; level < kAncestorLevels; ++level) {
    if (level == 0) {
      value->ancestors[level] = parent;
    } else {
      const NodeId previous = value->ancestors[level - 1];
      value->ancestors[level] = previous == kInvalidNodeId
                                    ? kInvalidNodeId
                                    : get(previous)->ancestors[level - 1];
    }
  }
  nodes_.push_back(std::move(value));
  const SequenceId begin = add_sequence_node(node, true);
  const SequenceId end = add_sequence_node(node, false);
  get(node)->begin = begin;
  get(node)->end = end;

  // The new [begin,end] pair goes immediately before the parent's end marker.
  // This inserts a first DFS child without renumbering or visiting ancestors.
  const std::size_t insertion = position(get(parent)->end);
  auto parts = split(sequence_root_, insertion);
  SequenceId added = merge(merge(kInvalidSequenceId, begin), end);
  sequence_root_ = merge(merge(parts.first, added), parts.second);
  ++get(parent)->child_count;
  ++node_count_;
  return LinkResult{node, get(node)->incarnation};
}

Cover CoverageIndex::ApplyPathMax(NodeId tip, const PathMark& mark) {
  WriteDomain domain(*this);
  if (!domain.valid()) {
    return {};
  }
  Node* tip_value = get(tip);
  if (tip_value == nullptr) {
    return {};
  }
  const Cover current = AsCover(tip_value->mark);
  const Cover candidate = AsCover(mark);
  const Cover winner = MaxCover(current, candidate);
  if (SameCover(current, winner)) {
    return current;
  }
  tip_value->mark = mark;
  for (SequenceId node = tip_value->begin; node != kInvalidSequenceId;) {
    pull(node);
    node = sequence(node)->parent;
  }
  return candidate;
}

Cover CoverageIndex::range_max(SequenceId root, std::size_t base,
                               std::size_t begin, std::size_t end) const {
  if (root == kInvalidSequenceId || begin >= end) {
    return {};
  }
  const SequenceNode* value = sequence(root);
  const std::size_t size = value->size;
  if (begin <= base && base + size <= end) {
    return value->subtree_max;
  }
  const std::size_t left_size = sequence_size(value->left);
  const std::size_t current = base + left_size;
  Cover result;
  if (begin < current) {
    result = range_max(value->left, base, begin, std::min(end, current));
  }
  if (begin <= current && current < end && value->is_begin) {
    const Node* owner = get(value->owner);
    if (owner != nullptr) {
      result = MaxCover(result, AsCover(owner->mark));
    }
  }
  if (end > current + 1) {
    result = MaxCover(result,
                      range_max(value->right, current + 1,
                                std::max(begin, current + 1), end));
  }
  return result;
}

Cover CoverageIndex::subtree_max(NodeId node) const {
  const Node* value = get(node);
  if (value == nullptr) {
    return {};
  }
  const std::size_t begin = position(value->begin);
  const std::size_t end = position(value->end) + 1;
  return range_max(sequence_root_, 0, begin, end);
}

Cover CoverageIndex::PointQuery(NodeId node) const {
  ReadDomain domain(*this);
  return domain.valid() ? subtree_max(node) : Cover{};
}

std::size_t CoverageIndex::LongestAlivePrefix(NodeId tip,
                                              std::int64_t now) const {
  ReadDomain domain(*this);
  if (!domain.valid()) {
    return 0;
  }
  const Node* tip_value = get(tip);
  if (tip_value == nullptr) {
    return 0;
  }
  std::size_t low = 0;  // The empty prefix is always a valid fallback.
  std::size_t high = tip_value->depth + 1;
  while (low < high) {
    const std::size_t middle = low + (high - low + 1) / 2;
    const NodeId candidate = ancestor_at_depth(tip, middle - 1);
    if (candidate != kInvalidNodeId && PointQuery(candidate).alive(now)) {
      low = middle;
    } else {
      high = middle - 1;
    }
  }
  return low;
}

void CoverageIndex::erase_sequence_node(SequenceId node) {
  const std::size_t begin = position(node);
  auto left_and_rest = split(sequence_root_, begin);
  auto middle_and_right = split(left_and_rest.second, 1);
  sequence_root_ = merge(left_and_rest.first, middle_and_right.second);
}

bool CoverageIndex::ResetRoot(std::uint64_t expected_incarnation) {
  WriteDomain domain(*this);
  if (!domain.valid()) {
    return false;
  }
  Node* root_value = get(root());
  if (node_count_ != 1 || root_value == nullptr ||
      root_value->child_count != 0 ||
      root_value->incarnation != expected_incarnation) {
    return false;
  }
  root_value->incarnation = next_incarnation_++;
  root_value->mark = {};
  for (SequenceId node = root_value->begin; node != kInvalidSequenceId;) {
    pull(node);
    node = sequence(node)->parent;
  }
  return true;
}

bool CoverageIndex::PruneLeaf(NodeId node,
                              std::uint64_t expected_incarnation) {
  WriteDomain domain(*this);
  if (!domain.valid()) {
    return false;
  }
  Node* value = get(node);
  if (node == root() || value == nullptr || value->child_count != 0 ||
      value->incarnation != expected_incarnation) {
    return false;
  }
  const NodeId parent_id = value->parent;
  const SequenceId begin = value->begin;
  const SequenceId end = value->end;
  erase_sequence_node(end);
  erase_sequence_node(begin);
  --get(parent_id)->child_count;
  sequence_nodes_[begin].reset();
  sequence_nodes_[end].reset();
  nodes_[node].reset();
  --node_count_;
  return true;
}

bool CoverageIndex::validate_treap(SequenceId node, SequenceId expected_parent,
                                   std::vector<SequenceId>* inorder) const {
  if (node == kInvalidSequenceId) {
    return true;
  }
  const SequenceNode* value = sequence(node);
  if (value == nullptr || value->parent != expected_parent) {
    return false;
  }
  if ((value->left != kInvalidSequenceId &&
       value->priority < sequence(value->left)->priority) ||
      (value->right != kInvalidSequenceId &&
       value->priority < sequence(value->right)->priority)) {
    return false;
  }
  if (!validate_treap(value->left, node, inorder)) {
    return false;
  }
  inorder->push_back(node);
  if (!validate_treap(value->right, node, inorder)) {
    return false;
  }
  const Node* owner = get(value->owner);
  Cover expected = value->is_begin && owner != nullptr ? AsCover(owner->mark) : Cover{};
  if (value->left != kInvalidSequenceId) {
    expected = MaxCover(expected, sequence(value->left)->subtree_max);
  }
  if (value->right != kInvalidSequenceId) {
    expected = MaxCover(expected, sequence(value->right)->subtree_max);
  }
  return value->size == sequence_size(value->left) + sequence_size(value->right) + 1 &&
         SameCover(value->subtree_max, expected);
}

bool CoverageIndex::ValidateInvariants() const {
  ReadDomain domain(*this);
  if (!domain.valid()) {
    return false;
  }
  if (sequence_root_ == kInvalidSequenceId || get(root()) == nullptr ||
      get(root())->parent != kInvalidNodeId || get(root())->depth != 0) {
    return false;
  }
  std::vector<SequenceId> inorder;
  inorder.reserve(node_count_ * 2);
  if (!validate_treap(sequence_root_, kInvalidSequenceId, &inorder) ||
      inorder.size() != node_count_ * 2) {
    return false;
  }
  std::vector<std::size_t> positions(sequence_nodes_.size(),
                                     std::numeric_limits<std::size_t>::max());
  for (std::size_t index = 0; index < inorder.size(); ++index) {
    positions[inorder[index]] = index;
  }
  std::vector<std::size_t> actual_child_count(nodes_.size(), 0);
  for (NodeId node = 0; node < nodes_.size(); ++node) {
    const Node* value = get(node);
    if (value == nullptr) {
      continue;
    }
    const SequenceNode* begin_value = sequence(value->begin);
    const SequenceNode* end_value = sequence(value->end);
    if (begin_value == nullptr || end_value == nullptr || !begin_value->is_begin ||
        end_value->is_begin || begin_value->owner != node || end_value->owner != node ||
        positions[value->begin] >= positions[value->end]) {
      return false;
    }
    if (value->ancestors[0] != value->parent) {
      return false;
    }
    for (std::size_t level = 1; level < kAncestorLevels; ++level) {
      const NodeId previous = value->ancestors[level - 1];
      if (previous != kInvalidNodeId && get(previous) == nullptr) {
        return false;
      }
      const NodeId expected = previous == kInvalidNodeId
                                  ? kInvalidNodeId
                                  : get(previous)->ancestors[level - 1];
      if (value->ancestors[level] != expected) {
        return false;
      }
    }
    if (node != root()) {
      const Node* parent_value = get(value->parent);
      if (parent_value == nullptr || value->depth != parent_value->depth + 1 ||
          positions[parent_value->begin] >= positions[value->begin] ||
          positions[value->end] >= positions[parent_value->end]) {
        return false;
      }
      ++actual_child_count[value->parent];
    }
    const Cover naive = range_max(sequence_root_, 0, positions[value->begin],
                                  positions[value->end] + 1);
    if (!SameCover(naive, PointQuery(node))) {
      return false;
    }
  }
  for (NodeId node = 0; node < nodes_.size(); ++node) {
    const Node* value = get(node);
    if (value != nullptr && value->child_count != actual_child_count[node]) {
      return false;
    }
  }
  return true;
}

}  // namespace dfkv::cyclestore
