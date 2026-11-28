#ifndef DFKV_CYCLESTORE_COVERAGE_INDEX_H_
#define DFKV_CYCLESTORE_COVERAGE_INDEX_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace dfkv::cyclestore {

using NodeId = std::uint32_t;
inline constexpr NodeId kInvalidNodeId = UINT32_MAX;

struct PathMark {
  std::int64_t expire_at = 0;
  std::uint64_t root_generation = 0;
  std::uint64_t lease_id = 0;
};

struct Cover {
  std::int64_t expire_at = 0;
  std::uint64_t root_generation = 0;
  std::uint64_t lease_id = 0;

  bool alive(std::int64_t now) const { return expire_at > now; }
};

struct LinkResult {
  NodeId node = kInvalidNodeId;
  std::uint64_t incarnation = 0;
};

// A single-family, single-writer path-coverage index. Nodes have stable online
// identities; pruned IDs are never reused. Readers may only share an immutable
// view (no concurrent Link/ApplyPathMax/PruneLeaf).
class CoverageIndex {
 public:
  CoverageIndex();

  NodeId root() const { return 0; }
  std::size_t node_count() const { return node_count_; }
  std::size_t allocated_identity_count() const { return nodes_.size(); }

  LinkResult Link(NodeId parent);
  Cover ApplyPathMax(NodeId tip, const PathMark& mark);
  Cover PointQuery(NodeId node) const;
  std::size_t LongestAlivePrefix(NodeId tip, std::int64_t now) const;
  bool PruneLeaf(NodeId node, std::uint64_t expected_incarnation);

  std::uint64_t incarnation(NodeId node) const;
  NodeId parent(NodeId node) const;
  std::size_t depth(NodeId node) const;
  std::size_t child_count(NodeId node) const;
  bool contains(NodeId node) const;

  // Structural checker for focused tests, not a hot-path API.
  bool ValidateInvariants() const;

 private:
  static constexpr std::size_t kAncestorLevels = 64;
  using SequenceId = std::uint32_t;
  static constexpr SequenceId kInvalidSequenceId = UINT32_MAX;

  struct Node {
    std::uint64_t incarnation = 0;
    NodeId parent = kInvalidNodeId;
    std::size_t depth = 0;
    std::size_t child_count = 0;
    std::array<NodeId, kAncestorLevels> ancestors{};
    SequenceId begin = kInvalidSequenceId;
    SequenceId end = kInvalidSequenceId;
    PathMark mark{};
  };

  struct SequenceNode {
    SequenceId left = kInvalidSequenceId;
    SequenceId right = kInvalidSequenceId;
    SequenceId parent = kInvalidSequenceId;
    std::uint64_t priority = 0;
    std::size_t size = 1;
    NodeId owner = kInvalidNodeId;
    bool is_begin = false;
    Cover subtree_max{};
  };

  const Node* get(NodeId node) const;
  Node* get(NodeId node);
  const SequenceNode* sequence(SequenceId node) const;
  SequenceNode* sequence(SequenceId node);
  std::size_t sequence_size(SequenceId node) const;
  std::size_t position(SequenceId node) const;
  SequenceId add_sequence_node(NodeId owner, bool is_begin);
  NodeId ancestor_at_depth(NodeId tip, std::size_t target_depth) const;

  void pull(SequenceId node);
  SequenceId merge(SequenceId left, SequenceId right);
  std::pair<SequenceId, SequenceId> split(SequenceId root,
                                          std::size_t left_count);
  Cover range_max(SequenceId root, std::size_t base, std::size_t begin,
                  std::size_t end) const;
  Cover subtree_max(NodeId node) const;
  void erase_sequence_node(SequenceId node);

  static std::uint64_t priority_for(SequenceId node) {
    std::uint64_t x = static_cast<std::uint64_t>(node) + 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  bool validate_treap(SequenceId node, SequenceId expected_parent,
                      std::vector<SequenceId>* inorder) const;

  std::vector<std::unique_ptr<Node>> nodes_;
  std::vector<std::unique_ptr<SequenceNode>> sequence_nodes_;
  SequenceId sequence_root_ = kInvalidSequenceId;
  std::size_t node_count_ = 0;
  std::uint64_t next_incarnation_ = 1;
};

}  // namespace dfkv::cyclestore

#endif  // DFKV_CYCLESTORE_COVERAGE_INDEX_H_
