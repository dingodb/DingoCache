#ifndef DFKV_CYCLESTORE_COVERAGE_INDEX_H_
#define DFKV_CYCLESTORE_COVERAGE_INDEX_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#ifdef DFKV_CYCLESTORE_ENFORCE_WRITER_DOMAIN
#include <atomic>
#include <thread>
#endif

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

// A single-family, single-writer path-coverage index. Pruned non-root IDs are
// never reused. Debug builds reject cross-writer and read/write-overlap access;
// all builds require callers not to mutate an immutable published view.
class CoverageIndex {
 public:
  CoverageIndex();

  NodeId root() const { return 0; }
  std::size_t node_count() const;
  std::size_t allocated_identity_count() const;

  LinkResult Link(NodeId parent);
  Cover ApplyPathMax(NodeId tip, const PathMark& mark);
  Cover PointQuery(NodeId node) const;
  std::size_t LongestAlivePrefix(NodeId tip, std::int64_t now) const;
  bool PruneLeaf(NodeId node, std::uint64_t expected_incarnation);

  // The only operation that changes an existing root incarnation. Callers must
  // already have applied the full family-fence destruction barrier; a root-only
  // graph receives a fresh incarnation and an empty mark.
  bool ResetRoot(std::uint64_t expected_incarnation);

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

  class ReadDomain {
   public:
    explicit ReadDomain(const CoverageIndex& index) : index_(index) {
#ifdef DFKV_CYCLESTORE_ENFORCE_WRITER_DOMAIN
      index_.active_readers_.fetch_add(1, std::memory_order_seq_cst);
      valid_ = !index_.write_active_.load(std::memory_order_seq_cst);
      if (!valid_) {
        index_.active_readers_.fetch_sub(1, std::memory_order_seq_cst);
      }
#endif
    }
    ~ReadDomain() {
#ifdef DFKV_CYCLESTORE_ENFORCE_WRITER_DOMAIN
      if (valid_) {
        index_.active_readers_.fetch_sub(1, std::memory_order_seq_cst);
      }
#endif
    }
    bool valid() const { return valid_; }

   private:
    const CoverageIndex& index_;
    bool valid_ = true;
  };

  class WriteDomain {
   public:
    explicit WriteDomain(CoverageIndex& index) : index_(index) {
#ifdef DFKV_CYCLESTORE_ENFORCE_WRITER_DOMAIN
      if (std::this_thread::get_id() != index_.writer_thread_ ||
          index_.write_active_.exchange(true, std::memory_order_seq_cst)) {
        return;
      }
      if (index_.active_readers_.load(std::memory_order_seq_cst) != 0) {
        index_.write_active_.store(false, std::memory_order_seq_cst);
        return;
      }
      acquired_ = true;
      valid_ = true;
#endif
    }
    ~WriteDomain() {
#ifdef DFKV_CYCLESTORE_ENFORCE_WRITER_DOMAIN
      if (acquired_) {
        index_.write_active_.store(false, std::memory_order_seq_cst);
      }
#endif
    }
    bool valid() const { return valid_; }

   private:
    CoverageIndex& index_;
    bool acquired_ = false;
#ifdef DFKV_CYCLESTORE_ENFORCE_WRITER_DOMAIN
    bool valid_ = false;
#else
    bool valid_ = true;
#endif
  };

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
#ifdef DFKV_CYCLESTORE_ENFORCE_WRITER_DOMAIN
  const std::thread::id writer_thread_ = std::this_thread::get_id();
  mutable std::atomic<std::size_t> active_readers_{0};
  std::atomic<bool> write_active_{false};
#endif
};

}  // namespace dfkv::cyclestore

#endif  // DFKV_CYCLESTORE_COVERAGE_INDEX_H_
