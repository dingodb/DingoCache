#include "cyclestore/coverage_index.h"

#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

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

bool SameCover(const Cover& left, const Cover& right) {
  return left.expire_at == right.expire_at &&
         left.root_generation == right.root_generation &&
         left.lease_id == right.lease_id;
}

std::string PrintCover(const Cover& cover, std::int64_t now) {
  if (!cover.alive(now)) {
    return "0 0 0";
  }
  std::ostringstream out;
  out << cover.expire_at << ' ' << cover.root_generation << ' ' << cover.lease_id;
  return out.str();
}

class NaiveIndex {
 public:
  NaiveIndex() { Add(kInvalidNodeId); }

  LinkResult Link(NodeId parent) {
    if (parent == kInvalidNodeId || parent >= nodes_.size() ||
        !nodes_[parent].active) {
      return {};
    }
    return Add(parent);
  }

  Cover Apply(NodeId tip, const PathMark& mark) {
    if (!Active(tip)) {
      return {};
    }
    Cover& current = nodes_[tip].mark;
    current = MaxCover(current, Cover{mark.expire_at, mark.root_generation,
                                      mark.lease_id});
    return current;
  }

  Cover Point(NodeId id) const {
    if (!Active(id)) {
      return {};
    }
    Cover result;
    for (std::size_t candidate = 0; candidate < nodes_.size(); ++candidate) {
      if (!nodes_[candidate].active) {
        continue;
      }
      NodeId ancestor = static_cast<NodeId>(candidate);
      while (ancestor != kInvalidNodeId && ancestor != id) {
        ancestor = nodes_[ancestor].parent;
      }
      if (ancestor == id) {
        result = MaxCover(result, nodes_[candidate].mark);
      }
    }
    return result;
  }

  std::size_t AliveDepth(NodeId tip, std::int64_t now) const {
    if (!Active(tip)) {
      return 0;
    }
    std::vector<NodeId> path;
    for (NodeId node = tip; node != kInvalidNodeId; node = nodes_[node].parent) {
      path.push_back(node);
    }
    std::size_t depth = 0;
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
      if (!Point(*it).alive(now)) {
        break;
      }
      ++depth;
    }
    return depth;
  }

  bool ResetRoot(std::uint64_t expected_incarnation) {
    if (!Active(0) || nodes_[0].incarnation != expected_incarnation ||
        nodes_[0].child_count != 0) {
      return false;
    }
    for (std::size_t id = 1; id < nodes_.size(); ++id) {
      if (nodes_[id].active) {
        return false;
      }
    }
    nodes_[0].incarnation = next_incarnation_++;
    nodes_[0].mark = {};
    return true;
  }

  bool Prune(NodeId id, std::uint64_t expected_incarnation) {
    if (id == 0 || !Active(id) ||
        nodes_[id].incarnation != expected_incarnation) {
      return false;
    }
    for (const NaiveNode& node : nodes_) {
      if (node.active && node.parent == id) {
        return false;
      }
    }
    --nodes_[nodes_[id].parent].child_count;
    nodes_[id].active = false;
    nodes_[id].mark = {};
    return true;
  }

  bool Active(NodeId id) const {
    return id < nodes_.size() && nodes_[id].active;
  }

  const auto& At(NodeId id) const { return nodes_[id]; }
  std::size_t identity_count() const { return nodes_.size(); }

 private:
  struct NaiveNode {
    NodeId parent = kInvalidNodeId;
    std::uint64_t incarnation = 0;
    std::size_t depth = 0;
    std::size_t child_count = 0;
    bool active = true;
    Cover mark{};
  };

  LinkResult Add(NodeId parent) {
    const NodeId id = static_cast<NodeId>(nodes_.size());
    NaiveNode node;
    node.parent = parent;
    node.incarnation = next_incarnation_++;
    if (parent != kInvalidNodeId) {
      node.depth = nodes_[parent].depth + 1;
      ++nodes_[parent].child_count;
    }
    nodes_.push_back(node);
    return {id, node.incarnation};
  }

  std::vector<NaiveNode> nodes_;
  std::uint64_t next_incarnation_ = 1;
};

class Runner {
 public:
  int Run(std::istream& input) {
    std::string line;
    std::uint64_t input_commands = 0;
    while (std::getline(input, line)) {
      if (line.empty() || line[0] == '#') {
        continue;
      }
      std::istringstream in(line);
      std::string op;
      std::uint64_t seq = 0;
      in >> op;
      if (op == "V") {
        std::string version;
        in >> version;
        if (version != "cyclestore-s1-projection-v1") {
          std::cerr << "unsupported projection version\n";
          return 2;
        }
        std::cout << "V cyclestore-s1-projection-v1\n";
        continue;
      }
      in >> seq;
      ++input_commands;
      if (op == "L") {
        std::uint64_t serial = 0, parent_serial = 0, expected = 0;
        in >> serial >> parent_serial >> expected;
        const NodeId parent = Find(parent_serial);
        const LinkResult actual = index_.Link(parent);
        const LinkResult naive_result = naive_.Link(parent);
        const bool ok = actual.incarnation == expected &&
                        actual.node == naive_result.node &&
                        actual.incarnation == naive_result.incarnation;
        if (ok && actual.node != kInvalidNodeId) {
          by_serial_[serial] = actual.node;
        }
        Check(ok, seq, "link");
        std::cout << "L " << seq << ' ' << serial << ' '
                  << actual.incarnation << ' ' << actual.node << '\n';
      } else if (op == "M") {
        std::uint64_t serial = 0, generation = 0, lease = 0;
        std::int64_t expire = 0;
        in >> serial >> expire >> generation >> lease;
        const NodeId node = Find(serial);
        const PathMark mark{expire, generation, lease};
        const Cover actual = index_.ApplyPathMax(node, mark);
        const Cover expected = naive_.Apply(node, mark);
        Check(SameCover(actual, expected), seq, "mark");
        std::cout << "M " << seq << ' ' << serial << ' '
                  << (node != kInvalidNodeId ? 1 : 0) << '\n';
      } else if (op == "P") {
        std::uint64_t serial = 0;
        std::int64_t now = 0;
        in >> serial >> now;
        const NodeId node = Find(serial);
        const Cover actual = index_.PointQuery(node);
        const Cover expected = naive_.Point(node);
        Check(SameCover(actual, expected), seq, "point");
        std::cout << "P " << seq << ' ' << serial << ' '
                  << PrintCover(actual, now) << '\n';
      } else if (op == "I") {
        std::uint64_t serial = 0;
        in >> serial;
        const NodeId node = Find(serial);
        Check(node != kInvalidNodeId && index_.contains(node) && naive_.Active(node),
              seq, "identity-active");
        const std::uint64_t actual_incarnation = index_.incarnation(node);
        const NodeId actual_parent = index_.parent(node);
        const std::size_t actual_depth = index_.depth(node);
        const std::size_t actual_children = index_.child_count(node);
        if (node != kInvalidNodeId && naive_.Active(node)) {
          Check(actual_incarnation == naive_.At(node).incarnation &&
                    actual_parent == naive_.At(node).parent &&
                    actual_depth == naive_.At(node).depth &&
                    actual_children == naive_.At(node).child_count,
                seq, "identity");
        }
        std::cout << "I " << seq << ' ' << serial << ' ' << actual_incarnation
                  << ' ' << actual_parent << ' ' << actual_depth << ' '
                  << actual_children << '\n';
      } else if (op == "A") {
        std::uint64_t serial = 0;
        std::int64_t now = 0;
        in >> serial >> now;
        const NodeId node = Find(serial);
        const std::size_t actual = index_.LongestAlivePrefix(node, now);
        const std::size_t expected = naive_.AliveDepth(node, now);
        Check(actual == expected, seq, "alive-depth");
        std::cout << "A " << seq << ' ' << serial << ' ' << actual << '\n';
      } else if (op == "R") {
        std::uint64_t serial = 0, expected_incarnation = 0;
        in >> serial >> expected_incarnation;
        const NodeId node = Find(serial);
        const bool actual = index_.PruneLeaf(node, expected_incarnation);
        const bool expected = naive_.Prune(node, expected_incarnation);
        Check(actual == expected, seq, "prune");
        if (actual) {
          by_serial_.erase(serial);
        }
        std::cout << "R " << seq << ' ' << serial << ' ' << actual << '\n';
      } else if (op == "F") {
        std::uint64_t expected_previous = 0, expected_new = 0;
        in >> expected_previous >> expected_new;
        const bool actual = index_.ResetRoot(expected_previous);
        const bool expected = naive_.ResetRoot(expected_previous);
        Check(actual == expected && (!actual || expected_new == index_.incarnation(0)),
              seq, "root-reset");
        std::cout << "F " << seq << ' ' << (actual ? 1 : 0) << ' '
                  << index_.incarnation(0) << '\n';
      } else if (op == "C") {
        std::int64_t now = 0;
        in >> now;
        Check(index_.ValidateInvariants(), seq, "invariants");
        Check(index_.allocated_identity_count() == naive_.identity_count(), seq,
              "identity-count");
        for (const auto& [serial, node] : by_serial_) {
          Check(index_.contains(node) && naive_.Active(node), serial, "active");
          if (!index_.contains(node) || !naive_.Active(node)) {
            continue;
          }
          Check(index_.parent(node) == naive_.At(node).parent, serial, "parent");
          Check(index_.depth(node) == naive_.At(node).depth, serial, "depth");
          Check(index_.child_count(node) == naive_.At(node).child_count, serial,
                "child-count");
          Check(index_.incarnation(node) == naive_.At(node).incarnation, serial,
                "incarnation");
          Check(SameCover(index_.PointQuery(node), naive_.Point(node)), serial,
                "full-point");
          Check(index_.LongestAlivePrefix(node, now) ==
                    naive_.AliveDepth(node, now),
                serial, "full-depth");
        }
        std::cout << "C " << seq << ' ' << (mismatches_ == 0 ? 1 : 0) << ' '
                  << by_serial_.size() << '\n';
      } else if (op == "Q") {
        std::cout << "Q " << seq << ' ' << input_commands << ' '
                  << mismatches_ << '\n';
        break;
      } else {
        std::cerr << "unknown op at seq " << seq << ": " << op << '\n';
        return 2;
      }
    }
    std::cout.flush();
    if (mismatches_ != 0) {
      std::cerr << "C++/naive mismatches=" << mismatches_ << '\n';
      return 1;
    }
    return 0;
  }

 private:
  NodeId Find(std::uint64_t serial) const {
    const auto it = by_serial_.find(serial);
    return it == by_serial_.end() ? kInvalidNodeId : it->second;
  }

  void Check(bool condition, std::uint64_t seq, const char* dimension) {
    if (!condition) {
      ++mismatches_;
      std::cerr << "MISMATCH seq=" << seq << " dimension=" << dimension << '\n';
    }
  }

  CoverageIndex index_;
  NaiveIndex naive_;
  std::unordered_map<std::uint64_t, NodeId> by_serial_{{0, 0}};
  std::uint64_t mismatches_ = 0;
};

}  // namespace
}  // namespace dfkv::cyclestore

int main() {
  dfkv::cyclestore::Runner runner;
  return runner.Run(std::cin);
}
