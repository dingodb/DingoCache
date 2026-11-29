#include "cyclestore/coverage_index.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>

namespace dfkv::cyclestore {
namespace {

PathMark Lease(std::int64_t expire_at, std::uint64_t generation,
               std::uint64_t lease_id) {
  return PathMark{expire_at, generation, lease_id};
}

void ExpectCover(const Cover& actual, const Cover& expected) {
  EXPECT_EQ(actual.expire_at, expected.expire_at);
  EXPECT_EQ(actual.root_generation, expected.root_generation);
  EXPECT_EQ(actual.lease_id, expected.lease_id);
}

TEST(CoverageIndex, SiblingInsertionInvalidatesCreationOrderAsPreorder) {
  CoverageIndex index;
  const NodeId a = index.Link(index.root()).node;
  const NodeId b = index.Link(index.root()).node;
  const NodeId a2 = index.Link(a).node;
  ASSERT_NE(a, kInvalidNodeId);
  ASSERT_NE(b, kInvalidNodeId);
  ASSERT_NE(a2, kInvalidNodeId);
  index.ApplyPathMax(a2, Lease(500, 1, 7));
  ExpectCover(index.PointQuery(a), {500, 1, 7});
  ExpectCover(index.PointQuery(index.root()), {500, 1, 7});
  ExpectCover(index.PointQuery(b), {});
  EXPECT_EQ(index.LongestAlivePrefix(a2, 499), 3);
  EXPECT_EQ(index.LongestAlivePrefix(a2, 500), 0);
  EXPECT_TRUE(index.ValidateInvariants());
}

TEST(CoverageIndex, AncestorWitnessFromSideBranch) {
  CoverageIndex index;
  const NodeId a = index.Link(index.root()).node;
  const NodeId a2 = index.Link(a).node;
  const NodeId b = index.Link(index.root()).node;
  const NodeId b2 = index.Link(b).node;
  index.ApplyPathMax(b2, Lease(500, 1, 11));
  ExpectCover(index.PointQuery(index.root()), {500, 1, 11});
  ExpectCover(index.PointQuery(b), {500, 1, 11});
  ExpectCover(index.PointQuery(a), {});
  EXPECT_EQ(index.LongestAlivePrefix(a2, 0), 1);
  EXPECT_EQ(index.LongestAlivePrefix(b2, 499), 3);
}

TEST(CoverageIndex, SameTipMaxNeverRegressesAndShallowRenewalWins) {
  CoverageIndex index;
  const NodeId a = index.Link(index.root()).node;
  const NodeId a2 = index.Link(a).node;
  const NodeId b = index.Link(index.root()).node;
  const NodeId b2 = index.Link(b).node;
  index.ApplyPathMax(b2, Lease(500, 1, 9));
  ExpectCover(index.ApplyPathMax(b2, Lease(300, 1, 10)), {500, 1, 9});
  ExpectCover(index.PointQuery(index.root()), {500, 1, 9});
  index.ApplyPathMax(a, Lease(700, 1, 12));
  ExpectCover(index.PointQuery(index.root()), {700, 1, 12});
  ExpectCover(index.PointQuery(a), {700, 1, 12});
  ExpectCover(index.PointQuery(a2), {});
  index.ApplyPathMax(b, Lease(450, 1, 13));
  ExpectCover(index.PointQuery(b), {500, 1, 9});
  EXPECT_EQ(index.LongestAlivePrefix(b2, 499), 3);
  EXPECT_EQ(index.LongestAlivePrefix(b2, 500), 1);
  ExpectCover(index.PointQuery(index.root()), {700, 1, 12});
}

TEST(CoverageIndex, ExpireBoundaryIsStrictAndNextGenerationCanRenew) {
  CoverageIndex index;
  const NodeId a = index.Link(index.root()).node;
  index.ApplyPathMax(a, Lease(300, 1, 1));
  EXPECT_EQ(index.LongestAlivePrefix(a, 299), 2);
  EXPECT_EQ(index.LongestAlivePrefix(a, 300), 0);
  index.ApplyPathMax(a, Lease(301, 1, 2));
  EXPECT_EQ(index.LongestAlivePrefix(a, 300), 2);
  index.ApplyPathMax(a, Lease(3901, 2, 3));
  ExpectCover(index.PointQuery(index.root()), {3901, 2, 3});
  EXPECT_EQ(index.LongestAlivePrefix(a, 3900), 2);
  EXPECT_EQ(index.LongestAlivePrefix(a, 3901), 0);
}

TEST(CoverageIndex, LongestPrefixMatchesFullScan) {
  CoverageIndex index;
  std::vector<NodeId> chain{index.root()};
  for (int i = 0; i < 12; ++i) {
    chain.push_back(index.Link(chain.back()).node);
  }
  index.ApplyPathMax(chain[8], Lease(100, 1, 1));
  index.ApplyPathMax(chain[4], Lease(200, 1, 2));
  for (std::int64_t now : {0, 99, 100, 199, 200}) {
    std::size_t naive = 0;
    for (NodeId node : chain) {
      if (!index.PointQuery(node).alive(now)) {
        break;
      }
      ++naive;
    }
    EXPECT_EQ(index.LongestAlivePrefix(chain.back(), now), naive) << now;
  }
}

TEST(CoverageIndex, NonLeafPruneRejectedAndPruneClearsSubtreeMark) {
  CoverageIndex index;
  const NodeId a = index.Link(index.root()).node;
  const NodeId a2 = index.Link(a).node;
  index.ApplyPathMax(a2, Lease(500, 1, 4));
  EXPECT_FALSE(index.PruneLeaf(a, index.incarnation(a)));
  EXPECT_FALSE(index.PruneLeaf(index.root(), index.incarnation(index.root())));
  EXPECT_FALSE(index.PruneLeaf(a2, index.incarnation(a2) + 1));
  EXPECT_TRUE(index.PruneLeaf(a2, index.incarnation(a2)));
  EXPECT_FALSE(index.contains(a2));
  ExpectCover(index.PointQuery(index.root()), {});
  ExpectCover(index.PointQuery(a), {});
  EXPECT_TRUE(index.ValidateInvariants());
  EXPECT_EQ(index.allocated_identity_count(), 3);
  EXPECT_EQ(index.node_count(), 2);
}

TEST(CoverageIndex, SameHashNewIncarnationNoABA) {
  CoverageIndex index;
  const NodeId old_a = index.Link(index.root()).node;
  const std::uint64_t old_incarnation = index.incarnation(old_a);
  index.ApplyPathMax(old_a, Lease(500, 1, 1));
  ASSERT_TRUE(index.PruneLeaf(old_a, old_incarnation));
  const LinkResult recreated = index.Link(index.root());
  EXPECT_NE(recreated.node, old_a);
  EXPECT_NE(recreated.incarnation, old_incarnation);
  EXPECT_FALSE(index.PruneLeaf(old_a, old_incarnation));
  ExpectCover(index.PointQuery(recreated.node), {});
  ExpectCover(index.PointQuery(index.root()), {});
}

TEST(CoverageIndex, PruneThenInsertIntoEarlierSubtree) {
  CoverageIndex index;
  const NodeId b = index.Link(index.root()).node;
  const NodeId b2 = index.Link(b).node;
  const NodeId c = index.Link(index.root()).node;
  index.ApplyPathMax(c, Lease(300, 1, 1));
  ASSERT_TRUE(index.PruneLeaf(b2, index.incarnation(b2)));
  const NodeId replacement = index.Link(b).node;
  index.ApplyPathMax(replacement, Lease(600, 2, 2));
  ExpectCover(index.PointQuery(b), {600, 2, 2});
  ExpectCover(index.PointQuery(c), {300, 1, 1});
  ExpectCover(index.PointQuery(index.root()), {600, 2, 2});
  EXPECT_TRUE(index.ValidateInvariants());
}

TEST(CoverageIndex, InvalidPrimitivesLeaveGraphUnchanged) {
  CoverageIndex index;
  const NodeId a = index.Link(index.root()).node;
  const NodeId a2 = index.Link(a).node;
  index.ApplyPathMax(a2, Lease(500, 1, 7));
  const std::size_t nodes_before = index.node_count();
  const std::size_t identities_before = index.allocated_identity_count();
  const std::uint64_t a_incarnation = index.incarnation(a);
  const std::uint64_t a2_incarnation = index.incarnation(a2);

  const LinkResult invalid_link = index.Link(kInvalidNodeId);
  EXPECT_EQ(invalid_link.node, kInvalidNodeId);
  EXPECT_EQ(invalid_link.incarnation, 0);
  EXPECT_FALSE(index.PruneLeaf(a, a_incarnation));
  EXPECT_FALSE(index.PruneLeaf(a, a_incarnation + 1));
  EXPECT_FALSE(index.PruneLeaf(a2, a2_incarnation + 1));

  EXPECT_EQ(index.node_count(), nodes_before);
  EXPECT_EQ(index.allocated_identity_count(), identities_before);
  EXPECT_EQ(index.parent(a), index.root());
  EXPECT_EQ(index.parent(a2), a);
  EXPECT_EQ(index.incarnation(a), a_incarnation);
  EXPECT_EQ(index.incarnation(a2), a2_incarnation);
  ExpectCover(index.PointQuery(index.root()), {500, 1, 7});
  ExpectCover(index.PointQuery(a), {500, 1, 7});
  ExpectCover(index.PointQuery(a2), {500, 1, 7});
  EXPECT_TRUE(index.ValidateInvariants());
}

TEST(CoverageIndex, RootFenceResetRejectsStaleIncarnation) {
  CoverageIndex index;
  const std::uint64_t old_root_incarnation = index.incarnation(index.root());
  const LinkResult old_a = index.Link(index.root());
  index.ApplyPathMax(old_a.node, Lease(500, 1, 1));
  ASSERT_TRUE(index.PruneLeaf(old_a.node, old_a.incarnation));
  ASSERT_TRUE(index.ResetRoot(old_root_incarnation));
  const std::uint64_t reset_root_incarnation = index.incarnation(index.root());
  EXPECT_NE(reset_root_incarnation, old_root_incarnation);
  ExpectCover(index.PointQuery(index.root()), {});
  EXPECT_FALSE(index.ResetRoot(old_root_incarnation));
  EXPECT_EQ(index.incarnation(index.root()), reset_root_incarnation);
  EXPECT_FALSE(index.PruneLeaf(old_a.node, old_a.incarnation));

  const LinkResult new_a = index.Link(index.root());
  EXPECT_NE(new_a.incarnation, old_a.incarnation);
  EXPECT_FALSE(index.ResetRoot(reset_root_incarnation));
  ASSERT_TRUE(index.PruneLeaf(new_a.node, new_a.incarnation));
  ASSERT_TRUE(index.ResetRoot(reset_root_incarnation));
  EXPECT_TRUE(index.ValidateInvariants());
}

TEST(CoverageIndex, WriterDomainRejectsForeignMutationWhenEnabled) {
#ifdef DFKV_CYCLESTORE_ENFORCE_WRITER_DOMAIN
  CoverageIndex index;
  const LinkResult a = index.Link(index.root());
  CoverageIndex root_only;
  const std::uint64_t root_incarnation = root_only.incarnation(root_only.root());
  LinkResult wrong_link;
  Cover wrong_mark;
  bool wrong_prune = true;
  bool wrong_reset = true;
  std::thread foreign_writer([&] {
    wrong_link = index.Link(index.root());
    wrong_mark = index.ApplyPathMax(index.root(), Lease(999, 1, 99));
    wrong_prune = index.PruneLeaf(a.node, a.incarnation);
    wrong_reset = root_only.ResetRoot(root_incarnation);
  });
  foreign_writer.join();
  EXPECT_EQ(wrong_link.node, kInvalidNodeId);
  ExpectCover(wrong_mark, {});
  EXPECT_FALSE(wrong_prune);
  EXPECT_FALSE(wrong_reset);
  EXPECT_TRUE(index.contains(a.node));
  ExpectCover(index.PointQuery(index.root()), {});
  EXPECT_EQ(root_only.incarnation(root_only.root()), root_incarnation);
#else
  SUCCEED() << "Writer-domain enforcement is enabled only for Debug builds";
#endif
}

TEST(CoverageIndex, Deep16000ColdBuildAndHotPointRenewal) {
  constexpr int kPages = 16000;
  constexpr int kHotIterations = 5000;
  CoverageIndex index;
  NodeId tip = index.root();
  const auto cold_start = std::chrono::steady_clock::now();
  for (int i = 0; i < kPages; ++i) {
    tip = index.Link(tip).node;
    ASSERT_NE(tip, kInvalidNodeId) << i;
  }
  const auto cold_end = std::chrono::steady_clock::now();
  EXPECT_EQ(index.node_count(), kPages + 1);
  index.ApplyPathMax(tip, Lease(300000, 1, 1));
  const std::size_t nodes_before = index.node_count();
  const std::size_t identities_before = index.allocated_identity_count();
  const auto hot_start = std::chrono::steady_clock::now();
  for (int i = 1; i <= kHotIterations; ++i) {
    index.ApplyPathMax(tip, Lease(300000 + i, 1, i + 1));
  }
  const auto hot_end = std::chrono::steady_clock::now();
  EXPECT_EQ(index.node_count(), nodes_before);
  EXPECT_EQ(index.allocated_identity_count(), identities_before);
  ExpectCover(index.PointQuery(index.root()),
              {300000 + kHotIterations, 1, kHotIterations + 1});
  EXPECT_EQ(index.LongestAlivePrefix(tip, 300000), kPages + 1);
  const auto cold_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           cold_end - cold_start)
                           .count();
  const auto hot_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          hot_end - hot_start)
                          .count();
  std::cout << "[CYCLESTORE_S1_BENCH] pages=" << kPages
            << " cold_link_ns=" << cold_ns
            << " hot_iterations=" << kHotIterations
            << " hot_apply_path_max_ns=" << hot_ns << '\n';
}

TEST(CoverageIndex, Wide16000AndDeepWideAlternation) {
  constexpr int kWidth = 16000;
  CoverageIndex wide;
  std::vector<NodeId> leaves;
  leaves.reserve(kWidth);
  for (int i = 0; i < kWidth; ++i) {
    leaves.push_back(wide.Link(wide.root()).node);
  }
  wide.ApplyPathMax(leaves.back(), Lease(500, 1, 8));
  ExpectCover(wide.PointQuery(wide.root()), {500, 1, 8});
  EXPECT_EQ(wide.LongestAlivePrefix(leaves.front(), 0), 1);
  EXPECT_EQ(wide.LongestAlivePrefix(leaves.back(), 0), 2);
  EXPECT_EQ(wide.child_count(wide.root()), kWidth);

  CoverageIndex mixed;
  NodeId parent = mixed.root();
  for (int i = 0; i < 64; ++i) {
    const NodeId sibling = mixed.Link(parent).node;
    parent = mixed.Link(i % 2 == 0 ? sibling : parent).node;
  }
  mixed.ApplyPathMax(parent, Lease(1000, 1, 9));
  EXPECT_GE(mixed.LongestAlivePrefix(parent, 999), 2);
  EXPECT_TRUE(mixed.ValidateInvariants());
}

TEST(CoverageIndex, DeterministicReplayProducesEqualViews) {
  CoverageIndex left;
  CoverageIndex right;
  std::vector<NodeId> left_nodes{left.root()};
  std::vector<NodeId> right_nodes{right.root()};
  for (int i = 0; i < 32; ++i) {
    const NodeId parent = i % 3;
    const LinkResult l = left.Link(left_nodes[parent]);
    const LinkResult r = right.Link(right_nodes[parent]);
    ASSERT_EQ(l.node, r.node);
    ASSERT_EQ(l.incarnation, r.incarnation);
    left_nodes.push_back(l.node);
    right_nodes.push_back(r.node);
    left.ApplyPathMax(l.node, Lease(100 + i * 7, 1, i + 1));
    right.ApplyPathMax(r.node, Lease(100 + i * 7, 1, i + 1));
  }
  for (std::size_t i = 0; i < left_nodes.size(); ++i) {
    ExpectCover(left.PointQuery(left_nodes[i]), right.PointQuery(right_nodes[i]));
    EXPECT_EQ(left.LongestAlivePrefix(left_nodes[i], 150),
              right.LongestAlivePrefix(right_nodes[i], 150));
  }
}

TEST(CoverageIndex, ConcurrentReadersObserveImmutableView) {
  CoverageIndex index;
  std::vector<NodeId> chain{index.root()};
  for (int i = 0; i < 32; ++i) {
    chain.push_back(index.Link(chain.back()).node);
  }
  index.ApplyPathMax(chain[16], Lease(1000, 1, 1));
  const std::size_t expected_depth = index.LongestAlivePrefix(chain.back(), 100);
  std::atomic<int> failures{0};
  std::atomic<bool> start{false};
  std::vector<std::thread> readers;
  for (int thread = 0; thread < 4; ++thread) {
    readers.emplace_back([&] {
      while (!start.load(std::memory_order_acquire)) {
      }
      for (int i = 0; i < 500; ++i) {
        if (index.LongestAlivePrefix(chain.back(), 100) != expected_depth ||
            index.PointQuery(chain[4]).lease_id != 1) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  start.store(true, std::memory_order_release);
  for (auto& reader : readers) {
    reader.join();
  }
  EXPECT_EQ(failures.load(), 0);
  EXPECT_EQ(expected_depth, 17);
}

}  // namespace
}  // namespace dfkv::cyclestore
