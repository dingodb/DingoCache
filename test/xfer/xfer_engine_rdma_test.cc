// Peer transfer engine over real verbs (Soft-RoCE in CI, mlx5 on GPU hosts).
// Host memory only: the CUDA IPC path is exercised by dfkv_xfer_bench.
#include <infiniband/verbs.h>
#include <stdlib.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "transport/rdma_transport.h"
#include "xfer/xfer_engine.h"

namespace dfkv::xfer {
namespace {

std::vector<std::string> Rails() {
  std::vector<std::string> out;
  if (const char* env = std::getenv("DFKV_RDMA_DEV")) {
    std::string s(env);
    size_t start = 0;
    while (start < s.size()) {
      size_t comma = s.find(',', start);
      std::string part = s.substr(start, comma == std::string::npos ? std::string::npos
                                                                   : comma - start);
      if (!part.empty()) out.push_back(part);
      start = comma == std::string::npos ? s.size() : comma + 1;
    }
    return out;
  }
  int n = 0;
  ibv_device** list = ibv_get_device_list(&n);
  if (list != nullptr && n > 0) out.push_back(ibv_get_device_name(list[0]));
  if (list != nullptr) ibv_free_device_list(list);
  return out;
}

std::unique_ptr<Engine> Make(const std::string& rails, size_t qps = 2, size_t slice = 64 << 10,
                             size_t lanes = 8, int timeout_ms = 10000) {
  EngineOptions o;
  o.rails = {rails};
  o.qps_per_rail = qps;
  o.slice_bytes = slice;
  o.max_lanes = lanes;
  o.timeout_ms = timeout_ms;
  o.enable_ipc = false;
  std::string err;
  auto e = Engine::Create(o, &err);
  EXPECT_TRUE(e) << err;
  return e;
}

struct Buf {
  explicit Buf(size_t n) : size(n) {
    void* p = nullptr;
    EXPECT_EQ(posix_memalign(&p, 4096, n), 0);
    std::memset(p, 0, n);
    data = static_cast<uint8_t*>(p);
  }
  ~Buf() { free(data); }
  uint64_t addr(size_t off = 0) const { return reinterpret_cast<uint64_t>(data + off); }
  uint8_t* data;
  size_t size;
};

class XferEngineRdma : public ::testing::Test {
 protected:
  void SetUp() override {
    rails_ = Rails();
    if (rails_.empty()) GTEST_SKIP() << "no RDMA device";
    // A device can be listed yet unusable (e.g. a cloud VF with a small
    // RLIMIT_MEMLOCK, where ibv_reg_mr fails with ENOMEM); skip there as the
    // transport's RDMA tests do.
    if (!RdmaTransport::Available()) GTEST_SKIP() << "no usable RDMA device";
    first_ = rails_[0];
  }
  std::vector<std::string> rails_;
  std::string first_;
};

TEST_F(XferEngineRdma, MixedRangesArriveExactly) {
  auto target = Make(first_);
  auto init = Make(first_);
  ASSERT_TRUE(target && init);
  const size_t n = 16 << 20;
  Buf src(n), dst(n);
  for (size_t i = 0; i < n; ++i) src.data[i] = static_cast<uint8_t>(i * 7 + 3);
  ASSERT_EQ(target->Register(dst.addr(), n), 0);
  ASSERT_EQ(init->Register(src.addr(), n), 0);
  // Odd sizes, one range far above the slice size, given in reverse order,
  // and a scatter: source order differs from destination order.
  std::vector<uint64_t> s, d, l;
  size_t off = 0, k = 0;
  while (off < n) {
    size_t len = k % 5 == 0 ? (1 << 20) + 17 : 1 + (k * 4099) % 70000;
    len = std::min(len, n - off);
    s.push_back(src.addr(off));
    l.push_back(len);
    off += len;
    ++k;
  }
  // Destination: same offsets, so every byte must land at its own index.
  for (size_t i = 0; i < s.size(); ++i) d.push_back(dst.addr(s[i] - src.addr()));
  std::reverse(s.begin(), s.end());
  std::reverse(d.begin(), d.end());
  std::reverse(l.begin(), l.end());
  ASSERT_EQ(init->BatchWrite(target->session_id(), s.data(), d.data(), l.data(), s.size()), 0);
  EXPECT_EQ(std::memcmp(src.data, dst.data, n), 0);
  const EngineStats st = init->Stats();
  EXPECT_EQ(st.rdma_bytes, n);
  EXPECT_EQ(st.failures, 0u);
}

TEST_F(XferEngineRdma, UnregisteredDestinationFailsAndLateRegistrationIsSeen) {
  auto target = Make(first_);
  auto init = Make(first_);
  ASSERT_TRUE(target && init);
  Buf src(1 << 20), a(1 << 20), b(1 << 20);
  std::memset(src.data, 0x42, src.size);
  ASSERT_EQ(init->Register(src.addr(), src.size), 0);
  ASSERT_EQ(target->Register(a.addr(), a.size), 0);
  uint64_t s = src.addr(), d = a.addr(), l = 4096;
  ASSERT_EQ(init->BatchWrite(target->session_id(), &s, &d, &l, 1), 0);
  // b is not registered yet: refused without touching it.
  d = b.addr();
  EXPECT_NE(init->BatchWrite(target->session_id(), &s, &d, &l, 1), 0);
  EXPECT_EQ(b.data[0], 0);
  // Registered after the session cached the region table: refreshed on miss.
  ASSERT_EQ(target->Register(b.addr(), b.size), 0);
  EXPECT_EQ(init->BatchWrite(target->session_id(), &s, &d, &l, 1), 0);
  EXPECT_EQ(b.data[4095], 0x42);
  // A source that is not registered locally is refused too.
  Buf other(4096);
  s = other.addr();
  EXPECT_NE(init->BatchWrite(target->session_id(), &s, &d, &l, 1), 0);
}

TEST_F(XferEngineRdma, ConcurrentCallersShareTheSessionSafely) {
  auto target = Make(first_);
  auto init = Make(first_, /*qps=*/2, /*slice=*/32 << 10, /*lanes=*/4);
  ASSERT_TRUE(target && init);
  const size_t per = 4 << 20, threads = 8;
  Buf src(per * threads), dst(per * threads);
  for (size_t i = 0; i < src.size; ++i) src.data[i] = static_cast<uint8_t>(i ^ (i >> 9));
  ASSERT_EQ(target->Register(dst.addr(), dst.size), 0);
  ASSERT_EQ(init->Register(src.addr(), src.size), 0);
  std::atomic<int> failures{0};
  std::vector<std::thread> ws;
  for (size_t t = 0; t < threads; ++t) {
    ws.emplace_back([&, t] {
      for (int round = 0; round < 20; ++round) {
        std::vector<uint64_t> s, d, l;
        for (size_t off = 0; off < per; off += 64 << 10) {
          s.push_back(src.addr(t * per + off));
          d.push_back(dst.addr(t * per + off));
          l.push_back(48 << 10);  // gaps keep ranges apart
        }
        if (init->BatchWrite(target->session_id(), s.data(), d.data(), l.data(), s.size()) != 0) {
          failures.fetch_add(1);
        }
      }
    });
  }
  for (auto& w : ws) w.join();
  EXPECT_EQ(failures.load(), 0);
  for (size_t t = 0; t < threads; ++t) {
    for (size_t off = 0; off < per; off += 64 << 10) {
      const size_t at = t * per + off;
      ASSERT_EQ(std::memcmp(src.data + at, dst.data + at, 48 << 10), 0) << at;
      ASSERT_EQ(dst.data[at + (48 << 10)], 0) << "gap written at " << at;
    }
  }
  EXPECT_LE(init->Stats().lanes, 4u);
}

TEST_F(XferEngineRdma, ProbeAndPeerRestart) {
  auto init = Make(first_, 2, 64 << 10, 8, /*timeout_ms=*/3000);
  ASSERT_TRUE(init);
  Buf src(1 << 20), dst(1 << 20);
  std::memset(src.data, 0x5a, src.size);
  ASSERT_EQ(init->Register(src.addr(), src.size), 0);
  std::string peer;
  {
    auto target = Make(first_);
    ASSERT_TRUE(target);
    ASSERT_EQ(target->Register(dst.addr(), dst.size), 0);
    peer = target->session_id();
    EXPECT_EQ(init->Probe(peer), 0);
    uint64_t s = src.addr(), d = dst.addr(), l = src.size;
    ASSERT_EQ(init->BatchWrite(peer, &s, &d, &l, 1), 0);
  }
  // The peer is gone: writes and probes fail instead of hanging.
  uint64_t s = src.addr(), d = dst.addr(), l = 4096;
  EXPECT_NE(init->BatchWrite(peer, &s, &d, &l, 1), 0);
  EXPECT_NE(init->Probe(peer), 0);
  // A new peer (new session id) is reachable from the same engine.
  auto target2 = Make(first_);
  ASSERT_TRUE(target2);
  Buf dst2(1 << 20);
  ASSERT_EQ(target2->Register(dst2.addr(), dst2.size), 0);
  d = dst2.addr();
  EXPECT_EQ(init->BatchWrite(target2->session_id(), &s, &d, &l, 1), 0);
  EXPECT_EQ(dst2.data[100], 0x5a);
}

TEST_F(XferEngineRdma, PeerReRegistrationIsPickedUpWithoutFailing) {
  auto target = Make(first_);
  auto init = Make(first_);
  ASSERT_TRUE(target && init);
  Buf src(1 << 20), dst(1 << 20);
  std::memset(src.data, 0x11, src.size);
  ASSERT_EQ(init->Register(src.addr(), src.size), 0);
  ASSERT_EQ(target->Register(dst.addr(), 512 << 10), 0);
  uint64_t s = src.addr(), d = dst.addr(), l = 4096;
  ASSERT_EQ(init->BatchWrite(target->session_id(), &s, &d, &l, 1), 0);
  // Same base, new length: the old MR (and rkey) is gone at the target.
  ASSERT_EQ(target->Register(dst.addr(), dst.size), 0);
  std::memset(src.data, 0x22, src.size);
  l = src.size;
  EXPECT_EQ(init->BatchWrite(target->session_id(), &s, &d, &l, 1), 0);
  EXPECT_EQ(dst.data[dst.size - 1], 0x22);
  EXPECT_EQ(init->Stats().failures, 0u);
}

TEST_F(XferEngineRdma, RailListToleratesSpacesAndZeroLanes) {
  EngineOptions o;
  o.rails = {" " + first_ + " , "};
  o.max_lanes = 0;  // clamped to 1
  o.enable_ipc = false;
  std::string err;
  auto init = Engine::Create(o, &err);
  ASSERT_TRUE(init) << err;
  auto target = Make(first_);
  ASSERT_TRUE(target);
  Buf src(1 << 20), dst(1 << 20);
  std::memset(src.data, 0x33, src.size);
  ASSERT_EQ(init->Register(src.addr(), src.size), 0);
  ASSERT_EQ(target->Register(dst.addr(), dst.size), 0);
  std::vector<std::thread> ws;
  std::atomic<int> failures{0};
  for (int t = 0; t < 4; ++t) {
    ws.emplace_back([&, t] {
      uint64_t s = src.addr(t * 4096), d = dst.addr(t * 4096), l = 4096;
      for (int i = 0; i < 50; ++i) {
        if (init->BatchWrite(target->session_id(), &s, &d, &l, 1) != 0) failures.fetch_add(1);
      }
    });
  }
  for (auto& w : ws) w.join();
  EXPECT_EQ(failures.load(), 0);
  EXPECT_EQ(init->Stats().lanes, 1u);
  EXPECT_EQ(dst.data[4 * 4096 - 1], 0x33);
}

TEST_F(XferEngineRdma, TwoRailsStripeEveryRail) {
  if (rails_.size() < 2) GTEST_SKIP() << "needs two rails in DFKV_RDMA_DEV";
  const std::string both = rails_[0] + "," + rails_[1];
  auto target = Make(both);
  auto init = Make(both, 1, 16 << 10);
  ASSERT_TRUE(target && init);
  const size_t n = 8 << 20;
  Buf src(n), dst(n);
  for (size_t i = 0; i < n; ++i) src.data[i] = static_cast<uint8_t>(i * 13);
  ASSERT_EQ(target->Register(dst.addr(), n), 0);
  ASSERT_EQ(init->Register(src.addr(), n), 0);
  uint64_t s = src.addr(), d = dst.addr(), l = n;
  ASSERT_EQ(init->BatchWrite(target->session_id(), &s, &d, &l, 1), 0);
  EXPECT_EQ(std::memcmp(src.data, dst.data, n), 0);
  EXPECT_EQ(init->Stats().rdma_writes, n / (16 << 10));
}

// Allocates and frees QPs on the device that is behind until both devices
// hand out the same next QP number (devices that number QPs sequentially,
// e.g. mlx5). Best effort: returns false if they never meet.
bool AlignNextQpNumbers(const std::string& a, const std::string& b) {
  int n = 0;
  ibv_device** list = ibv_get_device_list(&n);
  if (list == nullptr) return false;
  struct Dev {
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_cq* cq = nullptr;
  } dev[2];
  for (int i = 0; i < n; ++i) {
    const std::string name = ibv_get_device_name(list[i]);
    if (name == a && dev[0].ctx == nullptr) dev[0].ctx = ibv_open_device(list[i]);
    else if (name == b && dev[1].ctx == nullptr) dev[1].ctx = ibv_open_device(list[i]);
  }
  ibv_free_device_list(list);
  bool ok = dev[0].ctx != nullptr && dev[1].ctx != nullptr;
  for (Dev& d : dev) {
    if (!ok) break;
    d.pd = ibv_alloc_pd(d.ctx);
    d.cq = ibv_create_cq(d.ctx, 4, nullptr, nullptr, 0);
    ok = d.pd != nullptr && d.cq != nullptr;
  }
  auto next = [&](Dev& d) -> uint32_t {  // the number the device just handed out
    ibv_qp_init_attr ia{};
    ia.send_cq = d.cq;
    ia.recv_cq = d.cq;
    ia.qp_type = IBV_QPT_RC;
    ia.cap.max_send_wr = ia.cap.max_recv_wr = ia.cap.max_send_sge = ia.cap.max_recv_sge = 1;
    ibv_qp* qp = ibv_create_qp(d.pd, &ia);
    if (qp == nullptr) return 0;
    const uint32_t qpn = qp->qp_num;
    ibv_destroy_qp(qp);
    return qpn;
  };
  bool met = false;
  if (ok) {
    uint32_t qa = next(dev[0]), qb = next(dev[1]);
    for (int i = 0; i < 100000 && qa != 0 && qb != 0 && qa != qb; ++i) {
      if (qa < qb) qa = next(dev[0]);
      else qb = next(dev[1]);
    }
    met = qa != 0 && qa == qb;
  }
  for (Dev& d : dev) {
    if (d.cq != nullptr) ibv_destroy_cq(d.cq);
    if (d.pd != nullptr) ibv_dealloc_pd(d.pd);
    if (d.ctx != nullptr) ibv_close_device(d.ctx);
  }
  return met;
}

// Several local rails over one reused lane: QP numbers are unique per device
// only, so two QPs of the lane may share one (forced here where the devices
// allow). Every completion must still credit its own QP, or a QP's send queue
// fills up over the calls and the lane stalls until the timeout.
TEST_F(XferEngineRdma, SharedQpNumbersAcrossRailsKeepTheLaneHealthy) {
  if (rails_.size() < 2) GTEST_SKIP() << "needs two rails in DFKV_RDMA_DEV";
  const std::string both = rails_[0] + "," + rails_[1];
  auto target = Make(both);
  auto init = Make(both, /*qps=*/2, /*slice=*/4 << 10, /*lanes=*/1, /*timeout_ms=*/5000);
  ASSERT_TRUE(target && init);
  const size_t n = 1 << 20;
  Buf src(n), dst(n);
  ASSERT_EQ(target->Register(dst.addr(), n), 0);
  ASSERT_EQ(init->Register(src.addr(), n), 0);
  // The lane is created by the first write: its first QP on each rail then
  // gets the same number.
  if (!AlignNextQpNumbers(rails_[0], rails_[1])) {
    std::printf("note: QP numbers of %s and %s not aligned\n", rails_[0].c_str(),
                rails_[1].c_str());
  }
  // 256 slices a call; 200 calls post far more WRs than one send queue holds.
  for (int round = 0; round < 200; ++round) {
    for (size_t i = 0; i < n; i += 4096) src.data[i] = static_cast<uint8_t>(round + i / 4096);
    uint64_t s = src.addr(), d = dst.addr(), l = n;
    ASSERT_EQ(init->BatchWrite(target->session_id(), &s, &d, &l, 1), 0) << "round " << round;
    ASSERT_EQ(std::memcmp(src.data, dst.data, n), 0) << "round " << round;
  }
  EXPECT_EQ(init->Stats().lanes, 1u);
}

}  // namespace
}  // namespace dfkv::xfer
