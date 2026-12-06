#include "xfer/xfer_wire.h"

#include <gtest/gtest.h>

namespace dfkv::xfer {

TEST(XferWire, HelloAckRoundTrip) {
  Identity id{"host-a/boot-1", 4242};
  RailInfo r0;
  r0.name = "mlx5_0";
  r0.lid = 17;
  RailInfo r1;
  r1.name = "mlx5_1";
  r1.gid[15] = 9;
  WireWriter w;
  EncodeHelloAck(id, {r0, r1}, &w);
  WireReader r(w.bytes().data(), w.bytes().size());
  Identity got;
  std::vector<RailInfo> rails;
  ASSERT_TRUE(DecodeHelloAck(&r, &got, &rails));
  EXPECT_EQ(got.host_key, id.host_key);
  EXPECT_EQ(got.pid, 4242u);
  ASSERT_EQ(rails.size(), 2u);
  EXPECT_EQ(rails[0].name, "mlx5_0");
  EXPECT_EQ(rails[0].lid, 17);
  EXPECT_EQ(rails[1].gid[15], 9);
}

TEST(XferWire, IdentityRejectsWrongMagicOrVersion) {
  WireWriter w;
  w.U32(kWireMagic ^ 1);
  w.U16(kWireVersion);
  w.Str("h");
  w.U32(1);
  WireReader r(w.bytes().data(), w.bytes().size());
  Identity id;
  EXPECT_FALSE(DecodeIdentity(&r, &id));
  WireWriter v;
  v.U32(kWireMagic);
  v.U16(kWireVersion + 1);
  v.Str("h");
  v.U32(1);
  WireReader rv(v.bytes().data(), v.bytes().size());
  EXPECT_FALSE(DecodeIdentity(&rv, &id));
}

TEST(XferWire, ConnectLaneRoundTripAndTruncation) {
  ConnectLane m;
  LanePair p;
  p.initiator_rail = 1;
  p.target_rail = 0;
  p.initiator.name = "mlx5_4";
  p.initiator.lid = 3;
  p.qps = {{100, 7}, {101, 8}};
  m.pairs = {p, p};
  WireWriter w;
  EncodeConnectLane(m, &w);
  WireReader r(w.bytes().data(), w.bytes().size());
  ConnectLane got;
  ASSERT_TRUE(DecodeConnectLane(&r, &got));
  ASSERT_EQ(got.pairs.size(), 2u);
  EXPECT_EQ(got.pairs[1].initiator_rail, 1);
  EXPECT_EQ(got.pairs[1].qps[1].qpn, 101u);
  EXPECT_EQ(got.pairs[1].qps[1].psn, 8u);
  for (size_t cut = 0; cut < w.bytes().size(); ++cut) {
    WireReader t(w.bytes().data(), cut);
    ConnectLane bad;
    EXPECT_FALSE(DecodeConnectLane(&t, &bad)) << cut;
  }
  ConnectLaneAck ack;
  ack.lane_id = 5;
  ack.qps = {{{1, 2}}, {{3, 4}}};
  WireWriter wa;
  EncodeConnectLaneAck(ack, &wa);
  WireReader ra(wa.bytes().data(), wa.bytes().size());
  ConnectLaneAck gota;
  ASSERT_TRUE(DecodeConnectLaneAck(&ra, &gota));
  EXPECT_EQ(gota.lane_id, 5u);
  EXPECT_EQ(gota.qps[1][0].qpn, 3u);
}

TEST(XferWire, RegionsRoundTrip) {
  RegionInfo a;
  a.base = 0x7f0000000000ull;
  a.len = 1ull << 30;
  a.rkeys = {11, 22};
  a.is_device = 1;
  a.ipc_capable = 1;
  a.alloc_base = 0x7effff000000ull;
  a.ipc_handle[0] = 0xab;
  a.ipc_handle[63] = 0xcd;
  a.uuid[3] = 0x11;
  RegionInfo b;
  b.base = 4096;
  b.len = 8192;
  b.rkeys = {33};
  WireWriter w;
  EncodeRegions({a, b}, &w);
  WireReader r(w.bytes().data(), w.bytes().size());
  std::vector<RegionInfo> got;
  ASSERT_TRUE(DecodeRegions(&r, &got));
  ASSERT_EQ(got.size(), 2u);
  EXPECT_EQ(got[0].base, a.base);
  EXPECT_EQ(got[0].rkeys, a.rkeys);
  EXPECT_EQ(got[0].alloc_base, a.alloc_base);
  EXPECT_EQ(got[0].ipc_handle[63], 0xcd);
  EXPECT_EQ(got[0].uuid[3], 0x11);
  EXPECT_EQ(got[1].rkeys, b.rkeys);
  EXPECT_EQ(got[1].is_device, 0);
}

TEST(XferWire, CoalesceMergesOnlyWhenBothSidesContinue) {
  // Out of order; 0+100 and 100+50 continue on both sides; 150+10 continues
  // the source but not the destination.
  std::vector<Range> in = {{100, 1100, 50}, {0, 1000, 100}, {150, 5000, 10}, {300, 2000, 0}};
  std::vector<Range> out = CoalesceRanges(in);
  ASSERT_EQ(out.size(), 2u);
  EXPECT_EQ(out[0].src, 0u);
  EXPECT_EQ(out[0].dst, 1000u);
  EXPECT_EQ(out[0].len, 150u);
  EXPECT_EQ(out[1].src, 150u);
  EXPECT_EQ(out[1].dst, 5000u);
  EXPECT_TRUE(CoalesceRanges({}).empty());
}

}  // namespace dfkv::xfer
