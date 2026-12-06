#include "transport/rdma_protocol.h"

#include <limits>

#include <gtest/gtest.h>

namespace dfkv::rdma {

TEST(RdmaProtocol, ProbeRoundTrip) {
  char frame[kDevNameBytes];
  EncodeDevFrame(kV2ProbeDevice, 4u << 20, frame, kDevProtoV2);
  EXPECT_TRUE(IsV2Probe(frame));

  char reply[kV2ProbeReplyBytes];
  EncodeV2ProbeReply(reply);
  EXPECT_TRUE(ParseV2ProbeReply(reply));
  EXPECT_TRUE(V2ProbeSupportsWriterRetirement(reply));
  EXPECT_TRUE(V2ProbeSupportsDynamicOnly(reply));
  EXPECT_TRUE(V2ProbeSupportsDynamicPull(reply));
  EXPECT_TRUE(V2ProbeSupportsPullRead(reply));
  EXPECT_TRUE(V2ProbeSupportsLeasedPut(reply));

  // Old reserved bytes and old dynamic-capable servers remain valid probes,
  // but cannot satisfy the new dynamic-only client's contract.
  EncodeV2ProbeReply(reply, /*capabilities=*/0);
  EXPECT_TRUE(ParseV2ProbeReply(reply));
  EXPECT_FALSE(V2ProbeSupportsWriterRetirement(reply));
  EXPECT_FALSE(V2ProbeSupportsDynamicOnly(reply));
  EncodeV2ProbeReply(reply, kV2ProbeCapWriterRetirement |
                           kV2ProbeCapPullRead | kV2ProbeCapDynamicPull);
  EXPECT_TRUE(ParseV2ProbeReply(reply));
  EXPECT_FALSE(V2ProbeSupportsDynamicOnly(reply));
  EXPECT_TRUE(V2ProbeSupportsDynamicPull(reply));

  reply[4] = 1;
  EXPECT_FALSE(ParseV2ProbeReply(reply));
  EXPECT_FALSE(V2ProbeSupportsWriterRetirement(reply));
}

TEST(RdmaProtocol, ProbeReplyAdvertisesServerMaxMsg) {
  char reply[kV2ProbeReplyBytes];
  // An older server leaves bytes 6-7 zero: nothing advertised.
  EncodeV2ProbeReply(reply);
  EXPECT_EQ(ParseV2ProbeServerMaxMsg(reply), 0u);
  EXPECT_EQ(reply[6], 0);
  EXPECT_EQ(reply[7], 0);

  const uint8_t caps = kV2ProbeCapWriterRetirement | kV2ProbeCapPullRead |
                       kV2ProbeCapLeasedPut | kV2ProbeCapDynamicPull |
                       kV2ProbeCapDynamicOnly;
  EncodeV2ProbeReply(reply, caps, 64ull << 20);
  EXPECT_TRUE(ParseV2ProbeReply(reply));
  EXPECT_EQ(ParseV2ProbeCapabilities(reply), caps);
  EXPECT_EQ(ParseV2ProbeServerMaxMsg(reply), 64ull << 20);
  EncodeV2ProbeReply(reply, caps, 32ull << 20);
  EXPECT_EQ(ParseV2ProbeServerMaxMsg(reply), 32ull << 20);

  // Rounded down to the unit, so the client never assumes more than the
  // server takes; below one unit is indistinguishable from "not advertised".
  EncodeV2ProbeReply(reply, caps, (256ull << 10) + 4096);
  EXPECT_EQ(ParseV2ProbeServerMaxMsg(reply), 256ull << 10);
  EncodeV2ProbeReply(reply, caps, kV2ProbeMaxMsgUnit - 1);
  EXPECT_EQ(ParseV2ProbeServerMaxMsg(reply), 0u);

  // Saturates instead of wrapping.
  EncodeV2ProbeReply(reply, caps, 1ull << 40);
  EXPECT_EQ(ParseV2ProbeServerMaxMsg(reply), 0xFFFFull * kV2ProbeMaxMsgUnit);

  // An invalid reply advertises nothing.
  EncodeV2ProbeReply(reply, caps, 64ull << 20);
  reply[4] = 1;
  EXPECT_EQ(ParseV2ProbeServerMaxMsg(reply), 0u);
}

TEST(RdmaProtocol, DynamicOnlyAndLegacyDynamicHaveExactReadinessSizes) {
  const RecvSegmentInfo expected{0x12345000, 0xAABBCCDD, 4u << 20};
  char wire[kV2RetirementReadinessBytes];
  const size_t bytes = EncodeV2DynamicOnlyReadiness(expected, wire);
  EXPECT_EQ(kV2DynamicOnlyReadinessBytes, 25u);
  EXPECT_EQ(bytes, 25u);
  RecvSegmentInfo actual;
  EXPECT_TRUE(DecodeV2DynamicOnlyReadiness(wire, bytes, &actual));
  EXPECT_EQ(actual.base_addr, expected.base_addr);
  EXPECT_EQ(actual.rkey, expected.rkey);
  EXPECT_EQ(actual.slot_size, expected.slot_size);
  EXPECT_FALSE(DecodeV2DynamicOnlyReadiness(wire, bytes - 1, &actual));
  EXPECT_FALSE(DecodeV2DynamicOnlyReadiness(wire, bytes + 1, &actual));

  constexpr uint64_t legacy_token = 0x123456789ABCDEF0ull;
  const size_t old_bytes = EncodeV2Readiness(expected, legacy_token, wire);
  EXPECT_EQ(old_bytes, 33u);
  uint64_t token = 0;
  EXPECT_TRUE(DecodeV2Readiness(wire, old_bytes, &actual, &token));
  EXPECT_EQ(token, legacy_token);
  EXPECT_FALSE(DecodeV2DynamicOnlyReadiness(wire, old_bytes, &actual));
  net::PutU64(wire + kV2DynamicOnlyReadinessBytes, 0);
  EXPECT_FALSE(DecodeV2Readiness(wire, old_bytes, &actual, &token));
}

TEST(RdmaProtocol, DynamicOnlyRequestIsMaskedFromPayloadGeometry) {
  char frame[kDevNameBytes];
  constexpr uint64_t size = 65536;
  EncodeDevFrame("", size | kDevFrameRequestDynamicOnly |
                         kDevFrameRequestDynamicPull |
                         kDevFrameRequestPullRead |
                         kDevFrameRequestLeasedPut, frame);
  EXPECT_TRUE(DevFrameRequestsDynamicOnly(frame));
  EXPECT_TRUE(DevFrameRequestsDynamicPull(frame));
  EXPECT_TRUE(DevFrameRequestsPullRead(frame));
  EXPECT_TRUE(DevFrameRequestsLeasedPut(frame));
  EXPECT_FALSE(DevFrameRequestsWriterRetirement(frame));
  EXPECT_EQ(ParseDevFrameMaxBlock(frame), size);
}

TEST(RdmaProtocol, SlotGeometryKeepsPayloadAligned) {
  const size_t slot = V2SlotSize(4u << 20);
  ASSERT_NE(slot, 0u);
  EXPECT_EQ(slot % kV2DataOffset, 0u);
  EXPECT_GE(slot - kV2DataOffset, 4u << 20);
  EXPECT_EQ(kV2PutPrefixOffset + kReqPrefix, kV2DataOffset);
}

TEST(RdmaProtocol, ReceiveSegmentMustFitOneAdvertisedSlot) {
  constexpr uint64_t max_block = 4u << 20;
  const size_t slot = V2SlotSize(max_block);
  ASSERT_NE(slot, 0u);
  EXPECT_FALSE(V2RecvSegmentFitsOneSlot(slot - 1, max_block));
  EXPECT_TRUE(V2RecvSegmentFitsOneSlot(slot, max_block));
  EXPECT_TRUE(V2RecvSegmentFitsOneSlot(slot + kV2DataOffset, max_block));
  EXPECT_FALSE(V2RecvSegmentFitsOneSlot(
      std::numeric_limits<size_t>::max(),
      std::numeric_limits<uint64_t>::max()));
}

TEST(RdmaProtocol, MembersControlResponseHasExactBoundedCapacity) {
  EXPECT_EQ(kV2ControlResponseMax, 32u << 10);
  EXPECT_EQ(kV2ControlCap, kRespPrefix + (32u << 10));

  char response[kRespPrefix];
  Status status = Status::kInvalid;
  uint64_t data_len = 0;
  EncodeRespVersion(response, kNativeProtoRdmaV2, Status::kOk,
                    kV2ControlResponseMax);
  EXPECT_TRUE(DecodeRespVersion(response, kNativeProtoRdmaV2, &status,
                                &data_len, kV2ControlResponseMax));
  EXPECT_EQ(status, Status::kOk);
  EXPECT_EQ(data_len, kV2ControlResponseMax);

  EncodeRespVersion(response, kNativeProtoRdmaV2, Status::kOk,
                    kV2ControlResponseMax + 1);
  EXPECT_FALSE(DecodeRespVersion(response, kNativeProtoRdmaV2, &status,
                                 &data_len, kV2ControlResponseMax));
}

TEST(RdmaProtocol, PutCompletionMustCoverExactFrame) {
  const size_t slot = V2SlotSize(4u << 20);
  ASSERT_NE(slot, 0u);
  constexpr uint64_t payload = 64u << 10;
  const uint32_t frame = static_cast<uint32_t>(kReqPrefix + payload);
  EXPECT_TRUE(V2PutCompletionCoversFrame(frame, payload, slot));
  EXPECT_FALSE(V2PutCompletionCoversFrame(frame - 1, payload, slot));
  EXPECT_FALSE(V2PutCompletionCoversFrame(frame + 1, payload, slot));
  EXPECT_FALSE(V2PutCompletionCoversFrame(
      static_cast<uint32_t>(kReqPrefix - 1), payload, slot));
  EXPECT_FALSE(V2PutCompletionCoversFrame(
      frame, static_cast<uint64_t>(slot), slot));
  EXPECT_TRUE(V2PutCompletionIsValid(
      /*is_rdma_write_with_imm=*/true, /*has_immediate=*/true, frame,
      payload, payload, slot));
  EXPECT_FALSE(V2PutCompletionIsValid(
      /*is_rdma_write_with_imm=*/false, /*has_immediate=*/true, frame,
      payload, payload, slot));  // SEND_WITH_IMM is not a shared-slot write
  EXPECT_FALSE(V2PutCompletionIsValid(
      /*is_rdma_write_with_imm=*/true, /*has_immediate=*/false, frame,
      payload, payload, slot));
  EXPECT_FALSE(V2PutCompletionIsValid(
      /*is_rdma_write_with_imm=*/true, /*has_immediate=*/true, frame,
      payload, payload - 1, slot));  // alignment padding is not logical capacity
}

TEST(RdmaProtocol, SegmentInfoRoundTripAndValidation) {
  const RecvSegmentInfo expected{0x12345000, 0xAABBCCDD, 4u << 20};
  char frame[kRecvSegmentInfoBytes];
  EncodeRecvSegmentInfo(expected, frame);
  RecvSegmentInfo actual;
  ASSERT_TRUE(DecodeRecvSegmentInfo(frame, &actual));
  EXPECT_EQ(actual.base_addr, expected.base_addr);
  EXPECT_EQ(actual.rkey, expected.rkey);
  EXPECT_EQ(actual.slot_size, expected.slot_size);

  frame[0] = 0;
  EXPECT_FALSE(DecodeRecvSegmentInfo(frame, &actual));
}

}  // namespace dfkv::rdma
