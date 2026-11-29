// TRN-14 PR-A verbs-free codec and negotiation tests. No live handshake,
// RDMA device, server lifecycle, release ACK, or performance claim is made.
#include "transport/rdma_protocol.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>

#include <gtest/gtest.h>

namespace dfkv::rdma {
namespace {

constexpr uint64_t kValueLen = 0x0102030405060708ull;
constexpr uint64_t kReadyGeneration = 0x1112131415161718ull;
constexpr uint64_t kPreviousGeneration = 0x0f0e0d0c0b0a0908ull;
constexpr PullPrepareControl kExpected{9, kPreviousGeneration};

FusedPullPrepareResponse ReadyValue() {
  FusedPullPrepareResponse value;
  value.release_result = FusedPullReleaseResult::kAccepted;
  value.prepare_kind = FusedPullPrepareKind::kReady;
  value.previous_slot = kExpected.slot_index;
  value.previous_generation = kExpected.release_generation;
  value.prepare_status = Status::kOk;
  value.value_len = kValueLen;
  value.ready = DynamicPullReady{9, kReadyGeneration, 0x0102, kValueLen,
                                 0x2122232425262728ull, 0x31323334};
  return value;
}

FusedPullPrepareResponse RejectedValue() {
  FusedPullPrepareResponse value;
  value.release_result = FusedPullReleaseResult::kRejected;
  value.prepare_kind = FusedPullPrepareKind::kNotExecuted;
  value.previous_slot = kExpected.slot_index;
  value.previous_generation = kExpected.release_generation;
  return value;
}

FusedPullPrepareResponse StatusValue(Status status) {
  FusedPullPrepareResponse value = RejectedValue();
  value.release_result = FusedPullReleaseResult::kAccepted;
  value.prepare_kind = FusedPullPrepareKind::kStatusOnly;
  value.prepare_status = status;
  value.value_len = 0x44434241;  // current lookup metadata, not release metadata
  return value;
}

std::array<char, kFusedPullPrepareReadyResponseBytes> ReadyFrame() {
  std::array<char, kFusedPullPrepareReadyResponseBytes> wire{};
  EXPECT_EQ(EncodeFusedPullPrepareResponse(ReadyValue(), wire.data()),
            wire.size());
  return wire;
}

std::array<char, kFusedPullPrepareResponseBytes> RejectedFrame() {
  std::array<char, kFusedPullPrepareResponseBytes> wire{};
  EXPECT_EQ(EncodeFusedPullPrepareResponse(RejectedValue(), wire.data()),
            wire.size());
  return wire;
}

template <size_t N>
void ExpectReject(const std::array<char, N>& wire, size_t bytes,
                  const PullPrepareControl& expected, const char* label) {
  SCOPED_TRACE(label);
  FusedPullPrepareResponse out;
  out.previous_slot = 0xdeadbeef;
  EXPECT_FALSE(DecodeFusedPullPrepareResponse(wire.data(), bytes, expected,
                                              &out));
  EXPECT_EQ(out.previous_slot, 0xdeadbeef)
      << "failure must not publish a partially decoded result";
}

TEST(RdmaFusedProtocol, LegacyProbeAndPullFramesStayByteExact) {
  static_assert(kReqPrefix == 50 && kRespPrefix == 18);
  static_assert(kPullPrepareBytes == 16 && kDynamicPullReadyBytes == 48);
  static_assert(kDevFrameRequestFusedPullRelease == (uint64_t{1} << 56));
  static_assert(kV2ProbeCapFusedPullRelease == (1u << 7));
  static_assert(kV2ReadinessFusedPullRelease == (1u << 3));
  EXPECT_EQ(kDevFrameMaxBlockMask, 0x00ffffffffffffffull);

  char probe[kV2ProbeReplyBytes];
  EncodeV2ProbeReply(probe);
  constexpr std::array<uint8_t, kV2ProbeReplyBytes> expected_probe{
      0x44, 0x46, 0x56, 0x33, 0x02, 0x1f, 0x00, 0x00};
  EXPECT_EQ(std::memcmp(probe, expected_probe.data(), expected_probe.size()), 0);
  EXPECT_FALSE(V2ProbeSupportsFusedPullRelease(probe));

  std::array<char, kReqPrefix + kPullPrepareBytes> request{};
  const BlockKey key{0x1817161514131211ull, 0x2827262524232221ull,
                     0x0807060504030201ull};
  EncodeReqVersion(request.data(), kNativeProtoRdmaV2, WireOp::kPullRange, key,
                   0x3837363534333231ull, 0x4847464544434241ull,
                   kPullPrepareBytes);
  EncodePullPrepareControl({9, 0}, request.data() + kReqPrefix);
  constexpr std::array<uint8_t, kReqPrefix + kPullPrepareBytes> expected_req{
      0x08, 0x10,
      0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
      0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18,
      0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28,
      0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38,
      0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
      0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x50, 0x50, 0x52, 0x32, 0x09, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
  static_assert(expected_req.size() == 66);
  EXPECT_EQ(std::memcmp(request.data(), expected_req.data(), request.size()), 0);

  std::array<char, kRespPrefix + kDynamicPullReadyBytes> response{};
  EncodeRespVersion(response.data(), kNativeProtoRdmaV2, Status::kOk,
                    kDynamicPullReadyBytes, kValueLen);
  const DynamicPullReady ready = ReadyValue().ready;
  EncodeDynamicPullReady(ready, response.data() + kRespPrefix);
  constexpr std::array<uint8_t, kRespPrefix + kDynamicPullReadyBytes>
      expected_resp{
          0x08, 0x00,
          0x30, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
          0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
          0x44, 0x50, 0x52, 0x32, 0x09, 0x00, 0x00, 0x00,
          0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11,
          0x02, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
          0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
          0x28, 0x27, 0x26, 0x25, 0x24, 0x23, 0x22, 0x21,
          0x34, 0x33, 0x32, 0x31, 0x00, 0x00, 0x00, 0x00};
  static_assert(expected_resp.size() == 66);
  EXPECT_EQ(std::memcmp(response.data(), expected_resp.data(), response.size()),
            0);
  DynamicPullReady decoded;
  ASSERT_TRUE(DecodeDynamicPullReady(response.data() + kRespPrefix, &decoded));
  EXPECT_EQ(decoded.slot_generation, kReadyGeneration);

  // Existing PPR2 decoding still exposes a nonzero generation to the existing
  // server-side rejection path; PR-A neither rewrites nor accepts it here.
  net::PutU64(request.data() + kReqPrefix + 8, kPreviousGeneration);
  PullPrepareControl old_control;
  ASSERT_TRUE(DecodePullPrepareControl(request.data() + kReqPrefix,
                                       &old_control));
  EXPECT_EQ(old_control.release_generation, kPreviousGeneration);
}

TEST(RdmaFusedProtocol, NegotiationRequiresEveryExplicitPhase) {
  constexpr uint64_t max_block = 4u << 20;
  constexpr uint8_t old_caps = 0x7f;
  for (bool local : {false, true}) {
    for (bool peer : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "local=" << local << " peer=" << peer);
      char probe[kV2ProbeReplyBytes];
      EncodeV2ProbeReply(probe,
                         old_caps | (peer ? kV2ProbeCapFusedPullRelease : 0));
      EXPECT_EQ(V2ProbeSupportsFusedPullRelease(probe), peer);
      const uint64_t ask = V2FusedPullReleaseRequest(local, probe);
      const bool enabled = local && peer;
      EXPECT_EQ(ask, enabled ? kDevFrameRequestFusedPullRelease : 0);

      const uint64_t declaration =
          max_block | kDevFrameRequestWriterRetirement |
          kDevFrameRequestReadDepth | ask;
      char request[kDevNameBytes];
      EncodeDevFrame("ib0", declaration, request);
      EXPECT_EQ(ParseDevFrameCaps(request), declaration)
          << "unrelated capability bits must survive";
      EXPECT_EQ(ParseDevFrameMaxBlock(request), max_block);
      EXPECT_EQ(DevFrameRequestsFusedPullRelease(request), enabled);
      const uint8_t ack = V2FusedPullReleaseReadiness(local, request);
      EXPECT_EQ(ack, enabled ? kV2ReadinessFusedPullRelease : 0);
      const uint8_t readiness = static_cast<uint8_t>(
          1 | kV2ReadinessSessionFd | kV2ReadinessReadDepth | ack);
      EXPECT_EQ(V2FusedPullReleaseNegotiated(local, probe, request, readiness),
                enabled);
    }
  }

  char probe[kV2ProbeReplyBytes];
  EncodeV2ProbeReply(probe, old_caps | kV2ProbeCapFusedPullRelease);
  char request[kDevNameBytes];
  EncodeDevFrame("ib0", max_block | kDevFrameRequestFusedPullRelease, request);
  constexpr uint8_t all_readiness =
      1 | kV2ReadinessSessionFd | kV2ReadinessReadDepth |
      kV2ReadinessFusedPullRelease;
  EXPECT_FALSE(V2FusedPullReleaseNegotiated(false, probe, request,
                                            all_readiness));
  EXPECT_EQ(V2FusedPullReleaseReadiness(false, request), 0);

  char old_probe[kV2ProbeReplyBytes];
  EncodeV2ProbeReply(old_probe, old_caps);
  EXPECT_EQ(V2FusedPullReleaseRequest(true, old_probe), 0);
  EXPECT_FALSE(V2FusedPullReleaseNegotiated(true, old_probe, request,
                                            all_readiness));
  EXPECT_FALSE(V2FusedPullReleaseNegotiated(true, probe, request,
                                            kV2ReadinessFusedPullRelease));
  EXPECT_FALSE(V2FusedPullReleaseNegotiated(true, probe, request, 1));

  char no_request[kDevNameBytes];
  EncodeDevFrame("ib0", max_block, no_request);
  EXPECT_FALSE(V2FusedPullReleaseNegotiated(true, probe, no_request,
                                            all_readiness));
  probe[4] = 1;
  EXPECT_FALSE(V2ProbeSupportsFusedPullRelease(probe));
  EXPECT_EQ(V2FusedPullReleaseRequest(true, probe), 0);
  char malformed[kDevNameBytes];
  std::memset(malformed, 'z', sizeof(malformed));
  EXPECT_EQ(V2FusedPullReleaseReadiness(true, malformed), 0);
}

TEST(RdmaFusedProtocol, RejectedReleaseHasExactBytesAndStrictMaskedZeros) {
  const auto wire = RejectedFrame();
  EXPECT_EQ(wire.size(), 50u);
  constexpr std::array<uint8_t, kFusedPullPrepareResponseBytes> expected{
      0x08, 0x00,
      0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x46, 0x50, 0x52, 0x33, 0x02, 0x00, 0x00, 0x00,
      0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
      0x00, 0x00};
  EXPECT_EQ(std::memcmp(wire.data(), expected.data(), wire.size()), 0);
  FusedPullPrepareResponse decoded;
  ASSERT_TRUE(DecodeFusedPullPrepareResponse(wire.data(), wire.size(), kExpected,
                                             &decoded));
  EXPECT_EQ(decoded.release_result, FusedPullReleaseResult::kRejected);
  EXPECT_EQ(decoded.prepare_kind, FusedPullPrepareKind::kNotExecuted);
  EXPECT_EQ(decoded.prepare_status, Status::kOk);
  EXPECT_EQ(decoded.value_len, 0);
}

TEST(RdmaFusedProtocol, StatusOnlyKeepsCurrentLookupResultIndependent) {
  for (uint8_t raw = static_cast<uint8_t>(Status::kNotFound);
       raw <= static_cast<uint8_t>(Status::kInvalid); ++raw) {
    SCOPED_TRACE(::testing::Message() << "status=" << unsigned(raw));
    const auto expected_status = static_cast<Status>(raw);
    const auto value = StatusValue(expected_status);
    std::array<char, kFusedPullPrepareResponseBytes> wire{};
    ASSERT_EQ(EncodeFusedPullPrepareResponse(value, wire.data()), wire.size());
    FusedPullPrepareResponse decoded;
    ASSERT_TRUE(DecodeFusedPullPrepareResponse(wire.data(), wire.size(),
                                               kExpected, &decoded));
    EXPECT_EQ(decoded.release_result, FusedPullReleaseResult::kAccepted);
    EXPECT_EQ(decoded.prepare_kind, FusedPullPrepareKind::kStatusOnly);
    EXPECT_EQ(decoded.prepare_status, expected_status);
    EXPECT_EQ(decoded.value_len, value.value_len);
    EXPECT_EQ(static_cast<uint8_t>(wire[1]), 0)
        << "outer compound receipt is not the current business status";
  }
}

TEST(RdmaFusedProtocol, ReadyResponseHasExactNativeCodecLiteralBytes) {
  const auto wire = ReadyFrame();
  ASSERT_EQ(wire.size(), 98u);
  // Native-endian numeric encoding on the supported little-endian test host.
  // In particular, net::PutU32(kFusedPullPrepareMagic) spells ASCII FPR3.
  constexpr std::array<uint8_t, kFusedPullPrepareReadyResponseBytes> expected{
      0x08, 0x00,
      0x50, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
      0x46, 0x50, 0x52, 0x33, 0x01, 0x02, 0x00, 0x00,
      0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x44, 0x50, 0x52, 0x32, 0x09, 0x00, 0x00, 0x00,
      0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11,
      0x02, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
      0x28, 0x27, 0x26, 0x25, 0x24, 0x23, 0x22, 0x21,
      0x34, 0x33, 0x32, 0x31, 0x00, 0x00, 0x00, 0x00};
  EXPECT_EQ(std::memcmp(wire.data(), expected.data(), wire.size()), 0);
  FusedPullPrepareResponse decoded;
  ASSERT_TRUE(DecodeFusedPullPrepareResponse(wire.data(), wire.size(), kExpected,
                                             &decoded));
  EXPECT_EQ(decoded.release_result, FusedPullReleaseResult::kAccepted);
  EXPECT_EQ(decoded.prepare_kind, FusedPullPrepareKind::kReady);
  EXPECT_EQ(decoded.previous_generation, kPreviousGeneration);
  EXPECT_EQ(decoded.ready.slot_generation, kReadyGeneration);
  EXPECT_EQ(decoded.ready.data_len, 0x0102);
  EXPECT_EQ(decoded.ready.value_len, decoded.value_len);
}

TEST(RdmaFusedProtocol, ReadyMustNotReusePreviousGeneration) {
  auto value = ReadyValue();
  value.ready.slot_generation = kPreviousGeneration;
  std::array<char, kFusedPullPrepareReadyResponseBytes> encoded{};
  EXPECT_EQ(EncodeFusedPullPrepareResponse(value, encoded.data()), 0u)
      << "an accepted release must produce a distinct next grant identity";

  auto wire = ReadyFrame();
  net::PutU64(wire.data() + kRespPrefix + kFusedPullPrepareBodyBytes + 8,
              kPreviousGeneration);
  ExpectReject(wire, wire.size(), kExpected,
               "READY cannot reuse the retired generation");
}

TEST(RdmaFusedProtocol, WrongShapesLengthsAndOuterEnvelopeFailClosed) {
  const auto ready = ReadyFrame();
  for (size_t bytes : {0u, 1u, 17u, 18u, 19u, 31u, 49u, 50u,
                       51u, 65u, 66u, 79u, 80u, 81u, 97u}) {
    ExpectReject(ready, bytes, kExpected, "truncated/wrong READY shape");
  }
  std::array<char, 99> trailing{};
  std::memcpy(trailing.data(), ready.data(), ready.size());
  trailing.back() = 0x7f;
  ExpectReject(trailing, trailing.size(), kExpected, "trailing byte");

  auto bad = ready;
  bad[0] = 9;
  ExpectReject(bad, bad.size(), kExpected, "wrong outer version");
  bad = ready;
  bad[1] = 1;
  ExpectReject(bad, bad.size(), kExpected, "outer business error is not FPR3");
  bad = ready;
  bad[1] = 6;
  ExpectReject(bad, bad.size(), kExpected, "unknown outer status");
  for (uint64_t body : {uint64_t{0}, uint64_t{31}, uint64_t{33},
                        uint64_t{48}, uint64_t{81},
                        std::numeric_limits<uint64_t>::max()}) {
    bad = ready;
    net::PutU64(bad.data() + 2, body);
    ExpectReject(bad, bad.size(), kExpected, "declared body length mismatch");
  }

  const auto rejected = RejectedFrame();
  std::array<char, 51> rejected_trailing{};
  std::memcpy(rejected_trailing.data(), rejected.data(), rejected.size());
  ExpectReject(rejected_trailing, rejected_trailing.size(), kExpected,
               "kind 0 rejects all trailing bytes");

  std::array<char, kRespPrefix + kDynamicPullReadyBytes> old_ready{};
  EncodeRespVersion(old_ready.data(), kNativeProtoRdmaV2, Status::kOk,
                    kDynamicPullReadyBytes, kValueLen);
  EncodeDynamicPullReady(ReadyValue().ready, old_ready.data() + kRespPrefix);
  ExpectReject(old_ready, old_ready.size(), kExpected,
               "legacy DPR2 cannot substitute for expected FPR3");
  std::array<char, kRespPrefix> old_status{};
  EncodeRespVersion(old_status.data(), kNativeProtoRdmaV2, Status::kNotFound, 0);
  ExpectReject(old_status, old_status.size(), kExpected,
               "legacy 18-byte status cannot substitute for FPR3");
  FusedPullPrepareResponse untouched;
  EXPECT_FALSE(DecodeFusedPullPrepareResponse(nullptr, 0, kExpected, &untouched));
  EXPECT_FALSE(DecodeFusedPullPrepareResponse(ready.data(), ready.size(),
                                              kExpected, nullptr));
}

TEST(RdmaFusedProtocol, HeaderIdentityKindAndStatusMutationsFailClosed) {
  auto bad = ReadyFrame();
  bad[kRespPrefix] = 0;
  ExpectReject(bad, bad.size(), kExpected, "bad FPR3 magic");

  for (uint8_t raw : {uint8_t{0}, uint8_t{3}, uint8_t{255}}) {
    bad = ReadyFrame();
    bad[kRespPrefix + 4] = static_cast<char>(raw);
    ExpectReject(bad, bad.size(), kExpected, "unknown release_result");
    bad = ReadyFrame();
    bad[kRespPrefix + 5] = static_cast<char>(raw == 0 ? 3 : raw);
    if (raw != 0)
      ExpectReject(bad, bad.size(), kExpected, "unknown prepare_kind");
  }
  bad = ReadyFrame();
  bad[kRespPrefix + 4] =
      static_cast<char>(FusedPullReleaseResult::kRejected);
  ExpectReject(bad, bad.size(), kExpected, "READY requires accepted release");
  for (uint8_t raw = 1; raw <= 6; ++raw) {
    bad = ReadyFrame();
    bad[kRespPrefix + 24] = static_cast<char>(raw);
    ExpectReject(bad, bad.size(), kExpected, "READY requires current kOk");
  }

  bad = ReadyFrame();
  net::PutU64(bad.data() + kRespPrefix + 16, 0);
  ExpectReject(bad, bad.size(), kExpected, "zero previous generation");
  bad = ReadyFrame();
  net::PutU64(bad.data() + kRespPrefix + 16, kPreviousGeneration + 1);
  ExpectReject(bad, bad.size(), kExpected, "wrong previous generation");
  bad = ReadyFrame();
  net::PutU32(bad.data() + kRespPrefix + 8, kExpected.slot_index + 1);
  ExpectReject(bad, bad.size(), kExpected, "wrong previous slot");
  PullPrepareControl zero_expected = kExpected;
  zero_expected.release_generation = 0;
  ExpectReject(ReadyFrame(), 98, zero_expected, "zero expected generation");
  PullPrepareControl wrong_slot = kExpected;
  ++wrong_slot.slot_index;
  ExpectReject(ReadyFrame(), 98, wrong_slot, "expected slot mismatch");

  auto rejected = RejectedFrame();
  rejected[kRespPrefix + 4] =
      static_cast<char>(FusedPullReleaseResult::kAccepted);
  ExpectReject(rejected, rejected.size(), kExpected,
               "kind 0 requires rejected release");
  for (uint8_t raw = 1; raw <= 5; ++raw) {
    rejected = RejectedFrame();
    rejected[kRespPrefix + 24] = static_cast<char>(raw);
    ExpectReject(rejected, rejected.size(), kExpected,
                 "kind 0 prepare_status must be encoded zero");
  }
  rejected = RejectedFrame();
  net::PutU64(rejected.data() + 10, 1);
  ExpectReject(rejected, rejected.size(), kExpected,
               "kind 0 outer value_len must be zero");
  auto rejected_with_ready = ReadyFrame();
  rejected_with_ready[kRespPrefix + 4] =
      static_cast<char>(FusedPullReleaseResult::kRejected);
  rejected_with_ready[kRespPrefix + 5] =
      static_cast<char>(FusedPullPrepareKind::kNotExecuted);
  net::PutU64(rejected_with_ready.data() + 10, 0);
  ExpectReject(rejected_with_ready, rejected_with_ready.size(), kExpected,
               "kind 0 must not carry a DPR2");

  auto status = RejectedFrame();
  status[kRespPrefix + 4] = static_cast<char>(FusedPullReleaseResult::kAccepted);
  status[kRespPrefix + 5] = static_cast<char>(FusedPullPrepareKind::kStatusOnly);
  status[kRespPrefix + 24] = 0;
  ExpectReject(status, status.size(), kExpected,
               "status-only kOk without READY is invalid");
  status[kRespPrefix + 4] = static_cast<char>(FusedPullReleaseResult::kRejected);
  status[kRespPrefix + 24] = 1;
  ExpectReject(status, status.size(), kExpected,
               "status-only requires accepted release");
  auto status_with_ready = ReadyFrame();
  status_with_ready[kRespPrefix + 5] =
      static_cast<char>(FusedPullPrepareKind::kStatusOnly);
  status_with_ready[kRespPrefix + 24] = 1;
  ExpectReject(status_with_ready, status_with_ready.size(), kExpected,
               "status-only must have exact 32-byte body");
  auto ready_without_ready = RejectedFrame();
  ready_without_ready[kRespPrefix + 4] =
      static_cast<char>(FusedPullReleaseResult::kAccepted);
  ready_without_ready[kRespPrefix + 5] =
      static_cast<char>(FusedPullPrepareKind::kReady);
  ExpectReject(ready_without_ready, ready_without_ready.size(), kExpected,
               "READY must carry exact DPR2");
}

TEST(RdmaFusedProtocol, EveryReservedByteFailsClosed) {
  constexpr std::array<size_t, 13> offsets{
      6, 7, 12, 13, 14, 15, 25, 26, 27, 28, 29, 30, 31};
  for (size_t offset : offsets) {
    SCOPED_TRACE(::testing::Message() << "body reserved offset=" << offset);
    auto bad = ReadyFrame();
    bad[kRespPrefix + offset] = 1;
    FusedPullPrepareResponse out;
    EXPECT_FALSE(DecodeFusedPullPrepareResponse(bad.data(), bad.size(),
                                                kExpected, &out));
  }
}

TEST(RdmaFusedProtocol, EmbeddedDPR2FieldsAndOuterValueLenFailClosed) {
  auto bad = ReadyFrame();
  bad[kRespPrefix + kFusedPullPrepareBodyBytes] = 0;
  ExpectReject(bad, bad.size(), kExpected, "wrong embedded DPR2 magic");
  bad = ReadyFrame();
  net::PutU32(bad.data() + kRespPrefix + kFusedPullPrepareBodyBytes + 4, 10);
  ExpectReject(bad, bad.size(), kExpected, "embedded DPR2 wrong slot");
  bad = ReadyFrame();
  net::PutU64(bad.data() + kRespPrefix + kFusedPullPrepareBodyBytes + 8, 0);
  ExpectReject(bad, bad.size(), kExpected, "embedded DPR2 zero generation");
  bad = ReadyFrame();
  net::PutU64(bad.data() + kRespPrefix + kFusedPullPrepareBodyBytes + 16,
              kValueLen + 1);
  ExpectReject(bad, bad.size(), kExpected, "embedded data_len exceeds value");
  bad = ReadyFrame();
  net::PutU64(bad.data() + kRespPrefix + kFusedPullPrepareBodyBytes + 24,
              kValueLen + 1);
  ExpectReject(bad, bad.size(), kExpected, "embedded/outer value_len mismatch");
  bad = ReadyFrame();
  net::PutU64(bad.data() + 10, kValueLen + 1);
  ExpectReject(bad, bad.size(), kExpected, "outer/embedded value_len mismatch");
  bad = ReadyFrame();
  net::PutU64(bad.data() + kRespPrefix + kFusedPullPrepareBodyBytes + 32, 0);
  ExpectReject(bad, bad.size(), kExpected, "embedded zero address");
  bad = ReadyFrame();
  net::PutU64(bad.data() + kRespPrefix + kFusedPullPrepareBodyBytes + 32,
              std::numeric_limits<uint64_t>::max());
  ExpectReject(bad, bad.size(), kExpected, "embedded address range overflow");
  bad = ReadyFrame();
  net::PutU32(bad.data() + kRespPrefix + kFusedPullPrepareBodyBytes + 40, 0);
  ExpectReject(bad, bad.size(), kExpected, "embedded zero rkey");
  bad = ReadyFrame();
  net::PutU32(bad.data() + kRespPrefix + kFusedPullPrepareBodyBytes + 44, 1);
  ExpectReject(bad, bad.size(), kExpected, "embedded DPR2 reserved nonzero");
}

TEST(RdmaFusedProtocol, EncoderRejectsEveryInvalidCombination) {
  std::array<char, kFusedPullPrepareResponseMaxBytes> wire{};
  auto reject = [&](FusedPullPrepareResponse value, const char* label) {
    SCOPED_TRACE(label);
    EXPECT_EQ(EncodeFusedPullPrepareResponse(value, wire.data()), 0u);
  };
  EXPECT_EQ(EncodeFusedPullPrepareResponse(ReadyValue(), wire.data()), 98u);
  EXPECT_EQ(EncodeFusedPullPrepareResponse(ReadyValue(), nullptr), 0u);
  auto value = ReadyValue();
  value.previous_generation = 0;
  reject(value, "encoder zero previous generation");
  value = ReadyValue();
  value.release_result = static_cast<FusedPullReleaseResult>(0);
  reject(value, "encoder unknown release result");
  value = ReadyValue();
  value.prepare_kind = static_cast<FusedPullPrepareKind>(3);
  reject(value, "encoder unknown prepare kind");
  value = ReadyValue();
  value.release_result = FusedPullReleaseResult::kRejected;
  reject(value, "encoder READY with rejected release");
  value = ReadyValue();
  value.prepare_status = Status::kNotFound;
  reject(value, "encoder READY with business error");
  value = ReadyValue();
  ++value.ready.slot_index;
  reject(value, "encoder wrong READY slot");
  value = ReadyValue();
  value.ready.slot_generation = 0;
  reject(value, "encoder zero READY generation");
  value = ReadyValue();
  value.ready.address = 0;
  reject(value, "encoder zero READY address");
  value = ReadyValue();
  value.ready.rkey = 0;
  reject(value, "encoder zero READY rkey");
  value = ReadyValue();
  value.ready.data_len = value.ready.value_len + 1;
  reject(value, "encoder data_len exceeds value_len");
  value = ReadyValue();
  value.ready.address = std::numeric_limits<uint64_t>::max();
  reject(value, "encoder overflowing address range");
  value = ReadyValue();
  ++value.value_len;
  reject(value, "encoder outer/inner value_len mismatch");

  value = RejectedValue();
  value.release_result = FusedPullReleaseResult::kAccepted;
  reject(value, "encoder rejected shape with accepted result");
  value = RejectedValue();
  value.prepare_status = Status::kNotFound;
  reject(value, "encoder rejected shape with nonzero prepare_status");
  value = RejectedValue();
  value.value_len = 1;
  reject(value, "encoder rejected shape with nonzero value_len");
  value = StatusValue(Status::kNotFound);
  value.prepare_status = Status::kOk;
  reject(value, "encoder status-only kOk");
  value = StatusValue(Status::kNotFound);
  value.prepare_status = static_cast<Status>(6);
  reject(value, "encoder unknown prepare status");
  value = StatusValue(Status::kNotFound);
  value.release_result = FusedPullReleaseResult::kRejected;
  reject(value, "encoder status-only with rejected release");
}

TEST(RdmaFusedProtocol, ProductionReadinessRequiresExplicitFusedAck) {
  const RecvSegmentInfo info{0x1000, 7, 2 * kV2DataOffset};
  char probe[kV2ProbeReplyBytes];
  EncodeV2ProbeReply(probe, kV2ProbeCapFusedPullRelease);
  char request[kDevNameBytes];
  EncodeDevFrame("ib0", 4096 | kDevFrameRequestFusedPullRelease, request);
  char acked[kV2DynamicOnlyReadinessBytes];
  EncodeV2DynamicOnlyReadiness(info, acked);
  acked[0] = static_cast<char>(static_cast<uint8_t>(acked[0]) |
                               kV2ReadinessFusedPullRelease);
  RecvSegmentInfo out;
  bool fused_ack = false;
  // A legacy consumer refuses an unrequested new bit; an opted-in client
  // accepts it only after the full probe/request/readiness phase all agrees.
  EXPECT_FALSE(DecodeV2DynamicOnlyReadiness(acked, sizeof(acked), &out));
  ASSERT_TRUE(DecodeV2DynamicOnlyReadiness(acked, sizeof(acked), &out, nullptr,
                                           nullptr, &fused_ack));
  EXPECT_TRUE(fused_ack);
  EXPECT_TRUE(V2FusedPullReleaseNegotiated(
      true, probe, request, static_cast<uint8_t>(acked[0])));
  acked[0] = static_cast<char>(static_cast<uint8_t>(acked[0]) &
                               ~kV2ReadinessFusedPullRelease);
  fused_ack = true;
  ASSERT_TRUE(DecodeV2DynamicOnlyReadiness(acked, sizeof(acked), &out, nullptr,
                                           nullptr, &fused_ack));
  EXPECT_FALSE(fused_ack);
  EXPECT_FALSE(V2FusedPullReleaseNegotiated(
      true, probe, request, static_cast<uint8_t>(acked[0])));
  EXPECT_FALSE(V2FusedPullReleaseNegotiated(false, probe, request, true));
}

}  // namespace
}  // namespace dfkv::rdma
