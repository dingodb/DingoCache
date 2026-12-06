/* RDMA v2 bootstrap/data-plane constants and verbs-free codecs. */
#ifndef DFKV_TRANSPORT_RDMA_PROTOCOL_H_
#define DFKV_TRANSPORT_RDMA_PROTOCOL_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include "transport/dev_frame.h"
#include "transport/wire.h"
#include "utils/net_util.h"

namespace dfkv::rdma {

// v2 endpoints keep bounded two-sided request/response buffers. Large PUT
// payloads land at the aligned data area of a shared server receive segment;
// GET payloads are initiator READs through operation-scoped grants. Members is
// the only variable-size two-sided response and has a 32-KiB contract.
// The prefix is included in the registered control-buffer capacity so the exact
// boundary is representable without truncation or a connection abort.
constexpr size_t kV2ControlResponseMax = 32u << 10;
constexpr size_t kV2ControlCap = kRespPrefix + kV2ControlResponseMax;
constexpr size_t kV2DataOffset = 4096;
constexpr size_t kV2PutPrefixOffset = kV2DataOffset - kReqPrefix;

// A kCache request with offset=kV2MultiWrPutMagic and length>1 starts an
// ordered multi-WR PUT. payload_len remains the logical object size; each
// WRITE_WITH_IMM completion contributes one bounded payload window. The server
// publishes the object only after exactly `length` windows and payload_len
// bytes have arrived.
constexpr uint64_t kV2MultiWrPutMagic = 0x325257495455504dull;  // "MPUTIWR2"

constexpr const char* kV2ProbeDevice = "__dfkv_v2__";
constexpr uint32_t kV2ProbeMagic = 0x33564644u;  // ASCII "DFV3" (LE)
constexpr size_t kV2ProbeReplyBytes = 8;
// Probe reply byte 5 was reserved in the original 8-byte reply. Advertising
// here is backward-compatible: old clients validate only magic/version, while
// new clients fail before real QP bootstrap unless this bit is present.
constexpr uint8_t kV2ProbeCapWriterRetirement = 1u << 0;
constexpr uint8_t kV2ProbeCapPullRead = 1u << 1;
// Bit 2 advertises the per-op staging-lease PUT datapath (kLeasePut). Old
// clients ignore it; new clients refuse to send lease requests without it and
// fall back to the connection-resident receive-slot path.
constexpr uint8_t kV2ProbeCapLeasedPut = 1u << 2;
constexpr uint8_t kV2ProbeCapDynamicPull = 1u << 3;
constexpr uint8_t kV2ProbeCapDynamicOnly = 1u << 4;
// Bit 5: the server keeps a session channel when asked
// (kDevFrameRequestSessionFd). Advertised only with DFKV_RDMA_SESSION_FD on.
constexpr uint8_t kV2ProbeCapSessionFd = 1u << 5;
// Bit 6: the server's QPs accept kV2ReadDepth RDMA READs in flight at once
// (responder depth). A client may then pipeline its READs on one QP that
// deep; asking an older server (responder depth 1) for more would end the
// QP with a protocol error.
constexpr uint8_t kV2ProbeCapReadDepth = 1u << 6;
// Bit 7 advertises the optional FPR3 same-slot previous-release/current-
// prepare protocol. It is intentionally absent from EncodeV2ProbeReply's
// legacy default: callers may add it only through an explicit local gate and
// the later negotiated transport implementation.
constexpr uint8_t kV2ProbeCapFusedPullRelease = 1u << 7;
constexpr uint8_t kV2ReadDepth = 16;

inline bool IsV2Probe(const char frame[kDevNameBytes]) {
  size_t n = 0;
  while (n < kDevNameBytes && frame[n] != '\0') ++n;
  return std::string(frame, n) == kV2ProbeDevice &&
         ParseDevFrameProtocol(frame) == kDevProtoV2;
}

// Bytes 6-7 of the probe reply (reserved and zero before) carry the server's
// --max-msg, little-endian, in kV2ProbeMaxMsgUnit units rounded down and
// saturated at 0xFFFF. Zero means "not advertised": an older server. Old
// clients validate only magic and version, so they ignore it; a new client
// compares it with its own DFKV_RDMA_MAX_BLOCK_BYTES, because a server cap
// below the client bound refuses every larger PUT one at a time.
constexpr uint64_t kV2ProbeMaxMsgUnit = 64ull << 10;

inline void EncodeV2ProbeReply(
    char out[kV2ProbeReplyBytes],
    uint8_t capabilities = kV2ProbeCapWriterRetirement |
                           kV2ProbeCapPullRead | kV2ProbeCapLeasedPut |
                           kV2ProbeCapDynamicPull | kV2ProbeCapDynamicOnly,
    uint64_t server_max_msg = 0) {
  std::memset(out, 0, kV2ProbeReplyBytes);
  std::memcpy(out, &kV2ProbeMagic, sizeof(kV2ProbeMagic));
  out[4] = static_cast<char>(kDevProtoV2);
  out[5] = static_cast<char>(capabilities);
  const uint64_t units = server_max_msg / kV2ProbeMaxMsgUnit;
  const uint16_t wire = units > 0xFFFFu ? 0xFFFFu : static_cast<uint16_t>(units);
  std::memcpy(out + 6, &wire, sizeof(wire));
}

inline bool ParseV2ProbeReply(const char in[kV2ProbeReplyBytes]) {
  uint32_t magic = 0;
  std::memcpy(&magic, in, sizeof(magic));
  return magic == kV2ProbeMagic &&
         static_cast<uint8_t>(in[4]) == kDevProtoV2;
}

inline uint8_t ParseV2ProbeCapabilities(
    const char in[kV2ProbeReplyBytes]) {
  return ParseV2ProbeReply(in) ? static_cast<uint8_t>(in[5]) : 0;
}

// The server's advertised --max-msg in bytes (a lower bound when saturated),
// or 0 when the reply is invalid or the server does not advertise one.
inline uint64_t ParseV2ProbeServerMaxMsg(const char in[kV2ProbeReplyBytes]) {
  if (!ParseV2ProbeReply(in)) return 0;
  uint16_t wire = 0;
  std::memcpy(&wire, in + 6, sizeof(wire));
  return static_cast<uint64_t>(wire) * kV2ProbeMaxMsgUnit;
}

inline bool V2ProbeSupportsWriterRetirement(
    const char in[kV2ProbeReplyBytes]) {
  return (ParseV2ProbeCapabilities(in) &
          kV2ProbeCapWriterRetirement) != 0;
}

inline bool V2ProbeSupportsPullRead(
    const char in[kV2ProbeReplyBytes]) {
  return (ParseV2ProbeCapabilities(in) & kV2ProbeCapPullRead) != 0;
}

inline bool V2ProbeSupportsLeasedPut(
    const char in[kV2ProbeReplyBytes]) {
  return (ParseV2ProbeCapabilities(in) & kV2ProbeCapLeasedPut) != 0;
}

inline bool V2ProbeSupportsSessionFd(const char in[kV2ProbeReplyBytes]) {
  return (ParseV2ProbeCapabilities(in) & kV2ProbeCapSessionFd) != 0;
}
inline bool V2ProbeSupportsReadDepth(const char in[kV2ProbeReplyBytes]) {
  return (ParseV2ProbeCapabilities(in) & kV2ProbeCapReadDepth) != 0;
}
inline bool V2ProbeSupportsFusedPullRelease(
    const char in[kV2ProbeReplyBytes]) {
  return (ParseV2ProbeCapabilities(in) &
          kV2ProbeCapFusedPullRelease) != 0;
}

inline bool V2ProbeSupportsDynamicPull(
    const char in[kV2ProbeReplyBytes]) {
  return (ParseV2ProbeCapabilities(in) & kV2ProbeCapDynamicPull) != 0;
}

inline bool V2ProbeSupportsDynamicOnly(const char in[kV2ProbeReplyBytes]) {
  return (ParseV2ProbeCapabilities(in) & kV2ProbeCapDynamicOnly) != 0;
}

// Server-only v2.28 transition proof. A token names an accepted legacy dynamic
// connection. Since the server never submits GET WRITEs, known live tokens can
// be proved immediately; unknown or closed tokens are rejected. Remove this
// adapter when deployed clients and rollback entries no longer use v2.28.
constexpr const char* kV2RetireWriterDevice = "__dfkv_retire__";
constexpr uint64_t kV2RetireProofMagic = 0x32524657564b4644ull;  // "DFKVWFR2"
constexpr size_t kV2WriterTokenBytes = 8;
constexpr size_t kV2RetireProofBytes = 16;

inline bool IsV2RetireWriter(const char frame[kDevNameBytes]) {
  size_t n = 0;
  while (n < kDevNameBytes && frame[n] != '\0') ++n;
  return std::string(frame, n) == kV2RetireWriterDevice &&
         ParseDevFrameProtocol(frame) == kDevProtoV2 &&
         ParseDevFrameCaps(frame) != 0;
}

inline void EncodeV2RetireProof(
    uint64_t token, char out[kV2RetireProofBytes]) {
  net::PutU64(out, kV2RetireProofMagic);
  net::PutU64(out + 8, token);
}

inline bool ParseV2RetireProof(
    const char in[kV2RetireProofBytes], uint64_t token) {
  return net::GetU64(in) == kV2RetireProofMagic &&
         net::GetU64(in + 8) == token;
}


inline size_t AlignUp(size_t value, size_t alignment) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0 ||
      value > std::numeric_limits<size_t>::max() - (alignment - 1)) {
    return 0;
  }
  return (value + alignment - 1) & ~(alignment - 1);
}

inline size_t V2SlotSize(uint64_t max_block_bytes) {
  if (max_block_bytes >
      std::numeric_limits<size_t>::max() - kV2DataOffset) {
    return 0;
  }
  return AlignUp(kV2DataOffset + static_cast<size_t>(max_block_bytes),
                 kV2DataOffset);
}

// A server is not ready unless its process-wide segment can accept at least
// one depth-1 connection at the maximum block size it advertises. Starting
// with less capacity turns every valid data handshake into a late rejection.
inline bool V2RecvSegmentFitsOneSlot(size_t segment_bytes,
                                     uint64_t max_block_bytes) {
  const size_t slot_size = V2SlotSize(max_block_bytes);
  return slot_size != 0 && segment_bytes >= slot_size;
}

// WRITE_WITH_IMM completion length is the only proof that the peer overwrote
// the whole v2 PUT frame in its leased slot. Require an exact frame; accepting a
// short write would expose stale bytes from the slot's previous generation.
inline bool V2PutCompletionCoversFrame(uint32_t completion_bytes,
                                       uint64_t payload_len,
                                       size_t slot_size) {
  if (slot_size < kV2PutPrefixOffset + kReqPrefix)
    return false;
  const size_t frame_cap = slot_size - kV2PutPrefixOffset;
  if (payload_len > frame_cap - kReqPrefix)
    return false;
  return completion_bytes == kReqPrefix + payload_len;
}

// SEND_WITH_IMM also sets IBV_WC_WITH_IMM at the receiver, but its opcode is
// ordinary RECV and its bytes live in the posted receive buffer, not the shared
// segment. Accept only an RDMA_WRITE_WITH_IMM receive completion.
inline bool V2PutCompletionIsValid(bool is_rdma_write_with_imm,
                                   bool has_immediate,
                                   uint32_t completion_bytes,
                                   uint64_t payload_len,
                                   uint64_t logical_payload_cap,
                                   size_t slot_size) {
  return is_rdma_write_with_imm && has_immediate &&
         payload_len <= logical_payload_cap &&
         V2PutCompletionCoversFrame(completion_bytes, payload_len, slot_size);
}

struct RecvSegmentInfo {
  uint64_t base_addr = 0;  // this connection's K-slot lease, not global base
  uint32_t rkey = 0;
  uint64_t slot_size = 0;
};

constexpr uint32_t kRecvSegmentInfoMagic = 0x32475352u;  // "RSG2" (LE)
constexpr size_t kRecvSegmentInfoBytes = 24;

inline void EncodeRecvSegmentInfo(const RecvSegmentInfo& info,
                                  char out[kRecvSegmentInfoBytes]) {
  std::memset(out, 0, kRecvSegmentInfoBytes);
  net::PutU32(out, kRecvSegmentInfoMagic);
  net::PutU32(out + 4, info.rkey);
  net::PutU64(out + 8, info.base_addr);
  net::PutU64(out + 16, info.slot_size);
}

inline bool DecodeRecvSegmentInfo(const char in[kRecvSegmentInfoBytes],
                                  RecvSegmentInfo* info) {
  if (net::GetU32(in) != kRecvSegmentInfoMagic) return false;
  info->rkey = net::GetU32(in + 4);
  info->base_addr = net::GetU64(in + 8);
  info->slot_size = net::GetU64(in + 16);
  return info->rkey != 0 && info->base_addr != 0 &&
         info->slot_size >= kV2DataOffset &&
         info->slot_size % kV2DataOffset == 0 &&
         info->base_addr <=
             std::numeric_limits<uint64_t>::max() - (info->slot_size - 1);
}

struct PullPrepareControl {
  uint32_t slot_index = 0;
  uint64_t release_generation = 0;
};

constexpr uint32_t kPullPrepareMagic = 0x32525050u;  // "PPR2" (LE)
constexpr size_t kPullPrepareBytes = 16;

inline void EncodePullPrepareControl(
    const PullPrepareControl& control, char out[kPullPrepareBytes]) {
  std::memset(out, 0, kPullPrepareBytes);
  net::PutU32(out, kPullPrepareMagic);
  net::PutU32(out + 4, control.slot_index);
  net::PutU64(out + 8, control.release_generation);
}

inline bool DecodePullPrepareControl(
    const char in[kPullPrepareBytes], PullPrepareControl* control) {
  if (net::GetU32(in) != kPullPrepareMagic) return false;
  control->slot_index = net::GetU32(in + 4);
  control->release_generation = net::GetU64(in + 8);
  return true;
}

struct DynamicPullReady {
  uint32_t slot_index = 0;
  uint64_t slot_generation = 0;
  uint64_t data_len = 0;
  uint64_t value_len = 0;
  uint64_t address = 0;
  uint32_t rkey = 0;
};
constexpr uint32_t kDynamicPullReadyMagic = 0x32525044u;  // "DPR2"
constexpr size_t kDynamicPullReadyBytes = 48;

inline void EncodeDynamicPullReady(const DynamicPullReady& value,
                                   char out[kDynamicPullReadyBytes]) {
  std::memset(out, 0, kDynamicPullReadyBytes);
  net::PutU32(out, kDynamicPullReadyMagic);
  net::PutU32(out + 4, value.slot_index);
  net::PutU64(out + 8, value.slot_generation);
  net::PutU64(out + 16, value.data_len);
  net::PutU64(out + 24, value.value_len);
  net::PutU64(out + 32, value.address);
  net::PutU32(out + 40, value.rkey);
}
inline bool DecodeDynamicPullReady(const char in[kDynamicPullReadyBytes],
                                   DynamicPullReady* value) {
  if (net::GetU32(in) != kDynamicPullReadyMagic ||
      net::GetU32(in + 44) != 0) return false;
  DynamicPullReady parsed;
  parsed.slot_index = net::GetU32(in + 4);
  parsed.slot_generation = net::GetU64(in + 8);
  parsed.data_len = net::GetU64(in + 16);
  parsed.value_len = net::GetU64(in + 24);
  parsed.address = net::GetU64(in + 32);
  parsed.rkey = net::GetU32(in + 40);
  if (!parsed.slot_generation || !parsed.address || !parsed.rkey ||
      parsed.data_len > parsed.value_len ||
      parsed.data_len > std::numeric_limits<uint64_t>::max() - parsed.address)
    return false;
  *value = parsed;
  return true;
}

// FPR3: negotiated same-slot previous RELEASE plus current PREPARE response.
// The outer kOk acknowledges only a well-formed compound reply; the current
// lookup result is prepare_status/value_len, never the previous release result.
enum class FusedPullReleaseResult : uint8_t {
  kAccepted = 1,
  kRejected = 2,
};
enum class FusedPullPrepareKind : uint8_t {
  kNotExecuted = 0,
  kStatusOnly = 1,
  kReady = 2,
};

struct FusedPullPrepareResponse {
  FusedPullReleaseResult release_result = FusedPullReleaseResult::kAccepted;
  FusedPullPrepareKind prepare_kind = FusedPullPrepareKind::kNotExecuted;
  uint32_t previous_slot = 0;
  uint64_t previous_generation = 0;
  Status prepare_status = Status::kOk;
  uint64_t value_len = 0;  // current lookup only; zero when kind is kNotExecuted
  DynamicPullReady ready{};  // present exactly for kind kReady
};

// Numeric magic uses the inherited native-endian PutU32/GetU32 codec, not a
// network-byte-order conversion. Its little-endian byte spelling is "FPR3";
// this is not a promise of ASCII byte order on big-endian hosts.
constexpr uint32_t kFusedPullPrepareMagic = 0x33525046u;
constexpr size_t kFusedPullPrepareBodyBytes = 32;
constexpr size_t kFusedPullPrepareBodyMaxBytes =
    kFusedPullPrepareBodyBytes + kDynamicPullReadyBytes;
constexpr size_t kFusedPullPrepareResponseBytes =
    kRespPrefix + kFusedPullPrepareBodyBytes;
constexpr size_t kFusedPullPrepareReadyResponseBytes =
    kRespPrefix + kFusedPullPrepareBodyMaxBytes;
constexpr size_t kFusedPullPrepareResponseMaxBytes =
    kFusedPullPrepareReadyResponseBytes;
static_assert(kFusedPullPrepareBodyBytes == 32 &&
                  kFusedPullPrepareBodyMaxBytes == 80 &&
                  kFusedPullPrepareResponseBytes == 50 &&
                  kFusedPullPrepareReadyResponseBytes == 98,
              "FPR3 fixed wire sizes must remain exact");

// Returns 0 for an invalid combination. Successful output is exactly 50 or 98
// bytes; reserved bytes, including all masked kind-0 fields, are encoded zero.
inline size_t EncodeFusedPullPrepareResponse(
    const FusedPullPrepareResponse& value,
    char out[kFusedPullPrepareResponseMaxBytes]) {
  if (out == nullptr || value.previous_generation == 0) return 0;
  const uint8_t release = static_cast<uint8_t>(value.release_result);
  const uint8_t kind = static_cast<uint8_t>(value.prepare_kind);
  const uint8_t status = static_cast<uint8_t>(value.prepare_status);
  size_t bytes = 0;
  if (kind == static_cast<uint8_t>(FusedPullPrepareKind::kNotExecuted)) {
    if (release != static_cast<uint8_t>(FusedPullReleaseResult::kRejected) ||
        status != static_cast<uint8_t>(Status::kOk) || value.value_len != 0)
      return 0;
    bytes = kFusedPullPrepareResponseBytes;
  } else if (kind == static_cast<uint8_t>(FusedPullPrepareKind::kStatusOnly)) {
    if (release != static_cast<uint8_t>(FusedPullReleaseResult::kAccepted) ||
        status == static_cast<uint8_t>(Status::kOk) ||
        status > static_cast<uint8_t>(Status::kInvalid))
      return 0;
    bytes = kFusedPullPrepareResponseBytes;
  } else if (kind == static_cast<uint8_t>(FusedPullPrepareKind::kReady)) {
    const DynamicPullReady& ready = value.ready;
    if (release != static_cast<uint8_t>(FusedPullReleaseResult::kAccepted) ||
        status != static_cast<uint8_t>(Status::kOk) ||
        ready.slot_index != value.previous_slot ||
        ready.slot_generation == 0 ||
        ready.slot_generation == value.previous_generation ||
        ready.address == 0 || ready.rkey == 0 ||
        ready.data_len > ready.value_len ||
        ready.data_len > std::numeric_limits<uint64_t>::max() - ready.address ||
        value.value_len != ready.value_len)
      return 0;
    bytes = kFusedPullPrepareReadyResponseBytes;
  } else {
    return 0;
  }

  std::memset(out, 0, bytes);
  EncodeRespVersion(out, kNativeProtoRdmaV2, Status::kOk,
                    bytes - kRespPrefix, value.value_len);
  char* body = out + kRespPrefix;
  net::PutU32(body, kFusedPullPrepareMagic);
  body[4] = static_cast<char>(release);
  body[5] = static_cast<char>(kind);
  net::PutU32(body + 8, value.previous_slot);
  net::PutU64(body + 16, value.previous_generation);
  body[24] = static_cast<char>(status);
  if (kind == static_cast<uint8_t>(FusedPullPrepareKind::kReady))
    EncodeDynamicPullReady(value.ready, body + kFusedPullPrepareBodyBytes);
  return bytes;
}

// Decodes a complete response, including its 18-byte prefix. expected is the
// already-decoded PPR2 control. No fallback to DPR2 or a business status is
// attempted: any shape, identity, reserved, or combination mismatch fails.
inline bool DecodeFusedPullPrepareResponse(
    const char* in, size_t bytes, const PullPrepareControl& expected,
    FusedPullPrepareResponse* value) {
  if (in == nullptr || value == nullptr || expected.release_generation == 0 ||
      bytes < kFusedPullPrepareResponseBytes)
    return false;
  Status outer_status = Status::kInvalid;
  uint64_t body_bytes = 0;
  uint64_t outer_value_len = 0;
  if (!DecodeRespVersion(in, kNativeProtoRdmaV2, &outer_status, &body_bytes,
                         kFusedPullPrepareBodyMaxBytes, &outer_value_len) ||
      outer_status != Status::kOk || bytes != kRespPrefix + body_bytes ||
      (body_bytes != kFusedPullPrepareBodyBytes &&
       body_bytes != kFusedPullPrepareBodyMaxBytes))
    return false;

  const char* body = in + kRespPrefix;
  if (net::GetU32(body) != kFusedPullPrepareMagic || body[6] != 0 ||
      body[7] != 0 || net::GetU32(body + 12) != 0)
    return false;
  for (size_t i = 25; i < kFusedPullPrepareBodyBytes; ++i) {
    if (body[i] != 0) return false;
  }
  const uint8_t release = static_cast<uint8_t>(body[4]);
  const uint8_t kind = static_cast<uint8_t>(body[5]);
  const uint8_t status = static_cast<uint8_t>(body[24]);
  if ((release != static_cast<uint8_t>(FusedPullReleaseResult::kAccepted) &&
       release != static_cast<uint8_t>(FusedPullReleaseResult::kRejected)) ||
      kind > static_cast<uint8_t>(FusedPullPrepareKind::kReady) ||
      status > static_cast<uint8_t>(Status::kInvalid) ||
      net::GetU32(body + 8) != expected.slot_index ||
      net::GetU64(body + 16) != expected.release_generation)
    return false;

  FusedPullPrepareResponse parsed;
  parsed.release_result = static_cast<FusedPullReleaseResult>(release);
  parsed.prepare_kind = static_cast<FusedPullPrepareKind>(kind);
  parsed.previous_slot = expected.slot_index;
  parsed.previous_generation = expected.release_generation;
  parsed.prepare_status = static_cast<Status>(status);
  parsed.value_len = outer_value_len;
  if (kind == static_cast<uint8_t>(FusedPullPrepareKind::kNotExecuted)) {
    // Rejected releases execute no lookup. Both masked fields must be zero on
    // the wire, then remain business-meaningless; never loosely ignored.
    if (release != static_cast<uint8_t>(FusedPullReleaseResult::kRejected) ||
        body_bytes != kFusedPullPrepareBodyBytes || status != 0 ||
        outer_value_len != 0)
      return false;
  } else if (kind == static_cast<uint8_t>(FusedPullPrepareKind::kStatusOnly)) {
    if (release != static_cast<uint8_t>(FusedPullReleaseResult::kAccepted) ||
        body_bytes != kFusedPullPrepareBodyBytes || status == 0)
      return false;
  } else {
    if (release != static_cast<uint8_t>(FusedPullReleaseResult::kAccepted) ||
        body_bytes != kFusedPullPrepareBodyMaxBytes || status != 0 ||
        !DecodeDynamicPullReady(body + kFusedPullPrepareBodyBytes,
                                &parsed.ready) ||
        parsed.ready.slot_index != expected.slot_index ||
        parsed.ready.slot_generation == expected.release_generation ||
        parsed.ready.value_len != outer_value_len)
      return false;
  }
  *value = parsed;
  return true;
}

// Per-op staging lease for the in-flight leased-PUT datapath. The server
// leases exactly one receive-pool range sized for the whole object; the client
// WRITEs the object into [write_base, write_base+lease_bytes) exactly like an
// ordinary receive-slot window (frame prefix at +kV2PutPrefixOffset, payload
// at +kV2DataOffset). The range is freed by the server as soon as the STORE
// handler returns, so receive memory follows data in flight, not connection
// count. `slot` echoes the request's recv slot (also the WRITE immediate) and
// `generation` is a nonzero per-slot monotonically increasing value reserved
// for future release/retry extensions and log correlation.
struct LeasePutReady {
  uint32_t slot = 0;
  uint64_t generation = 0;
  uint32_t rkey = 0;
  uint64_t write_base = 0;
  uint64_t lease_bytes = 0;
};

constexpr uint32_t kLeasePutReadyMagic = 0x3252534cu;  // "LSR2" (LE)
constexpr size_t kLeasePutReadyBytes = 40;

inline void EncodeLeasePutReady(const LeasePutReady& ready,
                                char out[kLeasePutReadyBytes]) {
  std::memset(out, 0, kLeasePutReadyBytes);
  net::PutU32(out, kLeasePutReadyMagic);
  net::PutU32(out + 4, ready.rkey);
  net::PutU32(out + 8, ready.slot);
  net::PutU32(out + 12, 0);
  net::PutU64(out + 16, ready.write_base);
  net::PutU64(out + 24, ready.lease_bytes);
  net::PutU64(out + 32, ready.generation);
}

inline bool DecodeLeasePutReady(const char in[kLeasePutReadyBytes],
                                LeasePutReady* ready) {
  if (net::GetU32(in) != kLeasePutReadyMagic) return false;
  const uint32_t rkey = net::GetU32(in + 4);
  const uint64_t write_base = net::GetU64(in + 16);
  const uint64_t lease_bytes = net::GetU64(in + 24);
  // A lease always stages at least one payload byte after the frame page, so
  // a single empty page is geometry no server can produce: reject it here.
  if (rkey == 0 || write_base == 0 ||
      lease_bytes < 2 * kV2DataOffset ||
      lease_bytes % kV2DataOffset != 0 ||
      write_base >
          std::numeric_limits<uint64_t>::max() - (lease_bytes - 1))
    return false;
  ready->rkey = rkey;
  ready->slot = net::GetU32(in + 8);
  ready->write_base = write_base;
  ready->lease_bytes = lease_bytes;
  ready->generation = net::GetU64(in + 32);
  return ready->generation != 0;
}

// New dynamic-only readiness has no writer token. The server-only v2.28
// adapter appends a real connection token to the same receive descriptor.
constexpr size_t kV2DynamicOnlyReadinessBytes = 1 + kRecvSegmentInfoBytes;
constexpr size_t kV2RetirementReadinessBytes =
    kV2DynamicOnlyReadinessBytes + kV2WriterTokenBytes;
static_assert(kV2DynamicOnlyReadinessBytes == 25);

// Readiness byte 0 is 1. A server that keeps the session channel a client
// asked for (kDevFrameRequestSessionFd) adds kV2ReadinessSessionFd; it never
// does for a client that did not ask, so older clients, which require 1,
// never see it.
constexpr uint8_t kV2ReadinessSessionFd = 1u << 1;
// Likewise for a client that asked (kDevFrameRequestReadDepth): the
// server's QP accepts kV2ReadDepth READs in flight.
constexpr uint8_t kV2ReadinessReadDepth = 1u << 2;
// Reserved for the third and final fused-pull-release acknowledgement. This is
// deliberately not added to EncodeV2DynamicOnlyReadiness's default output.
constexpr uint8_t kV2ReadinessFusedPullRelease = 1u << 3;

// Pure three-phase negotiation helpers. They compose with, rather than mutate,
// existing capability masks. Production wiring belongs to later server/client
// PRs, so an enabled helper result here is not itself a live capability grant.
inline uint64_t V2FusedPullReleaseRequest(
    bool local_enabled, const char probe_reply[kV2ProbeReplyBytes]) {
  return local_enabled && V2ProbeSupportsFusedPullRelease(probe_reply)
             ? kDevFrameRequestFusedPullRelease
             : 0;
}

inline uint8_t V2FusedPullReleaseReadiness(
    bool local_enabled, const char request_frame[kDevNameBytes]) {
  return local_enabled && DevFrameRequestsFusedPullRelease(request_frame)
             ? kV2ReadinessFusedPullRelease
             : 0;
}

// readiness_flags must already have passed the existing readiness shape check
// for every other requested feature. Fused is usable only when the local gate,
// advertised probe capability, actual request, and explicit ack are all set.
inline bool V2FusedPullReleaseNegotiated(
    bool local_enabled, const char probe_reply[kV2ProbeReplyBytes],
    const char request_frame[kDevNameBytes], uint8_t readiness_flags) {
  return local_enabled && V2ProbeSupportsFusedPullRelease(probe_reply) &&
         DevFrameRequestsFusedPullRelease(request_frame) &&
         (readiness_flags & 1u) != 0 &&
         (readiness_flags & kV2ReadinessFusedPullRelease) != 0;
}

inline size_t EncodeV2DynamicOnlyReadiness(
    const RecvSegmentInfo& info, char out[kV2DynamicOnlyReadinessBytes],
    bool session_fd = false, bool read_depth = false) {
  out[0] = static_cast<char>(1 | (session_fd ? kV2ReadinessSessionFd : 0) |
                             (read_depth ? kV2ReadinessReadDepth : 0));
  EncodeRecvSegmentInfo(info, out + 1);
  return kV2DynamicOnlyReadinessBytes;
}

// session_fd / read_depth: null for a client that did not ask for that
// (its bit must then be clear); else it receives whether the server
// granted it. Byte 0 must be 1 plus only bits the client asked for.
inline bool DecodeV2DynamicOnlyReadiness(
    const char* in, size_t bytes, RecvSegmentInfo* info,
    bool* session_fd = nullptr, bool* read_depth = nullptr,
    bool* fused_pull_release = nullptr) {
  if (bytes != kV2DynamicOnlyReadinessBytes) return false;
  const uint8_t flags = static_cast<uint8_t>(in[0]);
  const uint8_t allowed =
      1 | (session_fd ? kV2ReadinessSessionFd : 0) |
      (read_depth ? kV2ReadinessReadDepth : 0) |
      (fused_pull_release ? kV2ReadinessFusedPullRelease : 0);
  if ((flags & 1) == 0 || (flags & ~allowed) != 0) return false;
  if (session_fd != nullptr)
    *session_fd = (flags & kV2ReadinessSessionFd) != 0;
  if (read_depth != nullptr)
    *read_depth = (flags & kV2ReadinessReadDepth) != 0;
  if (fused_pull_release != nullptr)
    *fused_pull_release = (flags & kV2ReadinessFusedPullRelease) != 0;
  return DecodeRecvSegmentInfo(in + 1, info);
}


inline size_t EncodeV2Readiness(
    const RecvSegmentInfo& info, uint64_t writer_token,
    char out[kV2RetirementReadinessBytes]) {
  std::memset(out, 0, kV2RetirementReadinessBytes);
  out[0] = 1;
  EncodeRecvSegmentInfo(info, out + 1);
  if (writer_token == 0) return 0;
  net::PutU64(out + kV2DynamicOnlyReadinessBytes, writer_token);
  return kV2RetirementReadinessBytes;
}

inline bool DecodeV2Readiness(
    const char* in, size_t bytes, RecvSegmentInfo* info,
    uint64_t* writer_token) {
  if (bytes != kV2RetirementReadinessBytes || in[0] != 1 ||
      !DecodeRecvSegmentInfo(in + 1, info)) {
    return false;
  }
  *writer_token = net::GetU64(in + kV2DynamicOnlyReadinessBytes);
  return *writer_token != 0;
}

}  // namespace dfkv::rdma

#endif  // DFKV_TRANSPORT_RDMA_PROTOCOL_H_
