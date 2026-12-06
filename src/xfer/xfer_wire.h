/* Control-plane messages of the peer transfer engine.
 *
 * Peers talk over one TCP connection per (initiator, target) process pair.
 * Every frame is `u32 type | u32 payload_len | payload`, little-endian. The
 * data plane never touches this channel: once QPs are connected, writes are
 * one-sided RDMA WRITEs (or same-host CUDA IPC copies) into registered
 * memory, and the target's CPU does nothing per transfer. */
#ifndef DFKV_XFER_XFER_WIRE_H_
#define DFKV_XFER_XFER_WIRE_H_

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace dfkv {
namespace xfer {

constexpr uint32_t kWireMagic = 0x31465844u;  // "DXF1"
constexpr uint16_t kWireVersion = 1;
constexpr uint32_t kMaxFrameBytes = 64u << 20;

enum class MsgType : uint32_t {
  kHello = 1,        // initiator -> target: identity
  kHelloAck = 2,     // target -> initiator: identity + rails
  kConnectLane = 3,  // initiator QPs for one lane
  kConnectLaneAck = 4,
  kGetRegions = 5,
  kRegions = 6,
  kProbe = 7,
  kProbeAck = 8,
  kCloseLane = 9,    // no reply
  kError = 10,       // reply carrying a reason string
};

struct Identity {
  std::string host_key;  // hostname + boot id: equal means same host
  uint32_t pid = 0;
};

struct RailInfo {
  std::string name;
  uint16_t lid = 0;  // 0 = RoCE (GID routing)
  uint8_t gid[16] = {0};
};

struct QpAddr {
  uint32_t qpn = 0;
  uint32_t psn = 0;
};

// One initiator/target rail pairing within a lane and its QPs.
struct LanePair {
  uint16_t initiator_rail = 0;
  uint16_t target_rail = 0;
  RailInfo initiator;           // addressing of the initiator's port
  std::vector<QpAddr> qps;      // initiator QPs (request) or target QPs (ack)
};

struct ConnectLane {
  std::vector<LanePair> pairs;
};

struct ConnectLaneAck {
  uint32_t lane_id = 0;
  std::vector<std::vector<QpAddr>> qps;  // per pair, target QPs
};

struct RegionInfo {
  uint64_t base = 0;
  uint64_t len = 0;
  std::vector<uint32_t> rkeys;  // per target rail
  uint8_t is_device = 0;
  uint8_t ipc_capable = 0;
  uint64_t alloc_base = 0;      // CUDA allocation holding base
  uint8_t ipc_handle[64] = {0};
  uint8_t uuid[16] = {0};
};

class WireWriter {
 public:
  void U8(uint8_t v) { buf_.push_back(static_cast<char>(v)); }
  void U16(uint16_t v) { Raw(&v, 2); }
  void U32(uint32_t v) { Raw(&v, 4); }
  void U64(uint64_t v) { Raw(&v, 8); }
  void Raw(const void* p, size_t n) {
    const char* c = static_cast<const char*>(p);
    buf_.insert(buf_.end(), c, c + n);
  }
  void Str(const std::string& s) {
    U16(static_cast<uint16_t>(s.size()));
    Raw(s.data(), s.size());
  }
  const std::vector<char>& bytes() const { return buf_; }

 private:
  std::vector<char> buf_;
};

class WireReader {
 public:
  WireReader(const char* p, size_t n) : p_(p), n_(n) {}
  bool U8(uint8_t* v) { return Raw(v, 1); }
  bool U16(uint16_t* v) { return Raw(v, 2); }
  bool U32(uint32_t* v) { return Raw(v, 4); }
  bool U64(uint64_t* v) { return Raw(v, 8); }
  bool Raw(void* out, size_t n) {
    if (off_ > n_ || n_ - off_ < n) return false;
    std::memcpy(out, p_ + off_, n);
    off_ += n;
    return true;
  }
  bool Str(std::string* s) {
    uint16_t n = 0;
    if (!U16(&n) || n_ - off_ < n) return false;
    s->assign(p_ + off_, n);
    off_ += n;
    return true;
  }
  bool Done() const { return off_ == n_; }
  size_t Remaining() const { return off_ <= n_ ? n_ - off_ : 0; }

 private:
  const char* p_;
  size_t n_;
  size_t off_ = 0;
};

inline void EncodeIdentity(const Identity& id, WireWriter* w) {
  w->U32(kWireMagic);
  w->U16(kWireVersion);
  w->Str(id.host_key);
  w->U32(id.pid);
}

inline bool DecodeIdentity(WireReader* r, Identity* id) {
  uint32_t magic = 0;
  uint16_t version = 0;
  return r->U32(&magic) && magic == kWireMagic && r->U16(&version) &&
         version == kWireVersion && r->Str(&id->host_key) && r->U32(&id->pid);
}

inline void EncodeRail(const RailInfo& rail, WireWriter* w) {
  w->Str(rail.name);
  w->U16(rail.lid);
  w->Raw(rail.gid, 16);
}

inline bool DecodeRail(WireReader* r, RailInfo* rail) {
  return r->Str(&rail->name) && r->U16(&rail->lid) && r->Raw(rail->gid, 16);
}

inline void EncodeHelloAck(const Identity& id, const std::vector<RailInfo>& rails,
                           WireWriter* w) {
  EncodeIdentity(id, w);
  w->U16(static_cast<uint16_t>(rails.size()));
  for (const RailInfo& rail : rails) EncodeRail(rail, w);
}

inline bool DecodeHelloAck(WireReader* r, Identity* id,
                           std::vector<RailInfo>* rails) {
  uint16_t n = 0;
  if (!DecodeIdentity(r, id) || !r->U16(&n)) return false;
  rails->assign(n, RailInfo{});
  for (RailInfo& rail : *rails) {
    if (!DecodeRail(r, &rail)) return false;
  }
  return r->Done();
}

inline void EncodeQps(const std::vector<QpAddr>& qps, WireWriter* w) {
  w->U16(static_cast<uint16_t>(qps.size()));
  for (const QpAddr& qp : qps) {
    w->U32(qp.qpn);
    w->U32(qp.psn);
  }
}

inline bool DecodeQps(WireReader* r, std::vector<QpAddr>* qps) {
  uint16_t n = 0;
  if (!r->U16(&n)) return false;
  qps->assign(n, QpAddr{});
  for (QpAddr& qp : *qps) {
    if (!r->U32(&qp.qpn) || !r->U32(&qp.psn)) return false;
  }
  return true;
}

inline void EncodeConnectLane(const ConnectLane& m, WireWriter* w) {
  w->U16(static_cast<uint16_t>(m.pairs.size()));
  for (const LanePair& p : m.pairs) {
    w->U16(p.initiator_rail);
    w->U16(p.target_rail);
    EncodeRail(p.initiator, w);
    EncodeQps(p.qps, w);
  }
}

inline bool DecodeConnectLane(WireReader* r, ConnectLane* m) {
  uint16_t n = 0;
  if (!r->U16(&n)) return false;
  m->pairs.assign(n, LanePair{});
  for (LanePair& p : m->pairs) {
    if (!r->U16(&p.initiator_rail) || !r->U16(&p.target_rail) ||
        !DecodeRail(r, &p.initiator) || !DecodeQps(r, &p.qps)) {
      return false;
    }
  }
  return r->Done();
}

inline void EncodeConnectLaneAck(const ConnectLaneAck& m, WireWriter* w) {
  w->U32(m.lane_id);
  w->U16(static_cast<uint16_t>(m.qps.size()));
  for (const auto& qps : m.qps) EncodeQps(qps, w);
}

inline bool DecodeConnectLaneAck(WireReader* r, ConnectLaneAck* m) {
  uint16_t n = 0;
  if (!r->U32(&m->lane_id) || !r->U16(&n)) return false;
  m->qps.assign(n, {});
  for (auto& qps : m->qps) {
    if (!DecodeQps(r, &qps)) return false;
  }
  return r->Done();
}

inline void EncodeRegions(const std::vector<RegionInfo>& regions, WireWriter* w) {
  w->U32(static_cast<uint32_t>(regions.size()));
  for (const RegionInfo& g : regions) {
    w->U64(g.base);
    w->U64(g.len);
    w->U16(static_cast<uint16_t>(g.rkeys.size()));
    for (uint32_t k : g.rkeys) w->U32(k);
    w->U8(g.is_device);
    w->U8(g.ipc_capable);
    w->U64(g.alloc_base);
    w->Raw(g.ipc_handle, sizeof(g.ipc_handle));
    w->Raw(g.uuid, sizeof(g.uuid));
  }
}

inline bool DecodeRegions(WireReader* r, std::vector<RegionInfo>* regions) {
  uint32_t n = 0;
  // Each entry is at least 108 bytes: never allocate for more than fit.
  if (!r->U32(&n) || n > r->Remaining() / 108) return false;
  regions->assign(n, RegionInfo{});
  for (RegionInfo& g : *regions) {
    uint16_t nk = 0;
    if (!r->U64(&g.base) || !r->U64(&g.len) || !r->U16(&nk)) return false;
    g.rkeys.assign(nk, 0);
    for (uint32_t& k : g.rkeys) {
      if (!r->U32(&k)) return false;
    }
    if (!r->U8(&g.is_device) || !r->U8(&g.ipc_capable) ||
        !r->U64(&g.alloc_base) || !r->Raw(g.ipc_handle, sizeof(g.ipc_handle)) ||
        !r->Raw(g.uuid, sizeof(g.uuid))) {
      return false;
    }
  }
  return r->Done();
}

// A batch entry after coalescing: [src, src+len) -> [dst, dst+len).
struct Range {
  uint64_t src;
  uint64_t dst;
  uint64_t len;
};

// Merges entries whose source and destination both continue the previous
// one, after ordering by source. Zero-length entries are dropped.
inline std::vector<Range> CoalesceRanges(std::vector<Range> in) {
  std::vector<Range> out;
  if (in.empty()) return out;
  std::sort(in.begin(), in.end(),
            [](const Range& a, const Range& b) { return a.src < b.src; });
  out.reserve(in.size());
  for (const Range& r : in) {
    if (r.len == 0) continue;
    if (!out.empty()) {
      Range& last = out.back();
      if (last.src + last.len == r.src && last.dst + last.len == r.dst) {
        last.len += r.len;
        continue;
      }
    }
    out.push_back(r);
  }
  return out;
}

}  // namespace xfer
}  // namespace dfkv

#endif  // DFKV_XFER_XFER_WIRE_H_
