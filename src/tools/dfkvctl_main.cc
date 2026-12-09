/* dfkvctl — CLI for a dfkv cluster.
 *   dfkvctl --members "n=ip:port,..." put   <key> <value>
 *   dfkvctl --members "n=ip:port,..." get   <key>
 *   dfkvctl --members "n=ip:port,..." exist <key>
 *   dfkvctl stat <node-ip:port>           # fetch a node's Prometheus metrics
 *   dfkvctl ring --mds <ep,...> --group <g> [--allow-empty] [--json]  # show the cluster ring + vnode share
 *     --json prints the same view as one JSON document for scripts; the table is for people.
 *   dfkvctl clients --mds <ep,...> --group <g>        # list cache consumers (inference instances)
 *   dfkvctl member fence|unfence <id> --mds <ep,...> --group <g>  # take a node out of / back into the ring
 *   dfkvctl member fenced --mds <ep,...> --group <g>  # list fenced nodes (MDS with DFKV_MDS_FENCING=1)
 *   dfkvctl stat --all --mds <ep,...> --group <g> [--stat-port <p>]  # per-node metrics + aggregate
 *     The MDS now hands back each node's TCP stat port (MemberInfo.tcp_port), so stat --all
 *     reaches nodes automatically even in RDMA deploys. --stat-port <p> stays as a manual
 *     override (e.g. for older servers that predate tcp_port registration).
 * Native data commands require --namespace <model/raw-layout schema identity>. */
#include <cerrno>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "utils/con_hash.h"
#include "client/kv_client.h"
#include "mds/mds_member_poller.h"
#include "common/membership.h"
#include "utils/prom_parse.h"
#include "transport/tcp_transport.h"
#include "common/version.h"
#include "utils/wire_limits.h"

using namespace dfkv;  // NOLINT

static std::vector<std::string> SplitCsv(const std::string& s) {
  std::vector<std::string> out;
  for (size_t i = 0, j; i <= s.size(); i = j + 1) {
    j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    if (j > i) out.push_back(s.substr(i, j - i));
  }
  return out;
}

// One-shot MDS member query via the poller (PollOnce fires the callback on the
// first epoch). Returns true if the MDS answered.
static bool QueryMembers(const std::string& mds, const std::string& group,
                         std::vector<MemberInfo>* out) {
  auto eps = SplitCsv(mds);
  if (eps.empty()) return false;
  bool got = false;
  MdsMemberPoller poller(eps, group,
                         [&](const std::vector<MemberInfo>& ms) { *out = ms; got = true; },
                         1000, 2000);
  // Try up to one full round of the endpoint list: PollOnce picks a single MDS
  // per call and MarkFailed's backoff steers the next Pick to a different one,
  // so a dead first endpoint no longer fails the whole command while other MDS
  // instances are healthy (RUNBOOK uses `dfkvctl ring` to verify upgrades).
  for (size_t i = 0; i < eps.size() && !got; ++i) poller.PollOnce();
  return got;
}

// One-shot MDS client-list query via the poller (PollOnce fires the callback on
// the first epoch). Returns true if the MDS answered. Mirrors QueryMembers but
// carries kListClients so the MDS reads /clients/<id> instead of /members/<id>.
static bool QueryClients(const std::string& mds, const std::string& group,
                         std::vector<MemberInfo>* out) {
  auto eps = SplitCsv(mds);
  if (eps.empty()) return false;
  bool got = false;
  // Reuse the member poller's endpoint failover by issuing a single kListClients
  // roundtrip per endpoint — the poller's Pick/MarkFailed steers the next try.
  for (const auto& ep : eps) {
    int fd = net::Dial(ep, 2000, 2000);
    if (fd < 0) continue;
    char pre[kReqPrefix];
    EncodeReq(pre, WireOp::kListClients, BlockKey{}, 0, 0, group.size());
    // An empty group is a valid query (server-side default group): it must not
    // short-circuit the send into a fake failure ('&&' bug — poller uses '||').
    bool ok = net::WriteAll(fd, pre, kReqPrefix) &&
              (group.empty() || net::WriteAll(fd, group.data(), group.size()));
    std::string data;
    if (ok) {
      char rp[kRespPrefix];
      Status st = Status::kInvalid;
      uint64_t dlen = 0;
      ok = net::ReadAll(fd, rp, kRespPrefix) &&
           DecodeResp(rp, &st, &dlen, wire_limits::kMdsMaxRespData) && st == Status::kOk;
      if (ok) { data.resize(dlen); ok = (dlen == 0) || net::ReadAll(fd, &data[0], dlen); }
    }
    ::close(fd);
    if (!ok) continue;
    uint64_t epoch = 0;
    if (DecodeMembers(data.data(), data.size(), out, &epoch)) { got = true; break; }
  }
  return got;
}

static bool QueryTopology(const std::string& mds, const std::string& group,
                          std::vector<MemberInfo>* out) {
  for (const auto& ep : SplitCsv(mds)) {
    int fd = net::Dial(ep, 2000, 2000);
    if (fd < 0) continue;
    char pre[kReqPrefix];
    EncodeReq(pre, WireOp::kListTopology, BlockKey{}, 0, 0, group.size());
    bool ok = net::WriteAll(fd, pre, kReqPrefix) &&
              (group.empty() ||
               net::WriteAll(fd, group.data(), group.size()));
    std::string data;
    if (ok) {
      char rp[kRespPrefix];
      Status st = Status::kInvalid;
      uint64_t dlen = 0;
      ok = net::ReadAll(fd, rp, kRespPrefix) &&
           DecodeResp(rp, &st, &dlen, wire_limits::kMdsMaxRespData) &&
           st == Status::kOk;
      if (ok) {
        data.resize(dlen);
        ok = dlen == 0 || net::ReadAll(fd, &data[0], dlen);
      }
    }
    ::close(fd);
    uint64_t epoch = 0;
    if (ok && DecodeMembers(data.data(), data.size(), out, &epoch)) return true;
  }
  // Pre-health MDS versions do not recognize kListTopology.
  return QueryMembers(mds, group, out);
}

static std::string IbHealthSummary(const MemberInfo& member) {
  if (!member.has_health) return "unknown";
  std::string out;
  for (const auto& device : member.health.ib_devices) {
    if (!out.empty()) out += ",";
    out += device.name + ":";
    out += device.query_ok
               ? std::string(IbPortStateName(device.port_state)) + "/" +
                     IbPhysStateName(device.phys_state)
               : "QUERY_FAILED";
  }
  return out.empty() ? "none" : out;
}
static const char* MemberStatus(const MemberInfo& member) {
  if (!member.RingEligible()) return "DEGRADED";
  if (!member.has_health) return "ACTIVE";
  size_t active = 0;
  for (const auto& device : member.health.ib_devices)
    if (device.healthy()) ++active;
  if (active == 0) return "DEGRADED";
  return active == member.health.ib_devices.size() ? "ACTIVE" : "PARTIAL";
}

// Extract the value of `key=` from a "k=v,k=v" info string, or "" if absent.
static std::string InfoField(const std::string& info, const std::string& key) {
  std::string tok = key + "=";
  size_t p = info.find(tok);
  if (p == std::string::npos) return "";
  p += tok.size();
  size_t e = info.find(',', p);
  return info.substr(p, (e == std::string::npos ? info.size() : e) - p);
}

// Raw kListGroups roundtrip against any one reachable MDS endpoint: returns
// the newline-joined distinct group names.
static bool QueryGroups(const std::string& mds, std::vector<std::string>* out) {
  for (const auto& ep : SplitCsv(mds)) {
    int fd = net::Dial(ep, 2000, 2000);
    if (fd < 0) continue;
    char pre[kReqPrefix];
    EncodeReq(pre, WireOp::kListGroups, BlockKey{}, 0, 0, 0);
    bool ok = net::WriteAll(fd, pre, kReqPrefix);
    std::string data;
    if (ok) {
      char rp[kRespPrefix];
      Status st = Status::kInvalid;
      uint64_t dlen = 0;
      ok = net::ReadAll(fd, rp, kRespPrefix) &&
           DecodeResp(rp, &st, &dlen, wire_limits::kMdsMaxRespData) && st == Status::kOk;
      if (ok) { data.resize(dlen); ok = (dlen == 0) || net::ReadAll(fd, &data[0], dlen); }
    }
    ::close(fd);
    if (!ok) continue;
    out->clear();
    size_t i = 0;
    while (i <= data.size()) {
      size_t nl = data.find('\n', i);
      if (nl == std::string::npos) nl = data.size();
      if (nl > i) out->push_back(data.substr(i, nl - i));
      if (nl == data.size()) break;
      i = nl + 1;
    }
    return true;
  }
  return false;
}

static std::string HumanBytes(uint64_t b) {
  const char* u[] = {"B", "K", "M", "G", "T", "P"};
  double v = static_cast<double>(b);
  int i = 0;
  while (v >= 1024.0 && i < 5) { v /= 1024.0; ++i; }
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.1f%s", v, u[i]);
  return buf;
}

// hits/(hits+misses) as "83.4%", or "-" when there were no lookups.
static std::string Percent(uint64_t hits, uint64_t misses) {
  if (hits + misses == 0) return "-";
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%.1f%%",
                100.0 * static_cast<double>(hits) / static_cast<double>(hits + misses));
  return buf;
}

static std::string HumanSecs(uint64_t s) {
  char buf[32];
  if (s >= 86400) std::snprintf(buf, sizeof(buf), "%llud%lluh", (unsigned long long)s / 86400, ((unsigned long long)s % 86400) / 3600);
  else if (s >= 3600) std::snprintf(buf, sizeof(buf), "%lluh%llum", (unsigned long long)s / 3600, ((unsigned long long)s % 3600) / 60);
  else std::snprintf(buf, sizeof(buf), "%llum", (unsigned long long)s / 60);
  return buf;
}

// Per-ring runtime stats straight from the MDS (values ride each member's
// heartbeat, ~10s freshness): the fleet answer without touching any node.
// dfkvctl stat --all remains the per-node deep-dive (full /metrics).
static int CmdStats(const std::string& mds, const std::string& group) {
  if (mds.empty()) { std::fprintf(stderr, "stats needs --mds ip:port[,...]\n"); return 2; }
  std::vector<MemberInfo> ms;
  if (!QueryMembers(mds, group, &ms)) { std::fprintf(stderr, "stats: MDS query failed\n"); return 1; }
  if (ms.empty()) {
    std::fprintf(stderr, "stats: group=%s has an empty placement ring\n",
                 group.c_str());
    return 1;
  }
  std::printf("group=%s members=%zu (stats as of each node's last heartbeat)\n", group.c_str(), ms.size());
  // HIT% counts GETs, which clients send only for keys an Exist found, so it
  // sits near 100%; EXIST% is the lookup hit rate ("-" from older nodes).
  std::printf("%-16s %6s %14s %5s %8s %6s %6s %7s %6s %7s %8s %7s\n",
              "ID", "WEIGHT", "USED/CAP", "UTIL", "OBJ", "HIT%", "EXIST%", "EVIC", "BUSY", "DIO-FB", "RAM-USED", "UPTIME");
  MemberStats sum;
  uint64_t missing = 0;
  for (const auto& m : ms) {
    if (!m.has_stats) {
      std::printf("%-16s %6u %14s\n", m.id.c_str(), m.weight, "(no stats: pre-upgrade node)");
      ++missing;
      continue;
    }
    const MemberStats& st = m.stats;
    const double util = st.capacity_bytes
        ? 100.0 * static_cast<double>(st.used_bytes) / static_cast<double>(st.capacity_bytes) : 0.0;
    const uint64_t lookups = st.hits_total + st.misses_total;
    const double hitp = lookups ? 100.0 * static_cast<double>(st.hits_total) / static_cast<double>(lookups) : 0.0;
    std::printf("%-16s %6u %14s %4.0f%% %8llu %5.1f%% %6s %7llu %6llu %7llu %8s %7s\n",
                m.id.c_str(), m.weight,
                (HumanBytes(st.used_bytes) + "/" + HumanBytes(st.capacity_bytes)).c_str(), util,
                (unsigned long long)st.objects, hitp,
                Percent(st.exist_hits_total, st.exist_misses_total).c_str(),
                (unsigned long long)st.evictions_total, (unsigned long long)st.put_busy_total,
                (unsigned long long)st.dio_write_fallbacks,
                st.ram_used_bytes ? HumanBytes(st.ram_used_bytes).c_str() : "-",
                HumanSecs(st.uptime_seconds).c_str());
    sum.capacity_bytes += st.capacity_bytes; sum.used_bytes += st.used_bytes;
    sum.objects += st.objects; sum.hits_total += st.hits_total; sum.misses_total += st.misses_total;
    sum.evictions_total += st.evictions_total; sum.put_busy_total += st.put_busy_total;
    sum.dio_write_fallbacks += st.dio_write_fallbacks; sum.ram_used_bytes += st.ram_used_bytes;
    sum.exist_hits_total += st.exist_hits_total; sum.exist_misses_total += st.exist_misses_total;
  }
  const uint64_t lk = sum.hits_total + sum.misses_total;
  // Surface registered consumers on the same line so `dfkvctl stats` answers
  // "and who is using this ring" without a second command.
  std::vector<MemberInfo> cs;
  const bool clients_ok = QueryClients(mds, group, &cs);
  const std::string clients =
      clients_ok ? std::to_string(cs.size()) : std::string("unavailable");
  std::printf("-- group=%s: %zu nodes  %s/%s (%.0f%%)  hit %.1f%%  exist-hit %s  evic %llu  busy %llu  dio-fb %llu  ram %s  stats-missing %llu  clients %s\n",
              group.c_str(), ms.size(), HumanBytes(sum.used_bytes).c_str(), HumanBytes(sum.capacity_bytes).c_str(),
              sum.capacity_bytes ? 100.0 * (double)sum.used_bytes / (double)sum.capacity_bytes : 0.0,
              lk ? 100.0 * (double)sum.hits_total / (double)lk : 0.0,
              Percent(sum.exist_hits_total, sum.exist_misses_total).c_str(),
              (unsigned long long)sum.evictions_total, (unsigned long long)sum.put_busy_total,
              (unsigned long long)sum.dio_write_fallbacks, HumanBytes(sum.ram_used_bytes).c_str(),
              (unsigned long long)missing, clients.c_str());
  if (!clients_ok)
    std::fprintf(stderr, "stats: client inventory query failed\n");
  return clients_ok ? 0 : 1;
}

static int CmdStatsAllGroups(const std::string& mds) {
  std::vector<std::string> groups;
  if (!QueryGroups(mds, &groups)) { std::fprintf(stderr, "stats --all: kListGroups failed (MDS < 1.10?)\n"); return 1; }
  if (groups.empty()) { std::printf("no groups registered\n"); return 0; }
  int rc = 0;
  for (size_t i = 0; i < groups.size(); ++i) {
    if (i) std::printf("\n");
    rc |= CmdStats(mds, groups[i]);
  }
  return rc;
}

// A JSON string literal. Member fields come off the wire and are bytes, not
// text: anything outside printable ASCII is written as \u00XX of the byte, so
// the document is valid JSON whatever a node reported (a byte >= 0x80 reads
// back as the code point of the same value).
static std::string JsonString(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += static_cast<char>(c);
    } else if (c < 0x20 || c >= 0x7f) {
      char escaped[8];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
      out += escaped;
    } else {
      out += static_cast<char>(c);
    }
  }
  return out + "\"";
}

// `ring --json`: the table's content as one document. Fields are only ever
// added. placement_epoch is MembersEpoch over the eligible members -- the
// value the MDS and clients compare to detect a ring change -- and is a
// string because consumers that read numbers as doubles cannot hold 64 bits.
static void PrintRingJson(const std::string& group,
                          const std::vector<MemberInfo>& ms,
                          const std::map<std::string, size_t>& points,
                          size_t total) {
  std::vector<MemberInfo> placement;
  for (const auto& m : ms)
    if (m.RingEligible()) placement.push_back(m);
  std::printf("{\"group\":%s,\"ring_points\":%zu,\"placement_epoch\":\"%llu\","
              "\"members\":[",
              JsonString(group).c_str(), total,
              static_cast<unsigned long long>(MembersEpoch(placement)));
  bool first = true;
  for (const auto& m : ms) {
    const auto it = points.find(m.id);
    const size_t v = it == points.end() ? 0 : it->second;
    const double share =
        total ? 100.0 * static_cast<double>(v) / static_cast<double>(total)
              : 0.0;
    // status stays the rail health; draining is its own field (the table's
    // STATUS column shows DRAINING instead).
    std::printf("%s\n{\"id\":%s,\"ip\":%s,\"port\":%u,\"status\":\"%s\","
                "\"eligible\":%s,\"weight\":%u,\"vnodes\":%zu,"
                "\"share_percent\":%.1f,\"ib_health\":%s,\"info\":%s,"
                "\"draining\":%s}",
                first ? "" : ",", JsonString(m.id).c_str(),
                JsonString(m.ip).c_str(), m.port, MemberStatus(m),
                m.RingEligible() ? "true" : "false", m.weight, v, share,
                JsonString(IbHealthSummary(m)).c_str(),
                JsonString(m.info).c_str(), m.draining ? "true" : "false");
    first = false;
  }
  std::printf("%s]}\n", first ? "" : "\n");
}

// `drain <node-ip:tcp-port> [--undrain]`: one kDrain to the node. It answers
// once its MDS has the record in the new state (the node waits up to 15 s).
static int CmdDrain(const std::string& node, bool on) {
  int fd = net::Dial(node, 2000, 20000);
  if (fd < 0) {
    std::fprintf(stderr, "drain: cannot connect to %s\n", node.c_str());
    return 1;
  }
  const char flag = on ? 1 : 0;
  char pre[kReqPrefix];
  EncodeReq(pre, WireOp::kDrain, BlockKey{}, 0, 0, 1);
  bool ok = net::WriteAll(fd, pre, kReqPrefix) && net::WriteAll(fd, &flag, 1);
  Status st = Status::kInvalid;
  if (ok) {
    char rp[kRespPrefix];
    uint64_t dlen = 0;
    ok = net::ReadAll(fd, rp, kRespPrefix) &&
         DecodeResp(rp, &st, &dlen, wire_limits::kMdsMaxRespData);
    std::string data(dlen, '\0');
    if (ok && dlen) ok = net::ReadAll(fd, &data[0], dlen);
  }
  ::close(fd);
  if (!ok) {
    std::fprintf(stderr, "drain: no answer from %s\n", node.c_str());
    return 1;
  }
  if (st == Status::kOk) {
    std::printf("%s %s\n", node.c_str(), on ? "draining" : "not draining");
    return 0;
  }
  if (st == Status::kInvalid)
    std::fprintf(stderr,
                 "drain: %s does not drain (DFKV_DRAIN is off, it has no MDS, "
                 "or it is older than 2.43)\n", node.c_str());
  else
    std::fprintf(stderr,
                 "drain: %s is %s, but its MDS has not taken the record yet; "
                 "it goes with the next heartbeat (or run this again)\n",
                 node.c_str(), on ? "draining" : "not draining");
  return 1;
}

static int CmdRing(const std::string& mds, const std::string& group,
                   bool allow_empty, bool json) {
  if (mds.empty()) { std::fprintf(stderr, "ring needs --mds ip:port[,...]\n"); return 2; }
  std::vector<MemberInfo> ms;
  if (!QueryTopology(mds, group, &ms)) { std::fprintf(stderr, "ring: MDS query failed\n"); return 1; }
  if (ms.empty()) {
    if (json) {
      PrintRingJson(group, ms, {}, 0);
    } else {
      std::printf("group=%s members=0 ring_points=0\n", group.c_str());
      std::printf("%-16s %-22s %6s %8s %7s  %s\n",
                  "ID", "ADDR", "WEIGHT", "VNODES", "SHARE", "INFO");
    }
    if (!allow_empty) {
      std::fprintf(stderr, "ring: group=%s has no registered cache nodes\n",
                   group.c_str());
      return 1;
    }
    return 0;
  }
  ConHash ring;
  size_t eligible = 0;
  for (const auto& m : ms) {
    if (!m.RingEligible()) continue;
    ring.AddNode(m.id, m.weight);
    ++eligible;
  }
  ring.Build();
  auto pc = ring.NodePointCounts();
  size_t total = ring.RingSize();
  if (json) {
    PrintRingJson(group, ms, pc, total);
  } else {
    std::printf("group=%s members=%zu eligible=%zu ring_points=%zu\n",
                group.c_str(), ms.size(), eligible, total);
    std::printf("%-16s %-22s %-9s %6s %8s %7s %-30s %s\n",
                "ID", "ADDR", "STATUS", "WEIGHT", "VNODES", "SHARE",
                "IB-HEALTH", "INFO");
    for (const auto& m : ms) {
      std::string addr = m.ip + ":" + std::to_string(m.port);
      size_t v = pc.count(m.id) ? pc[m.id] : 0;
      double share = total ? 100.0 * static_cast<double>(v) / static_cast<double>(total) : 0.0;
      // INFO = the node's self-description from register/heartbeat (version, engine,
      // cap, ...). "-" = node predates info reporting (itself a version signal).
      std::printf("%-16s %-22s %-9s %6u %8zu %6.1f%% %-30s %s\n",
                  m.id.c_str(), addr.c_str(),
                  m.draining ? "DRAINING" : MemberStatus(m), m.weight, v, share,
                  IbHealthSummary(m).c_str(),
                  m.info.empty() ? "-" : m.info.c_str());
    }
  }
  if (eligible == 0 && !allow_empty) {
    std::fprintf(stderr,
                 "ring: group=%s has no health-eligible cache nodes\n",
                 group.c_str());
    return 1;
  }
  return 0;
}

// One MDS request, tried on each endpoint until one answers. Returns the
// status of the answer, kIOError if none answered.
static Status MdsCall(const std::string& mds, WireOp op,
                      const std::string& payload, std::string* data) {
  for (const auto& ep : SplitCsv(mds)) {
    int fd = net::Dial(ep, 2000, 5000);
    if (fd < 0) continue;
    char pre[kReqPrefix];
    EncodeReq(pre, op, BlockKey{}, 0, 0, payload.size());
    bool ok = net::WriteAll(fd, pre, kReqPrefix) &&
              (payload.empty() ||
               net::WriteAll(fd, payload.data(), payload.size()));
    Status st = Status::kIOError;
    if (ok) {
      char rp[kRespPrefix];
      uint64_t dlen = 0;
      ok = net::ReadAll(fd, rp, kRespPrefix) &&
           DecodeResp(rp, &st, &dlen, wire_limits::kMdsMaxRespData);
      if (ok && st == Status::kOk) {
        data->resize(dlen);
        ok = dlen == 0 || net::ReadAll(fd, &(*data)[0], dlen);
      }
    }
    ::close(fd);
    if (ok) return st;
  }
  return Status::kIOError;
}

// dfkvctl member fence|unfence <id> | fenced: one step takes a node out of
// the ring (its heartbeats are refused, its record deleted) whether or not
// it is still running, until it is unfenced. Needs DFKV_MDS_FENCING=1 on
// every MDS of the group.
static int CmdMember(const std::string& mds, const std::string& group,
                     const std::vector<std::string>& pos) {
  if (mds.empty() || pos.size() < 2) {
    std::fprintf(stderr, "member fence|unfence <id> | member fenced  (--mds <ep,...> --group <g>)\n");
    return 2;
  }
  std::string data;
  const std::string& sub = pos[1];
  if (sub == "fenced") {
    const Status st = MdsCall(mds, WireOp::kListFenced, group, &data);
    if (st != Status::kOk) {
      std::fprintf(stderr, "member fenced: %s%s\n", StatusName(st),
                   st == Status::kInvalid ? " (is DFKV_MDS_FENCING=1 set on the MDS?)" : "");
      return 1;
    }
    std::printf("group=%s fenced=%s\n", group.c_str(), data.empty() ? "(none)" : "");
    if (!data.empty()) std::printf("%s\n", data.c_str());
    return 0;
  }
  if ((sub != "fence" && sub != "unfence") || pos.size() < 3) {
    std::fprintf(stderr, "member fence|unfence <id>\n");
    return 2;
  }
  const Status st =
      MdsCall(mds, sub == "fence" ? WireOp::kFenceMember : WireOp::kUnfenceMember,
              group + "\n" + pos[2], &data);
  if (st != Status::kOk) {
    std::fprintf(stderr, "member %s %s: %s%s\n", sub.c_str(), pos[2].c_str(),
                 StatusName(st),
                 st == Status::kInvalid ? " (is DFKV_MDS_FENCING=1 set on the MDS?)" : "");
    return 1;
  }
  std::printf("%s group=%s id=%s\n", sub == "fence" ? "fenced" : "unfenced",
              group.c_str(), pos[2].c_str());
  return 0;
}

static int CmdClients(const std::string& mds, const std::string& group) {
  if (mds.empty()) { std::fprintf(stderr, "clients needs --mds ip:port[,...]\n"); return 2; }
  std::vector<MemberInfo> cs;
  if (!QueryClients(mds, group, &cs)) { std::fprintf(stderr, "clients: MDS query failed\n"); return 1; }
  std::printf("group=%s clients=%zu (only upgraded clients register)\n", group.c_str(), cs.size());
  if (cs.empty()) return 0;
  std::printf("%-28s %-10s %-24s %-14s %-8s %s\n", "ID", "TYPE", "MODEL", "ROLE", "TP", "INFO");
  for (const auto& m : cs) {
    std::string type = InfoField(m.info, "type");
    std::string model = InfoField(m.info, "model");
    std::string role = InfoField(m.info, "role");
    std::string tp = InfoField(m.info, "tp_size");
    std::printf("%-28s %-10s %-24s %-14s %-8s %s\n", m.id.c_str(),
                type.empty() ? "-" : type.c_str(),
                model.empty() ? "-" : model.c_str(),
                role.empty() ? "-" : role.c_str(),
                tp.empty() ? "-" : tp.c_str(),
                m.info.empty() ? "-" : m.info.c_str());
  }
  return 0;
}

static int CmdStatAll(const std::string& mds, const std::string& group,
                      uint32_t stat_port) {
  if (mds.empty()) { std::fprintf(stderr, "stat --all needs --mds ip:port[,...]\n"); return 2; }
  std::vector<MemberInfo> ms;
  if (!QueryMembers(mds, group, &ms)) { std::fprintf(stderr, "stat --all: MDS query failed\n"); return 1; }
  if (ms.empty()) {
    std::fprintf(stderr, "stat --all: group=%s has an empty placement ring\n",
                 group.c_str());
    return 1;
  }
  TcpTransport t; t.set_timeouts(2000, 3000);
  uint64_t T_used = 0, T_obj = 0, T_hit = 0, T_miss = 0, T_w = 0, T_r = 0;
  uint64_t unreachable = 0, unhealthy = 0, unknown = 0;
  std::printf("%-14s %-20s %-10s %6s %6s %5s %5s %7s %10s %9s %9s %9s %6s\n",
              "ID", "ADDR", "VERSION", "READY", "HEALTH", "MDS", "RDMA",
              "RD-ERR", "USED_MB", "OBJECTS", "HITS", "MISSES", "HIT%");
  for (const auto& m : ms) {
    // Port to reach kStats on: an explicit --stat-port wins; else the server-registered
    // TCP wire/stat port from the MDS (m.tcp_port); else fall back to the member's data
    // port (the rdma-port in an RDMA deploy, where it prints unreachable).
    uint32_t sp = stat_port ? stat_port : (m.tcp_port ? m.tcp_port : m.port);
    const std::string version = InfoField(m.info, "ver");
    std::string addr = m.ip + ":" + std::to_string(sp), text;
    if (t.Stats(addr, &text) != Status::kOk) {
      std::printf("%-14s %-20s %-10s   (unreachable)\n", m.id.c_str(),
                  addr.c_str(), version.empty() ? "-" : version.c_str());
      ++unreachable;
      continue;
    }
    uint64_t ready = 0, health = 0, mds_health = 0, rdma_ready = 0;
    const bool has_ready = PromMetricValue(text, "dfkv_server_ready", &ready);
    const bool has_health =
        PromMetricValue(text, "dfkv_server_healthy", &health);
    const bool has_mds =
        PromMetricValue(text, "dfkv_mds_heartbeat_healthy", &mds_health);
    const bool has_rdma =
        PromMetricValue(text, "dfkv_rdma_v2_ready", &rdma_ready);
    auto state = [](bool present, uint64_t value) {
      return present ? (value ? "yes" : "NO") : "-";
    };
    const bool bad = (has_ready && !ready) || (has_health && !health) ||
                     (has_mds && !mds_health) || (has_rdma && !rdma_ready);
    if (bad) ++unhealthy;
    if (!has_ready || !has_health) ++unknown;
    uint64_t used = PromMetricValue(text, "dfkv_used_bytes");
    uint64_t obj = PromMetricValue(text, "dfkv_objects");
    uint64_t hit = PromMetricValue(text, "dfkv_cache_hit_total");
    uint64_t miss = PromMetricValue(text, "dfkv_cache_miss_total");
    uint64_t w = PromMetricValue(text, "dfkv_bytes_written_total");
    uint64_t r = PromMetricValue(text, "dfkv_bytes_read_total");
    uint64_t rdma_errors =
        PromMetricValue(text, "dfkv_rdma_completion_errors_total");
    double hr = (hit + miss) ? 100.0 * static_cast<double>(hit) /
                                  static_cast<double>(hit + miss)
                             : 0.0;
    std::printf("%-14s %-20s %-10s %6s %6s %5s %5s %7llu %10.1f %9llu %9llu %9llu %5.1f%%\n",
                m.id.c_str(), addr.c_str(),
                version.empty() ? "-" : version.c_str(),
                state(has_ready, ready), state(has_health, health),
                state(has_mds, mds_health), state(has_rdma, rdma_ready),
                (unsigned long long)rdma_errors, used / 1048576.0,
                (unsigned long long)obj, (unsigned long long)hit,
                (unsigned long long)miss, hr);
    T_used += used; T_obj += obj; T_hit += hit; T_miss += miss; T_w += w; T_r += r;
  }
  double thr = (T_hit + T_miss) ? 100.0 * static_cast<double>(T_hit) /
                                      static_cast<double>(T_hit + T_miss)
                                : 0.0;
  std::printf("TOTAL used=%.1fMB objects=%llu hits=%llu misses=%llu hit%%=%.1f bytes_w=%llu bytes_r=%llu unreachable=%llu unhealthy=%llu health-unknown=%llu\n",
              T_used / 1048576.0, (unsigned long long)T_obj,
              (unsigned long long)T_hit, (unsigned long long)T_miss, thr,
              (unsigned long long)T_w, (unsigned long long)T_r,
              (unsigned long long)unreachable, (unsigned long long)unhealthy,
              (unsigned long long)unknown);
  return (unreachable == 0 && unhealthy == 0 && unknown == 0) ? 0 : 1;
}

static int CmdStatAllGroups(const std::string& mds, uint32_t stat_port) {
  if (mds.empty()) {
    std::fprintf(stderr, "stat --all needs --mds ip:port[,...]\n");
    return 2;
  }
  std::vector<std::string> groups;
  if (!QueryGroups(mds, &groups)) {
    std::fprintf(stderr,
                 "stat --all: group inventory query failed (MDS < 1.10?)\n");
    return 1;
  }
  if (groups.empty()) {
    std::printf("no groups registered\n");
    return 0;
  }
  int rc = 0;
  for (size_t i = 0; i < groups.size(); ++i) {
    if (i) std::printf("\n");
    std::printf("== group=%s ==\n", groups[i].c_str());
    rc |= CmdStatAll(mds, groups[i], stat_port);
  }
  return rc;
}

static std::vector<std::pair<std::string, std::string>> ParseMembers(const std::string& s) {
  std::vector<std::pair<std::string, std::string>> out;
  size_t i = 0;
  while (i <= s.size()) {
    size_t c = s.find(',', i);
    if (c == std::string::npos) c = s.size();
    std::string tok = s.substr(i, c - i);
    size_t eq = tok.find('=');
    if (eq != std::string::npos) out.emplace_back(tok.substr(0, eq), tok.substr(eq + 1));
    if (c == s.size()) break;
    i = c + 1;
  }
  return out;
}

static void PrintClientDiagnostics(const char* op, const KVClient& client,
                                   bool always) {
  const std::string text = client.MetricsSnapshot();
  const uint64_t ring = PromMetricValue(text, "dfkv_client_ring_members");
  const uint64_t io = PromMetricValue(text, "dfkv_client_io_errors_total");
  const uint64_t skipped =
      PromMetricValue(text, "dfkv_client_unhealthy_skips_total");
  const uint64_t endpoint =
      PromMetricSum(text, "dfkv_rdma_client_endpoint_errors_total");
  const uint64_t rail =
      PromMetricSum(text, "dfkv_rdma_client_rail_errors_total");
  const uint64_t timeouts =
      PromMetricValue(text, "dfkv_rdma_client_completion_timeouts_total");
  const uint64_t oversize =
      PromMetricValue(text, "dfkv_rdma_client_oversize_rejects_total");
  const uint64_t seen =
      PromMetricValue(text, "dfkv_rdma_client_max_block_seen_bytes");
  const uint64_t declared =
      PromMetricValue(text, "dfkv_rdma_client_declared_max_block_bytes");
  if (!always && ring != 0 && io == 0 && skipped == 0 && endpoint == 0 &&
      rail == 0 && timeouts == 0 && oversize == 0)
    return;  // a normal logical miss/absence
  std::fprintf(
      stderr,
      "dfkvctl %s diagnostics: ring=%llu io_errors=%llu unhealthy_skips=%llu "
      "endpoint_errors=%llu rail_errors=%llu completion_timeouts=%llu "
      "oversize_rejects=%llu max_block_seen_bytes=%llu "
      "declared_max_block_bytes=%llu\n",
      op, (unsigned long long)ring, (unsigned long long)io,
      (unsigned long long)skipped, (unsigned long long)endpoint,
      (unsigned long long)rail, (unsigned long long)timeouts,
      (unsigned long long)oversize, (unsigned long long)seen,
      (unsigned long long)declared);
}

static const char kUsage[] =
    "usage: dfkvctl [options] <command> ...\n"
    "  ring | topology            ring of a group (--json)\n"
    "  clients                    registered consumers of a group\n"
    "  stats [--all]              summary of a group (or of every group)\n"
    "  stat <ip:port> | stat --all [--stat-port <p>]\n"
    "  locate <key>               the member a key routes to\n"
    "  drain <ip:port> [--undrain] take a node out of (or back into) the ring\n"
    "  put <key> <value> | get <key> | exist <key> | rm <key>\n"
    "                             need --namespace; the ring is --members or\n"
    "                             --mds [--group]\n"
    "options (\"--\" ends them): --members name=ip:port,...\n"
    "         --mds host:port[,...]  --group <g>\n"
    "         --namespace <ns>  --all  --allow-empty  --json  --stat-port <p>\n"
    "         --undrain (drain)\n"
    "         --ring-wait-ms <ms> (MDS discovery, default 10000)\n";

int main(int argc, char** argv) {
  if (WantsVersion(argc, argv)) { std::printf("dfkvctl %s\n", Version()); return 0; }
  // A one-shot tool shares nothing with other processes: same-host dedup
  // would only create (and, with its last user, remove) a 516 MiB segment.
  ::unsetenv("DFKV_CLIENT_NODE_DEDUP");
  ::unsetenv("DFKV_CLIENT_NODE_DEDUP_GPU");
  std::string members;
  std::string key_namespace;
  std::string mds, group = "default";
  bool all = false;
  bool allow_empty = false;
  bool json = false;
  bool group_explicit = false;
  bool undrain = false;
  uint32_t stat_port = 0;  // override; 0 = use MDS-provided tcp_port, else the member's port
  int ring_wait_ms = 10000;
  std::vector<std::string> pos;
  bool options_ended = false;  // after "--", everything is positional
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (options_ended) { pos.push_back(a); continue; }
    if (a == "--") { options_ended = true; continue; }
    // A port, 1..65535 (strtoul, not stoul: the std:: variant throws). A value
    // that is not one used to be read as 0, "use the member's own port", or
    // truncated to 16 bits.
    auto nv32 = [&](uint32_t* d) {
      if (i + 1 >= argc) return;
      const char* text = argv[++i];
      errno = 0;
      char* end = nullptr;
      const unsigned long v = std::strtoul(text, &end, 0);
      if (errno != 0 || end == text || *end != '\0' || *text == '-' ||
          v < 1 || v > 65535) {
        std::fprintf(stderr, "%s must be a port (1..65535), got '%s'\n",
                     a.c_str(), text);
        std::exit(2);
      }
      *d = static_cast<uint32_t>(v);
    };
    if (a == "--members" && i + 1 < argc) members = argv[++i];
    else if (a == "--mds" && i + 1 < argc) mds = argv[++i];
    else if (a == "--group" && i + 1 < argc) {
      group = argv[++i];
      group_explicit = true;
    }
    else if (a == "--all") all = true;
    else if (a == "--allow-empty") allow_empty = true;
    else if (a == "--json") json = true;
    else if (a == "--undrain") undrain = true;
    else if (a == "--stat-port") nv32(&stat_port);
    else if (a == "--namespace" && i + 1 < argc) key_namespace = argv[++i];
    else if (a == "--ring-wait-ms" && i + 1 < argc) {
      const char* text = argv[++i];
      char* end = nullptr;
      const long v = std::strtol(text, &end, 10);
      if (end == text || *end != '\0' || v < 0 || v > 600000) {
        std::fprintf(stderr, "--ring-wait-ms must be 0..600000, got '%s'\n", text);
        return 2;
      }
      ring_wait_ms = static_cast<int>(v);
    }
    else if (a == "--help" || a == "-h") { std::fputs(kUsage, stdout); return 0; }
    else if (a.size() > 1 && a[0] == '-') {
      // An unknown option used to be taken for a positional argument.
      std::fprintf(stderr, "dfkvctl: unknown option %s\n%s", a.c_str(), kUsage);
      return 2;
    }
    else pos.push_back(a);
  }
  if (pos.empty()) { std::fputs(kUsage, stderr); return 2; }
  const std::string& cmd = pos[0];
  if (json && cmd != "ring" && cmd != "topology") {
    std::fprintf(stderr, "--json is only supported by ring/topology\n");
    return 2;
  }

  if (cmd == "ring" || cmd == "topology")
    return CmdRing(mds, group, allow_empty, json);
  if (cmd == "clients") return CmdClients(mds, group);
  if (cmd == "member") return CmdMember(mds, group, pos);
  if (cmd == "drain") {
    if (pos.size() < 2) {
      std::fprintf(stderr, "drain <node-ip:tcp-port> [--undrain]\n");
      return 2;
    }
    return CmdDrain(pos[1], !undrain);
  }

  if (cmd == "stats") {
    if (all) return CmdStatsAllGroups(mds);
    return CmdStats(mds, group);
  }
  if (cmd == "stat") {
    if (all)
      return group_explicit ? CmdStatAll(mds, group, stat_port)
                            : CmdStatAllGroups(mds, stat_port);
    if (pos.size() < 2) { std::fprintf(stderr, "stat <node-ip:port>  |  stat --all --mds ... [--stat-port <p>]\n"); return 2; }
    TcpTransport t; std::string text;
    if (t.Stats(pos[1], &text) != Status::kOk) { std::fprintf(stderr, "stat failed\n"); return 1; }
    std::fputs(text.c_str(), stdout);
    return 0;
  }

  auto mem = ParseMembers(members);
  if (mem.empty() && mds.empty()) {
    std::fprintf(stderr, "need --members name=ip:port,... or --mds host:port\n");
    return 2;
  }
  // Routing hashes the object key only, so locate needs no namespace.
  if (key_namespace.empty() && cmd != "locate") {
    std::fprintf(stderr, "need --namespace model/raw-layout-schema\n");
    return 2;
  }
  KVClient c(mem, key_namespace.empty() ? "dfkvctl/locate" : key_namespace);
  if (mem.empty()) {
    c.StartMdsDiscovery(SplitCsv(mds), group);
    if (!c.WaitForRing(ring_wait_ms)) {
      std::fprintf(stderr, "dfkvctl: no ring from %s (group %s) within %d ms\n",
                   mds.c_str(), group.c_str(), ring_wait_ms);
      return 1;
    }
  }

  if (cmd == "locate" && pos.size() >= 2) {
    const std::string owner = c.OwnerOf(pos[1]);
    if (owner.empty()) { std::printf("(no owner)\n"); return 1; }
    std::printf("%s\n", owner.c_str());
    return 0;
  }
  if (cmd == "rm" && pos.size() >= 2) {
    bool ok = c.Remove(pos[1]);
    if (!ok) PrintClientDiagnostics("rm", c, true);
    std::printf("%s\n", ok ? "OK" : "FAIL"); return ok ? 0 : 1;
  }

  if (cmd == "put" && pos.size() >= 3) {
    bool ok = c.Put(pos[1], pos[2].data(), pos[2].size());
    if (!ok) PrintClientDiagnostics("put", c, true);
    std::printf("%s\n", ok ? "OK" : "FAIL"); return ok ? 0 : 1;
  }
  if (cmd == "get" && pos.size() >= 2) {
    std::string out;
    if (!c.GetAuto(pos[1], &out)) {
      PrintClientDiagnostics("get", c, false);
      std::printf("(miss)\n");
      return 1;
    }
    std::fwrite(out.data(), 1, out.size(), stdout); std::printf("\n"); return 0;
  }
  if (cmd == "exist" && pos.size() >= 2) {
    bool e = c.Exist(pos[1]);
    if (!e) PrintClientDiagnostics("exist", c, false);
    std::printf("%s\n", e ? "true" : "false"); return e ? 0 : 1;
  }
  std::fprintf(stderr, "unknown/!args: %s\n", cmd.c_str());
  return 2;
}
