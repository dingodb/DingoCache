#include "xfer/xfer_engine.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>

#include "utils/log.h"
#include "xfer/xfer_cuda.h"
#include "xfer/xfer_wire.h"

#ifdef DFKV_WITH_RDMA
#include <infiniband/verbs.h>
#endif

namespace dfkv {
namespace xfer {
namespace {

#ifdef DFKV_WITH_RDMA

using Clock = std::chrono::steady_clock;

int64_t NowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             Clock::now().time_since_epoch())
      .count();
}

std::string HostKey() {
  char host[256] = {0};
  ::gethostname(host, sizeof(host) - 1);
  std::string boot;
  std::ifstream f("/proc/sys/kernel/random/boot_id");
  std::getline(f, boot);
  return std::string(host) + "/" + boot;
}

// "host:port" or "[v6]:port".
bool SplitHostPort(const std::string& s, std::string* host, uint16_t* port) {
  size_t colon = s.rfind(':');
  if (colon == std::string::npos || colon + 1 >= s.size()) return false;
  std::string h = s.substr(0, colon);
  if (h.size() >= 2 && h.front() == '[' && h.back() == ']') h = h.substr(1, h.size() - 2);
  long p = std::strtol(s.c_str() + colon + 1, nullptr, 10);
  if (p <= 0 || p > 65535 || h.empty()) return false;
  *host = h;
  *port = static_cast<uint16_t>(p);
  return true;
}

void SetSockTimeout(int fd, int ms) {
  timeval tv{ms / 1000, (ms % 1000) * 1000};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

int DialTcp(const std::string& host, uint16_t port, int timeout_ms) {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  if (::getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0) {
    return -1;
  }
  int fd = -1;
  for (addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
    fd = ::socket(ai->ai_family, ai->ai_socktype | SOCK_CLOEXEC, 0);
    if (fd < 0) continue;
    const int flags = ::fcntl(fd, F_GETFL, 0);
    ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    int rc = ::connect(fd, ai->ai_addr, ai->ai_addrlen);
    if (rc != 0 && errno == EINPROGRESS) {
      pollfd p{fd, POLLOUT, 0};
      rc = ::poll(&p, 1, timeout_ms) == 1 ? 0 : -1;
      int soerr = 0;
      socklen_t sl = sizeof(soerr);
      if (rc == 0 && (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &sl) != 0 || soerr != 0)) {
        rc = -1;
      }
    }
    if (rc == 0) {
      ::fcntl(fd, F_SETFL, flags);
      int one = 1;
      ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
      SetSockTimeout(fd, timeout_ms);
      break;
    }
    ::close(fd);
    fd = -1;
  }
  ::freeaddrinfo(res);
  return fd;
}

bool SendAll(int fd, const void* p, size_t n) {
  const char* c = static_cast<const char*>(p);
  while (n > 0) {
    ssize_t w = ::send(fd, c, n, MSG_NOSIGNAL);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) return false;
    c += w;
    n -= static_cast<size_t>(w);
  }
  return true;
}

bool RecvAll(int fd, void* p, size_t n) {
  char* c = static_cast<char*>(p);
  while (n > 0) {
    ssize_t r = ::recv(fd, c, n, 0);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    c += r;
    n -= static_cast<size_t>(r);
  }
  return true;
}

bool SendFrame(int fd, MsgType type, const std::vector<char>& payload) {
  uint32_t hdr[2] = {static_cast<uint32_t>(type), static_cast<uint32_t>(payload.size())};
  return SendAll(fd, hdr, sizeof(hdr)) &&
         (payload.empty() || SendAll(fd, payload.data(), payload.size()));
}

bool RecvFrame(int fd, MsgType* type, std::vector<char>* payload) {
  uint32_t hdr[2];
  if (!RecvAll(fd, hdr, sizeof(hdr)) || hdr[1] > kMaxFrameBytes) return false;
  *type = static_cast<MsgType>(hdr[0]);
  payload->resize(hdr[1]);
  return hdr[1] == 0 || RecvAll(fd, payload->data(), hdr[1]);
}

std::string Trim(const std::string& s) {
  const size_t b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  const size_t e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

// "mlx5_0,mlx5_1" and SGLang's documented "ib0, ib1" form.
std::vector<std::string> SplitRails(const std::vector<std::string>& in) {
  std::vector<std::string> out;
  for (const std::string& s : in) {
    size_t start = 0;
    while (start <= s.size()) {
      size_t comma = s.find(',', start);
      std::string part = Trim(s.substr(start, comma == std::string::npos ? std::string::npos
                                                                       : comma - start));
      if (!part.empty()) out.push_back(part);
      if (comma == std::string::npos) break;
      start = comma + 1;
    }
  }
  return out;
}

constexpr int kSqDepth = 1024;
constexpr int kChain = 32;     // WRs per ibv_post_send, last one signaled
constexpr int kPollBatch = 64;

struct Rail {
  std::string name;
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  uint8_t port = 1;
  ibv_port_attr attr{};
  int gid_index = 0;
  ibv_gid gid{};
  RailInfo Info() const {
    RailInfo r;
    r.name = name;
    r.lid = attr.lid;
    std::memcpy(r.gid, gid.raw, 16);
    return r;
  }
};

bool OpenRail(const std::string& name, Rail* out, std::string* err) {
  int n = 0;
  ibv_device** list = ibv_get_device_list(&n);
  if (list == nullptr) {
    *err = "ibv_get_device_list failed";
    return false;
  }
  ibv_device* dev = nullptr;
  for (int i = 0; i < n; ++i) {
    if (name == ibv_get_device_name(list[i])) dev = list[i];
  }
  if (dev == nullptr) {
    ibv_free_device_list(list);
    *err = "no RDMA device " + name;
    return false;
  }
  out->name = name;
  out->ctx = ibv_open_device(dev);
  ibv_free_device_list(list);
  if (out->ctx == nullptr) {
    *err = "ibv_open_device " + name + " failed";
    return false;
  }
  out->pd = ibv_alloc_pd(out->ctx);
  if (out->pd == nullptr || ibv_query_port(out->ctx, out->port, &out->attr) != 0) {
    *err = "ibv_alloc_pd/query_port " + name + " failed";
    return false;
  }
  if (out->attr.state != IBV_PORT_ACTIVE) {
    *err = "RDMA port of " + name + " is not ACTIVE";
    return false;
  }
  ibv_query_gid(out->ctx, out->port, 0, &out->gid);
  if (out->attr.lid == 0) {
    // RoCE: address by a RoCEv2 GID, preferring a routable one.
    int fallback = -1;
    for (int i = 0; i < out->attr.gid_tbl_len; ++i) {
      ibv_gid_entry e{};
      if (ibv_query_gid_ex(out->ctx, out->port, i, &e, 0) != 0) continue;
      if (e.gid_type != IBV_GID_TYPE_ROCE_V2) continue;
      const bool link_local = e.gid.raw[0] == 0xfe && (e.gid.raw[1] & 0xc0) == 0x80;
      if (!link_local) {
        out->gid_index = i;
        out->gid = e.gid;
        fallback = -1;
        break;
      }
      if (fallback < 0) fallback = i;
    }
    if (fallback >= 0) {
      ibv_gid_entry e{};
      if (ibv_query_gid_ex(out->ctx, out->port, fallback, &e, 0) == 0) {
        out->gid_index = fallback;
        out->gid = e.gid;
      }
    }
  }
  return true;
}

void CloseRail(Rail* r) {
  if (r->pd != nullptr) ibv_dealloc_pd(r->pd);
  if (r->ctx != nullptr) ibv_close_device(r->ctx);
  r->pd = nullptr;
  r->ctx = nullptr;
}

uint32_t RandomPsn() {
  static std::atomic<uint32_t> seed{static_cast<uint32_t>(std::random_device{}())};
  return (seed.fetch_add(0x9E3779B9u) * 2654435761u) & 0xFFFFFFu;
}

ibv_qp* CreateQp(const Rail& rail, ibv_cq* cq, int sq_depth, bool remote_access) {
  ibv_qp_init_attr ia{};
  ia.send_cq = cq;
  ia.recv_cq = cq;
  ia.qp_type = IBV_QPT_RC;
  ia.sq_sig_all = 0;
  ia.cap.max_send_wr = static_cast<uint32_t>(sq_depth);
  ia.cap.max_recv_wr = 1;
  ia.cap.max_send_sge = 1;
  ia.cap.max_recv_sge = 1;
  ibv_qp* qp = ibv_create_qp(rail.pd, &ia);
  if (qp == nullptr) return nullptr;
  ibv_qp_attr a{};
  a.qp_state = IBV_QPS_INIT;
  a.pkey_index = 0;
  a.port_num = rail.port;
  a.qp_access_flags =
      remote_access ? (IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ)
                    : 0;
  if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                                IBV_QP_ACCESS_FLAGS) != 0) {
    ibv_destroy_qp(qp);
    return nullptr;
  }
  return qp;
}

bool ConnectQp(ibv_qp* qp, const Rail& local, const RailInfo& remote,
               const QpAddr& remote_qp, uint32_t local_psn) {
  ibv_qp_attr a{};
  a.qp_state = IBV_QPS_RTR;
  a.path_mtu = local.attr.active_mtu;
  a.dest_qp_num = remote_qp.qpn;
  a.rq_psn = remote_qp.psn;
  a.max_dest_rd_atomic = 1;
  a.min_rnr_timer = 12;
  a.ah_attr.port_num = local.port;
  if (remote.lid != 0) {
    a.ah_attr.dlid = remote.lid;
  } else {
    a.ah_attr.is_global = 1;
    std::memcpy(a.ah_attr.grh.dgid.raw, remote.gid, 16);
    a.ah_attr.grh.sgid_index = static_cast<uint8_t>(local.gid_index);
    a.ah_attr.grh.hop_limit = 1;
  }
  if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                                IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
    return false;
  }
  ibv_qp_attr s{};
  s.qp_state = IBV_QPS_RTS;
  s.timeout = 14;
  s.retry_cnt = 7;
  s.rnr_retry = 7;
  s.sq_psn = local_psn;
  s.max_rd_atomic = 1;
  return ibv_modify_qp(qp, &s, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                   IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                   IBV_QP_MAX_QP_RD_ATOMIC) == 0;
}

// [addr, addr+len) inside [base, base+size), without overflow.
bool Contains(uint64_t base, uint64_t size, uint64_t addr, uint64_t len) {
  return addr >= base && len <= size && addr - base <= size - len;
}

// A registered local buffer. Immutable once published; its MRs live until
// the last snapshot that can see it is gone, so a concurrent Deregister or
// re-Register never pulls an lkey from under a transfer.
struct LocalRegion {
  uint64_t base = 0;
  uint64_t len = 0;
  std::vector<ibv_mr*> mrs;  // per rail
  CudaPointerInfo cuda;
  bool ipc_ok = false;
  CudaApi::IpcHandle ipc{};
  ~LocalRegion() {
    for (ibv_mr* mr : mrs) ibv_dereg_mr(mr);
  }
};
using LocalTable = std::map<uint64_t, std::shared_ptr<const LocalRegion>>;
using RemoteTable = std::vector<RegionInfo>;  // sorted by base

// One initiator lane: per rail pairing a CQ and `qps_per_rail` QPs.
struct Lane {
  struct Qp {
    ibv_qp* qp = nullptr;
    size_t pair = 0;
    size_t outstanding = 0;  // WRs not yet covered by a signaled completion
    size_t chains = 0;       // signaled chains in flight
  };
  uint32_t target_lane_id = 0;
  std::vector<ibv_cq*> cqs;  // per pair
  std::vector<Qp> qps;       // pair-major
  ~Lane() {
    for (Qp& q : qps) {
      if (q.qp != nullptr) ibv_destroy_qp(q.qp);
    }
    for (ibv_cq* cq : cqs) {
      if (cq != nullptr) ibv_destroy_cq(cq);
    }
  }
};

// wr_id of a chain's signaled WR: the lane QP index and the chain length
// (1..kChain, so never 0, which marks unsignaled WRs).
inline uint64_t ChainWrId(size_t qp, size_t len) {
  return (static_cast<uint64_t>(qp) << 32) | len;
}
inline size_t ChainQp(uint64_t wr_id) { return static_cast<size_t>(wr_id >> 32); }
inline size_t ChainLen(uint64_t wr_id) { return static_cast<size_t>(wr_id & 0xFFFFFFFFu); }

// Work for one QP in one BatchWrite.
struct SliceWr {
  uint64_t src;
  uint64_t dst;
  uint32_t len;
  uint32_t lkey;
  uint32_t rkey;
};

// Target-side QPs of one control connection.
struct TargetConn {
  int fd = -1;
  std::map<uint32_t, std::vector<ibv_qp*>> lanes;
  std::vector<ibv_cq*> cqs;  // per rail, created on demand
  uint32_t next_lane = 1;
};

// Initiator-side state for one peer. Shared by every caller writing to that
// peer; resources that in-flight calls may still be using (lanes they
// borrowed, IPC mappings their copies target, the control fd) are released by
// the destructor, which runs only after the last such call has returned.
struct Session {
  std::string peer;
  int fd = -1;
  std::mutex ctl_mu;
  Identity peer_id;
  std::vector<RailInfo> peer_rails;
  bool same_host = false;
  std::atomic<bool> broken{false};

  std::mutex regions_mu;  // guards the pointer only
  std::shared_ptr<const RemoteTable> regions;
  std::atomic<bool> regions_stale{false};

  std::mutex lanes_mu;
  std::condition_variable lanes_cv;
  std::vector<Lane*> free_lanes;
  size_t lane_count = 0;

  std::mutex ipc_mu;
  // (device, peer alloc_base, IPC handle) -> mapped address. The handle is
  // part of the key: a peer that frees and reallocates at the same address
  // exports a new handle, so a stale mapping is never reused.
  std::map<std::string, uint64_t> ipc_maps;
  std::map<std::string, bool> ipc_failed;
  std::map<int, CudaApi::CUcontext> ipc_ctx;  // device -> context of its mappings

  std::shared_ptr<const RemoteTable> Regions() {
    std::lock_guard<std::mutex> lk(regions_mu);
    return regions;
  }

  ~Session() {
    for (Lane* lane : free_lanes) delete lane;
    const CudaApi* api = Cuda();
    if (api != nullptr && !ipc_maps.empty()) {
      CudaApi::CUcontext prev = nullptr;
      api->cuCtxGetCurrent(&prev);
      for (auto& kv : ipc_maps) {
        const int device = static_cast<int>(static_cast<unsigned char>(kv.first[0]));
        auto c = ipc_ctx.find(device);
        if (c != ipc_ctx.end() && api->cuCtxSetCurrent(c->second) == 0) {
          api->cuIpcCloseMemHandle(kv.second);
        }
      }
      api->cuCtxSetCurrent(prev);
    }
    if (fd >= 0) ::close(fd);
  }
};

std::string IpcKey(int device, const RegionInfo& g) {
  std::string k(1, static_cast<char>(device));
  k.append(reinterpret_cast<const char*>(&g.alloc_base), sizeof(g.alloc_base));
  k.append(reinterpret_cast<const char*>(g.ipc_handle), sizeof(g.ipc_handle));
  return k;
}

struct CopyLane {
  int device = -1;
  std::vector<CudaApi::CUstream> streams;
};

// Restores the calling thread's CUDA context on scope exit.
class CtxGuard {
 public:
  CtxGuard() : api_(Cuda()) {
    if (api_ != nullptr) api_->cuCtxGetCurrent(&prev_);
  }
  ~CtxGuard() {
    if (api_ != nullptr) api_->cuCtxSetCurrent(prev_);
  }

 private:
  const CudaApi* api_;
  CudaApi::CUcontext prev_ = nullptr;
};

constexpr size_t kMaxLanePairs = 64;
constexpr int kRemoteAccess = -2;  // RunRdma: the peer refused an rkey
constexpr size_t kMaxQpsPerPair = 64;
constexpr uint64_t kMaxSliceBytes = 1ull << 30;

class EngineImpl final : public Engine {
 public:
  explicit EngineImpl(EngineOptions o) : opt_(std::move(o)) {}

  ~EngineImpl() override {
    stop_.store(true);
    if (listen_fd_ >= 0) ::shutdown(listen_fd_, SHUT_RDWR);
    if (accept_thread_.joinable()) accept_thread_.join();
    if (listen_fd_ >= 0) ::close(listen_fd_);
    {
      std::unique_lock<std::mutex> lk(conns_mu_);
      for (TargetConn* c : conns_) ::shutdown(c->fd, SHUT_RDWR);
      conns_cv_.wait(lk, [this] { return conn_threads_live_ == 0; });
    }
    {
      std::lock_guard<std::mutex> lk(sessions_mu_);
      for (auto& kv : sessions_) BreakSession(kv.second.get());
      sessions_.clear();  // destructors run as the last references drop
    }
    const CudaApi* api = Cuda();
    {
      CtxGuard guard;
      for (CopyLane* cl : copy_lanes_) {
        if (api != nullptr && SetDeviceContext(cl->device)) {
          for (auto s : cl->streams) api->cuStreamDestroy(s);
        }
        delete cl;
      }
    }
    {
      std::lock_guard<std::mutex> lk(local_mu_);
      local_.reset();
    }
    for (Rail& r : rails_) CloseRail(&r);
  }

  bool Init(std::string* err) {
    host_key_ = HostKey();
    uint64_t max_msg = kMaxSliceBytes;
    for (const std::string& name : SplitRails(opt_.rails)) {
      Rail r;
      if (!OpenRail(name, &r, err)) {
        CloseRail(&r);
        return false;
      }
      if (r.attr.max_msg_sz > 0) max_msg = std::min<uint64_t>(max_msg, r.attr.max_msg_sz);
      rails_.push_back(r);
    }
    opt_.qps_per_rail = std::min<size_t>(std::max<size_t>(opt_.qps_per_rail, 1), kMaxQpsPerPair);
    opt_.slice_bytes = std::min<uint64_t>(std::max<size_t>(opt_.slice_bytes, 4096), max_msg);
    opt_.max_lanes = std::max<size_t>(opt_.max_lanes, 1);
    opt_.ipc_streams = std::max<size_t>(opt_.ipc_streams, 1);
    if (opt_.timeout_ms <= 0) opt_.timeout_ms = 30000;
    local_ = std::make_shared<const LocalTable>();
    return StartListener(err);
  }

  const std::string& session_id() const override { return session_id_; }

  int Register(uint64_t ptr, size_t len) override {
    if (len == 0) return -1;
    // One registration at a time; readers never wait for this lock.
    std::lock_guard<std::mutex> reg(reg_mu_);
    {
      std::shared_ptr<const LocalTable> cur = Local();
      auto it = cur->find(ptr);
      if (it != cur->end() && it->second->len == len) return 0;
    }
    auto region = std::make_shared<LocalRegion>();
    region->base = ptr;
    region->len = len;
    QueryCudaPointer(ptr, &region->cuda);
    int dmabuf_fd = -1;
    for (Rail& r : rails_) {
      const int base_access =
          IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
      ibv_mr* mr = nullptr;
      if (!(opt_.force_dmabuf && region->cuda.is_device)) {
        mr = ibv_reg_mr(r.pd, reinterpret_cast<void*>(ptr), len,
                        base_access | IBV_ACCESS_RELAXED_ORDERING);
        if (mr == nullptr) mr = ibv_reg_mr(r.pd, reinterpret_cast<void*>(ptr), len, base_access);
      }
      if (mr == nullptr && region->cuda.is_device) {
        // No peer-memory client: register the allocation's dma-buf instead.
        if (dmabuf_fd < 0) {
          dmabuf_fd = CudaExportDmabuf(region->cuda.alloc_base, region->cuda.alloc_size);
        }
        if (dmabuf_fd >= 0) {
          const uint64_t offset = ptr - region->cuda.alloc_base;
          mr = ibv_reg_dmabuf_mr(r.pd, offset, len, ptr, dmabuf_fd,
                                 base_access | IBV_ACCESS_RELAXED_ORDERING);
          if (mr == nullptr) mr = ibv_reg_dmabuf_mr(r.pd, offset, len, ptr, dmabuf_fd, base_access);
        }
      }
      if (mr == nullptr) {
        // Device memory the NIC can only reach through the runtime's host
        // mapping (Kunlun P800): register that mapping, addressed by the
        // device pointer so work requests and peers keep using it.
        if (const uint64_t host = RuntimeHostMapping(ptr)) {
          mr = ibv_reg_mr_iova2(r.pd, reinterpret_cast<void*>(host), len, ptr,
                                base_access | IBV_ACCESS_RELAXED_ORDERING);
          if (mr == nullptr) {
            mr = ibv_reg_mr_iova2(r.pd, reinterpret_cast<void*>(host), len, ptr, base_access);
          }
        }
      }
      if (mr == nullptr) {
        DFKV_LOG_ERROR("xfer: ibv_reg_mr(" + r.name + ", " + std::to_string(len) +
                       " B, device=" + std::to_string(region->cuda.device) +
                       ") failed: " + std::strerror(errno));
        if (dmabuf_fd >= 0) ::close(dmabuf_fd);
        return -1;  // region's destructor deregisters what was registered
      }
      region->mrs.push_back(mr);
    }
    if (dmabuf_fd >= 0) ::close(dmabuf_fd);
    if (region->cuda.is_device && region->cuda.ipc_capable && opt_.enable_ipc &&
        Contains(region->cuda.alloc_base, region->cuda.alloc_size, ptr, len)) {
      CtxGuard guard;
      region->ipc_ok = SetDeviceContext(region->cuda.device) &&
                       Cuda()->cuIpcGetMemHandle(&region->ipc, region->cuda.alloc_base) == 0;
    }
    auto next = std::make_shared<LocalTable>(*Local());
    (*next)[ptr] = std::move(region);
    Publish(std::move(next));
    return 0;
  }

  int Deregister(uint64_t ptr) override {
    std::lock_guard<std::mutex> reg(reg_mu_);
    std::shared_ptr<const LocalTable> cur = Local();
    if (cur->find(ptr) == cur->end()) return -1;
    auto next = std::make_shared<LocalTable>(*cur);
    next->erase(ptr);
    Publish(std::move(next));
    return 0;
  }

  int BatchWrite(const std::string& peer, const uint64_t* src, const uint64_t* dst,
                 const uint64_t* len, size_t count) override {
    batches_.fetch_add(1, std::memory_order_relaxed);
    if (count == 0) return 0;
    std::shared_ptr<Session> s = GetSession(peer);
    int rc = s ? DoBatchWrite(s.get(), src, dst, len, count) : Fail("cannot reach peer " + peer);
    if (rc == kRemoteAccess) {
      // The peer re-registered a buffer (new rkey) since we cached its table:
      // the table is now marked stale; writes are idempotent, so retry once.
      rc = DoBatchWrite(s.get(), src, dst, len, count);
    }
    if (rc != 0) {
      failures_.fetch_add(1, std::memory_order_relaxed);
      rc = -1;
    }
    return rc;
  }

  int Probe(const std::string& peer) override {
    std::shared_ptr<Session> s = GetSession(peer);
    if (!s) return -1;
    std::vector<char> reply;
    if (!Rpc(s.get(), MsgType::kProbe, {}, MsgType::kProbeAck, &reply)) {
      DropSession(peer, s);
      return -1;
    }
    return 0;
  }

  EngineStats Stats() const override {
    EngineStats st;
    st.batches = batches_.load();
    st.rdma_bytes = rdma_bytes_.load();
    st.rdma_writes = rdma_writes_.load();
    st.ipc_bytes = ipc_bytes_.load();
    st.ipc_copies = ipc_copies_.load();
    st.failures = failures_.load();
    st.sessions = sessions_created_.load();
    st.lanes = lanes_created_.load();
    return st;
  }

 private:
  int Fail(const std::string& why) {
    DFKV_LOG_WARN("xfer: " + why);
    return -1;
  }

  std::shared_ptr<const LocalTable> Local() {
    std::lock_guard<std::mutex> lk(local_mu_);
    return local_;
  }

  void Publish(std::shared_ptr<const LocalTable> next) {
    std::lock_guard<std::mutex> lk(local_mu_);
    local_ = std::move(next);
  }

  static const LocalRegion* FindLocal(const LocalTable& t, uint64_t addr, uint64_t len) {
    auto it = t.upper_bound(addr);
    if (it == t.begin()) return nullptr;
    --it;
    return Contains(it->second->base, it->second->len, addr, len) ? it->second.get() : nullptr;
  }

  static const RegionInfo* FindRemote(const RemoteTable& t, uint64_t addr, uint64_t len) {
    auto it = std::upper_bound(t.begin(), t.end(), addr,
                               [](uint64_t a, const RegionInfo& g) { return a < g.base; });
    if (it == t.begin()) return nullptr;
    --it;
    return Contains(it->base, it->len, addr, len) ? &*it : nullptr;
  }

  // ---- control listener (target side) ----

  bool StartListener(std::string* err) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    if (::getaddrinfo(opt_.hostname.c_str(), std::to_string(opt_.port).c_str(), &hints,
                      &res) != 0 || res == nullptr) {
      *err = "cannot resolve " + opt_.hostname;
      return false;
    }
    listen_fd_ = ::socket(res->ai_family, SOCK_STREAM | SOCK_CLOEXEC, 0);
    int one = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    const bool ok = listen_fd_ >= 0 && ::bind(listen_fd_, res->ai_addr, res->ai_addrlen) == 0 &&
                    ::listen(listen_fd_, 256) == 0;
    const bool v6 = res->ai_family == AF_INET6;
    ::freeaddrinfo(res);
    if (!ok) {
      *err = "cannot listen on " + opt_.hostname + ":" + std::to_string(opt_.port) + ": " +
             std::strerror(errno);
      return false;
    }
    sockaddr_storage ss{};
    socklen_t sl = sizeof(ss);
    ::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&ss), &sl);
    const uint16_t port = ntohs(v6 ? reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port
                                   : reinterpret_cast<sockaddr_in*>(&ss)->sin_port);
    session_id_ = (v6 ? "[" + opt_.hostname + "]" : opt_.hostname) + ":" + std::to_string(port);
    accept_thread_ = std::thread([this] { AcceptLoop(); });
    return true;
  }

  void AcceptLoop() {
    while (!stop_.load()) {
      int fd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
      if (fd < 0) {
        if (stop_.load()) return;
        if (errno == EINTR || errno == ECONNABORTED) continue;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        continue;
      }
      int one = 1;
      ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
      auto* c = new TargetConn();
      c->fd = fd;
      std::lock_guard<std::mutex> lk(conns_mu_);
      if (stop_.load()) {
        ::close(fd);
        delete c;
        return;
      }
      conns_.push_back(c);
      ++conn_threads_live_;
      // Detached: a connection thread exits when its peer goes away; the
      // destructor waits for the live count instead of joining.
      std::thread([this, c] { ServeConn(c); }).detach();
    }
  }

  void ServeConn(TargetConn* c) {
    MsgType type;
    std::vector<char> in;
    while (!stop_.load() && RecvFrame(c->fd, &type, &in)) {
      WireWriter out;
      MsgType reply = MsgType::kError;
      WireReader r(in.data(), in.size());
      switch (type) {
        case MsgType::kHello: {
          Identity peer;
          if (DecodeIdentity(&r, &peer)) {
            Identity me{host_key_, static_cast<uint32_t>(::getpid())};
            std::vector<RailInfo> rails;
            for (const Rail& rail : rails_) rails.push_back(rail.Info());
            EncodeHelloAck(me, rails, &out);
            reply = MsgType::kHelloAck;
          }
          break;
        }
        case MsgType::kGetRegions:
          EncodeRegions(RegionTable(), &out);
          reply = MsgType::kRegions;
          break;
        case MsgType::kProbe:
          reply = MsgType::kProbeAck;
          break;
        case MsgType::kConnectLane: {
          ConnectLane req;
          ConnectLaneAck ack;
          std::string why;
          if (DecodeConnectLane(&r, &req) && AcceptLane(c, req, &ack, &why)) {
            EncodeConnectLaneAck(ack, &out);
            reply = MsgType::kConnectLaneAck;
          } else {
            out.Str("connect lane rejected: " + why);
          }
          break;
        }
        case MsgType::kCloseLane: {
          uint32_t id = 0;
          if (r.U32(&id)) CloseTargetLane(c, id);
          continue;  // no reply
        }
        default:
          out.Str("unknown message");
      }
      if (!SendFrame(c->fd, reply, out.bytes())) break;
    }
    for (auto& kv : c->lanes) {
      for (ibv_qp* qp : kv.second) ibv_destroy_qp(qp);
    }
    for (ibv_cq* cq : c->cqs) {
      if (cq != nullptr) ibv_destroy_cq(cq);
    }
    std::lock_guard<std::mutex> lk(conns_mu_);
    conns_.erase(std::remove(conns_.begin(), conns_.end(), c), conns_.end());
    ::close(c->fd);  // after leaving conns_: the destructor never sees a reused fd
    delete c;
    --conn_threads_live_;
    conns_cv_.notify_all();
  }

  std::vector<RegionInfo> RegionTable() {
    std::shared_ptr<const LocalTable> t = Local();
    std::vector<RegionInfo> out;
    out.reserve(t->size());
    for (const auto& kv : *t) {
      const LocalRegion& g = *kv.second;
      RegionInfo info;
      info.base = g.base;
      info.len = g.len;
      for (ibv_mr* mr : g.mrs) info.rkeys.push_back(mr->rkey);
      info.is_device = g.cuda.is_device ? 1 : 0;
      info.ipc_capable = g.ipc_ok ? 1 : 0;
      info.alloc_base = g.cuda.alloc_base;
      std::memcpy(info.ipc_handle, g.ipc.reserved, sizeof(info.ipc_handle));
      std::memcpy(info.uuid, g.cuda.uuid, sizeof(info.uuid));
      out.push_back(std::move(info));
    }
    return out;
  }

  bool AcceptLane(TargetConn* c, const ConnectLane& req, ConnectLaneAck* ack,
                  std::string* why) {
    if (req.pairs.empty() || req.pairs.size() > kMaxLanePairs) {
      *why = "bad pair count";
      return false;
    }
    if (c->cqs.size() < rails_.size()) c->cqs.resize(rails_.size(), nullptr);
    std::vector<ibv_qp*> created;
    auto fail = [&](const std::string& w) {
      for (ibv_qp* qp : created) ibv_destroy_qp(qp);
      *why = w;
      return false;
    };
    for (const LanePair& p : req.pairs) {
      if (p.target_rail >= rails_.size()) return fail("bad target rail");
      if (p.qps.empty() || p.qps.size() > kMaxQpsPerPair) return fail("bad QP count");
      const Rail& rail = rails_[p.target_rail];
      if (c->cqs[p.target_rail] == nullptr) {
        c->cqs[p.target_rail] = ibv_create_cq(rail.ctx, 16, nullptr, nullptr, 0);
        if (c->cqs[p.target_rail] == nullptr) return fail("ibv_create_cq");
      }
      std::vector<QpAddr> mine;
      for (const QpAddr& theirs : p.qps) {
        ibv_qp* qp = CreateQp(rail, c->cqs[p.target_rail], 16, /*remote_access=*/true);
        if (qp == nullptr) return fail("ibv_create_qp");
        created.push_back(qp);
        const uint32_t psn = RandomPsn();
        if (!ConnectQp(qp, rail, p.initiator, theirs, psn)) return fail("connect qp");
        mine.push_back(QpAddr{qp->qp_num, psn});
      }
      ack->qps.push_back(std::move(mine));
    }
    ack->lane_id = c->next_lane++;
    c->lanes[ack->lane_id] = std::move(created);
    return true;
  }

  void CloseTargetLane(TargetConn* c, uint32_t id) {
    auto it = c->lanes.find(id);
    if (it == c->lanes.end()) return;
    for (ibv_qp* qp : it->second) ibv_destroy_qp(qp);
    c->lanes.erase(it);
  }

  // ---- sessions (initiator side) ----

  bool Rpc(Session* s, MsgType type, const std::vector<char>& payload, MsgType expect,
           std::vector<char>* reply) {
    std::lock_guard<std::mutex> lk(s->ctl_mu);
    MsgType got;
    if (s->broken.load() || !SendFrame(s->fd, type, payload) ||
        !RecvFrame(s->fd, &got, reply)) {
      BreakSession(s);
      return false;
    }
    if (got != expect) {
      std::string why;
      WireReader r(reply->data(), reply->size());
      r.Str(&why);
      DFKV_LOG_WARN("xfer: peer " + s->peer + " refused: " + why);
      return false;
    }
    return true;
  }

  // Marks the session unusable and wakes everyone waiting on it. Teardown of
  // what in-flight callers may still use happens in ~Session.
  static void BreakSession(Session* s) {
    s->broken.store(true);
    if (s->fd >= 0) ::shutdown(s->fd, SHUT_RDWR);  // unblocks a pending Rpc
    std::lock_guard<std::mutex> lk(s->lanes_mu);
    s->lanes_cv.notify_all();
  }

  // A peer that closed its control connection (process exit) is noticed
  // before IPC-only traffic, which never touches the socket, keeps using it.
  static bool PeerClosed(int fd) {
    pollfd p{fd, POLLRDHUP, 0};
    return ::poll(&p, 1, 0) == 1 && (p.revents & (POLLRDHUP | POLLHUP | POLLERR)) != 0;
  }

  std::shared_ptr<Session> GetSession(const std::string& peer) {
    {
      std::lock_guard<std::mutex> lk(sessions_mu_);
      auto it = sessions_.find(peer);
      if (it != sessions_.end()) {
        Session* s = it->second.get();
        if (!s->broken.load() && !PeerClosed(s->fd)) return it->second;
        BreakSession(s);
        sessions_.erase(it);
      }
    }
    std::string host;
    uint16_t port = 0;
    if (!SplitHostPort(peer, &host, &port)) return nullptr;
    auto s = std::make_shared<Session>();
    s->peer = peer;
    s->fd = DialTcp(host, port, 5000);
    if (s->fd < 0) return nullptr;
    SetSockTimeout(s->fd, opt_.timeout_ms);
    WireWriter hello;
    EncodeIdentity(Identity{host_key_, static_cast<uint32_t>(::getpid())}, &hello);
    std::vector<char> reply;
    if (!Rpc(s.get(), MsgType::kHello, hello.bytes(), MsgType::kHelloAck, &reply)) {
      return nullptr;
    }
    WireReader r(reply.data(), reply.size());
    if (!DecodeHelloAck(&r, &s->peer_id, &s->peer_rails) || !RefreshRegions(s.get())) {
      return nullptr;
    }
    s->same_host = s->peer_id.host_key == host_key_;
    sessions_created_.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(sessions_mu_);
    auto it = sessions_.find(peer);
    if (it != sessions_.end() && !it->second->broken.load()) {
      return it->second;  // another thread won the race; ours is released
    }
    sessions_[peer] = s;
    return s;
  }

  void DropSession(const std::string& peer, const std::shared_ptr<Session>& s) {
    BreakSession(s.get());
    std::lock_guard<std::mutex> lk(sessions_mu_);
    auto it = sessions_.find(peer);
    if (it != sessions_.end() && it->second == s) sessions_.erase(it);
  }

  bool RefreshRegions(Session* s) {
    std::vector<char> reply;
    if (!Rpc(s, MsgType::kGetRegions, {}, MsgType::kRegions, &reply)) return false;
    auto regions = std::make_shared<RemoteTable>();
    WireReader r(reply.data(), reply.size());
    if (!DecodeRegions(&r, regions.get())) return false;
    std::sort(regions->begin(), regions->end(),
              [](const RegionInfo& a, const RegionInfo& b) { return a.base < b.base; });
    std::lock_guard<std::mutex> lk(s->regions_mu);
    s->regions = std::move(regions);
    s->regions_stale.store(false);
    return true;
  }

  // ---- lanes ----

  Lane* AcquireLane(Session* s, int64_t deadline_ms) {
    std::unique_lock<std::mutex> lk(s->lanes_mu);
    for (;;) {
      if (s->broken.load()) return nullptr;
      if (!s->free_lanes.empty()) {
        Lane* l = s->free_lanes.back();
        s->free_lanes.pop_back();
        return l;
      }
      if (s->lane_count < opt_.max_lanes) {
        ++s->lane_count;
        lk.unlock();
        Lane* l = CreateLane(s);
        if (l == nullptr) {
          lk.lock();
          --s->lane_count;
          s->lanes_cv.notify_all();
          return nullptr;
        }
        return l;
      }
      const int64_t now = NowMs();
      if (now >= deadline_ms ||
          s->lanes_cv.wait_for(lk, std::chrono::milliseconds(deadline_ms - now)) ==
              std::cv_status::timeout) {
        if (s->free_lanes.empty() && s->lane_count >= opt_.max_lanes) return nullptr;
      }
    }
  }

  void ReleaseLane(Session* s, Lane* lane, bool healthy) {
    if (!healthy && !s->broken.load()) {
      WireWriter w;
      w.U32(lane->target_lane_id);
      std::lock_guard<std::mutex> ctl(s->ctl_mu);
      SendFrame(s->fd, MsgType::kCloseLane, w.bytes());
    }
    std::lock_guard<std::mutex> lk(s->lanes_mu);
    if (healthy && !s->broken.load()) {
      s->free_lanes.push_back(lane);
    } else {
      delete lane;
      --s->lane_count;
    }
    s->lanes_cv.notify_all();
  }

  Lane* CreateLane(Session* s) {
    if (rails_.empty() || s->peer_rails.empty()) return nullptr;
    auto* lane = new Lane();
    const size_t pairs = std::min(std::max(rails_.size(), s->peer_rails.size()), kMaxLanePairs);
    ConnectLane req;
    std::vector<uint32_t> psns;
    for (size_t p = 0; p < pairs; ++p) {
      const Rail& rail = rails_[p % rails_.size()];
      ibv_cq* cq = ibv_create_cq(rail.ctx, static_cast<int>(opt_.qps_per_rail * kSqDepth + 16),
                                 nullptr, nullptr, 0);
      lane->cqs.push_back(cq);
      if (cq == nullptr) {
        delete lane;
        return nullptr;
      }
      LanePair lp;
      lp.initiator_rail = static_cast<uint16_t>(p % rails_.size());
      lp.target_rail = static_cast<uint16_t>(p % s->peer_rails.size());
      lp.initiator = rail.Info();
      for (size_t q = 0; q < opt_.qps_per_rail; ++q) {
        ibv_qp* qp = CreateQp(rail, cq, kSqDepth, /*remote_access=*/false);
        if (qp == nullptr) {
          delete lane;
          return nullptr;
        }
        Lane::Qp slot;
        slot.qp = qp;
        slot.pair = p;
        lane->qps.push_back(slot);
        const uint32_t psn = RandomPsn();
        psns.push_back(psn);
        lp.qps.push_back(QpAddr{qp->qp_num, psn});
      }
      req.pairs.push_back(std::move(lp));
    }
    WireWriter w;
    EncodeConnectLane(req, &w);
    std::vector<char> reply;
    ConnectLaneAck ack;
    if (!Rpc(s, MsgType::kConnectLane, w.bytes(), MsgType::kConnectLaneAck, &reply)) {
      delete lane;
      return nullptr;
    }
    WireReader r(reply.data(), reply.size());
    bool ok = DecodeConnectLaneAck(&r, &ack) && ack.qps.size() == pairs;
    lane->target_lane_id = ack.lane_id;
    for (size_t i = 0; ok && i < lane->qps.size(); ++i) {
      Lane::Qp& q = lane->qps[i];
      const size_t p = q.pair;
      const size_t k = i % opt_.qps_per_rail;
      ok = ack.qps[p].size() == opt_.qps_per_rail &&
           ConnectQp(q.qp, rails_[p % rails_.size()], s->peer_rails[p % s->peer_rails.size()],
                     ack.qps[p][k], psns[i]);
    }
    if (!ok) {
      // The target accepted the lane: tell it to drop its QPs.
      if (ack.lane_id != 0) {
        WireWriter c;
        c.U32(ack.lane_id);
        std::lock_guard<std::mutex> ctl(s->ctl_mu);
        SendFrame(s->fd, MsgType::kCloseLane, c.bytes());
      }
      delete lane;
      return nullptr;
    }
    lanes_created_.fetch_add(1, std::memory_order_relaxed);
    return lane;
  }

  // ---- data path ----

  struct RdmaEntry {
    Range r;
    const LocalRegion* local;
    const RegionInfo* remote;
  };

  int DoBatchWrite(Session* s, const uint64_t* src, const uint64_t* dst, const uint64_t* len,
                   size_t count) {
    // Snapshots: no lock is held for the rest of the call, and the regions
    // they reference stay valid until it returns.
    if (s->regions_stale.load() && !RefreshRegions(s)) {
      return Fail("peer " + s->peer + " region refresh failed");
    }
    std::shared_ptr<const RemoteTable> remote_table = s->Regions();
    std::vector<const RegionInfo*> remote(count, nullptr);
    bool missing = false;
    for (size_t i = 0; i < count; ++i) {
      if (len[i] == 0) continue;
      remote[i] = FindRemote(*remote_table, dst[i], len[i]);
      missing |= remote[i] == nullptr;
    }
    if (missing) {  // the peer may have registered since the table was fetched
      if (!RefreshRegions(s)) return Fail("peer " + s->peer + " region refresh failed");
      remote_table = s->Regions();
      for (size_t i = 0; i < count; ++i) {
        if (len[i] == 0) continue;
        remote[i] = FindRemote(*remote_table, dst[i], len[i]);
        if (remote[i] == nullptr) {
          return Fail("destination " + std::to_string(dst[i]) + "+" + std::to_string(len[i]) +
                      " is not registered at peer " + s->peer);
        }
      }
    }
    std::shared_ptr<const LocalTable> local_table = Local();
    std::vector<RdmaEntry> entries;
    entries.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      if (len[i] == 0) continue;
      const LocalRegion* local = FindLocal(*local_table, src[i], len[i]);
      if (local == nullptr) {
        return Fail("source " + std::to_string(src[i]) + "+" + std::to_string(len[i]) +
                    " is not registered");
      }
      entries.push_back(RdmaEntry{Range{src[i], dst[i], len[i]}, local, remote[i]});
    }
    // Coalesce within (local region, remote region) runs.
    std::sort(entries.begin(), entries.end(),
              [](const RdmaEntry& a, const RdmaEntry& b) { return a.r.src < b.r.src; });
    std::vector<RdmaEntry> merged;
    merged.reserve(entries.size());
    for (const RdmaEntry& e : entries) {
      if (!merged.empty()) {
        RdmaEntry& m = merged.back();
        if (m.local == e.local && m.remote == e.remote && m.r.src + m.r.len == e.r.src &&
            m.r.dst + m.r.len == e.r.dst) {
          m.r.len += e.r.len;
          continue;
        }
      }
      merged.push_back(e);
    }
    // Route each range. A copy-engine copy has a fixed cost of a few us, an
    // RDMA WRITE in a doorbell chain far less: small ranges go by RDMA when a
    // rail is there, large same-host ranges by CUDA IPC (NVLink).
    std::vector<Range> ipc;
    std::vector<RdmaEntry> rdma;
    rdma.reserve(merged.size());
    int copy_device = -1;  // one CUDA device per batch; others go by RDMA
    std::unique_ptr<CtxGuard> ctx_guard;  // set once this call touches CUDA
    const bool can_rdma = !rails_.empty() && !s->peer_rails.empty();
    for (const RdmaEntry& e : merged) {
      const LocalRegion* local = e.local;
      const RegionInfo* g = e.remote;
      uint64_t mapped = 0;
      if (s->same_host && opt_.enable_ipc && local->cuda.is_device && g->ipc_capable &&
          (!can_rdma || e.r.len >= opt_.ipc_min_bytes) &&
          (copy_device < 0 || copy_device == local->cuda.device)) {
        if (!ctx_guard) ctx_guard = std::make_unique<CtxGuard>();
        if (MapPeer(s, *g, local->cuda.device, &mapped)) {
          copy_device = local->cuda.device;
          ipc.push_back(Range{e.r.src, mapped + (e.r.dst - g->alloc_base), e.r.len});
          continue;
        }
      }
      rdma.push_back(e);
    }
    // Copies first (asynchronous), then RDMA, then wait for the copies.
    CopyLane* cl = nullptr;
    int crc = 0;
    if (!ipc.empty()) {
      cl = AcquireCopyLane(copy_device);
      if (cl == nullptr) return Fail("no CUDA stream for same-host copy");
      crc = SubmitCopies(cl, ipc);
    }
    int rrc = 0;
    if (!rdma.empty()) rrc = RunRdma(s, rdma);
    if (cl != nullptr) {
      // Always drain: copies submitted before a failure must not outlive the call.
      const int wrc = WaitCopies(cl);
      if (crc == 0) crc = wrc;
      ReleaseCopyLane(cl);
    }
    if (crc != 0 || rrc != 0) s->regions_stale.store(true);  // re-validate rkeys/handles
    if (crc != 0) return Fail("same-host CUDA copy failed: " + std::to_string(crc));
    return rrc;  // 0, -1 or kRemoteAccess
  }

  int RunRdma(Session* s, const std::vector<RdmaEntry>& entries) {
    const int64_t deadline = NowMs() + opt_.timeout_ms;
    Lane* lane = AcquireLane(s, deadline);
    if (lane == nullptr) return Fail("no RDMA lane to " + s->peer);
    const size_t nqp = lane->qps.size();
    const size_t pairs = lane->cqs.size();
    thread_local std::vector<std::vector<SliceWr>> work;
    if (work.size() < nqp) work.resize(nqp);
    for (size_t q = 0; q < nqp; ++q) work[q].clear();
    // Slice and stripe round-robin over every QP of every pairing.
    size_t rr = 0;
    uint64_t total = 0;
    for (const RdmaEntry& e : entries) {
      uint64_t off = 0;
      while (off < e.r.len) {
        const uint64_t n = std::min<uint64_t>(opt_.slice_bytes, e.r.len - off);
        const size_t q = rr++ % nqp;
        const size_t p = lane->qps[q].pair;
        work[q].push_back(SliceWr{e.r.src + off, e.r.dst + off, static_cast<uint32_t>(n),
                                  e.local->mrs[p % rails_.size()]->lkey,
                                  e.remote->rkeys[p % e.remote->rkeys.size()]});
        off += n;
      }
      total += e.r.len;
    }
    std::vector<size_t> next(nqp, 0);
    size_t chains_left = 0;
    for (size_t q = 0; q < nqp; ++q) {
      chains_left += (work[q].size() + kChain - 1) / kChain;
    }
    bool ok = true;
    bool remote_access = false;
    std::string why;
    ibv_send_wr wrs[kChain];
    ibv_sge sges[kChain];
    ibv_wc wcs[kPollBatch];
    size_t posted_wrs = 0;
    unsigned idle_polls = 0;
    while (chains_left > 0 && ok) {
      // Post every chain that fits in its send queue.
      for (size_t q = 0; q < nqp && ok; ++q) {
        Lane::Qp& slot = lane->qps[q];
        while (next[q] < work[q].size() && slot.outstanding + kChain <= kSqDepth) {
          const size_t n = std::min<size_t>(kChain, work[q].size() - next[q]);
          for (size_t j = 0; j < n; ++j) {
            const SliceWr& w = work[q][next[q] + j];
            sges[j] = ibv_sge{w.src, w.len, w.lkey};
            wrs[j] = ibv_send_wr{};
            wrs[j].sg_list = &sges[j];
            wrs[j].num_sge = 1;
            wrs[j].opcode = IBV_WR_RDMA_WRITE;
            wrs[j].wr.rdma.remote_addr = w.dst;
            wrs[j].wr.rdma.rkey = w.rkey;
            wrs[j].next = j + 1 < n ? &wrs[j + 1] : nullptr;
          }
          wrs[n - 1].send_flags = IBV_SEND_SIGNALED;
          // QP numbers are unique per device only: with several local rails
          // two QPs of a lane can share one, so the completion names its QP
          // by index.
          wrs[n - 1].wr_id = ChainWrId(q, n);
          ibv_send_wr* bad = nullptr;
          const int prc = ibv_post_send(slot.qp, wrs, &bad);
          if (prc != 0) {
            ok = false;
            why = std::string("ibv_post_send: ") + std::strerror(prc);
            break;
          }
          slot.outstanding += n;
          ++slot.chains;
          next[q] += n;
          posted_wrs += n;
        }
      }
      // Reap.
      int reaped = 0;
      for (size_t p = 0; p < pairs && ok; ++p) {
        const int got = ibv_poll_cq(lane->cqs[p], kPollBatch, wcs);
        if (got < 0) {
          ok = false;
          why = "ibv_poll_cq failed";
          break;
        }
        reaped += got;
        for (int i = 0; i < got; ++i) {
          if (wcs[i].status != IBV_WC_SUCCESS) {
            if (ok) {
              why = std::string("work completion: ") + ibv_wc_status_str(wcs[i].status);
              remote_access = wcs[i].status == IBV_WC_REM_ACCESS_ERR;
            }
            ok = false;
          }
          if (wcs[i].wr_id == 0) continue;
          Lane::Qp& slot = lane->qps[ChainQp(wcs[i].wr_id)];
          slot.outstanding -= std::min<size_t>(slot.outstanding, ChainLen(wcs[i].wr_id));
          if (slot.chains > 0) --slot.chains;
          if (chains_left > 0) --chains_left;
        }
      }
      if (reaped == 0 && ++idle_polls % 4096 == 0) {
        // Long transfers: give the core back now and then.
        if (NowMs() > deadline) {
          ok = false;
          why = "timed out after " + std::to_string(opt_.timeout_ms) + " ms";
        } else {
          std::this_thread::yield();
        }
      }
    }
    if (!ok) {
      // Stop the hardware before returning: error the QPs, let flushes drain
      // briefly, and destroy the lane (destroy_qp ends all DMA).
      for (Lane::Qp& slot : lane->qps) {
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_ERR;
        ibv_modify_qp(slot.qp, &a, IBV_QP_STATE);
      }
      const int64_t drain_until = NowMs() + 2000;
      bool pending = true;
      while (pending && NowMs() < drain_until) {
        pending = false;
        for (size_t p = 0; p < pairs; ++p) {
          const int got = ibv_poll_cq(lane->cqs[p], kPollBatch, wcs);
          for (int i = 0; i < got; ++i) {
            if (wcs[i].wr_id == 0) continue;
            Lane::Qp& slot = lane->qps[ChainQp(wcs[i].wr_id)];
            if (slot.chains > 0) --slot.chains;
          }
        }
        for (const Lane::Qp& slot : lane->qps) pending |= slot.chains > 0;
      }
      ReleaseLane(s, lane, /*healthy=*/false);
      Fail("RDMA write to " + s->peer + " failed: " + why);
      return remote_access ? kRemoteAccess : -1;
    }
    rdma_bytes_.fetch_add(total, std::memory_order_relaxed);
    rdma_writes_.fetch_add(posted_wrs, std::memory_order_relaxed);
    ReleaseLane(s, lane, /*healthy=*/true);
    return 0;
  }

  // ---- same-host CUDA IPC ----

  // Makes `device`'s primary context current on this thread (callers that
  // run on application threads restore the previous one with CtxGuard).
  bool SetDeviceContext(int device, CudaApi::CUcontext* out = nullptr) {
    const CudaApi* api = Cuda();
    if (api == nullptr || device < 0) return false;
    CudaApi::CUcontext ctx = nullptr;
    {
      std::lock_guard<std::mutex> lk(ctx_mu_);
      auto it = contexts_.find(device);
      if (it != contexts_.end()) {
        ctx = it->second;
      } else {
        CudaApi::CUdevice dev = 0;
        if (api->cuDeviceGet(&dev, device) != 0 ||
            api->cuDevicePrimaryCtxRetain(&ctx, dev) != 0) {
          return false;
        }
        contexts_[device] = ctx;
      }
    }
    if (out != nullptr) *out = ctx;
    return api->cuCtxSetCurrent(ctx) == 0;
  }

  bool MapPeer(Session* s, const RegionInfo& g, int local_device, uint64_t* mapped) {
    const std::string key = IpcKey(local_device, g);
    std::lock_guard<std::mutex> lk(s->ipc_mu);
    if (s->broken.load()) return false;  // ~Session would never close it
    auto it = s->ipc_maps.find(key);
    if (it != s->ipc_maps.end()) {
      *mapped = it->second;
      return true;
    }
    if (s->ipc_failed.count(key) != 0) return false;
    const CudaApi* api = Cuda();
    CudaApi::CUcontext ctx = nullptr;
    bool ok = false;
    if (api != nullptr && SetDeviceContext(local_device, &ctx)) {
      CudaApi::IpcHandle h;
      std::memcpy(h.reserved, g.ipc_handle, sizeof(h.reserved));
      CudaApi::CUdeviceptr p = 0;
      // CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS
      const int rc = api->cuIpcOpenMemHandle(&p, h, 1);
      if (rc == 0) {
        s->ipc_maps[key] = p;
        s->ipc_ctx[local_device] = ctx;
        *mapped = p;
        ok = true;
      } else {
        DFKV_LOG_WARN("xfer: cuIpcOpenMemHandle for peer " + s->peer + " failed (" +
                      std::to_string(rc) + "); using RDMA for that allocation");
      }
    }
    if (!ok) s->ipc_failed[key] = true;
    return ok;
  }

  CopyLane* AcquireCopyLane(int device) {
    {
      std::lock_guard<std::mutex> lk(copy_mu_);
      for (size_t i = 0; i < free_copy_lanes_.size(); ++i) {
        if (free_copy_lanes_[i]->device == device) {
          CopyLane* cl = free_copy_lanes_[i];
          free_copy_lanes_.erase(free_copy_lanes_.begin() + static_cast<long>(i));
          return cl;
        }
      }
    }
    const CudaApi* api = Cuda();
    if (api == nullptr || !SetDeviceContext(device)) return nullptr;
    auto* cl = new CopyLane();
    cl->device = device;
    for (size_t i = 0; i < opt_.ipc_streams; ++i) {
      CudaApi::CUstream st = nullptr;
      if (api->cuStreamCreate(&st, /*CU_STREAM_NON_BLOCKING=*/1) != 0) break;
      cl->streams.push_back(st);
    }
    if (cl->streams.empty()) {
      delete cl;
      return nullptr;
    }
    std::lock_guard<std::mutex> lk(copy_mu_);
    copy_lanes_.push_back(cl);
    return cl;
  }

  void ReleaseCopyLane(CopyLane* cl) {
    std::lock_guard<std::mutex> lk(copy_mu_);
    free_copy_lanes_.push_back(cl);
  }

  int SubmitCopies(CopyLane* cl, const std::vector<Range>& ranges) {
    const CudaApi* api = Cuda();
    if (!SetDeviceContext(cl->device)) return -1;
    // Balance bytes over the streams; split ranges so every stream gets a
    // share of one large range too.
    uint64_t total = 0;
    for (const Range& r : ranges) total += r.len;
    const size_t ns = cl->streams.size();
    const uint64_t share = std::max<uint64_t>(total / ns + 1, 1u << 20);
    thread_local std::vector<std::vector<uint64_t>> d, sr;
    thread_local std::vector<std::vector<size_t>> n;
    d.assign(ns, {});
    sr.assign(ns, {});
    n.assign(ns, {});
    size_t stream = 0;
    uint64_t filled = 0;
    for (const Range& r : ranges) {
      uint64_t off = 0;
      while (off < r.len) {
        const uint64_t take = std::min<uint64_t>(r.len - off, share - filled);
        d[stream].push_back(r.dst + off);
        sr[stream].push_back(r.src + off);
        n[stream].push_back(take);
        off += take;
        filled += take;
        if (filled >= share && stream + 1 < ns) {
          ++stream;
          filled = 0;
        }
      }
    }
    for (size_t i = 0; i < ns; ++i) {
      if (d[i].empty()) continue;
      const int rc = CudaCopyBatch(*api, cl->streams[i], d[i].data(), sr[i].data(),
                                   n[i].data(), d[i].size());
      if (rc != 0) return rc;
      ipc_copies_.fetch_add(d[i].size(), std::memory_order_relaxed);
    }
    ipc_bytes_.fetch_add(total, std::memory_order_relaxed);
    return 0;
  }

  int WaitCopies(CopyLane* cl) {
    const CudaApi* api = Cuda();
    if (!SetDeviceContext(cl->device)) return -1;
    int first = 0;
    for (auto st : cl->streams) {
      const int rc = api->cuStreamSynchronize(st);
      if (rc != 0 && first == 0) first = rc;
    }
    return first;
  }

  EngineOptions opt_;
  std::string host_key_;
  std::string session_id_;
  std::vector<Rail> rails_;

  std::mutex reg_mu_;    // serializes Register/Deregister
  std::mutex local_mu_;  // guards the pointer only
  std::shared_ptr<const LocalTable> local_;

  int listen_fd_ = -1;
  std::atomic<bool> stop_{false};
  std::thread accept_thread_;
  std::mutex conns_mu_;
  std::condition_variable conns_cv_;
  std::vector<TargetConn*> conns_;
  size_t conn_threads_live_ = 0;

  std::mutex sessions_mu_;
  std::unordered_map<std::string, std::shared_ptr<Session>> sessions_;

  std::mutex ctx_mu_;
  std::map<int, CudaApi::CUcontext> contexts_;
  std::mutex copy_mu_;
  std::vector<CopyLane*> copy_lanes_;
  std::vector<CopyLane*> free_copy_lanes_;

  std::atomic<uint64_t> batches_{0}, rdma_bytes_{0}, rdma_writes_{0}, ipc_bytes_{0},
      ipc_copies_{0}, failures_{0}, sessions_created_{0}, lanes_created_{0};
};

#endif  // DFKV_WITH_RDMA

}  // namespace

std::unique_ptr<Engine> Engine::Create(const EngineOptions& options, std::string* err) {
#ifdef DFKV_WITH_RDMA
  auto e = std::make_unique<EngineImpl>(options);
  if (!e->Init(err)) return nullptr;
  return e;
#else
  (void)options;
  *err = "dfkv was built without RDMA (DFKV_WITH_RDMA=OFF)";
  return nullptr;
#endif
}

}  // namespace xfer
}  // namespace dfkv
