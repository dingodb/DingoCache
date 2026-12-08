#include "transport/rdma_verbs.h"
#include "transport/rdma_protocol.h"
#include "transport/rdma_wc_status.h"
#include "common/config_dump.h"
#include "utils/env_parse.h"
#include <arpa/inet.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>

#include "utils/log.h"        // slow pool-MR registration report
#include "utils/net_util.h"   // PutU32/GetU32/PutU64 host-endian codec
#include "utils/numa_util.h"  // best-effort NUMA buffer placement

namespace dfkv {
namespace rdma {

namespace {
// Per-device shared ibv_context + PD, refcounted across all RcEndpoints on the
// same device. WHY: opening one ibv_context per connection (ibv_open_device is a
// heavy uverbs/kernel-context allocation) thrashes and stalls at high fan-out
// (~96 concurrent connections hung bench at t32+). The data path only needs a
// QP/CQ per connection; the context+PD are safely shared (MRs on a shared PD are
// usable by any QP on it). After the first connection opens a device, all others
// reuse it -- no further ibv_open_device. Keyed by device name (multi-rail rails
// are distinct devices -> distinct shared entries, which is correct).
// A pool MR is the big pre-registered host KV region. It belongs to the PD, not
// to any one connection, so it is registered ONCE per device and shared by all
// endpoints — previously each new connection re-ran ibv_reg_mr over the whole
// (tens-to-hundreds-of-GB) region, a registration storm at reconnect time.
struct SharedPoolMr {
  uintptr_t base;
  size_t size;
  int access;
  ibv_mr* mr;
  size_t refs;
};
// Port attributes and the chosen source GID, as Open queried them. Reused by
// later opens on the device while the port was ACTIVE and the query is less
// than a second old: ibv_query_port goes to the device (about 1.5 ms with the
// GID query, the largest single part of an endpoint open).
struct PortInfo {
  uint64_t queried_us = 0;  // 0 = none
  ibv_port_attr attr{};
  int gid_index = 0;
  ibv_gid gid{};
};
struct SharedDevice {
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  long refs = 0;
  // Registered once per PD. Entries retire at zero endpoint refs.
  std::vector<SharedPoolMr> pool_mrs;
  std::map<uint8_t, PortInfo> ports;
  // TRN-29. The device's name, the name's generation this context was
  // opened under, the inode of /sys/class/infiniband/<name> then (0 if it
  // could not be read), and whether IBV_EVENT_DEVICE_FATAL was received.
  std::string name;
  uint64_t generation = 0;
  uint64_t sysfs_inode = 0;
  bool fatal = false;
};
// Guards g_devs and each device's pool_mrs and ports. No ibv_reg_mr or
// ibv_dereg_mr runs under it: a large registration pins and zero-fills every
// page (about 100 ms for 256 MiB), and every endpoint open and close on every
// rail takes this lock.
std::mutex g_dev_mu;
// Test seam: consulted before each pool registration; false fails it.
std::function<bool()> g_pool_registration_seam;
// Test seam: called before a pool MR no endpoint references is deregistered.
std::function<void()> g_pool_deregistration_seam;
// Test seam: called right after a pool MR is handed back to `retired`.
std::function<void()> g_pool_retire_seam;
std::function<bool(void*, size_t)> g_transient_registration_seam;
std::unordered_map<std::string, SharedDevice> g_devs;
// TRN-29: entries whose name binding was retired (RetireDevice): still
// referenced by endpoints opened before, closed with their last reference.
std::list<SharedDevice> g_retired_devs;
// Per device key: bumped by each RetireDevice; an entry records the value it
// was opened under.
std::unordered_map<std::string, uint64_t> g_dev_generations;
std::atomic<uint64_t> g_dead_release_failures{0};
// Tests: device keys whose next PollDeviceEvents reports DEVICE_FATAL.
std::vector<std::string> g_injected_fatal;
// Tests: what a release returned, what the confirming verb returned, and
// whether the device is still listed (see ReleaseFaultsForTest).
ReleaseFaultsForTest g_release_faults;

// Cumulative one-shot user MRs registered outside explicit pool regions.
// Unlike the live gauge below this legitimately grows when callers do not
// pre-register a stable pool; none of these registrations is cached.
std::atomic<uint64_t> g_adhoc_user_mr{0};
// Actual ibv_reg_mr calls for pool regions (once per PD per region). Diagnostic:
// with the shared registry this is ~= number of distinct (device,region) pairs,
// NOT number of connections (the pre-fix behavior).
std::atomic<uint64_t> g_pool_mr_regs{0};
std::atomic<uint64_t> g_port_queries{0};
std::atomic<uint64_t> g_device_opens{0};
std::atomic<uint64_t> g_pool_mr_reg_failures{0};
std::atomic<uint64_t> g_pool_mr_active{0};
std::atomic<uint64_t> g_transient_user_mr_active{0};
std::atomic<uint64_t> g_lease_write_mr_active{0};
std::atomic<uint64_t> g_lease_read_mr_active{0};
std::atomic<uint64_t> g_cq_completions{0};
// The window test hooks can be used by concurrent endpoint opens and closes.
// Copy a hook while holding this lock so another close cannot restore an empty
// hook underneath us. Test state must not temporarily hide another endpoint's
// fault injection; the hook is invoked once copied, outside the lock.
std::mutex g_window_test_mu;
std::function<bool()> g_window_alloc_seam;  // test seam, see header
std::function<int(ibv_mw*)> g_window_dealloc_seam;  // test seam, see header
std::function<void(ibv_mw*)> g_window_bind_observer;  // test seam, see header
std::atomic<uint64_t> g_cq_errors{0};


// A failed revocation is not cleanup success: the NIC may still hold a key or
// pinned pages. Continuing would let the allocator reuse DMA-visible storage.
// There is no recoverable ownership path here; fail closed before any free.
// TRN-29: with DFKV_RDMA_DEVICE_REBUILD on, a release that fails on a context
// proven disassociated (the device that could DMA is gone) is counted instead.
// What the decision needs to know of the context's device.
struct DeviceFacts {
  ibv_context* ctx = nullptr;
  std::string name;
  uint64_t sysfs_inode = 0;
  bool fatal = false;
};
DeviceFacts FactsOf(ibv_context* ctx);

std::string DeviceKey(const char* dev_name) {
  return (dev_name && *dev_name) ? std::string(dev_name)
                                 : std::string("\x01first");
}

uint64_t SysfsInode(const std::string& name) {
  struct stat st {};
  if (name.empty() ||
      ::stat(("/sys/class/infiniband/" + name).c_str(), &st) != 0)
    return 0;
  return static_cast<uint64_t>(st.st_ino);
}

bool DeviceListed(const std::string& name) {
  if (g_release_faults.listed) return g_release_faults.listed();
  int n = 0;
  ibv_device** list = ibv_get_device_list(&n);
  bool listed = false;
  for (int i = 0; list && i < n; ++i)
    listed = listed || name == ibv_get_device_name(list[i]);
  if (list) ibv_free_device_list(list);
  return listed;
}

// Proof that the context is disassociated: DEVICE_FATAL received for it; or
// the release failed with EIO/ENODEV and a confirming verb on the same
// context fails with ENODEV, or with EIO while the device is gone from the
// device list or its sysfs node was removed or replaced. Wedged firmware can
// answer EIO and still DMA, so EIO alone is never enough.
bool ProvenDisassociated(const DeviceFacts& device, int err) {
  if (!DeviceRebuildEnabled() || !device.ctx) return false;
  if (device.fatal) return true;
  if (err != EIO && err != ENODEV) return false;
  int confirm = 0;
  if (g_release_faults.confirm) {
    confirm = g_release_faults.confirm();
  } else {
    ibv_device_attr attr{};
    confirm = ibv_query_device(device.ctx, &attr);
  }
  if (confirm == ENODEV) return true;
  if (confirm != EIO) return false;
  if (!DeviceListed(device.name)) return true;
  const uint64_t inode = SysfsInode(device.name);
  return inode == 0 || (device.sysfs_inode != 0 && inode != device.sysfs_inode);
}

void RequireVerbsRelease(const DeviceFacts& device, int result,
                         const char* operation) {
  if (g_release_faults.release && result == 0)
    result = g_release_faults.release(operation);
  if (result == 0) return;
  const int err = result > 0 ? result : errno;
  if (ProvenDisassociated(device, err)) {
    g_dead_release_failures.fetch_add(1, std::memory_order_relaxed);
    DFKV_LOG_WARN(std::string("rdma: ") + operation + " failed (" +
                  std::to_string(err) + ") on device " + device.name +
                  ", which is gone; the object is dropped");
    return;
  }
  DFKV_LOG_ERROR(std::string("rdma: unsafe resource release: ") + operation +
                 " failed (" + std::to_string(result) + ")");
  std::abort();
}

// A release failure can be discarded only on a context proven disassociated.
// Every other failure is fail-closed; callers that own an MR keep registry
// ownership rather than reporting a spurious release. Count the exception
// consistently for deregistration as for every other verbs release.
bool ReleasePermittedOnGoneDevice(const DeviceFacts& device, int result) {
  if (result == 0) return false;
  const int err = result > 0 ? result : errno;
  if (!ProvenDisassociated(device, err)) return false;
  g_dead_release_failures.fetch_add(1, std::memory_order_relaxed);
  return true;
}

void RequireVerbsRelease(ibv_context* ctx, int result, const char* operation) {
  // A successful deallocation has no recovery error. A failure must pass the
  // whole TRN-29 decision, including its dead-device accounting shortcut.
  if (result == 0 && !g_release_faults.release) return;
  const DeviceFacts facts = FactsOf(ctx);
  if (ReleasePermittedOnGoneDevice(facts, result)) {
    DFKV_LOG_WARN(std::string("rdma: ") + operation +
                  " failed on a device proven gone");
    return;
  }
  RequireVerbsRelease(facts, result, operation);
}

// A bound window on a live QP can report EBUSY until its QP is stopped. Save
// such a failure for bounded recovery, not success. Device-gone evidence is
// different: no QP-stage retry can revoke a vanished device's work, so account
// for that release and let the QP be destroyed. Ordinary failures are not
// swallowed or mapped into a permission to free the backing RAM.
bool DeallocWindowForRecovery(ibv_context* ctx, ibv_mw* mw) {
  std::function<int(ibv_mw*)> seam;
  {
    std::lock_guard<std::mutex> lk(g_window_test_mu);
    seam = g_window_dealloc_seam;
  }
  const int error = seam ? seam(mw) : ibv_dealloc_mw(mw);
  if (error == 0) {
    RequireVerbsRelease(ctx, 0, "ibv_dealloc_mw");
    return false;
  }
  return !ReleasePermittedOnGoneDevice(FactsOf(ctx), error);
}

void DeregisterMr(ibv_mr* mr) {
  if (!mr) return;
  ibv_context* ctx = mr->context;
  RequireVerbsRelease(ctx, ibv_dereg_mr(mr), "ibv_dereg_mr");
}

// rdma_wc_status.h names completion statuses by number without verbs.h.
static_assert(IBV_WC_SUCCESS == 0 && IBV_WC_WR_FLUSH_ERR == 5 &&
                  IBV_WC_REM_ACCESS_ERR == 10 && IBV_WC_RETRY_EXC_ERR == 12 &&
                  IBV_WC_RNR_RETRY_EXC_ERR == 13 && IBV_WC_GENERAL_ERR == 21,
              "rdma_wc_status.h must follow enum ibv_wc_status");

// Get-or-open the shared {ctx, pd} for `dev_name` (nullptr/"" = first device),
// bumping its refcount. Returns {nullptr,nullptr} on failure (no refcount taken).
std::pair<ibv_context*, ibv_pd*> AcquireSharedDevice(const char* dev_name) {
  const std::string key = DeviceKey(dev_name);
  std::lock_guard<std::mutex> lk(g_dev_mu);
  auto it = g_devs.find(key);
  if (it != g_devs.end()) { ++it->second.refs; return {it->second.ctx, it->second.pd}; }
  std::string name;
  int n = 0;
  ibv_device** list = ibv_get_device_list(&n);
  if (!list || n == 0) { if (list) ibv_free_device_list(list); return {nullptr, nullptr}; }
  ibv_device* dev = nullptr;
  if (dev_name && *dev_name) {
    for (int i = 0; i < n; ++i)
      if (std::strcmp(ibv_get_device_name(list[i]), dev_name) == 0) { dev = list[i]; break; }
  } else {
    dev = list[0];
  }
  if (!dev) { ibv_free_device_list(list); return {nullptr, nullptr}; }
  name = ibv_get_device_name(dev);
  ibv_context* ctx = ibv_open_device(dev);
  ibv_free_device_list(list);
  if (!ctx) return {nullptr, nullptr};
  g_device_opens.fetch_add(1, std::memory_order_relaxed);
  ibv_pd* pd = ibv_alloc_pd(ctx);
  if (!pd) { ibv_close_device(ctx); return {nullptr, nullptr}; }
  // Async events are read by PollDeviceEvents, which must not block.
  const int flags = ::fcntl(ctx->async_fd, F_GETFL);
  if (flags >= 0) ::fcntl(ctx->async_fd, F_SETFL, flags | O_NONBLOCK);
  SharedDevice device;
  device.ctx = ctx;
  device.pd = pd;
  device.refs = 1;
  device.name = name;
  device.generation = g_dev_generations[key];
  device.sysfs_inode = SysfsInode(name);
  g_devs.emplace(key, std::move(device));
  return {ctx, pd};
}

// Drop one reference; when the last RcEndpoint on a device closes, free its PD
// then context. No-op for nullptr (failed Open).
void ReleaseSharedDevice(ibv_context* ctx) {
  if (!ctx) return;
  SharedDevice last{};
  {
    std::lock_guard<std::mutex> lk(g_dev_mu);
    bool found = false;
    for (auto it = g_devs.begin(); it != g_devs.end(); ++it) {
      if (it->second.ctx != ctx) continue;
      found = true;
      if (--it->second.refs == 0) {
        last = std::move(it->second);
        g_devs.erase(it);
      }
      break;
    }
    // A retired entry is released like any other (TRN-29).
    for (auto it = g_retired_devs.begin(); !found && it != g_retired_devs.end();
         ++it) {
      if (it->ctx != ctx) continue;
      found = true;
      if (--it->refs == 0) {
        last = std::move(*it);
        g_retired_devs.erase(it);
      }
    }
  }
  if (!last.ctx) return;
  // The entry is gone from the registry: its facts travel with it.
  const DeviceFacts facts{last.ctx, last.name, last.sysfs_inode, last.fatal};
  for (auto& p : last.pool_mrs) {
    RequireVerbsRelease(facts, ibv_dereg_mr(p.mr), "ibv_dereg_mr");
    g_pool_mr_active.fetch_sub(1, std::memory_order_relaxed);
  }
  RequireVerbsRelease(facts, ibv_dealloc_pd(last.pd), "ibv_dealloc_pd");
  RequireVerbsRelease(facts, ibv_close_device(last.ctx), "ibv_close_device");
}

SharedDevice* FindDeviceLocked(ibv_context* ctx) {
  for (auto& d : g_devs)
    if (d.second.ctx == ctx) return &d.second;
  for (auto& d : g_retired_devs)
    if (d.ctx == ctx) return &d;
  return nullptr;
}

uint64_t GenerationOf(ibv_context* ctx) {
  std::lock_guard<std::mutex> lk(g_dev_mu);
  const SharedDevice* device = FindDeviceLocked(ctx);
  return device ? device->generation : 0;
}

DeviceFacts FactsOf(ibv_context* ctx) {
  std::lock_guard<std::mutex> lk(g_dev_mu);
  const SharedDevice* device = FindDeviceLocked(ctx);
  if (!device) return DeviceFacts{ctx, {}, 0, false};
  return DeviceFacts{ctx, device->name, device->sysfs_inode, device->fatal};
}

SharedPoolMr* FindPoolMrLocked(SharedDevice* device, uintptr_t base,
                               size_t size, int access) {
  for (auto& p : device->pool_mrs)
    if (p.base == base && p.size >= size && (p.access & access) == access)
      return &p;
  return nullptr;
}

// Register `base`/`size` on the device's shared PD exactly once; subsequent
// callers (other endpoints on the same PD) get the existing MR with no
// ibv_reg_mr. Returns the (shared, PD-owned) MR, or nullptr on failure. The MR's
// lkey is valid for any QP on this PD, so callers may cache the pointer locally
// for lock-free lookup. The registration itself runs outside g_dev_mu; two
// callers racing on one region both register, and the later one gives its MR
// back. The caller's endpoint holds a device reference, so the device entry
// outlives the call.
ibv_mr* SharedAddPoolMr(ibv_context* ctx, ibv_pd* pd, void* base, size_t size,
                        int access) {
  auto b = reinterpret_cast<uintptr_t>(base);
  {
    std::lock_guard<std::mutex> lk(g_dev_mu);
    SharedDevice* device = FindDeviceLocked(ctx);
    if (!device) return nullptr;
    if (SharedPoolMr* p = FindPoolMrLocked(device, b, size, access)) {
      ++p->refs;
      return p->mr;
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  const bool attempt = !g_pool_registration_seam || g_pool_registration_seam();
  ibv_mr* mr = attempt ? ibv_reg_mr(pd, base, size, access) : nullptr;
  if (!mr) {
    // A caller racing on the same region may have registered and published
    // it meanwhile (this one failing because memlock allows one pin, say):
    // use theirs.
    std::lock_guard<std::mutex> lk(g_dev_mu);
    SharedDevice* device = FindDeviceLocked(ctx);
    if (SharedPoolMr* p =
            device ? FindPoolMrLocked(device, b, size, access) : nullptr) {
      ++p->refs;
      return p->mr;
    }
    g_pool_mr_reg_failures.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
  }
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();
  ibv_mr* winner = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_dev_mu);
    SharedDevice* device = FindDeviceLocked(ctx);
    if (!device) {
      // Cannot happen while the caller holds a device reference.
    } else if (SharedPoolMr* p = FindPoolMrLocked(device, b, size, access)) {
      ++p->refs;
      winner = p->mr;
    } else {
      g_pool_mr_regs.fetch_add(1, std::memory_order_relaxed);
      g_pool_mr_active.fetch_add(1, std::memory_order_relaxed);
      device->pool_mrs.push_back(SharedPoolMr{b, size, access, mr, 1});
      winner = mr;
    }
  }
  if (winner != mr) {
    // Another caller registered it meanwhile: keep theirs.
    DeregisterMr(mr);
    return winner;
  }
  // Registering a huge (arena-scale) region pins every page: seconds of
  // wall time. That must happen at startup (anchor endpoint), never on a
  // connection's first op — a slow registration HERE at serve time means
  // the anchor is missing or the region appeared late. Always log slow ones.
  if (ms > 100)
    DFKV_LOG_INFO("pool MR registered: " + std::to_string(size >> 20) +
                  " MiB in " + std::to_string(ms) + " ms");
  return mr;
}

// Release one endpoint cache reference. The MR is deregistered as soon as no
// endpoint can return its lkey, which retires superseded growth generations
// without invalidating in-flight users on older endpoints. With `retired`
// it is handed back there instead, for the caller to deregister once it
// holds no lock (ibv_dereg_mr of a GiB region takes tens of ms).
void SharedReleasePoolMr(ibv_context* ctx, ibv_mr* mr,
                         std::vector<ibv_mr*>* retired = nullptr) {
  if (!ctx || !mr) return;
  // Room first: once the MR is out of the registry, nothing else would
  // deregister it, and a throw there would leave it registered (and the
  // device's PD undeallocatable).
  if (retired) retired->reserve(retired->size() + 1);
  {
    std::lock_guard<std::mutex> lk(g_dev_mu);
    SharedDevice* device = FindDeviceLocked(ctx);
    if (!device) return;
    const auto it = std::find_if(
        device->pool_mrs.begin(), device->pool_mrs.end(),
        [mr](const SharedPoolMr& p) { return p.mr == mr; });
    if (it == device->pool_mrs.end() || --it->refs != 0) return;
    device->pool_mrs.erase(it);
    g_pool_mr_active.fetch_sub(1, std::memory_order_relaxed);
  }
  if (retired) {
    retired->push_back(mr);  // cannot throw: reserved above
    if (g_pool_retire_seam) g_pool_retire_seam();
    return;
  }
  if (g_pool_deregistration_seam) g_pool_deregistration_seam();
  DeregisterMr(mr);
}

uint64_t SteadyMicros() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

// The device's port attributes and source GID as a recent Open queried them:
// reused only while that query found the port ACTIVE and is under a second
// old, so a port that went down, or came back with other attributes, is
// queried again.
bool CachedPortInfo(ibv_context* ctx, uint8_t port, PortInfo* out) {
  std::lock_guard<std::mutex> lk(g_dev_mu);
  SharedDevice* device = FindDeviceLocked(ctx);
  if (!device) return false;
  const auto it = device->ports.find(port);
  if (it == device->ports.end() || it->second.queried_us == 0 ||
      it->second.attr.state != IBV_PORT_ACTIVE ||
      SteadyMicros() - it->second.queried_us >= 1000000)
    return false;
  *out = it->second;
  return true;
}

void StorePortInfo(ibv_context* ctx, uint8_t port, const PortInfo& info) {
  std::lock_guard<std::mutex> lk(g_dev_mu);
  if (SharedDevice* device = FindDeviceLocked(ctx)) device->ports[port] = info;
}

bool QueryPortInfo(ibv_context* ctx, uint8_t port, PortInfo* out) {
  g_port_queries.fetch_add(1, std::memory_order_relaxed);
  if (ibv_query_port(ctx, port, &out->attr) != 0) return false;
  out->queried_us = SteadyMicros();
  // Pick the source GID. On IB the LID is used for addressing (GID is along
  // for the ride), but on RoCE (Ethernet link layer, lid==0) the QP is
  // addressed by GID, and RoCEv2 GIDs are not at index 0 — pick a RoCEv2
  // entry so RoCE works.
  out->gid_index = 0;
  out->gid = ibv_gid{};
  ibv_query_gid(ctx, port, 0, &out->gid);
  if (out->attr.lid == 0) {  // RoCE: pick a RoCEv2 GID, preferring a routable
                             // (non link-local fe80::) one — link-local GIDs
                             // don't resolve for loopback/cross-host the way
                             // IPv4-mapped GIDs do.
    int any_v2 = -1;
    for (int i = 0; i < out->attr.gid_tbl_len; ++i) {
      ibv_gid_entry e{};
      if (ibv_query_gid_ex(ctx, port, i, &e, 0) != 0) continue;
      if (e.gid_type != IBV_GID_TYPE_ROCE_V2) continue;
      bool link_local = e.gid.raw[0] == 0xfe && (e.gid.raw[1] & 0xc0) == 0x80;
      if (any_v2 < 0) any_v2 = i;  // remember first RoCEv2 as fallback
      if (!link_local) {
        out->gid_index = i;
        out->gid = e.gid;
        any_v2 = -1;
        break;
      }
    }
    if (any_v2 >= 0) {  // only link-local RoCEv2 available
      ibv_gid_entry e{};
      if (ibv_query_gid_ex(ctx, port, any_v2, &e, 0) == 0) {
        out->gid_index = any_v2;
        out->gid = e.gid;
      }
    }
  }
  return true;
}
}  // namespace

void RequireVerbsReleaseForTest(ibv_context* ctx, int result,
                                const char* operation) {
  RequireVerbsRelease(ctx, result, operation);
}

uint64_t RcEndpoint::AdhocUserMrTotal() {
  return g_adhoc_user_mr.load(std::memory_order_relaxed);
}

void RcEndpoint::SetTransientRegistrationSeamForTest(
    std::function<bool(void*, size_t)> seam) {
  g_transient_registration_seam = std::move(seam);
}

void RcEndpoint::SetPoolRegistrationSeamForTest(std::function<bool()> seam) {
  g_pool_registration_seam = std::move(seam);
}

void RcEndpoint::SetPoolDeregistrationSeamForTest(
    std::function<void()> seam) {
  g_pool_deregistration_seam = std::move(seam);
}

void RcEndpoint::SetPoolRetireSeamForTest(std::function<void()> seam) {
  g_pool_retire_seam = std::move(seam);
}

DeviceRef RcEndpoint::ReferenceDevice() const {
  if (!ctx_) return DeviceRef{};
  std::lock_guard<std::mutex> lk(g_dev_mu);
  SharedDevice* device = FindDeviceLocked(ctx_);
  if (!device) return DeviceRef{};
  ++device->refs;
  return DeviceRef(ctx_);
}

uint64_t RcEndpoint::DeviceOpens() {
  return g_device_opens.load(std::memory_order_relaxed);
}

long RcEndpoint::DeviceReferences() {
  std::lock_guard<std::mutex> lk(g_dev_mu);
  long refs = 0;
  for (const auto& device : g_devs) refs += device.second.refs;
  for (const auto& device : g_retired_devs) refs += device.refs;
  return refs;
}

DeviceRef::~DeviceRef() { ReleaseSharedDevice(ctx_); }

DeviceRef& DeviceRef::operator=(DeviceRef&& other) noexcept {
  if (this != &other) {
    ReleaseSharedDevice(ctx_);
    ctx_ = other.ctx_;
    other.ctx_ = nullptr;
  }
  return *this;
}

uint64_t RcEndpoint::PortQueries() {
  return g_port_queries.load(std::memory_order_relaxed);
}

uint64_t RcEndpoint::PoolMrRegistrations() {
  return g_pool_mr_regs.load(std::memory_order_relaxed);
}
uint64_t RcEndpoint::PoolMrRegistrationFailures() {
  return g_pool_mr_reg_failures.load(std::memory_order_relaxed);
}
uint64_t RcEndpoint::PoolMrActiveRegistrations() {
  return g_pool_mr_active.load(std::memory_order_relaxed);
}


uint64_t RcEndpoint::TransientUserMrActive() {
  return g_transient_user_mr_active.load(std::memory_order_relaxed);
}


uint64_t RcEndpoint::CqCompletions() {
  return g_cq_completions.load(std::memory_order_relaxed);
}

uint64_t RcEndpoint::CqErrors() {
  return g_cq_errors.load(std::memory_order_relaxed);
}

size_t QueryMaxSge(const char* dev_name) {
  auto shared = AcquireSharedDevice(dev_name);
  if (!shared.first) return kMaxSge;
  ibv_device_attr dev_attr{};
  size_t r = kMaxSge;
  if (ibv_query_device(shared.first, &dev_attr) == 0 && dev_attr.max_sge > 0) {
    r = std::min(kMaxSge, static_cast<size_t>(dev_attr.max_sge));
    if (r < 2) r = 2;  // SGE0 is the wire prefix; keep >=1 payload segment
  }
  ReleaseSharedDevice(shared.first);
  return r;
}

void SerializeQpInfo(const QpInfo& in, char out[kQpInfoBytes]) {
  std::memset(out, 0, kQpInfoBytes);
  net::PutU32(out + 0, in.qpn);
  net::PutU32(out + 4, in.psn);
  std::memcpy(out + 8, &in.lid, 2);
  std::memcpy(out + 10, in.gid, 16);
  net::PutU32(out + 26, kQpDepthMagic);
  uint16_t depth = in.depth;
  if (in.protocol_version == kDevProtoV2) depth |= 0x8000u;
  std::memcpy(out + 30, &depth, 2);
}

QpInfo ParseQpInfo(const char in[kQpInfoBytes]) {
  QpInfo q;
  q.qpn = net::GetU32(in + 0);
  q.psn = net::GetU32(in + 4);
  std::memcpy(&q.lid, in + 8, 2);
  std::memcpy(q.gid, in + 10, 16);
  // The six-byte pad was deterministic zero before negotiation metadata
  // existed. DPQ1 plus the depth high bit therefore provides an exact v2
  // signal without changing the fixed bootstrap frame length.
  if (net::GetU32(in + 26) == kQpDepthMagic) {
    uint16_t depth = 0;
    std::memcpy(&depth, in + 30, 2);
    if ((depth & 0x8000u) != 0) {
      depth &= 0x7FFFu;
      if (depth >= 1 && depth <= 256) {
        q.protocol_version = kDevProtoV2;
        q.depth = depth;
      }
    }
  }
  return q;
}

RcEndpoint::~RcEndpoint() { Close(); }

void RcEndpoint::Close() {
  // Successful QP destruction fences inbound DMA before any MR or buffer is
  // released, including bootstrap failures and abandoned initiator READs.
  // Windows first: deallocating one invalidates and unbinds it (a READ
  // through it fails from then on), and a bound window may hold its QP
  // (Soft-RoCE: the QP's destruction then waits for it). Nothing a window
  // covered is released before the endpoint is gone.
  // A deallocation can fail on a live QP in the middle of a transfer
  // (EBUSY). Move the QP to ERR before retrying: destroying it with a bound
  // window can itself wait on rxe. A failed transition remains fail-closed:
  // do not free storage whose DMA revocation is still unproven.
  std::vector<ibv_mw*> refused;
  for (auto* mw : windows_) {
    if (DeallocWindowForRecovery(ctx_, mw)) refused.push_back(mw);
  }
  windows_.clear();
  window_rkeys_.clear();
  if (!refused.empty() && qp_) {
    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_ERR;
    // Soft-RoCE can wait for a live window during QP destruction, so end its
    // work before retrying deallocation. Transition failure stays fail-closed:
    // this helper never treats an unproven revocation as a release.
    RequireVerbsRelease(ctx_, ibv_modify_qp(qp_, &attr, IBV_QP_STATE),
                        "ibv_modify_qp(QP to ERR)");
    for (int round = 0; round < 10 && !refused.empty(); ++round) {
      if (round != 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      refused.erase(std::remove_if(refused.begin(), refused.end(),
                                   [this](ibv_mw* mw) {
                                     return !DeallocWindowForRecovery(ctx_, mw);
                                   }),
                    refused.end());
    }
  }
  if (qp_) {
    RequireVerbsRelease(ctx_, ibv_destroy_qp(qp_), "ibv_destroy_qp");
    qp_ = nullptr;
  }
  // The injected recovery tries above include post-ERR errors. Even a
  // permanently failing seam cannot authorize dropping a bound window: this
  // final deallocation is the real verb, and failure stays fail-closed.
  for (auto* mw : refused)
    RequireVerbsRelease(ctx_, ibv_dealloc_mw(mw), "ibv_dealloc_mw");
  for (auto* mr : lease_write_mr_) DeregisterMr(mr);
  g_lease_write_mr_active.fetch_sub(lease_write_mr_.size(),
                                   std::memory_order_relaxed);
  lease_write_mr_.clear();
  for (auto* mr : own_mr_) DeregisterMr(mr);
  own_mr_.clear();
  for (auto* mr : lease_read_mr_) DeregisterMr(mr);
  g_lease_read_mr_active.fetch_sub(lease_read_mr_.size(),
                                  std::memory_order_relaxed);
  lease_read_mr_.clear();
  DeregisterMr(control_mr_);
  control_mr_ = nullptr;
  for (auto* m : dmr_) DeregisterMr(m);
  for (auto* mr : transient_mr_) DeregisterMr(mr);
  g_transient_user_mr_active.fetch_sub(transient_mr_.size(),
                                       std::memory_order_relaxed);
  transient_mr_.clear();
  // Each local lookup-cache entry owns one shared-registry reference. Release
  // them before the device reference so an old growth generation is deregistered
  // only after the last endpoint that can still return it has gone idle/closed.
  for (const auto& pool : pool_mr_) SharedReleasePoolMr(ctx_, pool.mr);
  pool_mr_.clear();
  smr_.clear(); rmr_.clear(); dmr_.clear();
  std::free(control_buf_);
  control_buf_ = nullptr;
  control_bytes_ = 0;
  for (auto* b : dbuf_) std::free(b);
  sbuf_.clear(); rbuf_.clear(); dbuf_.clear();
  dbuf_cap_ = 0;
  if (cq_) { ibv_destroy_cq(cq_); cq_ = nullptr; }
  if (chan_) { ibv_destroy_comp_channel(chan_); chan_ = nullptr; }
  // ctx_ + pd_ are borrowed from the shared per-device registry; drop our ref
  // (frees them only when the last connection on this device closes).
  if (ctx_) { ReleaseSharedDevice(ctx_); ctx_ = nullptr; pd_ = nullptr; }
  if (wake_rfd_ >= 0) { ::close(wake_rfd_); wake_rfd_ = -1; }
  if (wake_wfd_ >= 0) { ::close(wake_wfd_); wake_wfd_ = -1; }
}

bool RcEndpoint::Open(const char* dev_name, size_t cap, size_t depth,
                      uint8_t ib_port, bool direct_io_buffers,
                      size_t direct_io_cap) {
  cap_ = cap; depth_ = depth; ib_port_ = ib_port;
  open_errno_ = 0;
  errno = 0;  // so that a failure without an errno does not report an old one
  // errno of the call that failed, taken before Close() can change it.
  const auto fail = [this] {
    open_errno_ = errno;
    Close();
    return false;
  };

  int wp[2];
  if (::pipe(wp) != 0) return fail();  // self-pipe to interrupt WaitComp
  ::fcntl(wp[0], F_SETFL, O_NONBLOCK);
  wake_rfd_ = wp[0]; wake_wfd_ = wp[1];

  // Shared per-device ibv_context + PD (refcounted): the first connection on a
  // device opens it, the rest reuse it -- avoids the per-connection
  // ibv_open_device thrash that stalled high fan-out. Only the QP/CQ/MRs below
  // are per-connection.
  auto shared = AcquireSharedDevice(dev_name);
  ctx_ = shared.first;
  pd_ = shared.second;
  if (!ctx_ || !pd_) return fail();
  device_generation_ = GenerationOf(ctx_);

  chan_ = ibv_create_comp_channel(ctx_);
  if (!chan_) return fail();
  int cqe = static_cast<int>(depth_ * 2 + 4 + window_slots_ * 2);
  cq_ = ibv_create_cq(ctx_, cqe, nullptr, chan_, 0);
  if (!cq_) return fail();
  if (ibv_req_notify_cq(cq_, 0) != 0) return fail();

  // Negotiate scatter-gather width: min(kMaxSge, device cap). SGE0 carries the
  // wire prefix; the rest carry raw-payload segments. The two-SGE
  // [prefix | payload] path remains valid, so raising the cap is additive.
  max_sge_ = 2;
  uint32_t max_qp_wr = 0;
  {
    ibv_device_attr dev_attr{};
    if (ibv_query_device(ctx_, &dev_attr) == 0 && dev_attr.max_sge > 0) {
      const size_t cap_sge = static_cast<size_t>(dev_attr.max_sge);
      max_sge_ = std::min(kMaxSge, cap_sge);
      if (max_sge_ < 2) max_sge_ = 2;
      max_qp_wr = dev_attr.max_qp_wr;
      read_sge_ = dev_attr.max_sge_rd > 0
                      ? static_cast<size_t>(dev_attr.max_sge_rd)
                      : 1;
      device_read_depth_ = std::max(1, dev_attr.max_qp_init_rd_atom);
      device_responder_read_depth_ = std::max(1, dev_attr.max_qp_rd_atom);
    } else {
      max_sge_ = kMaxSge;  // query failed: let ibv_create_qp validate the caps
    }
  }

  // Each slot needs a request/data operation and a control completion.
  constexpr size_t wr_per_slot = 2;
  if (depth_ > (std::numeric_limits<uint32_t>::max() - 1) / wr_per_slot) {
    DFKV_LOG_ERROR("rdma: requested send queue depth overflows uint32");
    Close();
    return false;
  }
  if (window_slots_ > (std::numeric_limits<uint32_t>::max() / 4)) {
    Close();
    return false;
  }
  const uint32_t send_wr = static_cast<uint32_t>(
      depth_ * wr_per_slot + 1 + window_slots_ * 2);
  if (max_qp_wr != 0 && send_wr > max_qp_wr) {
    DFKV_LOG_ERROR("rdma: required send WRs " + std::to_string(send_wr) +
                   " exceed device max_qp_wr " +
                   std::to_string(max_qp_wr));
    Close();
    return false;
  }
  ibv_qp_init_attr qa{};
  qa.send_cq = cq_;
  qa.recv_cq = cq_;
  qa.cap.max_send_wr = send_wr;
  qa.cap.max_recv_wr = static_cast<uint32_t>(depth_ + 1);
  qa.cap.max_send_sge = static_cast<uint32_t>(max_sge_);  // SGE0=hdr, rest=payload segs
  qa.cap.max_recv_sge = static_cast<uint32_t>(max_sge_);
  qa.qp_type = IBV_QPT_RC;
  qa.sq_sig_all = 0;
  qp_ = ibv_create_qp(pd_, &qa);
  if (!qp_) return fail();

  // ibv_create_qp rewrites qa.cap with what the driver ACTUALLY granted, which
  // until now was discarded: max_sge_ came from the device attribute we derived
  // the *request* from, not from the answer. Two reasons to read it back:
  //
  //  - Defence. The spec says a grant is >= the request (or the call fails), so
  //    a smaller grant "cannot happen" -- but if it ever did, every scatter-gather
  //    post would build an SGL the QP cannot accept and fail at post time, far
  //    from the cause. Clamping here turns that into one line at Open().
  //  - Visibility. A grant LARGER than the request is real headroom: fewer
  //    scatter groups per page, so bigger blocks and fewer RDMA ops.
  //
  // Deliberately NOT adopted when larger. sg_payload_segs_ (= max_sge_ - 1)
  // selects the ``|sg={width}:{group}`` key coordinates, so width is part of
  // the key layout, not just a local transport detail. Clients that choose
  // different widths cannot share entries. Adopting a driver-specific grant
  // would silently partition a heterogeneous fleet; raising the width is a
  // deliberate fleet-wide schema decision.
  {
    const size_t granted = std::min<size_t>(qa.cap.max_send_sge, qa.cap.max_recv_sge);
    if (granted < max_sge_) {
      DFKV_LOG_WARN("rdma: QP granted max_sge=" + std::to_string(granted) +
                    " below the requested " + std::to_string(max_sge_) +
                    " (device reported more); clamping to the grant");
      max_sge_ = granted < 2 ? 2 : granted;
    } else if (granted > max_sge_) {
      DFKV_LOG_INFO("rdma: QP granted max_sge=" + std::to_string(granted) +
                    ", above the requested " + std::to_string(max_sge_) +
                    "; keeping the requested width (it selects the |sg=W:G key "
                    "coordinate, so it must stay uniform across the fleet). "
                    "Raise kMaxSge to use the headroom.");
    }
  }

  // QP -> INIT
  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_INIT;
  at.pkey_index = 0;
  at.port_num = ib_port_;
  at.qp_access_flags =
      remote_access_ ? IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                           IBV_ACCESS_REMOTE_READ
                     : IBV_ACCESS_LOCAL_WRITE;
  if (ibv_modify_qp(qp_, &at,
        IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
    Close(); return false;
  }

  // Control buffers: one page-aligned allocation for every send and receive
  // buffer, registered once. Bound to the device's NUMA node before the
  // registration faults the pages in (mbind needs a page-aligned range; the
  // former per-buffer new[] of 32 KiB was heap memory and the bind failed).
  numa_node_ = numa::DeviceNode(dev_name);
  sbuf_.resize(depth_, nullptr); rbuf_.resize(depth_, nullptr);
  smr_.resize(depth_, nullptr); rmr_.resize(depth_, nullptr);
  constexpr size_t kPage = 4096;
  const size_t stride = (cap_ + 63) & ~size_t{63};
  if (depth_ > (std::numeric_limits<size_t>::max() - kPage) / 2 / stride)
    return fail();
  control_bytes_ = (2 * depth_ * stride + kPage - 1) & ~(kPage - 1);
  void* control = nullptr;
  if (posix_memalign(&control, kPage, control_bytes_) != 0) return fail();
  control_buf_ = static_cast<char*>(control);
  numa::BindMemory(control_buf_, control_bytes_, numa_node_);
  control_mr_ =
      ibv_reg_mr(pd_, control_buf_, control_bytes_, IBV_ACCESS_LOCAL_WRITE);
  if (!control_mr_) return fail();
  for (size_t i = 0; i < depth_; ++i) {
    sbuf_[i] = control_buf_ + 2 * i * stride;
    rbuf_[i] = control_buf_ + (2 * i + 1) * stride;
    smr_[i] = control_mr_;
    rmr_[i] = control_mr_;
  }
  if (direct_io_buffers) {
    const size_t dio_cap = direct_io_cap ? direct_io_cap : cap_;
    dbuf_cap_ = dio_cap + 2 * kDirectIoAlign;
    dbuf_.resize(depth_, nullptr);
    dmr_.resize(depth_, nullptr);
  }
  for (size_t i = 0; i < depth_; ++i) {
    if (direct_io_buffers) {
      void* p = nullptr;
      if (posix_memalign(&p, kDirectIoAlign, dbuf_cap_) != 0) return fail();
      dbuf_[i] = static_cast<char*>(p);
      numa::BindMemory(dbuf_[i], dbuf_cap_, numa_node_);
      dmr_[i] = ibv_reg_mr(pd_, dbuf_[i], dbuf_cap_,
                           IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ);
      if (!dmr_[i]) return fail();
    }
  }

  // local addressing info
  PortInfo port;
  if (!CachedPortInfo(ctx_, ib_port_, &port)) {
    if (!QueryPortInfo(ctx_, ib_port_, &port)) return fail();
    StorePortInfo(ctx_, ib_port_, port);
  }
  mtu_ = port.attr.active_mtu;
  local_.lid = port.attr.lid;
  local_.qpn = qp_->qp_num;
  // Random 24-bit starting PSN, not derived from the QPN. The kernel recycles
  // QP numbers, so a QPN-derived PSN repeats whenever a QPN is reused; a stale
  // packet from a torn-down QP could then fall inside the new QP's expected PSN
  // window and be wrongly accepted. A random PSN per Open makes that astronomically
  // unlikely. (PSN is 24 bits on the wire.)
  {
    static thread_local std::mt19937 rng(std::random_device{}());
    local_.psn = rng() & 0xFFFFFF;
  }
  gid_index_ = port.gid_index;
  std::memcpy(local_.gid, port.gid.raw, 16);
  return true;
}

// Transport retry of every QP (client and server). Defaults as before:
// timeout 14 (4.096 us * 2^14 per attempt in the spec; measured on a
// ConnectX host, a SEND to a peer whose QP is gone completed with
// RETRY_EXC after 3.7 s, not the 0.5 s the formula gives), 7 retries, and
// RNR retries 7 (= without limit, so a receiver without a posted buffer
// shows as an op timeout, not a WC error). DFKV_RDMA_QP_TIMEOUT (1..31),
// DFKV_RDMA_QP_RETRY_CNT (0..7), DFKV_RDMA_QP_RNR_RETRY (0..7).
QpRetrySettings ReadQpRetry() {
  auto read = [](const char* name, uint64_t fallback, uint64_t min,
                 uint64_t max) {
    envparse::U64Spec spec;
    spec.fallback = fallback;
    spec.min = min;
    spec.max = max;
    const uint64_t value = envparse::EnvU64(name, spec);
    config_dump::RecordResolved(name, std::to_string(value));
    return static_cast<uint8_t>(value);
  };
  QpRetrySettings out;
  out.timeout = read("DFKV_RDMA_QP_TIMEOUT", 14, 1, 31);
  out.retry_cnt = read("DFKV_RDMA_QP_RETRY_CNT", 7, 0, 7);
  out.rnr_retry = read("DFKV_RDMA_QP_RNR_RETRY", 7, 0, 7);
  return out;
}

const QpRetrySettings& QpRetry() {
  static const QpRetrySettings settings = ReadQpRetry();
  return settings;
}

bool RcEndpoint::Connect(const QpInfo& remote) {
  return ConnectRtr(remote) && ConnectRts();
}

bool RcEndpoint::ConnectRtr(const QpInfo& remote) {
  // INIT -> RTR
  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_RTR;
  at.path_mtu = mtu_;
  at.dest_qp_num = remote.qpn;
  at.rq_psn = remote.psn;
  at.max_dest_rd_atomic = static_cast<uint8_t>(std::min<int>(
      std::max<int>(1, responder_read_depth_), device_responder_read_depth_));
  at.min_rnr_timer = 12;
  at.ah_attr.port_num = ib_port_;
  at.ah_attr.sl = 0;
  if (remote.lid != 0) {  // IB: LID routing
    at.ah_attr.is_global = 0;
    at.ah_attr.dlid = remote.lid;
  } else {                // RoCE: GRH/GID routing
    at.ah_attr.is_global = 1;
    std::memcpy(at.ah_attr.grh.dgid.raw, remote.gid, 16);
    at.ah_attr.grh.sgid_index = gid_index_;
    at.ah_attr.grh.hop_limit = 1;
  }
  int rtr = ibv_modify_qp(qp_, &at,
        IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
        IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
  if (rtr != 0) return false;
  responder_read_depth_ = at.max_dest_rd_atomic;  // as granted, for the log
  return true;
}

bool RcEndpoint::ConnectRts() {
  // RTR -> RTS
  ibv_qp_attr ts{};
  ts.qp_state = IBV_QPS_RTS;
  const QpRetrySettings& retry = QpRetry();
  ts.timeout = retry.timeout;
  ts.retry_cnt = retry.retry_cnt;
  ts.rnr_retry = retry.rnr_retry;
  ts.sq_psn = local_.psn;
  ts.max_rd_atomic = static_cast<uint8_t>(std::min<int>(
      std::max<int>(1, read_depth_), device_read_depth_));
  int rts = ibv_modify_qp(qp_, &ts,
        IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
        IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
  if (rts != 0) return false;
  if (logging::CurrentLevel() <= logging::kDebug)
    logging::Emit(logging::kDebug, "DEBUG",
                  "rdma: QP " + std::to_string(local_.qpn) + " path MTU " +
                      std::to_string(128 << static_cast<int>(mtu_)) +
                      " B, READ depth " + std::to_string(ts.max_rd_atomic) +
                      ", responder READ depth " +
                      std::to_string(responder_read_depth_));
  return true;
}

bool RcEndpoint::QueryReadDepths(int* initiator, int* responder) const {
  if (!qp_) return false;
  ibv_qp_attr attr{};
  ibv_qp_init_attr init{};
  if (ibv_query_qp(qp_, &attr,
                   IBV_QP_MAX_QP_RD_ATOMIC | IBV_QP_MAX_DEST_RD_ATOMIC,
                   &init) != 0)
    return false;
  *initiator = attr.max_rd_atomic;
  *responder = attr.max_dest_rd_atomic;
  return true;
}

bool RcEndpoint::PostRecv(size_t slot) {
  if (slot >= depth_ || cap_ > std::numeric_limits<uint32_t>::max())
    return false;
  ibv_sge sge{};
  sge.addr = reinterpret_cast<uintptr_t>(rbuf_[slot]);
  sge.length = static_cast<uint32_t>(cap_);
  sge.lkey = rmr_[slot]->lkey;
  ibv_recv_wr wr{}, *bad = nullptr;
  wr.wr_id = slot; wr.sg_list = &sge; wr.num_sge = 1;
  return ibv_post_recv(qp_, &wr, &bad) == 0;
}

bool RcEndpoint::PostSend(size_t slot, size_t len) {
  if (slot >= depth_ || len > cap_ ||
      len > std::numeric_limits<uint32_t>::max())
    return false;
  ibv_sge sge{};
  sge.addr = reinterpret_cast<uintptr_t>(sbuf_[slot]);
  sge.length = static_cast<uint32_t>(len);
  sge.lkey = smr_[slot]->lkey;
  ibv_send_wr wr{}, *bad = nullptr;
  wr.wr_id = slot; wr.sg_list = &sge; wr.num_sge = 1;
  wr.opcode = IBV_WR_SEND; wr.send_flags = IBV_SEND_SIGNALED;
  return ibv_post_send(qp_, &wr, &bad) == 0;
}

bool RcEndpoint::StagePoolMr(void* base, size_t size, bool remote_write,
                             PoolMrRegistration* registration) {
  if (!registration || !ctx_ || !pd_ || !base || size == 0) return false;
  const auto b = reinterpret_cast<uintptr_t>(base);
  if (size > std::numeric_limits<uintptr_t>::max() - b) return false;
  const int access = IBV_ACCESS_LOCAL_WRITE |
                     (remote_write ? IBV_ACCESS_REMOTE_WRITE : 0);
  *registration = PoolMrRegistration{b, size, access, nullptr, false};
  for (const auto& p : pool_mr_) {
    if (p.base == b && p.size >= size && (p.access & access) == access) {
      registration->mr = p.mr;
      return true;
    }
  }
  // Register on the process-wide shared PD, then cache the shared MR in this
  // endpoint for lock-free datapath range lookup. New entries go first because
  // an access upgrade covering the same range must win over an older
  // LOCAL_WRITE-only registration.
  ibv_mr* mr = SharedAddPoolMr(ctx_, pd_, base, size, access);
  if (!mr) return false;
  pool_mr_.insert(pool_mr_.begin(), PoolMr{b, size, access, mr});
  registration->mr = mr;
  registration->added = true;
  return true;
}

void RcEndpoint::RollbackPoolMr(PoolMrRegistration* registration) {
  if (!registration || !registration->added) return;
  const auto it = std::find_if(
      pool_mr_.begin(), pool_mr_.end(), [registration](const PoolMr& pool) {
        return pool.base == registration->base &&
               pool.size == registration->size &&
               pool.access == registration->access &&
               pool.mr == registration->mr;
      });
  if (it != pool_mr_.end()) {
    ibv_mr* mr = it->mr;
    pool_mr_.erase(it);
    SharedReleasePoolMr(ctx_, mr);
  }
  registration->added = false;
}

void RcEndpoint::CommitPoolMr(PoolMrRegistration* registration,
                              std::vector<ibv_mr*>* retired) {
  if (!registration || !registration->added) return;
  bool kept_generation = false;
  for (auto it = pool_mr_.begin(); it != pool_mr_.end();) {
    const bool staged =
        !kept_generation && it->base == registration->base &&
        it->size == registration->size &&
        it->access == registration->access && it->mr == registration->mr;
    if (staged) {
      kept_generation = true;
      ++it;
      continue;
    }
    const bool superseded =
        it->base == registration->base &&
        it->size <= registration->size &&
        (registration->access & it->access) == it->access;
    if (!superseded) {
      ++it;
      continue;
    }
    ibv_mr* old = it->mr;
    it = pool_mr_.erase(it);
    SharedReleasePoolMr(ctx_, old, retired);
  }
  registration->added = false;
}

bool RcEndpoint::AddPoolMr(void* base, size_t size, bool remote_write) {
  PoolMrRegistration registration;
  if (!StagePoolMr(base, size, remote_write, &registration)) return false;
  CommitPoolMr(&registration);
  return true;
}

bool RcEndpoint::EnsurePoolMrs(
    const std::vector<std::pair<void*, size_t>>& regions, bool remote_write,
    std::vector<ibv_mr*>* retired) {
  std::vector<PoolMrRegistration> registrations(regions.size());
  return RunPoolMrTransaction(
      regions.size(),
      [&](size_t index) {
        return StagePoolMr(regions[index].first, regions[index].second,
                           remote_write, &registrations[index]);
      },
      [&](size_t index) { CommitPoolMr(&registrations[index], retired); },
      [&](size_t index) { RollbackPoolMr(&registrations[index]); });
}

void RcEndpoint::DeregisterRetired(std::vector<ibv_mr*>* retired) {
  if (!retired) return;
  for (ibv_mr* mr : *retired) {
    if (g_pool_deregistration_seam) g_pool_deregistration_seam();
    DeregisterMr(mr);
  }
  retired->clear();
}

ibv_mr* RcEndpoint::RegisterOwnRegion(void* base, size_t size) {
  if (!pd_ || !base || size == 0) return nullptr;
  ibv_mr* mr = ibv_reg_mr(
      pd_, base, size, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  if (mr) own_mr_.push_back(mr);
  return mr;
}

ibv_mr* RcEndpoint::RegisterLeaseWriteRegion(void* base, size_t size) {
  if (!pd_ || !base || size == 0) return nullptr;
  ibv_mr* mr = ibv_reg_mr(
      pd_, base, size, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  if (!mr) return nullptr;
  lease_write_mr_.push_back(mr);
  g_lease_write_mr_active.fetch_add(1, std::memory_order_relaxed);
  return mr;
}

void RcEndpoint::ReleaseLeaseWriteRegion(ibv_mr* mr) {
  if (!mr) return;
  const auto it = std::find(lease_write_mr_.begin(), lease_write_mr_.end(), mr);
  if (it == lease_write_mr_.end()) std::abort();
  // Synchronous revocation completes before the caller may recycle the range.
  DeregisterMr(mr);
  lease_write_mr_.erase(it);
  g_lease_write_mr_active.fetch_sub(1, std::memory_order_relaxed);
}

uint64_t RcEndpoint::LeaseWriteMrActive() {
  return g_lease_write_mr_active.load(std::memory_order_relaxed);
}

ibv_mr* RcEndpoint::RegisterLeaseReadRegion(void* base, size_t size) {
  if (!pd_ || !base || size == 0) return nullptr;
  ibv_mr* mr = ibv_reg_mr(
      pd_, base, size, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ);
  if (!mr) return nullptr;
  lease_read_mr_.push_back(mr);
  g_lease_read_mr_active.fetch_add(1, std::memory_order_relaxed);
  return mr;
}

void RcEndpoint::ReleaseLeaseReadRegion(ibv_mr* mr) {
  if (!mr) return;
  const auto it = std::find(lease_read_mr_.begin(), lease_read_mr_.end(), mr);
  if (it == lease_read_mr_.end()) std::abort();
  DeregisterMr(mr);
  lease_read_mr_.erase(it);
  g_lease_read_mr_active.fetch_sub(1, std::memory_order_relaxed);
}

uint64_t RcEndpoint::LeaseReadMrActive() {
  return g_lease_read_mr_active.load(std::memory_order_relaxed);
}
bool RcEndpoint::ProbeType2Windows() {
  if (!ctx_ || !pd_) return false;
  ibv_device_attr attr{};
  if (ibv_query_device(ctx_, &attr) != 0 ||
      (attr.device_cap_flags & IBV_DEVICE_MEM_WINDOW_TYPE_2B) == 0)
    return false;
  ibv_mw* mw = ibv_alloc_mw(pd_, IBV_MW_TYPE_2);
  if (!mw) return false;
  RequireVerbsRelease(ctx_, ibv_dealloc_mw(mw), "ibv_dealloc_mw");
  return true;
}

int RcEndpoint::MaxWindows() const {
  ibv_device_attr attr{};
  if (!ctx_ || ibv_query_device(ctx_, &attr) != 0) return 0;
  return attr.max_mw;
}

uint64_t RcEndpoint::PortRateMbps() const {
  if (!ctx_) return 0;
  ibv_port_attr attr{};
  if (ibv_query_port(ctx_, ib_port_, &attr) != 0) return 0;
  uint64_t lane = 0;  // Mbit/s per lane
  switch (attr.active_speed) {
    case 1: lane = 2500; break;     // SDR
    case 2: lane = 5000; break;     // DDR
    case 4: lane = 10000; break;    // QDR
    case 8: lane = 10000; break;    // FDR10
    case 16: lane = 14000; break;   // FDR
    case 32: lane = 25000; break;   // EDR
    case 64: lane = 50000; break;   // HDR
    case 128: lane = 100000; break; // NDR
    default: return 0;
  }
  uint64_t lanes = 0;
  switch (attr.active_width) {
    case 1: lanes = 1; break;
    case 2: lanes = 4; break;
    case 4: lanes = 8; break;
    case 8: lanes = 12; break;
    case 16: lanes = 2; break;
    default: return 0;
  }
  return lane * lanes;
}

void RcEndpoint::SetWindowAllocSeamForTest(std::function<bool()> seam) {
  std::lock_guard<std::mutex> lk(g_window_test_mu);
  g_window_alloc_seam = std::move(seam);
}

void RcEndpoint::SetWindowDeallocSeamForTest(std::function<int(ibv_mw*)> seam) {
  std::lock_guard<std::mutex> lk(g_window_test_mu);
  g_window_dealloc_seam = std::move(seam);
}

void RcEndpoint::SetWindowBindObserverForTest(
    std::function<void(ibv_mw*)> observer) {
  std::lock_guard<std::mutex> lk(g_window_test_mu);
  g_window_bind_observer = std::move(observer);
}

bool RcEndpoint::AllocWindows(size_t n) {
  if (!pd_ || !windows_.empty()) return false;
  std::function<bool()> alloc_seam;
  {
    std::lock_guard<std::mutex> lk(g_window_test_mu);
    alloc_seam = g_window_alloc_seam;
  }
  for (size_t i = 0; i < n; ++i) {
    ibv_mw* mw = alloc_seam && !alloc_seam()
                     ? nullptr
                     : ibv_alloc_mw(pd_, IBV_MW_TYPE_2);
    if (!mw) {
      for (auto* allocated : windows_)
        RequireVerbsRelease(ctx_, ibv_dealloc_mw(allocated), "ibv_dealloc_mw");
      windows_.clear();
      window_rkeys_.clear();
      return false;
    }
    windows_.push_back(mw);
    window_rkeys_.push_back(mw->rkey);
  }
  return true;
}

bool RcEndpoint::PostBindWindow(size_t i, ibv_mr* region, const void* addr,
                                size_t len, uint64_t wr_id, uint32_t* rkey,
                                bool signaled) {
  if (!qp_ || i >= windows_.size() || !region || len == 0) return false;
  const uint32_t next = ibv_inc_rkey(window_rkeys_[i]);
  ibv_send_wr wr{}, *bad = nullptr;
  wr.wr_id = wr_id;
  wr.opcode = IBV_WR_BIND_MW;
  wr.send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  wr.bind_mw.mw = windows_[i];
  wr.bind_mw.rkey = next;
  wr.bind_mw.bind_info.mr = region;
  wr.bind_mw.bind_info.addr = reinterpret_cast<uint64_t>(addr);
  wr.bind_mw.bind_info.length = len;
  wr.bind_mw.bind_info.mw_access_flags = IBV_ACCESS_REMOTE_READ;
  if (ibv_post_send(qp_, &wr, &bad) != 0) return false;
  std::function<void(ibv_mw*)> observer;
  {
    std::lock_guard<std::mutex> lk(g_window_test_mu);
    observer = g_window_bind_observer;
  }
  if (observer) observer(windows_[i]);
  // The window's current key, which the next bind must name (Soft-RoCE
  // refuses a bind that names an older one); a posted bind does not update
  // it as ibv_bind_mw does.
  windows_[i]->rkey = next;
  window_rkeys_[i] = next;
  *rkey = next;
  return true;
}

bool RcEndpoint::PostLocalInvalidate(uint32_t rkey, uint64_t wr_id,
                                     bool signaled) {
  if (!qp_) return false;
  ibv_send_wr wr{}, *bad = nullptr;
  wr.wr_id = wr_id;
  wr.opcode = IBV_WR_LOCAL_INV;
  wr.send_flags = signaled ? IBV_SEND_SIGNALED : 0;
  wr.invalidate_rkey = rkey;
  return ibv_post_send(qp_, &wr, &bad) == 0;
}

ibv_mr* RcEndpoint::RegisterBindRegion(void* base, size_t size) {
  if (!pd_ || !base || size == 0) return nullptr;
  return ibv_reg_mr(pd_, base, size,
                    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_MW_BIND);
}

int RcEndpoint::DeregisterBindRegion(ibv_mr* mr) {
  if (!mr) return 0;
  ibv_context* const ctx = mr->context;
  const int error = ibv_dereg_mr(mr);
  // Only a context-aware release guard may authorize dropping the region.
  // Ordinary errors abort here, so no registry can discard an MR whose RAM
  // remains DMA-visible; a proven disassociated context counts the failure.
  RequireVerbsRelease(ctx, error, "ibv_dereg_mr(window region)");
  return error;
}

int RcEndpoint::QpAccessFlags() const {
  if (!qp_) return -1;
  ibv_qp_attr attr{};
  ibv_qp_init_attr init{};
  if (ibv_query_qp(qp_, &attr, IBV_QP_ACCESS_FLAGS, &init) != 0) return -1;
  return static_cast<int>(attr.qp_access_flags);
}

ibv_mr* RcEndpoint::RegisterUser(void* addr, size_t len) {
  if (!addr || len == 0) return nullptr;
  const auto address = reinterpret_cast<uintptr_t>(addr);
  for (const auto& pool : pool_mr_) {
    if (address >= pool.base && len <= pool.size &&
        address - pool.base <= pool.size - len) {
      return pool.mr;
    }
  }
  return nullptr;
}

ibv_mr* RcEndpoint::RegisterTransient(void* addr, size_t len,
                                      TransientAccess mode) {
  if (!addr || len == 0) {
    errno = EINVAL;  // callers read errno to tell why there is no MR
    return nullptr;
  }
  const auto a = reinterpret_cast<uintptr_t>(addr);
  const int access =
      mode == TransientAccess::kRemoteWrite
          ? IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE
      : mode == TransientAccess::kLocalWrite ? IBV_ACCESS_LOCAL_WRITE
                                             : 0;
  for (const auto& p : pool_mr_) {
    if (a >= p.base && len <= p.size && a - p.base <= p.size - len &&
        (p.access & access) == access) {
      return p.mr;
    }
  }
  if (g_transient_registration_seam &&
      !g_transient_registration_seam(addr, len)) {
    errno = ENOMEM;
    return nullptr;
  }
  ibv_mr* mr = ibv_reg_mr(pd_, addr, len, access);
  if (mr) {
    transient_mr_.push_back(mr);
    g_adhoc_user_mr.fetch_add(1, std::memory_order_relaxed);
    g_transient_user_mr_active.fetch_add(1, std::memory_order_relaxed);
  }
  return mr;
}

void RcEndpoint::ReleaseTransient(ibv_mr* mr) {
  if (!mr) return;
  const auto it = std::find(transient_mr_.begin(), transient_mr_.end(), mr);
  if (it == transient_mr_.end()) return;
  DeregisterMr(mr);
  transient_mr_.erase(it);
  g_transient_user_mr_active.fetch_sub(1, std::memory_order_relaxed);
}



bool RcEndpoint::PostSendScatter(size_t slot, size_t hdr_len, const void* payload,
                                 size_t payload_len, ibv_mr* payload_mr) {
  if (slot >= depth_ || hdr_len > cap_ ||
      hdr_len > std::numeric_limits<uint32_t>::max() ||
      payload_len > std::numeric_limits<uint32_t>::max() ||
      (payload_len != 0 && (!payload || !payload_mr)))
    return false;
  ibv_sge sge[2]{};
  sge[0].addr = reinterpret_cast<uintptr_t>(sbuf_[slot]);  // request wire prefix
  sge[0].length = static_cast<uint32_t>(hdr_len);
  sge[0].lkey = smr_[slot]->lkey;
  sge[1].addr = reinterpret_cast<uintptr_t>(payload);      // payload from caller's MR
  sge[1].length = static_cast<uint32_t>(payload_len);
  sge[1].lkey = payload_len ? payload_mr->lkey : 0;
  ibv_send_wr wr{}, *bad = nullptr;
  wr.wr_id = slot; wr.sg_list = sge;
  wr.num_sge = payload_len ? 2 : 1;  // empty value -> prefix-only 1-SGE send
  wr.opcode = IBV_WR_SEND; wr.send_flags = IBV_SEND_SIGNALED;
  return ibv_post_send(qp_, &wr, &bad) == 0;
}

bool RcEndpoint::PostRecvScatter(size_t slot, void* payload, size_t payload_len,
                                 ibv_mr* payload_mr, size_t hdr_bytes) {
  if (slot >= depth_ || hdr_bytes > cap_ ||
      hdr_bytes > std::numeric_limits<uint32_t>::max() ||
      payload_len > std::numeric_limits<uint32_t>::max() ||
      payload_len == 0 || !payload || !payload_mr)
    return false;
  ibv_sge sge[2]{};
  sge[0].addr = reinterpret_cast<uintptr_t>(rbuf_[slot]);  // response wire prefix
  sge[0].length = static_cast<uint32_t>(hdr_bytes);
  sge[0].lkey = rmr_[slot]->lkey;
  sge[1].addr = reinterpret_cast<uintptr_t>(payload);      // payload -> caller buffer
  sge[1].length = static_cast<uint32_t>(payload_len);
  sge[1].lkey = payload_mr->lkey;
  ibv_recv_wr wr{}, *bad = nullptr;
  wr.wr_id = slot; wr.sg_list = sge; wr.num_sge = 2;
  return ibv_post_recv(qp_, &wr, &bad) == 0;
}

bool RcEndpoint::PostSendScatterMulti(
    size_t slot, size_t hdr_len,
    const std::vector<std::pair<const void*, uint32_t>>& segs,
    const std::vector<ibv_mr*>& mrs) {
  // SGE0 = wire prefix from sbuf_[slot]; SGE[1..] = one raw-payload segment
  // each. Validate every parallel vector before indexing it.
  if (slot >= depth_ || hdr_len > cap_ ||
      hdr_len > std::numeric_limits<uint32_t>::max() ||
      segs.size() != mrs.size() || segs.size() >= max_sge_) {
    return false;
  }
  std::vector<ibv_sge> sge(1 + segs.size());
  sge[0].addr = reinterpret_cast<uintptr_t>(sbuf_[slot]);
  sge[0].length = static_cast<uint32_t>(hdr_len);
  sge[0].lkey = smr_[slot]->lkey;
  for (size_t i = 0; i < segs.size(); ++i) {
    if (segs[i].second && (!segs[i].first || !mrs[i])) return false;
    sge[1 + i].addr = reinterpret_cast<uintptr_t>(segs[i].first);
    sge[1 + i].length = segs[i].second;
    sge[1 + i].lkey = segs[i].second ? mrs[i]->lkey : 0;
  }
  ibv_send_wr wr{}, *bad = nullptr;
  wr.wr_id = slot; wr.sg_list = sge.data();
  wr.num_sge = static_cast<int>(sge.size());
  wr.opcode = IBV_WR_SEND; wr.send_flags = IBV_SEND_SIGNALED;
  return ibv_post_send(qp_, &wr, &bad) == 0;
}

bool RcEndpoint::PostRecvScatterMulti(
    size_t slot, const std::vector<std::pair<void*, uint32_t>>& segs,
    const std::vector<ibv_mr*>& mrs, size_t hdr_bytes) {
  // SGE0 = header into rbuf_[slot]; SGE[1..] = one destination segment.
  // Validate every parallel vector before indexing it.
  if (slot >= depth_ || hdr_bytes > cap_ ||
      hdr_bytes > std::numeric_limits<uint32_t>::max() ||
      segs.size() != mrs.size() || segs.size() >= max_sge_) {
    return false;
  }
  std::vector<ibv_sge> sge(1 + segs.size());
  sge[0].addr = reinterpret_cast<uintptr_t>(rbuf_[slot]);
  sge[0].length = static_cast<uint32_t>(hdr_bytes);
  sge[0].lkey = rmr_[slot]->lkey;
  for (size_t i = 0; i < segs.size(); ++i) {
    if (segs[i].second && (!segs[i].first || !mrs[i])) return false;
    sge[1 + i].addr = reinterpret_cast<uintptr_t>(segs[i].first);
    sge[1 + i].length = segs[i].second;
    sge[1 + i].lkey = segs[i].second ? mrs[i]->lkey : 0;
  }
  ibv_recv_wr wr{}, *bad = nullptr;
  wr.wr_id = slot; wr.sg_list = sge.data();
  wr.num_sge = static_cast<int>(sge.size());
  return ibv_post_recv(qp_, &wr, &bad) == 0;
}

bool RcEndpoint::PostReadSg(size_t slot, const ibv_sge* sges, size_t count,
                            uint64_t remote_addr, uint32_t remote_rkey) {
  if (slot >= depth_ || count == 0 || count > ReadSge() || !sges ||
      remote_addr == 0 || remote_rkey == 0)
    return false;
  ibv_send_wr wr{}, *bad = nullptr;
  wr.wr_id = slot;
  wr.sg_list = const_cast<ibv_sge*>(sges);
  wr.num_sge = static_cast<int>(count);
  wr.opcode = IBV_WR_RDMA_READ;
  wr.send_flags = IBV_SEND_SIGNALED;
  wr.wr.rdma.remote_addr = remote_addr;
  wr.wr.rdma.rkey = remote_rkey;
  return ibv_post_send(qp_, &wr, &bad) == 0;
}

bool RcEndpoint::PostRead(size_t slot, void* destination, size_t length,
                          ibv_mr* destination_mr, uint64_t remote_addr,
                          uint32_t remote_rkey) {
  if (slot >= depth_ || length > std::numeric_limits<uint32_t>::max() ||
      (length != 0 && (!destination || !destination_mr)) ||
      remote_addr == 0 || remote_rkey == 0) {
    return false;
  }
  ibv_sge sge{};
  sge.addr = reinterpret_cast<uintptr_t>(destination);
  sge.length = static_cast<uint32_t>(length);
  sge.lkey = length ? destination_mr->lkey : 0;
  ibv_send_wr wr{}, *bad = nullptr;
  wr.wr_id = slot;
  wr.sg_list = &sge;
  wr.num_sge = length ? 1 : 0;
  wr.opcode = IBV_WR_RDMA_READ;
  wr.send_flags = IBV_SEND_SIGNALED;
  wr.wr.rdma.remote_addr = remote_addr;
  wr.wr.rdma.rkey = remote_rkey;
  return ibv_post_send(qp_, &wr, &bad) == 0;
}

bool RcEndpoint::PostWrite(size_t slot, const void* source, size_t length,
                           ibv_mr* source_mr, uint64_t remote_addr,
                           uint32_t remote_rkey) {
  if (slot >= depth_ || length > std::numeric_limits<uint32_t>::max() ||
      (length != 0 && (!source || !source_mr)) ||
      remote_addr == 0 || remote_rkey == 0) {
    return false;
  }
  ibv_sge sge{};
  sge.addr = reinterpret_cast<uintptr_t>(source);
  sge.length = static_cast<uint32_t>(length);
  sge.lkey = length ? source_mr->lkey : 0;
  ibv_send_wr wr{}, *bad = nullptr;
  wr.wr_id = slot;
  wr.sg_list = &sge;
  wr.num_sge = length ? 1 : 0;
  wr.opcode = IBV_WR_RDMA_WRITE;
  wr.send_flags = IBV_SEND_SIGNALED;
  wr.wr.rdma.remote_addr = remote_addr;
  wr.wr.rdma.rkey = remote_rkey;
  return ibv_post_send(qp_, &wr, &bad) == 0;
}

bool RcEndpoint::PostWriteImm(size_t slot, size_t length,
                              uint64_t remote_addr, uint32_t remote_rkey,
                              uint32_t immediate) {
  if (slot >= depth_ || length > cap_ ||
      length > std::numeric_limits<uint32_t>::max() ||
      remote_addr == 0 || remote_rkey == 0) {
    return false;
  }
  ibv_sge sge{};
  sge.addr = reinterpret_cast<uintptr_t>(sbuf_[slot]);
  sge.length = static_cast<uint32_t>(length);
  sge.lkey = smr_[slot]->lkey;
  ibv_send_wr wr{}, *bad = nullptr;
  wr.wr_id = slot;
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
  wr.send_flags = IBV_SEND_SIGNALED;
  wr.imm_data = htonl(immediate);
  wr.wr.rdma.remote_addr = remote_addr;
  wr.wr.rdma.rkey = remote_rkey;
  return ibv_post_send(qp_, &wr, &bad) == 0;
}

bool RcEndpoint::PostWriteImmScatter(
    size_t slot, size_t header_len, const void* payload, size_t payload_len,
    ibv_mr* payload_mr, uint64_t remote_addr, uint32_t remote_rkey,
    uint32_t immediate) {
  if (slot >= depth_ || header_len > cap_ ||
      header_len > std::numeric_limits<uint32_t>::max() ||
      payload_len > std::numeric_limits<uint32_t>::max() ||
      (payload_len != 0 && (!payload || !payload_mr)) ||
      remote_addr == 0 || remote_rkey == 0) {
    return false;
  }
  ibv_sge sge[2]{};
  sge[0].addr = reinterpret_cast<uintptr_t>(sbuf_[slot]);
  sge[0].length = static_cast<uint32_t>(header_len);
  sge[0].lkey = smr_[slot]->lkey;
  sge[1].addr = reinterpret_cast<uintptr_t>(payload);
  sge[1].length = static_cast<uint32_t>(payload_len);
  sge[1].lkey = payload_len ? payload_mr->lkey : 0;
  ibv_send_wr wr{}, *bad = nullptr;
  wr.wr_id = slot;
  wr.sg_list = sge;
  wr.num_sge = payload_len ? 2 : 1;
  wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
  wr.send_flags = IBV_SEND_SIGNALED;
  wr.imm_data = htonl(immediate);
  wr.wr.rdma.remote_addr = remote_addr;
  wr.wr.rdma.rkey = remote_rkey;
  return ibv_post_send(qp_, &wr, &bad) == 0;
}

bool RcEndpoint::PostWriteScatter(
    size_t slot, size_t header_len, const void* payload, size_t payload_len,
    ibv_mr* payload_mr, uint64_t remote_addr, uint32_t remote_rkey) {
  if (slot >= depth_ || header_len > cap_ ||
      header_len > std::numeric_limits<uint32_t>::max() ||
      payload_len > std::numeric_limits<uint32_t>::max() ||
      (payload_len != 0 && (!payload || !payload_mr)) ||
      remote_addr == 0 || remote_rkey == 0) {
    return false;
  }
  ibv_sge sge[2]{};
  sge[0].addr = reinterpret_cast<uintptr_t>(sbuf_[slot]);
  sge[0].length = static_cast<uint32_t>(header_len);
  sge[0].lkey = smr_[slot]->lkey;
  sge[1].addr = reinterpret_cast<uintptr_t>(payload);
  sge[1].length = static_cast<uint32_t>(payload_len);
  sge[1].lkey = payload_len ? payload_mr->lkey : 0;
  ibv_send_wr wr{}, *bad = nullptr;
  wr.wr_id = slot;
  wr.sg_list = sge;
  wr.num_sge = payload_len ? 2 : 1;
  wr.opcode = IBV_WR_RDMA_WRITE;
  wr.send_flags = 0;
  wr.wr.rdma.remote_addr = remote_addr;
  wr.wr.rdma.rkey = remote_rkey;
  return ibv_post_send(qp_, &wr, &bad) == 0;
}

bool RcEndpoint::PostWriteImmScatterMulti(
    size_t slot, size_t header_len,
    const std::vector<std::pair<const void*, uint32_t>>& segs,
    const std::vector<ibv_mr*>& mrs, uint64_t remote_addr,
    uint32_t remote_rkey, uint32_t immediate) {
  if (slot >= depth_ || segs.size() != mrs.size() ||
      segs.size() >= max_sge_ || header_len > cap_ ||
      header_len > std::numeric_limits<uint32_t>::max() ||
      remote_addr == 0 || remote_rkey == 0) {
    return false;
  }
  std::vector<ibv_sge> sge(1 + segs.size());
  sge[0].addr = reinterpret_cast<uintptr_t>(sbuf_[slot]);
  sge[0].length = static_cast<uint32_t>(header_len);
  sge[0].lkey = smr_[slot]->lkey;
  for (size_t i = 0; i < segs.size(); ++i) {
    if (segs[i].second != 0 && (!segs[i].first || !mrs[i])) return false;
    sge[i + 1].addr = reinterpret_cast<uintptr_t>(segs[i].first);
    sge[i + 1].length = segs[i].second;
    sge[i + 1].lkey = segs[i].second ? mrs[i]->lkey : 0;
  }
  ibv_send_wr wr{}, *bad = nullptr;
  wr.wr_id = slot;
  wr.sg_list = sge.data();
  wr.num_sge = static_cast<int>(sge.size());
  wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
  wr.send_flags = IBV_SEND_SIGNALED;
  wr.imm_data = htonl(immediate);
  wr.wr.rdma.remote_addr = remote_addr;
  wr.wr.rdma.rkey = remote_rkey;
  return ibv_post_send(qp_, &wr, &bad) == 0;
}

int RcEndpoint::ObserveCompletions(ibv_wc* out, int got) {
  if (got < 0) {
    g_cq_errors.fetch_add(1, std::memory_order_relaxed);
  } else if (got > 0) {
    g_cq_completions.fetch_add(static_cast<uint64_t>(got),
                               std::memory_order_relaxed);
    uint64_t failed = 0;
    for (int i = 0; i < got; ++i) {
      if (out[i].status == IBV_WC_SUCCESS) {
        ++succeeded_completions_;
        continue;
      }
      ++failed;
      // Remember the cause, not the flush that follows it (see failed_wc()).
      if (!has_failed_wc_) {
        failed_wc_ = out[i];
        has_failed_wc_ = true;
      }
    }
    if (failed != 0)
      g_cq_errors.fetch_add(failed, std::memory_order_relaxed);
  }
  return got;
}

int RcEndpoint::PollComp(ibv_wc* out, int max) {
  return ObserveCompletions(out, ibv_poll_cq(cq_, max, out));
}

int RcEndpoint::WaitComp(ibv_wc* out, int max, int timeout_ms, int also_fd) {
  if (busy_poll_) {
    using Clock = std::chrono::steady_clock;
    auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms < 0 ? 0 : timeout_ms);
    for (;;) {
      int got = ibv_poll_cq(cq_, max, out);
      if (got != 0) return ObserveCompletions(out, got);
      // Wake() sets this before writing the pipe: no system call per spin.
      if (woken_.load(std::memory_order_acquire)) return -1;
      if (also_fd >= 0) {
        pollfd pfd{also_fd, POLLIN, 0};
        if (::poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN))
          return ObserveCompletions(out, 0);
      }
      if (timeout_ms == 0) return ObserveCompletions(out, 0);
      if (timeout_ms > 0 && Clock::now() >= deadline)
        return ObserveCompletions(out, 0);
    }
  }
  if (spin_us_ != 0 && timeout_ms != 0) {
    // The spin comes out of the timeout, not on top of it.
    const auto start = std::chrono::steady_clock::now();
    auto spin_until = start + std::chrono::microseconds(spin_us_);
    if (timeout_ms > 0)
      spin_until = std::min(spin_until,
                            start + std::chrono::milliseconds(timeout_ms));
    do {
      const int got = ibv_poll_cq(cq_, max, out);
      if (got != 0) return ObserveCompletions(out, got);
    } while (std::chrono::steady_clock::now() < spin_until &&
             !woken_.load(std::memory_order_relaxed));
    if (woken_.load(std::memory_order_acquire)) return -1;
    if (timeout_ms > 0) {
      const auto spent = std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - start);
      timeout_ms = static_cast<int>(
          std::max<int64_t>(0, timeout_ms - spent.count()));
      if (timeout_ms == 0) return ObserveCompletions(out, ibv_poll_cq(cq_, max, out));
    }
  }
  // One deadline for the call: a wake-up that brings no completion (a CQ
  // event for one already reaped, a signal) waits only for what is left.
  const auto until = std::chrono::steady_clock::now() +
                     std::chrono::milliseconds(timeout_ms < 0 ? 0 : timeout_ms);
  bool empty_wake = false;  // a wake-up came and brought no completion
  for (;;) {
    int got = ibv_poll_cq(cq_, max, out);
    if (got != 0) return ObserveCompletions(out, got);
    // No completion ready: arm notify, poll once more (close the race where a
    // completion arrived between the empty poll and the notify), then block on
    // the comp-channel fd OR the wake pipe (so Stop() can interrupt us).
    notify_arms_.fetch_add(1, std::memory_order_relaxed);
    if (ibv_req_notify_cq(cq_, 0) != 0) return ObserveCompletions(out, -1);
    got = ibv_poll_cq(cq_, max, out);
    if (got != 0) return ObserveCompletions(out, got);
    pollfd pfds[3] = {{chan_->fd, POLLIN, 0}, {wake_rfd_, POLLIN, 0},
                      {also_fd, POLLIN, 0}};
    int wait_ms = timeout_ms;
    if (timeout_ms > 0 && empty_wake) {
      // Rounded up: a 1 ms wait (the server's) must not become a spin.
      const auto left = std::chrono::duration_cast<std::chrono::microseconds>(
          until - std::chrono::steady_clock::now());
      wait_ms = static_cast<int>(std::max<int64_t>(0, (left.count() + 999) / 1000));
    }
    int pr = ::poll(pfds, also_fd >= 0 ? 3 : 2, wait_ms);
    if (pr < 0) {
      if (errno == EINTR) {
        empty_wake = true;
        continue;
      }
      return ObserveCompletions(out, -1);
    }
    if (pr == 0) {
      // Read once: a 1 ms wait times out on every idle poll.
      static const bool qp_diag = std::getenv("DFKV_TRN14_QP_DIAG") != nullptr;
      if (qp_diag) {
        DFKV_LOG_WARN("TRN14_PROVIDER_POLL qp=" + std::to_string(local_.qpn) +
                      " poll_return=" + std::to_string(pr) + " wait_ms=" +
                      std::to_string(wait_ms) + " chan_revents=" +
                      std::to_string(pfds[0].revents) + " wake_revents=" +
                      std::to_string(pfds[1].revents) + " disk_revents=" +
                      std::to_string(pfds[2].revents));
      }
      return ObserveCompletions(out, ibv_poll_cq(cq_, max, out));
    }
    if (pfds[1].revents & POLLIN) return -1;  // expected shutdown wake
    if (pfds[0].revents & POLLIN) {
      ibv_cq* ev_cq = nullptr;
      void* ev_ctx = nullptr;
      if (ibv_get_cq_event(chan_, &ev_cq, &ev_ctx) != 0)
        return ObserveCompletions(out, -1);
      ibv_ack_cq_events(ev_cq, 1);
      empty_wake = true;
    }
    if (pfds[2].revents & POLLIN)
      return ObserveCompletions(out, ibv_poll_cq(cq_, max, out));
  }
}

void RcEndpoint::Wake() {
  woken_.store(true, std::memory_order_release);
  if (wake_wfd_ >= 0) { char b = 1; ssize_t n = ::write(wake_wfd_, &b, 1); (void)n; }
}


namespace {
std::atomic<int> g_rebuild_override{-1};
}  // namespace

void SetDeviceRebuildForTest(int enabled) { g_rebuild_override = enabled; }

size_t RetiredDeviceCount() {
  std::lock_guard<std::mutex> lk(g_dev_mu);
  return g_retired_devs.size();
}

bool DeviceRebuildEnabled() {
  const int override_value = g_rebuild_override.load();
  if (override_value >= 0) return override_value != 0;
  static const bool enabled = [] {
    const bool on = envparse::EnvSwitch("DFKV_RDMA_DEVICE_REBUILD", false,
                                        envparse::OffWhen::kStartsWithZero);
    config_dump::RecordResolved("DFKV_RDMA_DEVICE_REBUILD", on ? "on" : "off");
    return on;
  }();
  return enabled;
}

uint64_t DeviceGeneration(const std::string& dev_name) {
  std::lock_guard<std::mutex> lk(g_dev_mu);
  const auto it = g_dev_generations.find(DeviceKey(dev_name.c_str()));
  return it == g_dev_generations.end() ? 0 : it->second;
}

bool RetireDevice(const std::string& dev_name, uint64_t generation) {
  const std::string key = DeviceKey(dev_name.c_str());
  std::lock_guard<std::mutex> lk(g_dev_mu);
  uint64_t& current = g_dev_generations[key];
  if (current != generation) return false;  // retired already
  ++current;
  const auto it = g_devs.find(key);
  if (it != g_devs.end() && it->second.generation == generation) {
    g_retired_devs.push_back(std::move(it->second));
    g_devs.erase(it);
  }
  return true;
}

std::vector<DeviceEvent> PollDeviceEvents() {
  std::vector<DeviceEvent> events;
  std::lock_guard<std::mutex> lk(g_dev_mu);
  for (auto& [key, device] : g_devs) {
    const auto injected =
        std::find(g_injected_fatal.begin(), g_injected_fatal.end(), key);
    if (injected != g_injected_fatal.end()) {
      g_injected_fatal.erase(injected);
      device.fatal = true;
      events.push_back(DeviceEvent{device.name, "device fatal error", true,
                                   device.generation});
    }
    ibv_async_event event{};
    // Non-blocking since the context was opened: EAGAIN ends the loop.
    while (ibv_get_async_event(device.ctx, &event) == 0) {
      const bool fatal = event.event_type == IBV_EVENT_DEVICE_FATAL;
      if (fatal) device.fatal = true;
      events.push_back(DeviceEvent{device.name,
                                   ibv_event_type_str(event.event_type), fatal,
                                   device.generation});
      ibv_ack_async_event(&event);
    }
  }
  return events;
}

void InjectDeviceFatalForTest(const std::string& dev_name) {
  std::lock_guard<std::mutex> lk(g_dev_mu);
  g_injected_fatal.push_back(DeviceKey(dev_name.c_str()));
}

void SetReleaseFaultsForTest(ReleaseFaultsForTest faults) {
  g_release_faults = std::move(faults);
}

uint64_t DeadReleaseFailures() {
  return g_dead_release_failures.load(std::memory_order_relaxed);
}

}  // namespace rdma
}  // namespace dfkv
