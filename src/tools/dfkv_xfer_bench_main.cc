// dfkv_xfer_bench: peer transfer engine throughput, the counterpart of
// Mooncake's transfer_engine_bench.
//
//   target:    dfkv_xfer_bench --mode=target --gpu=4 --rails=mlx5_4 --info=/tmp/t.info
//   initiator: dfkv_xfer_bench --mode=initiator --gpu=0 --rails=mlx5_0 --info=/tmp/t.info
//                --block=65536 --batch=32 --threads=8 --duration=8
//
// The target allocates --buffer bytes (VRAM with --gpu >= 0, host memory with
// --gpu=-1), registers it and writes
// "<session_id> <base>" to --info. Each initiator thread writes batches of
// --batch blocks of --block bytes into its own slice of the target buffer.
// --verify makes the initiator compare the target's bytes (same-process only:
// --mode=loopback runs both ends in one process).
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "xfer/xfer_cuda.h"
#include "xfer/xfer_engine.h"

using namespace dfkv::xfer;

namespace {

std::map<std::string, std::string> ParseArgs(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i < argc; ++i) {
    std::string s(argv[i]);
    if (s.rfind("--", 0) != 0) continue;
    const size_t eq = s.find('=');
    if (eq == std::string::npos) a[s.substr(2)] = "1";
    else a[s.substr(2, eq - 2)] = s.substr(eq + 1);
  }
  return a;
}

std::string Get(const std::map<std::string, std::string>& a, const char* k, const char* d) {
  auto it = a.find(k);
  return it == a.end() ? d : it->second;
}

uint64_t GetU(const std::map<std::string, std::string>& a, const char* k, uint64_t d) {
  auto it = a.find(k);
  return it == a.end() ? d : std::strtoull(it->second.c_str(), nullptr, 0);
}

// Allocates `bytes` on `gpu` (VRAM) or on the host when gpu < 0.
uint64_t Alloc(int gpu, uint64_t bytes, uint8_t fill) {
  if (gpu < 0) {
    void* p = nullptr;
    if (posix_memalign(&p, 4096, bytes) != 0) return 0;
    std::memset(p, fill, bytes);
    return reinterpret_cast<uint64_t>(p);
  }
  const CudaApi* api = Cuda(/*load_if_absent=*/true);
  if (api == nullptr) {
    std::fprintf(stderr, "libcuda unavailable\n");
    return 0;
  }
  CudaApi::CUdevice dev = 0;
  CudaApi::CUcontext ctx = nullptr;
  if (api->cuDeviceGet(&dev, gpu) != 0 || api->cuDevicePrimaryCtxRetain(&ctx, dev) != 0 ||
      api->cuCtxSetCurrent(ctx) != 0) {
    std::fprintf(stderr, "cannot open GPU %d\n", gpu);
    return 0;
  }
  CudaApi::CUdeviceptr p = 0;
  if (api->cuMemAlloc(&p, bytes) != 0) {
    std::fprintf(stderr, "cuMemAlloc(%llu) failed\n", static_cast<unsigned long long>(bytes));
    return 0;
  }
  api->cuMemsetD8(p, fill, bytes);
  api->cuCtxSynchronize();
  return p;
}

std::unique_ptr<Engine> MakeEngine(const std::map<std::string, std::string>& a) {
  EngineOptions o;
  o.hostname = Get(a, "host", "127.0.0.1");
  const std::string rails = Get(a, "rails", "");
  if (!rails.empty()) o.rails.push_back(rails);
  o.qps_per_rail = GetU(a, "qps", o.qps_per_rail);
  o.slice_bytes = GetU(a, "slice", o.slice_bytes);
  o.max_lanes = GetU(a, "lanes", o.max_lanes);
  o.enable_ipc = GetU(a, "ipc", 1) != 0;
  o.ipc_streams = GetU(a, "ipc_streams", o.ipc_streams);
  o.force_dmabuf = GetU(a, "dmabuf", 0) != 0;
  o.ipc_min_bytes = GetU(a, "ipc_min", o.ipc_min_bytes);
  std::string err;
  auto e = Engine::Create(o, &err);
  if (!e) std::fprintf(stderr, "engine: %s\n", err.c_str());
  return e;
}

int RunInitiator(const std::map<std::string, std::string>& a, Engine* e,
                 const std::string& peer, uint64_t peer_base) {
  const int gpu = static_cast<int>(static_cast<int64_t>(GetU(a, "gpu", 0)));
  const uint64_t buffer = GetU(a, "buffer", 1ull << 30);
  const uint64_t block = GetU(a, "block", 65536);
  const uint64_t batch = GetU(a, "batch", 32);
  const uint64_t threads = GetU(a, "threads", 8);
  const double duration = static_cast<double>(GetU(a, "duration", 8));
  const uint64_t local = Alloc(gpu, buffer, 0x5a);
  if (local == 0 || e->Register(local, buffer) != 0) return 2;
  const uint64_t per_thread = buffer / threads;
  if (per_thread < block * batch) {
    std::fprintf(stderr, "buffer too small for threads*batch*block\n");
    return 2;
  }
  // Warm up: one batch per thread builds the session and lanes.
  std::atomic<uint64_t> bytes{0}, batches{0}, failures{0};
  std::atomic<bool> stop{false};
  auto worker = [&](uint64_t t, bool once) {
    std::vector<uint64_t> src(batch), dst(batch), len(batch, block);
    const uint64_t base = t * per_thread;
    const uint64_t slots = per_thread / block;
    uint64_t cursor = 0;
    do {
      for (uint64_t i = 0; i < batch; ++i) {
        // Non-contiguous blocks (stride 2) so coalescing cannot merge them,
        // matching the benchmark's intent of independent blocks.
        const uint64_t slot = (cursor * 2 + i * 2) % slots;
        src[i] = local + base + slot * block;
        dst[i] = peer_base + base + slot * block;
      }
      cursor += batch;
      if (e->BatchWrite(peer, src.data(), dst.data(), len.data(), batch) != 0) {
        failures.fetch_add(1);
        if (once) return;
      } else {
        bytes.fetch_add(batch * block);
        batches.fetch_add(1);
      }
    } while (!once && !stop.load(std::memory_order_relaxed));
  };
  {
    std::vector<std::thread> ws;
    for (uint64_t t = 0; t < threads; ++t) ws.emplace_back(worker, t, true);
    for (auto& w : ws) w.join();
  }
  if (failures.load() != 0) {
    std::fprintf(stderr, "warm-up failed\n");
    return 3;
  }
  bytes = 0;
  batches = 0;
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> ws;
  for (uint64_t t = 0; t < threads; ++t) ws.emplace_back(worker, t, false);
  std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int>(duration * 1000)));
  stop = true;
  for (auto& w : ws) w.join();
  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const EngineStats st = e->Stats();
  std::printf(
      "block=%llu batch=%llu threads=%llu duration=%.2f batches=%llu failures=%llu "
      "throughput %.2f GB/s (rdma_bytes=%llu ipc_bytes=%llu rdma_writes=%llu "
      "ipc_copies=%llu lanes=%llu)\n",
      static_cast<unsigned long long>(block), static_cast<unsigned long long>(batch),
      static_cast<unsigned long long>(threads), secs,
      static_cast<unsigned long long>(batches.load()),
      static_cast<unsigned long long>(failures.load()), bytes.load() / secs / 1e9,
      static_cast<unsigned long long>(st.rdma_bytes),
      static_cast<unsigned long long>(st.ipc_bytes),
      static_cast<unsigned long long>(st.rdma_writes),
      static_cast<unsigned long long>(st.ipc_copies),
      static_cast<unsigned long long>(st.lanes));
  return failures.load() == 0 ? 0 : 4;
}

// Both ends in this process; verifies the target's bytes afterwards.
int RunLoopback(const std::map<std::string, std::string>& a) {
  const int gpu = static_cast<int>(static_cast<int64_t>(GetU(a, "gpu", 0)));
  const int tgpu = static_cast<int>(static_cast<int64_t>(GetU(a, "target_gpu", gpu)));
  const uint64_t bytes = GetU(a, "buffer", 64ull << 20);
  auto target_args = a;
  if (a.count("target_rails")) target_args["rails"] = a.at("target_rails");
  auto t = MakeEngine(target_args);
  auto e = MakeEngine(a);
  if (!t || !e) return 2;
  const uint64_t dst = Alloc(tgpu, bytes, 0x00);
  const uint64_t src = Alloc(gpu, bytes, 0x00);
  if (dst == 0 || src == 0) return 2;
  // Pattern the source: byte i = (i * 7 + 3) & 0xff.
  std::vector<uint8_t> pattern(bytes);
  for (uint64_t i = 0; i < bytes; ++i) pattern[i] = static_cast<uint8_t>(i * 7 + 3);
  const CudaApi* api = (gpu >= 0 || tgpu >= 0) ? Cuda(true) : nullptr;
  if (gpu >= 0) api->cuMemcpyHtoD(src, pattern.data(), bytes);
  else std::memcpy(reinterpret_cast<void*>(src), pattern.data(), bytes);
  if (t->Register(dst, bytes) != 0 || e->Register(src, bytes) != 0) return 2;
  // Mixed sizes: many small odd-length ranges and a few large ones, reversed.
  std::vector<uint64_t> s, d, n;
  uint64_t off = 0;
  uint64_t k = 0;
  while (off < bytes) {
    uint64_t len = (k % 7 == 0) ? (1u << 20) + 13 : 4096 + (k * 977) % 60000;
    len = std::min(len, bytes - off);
    s.push_back(src + off);
    d.push_back(dst + off);
    n.push_back(len);
    off += len;
    ++k;
  }
  std::reverse(s.begin(), s.end());
  std::reverse(d.begin(), d.end());
  std::reverse(n.begin(), n.end());
  const int rc = e->BatchWrite(t->session_id(), s.data(), d.data(), n.data(), s.size());
  if (rc != 0) {
    std::fprintf(stderr, "BatchWrite failed\n");
    return 3;
  }
  std::vector<uint8_t> back(bytes);
  if (tgpu >= 0) api->cuMemcpyDtoH(back.data(), dst, bytes);
  else std::memcpy(back.data(), reinterpret_cast<void*>(dst), bytes);
  const bool same = back == pattern;
  const EngineStats st = e->Stats();
  std::printf("loopback ranges=%zu bytes=%llu verify=%s rdma_bytes=%llu ipc_bytes=%llu\n",
              s.size(), static_cast<unsigned long long>(bytes), same ? "OK" : "MISMATCH",
              static_cast<unsigned long long>(st.rdma_bytes),
              static_cast<unsigned long long>(st.ipc_bytes));
  return same ? 0 : 5;
}

}  // namespace

int main(int argc, char** argv) {
  const auto a = ParseArgs(argc, argv);
  const std::string mode = Get(a, "mode", "");
  if (mode == "loopback") return RunLoopback(a);
  auto e = MakeEngine(a);
  if (!e) return 2;
  const std::string info = Get(a, "info", "/tmp/dfkv_xfer_bench.info");
  if (mode == "target") {
    const int gpu = static_cast<int>(static_cast<int64_t>(GetU(a, "gpu", 0)));
    const uint64_t buffer = GetU(a, "buffer", 1ull << 30);
    const uint64_t base = Alloc(gpu, buffer, 0);
    if (base == 0 || e->Register(base, buffer) != 0) return 2;
    {
      std::ofstream f(info + ".tmp");
      f << e->session_id() << " " << base << "\n";
    }
    std::rename((info + ".tmp").c_str(), info.c_str());
    std::printf("target session %s base 0x%llx\n", e->session_id().c_str(),
                static_cast<unsigned long long>(base));
    std::fflush(stdout);
    for (;;) pause();
  }
  if (mode == "initiator") {
    std::ifstream f(info);
    std::string peer;
    uint64_t base = 0;
    if (!(f >> peer >> base)) {
      std::fprintf(stderr, "cannot read %s\n", info.c_str());
      return 2;
    }
    return RunInitiator(a, e.get(), peer, base);
  }
  std::fprintf(stderr, "usage: --mode=target|initiator|loopback (see source header)\n");
  return 1;
}
