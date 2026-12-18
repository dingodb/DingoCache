#include "xfer/xfer_cuda.h"

#include <dlfcn.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <mutex>

namespace dfkv {
namespace xfer {
namespace {

// Driver enum values (cuda.h); stable across CUDA 11-13.
constexpr int kAttrMemoryType = 2;
constexpr int kAttrDeviceOrdinal = 9;
constexpr int kAttrIsLegacyIpcCapable = 10;
constexpr int kAttrRangeStartAddr = 11;
constexpr int kAttrRangeSize = 12;
constexpr unsigned kMemoryTypeDevice = 2;

void* Sym(void* h, const char* v2, const char* legacy) {
  if (v2 != nullptr) {
    if (void* p = ::dlsym(h, v2)) return p;
  }
  return ::dlsym(h, legacy);
}

template <typename F>
void Bind(F* slot, void* p) {
  *slot = reinterpret_cast<F>(p);
}

CudaApi* LoadCuda(bool load_if_absent) {
  void* h = ::dlopen("libcuda.so.1", RTLD_NOLOAD | RTLD_NOW);
  if (h == nullptr && load_if_absent) h = ::dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
  if (h == nullptr) return nullptr;
  auto* api = new CudaApi();
  Bind(&api->cuInit, ::dlsym(h, "cuInit"));
  Bind(&api->cuDeviceGet, ::dlsym(h, "cuDeviceGet"));
  Bind(&api->cuDeviceGetUuid, Sym(h, "cuDeviceGetUuid_v2", "cuDeviceGetUuid"));
  Bind(&api->cuDeviceGetCount, ::dlsym(h, "cuDeviceGetCount"));
  Bind(&api->cuDeviceCanAccessPeer, ::dlsym(h, "cuDeviceCanAccessPeer"));
  Bind(&api->cuPointerGetAttribute, ::dlsym(h, "cuPointerGetAttribute"));
  Bind(&api->cuIpcGetMemHandle, ::dlsym(h, "cuIpcGetMemHandle"));
  Bind(&api->cuIpcOpenMemHandle, Sym(h, "cuIpcOpenMemHandle_v2", "cuIpcOpenMemHandle"));
  Bind(&api->cuIpcCloseMemHandle, ::dlsym(h, "cuIpcCloseMemHandle"));
  Bind(&api->cuDevicePrimaryCtxRetain, ::dlsym(h, "cuDevicePrimaryCtxRetain"));
  Bind(&api->cuDevicePrimaryCtxRelease,
       Sym(h, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease"));
  Bind(&api->cuCtxSetCurrent, ::dlsym(h, "cuCtxSetCurrent"));
  Bind(&api->cuCtxGetCurrent, ::dlsym(h, "cuCtxGetCurrent"));
  Bind(&api->cuStreamCreate, ::dlsym(h, "cuStreamCreate"));
  Bind(&api->cuStreamDestroy, Sym(h, "cuStreamDestroy_v2", "cuStreamDestroy"));
  Bind(&api->cuStreamSynchronize, ::dlsym(h, "cuStreamSynchronize"));
  Bind(&api->cuStreamQuery, ::dlsym(h, "cuStreamQuery"));
  Bind(&api->cuMemcpyAsync, ::dlsym(h, "cuMemcpyAsync"));
  if (void* p = ::dlsym(h, "cuMemcpyBatchAsync_v2")) {
    api->cuMemcpyBatchAsync = p;
    api->batch_abi = 13;
  } else if (void* q = ::dlsym(h, "cuMemcpyBatchAsync")) {
    api->cuMemcpyBatchAsync = q;
    api->batch_abi = 12;
  }
  Bind(&api->cuMemAlloc, Sym(h, "cuMemAlloc_v2", "cuMemAlloc"));
  Bind(&api->cuMemFree, Sym(h, "cuMemFree_v2", "cuMemFree"));
  Bind(&api->cuMemsetD8, Sym(h, "cuMemsetD8_v2", "cuMemsetD8"));
  Bind(&api->cuMemcpyHtoD, Sym(h, "cuMemcpyHtoD_v2", "cuMemcpyHtoD"));
  Bind(&api->cuMemcpyDtoH, Sym(h, "cuMemcpyDtoH_v2", "cuMemcpyDtoH"));
  Bind(&api->cuCtxSynchronize, ::dlsym(h, "cuCtxSynchronize"));
  Bind(&api->cuMemGetHandleForAddressRange, ::dlsym(h, "cuMemGetHandleForAddressRange"));
  const bool complete =
      api->cuInit && api->cuDeviceGet && api->cuPointerGetAttribute &&
      api->cuIpcGetMemHandle && api->cuIpcOpenMemHandle &&
      api->cuIpcCloseMemHandle && api->cuDevicePrimaryCtxRetain &&
      api->cuCtxSetCurrent && api->cuCtxGetCurrent && api->cuStreamCreate &&
      api->cuStreamDestroy && api->cuStreamSynchronize && api->cuMemcpyAsync &&
      api->cuDeviceGetUuid && api->cuDeviceCanAccessPeer;
  if (!complete || api->cuInit(0) != 0) {
    delete api;
    return nullptr;
  }
  return api;
}

// CUmemcpyAttributes (cuda.h, 12.8+).
struct MemcpyAttributes {
  int src_access_order;  // CU_MEMCPY_SRC_ACCESS_ORDER_STREAM = 1
  int src_loc_type;      // CUmemLocation{type, id}
  int src_loc_id;
  int dst_loc_type;
  int dst_loc_id;
  unsigned flags;
};

}  // namespace

const CudaApi* Cuda(bool load_if_absent) {
  // A failed NOLOAD probe is retried: the host may load CUDA later.
  static std::mutex mu;
  static CudaApi* api = nullptr;
  std::lock_guard<std::mutex> lock(mu);
  if (api == nullptr) api = LoadCuda(load_if_absent);
  return api;
}

bool QueryCudaPointer(uint64_t ptr, CudaPointerInfo* out) {
  *out = CudaPointerInfo{};
  const CudaApi* api = Cuda();
  if (api == nullptr) return false;
  unsigned type = 0;
  if (api->cuPointerGetAttribute(&type, kAttrMemoryType, ptr) != 0) return false;
  if (type != kMemoryTypeDevice) return true;  // host memory: not device
  int ordinal = -1;
  unsigned long long base = 0;
  size_t size = 0;
  int ipc = 0;
  if (api->cuPointerGetAttribute(&ordinal, kAttrDeviceOrdinal, ptr) != 0 ||
      api->cuPointerGetAttribute(&base, kAttrRangeStartAddr, ptr) != 0 ||
      api->cuPointerGetAttribute(&size, kAttrRangeSize, ptr) != 0) {
    return false;
  }
  if (api->cuPointerGetAttribute(&ipc, kAttrIsLegacyIpcCapable, ptr) != 0) ipc = 0;
  CudaApi::CUdevice dev = 0;
  if (api->cuDeviceGet(&dev, ordinal) != 0 ||
      api->cuDeviceGetUuid(out->uuid, dev) != 0) {
    return false;
  }
  out->is_device = true;
  out->device = ordinal;
  out->alloc_base = base;
  out->alloc_size = size;
  out->ipc_capable = ipc != 0;
  return true;
}

uint64_t RuntimeHostMapping(uint64_t ptr) {
  // cudaPointerAttributes since CUDA 11: type, device, devicePointer, hostPointer.
  struct Attributes {
    int type;
    int device;
    void* device_pointer;
    void* host_pointer;
  };
  using GetAttributes = int (*)(Attributes*, const void*);
  static const GetAttributes get = []() -> GetAttributes {
    for (const char* name :
         {"libcudart.so.11.0", "libcudart.so.12", "libcudart.so.13", "libcudart.so"}) {
      void* h = dlopen(name, RTLD_LAZY | RTLD_NOLOAD);
      if (h == nullptr) continue;
      if (void* f = dlsym(h, "cudaPointerGetAttributes")) return reinterpret_cast<GetAttributes>(f);
    }
    return nullptr;
  }();
  if (get == nullptr) return 0;
  Attributes a{};
  constexpr int kDeviceMemory = 2;
  if (get(&a, reinterpret_cast<const void*>(ptr)) != 0 || a.type != kDeviceMemory) return 0;
  return reinterpret_cast<uint64_t>(a.host_pointer);
}

int CudaExportDmabuf(uint64_t alloc_base, uint64_t alloc_size) {
  const CudaApi* api = Cuda();
  if (api == nullptr || api->cuMemGetHandleForAddressRange == nullptr) return -1;
  int fd = -1;
  // CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD = 1
  if (api->cuMemGetHandleForAddressRange(&fd, alloc_base, alloc_size, 1, 0) != 0) return -1;
  return fd;
}

int CudaCopyBatch(const CudaApi& api, CudaApi::CUstream stream,
                  const uint64_t* dst, const uint64_t* src, const size_t* len,
                  size_t count) {
  if (count == 0) return 0;
  // DFKV_XFER_IPC_BATCH=0 forces one cuMemcpyAsync per range (diagnostics).
  static std::atomic<bool> batch_broken{[] {
    const char* v = std::getenv("DFKV_XFER_IPC_BATCH");
    return v != nullptr && std::strcmp(v, "0") == 0;
  }()};
  if (count > 1 && api.batch_abi != 0 && !batch_broken.load(std::memory_order_relaxed)) {
    MemcpyAttributes attr{};
    attr.src_access_order = 1;
    size_t attr_idx = 0;
    auto* d = const_cast<unsigned long long*>(
        reinterpret_cast<const unsigned long long*>(dst));
    auto* s = const_cast<unsigned long long*>(
        reinterpret_cast<const unsigned long long*>(src));
    auto* n = const_cast<size_t*>(len);
    int rc;
    if (api.batch_abi == 13) {
      using Fn = int (*)(unsigned long long*, unsigned long long*, size_t*,
                         size_t, MemcpyAttributes*, size_t*, size_t, void*);
      rc = reinterpret_cast<Fn>(api.cuMemcpyBatchAsync)(d, s, n, count, &attr,
                                                        &attr_idx, 1, stream);
    } else {
      using Fn = int (*)(unsigned long long*, unsigned long long*, size_t*,
                         size_t, MemcpyAttributes*, size_t*, size_t, size_t*,
                         void*);
      size_t fail_idx = 0;
      rc = reinterpret_cast<Fn>(api.cuMemcpyBatchAsync)(
          d, s, n, count, &attr, &attr_idx, 1, &fail_idx, stream);
    }
    if (rc == 0) return 0;
    // A driver that rejects the batch call itself (CUDA_ERROR_INVALID_VALUE,
    // NOT_FOUND, NOT_SUPPORTED) gets single copies from now on; copies it did
    // submit are repeated, which rewrites the same bytes. Any other error is
    // a real copy failure and is returned as is.
    if (rc != 1 && rc != 500 && rc != 801) return rc;
    batch_broken.store(true, std::memory_order_relaxed);
  }
  for (size_t i = 0; i < count; ++i) {
    const int rc = api.cuMemcpyAsync(dst[i], src[i], len[i], stream);
    if (rc != 0) return rc;
  }
  return 0;
}

}  // namespace xfer
}  // namespace dfkv
