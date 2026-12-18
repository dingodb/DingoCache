/* Minimal CUDA driver entry points for the peer transfer engine's same-host
 * path. libcuda is resolved with dlopen at first use: dfkv never links CUDA,
 * and a process that has not loaded the driver gets "unavailable" instead of
 * a driver initialisation it did not ask for. */
#ifndef DFKV_XFER_XFER_CUDA_H_
#define DFKV_XFER_XFER_CUDA_H_

#include <cstddef>
#include <cstdint>

namespace dfkv {
namespace xfer {

constexpr size_t kCudaIpcHandleBytes = 64;

struct CudaApi {
  using CUresult = int;
  using CUdevice = int;
  using CUcontext = void*;
  using CUstream = void*;
  using CUevent = void*;
  using CUdeviceptr = unsigned long long;
  struct IpcHandle { char reserved[kCudaIpcHandleBytes]; };

  CUresult (*cuInit)(unsigned) = nullptr;
  CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
  CUresult (*cuDeviceGetUuid)(void* uuid16, CUdevice) = nullptr;
  CUresult (*cuDeviceGetCount)(int*) = nullptr;
  CUresult (*cuDeviceCanAccessPeer)(int*, CUdevice, CUdevice) = nullptr;
  CUresult (*cuPointerGetAttribute)(void*, int, CUdeviceptr) = nullptr;
  CUresult (*cuIpcGetMemHandle)(IpcHandle*, CUdeviceptr) = nullptr;
  CUresult (*cuIpcOpenMemHandle)(CUdeviceptr*, IpcHandle, unsigned) = nullptr;
  CUresult (*cuIpcCloseMemHandle)(CUdeviceptr) = nullptr;
  CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
  CUresult (*cuDevicePrimaryCtxRelease)(CUdevice) = nullptr;
  CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
  CUresult (*cuCtxGetCurrent)(CUcontext*) = nullptr;
  CUresult (*cuStreamCreate)(CUstream*, unsigned) = nullptr;
  CUresult (*cuStreamDestroy)(CUstream) = nullptr;
  CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
  CUresult (*cuStreamQuery)(CUstream) = nullptr;
  CUresult (*cuMemcpyAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
  // Optional (CUDA 12.8+): one call submits many copies. Resolved through
  // cuGetProcAddress because its signature changed in CUDA 13; see the .cc.
  void* cuMemcpyBatchAsync = nullptr;
  int batch_abi = 0;  // 0 = unavailable, 12 = with failIdx, 13 = without
  CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
  CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
  CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, size_t) = nullptr;
  CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t) = nullptr;
  CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
  CUresult (*cuCtxSynchronize)() = nullptr;
  // Optional (CUDA 11.7+): exports device memory as a dma-buf fd, for
  // ibv_reg_dmabuf_mr when nvidia_peermem is not loaded.
  CUresult (*cuMemGetHandleForAddressRange)(void*, CUdeviceptr, size_t, int,
                                            unsigned long long) = nullptr;
};

// The process's driver table, or nullptr when libcuda is not usable. With
// load_if_absent=false only an already-loaded libcuda is used (the engine
// inside an inference process); tools that own their CUDA use pass true.
const CudaApi* Cuda(bool load_if_absent = false);

// Memory attributes of [ptr, ...) as the driver reports them.
struct CudaPointerInfo {
  bool is_device = false;     // device (VRAM) memory
  int device = -1;            // ordinal in this process
  uint64_t alloc_base = 0;    // start of the allocation that holds ptr
  uint64_t alloc_size = 0;
  bool ipc_capable = false;   // cuIpcGetMemHandle can export it
  uint8_t uuid[16] = {0};     // device UUID, comparable across processes
};
bool QueryCudaPointer(uint64_t ptr, CudaPointerInfo* out);

// A dma-buf fd covering [alloc_base, alloc_base + alloc_size) of device
// memory, or -1. The caller closes it.
int CudaExportDmabuf(uint64_t alloc_base, uint64_t alloc_size);

// Host mapping of device memory reported by an already-loaded CUDA runtime
// (cudaPointerGetAttributes().hostPointer), or 0. Kunlun P800 peer memory can
// only be registered through this mapping, with iova = the device address.
uint64_t RuntimeHostMapping(uint64_t ptr);

// Copies `count` (dst, src, len) triples on `stream`. Uses one batched
// submission when the driver offers it, otherwise one cuMemcpyAsync each.
// Returns the first CUDA error, or 0.
int CudaCopyBatch(const CudaApi& api, CudaApi::CUstream stream,
                  const uint64_t* dst, const uint64_t* src, const size_t* len,
                  size_t count);

}  // namespace xfer
}  // namespace dfkv

#endif  // DFKV_XFER_XFER_CUDA_H_
