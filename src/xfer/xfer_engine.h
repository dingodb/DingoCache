/* Peer-to-peer KV transfer engine for prefill/decode disaggregation.
 *
 * The contract is the one SGLang's KVTransferEngine (and Mooncake's
 * TransferEngine) expose: a process registers memory, peers address each
 * other by a session id ("host:port"), and BatchWrite copies local ranges to
 * absolute addresses inside the peer's registered memory, blocking until
 * every byte has landed.
 *
 * Data paths, chosen per range:
 *  - same host, both ends device memory the peer can open by CUDA IPC:
 *    copy-engine copies over NVLink/PCIe peer-to-peer;
 *  - otherwise: one-sided RDMA WRITE (GPUDirect for device memory), sliced
 *    and striped over every rail pairing and several QPs per pairing.
 *
 * Concurrency: BatchWrite is thread-safe. Each call borrows a "lane" (a set
 * of QPs and their completion queues, or a CUDA stream) for its duration, so
 * concurrent calls never share a send queue or a completion queue and the
 * data path takes no lock. */
#ifndef DFKV_XFER_XFER_ENGINE_H_
#define DFKV_XFER_XFER_ENGINE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dfkv {
namespace xfer {

struct EngineOptions {
  // Address peers dial for the control connection (an IP or hostname).
  std::string hostname = "127.0.0.1";
  uint16_t port = 0;  // 0 = ephemeral
  // RDMA devices this process sends from and receives into (comma-separated
  // entries are split, whitespace trimmed). Empty disables the RDMA path:
  // same-host CUDA IPC only. Builds without DFKV_WITH_RDMA cannot create an
  // engine at all.
  std::vector<std::string> rails;
  size_t qps_per_rail = 2;
  // RDMA WRITEs are cut into slices of at most this many bytes so that one
  // large range spreads over every QP and rail.
  size_t slice_bytes = 256u << 10;  // clamped to the rails' max message size
  size_t max_lanes = 32;  // per peer session
  int timeout_ms = 30000;
  // Same-host transfers use CUDA IPC when both ends are device memory.
  bool enable_ipc = true;
  // Same-host ranges shorter than this go by RDMA when a rail is available:
  // a copy-engine copy costs a few microseconds whatever its size.
  size_t ipc_min_bytes = 128u << 10;
  // Streams one same-host BatchWrite spreads its copies over.
  size_t ipc_streams = 4;
  // Device memory registration: try ibv_reg_mr (nvidia_peermem) first and
  // fall back to a dma-buf MR; force_dmabuf skips the first attempt.
  bool force_dmabuf = false;
};

struct EngineStats {
  uint64_t batches = 0;
  uint64_t rdma_bytes = 0;
  uint64_t rdma_writes = 0;  // work requests posted
  uint64_t ipc_bytes = 0;
  uint64_t ipc_copies = 0;
  uint64_t failures = 0;
  uint64_t sessions = 0;
  uint64_t lanes = 0;
};

class Engine {
 public:
  // Opens the rails, starts the control listener and returns the engine;
  // nullptr with *err set on failure.
  static std::unique_ptr<Engine> Create(const EngineOptions& options,
                                        std::string* err);
  virtual ~Engine() = default;

  // "host:port" peers pass to BatchWrite/Probe to reach this engine.
  virtual const std::string& session_id() const = 0;

  // Registers [ptr, ptr+len) for local reads and peer writes. Registering
  // the same base again with the same length is a no-op. 0 on success.
  virtual int Register(uint64_t ptr, size_t len) = 0;
  virtual int Deregister(uint64_t ptr) = 0;

  // Copies src[i..i+len) to the peer's dst[i..i+len) for every i, blocking
  // until all bytes are at the peer. 0 on success; negative on failure, in
  // which case some bytes may have landed but none is still in flight.
  virtual int BatchWrite(const std::string& peer, const uint64_t* src,
                         const uint64_t* dst, const uint64_t* len,
                         size_t count) = 0;

  // 0 when the peer answers on its control connection.
  virtual int Probe(const std::string& peer) = 0;

  virtual EngineStats Stats() const = 0;
};

}  // namespace xfer
}  // namespace dfkv

#endif  // DFKV_XFER_XFER_ENGINE_H_
