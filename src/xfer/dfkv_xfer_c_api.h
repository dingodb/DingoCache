/* C ABI of the peer transfer engine (prefill/decode KV transfer), exported
 * from libdfkv.so for the Python SGLang integration (dfkv_pd). All calls are
 * thread-safe; batch writes block until the bytes are at the peer. */
#ifndef DFKV_XFER_DFKV_XFER_C_API_H_
#define DFKV_XFER_DFKV_XFER_C_API_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* dfkv_xfer_t;

/* hostname: address peers dial (IP or name). rails: comma-separated RDMA
 * device names, "" for same-host CUDA IPC only. options: comma-separated
 * key=value overrides (port, qps_per_rail, slice_bytes, max_lanes,
 * timeout_ms, enable_ipc, ipc_min_bytes, ipc_streams, force_dmabuf); NULL or
 * "" for defaults. Returns NULL on failure with the reason in err. */
dfkv_xfer_t dfkv_xfer_create(const char* hostname, const char* rails,
                             const char* options, char* err, size_t err_len);
void dfkv_xfer_destroy(dfkv_xfer_t e);

/* Copies "host:port" into out (NUL-terminated); returns its length or -1. */
int dfkv_xfer_session_id(dfkv_xfer_t e, char* out, size_t out_len);

int dfkv_xfer_register(dfkv_xfer_t e, uint64_t ptr, uint64_t len);
int dfkv_xfer_deregister(dfkv_xfer_t e, uint64_t ptr);

/* 0 when every src[i]..+len[i] is at the peer's dst[i]; negative otherwise
 * (some bytes may have landed, none is still in flight). */
int dfkv_xfer_batch_write(dfkv_xfer_t e, const char* peer, const uint64_t* src,
                          const uint64_t* dst, const uint64_t* len,
                          uint64_t count);

int dfkv_xfer_probe(dfkv_xfer_t e, const char* peer);

/* Fills up to n counters in this order: batches, rdma_bytes, rdma_writes,
 * ipc_bytes, ipc_copies, failures, sessions, lanes. Returns the count. */
int dfkv_xfer_stats(dfkv_xfer_t e, uint64_t* out, size_t n);

#ifdef __cplusplus
}
#endif

#endif  // DFKV_XFER_DFKV_XFER_C_API_H_
