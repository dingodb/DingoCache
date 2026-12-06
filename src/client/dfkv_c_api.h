/* Native v2-only C ABI for the DingoFS KV client. Namespaces and object keys
 * are explicit length-delimited binary identities; values are opaque bytes.
 * Every pointed-to key is copied before its call returns. */
#ifndef DFKV_DFKV_C_API_H_
#define DFKV_DFKV_C_API_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* dfkv_client_t;

#define DFKV_CLIENT_ABI_VERSION_V2 2u
#define DFKV_CLIENT_OPT_REGISTER_WITH_MDS (1u << 0)

// Versioned, size-delimited client construction contract. All pointed-to data
// is copied before dfkv_open_v2 returns. A zero/NULL optional field selects the
// documented default. Unknown flags, a short struct, or a non-v2 version fail
// closed and return NULL.
typedef struct dfkv_client_options_v2 {
  uint32_t struct_size;             // set to sizeof(dfkv_client_options_v2)
  uint32_t abi_version;             // DFKV_CLIENT_ABI_VERSION_V2
  const char* members;              // optional static "name=ip:port,..." list
  const void* key_namespace;        // required length-delimited binary identity
  uint64_t key_namespace_len;       // required; namespace may contain NUL bytes
  uint64_t batch_concurrency;       // 0 = automatic
  const char* mds_endpoints;        // optional comma-separated discovery seeds
  const char* mds_group;            // default "default"
  int32_t mds_poll_ms;              // <=0 => 3000
  uint32_t flags;                   // DFKV_CLIENT_OPT_*
  const char* client_id;            // required with REGISTER_WITH_MDS
  const char* client_info;          // optional registration metadata
  int32_t client_heartbeat_ms;      // <=0 => 10000
  uint32_t reserved0;               // must be zero
} dfkv_client_options_v2;

dfkv_client_t dfkv_open_v2(const dfkv_client_options_v2* options);

// PUT values must be non-empty. A zero byte count fails before routing.
int dfkv_put(dfkv_client_t c, const void* key, uint64_t key_len,
             const void* ptr, uint64_t n);  // 0=ok,-1=failure
int dfkv_get(dfkv_client_t c, const void* key, uint64_t key_len,
             void* ptr, uint64_t n);  // 1=hit,0=miss/failure
// Variable-size get: writes the stored payload (whatever length it was put with)
// into ptr (which has capacity `cap`) and reports the actual byte length via
// *out_len. Unlike dfkv_get, the caller does NOT need to know the exact stored
// size; a stored payload larger than cap is a miss. 1=hit, 0=miss/failure.
int dfkv_get_auto(dfkv_client_t c, const void* key, uint64_t key_len,
                  void* ptr, uint64_t cap, uint64_t* out_len);
int dfkv_exist(dfkv_client_t c, const void* key, uint64_t key_len);  // 1/0
// Drop a key from the cache (LMCache L2 eviction). Returns 1 if the owning node
// confirmed the op (block removed OR already absent), 0 on route/health/IO error.
int dfkv_remove(dfkv_client_t c, const void* key, uint64_t key_len);  // 1/0
// Register a large host memory region (e.g. the whole SGLang host KV pool) so
// put/get into any covered buffer uses a pre-registered RDMA MR. Call once at
// startup after allocation and before traffic. Copying transports succeed
// without work. Returns 0 only when the full range is ready, -1 otherwise.
int dfkv_register_memory(dfkv_client_t c, const void* base, uint64_t size);
// Payload segments one transport work request carries on this client (the
// negotiated HCA SGE limit, less one). Informational: batch_put_sg and
// batch_get_auto_sg take wider descriptor vectors and post them as several
// work requests under one object. Returns 0 on a null client.
uint32_t dfkv_max_sg_segs(dfkv_client_t c);

// Effective client-local logical object ceiling in bytes, not a negotiated
// server limit. Sum SG segment sizes for one object. Returns 0 for unsupported
// transports (including TCP), a null client, or an error.
uint64_t dfkv_max_block_bytes(dfkv_client_t c);

// Smallest logical object ceiling (--max-msg) the client's current servers
// advertise, probing each once. A value below dfkv_max_block_bytes means those
// servers refuse the larger objects this client would send. Returns 0 when no
// server advertises one (servers older than this field, none reachable, TCP),
// for a null client, or on error.
uint64_t dfkv_server_max_block_bytes(dfkv_client_t c);

// Actual client transport selected by dfkv_open_v2(), e.g. "rdma",
// "tcp(rdma-not-requested)", or "injected". Returns "" for null clients.
const char* dfkv_transport_mode(dfkv_client_t c);

// Batched, concurrently fanned out. Keys are binary spans
// (keys[i], key_lens[i]); zero-length/null/overflow keys fail their slot.
// PUT slots with a zero-length value also fail without affecting valid siblings.
// out_* arrays (len n) receive per-item results. Return 0 on call success.
int dfkv_batch_put(dfkv_client_t c, const void* const* keys,
                   const uint64_t* key_lens, const void** ptrs,
                   const uint64_t* sizes, int n, int* out_ok);
int dfkv_batch_get(dfkv_client_t c, const void* const* keys,
                   const uint64_t* key_lens, void** ptrs,
                   const uint64_t* sizes, int n, int* out_hit);
int dfkv_batch_get_auto(dfkv_client_t c, const void* const* keys,
                        const uint64_t* key_lens, void** ptrs,
                        const uint64_t* caps, int n, int* out_hit,
                        uint64_t* out_len);
int dfkv_batch_exist(dfkv_client_t c, const void* const* keys,
                     const uint64_t* key_lens, int n, int* out_exist);
int dfkv_batch_remove(dfkv_client_t c, const void* const* keys,
                      const uint64_t* key_lens, int n, int* out_ok);

// ---- Per-key outcomes ----
// The *_st forms of the batch calls take the same arguments as their plain
// forms plus out_status (len n, required when n > 0), which receives one
// DFKV_ST_* code per key; every other output and the return value are those
// of the plain form. A key is a hit / stored iff its code is DFKV_ST_OK.
// Codes 1..7 are what the owning node or the transport answered; 8..11 are
// decided by the client before or after the request. For a read, NOT_FOUND,
// LENGTH_MISMATCH and INVALID mean the key cannot be loaded (recompute it);
// PEER_COOLING, IO_ERROR, NO_ROUTE, RESOURCE_EXHAUSTED and
// NO_COMPATIBLE_RAIL mean it could not be asked (it may be there). For a
// put, CACHE_FULL and QUOTA_EXCEEDED mean the node refused it for room.
enum {
  DFKV_ST_OK = 0,
  DFKV_ST_NOT_FOUND = 1,
  DFKV_ST_CACHE_FULL = 2,
  DFKV_ST_QUOTA_EXCEEDED = 3,
  DFKV_ST_IO_ERROR = 4,            // transport or node I/O error, timeout
  DFKV_ST_INVALID = 5,             // refused by the node or transport
  DFKV_ST_RESOURCE_EXHAUSTED = 6,  // this process's transport budget
  DFKV_ST_NO_COMPATIBLE_RAIL = 7,  // no healthy rail shared with the node
  DFKV_ST_LENGTH_MISMATCH = 8,     // stored with another length: shorter
                                   // than an exact read asks, or larger than
                                   // the destination
  DFKV_ST_PEER_COOLING = 9,        // node in cooldown after failures; not sent
  DFKV_ST_NO_ROUTE = 10,           // no owner: empty ring, or no address
  DFKV_ST_BAD_ARGUMENT = 11        // invalid key, buffer or size; not sent
};
int dfkv_batch_put_st(dfkv_client_t c, const void* const* keys,
                      const uint64_t* key_lens, const void** ptrs,
                      const uint64_t* sizes, int n, int* out_ok,
                      uint8_t* out_status);
int dfkv_batch_get_st(dfkv_client_t c, const void* const* keys,
                      const uint64_t* key_lens, void** ptrs,
                      const uint64_t* sizes, int n, int* out_hit,
                      uint8_t* out_status);
int dfkv_batch_get_auto_st(dfkv_client_t c, const void* const* keys,
                           const uint64_t* key_lens, void** ptrs,
                           const uint64_t* caps, int n, int* out_hit,
                           uint64_t* out_len, uint8_t* out_status);
int dfkv_batch_put_sg_st(dfkv_client_t c, const void* const* keys,
                         const uint64_t* key_lens, const void*** ptrs,
                         const uint64_t** sizes, const int* num_bufs, int n,
                         int* out_ok, uint8_t* out_status);
int dfkv_batch_get_auto_sg_st(dfkv_client_t c, const void* const* keys,
                              const uint64_t* key_lens, void*** dsts,
                              const uint64_t** caps, const int* num_dsts,
                              int n, int* out_hit, uint64_t* out_len,
                              uint8_t* out_status);

// ---- Retention: per-object minimum lifetime (kRetain) ----
// SET protects committed objects for ttl_s (clamped by the server cap) from
// capacity eviction; REFRESH renews with each object's stored TTL and doubles
// as an existence check (on nodes without retention it falls back to Exist).
#define DFKV_RETAIN_SET 0
#define DFKV_RETAIN_REFRESH 1
#define DFKV_RETAIN_F_NO_DEBOUNCE 1
typedef struct dfkv_retain_options {
  uint32_t struct_size;     // = sizeof(dfkv_retain_options)
  uint32_t ttl_s;           // SET: requested TTL. REFRESH: debounce hint
                            // (0 = always send; the server ignores it)
  uint8_t mode;             // DFKV_RETAIN_SET | DFKV_RETAIN_REFRESH
  uint8_t flags;            // DFKV_RETAIN_F_NO_DEBOUNCE
  uint16_t reserved0;       // must be 0
  uint32_t min_refresh_ms;  // debounce floor; 0 = ttl_s/10
} dfkv_retain_options;
// Per-key result codes. A key is a hit iff its code is 1,2,3,4,5,6 or 8.
enum {
  DFKV_RET_MISS = 0, DFKV_RET_HIT_UNPROTECTED = 1, DFKV_RET_PROTECTED_NEW = 2,
  DFKV_RET_REFRESHED = 3, DFKV_RET_UPGRADED = 4, DFKV_RET_UNCHANGED = 5,
  DFKV_RET_DENIED = 6, DFKV_RET_UNSUPPORTED = 7,
  DFKV_RET_SKIPPED_DEBOUNCE = 8, DFKV_RET_ERROR = 9
};
// Fans out per owning node. out_result[i] is always written. Returns 0 when
// the call was well formed (per-key codes may still be MISS/DENIED/ERROR).
int dfkv_batch_retain(dfkv_client_t c, const void* const* keys,
                      const uint64_t* key_lens, int n,
                      const dfkv_retain_options* opt, uint8_t* out_result);
// Ring-wide view: *supported 1 = every member supports kRetain, 0 = some
// member does not, -1 = unknown; *max_ttl_s = smallest server cap (0 unless
// supported). Probes members never heard from.
int dfkv_retain_limits(dfkv_client_t c, int* supported, uint32_t* max_ttl_s);
// Local precheck (no RPC): *ok = 1 iff every owner of the keys supports
// retention and last reported headroom >= min_headroom_pct (0 = use
// DFKV_RETAIN_PRECHECK_MIN_HEADROOM_PCT, default 5). Unheard nodes pass.
int dfkv_retain_precheck(dfkv_client_t c, const void* const* keys,
                         const uint64_t* key_lens, int n,
                         uint8_t min_headroom_pct, int* ok);

// Scatter-gather batch put: each of the n keys gathers num_bufs[i] non-contiguous
// source buffers (ptrs[i][0..num_bufs[i]-1], sizes[i][...]) into one stored blob
// (the in-order concatenation; segment boundaries are client-side only). Coalesces
// many tiny KV chunks into one key. A vector wider than dfkv_max_sg_segs(c) is
// posted as several bounded work requests under one object completion. A key
// whose total byte length is zero, or whose total overflows size_t, reports
// out_ok[i]=0 without affecting valid siblings. Return 0 on call success.
int dfkv_batch_put_sg(dfkv_client_t c, const void* const* keys,
                      const uint64_t* key_lens, const void*** ptrs,
                      const uint64_t** sizes, const int* num_bufs, int n,
                      int* out_ok);
// Scatter-gather variable-size batch get: each key's stored blob is scattered
// across num_dsts[i] destination buffers (dsts[i][...], caps[i][...]) in order
// (segment sizes define the split). Accepts any stored size <= sum(caps[i]).
// out_hit[i]=1/0; out_len[i] receives the true stored payload byte length (0 on
// miss). A vector wider than dfkv_max_sg_segs(c) is read in several bounded
// work requests; a key whose capacity sum overflows size_t is a miss. Return 0
// on success.
int dfkv_batch_get_auto_sg(dfkv_client_t c, const void* const* keys,
                           const uint64_t* key_lens, void*** dsts,
                           const uint64_t** caps, const int* num_dsts, int n,
                           int* out_hit, uint64_t* out_len);

// ---- Segment-affine placement (additive, opt-in) ----
// Anchored forms take (route_keys[i], route_key_lens[i]) immediately after the
// actual key vectors. A NULL route_keys selects the legacy actual-key routing
// and ignores route_key_lens; a zero per-item route length falls back to that
// item's actual key. A non-NULL route_keys requires route_key_lens; malformed
// pointers/lengths fail only their item (DFKV_ST_BAD_ARGUMENT in *_st forms).
// Anchor bytes affect placement only. Actual keys remain the wire identity,
// dedup identity, read-back/remove-memory identity, reroute cleanup identity,
// and the object removed from every selected node. Distinct actual keys are
// never collapsed merely because their anchors match. The anchored calls have
// the same outputs and return conventions as their unanchored counterparts.
int dfkv_batch_put_anchored(dfkv_client_t c, const void* const* keys,
                            const uint64_t* key_lens,
                            const void* const* route_keys,
                            const uint64_t* route_key_lens, const void** ptrs,
                            const uint64_t* sizes, int n, int* out_ok);
int dfkv_batch_put_st_anchored(dfkv_client_t c, const void* const* keys,
                               const uint64_t* key_lens,
                               const void* const* route_keys,
                               const uint64_t* route_key_lens, const void** ptrs,
                               const uint64_t* sizes, int n, int* out_ok,
                               uint8_t* out_status);
int dfkv_batch_get_anchored(dfkv_client_t c, const void* const* keys,
                            const uint64_t* key_lens,
                            const void* const* route_keys,
                            const uint64_t* route_key_lens, void** ptrs,
                            const uint64_t* sizes, int n, int* out_hit);
int dfkv_batch_get_st_anchored(dfkv_client_t c, const void* const* keys,
                               const uint64_t* key_lens,
                               const void* const* route_keys,
                               const uint64_t* route_key_lens, void** ptrs,
                               const uint64_t* sizes, int n, int* out_hit,
                               uint8_t* out_status);
int dfkv_batch_get_auto_anchored(dfkv_client_t c, const void* const* keys,
                                 const uint64_t* key_lens,
                                 const void* const* route_keys,
                                 const uint64_t* route_key_lens, void** ptrs,
                                 const uint64_t* caps, int n, int* out_hit,
                                 uint64_t* out_len);
int dfkv_batch_get_auto_st_anchored(
    dfkv_client_t c, const void* const* keys, const uint64_t* key_lens,
    const void* const* route_keys, const uint64_t* route_key_lens, void** ptrs,
    const uint64_t* caps, int n, int* out_hit, uint64_t* out_len,
    uint8_t* out_status);
int dfkv_batch_exist_anchored(dfkv_client_t c, const void* const* keys,
                              const uint64_t* key_lens,
                              const void* const* route_keys,
                              const uint64_t* route_key_lens, int n,
                              int* out_exist);
int dfkv_batch_remove_anchored(dfkv_client_t c, const void* const* keys,
                               const uint64_t* key_lens,
                               const void* const* route_keys,
                               const uint64_t* route_key_lens, int n,
                               int* out_ok);
int dfkv_batch_put_sg_anchored(dfkv_client_t c, const void* const* keys,
                               const uint64_t* key_lens,
                               const void* const* route_keys,
                               const uint64_t* route_key_lens,
                               const void*** ptrs, const uint64_t** sizes,
                               const int* num_bufs, int n, int* out_ok);
int dfkv_batch_put_sg_st_anchored(
    dfkv_client_t c, const void* const* keys, const uint64_t* key_lens,
    const void* const* route_keys, const uint64_t* route_key_lens,
    const void*** ptrs, const uint64_t** sizes, const int* num_bufs, int n,
    int* out_ok, uint8_t* out_status);
int dfkv_batch_get_auto_sg_anchored(
    dfkv_client_t c, const void* const* keys, const uint64_t* key_lens,
    const void* const* route_keys, const uint64_t* route_key_lens, void*** dsts,
    const uint64_t** caps, const int* num_dsts, int n, int* out_hit,
    uint64_t* out_len);
int dfkv_batch_get_auto_sg_st_anchored(
    dfkv_client_t c, const void* const* keys, const uint64_t* key_lens,
    const void* const* route_keys, const uint64_t* route_key_lens, void*** dsts,
    const uint64_t** caps, const int* num_dsts, int n, int* out_hit,
    uint64_t* out_len, uint8_t* out_status);
int dfkv_batch_retain_anchored(dfkv_client_t c, const void* const* keys,
                               const uint64_t* key_lens,
                               const void* const* route_keys,
                               const uint64_t* route_key_lens, int n,
                               const dfkv_retain_options* opt,
                               uint8_t* out_result);
int dfkv_retain_precheck_anchored(
    dfkv_client_t c, const void* const* keys, const uint64_t* key_lens,
    const void* const* route_keys, const uint64_t* route_key_lens, int n,
    uint8_t min_headroom_pct, int* ok);

// Client-side Prometheus metrics snapshot. Every public scalar/batch call is
// counted exactly once with its submitted key count, including early failures
// and rendezvous-served hits. Writes up to `cap` bytes (NUL-terminated when it
// fits) and returns the full text length excluding NUL. Returns 0 on failure.
uint64_t dfkv_stats_snapshot(dfkv_client_t c, char* buf, uint64_t cap);

// dfkv native library version (compile-time DFKV_VERSION, e.g. "1.6.3" or "dev").
// Process-global (no client handle); never NULL; the returned string is static
// and valid for the process lifetime. Connectors report it as the
// dfkv_native_version metric label so the version of the linked libdfkv.so is
// visible per connector instance (alongside daemons' dfkv_build_info gauge).
const char* dfkv_version(void);

void dfkv_close(dfkv_client_t c);

#ifdef __cplusplus
}
#endif

#endif  // DFKV_DFKV_C_API_H_
