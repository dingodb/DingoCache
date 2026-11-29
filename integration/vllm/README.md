# dfkv connector for vLLM

A direct vLLM `KVConnectorBase_V1` connector (`DfkvStoreConnector`) that stores
and loads KV cache to/from a **dfkv** cluster over GPUDirect RDMA, bypassing
LMCache. It is the dfkv analogue of vLLM's `MooncakeStoreConnector`: both
producer and consumer read/write KV to a shared pool, enabling prefix-cache
reuse across requests and instances.

The connector is pure Python (ctypes over `libdfkv.so`); there is no native
build. It talks to dfkv on **raw GPU device pointers** — the paged KV cache is
registered once via `dfkv_register_memory` (an `ibv_reg_mr` that, under
nvidia-peermem, yields a GPUDirect MR). Only return code `0` is accepted;
registration failure aborts startup rather than issuing I/O with an unregistered
pointer. Transfers then run directly between RDMA and GPU memory with no host
bounce. Each logical chunk is one dfkv object whose complete ordered GPU
segment vector is passed to the **scatter-gather** batch API. When the vector
exceeds one HCA WR's SGE limit, libdfkv posts ordered bounded WR windows under
that single object operation; it does not split the chunk into physical keys.

> **Full deployment walkthrough + recommended settings: [`docs/CONNECTORS.md`](../../docs/CONNECTORS.md) §3.**
> This README is the quick reference.

## Enable

```
--kv-transfer-config '{
  "kv_connector": "DfkvStoreConnector",
  "kv_connector_module_path": "dfkv_vllm.connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "members": "c1=<server-ip>:<rdma-port>",
    "lib": "/path/to/libdfkv.so",
    "rail_affinity": true,
    "rail_affinity_fallbacks": 1
  }
}'
```

Every data method of `DfkvStoreConnector` receives raw GPU device pointers, so
it is meant for GPUDirect RDMA: set `DFKV_RDMA=1` in every engine process. With
the default `require_rdma=true`, construction rejects and closes any native
handle whose reported transport is not `rdma`. `require_rdma=false` explicitly
allows the TCP transport with host staging (correct, without GPUDirect
zero-copy), as docs/CONNECTORS.md describes.

Hybrid/multi-group caches and single-group non-full-attention caches report
request-level load failures. One connector wheel automatically selects the
engine's protocol:

- **Native engines:** `get_transfer_results()` returns
  `KVConnectorTransferResults.failed_recving` alongside receive completion.
  The engine propagates `KVConnectorOutput.failed_recving` and performs its
  native scheduler recovery. No scheduler bridge is installed.
- **Legacy engines:** `get_finished()` uses the same worker outcome collection;
  `build_connector_worker_meta()` carries failed request IDs through
  `KVConnectorWorkerMetadata.aggregate()`. For request-level layouts, the
  scheduler-role connector installs a capability-checked, in-process bridge.
  It retains failures across steps until executor-aggregated `finished_recving`
  confirms all ranks are done, then routes request identities through the
  engine's existing recovery/error path without inventing block IDs.

The legacy bridge requires worker-metadata aggregation/transport, all-rank
receive-completion aggregation, and the scheduler's `update_from_output`,
`_handle_invalid_blocks`, waiting-request recovery and load-failure policy
hooks. Missing bridge capabilities fail explicitly at startup. It does not
modify installed vLLM source files or require a manually applied engine patch;
compatibility is based on these capabilities, not a blanket version cutoff.
Single-group full-attention retains its existing block-level recovery.

Direct and nested `MultiConnector` compositions preserve failure routing to
the originating dfkv child without replaying other children's metadata.
Importing the external module also registers `DfkvStoreConnector` by name so
MultiConnector can reconstruct serialized statistics in the API process.
An existing registration of the same class is accepted; a conflicting class
binding is not silently replaced.

Failed request IDs and receive completion are published only after native I/O
and GPU writes are fenced. These layouts leave block-ID errors empty. With
`kv_load_failure_policy="recompute"`, the engine releases the failed allocation
and retries locally; dfkv bypasses the failed remote source for the remainder
of that request, including subsequent preemptions. The engine's `"fail"` policy
terminates the affected request instead.
The request-level completion fence is mandatory even when the legacy
`DFKV_GPU_LOAD_FENCE=0` override is present.

Layouts that report block-ID errors (single-group full attention) report a
failed, rejected or cancelled LOAD with its own destination blocks only, never
the blocks of the request's local prefix-cache hit: those are shared with other
running requests, which vLLM would roll back too.

With pipeline parallelism the scheduler's lookup, which runs on rank 0, checks
the objects of the first pipeline stage only: each stage's cache groups list
only its own layers, so the other stages' objects are in namespaces of their
own. A prefix whose objects another stage has lost is admitted and that
stage's load fails. With `kv_load_failure_policy="fail"` (vLLM's default) the
request then fails; the connector warns at startup in that configuration. Use
`kv_load_failure_policy="recompute"` with PP > 1.

## Environment variables (engine process)

Read by `libdfkv.so` (the C client) and the connector, so set them in **every**
vLLM engine process — each DP rank is its own process.
The connector requires vLLM's content-defined block hashing and a stable root:
set `--prefix-caching-hash-algo sha256` and the same fixed
`PYTHONHASHSEED` in every engine process. Current vLLM releases initialize the
first block's parent hash from `os.urandom()` when the seed is unset, which
makes every restart miss all previously stored keys. Startup fails before
traffic if either requirement is missing.


| env | default | meaning |
|---|---|---|
| `DFKV_RDMA` | **`1`** | Selects the GPUDirect RDMA transport. Unset/TCP is rejected during connector construction unless `require_rdma=false`. |
| `PYTHONHASHSEED` | **required: fixed value** | Stabilizes vLLM's root block hash across processes and restarts. Use the same value (for example `0`) on every producer and consumer sharing a store. |
| `DFKV_RDMA_DEV` | first local `ACTIVE` HCA | Optional ordered device/fabric list. With `rail_affinity=true`, the connector narrows this full per-host list to the worker's world-group local-rank primary plus bounded fallbacks before native open. |
| `DFKV_RDMA_DEPTH` | `4` ceiling | Scalar QPs open at depth1; batches select the smallest sufficient power-of-two depth up to this ceiling and the server cap. |
| `DFKV_RDMA_NUMA` | `0` | `1` pins buffers/threads to the rail's NUMA node and picks a NUMA-local rail per connection. Optional. |
| `DFKV_RDMA_CONNECTION_MIN_BLOCK_BYTES` | `256 KiB` | Minimum adaptive block class; logical max remains `DFKV_RDMA_MAX_BLOCK_BYTES`. |
| `DFKV_CONNECTOR_CLIENT_RANKS` | unset=`TP` | `auto` or `N` converges fully TP-replicated MLA stores to N evenly spread ranks. Sharded DCP/PCP layouts clamp to TP. Converged loads automatically enable native GPU same-host dedup so one rank performs each remote GET and CUDA IPC publishes to followers. |
| `DFKV_CONNECTOR_CLIENT_ELIDE` | auto in converged mode | Producer non-participants skip eager native-client creation. Explicit `0` disables elision without disabling load convergence. |
| `DFKV_NODE_DEDUP_GPU_ARENA_MB` | `512` | Per-rank GPU rendezvous arena used by converged loads; reduce only after the largest concurrent logical object/window fits. |
| `DFKV_READ_SHARD_KEYS` | `16` | Target keys per read shard: splits one node's batched GET into parallel shards. The real read-throughput lever on few-node rings / large batches landing on one node (single connection drains ~166 MB/s serially); no-op on wide rings. |
| `DFKV_READ_MAX_CONNS` | `8` | Per-node cap on concurrent read-shard connections (pairs with the above; `1` disables sharding). |
| `DFKV_FANOUT_THREADS` | `32` | Client batch-op fan-out pool cap (clamped [1,1024]). Raise when callers × node-groups ≫ 32, or batch calls degrade to caller-serial and per-call latency grows from max(group) to sum(group). |
| `DFKV_LIB` / `DFKV_BUILD` | — | `libdfkv.so` path (overridden by the `lib` extra-config key). |
| `DFKV_ACCESS_LOG_ENABLED` | `0` | `1` turns on the per-op access log (one line per dfkv client op: `batch_get_auto_sg`/`batch_put_sg`/`batch_exist`/…). Off ⇒ ~100 ns/call no-op; on ⇒ async (background thread), ~µs on the hot path. |
| `DFKV_ACCESS_LOG_PATH` | (stderr) | access-log file path; empty ⇒ stderr. |
| `DFKV_ACCESS_LOG_THRESHOLD_US` | `0` | only log ops slower than this many µs (`0` = log every call). Set e.g. `1000` to surface only ≥1 ms ops. |
| `DFKV_CLIENT_STATS_POLL_S` | `15` | cadence (seconds) of the background poller that mirrors the C client's ring/MDS health onto Prometheus (`vllm:dfkv_client_ring_members`, `vllm:dfkv_client_mds_reachable`, `vllm:dfkv_client_mds_unreachable_polls_total`, `vllm:dfkv_client_transport_info`). Sleeping daemon thread, off the request path. `0` disables. |

The access log shares the same env vars and line format as the dfkv HiCache /
LMCache connector access logs, so one setting covers every integration. Format:
`<op>(<args>) : <result> <duration_s>`, e.g.
`batch_get_auto_sg(20 keys, 1240 segments) : hits=20/20, 1310720 bytes <0.007234>`.

## `kv_connector_extra_config` keys

| key | default | meaning |
|---|---|---|
| `members` | (required) | dfkv member string. **The port MUST be the server's `--rdma-port`** (the RDMA bootstrap listener), not the main `--port`, when RDMA is enabled. |
| `lib` | env `DFKV_LIB` / `$DFKV_BUILD/libdfkv.so` | path to `libdfkv.so`. |
| `batch_concurrency` | `0`=auto | client fan-out for batch ops; the real throughput lever (depth is flat). Auto = `min(max(nodes, 8), 32)`: 8-way parallel on single-node, one-per-node on multi-node. Set >0 to pin a fixed value. |
| `segment_affinity_pages` | `0` (off) | Opt-in **node-placement** affinity: each group of S absolute pages routes through its segment-first object's actual key. The anchor affects owner/drain/substitute/held-ring placement only; stored key, payload, dedup, read-back history, retention and cleanup still use the real object key. Derived before filtering/striping/rotation/load windows. Requires the complete anchored native C ABI when enabled, otherwise startup fails before opening a client; an older library is usable only with S=0. Use **one S across all readers and writers sharing a namespace**. Object placement does not migrate: enabling it, or mixing different S values, causes expected cold misses/partitioned reads, not wrong bytes. S=0 preserves legacy per-object routes, needs no new symbols and allocates no route vector. This is not same-disk co-location or chain-aware eviction; LSE placement/reclamation are unchanged. |
| `rail_affinity` | `False` | Bind each vLLM worker process to a primary rail selected by world-group local rank; requires an ordered multi-rail `DFKV_RDMA_DEV`. |
| `rail_affinity_fallbacks` | `1` | Number of ordered neighboring fallback rails when affinity is enabled. `0` keeps strict one-rank/one-rail; values above the available rail count are bounded. |
| `load_async` | `True` | Controls I/O execution, not hybrid admission. `True` overlaps GPUDirect loads with unrelated model work. `False` executes serialized loads on the model thread, fences preceding GPU work before GET, and fences completion before returning; depending on the runner, this may occur after the preceding forward. Hybrid/multi-group and non-full-attention requests still enter `WAITING_FOR_REMOTE_KVS` in either mode, so failed KV is never consumed by their forward pass. Single-group full-attention `False` loads retain synchronous admission. Use `False` for hybrid state-cache models when remote writes cannot safely overlap compute. Validated hybrid case: KDA + MLA (Kimi-Linear-48B-A3B, TP8, H800): with `True`, prompts restored entirely from L3 produce the same tokens as their cold computation (8/8 at concurrency 1) and the same L3/compute token accounting as `False` at concurrency 16. Models that add DSA indexer pools (Kimi K3.1) are not yet validated; keep `False` there. |
| `transfer_queue_capacity` | `256` | Maximum queued requests in each direction (`1..65536`). All receive workers consume one shared receive queue of this capacity; capacity is not multiplied by `recv_workers`. Submission is non-blocking: a full queue rejects new saves as completed (releasing finish/free fences) and rejects new loads as load errors (forcing recompute), so overload cannot grow memory or pin blocks indefinitely. Invalid or out-of-range values abort connector construction. |
| `recv_workers` | `1` | Receive/load worker count (`1..32`). Workers consume the shared bounded receive queue and may execute independent native GETs concurrently. Invalid, boolean, or out-of-range values abort connector construction. |
| `load_window_keys` | `0` (disabled) | Maximum keys per native GET window (`0..65536`). Use a value whose worst-case result bytes fit inside the node-dedup GPU arena. Windowing lets follower ranks consume published results before the dedup wait deadline instead of re-fetching a large replicated-MLA batch. |
| `load_window_min_keys` | `0` | Apply `load_window_keys` only when the request contains at least this many keys (`0..65536`). Set a threshold to keep small, latency-sensitive loads as one native GET while windowing long-context loads. Has no effect when `load_window_keys=0`. |
| `enable_cross_layers_blocks` | `False` | opt-in for engines whose paged layout interleaves layers within a block. Leave `False` unless you know the layout needs it. |
| `lookup_cache_ttl_ms` | `1000` | How long (`0..60000` ms) the scheduler reuses a request's completed lookup for the same prefix length and retention TTL. vLLM re-polls every waiting request each step; reuse skips the rank-0 round trip and the whole-prefix retention REFRESH it carries, so a request queued behind a full KV pool probes once per window instead of once per step. Finish, abort, preemption and failed loads drop the entry. A hit that disappears inside the window is handled by `kv_load_failure_policy`; `0` probes every step. |
| `lookup_timeout_ms` | `10000` | How long (`0..600000` ms) the scheduler waits for rank 0 to answer a lookup. A lookup not answered in time is a miss (the request computes its prefix) and the lookup socket is replaced; for one timeout period after it every lookup is a miss at once (lookups share one socket thread, so they would otherwise each wait a full timeout in turn), and the first lookup after that asks rank 0 again; `0` waits forever, so a hung or dead rank-0 server stops the scheduler. The lookup runs on the scheduler's thread unless `lookup_async` is true: then the scheduler polls it on later steps and keeps scheduling meanwhile. |
| `lookup_async` | `false` | Ask rank 0 without blocking the scheduler step: the request waits for the answer over the following steps instead. |
| `model_revision` | engine revision, else hub commit hash, else the model path | The weights version the cache namespace binds. Set it when serving from a local directory: the path stays the same when other weights are put there. Without a known version a local path logs a warning at startup. |
| `require_model_revision` | `false` | Make a local model path without a known weights version a startup error instead of a warning. |
| `share_across_dp_sizes` | `false` | Leave the data-parallel size out of the object identity, so deployments of different DP sizes share objects (every DP replica writes the same bytes). Changes every key: objects stored so far are not found once after turning it on. |
| `lookup_rpc_port` | (ipc auto) | port for the rank-0 scheduler-side prefix-lookup RPC; set only if the default IPC socket name collides. |

### CycleStore shadow (default off)

`cyclestore_shadow` is a separate, observation-only namespace. Missing config or
`{"mode":"off"}` constructs no CycleStore client, starts no executor, emits no
RPC, and leaves RETAIN usage and physical LOAD/SAVE behavior unchanged. Shadow
mode requires explicit transport, audit and complete-layout configuration:

```json
"cyclestore_shadow": {
  "mode": "shadow",
  "controller_binary": "/path/to/dfkv_cycle_controller",
  "address": "127.0.0.1:60200",
  "request_dir": "/path/to/audit/requests",
  "queue_capacity": 256,
  "rpc_timeout_ms": 15000,
  "required_contributors": ["worker:0"],
  "layout": {"layout_digest": "<64-hex-stable-engine-layout-digest>"}
}
```

Requests must independently carry `kv_transfer_params.dfkv_cyclestore` with
`schema_version=1`, stable `operation_id`, authenticated `scope_id`,
`cache_domain_id`, and `requested_ttl`. `request_id` remains only `attempt_id`;
there is no silent request-id fallback. The adapter forms versioned
operation/receipt envelopes beside `dfkv_cache_usage`; it never puts logical
C'/W'/U' into RETAIN accounting, customer billing, or physical RETAIN fields.

Admission runs on every eligible reuse level, including all-local hits with no
LOAD. A commit needs **both** finalized prefill execution and every configured
full-rank/PP/KDA evidence contributor. `request_finished` and SAVE completion do
not replace either term. Production prefill notification requires the companion
`cyclestore/s4-vllm-hook` patch against the explicitly selected vLLM baseline;
unpatched upstream vLLM does not already provide this event.

MultiConnector forwards the finalized prefill event to every child **only where
that optional companion hook actually exists**, including non-preferred dfkv
children whose physical hit requires no LOAD or SAVE. Upstream MultiConnector
versions without `on_prefill_executed` are an explicitly **unsupported**
environment: the optional `DfkvMultiConnector` wrapper propagates the actual
outer parent's hook capability to its real inner `DfkvStoreConnector` (which
keeps its own name), then admission fixes `unsupported_prefill_hook` after
physical lookup, never a prefill fallback/new operation/Commit. Choosing plain
MultiConnector without such parent-boundary compatibility does not make it
supported. Direct connector behavior and unrelated
RETAIN traffic are unchanged. Tests that
exercise a positive Multi fan-out must use the real companion or an equivalently
reviewed test-only forwarder; injected support does not imply upstream support.
`physical.write_tokens` and `committed_complete_pages` come from terminal
physical completion evidence, never `candidate_pages * page_size`; a full
physical hit with zero SAVE writes zero tokens. Logical cached must not exceed
physical cached, and positive FINAL receipts require logicalCommitApplied plus
an allowlisted outcome, aligned path identity, digest, apply and accepted data.

Finished journals bind scope/domain/root, the complete lookup request digest,
canonical/full-page evidence digests, original prefill and immutable publication.
A reused attempt id with another operation is rejected before any new RPC. Commit
transport loss replays exactly the original token/path/prefill for at most three
attempts; pending retry evidence can be recovered by a fresh coordinator, while
close never reopens it. Response audit-write errors are separate degradation
markers and cannot erase a received response. A monotonic worker enforces the
publication deadline without another admission poll. PD consumers emit only a
reference with `publication_emitted=false`; this does not claim producer envelope
transport or Msh streaming support.

The current client always sends complete `PathEvidence` for server validation;
it does not claim `EvidenceCapability` reuse, invented digest-cache verification,
or capability-client support. Full-evidence remains its required fallback path.
`LookupTokenPayload.requestedTtl` must match the requested enum before lookup
projection is accepted; unknown/clock/leader failures stay transport-unknown.

Each RPC currently invokes the same S3 C++ protobuf-JSON CLI in a fresh process;
no Python brpc binding is claimed. This favors wire fidelity over scheduler
startup latency; resident-client optimization and a performance/latency gate
were **not** implemented or measured. Lookup/transport failure degrades shadow
state to unknown without changing physical behavior. Late receipts are reconcile
records only and never rewrite the first publication. Chat streaming's existing
final usage chunk has no `kv_transfer_params`; this adapter does **not** claim
Msh headers or the Chat-streaming Router/Nexus path is connected.

Transfer threads are shut down through vLLM's connector `shutdown()` lifecycle
hook. Shutdown stops admission, cancels queued transfers with the same visible
save/load outcomes described above, waits for active native operations, joins
the send thread and every receive worker, and closes native dfkv clients exactly
once. Accepted work can also be drained explicitly by the thread-level
`stop(cancel_pending=False)` path; normal framework teardown uses cancellation
to avoid extending engine shutdown behind an accumulated queue.

Start with `recv_workers=1`. Increase it only in controlled, byte-identical hot
rounds when `vllm:dfkv_receive_queue_wait_time_seconds` and
`vllm:dfkv_receive_queue_depth` show sustained receive-side queuing while native
GET latency and the dfkv service still have headroom. Confirm actual parallelism
with `vllm:dfkv_receive_active_workers`; all three are Prometheus histograms
(with the standard `_bucket`, `_sum`, and `_count` series). Compare TTFT,
queue-wait quantiles, active-worker samples, dfkv GET latency, and failed/recompute
counts at each setting rather than assuming more workers are faster. Startup
must contain the evidence line
`dfkv transfer queues: capacity=<N> per direction, recv_workers=<N>,
load_window_keys=<N>, load_window_min_keys=<N>, overload=reject-new,
shutdown=cancel-pending`; capture it together with the before/after Prometheus
snapshots.

For same-host replicated loads, a single native GET publishes deduplicated GPU
results only after its storage fetch completes. If a large batch takes longer
than `DFKV_NODE_DEDUP_WAIT_MS`, follower ranks time out and independently
re-fetch it. Set `load_window_keys` so one window completes within that deadline
and its result bytes fit `DFKV_NODE_DEDUP_GPU_ARENA_MB`. Then set
`load_window_min_keys` above ordinary request sizes to avoid adding native-call
overhead to short loads. Validate with `DFKV_CLIENT_NODE_DEDUP_LOG=1`: the
windowed long-context path should report zero `fallback` and aggregate
`fetched` counts near one logical copy, not one copy per TP rank.

### Choosing load-window values

Keep both settings at `0` unless same-host node-dedup logs show follower
`fallback` or aggregate `fetched` counts approaching `TP size × logical keys`.
Windowing adds native-call overhead and does not improve a load that already
publishes before the follower deadline.

Treat the values as **key counts, not token counts**. Derive batch key-count and
result-byte distributions from representative `batch_get_auto_sg` access logs;
use connector geometry or a conservative maximum for per-key sizing. Repeat
this after changing model, KV dtype, block size, cache-group geometry, or TP/DCP
layout.

Choose `load_window_keys` with both constraints below:
1. **Arena bound.** Choose a conservative `sizing_bytes_per_key` (p99 or the
   geometry maximum). As an operational starting point, keep one window below
   75% of `DFKV_NODE_DEDUP_GPU_ARENA_MB`:
   `window_keys <= floor(0.75 × arena_bytes / sizing_bytes_per_key)`.
2. **Deadline bound.** The p99 fetch-and-publish time of one window should be
   comfortably below `DFKV_NODE_DEDUP_WAIT_MS` (target at most 50–70%). A
   larger wait is not a substitute for a batch whose publication is too large.

Start from the smaller bound, round down to a convenient value such as 32, 64,
or 128, then increase one step at a time only while `fallback=0`, aggregate
`fetched` stays near one logical copy, and TTFT improves. Smaller windows reduce
publication latency but add calls; larger windows reduce call overhead but can
overflow/lap the arena or cross the wait deadline.

Choose `load_window_min_keys` only after separating the workload classes:

- set it strictly above the p99 key count of latency-sensitive short loads;
- keep it at or below the smallest long load that must be windowed;
- if those ranges overlap, use separate engine pools or accept a measured
  tradeoff rather than hiding it with an arbitrary threshold.

When `load_window_keys=0`, the minimum has no effect. A batch also remains one
native GET when it is below `load_window_min_keys` or no larger than
`load_window_keys`; consequently, a threshold only changes behavior when it is
larger than the window.

Example from one GLM-5.3 TP8 deployment (not a portable default): the per-key
result size used for sizing was about 3.05 MB and the dedup arena was 512 MiB.
A 128-key window was about 391 MB, completed inside a 1,000 ms wait, and
reduced a 15,624-key load from about eight remote copies to one.
`load_window_min_keys=4096` kept
approximately 1,024-key short loads on the single-GET path:

```json
{
  "recv_workers": 2,
  "load_window_keys": 128,
  "load_window_min_keys": 4096,
  "load_async": true
}
```

Production acceptance requires two byte-identical hot tests:

- **long path:** access logs show batches no larger than the window, zero
  `fallback`, aggregate `fetched` near logical keys rather than `TP × keys`,
  and no failed/recomputed keys;
- **short path:** access logs show one native GET and throughput/TTFT do not
  regress beyond the deployment's acceptance threshold.

## Reproducible external-cache benchmark

`test/python/vllm_external_cache_benchmark.py` never resets caches, deploys
software, or runs local/remote version-discovery commands. Supply immutable
deployment identity explicitly:

| CLI option | summary/corpus key | default |
|---|---|---|
| `--vllm-version` | `vllm_version` | `null` |
| `--vllm-commit` | `vllm_commit` | `null` |
| `--dfkv-version` | `dfkv_version` | `null` |
| `--dfkv-build-commit` | `dfkv_build_commit` | `null` |
| `--connector-layout` | `connector_layout` | `null` |
| `--connector-version` | `connector_version` | `null` |
| `--model-revision` | `model_revision` | `null` |
| `--deployment-manifest-hash` | `deployment_manifest_hash` | `null` |

Values are stored verbatim in the fixed-schema `deployment_identity` object;
the required `--model` is stored as its `model` member. Provide an immutable
manifest digest, not a manifest path or manifest contents. Do not put
credentials, URLs, or host paths in identity values. Summary files store
endpoint hashes and artifact basenames rather than endpoint credentials or host
paths.

For a populate/restart/hot measurement, generate the corpus once, preserve the
external cache, restart only the intended vLLM deployment, then reuse the corpus
with `--corpus-file`. Keep model, model revision, prefix target, request count,
seed, concurrency, and generation settings fixed. The corpus checksum proves
byte-identical prompts; corpus reuse rejects a different model or model
revision. Pass the populate summary as
`--require-identity-summary FILE` when the compared rounds must use exactly the
same model, vLLM, dfkv, connector, layout, and deployment-manifest identity.
This check runs before metrics collection or inference requests, and the new
summary records the reference summary's SHA-256. Capture vLLM and dfkv
Prometheus endpoints with the respective repeatable
`--vllm-metrics-endpoint` and `--dfkv-metrics-endpoint` options so every round
contains before/after metric evidence.

## Identity and raw-value contract

`model_name` is the exact vLLM `model_config.model`, not an extra-config key.
The binary namespace and every object key bind it to the source-controlled
`vllm-multiwr-v5` storage-layout ID; operator-supplied aliases are rejected.

Object keys are self-delimiting binary bytes: `DFKVPOOL\x02`, uint32-LE
length-framed pool and full page hash, fixed `(uint32 size, int32 rank)` pairs
for DP/TP/PCP/DCP/PP, uint32 KV-cache group, and the length-framed
`vllm-multiwr-v5` component. There is exactly one key per logical chunk,
independent of its GPU segment count or the negotiated HCA `max_sge`. Every
native operation receives a pointer plus its exact uint64 length (parallel
pointer/length arrays for batch and SG); no C-string, decode/re-encode,
delimiter, Python-hash, or legacy ABI path exists. The KV-cache group field is
the semantic vLLM hybrid `group_id`, never a WR-window or sibling index. dfkv
stores only the raw GPU segments in canonical layer-name/run/physical-block
order and returns their total length separately; it has no geometry/dtype
envelope. A read is accepted only when the object hits and its returned length
exactly equals the complete destination-vector capacity; otherwise that logical
chunk is failed closed and recomputed.

`multiwr-v5` binds the full effective cache geometry, per-group logical object
sizes, and the vLLM manager allocation policy into the namespace, including
mixed-layout groups, Mamba checkpoint policy, and DCP-adjusted block coverage.
Main's lookahead hash and completion-time tail-save semantics follow the engine;
legacy policy-typed-spec operation remains supported on the existing pinned API.
It is a clean cutover from earlier Python layouts: old objects cold-miss, with
no legacy read, dual write, alias, or cleanup of existing objects. Roll Python
producers and consumers together and expect a cold external cache. The native
C ABI and server protocol are unchanged.

Two settings reorder an object's bytes without changing its length, and are
bound too, each only when it differs from the default (so a default
deployment keeps its keys): `cp_kv_cache_interleave_size` other than 1 under
DCP/PCP (it decides which tokens a rank's block holds), and
`enable_cross_layers_blocks` (on vLLM up to 0.26 the cross-layer tensor is in
the engine's layer order, per-layer registration in layer-name order).

SAVE persists only stable context, excluding the volatile speculative tail.
LOOKUP checks the actual objects required by the shorter candidate boundary;
LOAD restores every group needed at that admitted boundary. Missing required
source blocks cannot publish a complete logical chunk, and unallocated LOAD
destinations fail before writing memory. A recurrent-state layer is saved and
loaded with every state tensor it has: in vLLM 0.26.x and earlier such a layer
comes as a list of views (conv state, SSM / recurrent state) into one page, and
only the first was transferred before. Those groups now use the `mamba-states`
pool, so objects that hold the first tensor only are not found again (one cold
start); from vLLM 0.27 a layer is one view of its page and its keys are
unchanged. A load that finds a shorter object under its key (by the stored
length the server reports) removes it in the background, best effort, where
the ring has the remove RPC (`load_remove_stale` operation metric), so that the
next SAVE writes it again instead of finding it present. A longer object is a
miss and is left alone.
Windowed or recurrent SAVE sources
remain protected until the native PUT finishes, before the next model step
can recycle or overwrite them. Which groups those are is decided default-deny: only
full attention (`FullAttentionSpec` / `MLAAttentionSpec` without a window or
chunk size) is saved asynchronously; every other spec type, including ones the
connector does not know, is fenced. Only those groups' PUTs are waited for, on a
send worker of their own: the full-attention part of the same SAVE runs on the
regular send worker and overlaps the following steps (vLLM keeps those blocks
until the request is reported finished sending). Two consequences: the regular
send queue (`transfer_queue_capacity`) can fill while the state part still
goes through, and an attention part it rejects is counted as the
`save_rejected` operation (`vllm:dfkv_store_operation_total{operation=
"save_rejected"}`); its prefix then has states but no attention objects and is
not admitted by LOOKUP. And KV events of the attention groups are emitted
when their PUT completes, possibly a later step than the state's; event
aggregation across TP ranks counts within one step, so a block whose ranks
finish in different steps can go unreported, as for attention-only models.
Asynchronous GET completion fences the CUDA
device captured from the model thread, not the receive thread's default GPU.
Same-step preemption/resumption preserves fresh allocation and LOAD metadata;
both runner formats restore from the complete block table, not an allocation
delta. For an administrative reset of running requests, first drain in-flight
GPU steps with the engine's keep-mode pause; deferred block references can
otherwise prevent the reset. Preserve the external cache and resume afterward.
SAVE queue entries also carry a worker-local generation. Reusing a request ID
cannot revive an old queued SAVE or let its cancellation decrement the new
generation's completion counter.

The engine must call `handle_preemptions` before model execution can reuse
blocks. `start_load_kv` is not a substitute: the engine can defer it until after
forward when there are no synchronous loads. Consumer-only cached resumes
still require LOAD metadata even though they never authorize SAVE.

The v2.26.2 lifecycle fix preserves the v2.26.1 object format; it cannot detect
or repair equal-length KV objects corrupted by an earlier block-reuse race.
When upgrading a deployment that could have encountered that race, use a fresh
`model_revision` consistently across writers and readers to isolate old objects.
Keep the old namespace for normal retention/eviction rather than clearing it.

Different namespace/key bytes are a cold miss. Byte-layout changes not captured
by the effective cache-spec identity still require a source-controlled layout-ID
bump and coordinated writer/reader deployment.
Cross-runtime sharing requires both identical object keys and byte-compatible
payload layouts.

## Gotchas (validated on hd04 H100 + IB)

- **member port = rdma-port.** Pointing at the main `--port` makes every RDMA
  `put` fail (`rc=-1`); RDMA QP bootstrap listens on `--rdma-port`.
- **Use `--prefix-caching-hash-algo sha256` and a fixed `PYTHONHASHSEED` on
  every engine.** Without the seed, current vLLM releases derive the first
  block's parent hash from `os.urandom()`, so every restart silently turns all
  previously stored entries into cold misses. The connector rejects both
  unsafe configurations before traffic.
- **Identity mismatches are cold misses.** If a read hits but the decoded
  shape/content is wrong, stop mixed writers: the same namespace+key has been
  reused for incompatible raw layouts. Bump the source-controlled layout ID.
- **DCP (`--decode-context-parallel-size > 1`) needs client >= v1.10.0**.
  Older builds run the put_step stride under the replicated-KV assumption and
  store only 1/dcp_size of each rank's shard, so external prefix hits
  collapse to ~1/dcp (field-reported "low dfkv hit rate with DCP"). v1.10.0
  (#70) shrinks the stride by dcp_size; coverage under the default
  token-level interleave is guarded by
  `tests/test_dcp_lookup_geometry.py`.
- **DCP + hybrid linear-attention models (KDA/Mamba) hit only at hash-block
  granularity, and only on engines that export it.** Under DCP the scheduler
  block (LCM) is the attention block x dcp_size, larger than the state block,
  while vLLM hands off recurrent state only at the state-block-aligned prompt
  end. When vLLM exports `cache_hit_alignment_tokens` below the scheduler
  block, dfkv saves the attention block holding that prompt end whole, under
  the prompt end's hash, together with the handed-off states, and looks up
  and loads at hash-block granularity, so hybrid prefixes hit there. Engines
  without it keep LCM-only saves and lookups: those states are never saved,
  hybrid prefixes miss, and the scheduler logs `recurrent-state boundaries
  handed off off the ... scheduler block grid`. Pure-attention models and
  non-DCP deployments are unaffected.
- **GPUDirect needs nvidia-peermem loaded** on the GPU node (`lsmod | grep
  nvidia_peermem`).
- **First request per DP rank pays a one-time ~2s Triton JIT** (resumed-prefill +
  SWA-index kernels). Warm it with a synthetic hit per rank at startup if first-token
  latency matters.
