# dfkv transfer engine for SGLang PD disaggregation

`dfkv_pd` lets SGLang's prefill/decode (PD) disaggregation move KV cache through
dfkv's peer transfer engine (`src/xfer`) instead of Mooncake's transfer engine.
SGLang's PD protocol is unchanged. That covers bootstrap, page planning, staging,
heterogeneous TP, PP/CP, Mamba state, MTP draft heads, completion and abort
handling. Only the engine that copies bytes is replaced.

## How it plugs in

SGLang keeps one transfer engine per process behind its `KVTransferEngine`
interface (`register`, `batch_register`, `batch_transfer_sync`, `send_probe`,
`get_session_id`). It chooses the implementation with
`SGLANG_MOONCAKE_TRANSFER_ENGINE` (`te` or `tent`). `dfkv_pd` adds a third value,
`dfkv`:

```bash
export SGLANG_MOONCAKE_TRANSFER_ENGINE=dfkv
export PYTHONPATH=<dfkv>/integration/sglang_pd:<dfkv>/integration/sglang_pd/boot:$PYTHONPATH
export DFKV_LIB=<dfkv>/lib/libdfkv.so
python -m sglang.launch_server ... \
    --disaggregation-mode prefill|decode \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-ib-device '{"0":"mlx5_0","1":"mlx5_1",...}'
```

`boot/sitecustomize.py` installs an import hook in every interpreter, including
SGLang's scheduler subprocesses. The hook wraps SGLang's
`init_mooncake_transfer_engine`, so `dfkv` builds a `DfkvTransferEngine`; any
other value still reaches SGLang's own code. If another `sitecustomize` was
already on the path, it still runs afterwards. The Mooncake Python package is
not needed when using `dfkv`.

Both prefill and decode must use the same engine. Each GPU should get its
nearest NIC through the per-GPU JSON map. A comma-separated list makes every GPU
stripe over every listed NIC.

## Data paths

| Peers | Memory | Path |
|---|---|---|
| Same host | Device on both ends; the peer allocation is exportable by CUDA IPC | Copy-engine copies over NVLink or PCIe peer-to-peer |
| Otherwise | Device or host | One-sided RDMA WRITE (GPUDirect for device memory), sliced and striped over every rail pairing and several QPs per pairing |

The path is chosen per range. Same-host IPC needs every GPU visible to both
processes. Select GPUs with `--base-gpu-id`, not with `CUDA_VISIBLE_DEVICES`.
Otherwise the IPC open fails and that allocation falls back to RDMA, which logs
a warning once.

## Options

Set `DFKV_PD_OPTIONS` to comma-separated `key=value` pairs:

| Key | Default | Meaning |
|---|---|---|
| `qps_per_rail` | 2 | RC QPs per rail pairing in each lane |
| `slice_bytes` | 262144 | RDMA WRITE slice; large ranges spread over QPs and rails |
| `max_lanes` | 32 | Lanes (QP sets) per peer; one per concurrent `batch_transfer_sync` |
| `timeout_ms` | 30000 | A batch that has not completed by then fails, and its QPs are torn down |
| `enable_ipc` | 1 | Same-host CUDA IPC path |
| `ipc_min_bytes` | 131072 | Same-host ranges shorter than this go by RDMA when a rail is available (a copy-engine copy has a fixed cost of a few µs) |
| `ipc_streams` | 4 | Streams that one same-host batch spreads its copies over |
| `port` | 0 | Control listener port (0 = ephemeral) |

## Failure semantics

`batch_transfer_sync` returns 0 only when every byte is at the peer. A negative
return means some bytes may have landed, but nothing is still in flight. Before
returning, the lane's QPs are moved to the error state, flushed and destroyed,
so the destination pages can be handed back immediately. A failed lane is
dropped and the next call builds a new one. A peer whose control connection
breaks is dropped and reconnected on the next call, so SGLang's `send_probe`
recovery works unchanged.

## Tests

- `tests/test_sglang_hook.py` checks routing against a stand-in SGLang module.
- `tests/test_engine.py` runs the ctypes contract, plus a host-memory loopback
  when `DFKV_RDMA_DEV` is set.
- The C++ engine has `test/xfer/xfer_wire_test.cc` (wire format) and
  `test/xfer/xfer_engine_rdma_test.cc` (real verbs).
- `dfkv_xfer_bench` measures throughput and the CUDA IPC path. Its interface
  follows Mooncake's `transfer_engine_bench`.
