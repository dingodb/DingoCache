# dfkv 推理引擎对接指南 — SGLang HiCache · vLLM 直连 · LMCache（含客户端配置参考）

> 本文是 dfkv **客户端侧**的唯一完整文档：三条对接路径（SGLang HiCache 插件、vLLM
> `DfkvStoreConnector` 直连、LMCache connector）的部署配置 + 设计实现 + 跨连接器通用的
> 客户端 env/config 总表。它合并并取代原来的 `docs/hicache/`、`docs/vllm/`、
> `docs/lmcache/` 三个目录与 `docs/CLIENT_CONFIG.md`。
>
> **前提：先按 [DEPLOY.md](DEPLOY.md) 部署好 dfkv 集群（server + MDS）**；集群侧
> flag（`--dir`/`--port`/`--rdma-port`/`--mds`/`--group`/`--advertise`…）都在那里，
> 本文只讲客户端。服务端架构（wire 协议、log 存储引擎、RAM 热层）见 [ARCHITECTURE.md](ARCHITECTURE.md)。

---

## 0. 三条路径总览

| | **SGLang HiCache**（§2） | **vLLM 直连 DfkvStoreConnector**（§3） | **LMCache connector**（§4） |
|---|---|---|---|
| 上层框架 | SGLang HiCache（L3 external KV） | vLLM `KVConnectorBase_V1`（绕开 LMCache，占 Mooncake 同槽位） | LMCache `RemoteConnector`（in-process）或 MP-server `L2AdapterInterface` |
| 源码 | `integration/hicache/dfkv_hicache.py` | `integration/vllm/`（包 `dfkv_vllm`） | `integration/lmcache/`（包 `dfkv_connector`） |
| 接口 | `HiCacheStorage`（`batch_set_v1/get_v1`…） | connector API（scheduler + worker 两侧） | `RemoteConnector`（get/put/batched_\*）/ `DfkvL2Adapter` |
| key 方案 | 页 hash + pool/component/并行坐标 | chunk hash + pool/component/并行坐标，可追加 binary SG 坐标 | chunk hash + pool/component/并行坐标 |
| 零拷贝 | 两端零拷贝（GET 直落 HiCache 宿主页，**host-host**） | PUT 为 **GPUDirect RDMA**；GET 先落 retry-owned pageable staging，最终成功后经有界复用 pinned bounce pool 同步发布到 GPU | host-host 零拷贝（LMCache pinned arena 一次注册 MR） |
| 块大小 | 固定页（page_size token） | 变长 chunk（SG 多层段合并为一 key） | **任意**（含变长不满末块，走 `GetAuto`） |
| 典型场景 | SGLang PD 生产（GLM-5.1/5.2 MLA） | vLLM 生产直连（DeepSeek-V4-Flash 多池已验证） | vLLM+LMCache 栈；MP-server 路径给多 KV-group 模型 |

三者共用同一套 `libdfkv.so` C ABI、传输层与 MDS 发现，value 都是无 dfkv
信封的原始字节。自动 namespace 还绑定连接器的 raw-layout ID，默认互相隔离；
对象 key 统一使用 §1.4 的 canonical schema。三条路径都是**纯 Python 对接、
无需编译 CPython 扩展**。

**原生身份/裸值切换是 clean break。** 新 client、server 与 connector 应一起
升级并接受一次冷缓存；不会读取旧 key，也不会双写旧身份或旧 value 格式。

**同版本同时具备的服务端能力**（零客户端改动，对接方了解即可）——
① **服务端多轨 anchor**（`--rdma-dev` 逗号列表）：客户端按 §1.2 配轨亲和后即可吃满
8 轨；客户端与服务端应同版本整体升级。
② **读侧 convoy 合并 + RAM 晋升**（服务端 opt-in `DFKV_READ_COALESCE=1`，见根
README "Recommended tuning"）：TP-N 各 rank 独立进程重复读同页时，服务端把 N 次盘读
合并/晋升——客户端观察到的效果是**同页重复冷读与重放显著变快**（实测每重复页盘读
8→~2.4 次、晋升页复读零盘），无任何客户端配置或行为变化。

**RDMA transport v2** 是唯一受支持的 native RDMA 协议。client 先做能力
probe，server 要求 DCP2、QP v2 和非零 block 声明；任一协商或共享 receive
segment 建立/注册失败都会明确拒绝启动或连接，不会切换为其他 RDMA 数据面。
TCP 仍使用当前 versioned native wire。

---

## 1. 通用客户端配置（跨连接器 env / config 总表）

以下 env 由 `libdfkv.so`（C 客户端）与各连接器读取，**每个引擎进程都要设**（vLLM/SGLang
的每个 DP rank 是独立进程）。

### 1.1 连接与发现

| env | 默认 | 说明 |
|-----|------|------|
| `DFKV_LIB`（或 `DFKV_BUILD`） | — | `libdfkv.so` 绝对路径（`DFKV_BUILD` 指目录，取 `$DFKV_BUILD/libdfkv.so`）。连接器 config 里的 lib 键优先于 env：HiCache=`lib_path`、vLLM=`lib`、LMCache=`remote_storage_plugin.dfkv.lib` / L2 `lib`。 |
| ~~`DFKV_MEMBERS`~~ | — | 仅测试脚本读取（如 `test/python/rdma_e2e_validate.py`），连接器不读；连接器静态成员走各自 config 的 `members` 键，生产优先 MDS 发现。 |

**MDS 动态发现（生产推荐）**走连接器 config 而非 env：`mds_endpoints=ip:port,...` +
`mds_group=<group>`（须与 `dfkv_server --group` 一致）。客户端后台轮询 MDS
（`mds_poll_ms`，默认 3000ms），**成员放置内容 epoch** 变化时重建加权 Ketama
环；该 epoch 是成员内容 hash，不是 etcd 全局 revision，因此无关写入和 stats
heartbeat 不会重建环。节点增减**无需重启推理引擎**。

节点停止后，权威移除须先等 30s lease TTL，再等下一次 poll；若一次缩容超过
`DFKV_MDS_SHRINK_GUARD_PCT`（默认 50%），客户端还要求该视图连续 3 次 poll
才采纳（默认约 TTL+9s）。这段 hysteresis 期间继续使用旧环，传输失败由 peer
cooldown 快速转为 miss。旧环里被新视图省略的节点也保留上一次发布的传输拓扑
（rail 健康），配置了 `DFKV_RDMA_RAIL_TIERS` 时仍可选轨；视图被采纳后才退役。
etcd 拒绝写入（空间配额用尽）使健康节点的 lease 批量过期时，MDS 不下发残缺
视图而是让 list 失败，客户端保留旧环（见 DEPLOY.md §2b）。

**客户端注册**（"谁在用 dfkv"）：三条路径在 MDS 发现成功后，自动把本连接器作为消费方
注册到 `/dfkv/v1/groups/<g>/clients/<id>`（与节点成员表隔离，不入放置环）。死掉的连接器
key 在 TTL（30s）内自动过期，无显式反注册、无脏 key。三条路径（SGLang HiCache /
vLLM / LMCache）行为一致，默认开，env `DFKV_CLIENT_REGISTER=0` 或连接器 config
`client_register=0` 关闭。SGLang HiCache 的注册信息串为 `type=hicache,model=<m>,tp_size=..,
tp_rank=..,ver=<lib>`（无 `role`——HiCache 是前缀 L3 缓存，无生产/消费角色之分）。观察：
`dfkvctl clients --mds <ep,...> --group <g>` 或 `dfkv_mds_group_clients` 指标。注意只有
**升级过的**客户端才注册，空列表 = "当前消费方都没注册" 而非 "没人用"。

### 1.2 传输（TCP / RDMA）

| env | 默认 | 推荐 | 说明 |
|-----|------|------|------|
| `DFKV_RDMA` | 一般路径未设 = TCP；**vLLM 直连无默认，必须 `1`** | 按连接器选择 | `1` 显式选择 native-verbs RDMA v2；请求 RDMA 后设备或协议不可用会失败，不会自动选择 TCP。`DfkvStoreConnector` 只接收 GPU 设备指针，构造时会关闭并拒绝任何非 RDMA handle。 |
| `DFKV_RDMA_DEV` | 首个 `ACTIVE` 本地 HCA | 留空让两端各自选本地首口；多轨才显式写同 fabric 白名单 | 留空时 bootstrap 不发送设备名，client/server 可使用不同本地命名。逗号列表显式开启多轨，新连接在健康轨间轮转；显式设备名会发给 peer，故两端必须存在同名且互通的 fabric。设备名上限 **18 字节**（v2 bootstrap dev frame 限制），超长即 fail-fast 拒绝启动/建连，不会静默截断（见 `src/transport/dev_frame.h`）。 |
| `DFKV_RDMA_DEPTH` | `4` ceiling | 两侧保持上限一致 | scalar QP=depth1；batch按实际window选择最小power-of-two depth class，再由server cap钳制。 |
| `DFKV_RDMA_MAX_BLOCK_BYTES` | 4 MiB 逻辑上限 | 覆盖最大合法对象 | 只做 deterministic oversize guard；不再让所有连接按最大值预留。 |
| `DFKV_RDMA_CONNECTION_MIN_BLOCK_BYTES` | 256 KiB | 覆盖常见小块，保持默认起步 | 当前操作最大对象按 power-of-two 向上取 connection class；idle pool 选最小可满足 QP。 |
| `DFKV_RDMA_INLINE_PUT_MAX_BYTES` | 4 MiB | 保持默认 | 超阈 scalar/SG PUT 协商操作级 staging lease；`0` 或空值禁用。不会放宽 `MAX_BLOCK_BYTES` 的业务上限。 |
| `DFKV_RDMA_RECV_SEGMENT_SIZE` | 128 GiB | 按 peak live/pooled QP 设 hard budget | server receive-pool 最大提交量；不再启动期全量申请。 |
| `DFKV_RDMA_RECV_CHUNK_BYTES` | 256 MiB | 保持默认，除非常见 connection class 更大 | server 启动只提交一个 chunk，后续 allocation miss 按需增长，不超过 hard budget。 |
| `DFKV_RDMA_RECV_CHUNK_IDLE_MS` | 60 s | 保持默认 | 空闲非初始chunk到期返还；`0`关闭。增长chunk绑定首次使用rail/NUMA。 |
| `DFKV_RDMA_NUMA` | `0` | 显式多轨的大机可设 `1` | 建连按调用线程 NUMA 选 rail；动态 chunk 在实际租用它的 endpoint rail 上注册。 |
| `DFKV_RDMA_MAX_PAYLOAD_BYTES` | 64 MiB（67108864） | — | 客户端单 value payload 上限（不得超过 server 侧同名上限） |
| `DFKV_CUDA_PINNED_POOL_BYTES` | 64 MiB（67108864） | 按进程允许的 CUDA pinned host memory / memlock 设置 | vLLM CUDA GET publication 的进程级 bounce pool 预算。取正十进制字节数，最大 4 GiB；预算向下取整为完整 slot，且至少容纳一个 slot、最多 4096 个。非法或与 slot 不兼容的组合告警并回退整组默认值。slot 按需创建，因此实际 pinned high-water 不超过取整后的预算。 |
| `DFKV_CUDA_PINNED_SLOT_BYTES` | 4 MiB（4194304） | 保持能容纳常见单块；不必按最大 payload 预分配 | 固定 publication slot 大小，取 4 KiB–64 MiB 的正十进制字节数。非法值告警并回退默认 sizing。大 payload 按 slot 大小分块发布，不要求一个 payload 对应一个 slot。 |

**当前协商数据面**：inline PUT 仍使用 `RDMA_WRITE_WITH_IMM`；
超阈 PUT 在 `kLeasePut` 返回 exact-MR 描述符后，将完整对象写入操作级租约。
直接 scalar/SG GET 使用 `kPullRange` 返回的地址/rkey 发起 RDMA READ，
随后发送 `kPullRelease` 并等待 ACK，才将连接归入 idle pool。
v2.31 新 client 只使用 token-free 25-byte dynamic-only 握手；server 为
v2.28 默认 dynamic client 暂留原 33-byte readiness，不分配固定 pull arena。
字符串 Range/RangeMany 同样使用 dynamic READ，保持 offset、完整 stored length
与实际返回长度的区分。所有路径共用显式 `DFKV_RDMA_MAX_BLOCK_BYTES` 上限；
不能用提高 inline 阈值绕过它。control response 上限仍为 32 KiB。

**GPUDirect RDMA 内存顺序（所有 device-direct GET）**：RDMA 写入 GPU 显存
的完成队列应答只证明“已发出”，不证明数据已抵达 GPU BAR；设计指南
（Synchronization and Memory Ordering）明确要求在任何后续 CUDA kernel
启动前完成排序，否则 kernel 可能读到旧数据——实测表现为：对象全命中、
字节量全对，但生成退化成空转推理。注册期会尝试置
`CU_POINTER_ATTRIBUTE_SYNC_MEMOPS`（普通 cudaMalloc 分配可用；vLLM 的
LBHNC/VMM `cuMemMap` 池会被驱动拒绝并告警一次），连接器在每次命中
scatter 后执行设备同步作为排序栅栏；`DFKV_GPU_LOAD_FENCE=0` 可关闭
栅栏，仅建议在确认无 GPUDirect 直载读路径时使用。开启 GPU node-dedup
（`DFKV_CLIENT_NODE_DEDUP_GPU=1`）时，原生库在 leader 把读回的结果发布给
同机其他进程之前也做一次同样的设备同步（每批一次，同一开关控制）：发布是
一次从目的显存到 staging arena 的设备拷贝，它同样不能跑在 GPUDirect 写入
之前，否则 follower 拿到的是尚未到达的字节。同步失败则该批不发布，follower
自行读取。这次同步是 `cuCtxSynchronize`（leader 读取线程的当前 context），
会等该 context 里的全部工作，包括框架正在跑的 kernel；这段时间算在 follower
的 `DFKV_NODE_DEDUP_WAIT_MS` 里，设备很忙时 follower 可能等不到发布而自行读取。
它假定目的显存在当前设备上，与连接器自己的栅栏相同。CUDA 的当前设备是线程级的，
SGLang 的存储线程不设置它（从未设置过的线程在 0 号卡上），所以 HiCache 连接器在注册
device pool 时记下目的 GPU（取自 pool 的 buffer，否则取注册线程的当前设备），每次
device-direct 读在该 GPU 上执行原生调用并只同步该 GPU；vLLM 连接器同样按模型所在设备
同步。

**CUDA GET publication 要区分传输路径**：原生 RDMA scalar/SG GET 可直接 READ
到调用方已注册的 CUDA buffer。READ 完成后才报告命中；失败会 fence QP/MR，
防止返回后仍有 DMA，但不会撤销已完成的部分写入。调用方必须忽略 miss/error
对应的整个对象，不能把失败目标当作有效缓存。

使用 `DestinationPublisher` 的 staged 读取路径则先写入请求自有的 pageable
staging，只在选定完整结果后发布到 CUDA 目标。publication 从进程级有界 pool
独占租赁 pinned slot；预算耗尽时等待，而不是继续分配。slot 首次按需创建时
使用 portable CUDA pinned host allocation；必要时采用对齐 host allocation
加 portable CUDA host registration。每个 slot 只 pin/register 一次。publication
先复制到 slot，再在保留调用线程 CUDA context 的前提下执行异步 H2D copy；
stream 同步完成后才归还 slot。大 payload 分块重复此流程。这一 staged 路径的
原子发布保证不能套用到上面的原生 GPUDirect READ。

容器和进程的 pinned-memory / `RLIMIT_MEMLOCK` 必须覆盖 pool **实际按需分配的
high-water**（上限是向 slot 取整后的 pool budget），还要为进程内其他 locked
memory 留余量。pool acquisition、pin/register、CUDA copy 或 stream sync 出错会
令 publication fail closed；sync 失败的 slot 会被永久隔离，并保持 pinned 直到
进程退出，避免释放 driver 仍可能引用的内存。正常 teardown 等待 active lease
归还后释放其余 pool slot 并记录 driver 释放错误；`fork()` 后的 child 拒绝使用
parent 继承的 CUDA pool 状态。

**进程 fork**：client（`dfkv_open_v*` 句柄 / `KVClient` / 连接器实例）不跨
`fork()` 使用。RDMA 连接、QP、MR 和注册的内存属于创建它的进程；client 不调用
`ibv_fork_init`，child 继承到的这些句柄既不能用于读写，也不能由 child 析构。
需要多进程时用 `fork()`+`exec()`（或 spawn）启动子进程，在子进程里新建 client；
parent 建的 client 只由 parent 使用和关闭。
TCP 传输同样按此约定，不依赖继承的 socket 状态。

#### 1.2.1 逻辑块上限、connection class 与 receive budget

`DFKV_RDMA_MAX_BLOCK_BYTES` 是逻辑安全上限。每次 data Acquire 取当前
scalar/batch/SG 操作里的最大对象，计算：

```text
connection_class =
  min(logical_max,
      next_power_of_two(max(actual_bytes,
                            DFKV_RDMA_CONNECTION_MIN_BLOCK_BYTES)))
depth_class = min(server_depth,
                  next_power_of_two(max(actual_window, 1)))
S_data = align4K(4096 + connection_class)
B_connection_legacy = 2 × depth_class × S_data
B_connection_dynamic = depth_class × S_data
```

同一 peer/rail 的 idle pool 选择最小可满足 class；没有才建新 QP。pool 满时，
较小返回连接可替换最大的 idle QP。偶发大对象因此只放大自己的连接，不放大所有
rank/process 的常驻连接。

动态 GET 的连接只需要 minimum-class resident receive slot；直接 GET 的
数据缓冲按请求容量从 server receive pool 申请。超阈 PUT 的 resident class
只需覆盖当前批次的 inline 部分。两类操作级租约也占用同一个 hard budget。
MR 为 exact operation region：成功路径先注销再还内存；异常路径先销毁
QP/MR，再由 RAII 归还区间。数值 rkey 可能被 provider 在新授权中复用，
不是永久唯一 nonce；release generation 防止控制消息误释放新租约。

v2.31 升级顺序为 server-first：先验证真实 v2.28 默认 client 与新 server
读写，再滚动 server，全部完成后滚动 client。新 client 不兼容旧 server，
因此升级 client 后不能单独回滚 server。旧 client 显式
`DFKV_RDMA_DYNAMIC_PULL=0`、fixed pull 和旧 WRITE Range 请求被拒绝。
新 client 不读取该旧配置，也不带旧握手或 token 回退。服务端适配在所有实际
rank、模板及回滚入口退出旧协议后才能退役。
PUT 的 `DFKV_RDMA_INLINE_PUT_MAX_BYTES=0` 仍可用。
wire 兼容不等于旧 Python 对象在变更模型 layout 后仍可复用。

server receive pool 以 `DFKV_RDMA_RECV_CHUNK_BYTES` 惰性提交，累计不超过
`DFKV_RDMA_RECV_SEGMENT_SIZE`。预算仍按所有 rank/process 的 peak live +
pooled QP 规划：

```text
B_required >= Σ B_connection(actual class)
```

上线观察 committed/max/chunks/used/free/growth failures。hard budget 耗尽才拒绝
新连接；增大 bootstrap timeout 不会增加容量。

块大小公式仍用于确定 logical max，但无需把该最大值代入每条 QP：

**块大小取决于走哪条路径**——两条路径的分块规则不同：

| 路径 | 是否追加 binary SG 坐标 | 公式 | GLM-5.2 实测 |
|---|---|---|---|
| **原版 L2**（host 池） | 否，每对象一块连续内存 | `层数 × page_size × 每token每层字节 / sub` | 78×64×576 = **2,875,392 B (2.74 MiB)** |
| **L2-bypass**（device 直连） | 是，按 SGE 宽度切 | `min(sg段宽, 层数) × page_size × 每token每层字节` | 29×64×576 = **1,069,056 B (1.02 MiB)** |

- `每token每层字节` = MLA 取 `(kv_lora_rank + qk_rope_head_dim) × dtype字节`；GLM-5.2 fp8 = `(512+64)×1 = 576`
- `sub` = MLA 为 1（latent 单对象）、MHA 为 2（k/v 各一）
- `sg段宽` 以打开客户端后 `dfkv_max_sg_segs()` 返回的 active-transport
  runtime capability 为准；RDMA 当前为 `min(kMaxSge, HCA max_sge) − 1`
  （SGE0 让给 wire request prefix），TCP 则返回该 transport 的能力。禁止在
  connector/API 调用方硬编码 29。下表的 29 是本次实测客户端返回值。
- 该实测宽度下 78 层切成 3 段（29/29/20），最小段 20×36,864 =
  737,280 B——两个值均已逐字节实测吻合。

**与这些无关**（常见误解）：`BatchGet` 并发（放大的是块的**数量**）、上下文长度（1M 上下文只是页更多，
每页仍切出同样大小的块）。**会改变它的**：`--page-size`（线性）、
kv-cache dtype（fp8→bf16 翻倍）、模型 MLA 维度与层数，以及 runtime SG
capability；HCA `max_sge` 低于 dfkv 上限时会缩小宽度，高于上限则不会放大。

**换模型的 tuning 步骤**：
1. 按上表算出理论值（两条路径都算，取大者——同一集群可能两种都跑）
2. 起一轮真实负载，读服务端/客户端日志里的 `rdma: max block observed <N>B` 高水位
3. 取实测值的 2~4 倍设定，注意**必须同时覆盖原版 L2 路径的整页对象**
4. 复核服务端日志 `rdma conn: protocol=v2 declared=… control=… shared-slot=… qd=…` 确认生效

🔴 **设小后上层仍只看到 miss——这是最危险的部分。** 超声明的块被判 `kInvalid`，
而 `kInvalid` 被客户端健康计数刻意忽略，上层 `hits[i] != 1` 与“这页压根没缓存”
无法区分：不崩、不熔断。因此会打 `rdma: block …B exceeds the declared bound
…B` 告警（首次 + 每 1024 次），所以必须纳入日志告警。
典型踩法：照 L2-bypass 实测的 1.02 MiB 调到 2 MiB，切回原版 L2 后
2.74 MiB 的整页对象全部静默失效。

**注册期对象上限预检**：HiCache 的主机池注册和 vLLM 的 KV group 注册会从
`dfkv_max_block_bytes(client)` 读取 native client 的有效逻辑上限，按实际布局检查
每个对象，而不是复制环境变量解析或用整个内存池容量估算。HiCache 的独立
`temporal` / `convN` 组件分别检查；vLLM 的一个逻辑块需汇总其全部 SG segments。
对象恰好等于上限合法，超过上限则在启动/注册阶段给出 required/effective bytes
与配置提示。此检查不自动增大显式上限，也不修改 native 运行期的 `kInvalid` 契约。
连接器要求加载包含该查询接口的配套 `libdfkv.so`；缺失接口明确报错，不以旧库
猜测值继续。服务端会在 RDMA 探测回复里声明自己的 `--max-msg`；若配套
`libdfkv.so` 导出 `dfkv_server_max_block_bytes(client)`，预检会探测当前成员，取
client 上限与最小服务端上限中较小者作为有效上限，因此"对象大于服务端
`--max-msg`"同样在启动时报错，而不是运行期逐个 PUT 被 `kInvalid` 拒收、L3 静默失效。
老服务端不声明（返回 0），此时仍只有 client-local 上限。被 elide 的 vLLM client 在
首次真正创建时、提交 I/O 前执行相同检查。

> **服务端侧上限 `--max-msg`**：默认 64 MiB（与客户端 `DFKV_RDMA_MAX_PAYLOAD_BYTES` 默认相同；2.48 及以前为 32 MiB），即"客户端不声明时给多少"。
> 它同时是本服务端接受的**上限**：某条连接声明的块大小**高于**它会被**明确拒绝连接**并打日志，
> 而不是悄悄按小的开——后者会让客户端按自己声明的大小发包、打爆对端 recv buffer（RNR/QP 断）。
> 注意连接声明的是按对象大小分级的连接块（从 `DFKV_RDMA_CONNECTION_MIN_BLOCK_BYTES` 起），
> 不是 `DFKV_RDMA_MAX_BLOCK_BYTES`；大对象走 leased-PUT，超过 `--max-msg` 的逐个返回 `kInvalid`
> （服务端 `dfkv_rdma_leaseput_oversize_rejects_total`）。客户端会从探测回复得知服务端上限，
> 低于自身 `DFKV_RDMA_MAX_BLOCK_BYTES` 时每节点打一次 ERROR，并导出
> `dfkv_rdma_client_server_max_msg_below_bound_nodes`（建议对其 > 0 告警）。两边应设成同一个值。
> 大集群建议显式设定，否则服务端的内存预算完全由客户端决定，而客户端常由别的团队部署、版本不一。

> `rail_affinity=true` 在 native client 创建前把完整 `DFKV_RDMA_DEV` 收窄为
> 一条 primary 和默认 1 条 fallback。fallback 在轨列表上均匀错开，不取相邻轨（相邻轨
> 常是同一张卡的两个口或同一交换机，会一起坏）：8 轨 1 条 fallback 时 rank r 用 r 和
> r+4，N 条时间隔约 8/(N+1)。这样选是为了故障独立而非就近：fallback 可能在另一个
> CPU socket 上，走它的流量可能付出跨 socket 带宽。SGLang HiCache 与 vLLM 都使用
> SGLang/vLLM world-group 的 per-host `local_rank`；TP/DP/PCP/DCP/PP 是存储或
> 并行语义坐标，不能作为 HCA 序号。HiCache 在启用 affinity 却无法取得
> `world_group.local_rank` 时拒绝启动，不再静默退化到 `tp_rank=0` 单轨。
> `rail_affinity_fallbacks=0` 恢复严格 one-rank/one-rail；connector 设置
> `DFKV_RDMA_PRIMARY_DEV=<primary>` 和 `DFKV_RDMA_NUMA=0`。

### 1.3 wire 协议版本

当前 native TCP 与 RDMA 使用不同的显式 epoch：
- **TCP**：epoch 6，50-byte request prefix。
- **RDMA transport v2**：epoch 8；PUT 用 `WRITE_WITH_IMM` 写进 server 的
  receive slot 或租约，GET 由 client 按 server 给的授权 `RDMA_READ`。

两种 prefix 都携带 64-bit tenant hash + 128-bit object digest。旧 epoch 直接
拒绝而不解码；client/server 必须按 [DEPLOY.md](DEPLOY.md) §4e 的隔离 ring
方式切换，不能依赖 rolling 混跑兼容。唯一例外是 MDS 控制面：
`DFKV_MDS_ACCEPT_LEGACY=1` 可让 v2 MDS 以旧 epoch 帧服务 v1.x 节点/客户端的
注册与心跳（按 epoch 判别，status 按 v1 枚举顺序回声），**数据面仍严格拒绝**——
v1/v2 须分属不同 group，见 [DEPLOY.md](DEPLOY.md) §2b。

### 1.4 原生 namespace、对象 key 与 raw value

`dfkv_open_v2(&options)` receives one immutable, size-delimited construction
descriptor. It contains either static members or MDS discovery settings, the
connector-produced binary namespace bytes, batch concurrency, and optional
client registration identity. Unknown flags/version/short structs fail closed.
There are no post-open membership mutators, operator namespace aliases, or
geometry parameters. The namespace binds the exact runtime model identity and
connector raw-layout ID (`sglang-hicache/v3`, `vllm/v3`,
`lmcache/raw-v1`). 可调字段只有 `tenant_id`（默认 `default`）与
`model_revision`，走各连接器的 extra_config/config 键
（§2.2 / §3.4 / §4.5）——多租户隔离或模型版本滚动时显式分开
namespace；operator namespace alias 一律被拒绝（fail-closed）。HiCache 的
`model_revision` 必填（§2.2）。

**Key schema v3（HiCache 与 vLLM）。** namespace 只写模型、权重版本和 KV 格式
（tenant、model identity、`model_revision`、KV dtype、page/block 大小、
`key_schema=3` 及连接器的格式字段），不写任何计算拓扑（TP/DP/PP/PCP/DCP 规模）或
随 rank 变化的几何（每 rank 头数、层数、每块字节数）。对象 key 写"这个对象装的是页的
哪一份"，参考 Mooncake 的"页哈希 + 分片坐标 + 对象名"，但分片坐标带切分规模：

```
"DFKVPOOL\x03"
u32le(len(pool)) || pool
u32le(len(page_hash)) || page_hash
u32le(len(shard)) || shard            # 完整副本时 len=0
u32le(group)
u32le(len(component)) || component

shard = (u32le(len(axis)) || axis || u32le(a) || u32le(b))*，按 tp, pcp, dcp, pp, layers 顺序
  tp/pcp/dcp/pp: a = 切分份数(>=2), b = 本份序号
  layers:        [a, b) 为 PP stage 的绝对层号区间
```

每个 rank 都持有相同字节的对象（MLA latent、DSA indexer、MLA 草稿、DeepSeek V4
各侧池）分片坐标为空，所以只差计算拓扑的实例（TP8 的 PCP4/DPA2、PCP8/DPA1、
PCP1/DPA8，P 与 D）寻址同一对象。按头切分的对象（MHA/GQA K/V、KDA/Mamba 状态、
MHA 草稿）写 `tp(份数, 序号)`：份数必须写，否则 TP4 与 TP8 的同号 rank 对象等长、
内容不同。vLLM 的 GQA 在 KV 头数少于 TP 时，份数是不同头组的个数，同一头组在不同 TP
下 key 相同。vLLM 的 PCP/DCP 与 SGLang 的 DCP 按 token 切分，坐标保留。PP 写层区间而
不是 `pp_rank`，stage 边界相同的部署之间也共享。例外是 SGLang 的混合线性注意力模型
（KDA/Mamba，如 Kimi-K3.1）：主 KV 池是混合池里只含全注意力层的稠密子池，每个 stage 的
`start_layer` 都是 0，没有池给出 stage 的绝对层号，所以 PP 写 `pp(pp_size, pp_rank)`；
共享 tenant 的这类部署须用相同的 PP 层划分（`SGLANG_PP_LAYER_PARTITION`）。
其他模型若在 `pp_rank > 0` 的 stage 上主池报 `start_layer=0`（层号同样是 stage 内的，
如 SWA 混合模型的子池），插件拒绝生成会跨 stage 碰撞的 key：SGLang 调用 `on_host_pools_registered()` 时启动即报错，没有这个 hook 的 SGLang 在首次建 key 时报错；
`pp_share_boundaries` 遇到混合线性注意力模型同样拒绝启动。DP 不进任何 key。LMCache 仍用下述 v2
对象 key：

```
"DFKVPOOL\x02"
u32le(len(pool)) || pool
u32le(len(page_hash)) || page_hash
(u32le(size) || i32le(rank)) × [dp,tp,pcp,dcp,pp]
u32le(group)
u32le(len(component)) || component
```

v3 与 v2 的 namespace 和对象 key 不同，换用 v3 客户端即一次冷启动；旧对象不会被
读到，也不会被覆盖，由淘汰回收。

`pool`、`page_hash`、`component` 可含 NUL、分隔符与非 UTF-8 字节；它们不做
文本 decode/re-encode，也不经过 Python `hash()`。SG key 在上述完整 bytes 后
追加 `"DFKVSG\x02" || u32le(width) || u32le(group)`。namespace 是另一段独立
binary identity，不拼入对象 key。namespace 与对象 key 经确定性、长度分帧的
SHA-256，
截取 128 bit 作为 object digest。native `BlockKey` 另带 64-bit tenant hash：
canonical `DFKVNS\0\2` 取第一个 length-framed tenant field；其它或 malformed
namespace 以完整 namespace bytes 为 tenant identity，再计算
`SHA256("DFKVTENANT1" || u64le(len) || identity)[:8]`（big-endian）。
同一 tenant 的不同 object hash 相同 tenant field，不同 tenant 隔离。
members/MDS、transport、telemetry、容量等是 control metadata，不参与 identity。
value 是调用方原始字节，实际存储长度单独返回；没有几何或 dtype 守卫。

clean v2 C ABI 对每个 scalar key 传 `(const void *key, uint64_t key_len)`；
batch/SG 传一一对齐的 `(const void *const *keys, const uint64_t *key_lens)`。
ctypes caller 持有每段 key buffer、pointer array 与 length array 直至 native
调用返回。没有 C string/NUL 终止语义，也没有旧 key ABI fallback。

`dfkv_register_memory(client, base, size)` 返回 `0` 才表示 MR 注册成功，native
transport/KVClient 的任何失败都返回非零。vLLM 把失败作为启动错误抛出；
LMCache 对显式 RDMA arena 同样 fail-fast；HiCache 的可选预注册路径记录警告并
保留该区域为未注册状态，绝不把失败计作已注册。

namespace 或 key 不同就是**冷 miss**。相同 namespace+key 却使用不同 dtype、
page/chunk size、shape、层顺序或内存布局是**operator error**，不会被 dfkv
改写成安全 miss。此类 identity-bearing 变化必须进入 model/schema namespace
或对象 key。新格式不读旧 key、不双写旧格式。

### 1.5 连接器调优 env

| env | 默认 | 说明 |
|-----|------|------|
| `DFKV_CONNECTOR_ID` | — | 逻辑客户端 id，进指标 label |
| `DFKV_CONNECTOR_BATCH_MAX_KEYS` | 连接器各异（LMCache 512） | 单次 native 批量最大 key 数 |
| `DFKV_CONNECTOR_GET_PARALLELISM` | 连接器各异（LMCache 1） | 并发 batched-get 组数（=线程池 worker 数），提高可降 TTFT |
| `DFKV_CONNECTOR_ASSUME_EXISTS` | `0` | 跳过 load 前的 Exist 探测（省一次探测、换可能 miss；调试用） |
| `DFKV_TP_RANK` | — | 仅 vLLM connector：用作 `connector_id` 遥测 label 的 rank 后缀；写复制/缓存身份由 canonical key 决定，不受它影响 |
| `DFKV_CLIENT_NODE_DEDUP` | `0` | 客户端侧节点内 rendezvous 去重：同一主机上各进程**并发读同一 key 时由一个进程领头取数**，其余从共享内存拷贝，免重复 wire 往返。vLLM replicated-MLA 自动置 `1`；HiCache 默认关（`node_dedup=1` 显式开，原因见 `dfkv_hicache.py` 的默认值说明）；显式 `0` 可关 |
| `DFKV_CLIENT_NODE_DEDUP_GPU` | `0` | 上一条的 GPU（device-pointer）路径开关；vLLM replicated-MLA 在 host dedup 开启且未显式设置时自动 `1` |
| `DFKV_READ_SHARD_KEYS` | `16` | 每读分片的目标 key 数：把单节点的一组批量 GET（以及 RDMA 下的批量 PUT、SG PUT）切成多分片并发（少节点环/大 batch 集中单节点时突破 ~166 MB/s/conn 的单连接串行 drain 天花板；宽环上无感） |
| `DFKV_READ_MAX_CONNS` | `8` | 单节点读分片的并发连接上限（与上一条配对；`1` = 关闭分片） |
| `DFKV_FANOUT_THREADS` | `32` | 客户端批量操作 fan-out 线程池上限（clamp [1,1024]）；高并发引擎（callers × node-groups ≫ 32）不调会退化 caller-serial，per-call 延迟从 max(group) 变 sum(group) |

以上三条为 **native C 客户端**（`libdfkv.so`）knob，对 HiCache / LMCache / vLLM
三条接入路径同等生效；生产漂移排查时先看启动 config dump（全 knob 带来源打印）。

**客户端 env 的值格式与 WARN。** 数值写十进制非负整数（不带单位、符号、小数、指数），
开关写 `1` / `0`。客户端库（`libdfkv`）运行在宿主进程（推理引擎）里：写错的值**不会**
让它抛异常或退出，也**不改变**此前的解析结果；但宿主的 stderr 里现在会出现 WARN，每个
变量每进程最多一行，经库自己的 logger 输出（`DFKV_LOG=error` 可关），形如
`[WARN] dfkv: invalid DFKV_X='值': not a plain decimal number from A to B; using N, as
before. A later release will not accept this value.` 以后的版本会收紧这些写法，看到就
清理。最值得注意的几类（现在的结果与此前相同）：

| 写法 | 现在（与此前相同）的结果 | 应改成 |
|---|---|---|
| `DFKV_RDMA=off` / `FALSE` / `No` / 任意别的词 | **请求 RDMA**：只有小写 `0`、`false`、`no` 是关 | `0` |
| `DFKV_CLIENT_NODE_DEDUP=true` / `on` / `yes`（`_GPU`、`_LOG` 同） | **不开**：只有 `1` 是开 | `1` |
| `DFKV_CLIENT_PERNODE_STATS=off`、`DFKV_RDMA_BUSY_POLL=off` | **开**：只有以 `0` 开头的值是关 | `0` |
| 数字后带单位：`DFKV_PEER_COOLDOWN_MS=2s`、`DFKV_RDMA_CONNECT_MS=3s`、`DFKV_PEER_BAD_GRACE_MS=1e3` | 只取前面的数字（2 ms、3 ms、1 ms） | 完整的十进制数 |
| `DFKV_RDMA_OP_TIMEOUT_MS=abc`（非数字） | 读成 0：**没有单操作超时**；负数则是 5000 | `0` 或想要的毫秒数 |
| `DFKV_MDS_SHRINK_GUARD_PCT=abc` 或空串 | 读成 0：**关掉成员骤减/骤增保护**（空视图保护仍在） | `0`..`99` |
| `DFKV_RDMA_INLINE_PUT_MAX_BYTES=`（空串） | 关闭 inline PUT（这里空串不是“未设置”） | `0` 或删掉该行 |
| `DFKV_RETAIN_PRECHECK_MIN_HEADROOM_PCT=`（空串） | 读成 0，不是默认的 5 | 数字，或删掉该行 |
| `DFKV_RDMA_QP_BUDGET=`、`_WR_BUDGET=`、`_ENDPOINT_CACHE_MAX=`、`_REGISTERED_BYTES_BUDGET=`（空串） | 预算仍是默认值，但“已设置”本身会**关掉预算自动伸缩** | 给数字，或删掉该行 |
| 超出范围或非数字的其余数值项（`DFKV_TCP_POOL_*`、`DFKV_RDMA_RAIL_*`、`DFKV_READ_*`、`DFKV_NODE_DEDUP_*` 等） | 取默认值，或收敛到上限 | 范围内的数字 |

测试钩子 `DFKV_RDMA_TEST_*` 和字符串类变量（`DFKV_RDMA_DEV`、`DFKV_RDMA_RAIL_TIERS` 等，各有
自己的校验）不在此列。

### 1.6 可观测性（opt-in，全部不占数据路径）

三条路径共用同一套观测设施；差别只在**配置入口**：HiCache 插件支持 extra_config 键
**或** env（extra_config 优先），vLLM / LMCache 连接器的 telemetry **只认 env**。

| 层 | 打开方式 | 详见 |
|----|---------|------|
| **逐操作访问日志**（一行一 op：`<op>(<args>) : <result> <秒>`，如 `batch_get_auto_sg(20 keys) : hits=20/20, 1310720 bytes <0.007234>`；关 ≈100ns 空操作，开 = 异步落盘、热路径 ~µs） | `DFKV_ACCESS_LOG_ENABLED=1`、`DFKV_ACCESS_LOG_PATH`（空=stderr）、`DFKV_ACCESS_LOG_THRESHOLD_US`（只记 ≥N µs 的 op，0=全记）、`DFKV_ACCESS_LOG_MAX_BYTES`/`_BACKUP_COUNT`（滚动） | [access_log.md](access_log.md) |
| **车队指标 push（OTLP→Collector→Grafana）**：命中率/吞吐/op 延迟 + 逐 peer 延迟 | `DFKV_METRICS_ENABLED=1` + `OTEL_EXPORTER_OTLP_ENDPOINT=http://<collector>:4318`（默认 stdlib OTLP/HTTP JSON；`:4317` 只给显式 OTel SDK gRPC exporter）；可选 `DFKV_METRICS_EXPORTER`（`stdlib` 默认零依赖 / `otel`）、`DFKV_METRICS_EXPORT_INTERVAL_MS`（10000）、`DFKV_PROBE_INTERVAL_MS`（空闲也出逐 peer 延迟）、`DFKV_CLIENT_STATS_POLL_S`、`DFKV_PEER_LATENCY_POLL_S` | [METRICS.md](METRICS.md) §3.4、[deploy/observability/CONNECTOR-USAGE.md](../deploy/observability/CONNECTOR-USAGE.md) |
| **分布式追踪 push（OTLP /v1/traces→Jaeger/Tempo）**：慢请求/采样/失败 span | `DFKV_TRACING_ENABLED=1` + `OTEL_EXPORTER_OTLP_ENDPOINT=http://<collector>:4318`；`DFKV_TRACE_SLOW_REQUEST_MS`（1000，0=关）、`DFKV_TRACE_SAMPLE_PERCENT`（0）、`DFKV_TRACE_EXPORT_INTERVAL_MS`（5000）、`DFKV_TRACE_MAX_BUFFERED_SPANS`（2048） | [tracing.md](tracing.md) |
| **总开关** | `DFKV_TELEMETRY_ENABLED=1` = 同时打开 metrics + tracing（各自的显式开关优先） | — |

访问日志三条路径**同一套 env、同一行格式**，一处设置全体生效。多 DP rank 建议
`DFKV_ACCESS_LOG_PATH` 带 rank 后缀区分，或留 stderr 随引擎日志走。

### 1.7 这些**不是**客户端配置（常见混淆）

以下只设在 `dfkv_server` / 其 systemd unit 上，客户端设了**毫无作用**
（见 [ARCHITECTURE.md](ARCHITECTURE.md) §5–7）：

| flag / env | 侧 | 作用 |
|------------|----|------|
| `--store-engine=auto\|log` / `DFKV_STORE_ENGINE` | **server** | 盘上存储引擎，只有 log-structured engine；slab 与 file 已在 2.50 移除，选它们或目录里有它们的数据都拒绝启动 |
| `DFKV_RAM_TIER` / `DFKV_RAM_TIER_BYTES` | **server** | 写穿 RAM 热层 |
| `DFKV_SERVER_URING` | **server** | io_uring 异步 GET serve 路径 |
| `DFKV_SLAB_WRITE` | **server** | LSE 段 I/O 模式（默认 direct；`buffered` 为退出开关；名字沿用 slab 引擎时代） |
| `DFKV_READ_COALESCE` / `_RECUR_MS` / `_TIMEOUT_MS` | **server** | 读侧 convoy 合并 + RAM 晋升（见根 README "Recommended tuning"） |
| `DFKV_TENANT_QUOTAS_FILE` / `DFKV_TENANT_DEFAULT_QUOTA_BYTES` | **server** | immutable per-node tenant capacity admission；客户端不要设置 |
| `DFKV_TCP_FIRST_REQ_MS` / `DFKV_MDS_FIRST_REQ_MS` / `DFKV_METRICS_FIRST_REQ_MS` | **server / mds** | 各 listener 首请求 deadline（默认 30000ms，`0`=关）：deadline 内不发首个请求的连接被踢，防空连接堆积 |
| `DFKV_METRICS_MAX_CONNS` / `DFKV_MDS_MAX_CONNS` | **mds / metrics** | listener 并发连接上限（metrics 64、MDS 4096），防连接洪泛 |

部分节点带 RAM 层的车队对所有客户端**完全等价**。

受限 tenant 的超额 PUT 返回 `kQuotaExceeded`（上层看到普通 PUT failure，peer
不进入 I/O cooldown）；这与写入门/全盘压力的 `kCacheFull` 可由 server metrics
区分。quota 管理和 per-node sizing 见 [DEPLOY.md](DEPLOY.md) §3a。

---

## 2. SGLang HiCache 对接

把 `libdfkv.so` + `dfkv_hicache.py`（发布包内 `python/`，仓库源在 `integration/hicache/`）
放到 pod 可访问路径，免 fork、`dynamic` 侧载。
前提：GLM-5.1 = MLA（每页 KV ≈ 2.74 MiB 单对象、跨 TP 复制、仅 tp_rank0 写）。

### 2.1 环境注入

启动 `sglang serve` 前注入：

```bash
export PYTHONPATH=/userdata/dfkv:$PYTHONPATH
export DFKV_LIB=/userdata/dfkv/libdfkv.so
export DFKV_RDMA=1                       # 启用 RDMA 数据面（否则 TCP）
# 数据面设备；多轨用逗号列表，列出本机全部数据面 rail
export DFKV_RDMA_DEV=mlx5_0,mlx5_1
export DFKV_RDMA_NUMA=1                   # 可选：多 NUMA 大机 NUMA 选轨（§1.2）
export DFKV_RDMA_MAX_PAYLOAD_BYTES=67108864  # 总 payload 上限，不会代替下面的对象声明
export DFKV_RDMA_MAX_BLOCK_BYTES=67108864    # 按最大实际对象配置；默认仅4MiB
# DFKV_RDMA_DEPTH 可按容量分别设置；握手自动取两侧最小安全窗口
```

> ⚠️ 只列本机实际 up 的口：并非每台主机的所有轨都 up，按本机实际情况列全。

传输相关 env 亦可走 extra_config（构造 `dfkv_client_options_v2` 前解析，
extra_config 优先）：`"rdma_depth":K`、`"require_rdma":1`、`"rdma_numa":1`。
HiCache 未给 `rdma_depth` 时取 env `DFKV_RDMA_DEPTH`，两者都没有则为 1（不是原生
默认的 4）。`rdma_numa`、`require_rdma` 等开关按同一真值规则解析：`""`、`0`、
`false`、`no`、`off` 为关，所以 `"rdma_numa":"0"` 是关。

启动时校验 extra_config：与 `model_revision`、`tenant_id`、`kv_cache_dtype`、
`prefill_cp_storage_layout`、`bind_runtime_layout` 只差一两个字符的未知键（如
`modle_revision`）直接拒绝启动，否则它不被读取、默认值生效，本应区分的实例会共用
key；整数键（`page_size`、`layer_num`、`dtype_tag`、`head_num`、`head_dim`、
`dp_size`、`mds_poll_ms`、`batch_concurrency`、`rdma_depth`）不是整数时拒绝启动并
指明键名（dtype 名称写在 `kv_cache_dtype`）。显式给了 `page_size` 时，注册主 host
pool 会核对它等于 pool 的页大小（即 SGLang `--page-size`）或 DCP 下的逻辑页
（`page_size × dcp_size`），否则拒绝并给出两个数。

### 2.2 SGLang 启动 + 后端配置

在同一进程内卸载或更换后端时，先停止向旧实例派发请求，等前台调用结束后再显式调用
`DfkvHiCache.close()`。首次调用负责清理，后续调用（包括并发调用）直接返回。
若首次清理被中断，后续调用不会重试，未释放的句柄可能保留到进程退出。
关闭期间丢弃的续租任务按 Key 计入 `dfkv_hicache_renew_dropped_keys_total`，
因关闭而跳过的统计采集不会计为失败。

**关闭等待没有时间上限。** 为避免后台线程访问已释放的客户端句柄，插件会等在途续租
和统计快照读取完成后再释放句柄。统计线程超过 2 秒仍未退出时只会记录警告，随后继续等待。
如果原生调用一直不返回，执行清理的线程也会一直阻塞。仅释放实例引用时，垃圾回收可能在
调度线程上触发 `__del__()`，从而阻塞该线程。若最后一个引用由后台工作线程释放，句柄会在
该线程的回调结束后释放。

**方案 A — MDS 动态发现（推荐）**：配 `mds_endpoints` + `mds_group`；插件把
发现参数放入 `dfkv_client_options_v2`，`dfkv_open_v2` 成功后自动轮询 MDS，
成员放置内容 epoch 变化时重建环，无需重启；epoch 不是 etcd revision。

```bash
sglang serve ... \
  --enable-hierarchical-cache --hicache-write-policy write_through \
  --hicache-mem-layout page_first_direct --hicache-io-backend direct \
  --hicache-storage-prefetch-policy timeout \
  --hicache-ratio 2 --hicache-size 0 \
  --hicache-storage-backend dynamic \
  --hicache-storage-backend-extra-config '{
    "backend_name":"dfkv","module_path":"dfkv_hicache","class_name":"DfkvHiCache",
    "interface_v1":1,
    "mds_endpoints":"10.0.0.1:9400,10.0.0.2:9400",
    "mds_group":"default" }'
```

#### DeepSeek-V4.1-Flash 预览镜像

该模型需要支持它的 SGLang 预览镜像，不要用普通发行版的能力替代验证。
已核对的镜像为 `lmsysorg/sglang:dev-dsv41`，
digest `sha256:e56358a68b06427362283c8c8a9d7d706448082ae53098ea1131b5d51aa1fd62`，
引擎版本 `0.0.0.dev1+ge087e662b`。
基础启动参数按
[官方cookbook](https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1#docker)
选择；不要自行覆盖模型自动选择的 attention/MoE backend。

- HiCache 使用 `--hicache-ratio 2 --hicache-size 0`；此模型的混合池拒绝正的
  `--hicache-size`。此预览版通用 `--hicache-size` 单位是十进制 GB（10^9字节），不是字节或GiB。
- 使用 `page_first_direct` + `direct`、`write_through`、dynamic 后端及
  `"interface_v1":1`。正确性基准用 `wait_complete`，不把来不及加载的前缀
  当作已使用的 L3 命中。
- `DFKV_RDMA_DEV` 必须按部署实际数据网络明确设置。能注册 MR、能访问 MDS
  或显示 `transport=rdma` 不代表已选中的端口能传输到目标 server。
- 长前缀并发回载可对照 extra-config `"rdma_depth":1` 与 `"rdma_depth":8`，
  同时保持输入、缓存布局与服务端配置不变；较大depth增加在途资源需求，
  只在实际冷热配对结果支持时采用，不将单机收益外推为全局默认值。
- 必须同时检查 `DFKV_RDMA_MAX_BLOCK_BYTES` 与 payload/server 上限。
  该模型的 SWA 对象可以超过默认4MiB；仅提高 `MAX_PAYLOAD_BYTES` 不会提高
  对象声明。超过声明会返回 `kInvalid`，上层可能表现为缓存失败而不是推理报错。
- 主 `kv` 池是逻辑 marker；真实内容在 `swa`、`deepseek_v4_c1`、
  `deepseek_v4_c1_indexer`、`deepseek_v4_c2`、`deepseek_v4_c2_indexer`
  等 v2 侧池。必须核对侧池写入及回载，不能只看 marker 存在。
- 当前预览版 L3 不支持 DCP>1；先使用 TP/EP 基线。DSpark 要单独验证，
  不同草稿/池布局配置使用不同 `model_revision`，不混用历史原始KV对象。

冷热测量必须使用相同输入、生成参数、并发和样本数。冷轮要求实际 PUT、
零 GET；热轮清空 GPU/host 两级缓存或重启引擎，要求实际 GET 和 storage-tier
命中。`cache_salt` 在该预览版只隔离本地树及事件，不隔离外部 L3 对象；
新冷轮应使用新 `model_revision` 或首个哈希页不同的输入，禁止清理共享存量数据。
写回是异步的，测量前应等待其完成。短输入下 L3 的加载成本可能抵消重算收益，
不要从长前缀结果外推。

**方案 B — 静态成员表（遗留）**：无 MDS 时用 `members` 字段，节点增减需重启 SGLang：

```json
"members":"n57=192.168.1.57:28001,n58=192.168.1.58:28001"
```

（其余字段同方案 A，去掉 `mds_endpoints`/`mds_group`。）

**extra_config 全部键**（源 `dfkv_hicache.py`）：`interface_v1`（必填）、
`mds_endpoints`/`mds_group`（默认 `default`）/`mds_poll_ms`（3000）或 `members`、
`pcp_size`/`pcp_rank`、`dcp_size`/`dcp_rank`、`layer_num`（仅 L2-bypass 的 SG
分组控制，不进 namespace/value）、`lib_path`、`batch_concurrency`、
`rdma_depth`/`require_rdma`/`rdma_numa`、`rail_affinity`/
`rail_affinity_fallbacks`、`prefill_cp_storage_layout`（MLA attention-CP 必须显式
声明；当前仅接受可执行的`replicated`，`sharded`拒绝启动），canonical namespace
的可配键 `tenant_id`（默认 `default`）、`model_revision`（**必填**，命名约定
`<模型>-<量化>-<权重版本>`，不写并行形态），以及 `page_size`（默认 64）、
`kv_cache_dtype`——这些进 canonical namespace，改动即换 namespace（一次冷缓存）。
`dtype_tag`/`head_num`/`head_dim`/`dp_size` 仍被接受但不进身份（key schema v3）；
`bind_runtime_layout` 恒为开启，设为 false 拒绝启动（见 §2.2 末尾）；
`node_dedup`（对应 env `DFKV_CLIENT_NODE_DEDUP`，见 §1.5）、
`backup_exist_gate`（save 前的 exist 探测门）、
`client_stats_poll_s`（10s，`0`=关）、
访问日志/telemetry 键（`access_log`、`access_log_path`、`metrics`、`tracing`、
`otlp_endpoint`、`trace_slow_request_ms`、`trace_sample_percent` 等，env 同义项见
§1.6）。`model_name` 由 SGLang runtime 的 `HiCacheStorageConfig` 提供，
不是 extra_config 键。

extra_config 没给的坐标轴，插件从 SGLang 已初始化的 parallel context 读取
（PCP=`attn_cp_*`，DCP=`attn_dcp_*`，以及 MLA 写入者选举用的 `attn_tp_rank`）。
读不到 parallel context 时不再默默按 `0/1` 处理。坐标改取 `HiCacheStorageConfig`
里携带的字段（同一轴的 size 和 rank 都在才用）：PCP 取 `attn_cp_size`/`attn_cp_rank`
（SGLang 总会传），DCP 取 `dcp_size`/`dcp_rank`（带 DCP 的构建会传）；MLA 写入者按
`tp_rank` 选举。每个这样创建的存储后端打一条 WARNING 说明各坐标的来源，指标
`dfkv_hicache_parallel_context_fallbacks_total` 记 1。由此 PCP 大于 1 的 MLA 模型
需要在 extra_config 显式给出 `prefill_cp_storage_layout`，否则拒绝启动（与坐标取自
parallel context 时相同）。`HiCacheStorageConfig` 也没有 DCP 字段时：

- 这个 SGLang 构建根本没有 parallel context 接口（旧版本）：DCP 为 `0/1`（这类构建
  没有 DCP）。
- 接口存在但读取失败（parallel 状态还没初始化，或字段形态变了；读字段时抛错也算）：
  DCP 坐标无从得知，后端拒绝创建并报错，除非 extra_config 显式给出
  `dcp_size`/`dcp_rank`。按 `0/1` 存取会让一个 rank 把别的 rank 的 KV 当成自己的
  读进来，尺寸相同，读校验发现不了。
- 注册 host pool 时交叉校验：pool 自己声明的 `dcp_size` 大于 1 而与插件解析出的
  `dcp_size` 不一致时，注册报错。

`pcp_size`/`dcp_size` 默认 `1`，此时对应 rank 固定为 `0`。任一 size
大于 `1` 时必须显式提供 `0 <= rank < size`；size/rank 不是整数、越界或缺失
都会在打开 dfkv client 前拒绝启动。DCP 对象和非复制的 CP 对象（`per_cp_rank`，即
layer split）在 key 里保留 `pcp`/`dcp`（份数, 序号）。对于 SGLang 明确部署为完整复制
的 MLA Prefill-CP，必须配置 `"prefill_cp_storage_layout":"replicated"`：这些对象
不带 CP 坐标（与 PCP1 实例同 key），writer 仍只选 `pcp_rank=0`。该模式与 DCP 或
`enable_dsa_cache_layer_split` 不兼容；未知/分片布局 fail closed。

**跨并行形态共享（key schema v3）。** 同一模型、同一 `model_revision`、`tenant_id`、
KV dtype、page size 的实例，不论 TP/PCP/DPA/PP 形态，副本对象（MLA 主 KV、DSA
indexer、MLA 草稿、DeepSeek V4 侧池）共用 key，例如 TP8 的 PCP4/DPA2、PCP8/DPA1、
PCP1/DPA8 互相读写，P 与 D 也一样；writer 选举不变（每个 attention-TP 组、PCP rank 0
写一份）。按头切分的池（KDA/Mamba 状态、MHA K/V）只在切分份数相同的实例之间共享；
混合模型（Kimi K3/K3.1、GLM-5.3-Flash）跨 TP 时这些池 miss，恢复按各池命中取最小，
所以整体 miss，不会读错。PP 实例的对象带 stage 的绝对层区间（取自主 host pool 的
`start_layer` 与目标层数，缺失时拒绝），只与层区间相同的 stage 共享。另外须满足：
共享 host 形态对象的实例 `--hicache-mem-layout` 相同（布局 tag 不同即 miss；L2-bypass
的 device 形态对象不看 host 布局），草稿结构（类名、层数）不同的实例只是草稿 miss。

**跨 PP 规模共享（`pp_share_boundaries`，默认关）。** 默认情况下，PP stage 的对象按
stage 层区间存放，PP 规模不同（PP1/PP2/PP4）的实例层区间不同，互相 miss。配置
`"pp_share_boundaries":[0,19,38,39,58,78]`（模型的层边界：首项 0，末项为模型目标层数）
后，每页按相邻边界切成几个对象，在页内原地切分、不拷贝；key 带该段的绝对层区间
（一段即整模型时不带，与未配置的 PP1 相同）。一页的各段都在才算命中。

- 本进程的层区间（PP stage，没有 PP 时为整模型）两端都必须是边界，否则启动报错；
  没有 PP 时，主池目标层数必须等于末项。
- 恰好是一段的 stage，key 与未配置的同一 stage 逐字节相同。SGLang 默认切分把余数
  层给最后几个 stage：78 层 PP2 为 0/39/78，PP4 为 0/19/38/58/78。所以 PP1 配
  `[0,39,78]` 即与未配置的 PP2 实例共享；要让 PP1、PP2、PP4 三者共享，取并集
  `[0,19,38,39,58,78]`，PP2/PP4 实例也配同一列表。`SGLANG_PP_LAYER_PARTITION`
  自定义切分时按实际边界写。
- 同一 `model_revision` 的实例用同一列表；列表不同只会 miss，不会读错。
- 限制，不满足即启动报错：`--hicache-mem-layout page_first_direct`（`page_first`
  一页内按 token 交错，切不出整层）；只支持每页一个对象的池（MLA 主 KV、DSA
  indexer 等副本池；MHA K/V、Mamba/KDA 状态池不支持）；不支持 L2-bypass；不支持逐页
  拷贝的 `set`/`get`。融合在主池末尾的 MTP 草稿层归模型最后一段；DSA indexer 只含
  full 层，每段至少要有一层。
- 代价：每页对象数等于本进程的段数，存在性探测与读写的对象数相应增加，单个对象更小。

#### 多模型/多租户配置（对应 §5 四维度）

分组按最关心配置写：

| 维度 | 配置位点 | 示例 |
|---|---|---|
| ① Group | `mds_group` extra_config | `"mds_group":"glm-prod"` |
| ③ tenant_id | `tenant_id` extra_config | `"tenant_id":"prod-chat"` |
| ④ model_name | SGLang `--served-model-name`（或 `--model-path` 解析而来） | `--served-model-name glm-5.2` |
| ④ model_revision | `model_revision` extra_config（必填） | `"model_revision":"glm-5.3-nvfp4-v1"` |

生产双业务线共环配置示例（同模型一权、两 tenant）：

```bash
sglang serve /models/glm-5.2-nvfp4 --served-model-name glm-5.2 \
  ... \
  --hicache-storage-backend-extra-config '{
    "backend_name":"dfkv","module_path":"dfkv_hicache","class_name":"DfkvHiCache",
    "interface_v1":1,
    "mds_endpoints":"10.201.3.10:28150,10.201.3.11:28150",
    "mds_group":"glm-prod",
    "tenant_id":"prod-chat",
    "model_revision":"nvfp4-2026-08"}'
```

权重或量化变化**必须换 `model_revision`**：namespace 不再带层数、头数等几何，
同 served name、同 revision 即被当作同一份权重。并行形态（TP/PCP/DPA/PP）不要写进
revision，否则同一模型的不同形态无法共享。

**哪些不一致会被自动挡住，哪些不会。** namespace 带 model_name（SGLang 传入，含
dtype 后缀；unified 布局时含其 storage format tag）、`model_revision`、
`kv_cache_dtype`、`page_size`、`key_schema`；对象 key 带 pool（含格式标签）、分片坐标
和组件。读取一律按字节长度精确匹配（host 读要求长度相等，device 读要求每组读满），所以：

- 只会变成冷 miss（安全）：page_size 不同（页哈希和对象大小都变）、层数或每层宽度
  不同、kv dtype 字节宽度不同（如 bf16 与 fp8）、按头切分的份数不同、PP 层区间不同、
  host pool 布局或 pool 类不同（格式标签）。
- 会被当成命中、读进错误字节：同一 served name、同一 `model_revision` 换了权重或权重
  量化；同宽度的 kv dtype（fp8 e4m3 与 e5m2）且 pool 只报存储类型（见下）。

权重和量化只能靠 `model_revision`：连接器从 HiCache 接口拿不到权重身份。pool 的字节
格式由 `bind_runtime_layout` 绑定（key schema v3 恒为开启）：排列某个对象
的 pool 算出一个标签，写进该对象 key 的 pool 字段；格式不同的读者因此 miss。哪个 pool
给哪种 key 打标签：host 形态的 key（裸对象 key）用 host pool 的类名、`layout`、`dtype`
和每页对象数；device 形态的 key（L2-bypass 的 SG 对象，按 device pool 排列）用 device
pool 的类名、`dtype`，主 KV 另加每 token 的 stride 和层数。device pool 没有布局可选，
所以只在 host 布局上不同的实例仍共享 device 形态的对象；类名不同（同行宽、不同打包）则
不共享。只有其中一种 pool 的（device-only sidecar、draft、只有 host 的侧池）两种形态
都用那一个。host pool 缺 `layout` 或 `dtype`、device pool 缺 `dtype` 时，每个 pool 打
一条 WARNING 说明缺哪个字段。草稿 pool 的标签另含草稿 pool 类名与层数。SGLang 升级若
改了 pool 类名，是一次冷启动。同名 pool 以另一种格式再次注册时报错（先前只是逻辑锚点
的除外）。限制：pool 的 `dtype` 若是存储类型（如以 uint8 存
fp8）而非 KV 的元素类型，同宽度的 fp8 变体分不出，仍需在 extra_config 写
`kv_cache_dtype` 或换 `model_revision`；在注册 pool 之前构造 key 会报错。

对象大小不同的情形虽然只会 miss，但节点对已存在的 key 不接受覆盖（PUT 已有 key 不改其
值），备份前的存在检查又会把它当作已存，所以这个 key 会一直 miss、一直重算。连接器读到
原生 `DFKV_ST_LENGTH_MISMATCH`（存储值比精确读短，或比目的缓冲长；只在客户端确知存储
长度时给出）或 device 读到短于目的缓冲的命中时，把该 key 记入一个有界集合。下一次备份
先按本进程要写的大小再精确读一次：仍是长度不符才 REMOVE 再 PUT，已改对、已不存在或读
不到的不删。`DFKV_ST_INVALID` 不算证据（本进程的块上限、坏缓冲、节点拒绝都会给它），
永不触发删除。每个 key 每个进程只改写一次，之后同一 key 再读到长度不符只计数；每个存储
后端第一次遇到时打一条 WARNING。计数器是 `dfkv_hicache_length_mismatch_keys_total`。
它持续上涨说明两种对象大小的实例共享了同一组 key（例如同一 revision 下权重或草稿配置
不同），彼此覆盖对方的对象：给它们不同的 `model_revision`。同理，改变对象大小的滚动
升级若不换 `model_revision`，新旧实例在升级期间会互相删除对方的对象（每个 key 每个
进程一次），而不只是 miss。

### 2.3 HiCache 关键 flag

| flag | 推荐 | 说明 |
|---|---|---|
| `--hicache-storage-backend dynamic` | 必填 | 侧载 dfkv 插件，免 fork SGLang |
| `--hicache-io-backend direct` | `direct` | GPU与host之间的复制后端；不决定dfkv server的磁盘I/O模式 |
| `--hicache-mem-layout page_first_direct` | `page_first_direct` | 配合 direct 后端的内存布局 |
| `--hicache-write-policy write_through` | `write_through` | GPU页写穿到host；L3备份由独立异步队列完成，须另验PUT完成 |
| `--hicache-storage-prefetch-policy timeout` | `timeout` | prefetch 用 timeout 策略（比 best_effort 更安全的杠杆） |
| `--hicache-size <GB>` / `--hicache-ratio` | 优先按模型支持的ratio配置 | 此预览版size按10^9字节/GB换算，0表示按ratio计算；混合池模型可能禁止正size。容量约束以当前引擎实现为准 |

### 2.4 必知项与陷阱

- **`interface_v1:1` 必填**，插件 `__init__` 强校验：缺失即 `raise ValueError` 启动失败。
  原因——对 `dynamic` 后端，SGLang 仅在 `interface_v1` 为真时才走零拷贝
  `batch_set_v1/get_v1`；否则退回 generic `set/get`。dfkv 的 generic 路径
  已实现，但相比 `interface_v1` 多一次 host 中间拷贝；且 MLA 模型下 generic
  路径每个 rank 都会重复写同一页（无 `backup_skip` 单写者判定）。强制
  `interface_v1` 是为了**拒绝静默降级**——早期版本 generic 还是未实现的桩
  （线上踩过：launch 脚本漏配，14GB 写入但 prefetch 全 miss）；如今虽已
  实现，漏配仍会静默带来多一次拷贝与 MLA 重复写，插件仍 fail fast。
  `interface_v1:1` 下 GET
  payload 经 RDMA 直落 HiCache 宿主页（client 零拷贝）；server O_DIRECT /
  io_uring 直读入注册 buffer，RDMA v2 以 one-sided WRITE 直落 client 目标
  MR，无 payload memcpy。
- MLA 下插件自动单对象、无 rank 后缀、`backup_skip`（仅 tp_rank0 写）。decode 共享前缀配同 members。
- 多池模型的侧池：每页只有一个对象的 host pool，只在 MLA 模型下按 TP 复制（共享 key、
  单一写入者）；非 MLA 模型的单对象侧池（如稀疏注意力的 index-K pool，index head 按
  TP 切分）按 rank 存储，每个 rank 都写。
- **多池模型**（Mamba/SWA/DeepSeek-V4）用 v2 PoolTransfer 接口（插件已实现）。
  部分 DeepSeek-V4 等引擎的主 `kv` 是无数据 LogicalHostPool（`get_page_buffer_meta→None`）：
  插件写入单字节 marker 锚定前缀；v1/v2 实际主池读取也通过 native GET 读取 marker，刷新读最近性。
  每个子对象使用独立目标字节，缺失 marker 按 miss 返回，不再无条件报告成功；EXISTS 探测不更新读顺序。
  实际 KV 数据仍走 v2 侧池。普通 MLA/DSA 的主 `kv` 可以是真实物理池；必须按运行时布局核对，不能将所有 DSA 都当作 marker。
- **Mamba＋DSA 混合模型必须同时注册 `KV`、`MAMBA`、`INDEXER`。**
  只恢复 latent 与 recurrent state、遗漏历史 indexer 数据，会出现“所有已请求
  对象均命中，但长提示答案错误”；不能通过增加生成长度或把命中计数当作正确性
  来跳过检查。SGLang 的普通 DSA 路径正确注册 sidecar，不代表混合路径也已注册。
  对尚缺该接线的引擎，随包提供
  [混合 DSA indexer 修复补丁](../integration/hicache/patches/sglang-hybrid-mamba-dsa-indexer.patch)。
  它补齐 host-pool entry 与 `SidecarPoolSpec`，并让 MLA 宿主页使用设备池实际
  `kv_cache_dim`，避免带缩放布局被默认维度截断；不改变 dfkv value/wire 格式。
  当前补丁针对官方 `lmsysorg/sglang:glm-5.3-flash` 的
  `0.0.0.dev1+gf609d677b` 构建，镜像 digest 为
  `sha256:a2c0f7d4d9ebce97a2707c5415081d284d741db1033a1008a955453b9b5255bf`。
  目标文件是 `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py`，
  原始 SHA256 为 `6689d642d7868e66a34cd95ef09e5d710ef6f40fd053ca2f1f7d04afe99223ff`。
  先核对源文件，再严格检查和应用补丁；禁止用 fuzzy apply 跨版本套用。
  例如在该镜像内将 dfkv 仓库挂载到 `/dfkv` 后：

  ```bash
  git -C /sgl-workspace/sglang apply --check \
    /dfkv/integration/hicache/patches/sglang-hybrid-mamba-dsa-indexer.patch
  git -C /sgl-workspace/sglang apply \
    /dfkv/integration/hicache/patches/sglang-hybrid-mamba-dsa-indexer.patch
  python3 /dfkv/integration/hicache/tests/gpu_hybrid_state_roundtrip.py \
    --include-scaled-mla
  ```

  [GPU 状态回归](../integration/hicache/tests/gpu_hybrid_state_roundtrip.py)使用真实池、
  分配器和 CUDA 传输：卸载后改写全部设备字节，再恢复到不同槽位，逐字节验证
  KV、INDEXER、temporal 与 conv 状态。它不加载模型权重，也不代替整模型、
  多 rank、L3 或完整进程重启验收。部署时必须记录补丁和派生镜像身份，
  启动池描述须包含 `INDEXER`；使用新的 `model_revision`，不能复用曾遗漏
  indexer 或截断状态的旧缓存。其它引擎版本应重新核对接口与状态恢复，不能
  从此目标构建外推适用性。
- **identity/layout 必须协同发布。** namespace 使用 SGLang runtime 给出的精确
  `model_name` + `sglang-hicache/raw-v1`；同一模型的 pool/hash/并行坐标/component
  进入 canonical object key。dfkv value 只有 raw bytes，不会检查 page size、
  dtype、shape 或层顺序。若这些布局在同一 `model_name` 下发生变化，先在代码中
  bump source-controlled raw-layout ID，再同时发布所有 writer/reader，并接受一次
  冷缓存。namespace/key 不一致只会 cold miss；相同 namespace+key 下布局不一致
  是 type-safety violation。
- **block hash 是 SGLang C++ native SHA256，无需 `PYTHONHASHSEED`。** SGLang
  `radix_cache.hash_page()` → `get_native_hash()` → `hash_binding.cpp` 的 C++
  SHA256 实现，`page_hash` 传入 dfkv 时已是确定性 hex string，不经过 Python
  `hash()`。跨进程/跨实例 block hash 天然一致，`PYTHONHASHSEED=0` 无需设置（设了
  无害但不参与身份契约）。这与 vLLM 连接器（§3.1）的硬门禁不同——HiCache 没有
  `builtin` 选项，SGLang 的 page hash 始终是 SHA256。v1 时代部分部署沿用的
  `PYTHONHASHSEED=0` 是 vLLM `builtin` 算法的历史遗留，HiCache 路径从未需要。
- **客户端指标（pull）**：插件自动在 SGLang 自带 `/metrics` 上暴露
  `dfkv_client_*{tp_rank}`（set/get 量、命中、IO 错误、peer 熔断切换、延迟直方图）。
  后台轮询线程读 C 客户端快照，间隔 extra_config `client_stats_poll_s`（默认 10s，
  `DFKV_CLIENT_STATS_POLL_S` 兜底，`0`=关）。全指标见 [METRICS.md](METRICS.md) §3.3。
- push 指标 / 追踪 / 访问日志：见 §1.6（HiCache 走 extra_config `"metrics":1,"otlp_endpoint":...`
  或 env 均可）。

### 2.5 验证

在**一个受控 SGLang 副本**上切 `dynamic` 后端，发共享长前缀请求看命中上涨，确认后推广：
- SGLang `--enable-cache-report` 的 HiCache storage hit/miss、TTFT。
- server 侧 `dfkvctl stat --all --mds <eps> --group <g>` 或 `/metrics` 看 get 命中、写入量
  （见 [DEPLOY.md](DEPLOY.md) §监控）。
- 回滚：`--hicache-storage-backend` 改回原后端（mooncake 等）重启该副本，与 dfkv 解耦。

### 2.6 HiCache 特性边界

以下是 HiCache 的实际适用范围，不能照搬 vLLM 连接器的数据形状或旧 RDMA
路径经验：

- **stock host L2 不用 SG；L2-bypass 使用 SG。** host MLA 每页已是一个连续
  packed-latent 对象，无需合并。device-direct pool 是 layer-first，§2.7 会按
  有效 SGE 宽度拆成带 binary SG width/group 坐标的对象。
- **io_uring async GET（server 侧）。** 构建启用 `DFKV_WITH_URING` 时默认开，
  `DFKV_SERVER_URING=0` 才关闭；多连接场景实测 neutral，少连接深 pipeline
  约 +6%，失败自动回同步并有指标。
- **`DFKV_RDMA_DEPTH` — 两侧无需强制相等。** 握手取最小值，按共享 segment
  容量和连接 fan-out 分别配置即可。
- **HiCache 命中/吞吐/延迟与 client 注册指标**已内置，无需额外动作。
- **Decode context parallel（DCP）下的 L3。** 带 DCP L3 门禁的 SGLang 构建，
  在 `--dcp-size > 1` 时只接受类上声明 `supports_dcp_storage = True` 的
  `dynamic` 后端；`DfkvHiCache` 已声明。DCP 下 SGLang 以
  `page_size × dcp_size` 个 slot 为一个逻辑页寻址 host pool（每个 DCP rank 一个物理页），
  插件注册 pool 时按整个逻辑页探测布局；对象 key 带 DCP 坐标，MLA 每个 DCP 分片
  选一个写入者：分片 d 由 attention-TP rank d 写。这要求 DCP rank 等于 attention-TP
  rank 对 DCP 宽度取模（SGLang 的 DCP 组是 TP 组的连续切片）；坐标不满足时插件拒绝
  启动，否则会有分片没人写、永远不命中。不带该门禁的 SGLang 忽略此声明，非 DCP 部署的 key 与读写不变。
  端到端仍需在 DCP 实例上按 §2.5 验证命中与输出一致。
- **client keepalive 默认开启。** `DFKV_RDMA_KEEPALIVE_MS` 默认 `15000`，每
  15 秒探测 idle pool 中的 QP。进程退出后探测自然停止，server 仍可在
  `DFKV_RDMA_IDLE_MS` 后回收 receive-segment lease。server 的
  `DFKV_RDMA_IDLE_MS` 至少要是 keepalive interval 的 3 倍（默认 600000 对
  15000）：只差一拍时 client 被限流或暂停一下，server 就会回收一条 client 还
  在池里的 QP，下一次用到它的操作要等 RC 重试耗尽（实测约 3.7 s）才重连。
  `DFKV_RDMA_KEEPALIVE_MS=0` 关掉保活后，server 每次空闲回收、每次重启之后
  client 第一次用到池里对应的 QP 都要付这 3.7 s。

#### GLM-5.2-NVFP4 实测（2026-08-09）

95,000-token 请求，8 个 attention-CP rank、8 条物理 rail、完整 L3 命中：

- API 返回 `cached_tokens=94,976`，server 读取 42.40 GB，RDMA completion
  error 增量为 0。
- 插件自身指标每 rank：主 KV 4.267 GB / 0.13–0.18 s，side pool
  0.978 GB / 0.034–0.041 s。dfkv 数据路径已低于 0.22 s/rank；API 端到端
  波动主要来自 SGLang 的恢复 prefill、rank barrier/JIT，而不是存储拉取。
- `DFKV_READ_MAX_CONNS=16` 在 8 rank 单机上形成最多 128 条并发 data QP，
  端到端反而从 3.61 s 退化到 44.94 s；保持默认 8。吞吐靠 rank-to-rail
  隔离和默认 8-way fanout，不能无限加连接。
- 不要为 attention-CP rank 打开 native
  `DFKV_CLIENT_NODE_DEDUP_GPU`：各 rank 的 page hash 可以相同，但目标 KV
  payload 是 rank-local shard。实测打开后仅恢复 32,768/94,976 tokens，
  请求退化至 61–87 s。SGLang 并发请求去重只使用
  `SGLANG_HICACHE_L2_BYPASS_DEDUP` 的框架级语义。

#### 标准 L2 idle-tail 修复（2026-08-10）

server `DFKV_RDMA_IDLE_MS=30000`、client 未开 keepalive 时，45 秒空闲后的
4×100K-token L3 GET 每 rank 产生 12–17 次
`dfkv_rdma_client_stale_pool_retries_total`，单次 `batch_get` 最慢
3.779 s，TTFT 均值 18.313 s、吞吐 20,989 tok/s；completion timeout 与 rail
error 均为 0，排除了 SSD/IB 带宽不足。

client 设置 `DFKV_RDMA_KEEPALIVE_MS=10000` 后，同样 45 秒空闲窗口内 keepalive
保住所有 live QP；随后 GET 的 stale retry/new connection 增量均为 0，
`batch_get` 最慢 78.992 ms、TTFT 均值 4.595 s、吞吐 65,008 tok/s。对应
Prometheus 指标为 `dfkv_rdma_client_keepalive_{attempts,successes,failures}_total`
（connector pull 端附加 `tp_rank`，OTLP 中映射为
`dfkv_connector_rdma_keepalive_*_total`）。

该配置下继续增加 client/server fanout 没有存储侧收益；优化重点应转向
SGLang engine 的恢复 prefill 和跨 rank 同步。


---

### 2.7 L2-bypass（L1↔L3 device 直连，绕过 host 池）

把 SGLang 的 L2（host pinned 池）从数据路径上摘掉，GPU 显存与 dfkv 之间直接 GPUDirect RDMA。
省掉一次 device↔host 拷贝和整个 host 池的驻留内存，代价是对象按 SGE
宽度分组，并在 canonical binary key 后追加 `DFKVSG\x02` 与两个 uint32-LE
坐标。宽度与组号都是 identity；不同宽度的客户端互相 cold miss，不会读到
另一种分组布局。

#### 客户端（SGLang 侧）

| env | 值 | 说明 |
|---|---|---|
| `SGLANG_HICACHE_L2_BYPASS` | `1` | 总开关。关闭即回到原版 host L2 路径 |
| `SGLANG_HICACHE_L2_BYPASS_DEDUP` | `1` | 同前缀并发 SG GET 去重：后到的请求 park 等待，不重复拉取 |
| `SGLANG_HICACHE_L2_BYPASS_FUSE_DRAFT` | `0` | draft（EAGLE）是否与目标层融进同一次 RDMA op。**默认关**——收益未经重复取样确认，单次测量不足以认领 |
| `DFKV_RDMA_MAX_BLOCK_BYTES` | 见 §1.2.1 | bypass 下块 = `dfkv_max_sg_segs() × page_size × 每token每层字节`（实际还受剩余层数限制）；先查询 runtime width，再按公式配置 |
| `DFKV_RDMA_IO_MS` | 默认 `10000` | v2 只建小 control QP + 租共享 slot；通常保持默认。 |

SGLang 启动侧需配合 `--hicache-mem-layout page_first_direct` 与
`--hicache-io-backend direct`，并在 extra_config 传真实 `layer_num`；它只决定
device segment 分组，不写入 namespace 或 raw value。

请求 bypass 后采用 fail-closed：构造期若 RDMA/SG put+get/`layer_num` 不满足
会拒绝启动；GPU pool（包括 sidecar/draft）的 region discovery 为空、抛异常，
或任一必需 MR 被 native registration 拒绝，注册立即失败并撤销
`supports_device_transfer()` 能力，不能静默回落并继续宣称 device-direct。
只有未请求 bypass 的可选注册和 host pool 预注册保留 best-effort。

主 KV 用哪种 key 形态由明确的状态决定，不再由“注册过 device pool”推断：请求了
bypass 且注册成功，或者本进程已经对主 KV 做过一次 device 传输，才按 device 形态
（SG 分组 key）做存在性探测、retention 和 host 读；否则即使注册了 device pool，
也按 host 形态（裸 key）。未请求 bypass 而 SGLang 仍注册了 device pool 时，host
路径写入的页因此能被探测和读到。

device 形态下 host 入口 `batch_get_v1` 不读取任何数据（device 对象是按层排列的
SG 分组，读不进 host buffer），所以每页都报 miss，host buffer 保持原样，并打一次
WARNING。若报“存在”而不填 buffer，接着读 host buffer 的调用方会把其中旧数据当成
KV。页是否存在由 `batch_exists` 回答：一页的全部 SG 分组都存在才算，retention 用
同一组 key。真正的 KV 由 device 入口（`batch_get_v1_device` / `batch_get_v2_device`）
加载，并逐组校验长度。带 bypass 的 SGLang 构建在 bypass 模式下不走 host 预取：
`prefetch_from_storage` 只记录待发现请求，发现用 `batch_exists`，加载走 device 入口，
不会对 device 形态的 KV 调用这个入口。

一页分几组：请求 bypass 时，注册 device pool 就用一页（第 0 页的 token slot，只算
指针，不做 I/O）的 per-layer segment 数除以 SG 宽度得出；之后每次 device 传输也会
记录。SGLang 构建的 device page metadata 在注册时调用不了的，打一条 WARNING，
在首次 device 传输前只探测、只保留第 0 组（旧行为）。

#### 冷连接池

server 启动只注册首个 receive chunk；新 data QP 租当前 operation class 对应的
`depth × slot`，需要时再提交 chunk。若首轮连接失败，检查
`dfkv_rdma_recv_segment_{bytes,max_bytes,chunks,free_bytes,growth_failures_total}`
和 `dfkv_rdma_v2_ready`；不要用增大握手超时掩盖 hard budget 或 HCA 注册失败。

#### 服务端

L2-bypass 不需要独立 server 协议，但三项决定 v2 容量：

- `DFKV_RDMA_RECV_SEGMENT_SIZE`：receive-pool hard budget；
- `DFKV_RDMA_RECV_CHUNK_BYTES` / `_IDLE_MS`：启动/增量提交粒度与空chunk保留期；
- `DFKV_RDMA_MAX_BLOCK_BYTES`、`DFKV_RDMA_CONNECTION_MIN_BLOCK_BYTES` 与
  `DFKV_RDMA_DEPTH`：决定逻辑上限、最小block class和adaptive depth ceiling。

#### 验证清单

```bash
# 1. bypass 真的开了（数自证日志，别只看 env）
nerdctl logs <容器> 2>&1 | grep -c 'L2-bypass ENABLED'
# 2. 声明真的到了服务端（这行只在客户端真声明时出现）
journalctl -u dfkv-server | grep 'rdma conn: protocol=v2 declared=.*shared-slot='
# 3. 块大小与余量
nerdctl logs <容器> 2>&1 | grep 'max block observed'
nerdctl logs <容器> 2>&1 | grep -c 'exceeds the declared bound'   # 必须为 0
# 4. 协商后的深度窗口（服务端 rdma 协商日志，qd= 为握手取 min(client,server) 的真值）
journalctl -u dfkv-server | grep 'rdma conn: protocol=v2 declared=' | grep -o 'qd=[0-9]*'
```

## 3. vLLM 直连 — DfkvStoreConnector

`DfkvStoreConnector` 是 vLLM `KVConnectorBase_V1` 直连连接器：把 KV cache 接入
dfkv 集群，**绕开 LMCache**，占据与 `MooncakeStoreConnector` 相同的
`--kv-transfer-config` 槽位。生产者和消费者读写同一共享池，实现跨请求、跨实例、
跨重启的前缀复用。

连接器纯 Python（ctypes over `libdfkv.so`），接收 **GPU 设备指针**。分页 KV cache
经 `dfkv_register_memory` 一次注册（nvidia-peermem 下 `ibv_reg_mr` 产出 GPUDirect MR），
只有返回 `0` 才继续；注册失败会抛出启动错误，不会带着未注册指针进入流量。
PUT 保持从 GPU MR 发起的 GPUDirect RDMA。v2.19 的 GET 则由 native range API
显式标记 CUDA destination：RDMA 先写入该次操作拥有的 pinned host staging，只有
最终健康 rail attempt 成功后才用 pinned async H2D copy 发布到 GPU，并同步 CUDA
stream 后返回成功。失败 attempt 不会提前发布；连续 range、mixed host/CUDA SG 和
rail retry 使用同一 fence。

每 chunk 的多层段经 **scatter-gather 批量 API** 合并成一个 dfkv key
（一次多-SGE 操作 / chunk，而非每层段一次），key/磁盘读数 ~20×↓。

`DfkvStoreConnector` **只支持 RDMA**：每个 vLLM engine 进程都必须设置
`DFKV_RDMA=1`。`dfkv_open_v2` 后连接器会在启动 poller、热配置和任何流量前
校验 native handle 报告的 transport；非 `rdma` handle 会立即关闭并报错。
GPU PUT 没有 TCP fallback；CUDA GET 的 host staging 是 RDMA retry/publication
机制，不是 TCP fallback。

### 3.0 角色与前置条件

| 角色 | 要求 |
|---|---|
| **dfkv 存储节点** | NVMe SSD + 400G RDMA 网卡（IB/RoCE）；跑 `dfkv_server`（可选 `dfkv_mds`+etcd 动态成员） |
| **推理节点** | GPU + 同一 RDMA fabric；跑 vLLM（≥0.23.0） |
| **GPUDirect** | GPU 节点须加载 `nvidia-peermem`（`lsmod \| grep nvidia_peermem`），否则 `ibv_reg_mr` 拿不到 GPU MR |
| **KV 可再生** | dfkv 是纯 cache：节点丢失 = miss = 重算，无副本、无对象存储兜底 |

dfkv 与 vLLM 可同机（GPU 节点既跑 server 又跑 vLLM，池化本机 NVMe），也可分离。
把 `libdfkv.so` 拷到推理节点，然后在源码仓或 release tarball 解压根目录安装共享包和
vLLM 包（`dfkv-vllm` 精确依赖同包内的 `dfkv-common`）：
```bash
python -m pip install integration/common integration/vllm
```

### 3.1 启动 vLLM

**推荐（生产）：MDS 动态发现** —— 配 `mds_endpoints` + `mds_group`。连接器要求
**`mds_endpoints` 或 `members` 二选一**，设了 `mds_endpoints` 即优先走 MDS。

```bash
PYTHONHASHSEED=0 \
DFKV_RDMA=1 \
DFKV_RDMA_DEV=mlx5_0,mlx5_1 \
DFKV_RDMA_DEPTH=1 \
DFKV_RDMA_NUMA=0 \
DFKV_LIB=/opt/dfkv/libdfkv.so \
vllm serve <model> \
  --tensor-parallel-size 2 --data-parallel-size 4 \
  --prefix-caching-hash-algo sha256 \
  --kv-transfer-config '{
    "kv_connector": "DfkvStoreConnector",
    "kv_connector_module_path": "dfkv_vllm.connector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "mds_endpoints": "192.168.0.8:28150,192.168.0.9:28150,192.168.0.10:28150",
      "mds_group": "glm",
      "batch_concurrency": "8",
      "rail_affinity": true,
      "rail_affinity_fallbacks": 1
    }
  }'
```

**可选分段亲和路由：** `kv_connector_extra_config.segment_affinity_pages` 默认 `0`。
需要减少 owner 切换对同段前缀的破坏时才显式开启，并保持所有读写端 S 一致；启用会改变放置，
旧对象不迁移、预期 cold miss，旧 `libdfkv.so` 在 enabled 时必须拒绝启动。它只改变 node 路由，
不改变对象 key/namespace、存储格式或 LSE 淘汰。配置、过滤/partial-hit/加载窗口对齐规则和迁移边界见
[`integration/vllm/README.md`](../integration/vllm/README.md#kv_connector_extra_config-keys)。

`model_name` 取 vLLM 的精确 `model_config.model`（即上面的 `<model>`），不是
extra-config 键。namespace 始终绑定该 model identity 与 `vllm-multiwr-v5`；没有可配置
的 namespace alias。

**备选（单节点/简单部署）：静态成员表** —— 无 MDS 时改用 `members`，节点增减需重启：

```json
"members": "n1=192.168.1.1:28001,n2=192.168.1.2:28001"
```

> ⚠️ **`members` 端口必须是 server 的 `--rdma-port`（RDMA QP bootstrap 监听口），
> 不是主 `--port`。** 指错则每个 RDMA `put` 失败 `rc=-1`。

> **必须同时使用 `--prefix-caching-hash-algo sha256` 和固定
> `PYTHONHASHSEED`。** 当前 vLLM 即使选择 SHA-256，未设置 seed 时仍以
> `os.urandom()` 初始化首块 parent hash，导致引擎每次重启后所有旧 key 静默
> cold miss。连接器对两项均有启动硬门禁。共享同一 store 的所有 producer 和
> consumer 必须使用同一个固定值，推荐 `PYTHONHASHSEED=0`。

### 3.1.1 正式 server / launcher 必须固化的参数

不要只在交互 shell 临时 `export`。这些参数必须写入实际创建 vLLM engine
进程的 systemd unit、Kubernetes Pod spec 或容器 launcher；仅更新 env 文件但
没有 `export`/`EnvironmentFile=` 不生效。

| 层级 | 必须固化 | 原因 |
|---|---|---|
| engine 参数 | `--prefix-caching-hash-algo sha256` | object key 必须是内容定义 hash；`builtin` 被连接器拒绝 |
| engine 环境 | `PYTHONHASHSEED=0`（所有共享实例同值） | 稳定首块 parent hash；缺失会在每次进程重启后全量 cold miss |
| engine 环境 | `DFKV_RDMA=1`、`DFKV_RDMA_DEV=<本机 ACTIVE HCA 有序全轨列表>` | 强制 RDMA；affinity 开启时 connector 在每个 worker 进程中按 world-group local rank 收窄为 primary + fallback |
| connector extra-config | `rail_affinity=true`、`rail_affinity_fallbacks=1` | bounded failover；native open 前自动设置 per-process `DFKV_RDMA_PRIMARY_DEV` 和 `DFKV_RDMA_NUMA=0` |
| engine 环境 | `DFKV_RDMA_DEPTH=1` | 每条 QP 限制一个在途 range；吞吐靠连接 fanout，不靠同 QP depth |
| 容器资源 | Docker/nerdctl `--ulimit memlock=-1:-1`；Kubernetes `ulimits` 等价配置；systemd `LimitMEMLOCK=infinity` | 允许 GPU MR 及 CUDA GET 临时 pinned host staging；按并发 GET payload 验证 pinned-memory 与 memlock 容量，8 MiB 默认值可能触发 `ibv_reg_mr` 失败或临时注册退化 |
| 宿主机 | `nvidia-peermem` 已加载 | GPUDirect MR 注册前提 |

nerdctl/Docker 参考（参数必须出现在**创建容器**时，容器启动后再执行
`ulimit` 无效）：

```bash
nerdctl run --ulimit memlock=-1:-1 \
  -e PYTHONHASHSEED=0 \
  -e DFKV_RDMA=1 \
  -e DFKV_RDMA_DEV=mlx5_0,mlx5_1 \
  -e DFKV_RDMA_DEPTH=1 \
  -e DFKV_RDMA_NUMA=0 \
  ... <image> \
  vllm serve <model> --prefix-caching-hash-algo sha256 ...
```

启动后验收：

```bash
grep 'Max locked memory' /proc/<engine-pid>/limits   # unlimited
tr '\0' '\n' </proc/<engine-pid>/environ |
  grep -E '^(PYTHONHASHSEED|DFKV_RDMA|DFKV_RDMA_DEV|DFKV_RDMA_DEPTH|DFKV_RDMA_NUMA)='
lsmod | grep nvidia_peermem
```

功能验收不能只测同进程第二次请求：必须写入长 prompt，**重启整个 engine
进程**后重复相同 prompt，确认 key 存在、cached tokens 接近完整 prompt，
且 `dfkv_rdma_completion_errors_total` 无增量。

#### 混合模型的存储完整性与升级边界

- 每个持久化 group 保留自己的有效 block size；attention 按引擎的 DCP
  规则换算逻辑覆盖，Mamba 状态不乘 DCP。scheduler LCM 只约束请求边界，
  不能把一块较小的物理 attention 数据冒充整个 LCM 区间。
- 明确 `participates_in_prefix_caching=False` 的 scratch pool 不生成缓存对象，
  不约束 hash 粒度，也不会在回载时覆盖新请求的 scratch buffer。
- Mamba/KDA 使用独立 `mamba` pool 和物理 TP rank，所有状态分片都必须存在。
  MLA latent 的复制语义不能用于 recurrent state；混合模型不能通过客户端
  收敛或 elision 丢弃状态分片。复制型 attention 保持原来的 writer striping。
- 一个 recurrent-state 层的每个状态张量都进对象。vLLM 0.26.x 及以前把这类层
  （Mamba2、GDN、KDA 等）交给 connector 时是同一页内依次排列的多个张量视图
  （conv state、SSM / recurrent state），0.27 起是覆盖整页的单个视图（由层自己
  拆成各状态）。此前只存取列表里的第一个张量，命中后其余状态留着目标块的旧字节。
  多张量形态的 group 改用 `mamba-states` pool：旧对象只含第一个张量，长度更短，load 会按长度拒绝，
  但 SAVE 的 exists 探测会把它当作已存在而永不覆盖，所以不再寻址它们（这类部署冷启动一次）。
  单视图形态（vLLM ≥0.27）的对象此前就是完整的，key 不变。
- load 发现 key 下对象比本布局短（按 server 报告的存储长度；例如旧 connector 在 vLLM 0.26.x 上存的
  只含第一个状态张量的对象，升级到 vLLM ≥0.27 后若 namespace 未变会再次被寻址，0.26.0 与 0.27.0 的
  MambaSpec 字段相同）时，在 ring 支持 remove RPC 的情况下于后台尽力删除它（operation 指标
  `load_remove_stale`），下一次 SAVE 重新写入；否则每次命中都要 load 失败，直到被淘汰。更长的对象
  按未命中处理，不删除。
- 混合模型的 SAVE 拆成两部分：recurrent state 和滑窗 group（下一步可能被改写或回收）交给独立的
  send worker，模型线程每步只等这部分 PUT 完成；full-attention 部分走常规 send worker，与后续步重叠
  （这些块在请求报告 finished sending 之前一直归该请求）。此前每步在模型线程上等整个发送队列。
  常规发送队列满时（`transfer_queue_capacity`）会拒绝 attention 部分而 state 部分照常写入：
  计入 operation 指标 `save_rejected`（`vllm:dfkv_store_operation_total{operation="save_rejected"}`），
  该前缀只有 state 没有 attention 对象，LOOKUP 不会命中。attention group 的 KV event 在其 PUT
  完成时发出，可能晚于 state 所在的步；跨 TP rank 的事件聚合只在一步之内计数，各 rank 在不同步
  完成的块可能漏报（纯 attention 模型此前即如此）。
- lookup 缩短候选前缀后，必须重验该边界的 state mask。采样保留尾部在 lookup
  前处理，不能在验证后再次把命中长度截短为另一个未经验证的 checkpoint。
- 本版使用 `vllm-multiwr-v5` raw-layout ID，把完整有效 cache 几何、每组 logical
  object size 与 vLLM manager 分配/检查点策略绑定到 namespace，隔离旧布局和可能
  包含易变草稿状态的对象。main 使用 lookahead hash 的自然可复用边界；最后采样
  才出现 hash 的尾块在 request completion 登记 SAVE，并按完成对象保活；event 同时
  携带 lookahead token。legacy 保留原 policy-typed-spec 与 EAGLE-drop 路径。不双读、
  不双写、不保留旧格式 alias；所有 vLLM Python writer/reader 应协同升级并接受一次
  冷缓存。原生 C ABI、盘上格式和 RDMA wire 不变，旧对象无需删除。
- SAVE 排除易变草稿尾部，LOOKUP 按缩短后边界的实际必需对象判断，LOAD 恢复
  已准入边界的全部必需 group。窗口/循环状态的 PUT 必须在下一步覆盖源缓存前
  完成；异步 GET 在接收器构造时捕获的模型 CUDA device 上完成 fence。
- 引擎可能把一个逻辑 block 降为多个 kernel tile；注册时必须按 allocator 的
  逻辑 block 数折叠物理 tile 轴，完整收集每个逻辑 block 的所有 bytes，不能
  直接把逻辑 block ID 用作 kernel-tile 索引。

#### GLM Flash 原生 V2 runner 的循环尾状态映射

`vllm/vllm-openai:glm53-flash` 的 `g385dce36b` 将 `KpoolTailSpec` 错当作
普通位置索引缓存：长 prefill 在通用 slot-mapping 内核中越界，异步错误可能
随后表现为 KDA 投影的 cuBLAS 失败。无 dfkv 连接器也会触发。
随包提供 [循环尾映射补丁](../integration/vllm/patches/vllm-glm53flash-kpool-tail-slot-mapping.patch)，
仅让该类型跳过通用映射；已有 `KpoolTailMetadataBuilder` 仍按每请求的
首块与 `position % kpool` 生成真实尾状态位置。保留原表宽、APC、模型和请求长度。
补丁针对上述源码版本，应用前运行 `git apply --check`，不盲目应用到其他版本。
原短—短—长请求故障序列在修复后通过；这项引擎回归不替代 L3 字节完整性和性能验收。


#### 混合模型的 KV 加载故障恢复

- 一个 connector wheel 自动适配两类引擎，不按未经验证的版本号推定支持。
  混合/多 group 和单 group 非 full-attention 布局始终按 request ID 报错：
  **原生路径**通过 `get_transfer_results()` 返回
  `KVConnectorTransferResults.failed_recving`，由引擎透传
  `KVConnectorOutput.failed_recving` 并恢复等待请求，不安装调度器桥接。
  **旧引擎路径**通过 `get_finished()` 收集同一份 worker 结果，将失败 ID
  保存在 `build_connector_worker_meta()` 返回的 worker metadata 中；多次
  poll 不会丢失尚未上报的失败，原生路径不会重复发送这份 metadata。
- 旧引擎必须具备 `KVConnectorWorkerMetadata.aggregate()` 及其传输、executor
  跨 rank receive-completion 聚合，以及调度器 `update_from_output`、
  `_handle_invalid_blocks`、等待请求恢复和 load-failure policy 接口。
  仅在旧引擎的 scheduler-role connector 使用请求级布局时，自动安装经过
  能力检查的进程内桥接；缺失所需能力时启动明确报错。无需修改已安装的
  vLLM 源文件，也无需手动打引擎补丁，不影响普通 block error 或其他连接器。
  桥接跨 step 保留失败，直到聚合后的 `finished_recving` 确认所有 rank 完成，
  才按请求身份交给既有恢复/终止路径，绝不伪造或扫描混合布局的 block ID。
- 这些布局的 worker `invalid_block_ids` 留空；只有原生 I/O 和 GPU
  写入都经过终止 fence 后，才发布失败与 receive completion。
  `kv_load_failure_policy="recompute"` 时，引擎释放失败分配并重新本地准入；
  dfkv 丢弃旧 lookup、load spec 和 tracker，按新分配及实际计算前缀重建 SAVE
  状态。失败请求在本次生命周期内（包括后续抢占）不再查询远端命中，避免同一
  广告命中不断触发加载—失败循环；最终完成时清理此状态。`"fail"` 策略由引擎
  终止受影响请求。单 group full-attention 保留既有 block-level 错误恢复。
- `load_async=False` 只选择串行模型线程 I/O，不取消上述请求的
  `WAITING_FOR_REMOTE_KVS` 准入。连接器在 GET 前等待先前 GPU 工作完成，
  GET 后再完成写入 fence；按 runner 调用顺序可能处于前一个 forward 之后，
  但不与 GPU compute 重叠。失败请求本身在恢复完成前不执行 forward。

### 3.2 验证

1. **首轮（cold）**：发一个长 prompt，记 TTFT。
2. **重启 vLLM**（或换一个 DP 实例）后**发同一 prompt**：连接器工作则 vLLM 跳过 prefill
   （调度日志 `num_computed_tokens` 接近满、`WAITING_FOR_REMOTE_KVS`），TTFT 大幅下降，
   **输出与 cold 逐字一致**。
3. server 侧 `dfkvctl stat --all` 或 `/metrics` 看 get 命中、写入量。

不命中排查顺序：确认 `--prefix-caching-hash-algo sha256` 与
`PYTHONHASHSEED` 同时存在且所有实例同值 → MDS 可达（或静态 `members`
端口是否 rdma-port）→ effective namespace 与 canonical object-key 坐标是否一致。
namespace/key 不一致是预期 cold miss。**空环 / MDS 不可达**可直接在 vLLM
`/metrics` 上看：`vllm:dfkv_client_ring_members==0`（写无处可去）或
`vllm:dfkv_client_mds_reachable==0`（[METRICS.md](METRICS.md) §3.5）。

### 3.3 环境变量（每个 vLLM 引擎进程）

通用传输/发现/观测 env 见 §1；vLLM 侧要点：

| env | 默认 | 推荐 | 说明 |
|---|---|---|---|
| `DFKV_RDMA` / `DFKV_RDMA_DEV` | 无 | `1` / 本机有序全轨列表 | 默认 `require_rdma=true` 时必须启用可用 RDMA；显式 `require_rdma=false` 可用 TCP staging，`rail_affinity=true` 时 connector 在每个 worker 内收窄 rail 列表 |
| `DFKV_RDMA_DEPTH` | `4` | 保持生产已验证值 | depth-flat（§1.2） |
| `DFKV_RDMA_NUMA` | `0` | affinity 开启时保持 `0` | connector 为严格 primary/fallback 映射显式设置 0；affinity 关闭时才按需启用 NUMA 动态选轨 |
| `DFKV_LIB` / `DFKV_BUILD` | — | so 路径 | 被 extra_config `lib` 覆盖 |
| `DFKV_ACCESS_LOG_*` | 关 | 排查时开 | §1.6；vLLM 侧记 `batch_get_auto_sg`/`batch_put_sg`/`batch_exist`/`register_memory` |
| `DFKV_CLIENT_STATS_POLL_S` | `15` | 默认即可 | 后台轮询把环/MDS 健康镜像到 vLLM `/metrics`（`vllm:dfkv_client_ring_members`/`mds_reachable`/`mds_unreachable_polls_total`/`transport_info`）；`0`=关。见 [METRICS.md](METRICS.md) §3.5 |
| `DFKV_METRICS_ENABLED` / `DFKV_TRACING_ENABLED` | 关 | 按需 | §1.6；vLLM 连接器 telemetry **只认 env**（不读 extra_config） |

### 3.4 `kv_connector_extra_config`

`model_name` 由 vLLM runtime 提供，不是本表配置项。

| key | 默认 | 推荐 | 说明 |
|---|---|---|---|
| `mds_endpoints` | — | `ip:port,...`（dfkv_mds 层） | **生产首选**；设了即走 MDS 动态发现，省略 `members` |
| `mds_group` | `default` | 如 `glm` | MDS 成员组名，= `dfkv_server --group` |
| `mds_poll_ms` | `3000` | 默认即可 | MDS 轮询间隔（ms） |
| `members` | —（与 mds_endpoints 二选一） | `n=ip:port,...` | `require_rdma=true` 时端口 = server `--rdma-port`；`false` 时端口 = server `--port` |
| `require_rdma` | `True` | 生产保持 True | `False` 显式允许 TCP host staging + CUDA publication；保留正确性但失去 GPUDirect zero-copy，适合 inbound RDMA GET 不可用时降级 |
| `lib` | env 兜底 | so 绝对路径 | |
| `batch_concurrency` | `8` | **大池可调高到 ≈ 节点数** | 跨节点 fan-out，**真正的吞吐杠杆**（depth 是平的） |
| `rail_affinity` | `False` | 多 rank、多 rail 生产设 `true` | 按 vLLM world-group per-host `local_rank` 选择 primary；在 native client 创建前设置每进程独立 rail 环境 |
| `rail_affinity_fallbacks` | `1` | `1` | 均匀错开的 fallback 数（不取相邻轨）；`0`=严格单 rail，超出可用 rail 数时自动收敛 |
| `load_async` | `True` | 普通 attention 保持 True；KDA+MLA hybrid 已验证可用 True（见下）；含 DSA indexer 的模型（Kimi K3.1）未验证前设 `False` | `False` 在模型线程串行执行 load，GET 前后均等待 GPU fence，可能位于前一个 forward 之后；hybrid/多 group 和非 full-attention 请求仍进入 `WAITING_FOR_REMOTE_KVS`，不会消费失败 KV。单 group full-attention 保留同步准入。 |
| `transfer_queue_capacity` | `256` | 保持默认，按压测调 | 每个 worker、每个方向的排队上限（`1..65536`）。满队列时非阻塞拒绝新任务：save 立即释放 finish/free fence，load 标记失败并重算；非法值启动即失败。 |
| `recv_workers` | `1` | 从 `1` 起压测 | 共享有界 receive queue 的 GET worker 数（`1..32`）；仅在 queue wait 持续升高且后端仍有余量时增加。 |
| `load_window_keys` | `0`（关闭） | 长上下文 replicated-MLA 按压测设置 | 单次 native GET window 的最大 key 数（`0..65536`）。窗口结果应能放入 `DFKV_NODE_DEDUP_GPU_ARENA_MB`，且在 `DFKV_NODE_DEDUP_WAIT_MS` 内完成，避免 follower rank 超时后重复读取同一批 KV。 |
| `load_window_min_keys` | `0` | 高于常规请求 key 数 | 仅当请求 key 数达到此阈值时启用 `load_window_keys`（`0..65536`）；让短请求保持单次 GET，长上下文才窗口化。`load_window_keys=0` 时无效。 |
| `enable_cross_layers_blocks` | `False` | 默认 False | 仅当引擎分页布局层内交错时开 |
| `lookup_cache_ttl_ms` | `1000` | 默认即可 | 调度器对同一请求、同一前缀长度和保留 TTL 复用已完成 lookup 的时长（`0..60000` ms）。vLLM 每步都会重新询问等待中的请求；复用可省去 rank0 往返以及随之附带的整段前缀 retention REFRESH，KV 池满时排队请求每个窗口只探测一次，而不是每步一次。请求完成、中止、被抢占或 load 失败时清除；窗口内对象被淘汰由 `kv_load_failure_policy` 兜底；`0` 为每步都探测。 |
| `lookup_timeout_ms` | `10000` | 默认即可 | 调度器等待 rank0 回答 lookup 的上限（`0..600000` ms）。超时按未命中处理（该请求自己算前缀）并重建 lookup socket；此后一个超时周期内所有 lookup 立即按未命中返回（lookup 共用一个 socket 线程，否则会逐个各等满一次超时），周期结束后的第一个 lookup 重新询问 rank0；`0` 为无限等待，rank0 server 卡住或退出时调度器随之卡死。`lookup_async` 为 false（默认）时 lookup 在调度线程上同步执行；为 true 时调度器在后续步轮询结果，其间继续调度。 |
| `lookup_async` | `false` | 按需 | 不阻塞调度步地询问 rank0：请求在后续若干步里等待结果。 |
| `model_revision` | 引擎 revision，否则 hub commit hash，否则模型路径 | 本地目录必设 | namespace 绑定的权重版本。本地目录换权重时路径不变，旧 KV 会被新权重读走；没有可知版本的本地路径启动时告警。 |
| `require_model_revision` | `false` | 按需 | 本地模型路径且无可知权重版本时启动报错，而不是告警。 |
| `lookup_rpc_port` | ipc 自动 | 一般不设 | rank0 前缀查询 RPC，仅 socket 名冲突时设 |
| `client_register` | `1`（MDS 发现时） | 默认即可 | MDS 客户端注册开关（`0` 关；env `DFKV_CLIENT_REGISTER=0` 等价，见 §1.1） |
| `tenant_id` | `default` | 多租户时显式设 | canonical namespace 的 tenant 字段（§1.4） |
| `model_revision` | model identity | 模型版本滚动时显式设 | canonical namespace 的模型版本字段（§1.4）；改动即换 namespace（冷缓存） |

`load_async=True` 在 KDA+MLA hybrid 上的验证（2026-11-10，单机 8 卡，Kimi-Linear-48B-A3B，TP8，vLLM `v0.23.1rc1.dev7153`，dfkv 2.35.1）：并发 1、32K 前缀，冷轮后 reset 本地前缀缓存、热轮整段前缀从 L3 读回（外部命中 262,144 token，仅计算 512 token 后缀），`True` 与 `False` 的热轮输出都与冷轮逐 token 一致（8/8）；并发 16、64K 前缀，两种模式的外部命中、本地命中与计算 token 完全相同，零失败，输出一致率相同（受批形状非确定性影响，两种模式均约 53/64）。DSA indexer 池（Kimi K3.1）尚未覆盖。

启动时校验本表：与 `model_revision`、`require_model_revision`、
`tenant_id`、`enable_cross_layers_blocks` 只差一两个字符的
未知键（如 `modle_revision`）直接拒绝启动，规则与 HiCache（§2.1）相同；整数键
（`batch_concurrency`、`mds_poll_ms`、`recv_workers`、`load_window_keys`、
`lookup_cache_ttl_ms`、`lookup_timeout_ms`、`lookup_rpc_port`）不是整数时拒绝启动。
其余未知键不检查。

DCP（decode context parallel）宽度/Rank **不是**本表键：连接器从 vLLM 运行时取
（`get_dcp_group().world_size`），与 `tp_rank=-1`（replicated-MLA 存储坐标）一起进入
canonical key metadata（§1.4），勿在 extra_config 手工设定。

#### 3.4.1 `load_window_keys` / `load_window_min_keys` 取值最佳实践

默认保持两个参数均为`0`。只有同机node-dedup日志出现follower `fallback`，
或各rank累计`fetched`接近`TP宽度 × 逻辑key数`时，才启用窗口。已经能在等待
期限内完成publish的请求不会因窗口获益，反而会增加native调用开销。

两个参数的单位都是**dfkv key数，不是token数**。模型、KV dtype、block size、
cache-group geometry、TP/DCP布局任一变化后，都要从代表性
`batch_get_auto_sg` access log和connector geometry重新取得批次key数、结果
bytes/key及耗时分布，不能照搬其他模型的数值。

`load_window_keys`同时受两个上界约束：

1. **arena上界**：先选保守的`sizing_bytes_per_key`（p99或geometry最大值）。
   作为运维起点，让单窗口不超过`DFKV_NODE_DEDUP_GPU_ARENA_MB`的75%：
   `window_keys <= floor(0.75 × arena_bytes / sizing_bytes_per_key)`。
2. **等待上界**：单窗口fetch+publish的p99耗时应明显低于
   `DFKV_NODE_DEDUP_WAIT_MS`，建议控制在等待时间的50%–70%以内。
   拉长wait不能替代缩小过大的publish批次。

取两个上界中的较小值，向下取32、64、128等便于比较的档位；一次只升一档。
只有在`fallback=0`、累计`fetched`仍接近一份逻辑key、TTFT继续改善时才保留。
窗口过小会增加调用次数；窗口过大可能使arena被覆盖或再次越过wait deadline。

`load_window_min_keys`用来隔离长短请求：

- 严格高于延迟敏感短请求的p99 key数；
- 不高于必须窗口化的最小长请求key数；
- 两类key数范围重叠时，优先拆分engine pool；否则必须接受并量化短请求开销，
  不要填写一个无法由分布证明的阈值。

`load_window_keys=0`时minimum无效。请求key数低于minimum，或请求本身不大于
window时，仍只执行一次native GET；因此minimum只有大于window时才改变行为。

一组**仅适用于本次GLM-5.3 TP8实测、不是通用默认值**的例子：单key约3.05 MB，
arena 512 MiB，128-key窗口约391 MB，在1,000 ms wait内完成；1M请求约15,624
keys，remote fetch从约8份收敛到1份。`load_window_min_keys=4096`让约1,024-key
的短请求保持单GET：

```json
{
  "recv_workers": 2,
  "load_window_keys": 128,
  "load_window_min_keys": 4096,
  "load_async": true
}
```

生产验收必须包含同数据、fresh target的两组热轮：

- **长请求**：access log每批不超过window，`fallback=0`，累计`fetched`接近
  逻辑key数而非`TP × key数`，failed/recompute均为0；
- **短请求**：access log仍为单次native GET，吞吐和TTFT不超过业务验收阈值。

连接器实现 vLLM `shutdown()` 生命周期钩子：先停止接单并取消排队任务，再等待当前
native 操作完成、join 收发线程，最后仅关闭一次 native client。因而正常退出不依赖
daemon 线程或进程终止；过载和退出期间都不会静默留下永久占用的 KV block。

**MLA / SG 坐标语义（v2.0.0 修正点）**：
- **replicated-MLA**（MLA + TP>1 + DCP≤1）：每次 SAVE 都挂在单一 canonical
  存储坐标 `tp_rank=-1`；lookup dedup 探测也按 `tp_rank=-1` 原样探测。
  早期版本按 `tp_rank=0..tp_count-1` 展开探测，永远对不上 `-1` 坐标，
  replicated-MLA 外部 L3 命中恒为 0——升级到 v2.0.0 连接器前勿在 MLA 生产
  上预期外部命中。
- **多 kv_cache_group / SG 分组**：dedup/lookup 探测 chunk 的**全部**显式
  scatter group（不只是 group 0）；任一组缺失（partial write 或被淘汰）即判
  未缓存并整 chunk 重写，避免半存 chunk 当命中。
- **partial save 清理**：PUT 部分失败时，连接器 best-effort `batch_remove`
  清掉失败 chunk 的各兄弟 group key（`_remove_partial_sg_groups`，不抛、
  无 remove RPC 时直接跳过），防止半存 chunk 占环容量直到 eviction。

### 3.5 按场景的推荐配置

- **多模型 / 多租户（生产）**：四维度必须按 §5 显式在 `kv_connector_extra_config` 里设定；
  **布局参数变化必 bump `model_revision`**。
  ```json
  {
    "kv_connector":"DfkvStoreConnector",
    "kv_role":"kv_both",
    "kv_connector_extra_config":{
      "mds_endpoints":"10.201.3.10:28150,10.201.3.11:28150",
      "mds_group":"glm-prod",
      "tenant_id":"prod-chat",
      "model_revision":"nvfp4-2026-08"
    }
  }
  ```
  位点映射：`mds_group`（① 环）、`tenant_id`（③）、`model_revision`（④）。
  `model_name`（④）由 **vLLM 启动 `--model`/`--served-model-name`** 提供，不是 extra_config
  键；引擎/布局身份全量进 canonical namespace（§1.4）。
- **单实例 / 单 DP**：`--prefix-caching-hash-algo sha256` +
  `PYTHONHASHSEED=0` + `DFKV_RDMA=1`；`batch_concurrency=8` 默认，
  `DFKV_RDMA_DEPTH=1`。
- **多 DP / 多实例共享池**：所有实例使用
  `--prefix-caching-hash-algo sha256` 和相同固定 `PYTHONHASHSEED`，并保持
  effective namespace、canonical key 坐标和 raw payload layout 一致（§5）。
- **大集群 / 宽池**：`batch_concurrency` 提到接近 dfkv 节点数，让一批 KV 在更多节点并行。
- **长上下文（50k+）**：load 带宽随上下文线性增长，单盘会成瓶颈；靠**分布式存储环**
  （多 server、多盘）摊带宽，而非调 depth。首请求 JIT 见 §3.6。

### 3.6 实测结果（IB 网络，DeepSeek-V4-Flash，参考）

- **功能**：5 个 kv_cache_group（MLA + 多组 SWA）全部正确 offload，跨重启 + 跨 DP 命中
  （present=1058/1058、failed=0），输出与 cold 逐字一致，vLLM 真跳 prefill。
- **首请求 JIT**：每个 DP rank 的**第一个**请求付一次性 ~2s Triton JIT（resumed-prefill +
  SWA-index kernel）；暖后 12k 上下文 WARM≈2s < COLD 2.7s。在意首 token 延迟就在启动后
  给每个 rank 打一个合成命中预热。
- **SG 合并**：每 chunk 一个 key（而非每层段一个），25392→1242 key（~20×），减少 per-key 磁盘读。
- **depth 平**：裸 GET 单连接 depth 1 = depth 32 ≈ 1.24 GB/s，完全一样（默认已改为 4）。
- **传输层**：裸 GET 8 连接 5.2 GB/s、16 连接 6.2 GB/s（详见 [datapath-perf-notes.md](datapath-perf-notes.md)）。

GLM-5.2-NVFP4（94,000-token，2026-08-09）补充：

- 固定 `PYTHONHASHSEED=0` 后跨 engine 重启 5,872/5,872 对象命中；
  未设置时相同 prompt 重启后 5,748 个候选全部 cold miss。
- warm：每 rank 4.48 GB 用时 1.11–1.18 s，8-rank 有效载荷约
  30.3 GB/s，API 2.72 s。
- server 重启后的 cold disk：每 rank 1.64–1.75 s，双 NVMe 峰值
  2.11 + 2.18 GB/s，API 2.82 s，completion error 增量为 0。
- PR #280 将 5,872-key scheduler `batch_exist` 从 246 ms 降到 71 ms：
  RDMA `ExistMany` 复用 GET fanout 分片，并并行 shared-memory rendezvous
  probe。完整 warm API 为 2.02 s；剩余主耗时在 GPU load/engine barrier。


v2.19 CUDA GET 的正确性 fence 增加了每次操作的临时 pinned host staging、H2D copy、
CUDA stream 同步及相关分配/注册成本；其内存峰值随并发 GET payload 增长。这是安全
direct-GPU retry fencing 落地前的已知性能取舍，不应按旧版 direct-GPU GET 数据外推。

### 3.7 已知问题 / 排查

**关闭 vLLM 客户端。** 直接使用 `DfkvDeviceClient` 时，先停止提交请求，等前台 I/O
结束后再调用 `close()`。首次调用负责清理，后续调用直接返回。客户端统计和节点延迟
采集线程空闲时不会阻止客户端回收。关闭期间跳过的采集不计为失败。若工作线程释放了
最后一个客户端引用，句柄会在该线程的回调结束后释放。

**关闭等待没有时间上限。** 为防止统计线程访问已释放的句柄，正在读取的快照必须先结束。
等待超过 2 秒只会记录告警。若原生读取一直不返回，执行清理的线程可能一直阻塞，
包括垃圾回收触发 `__del__()` 的线程。清理若被中断，后续调用不会重试，句柄可能保留到进程退出。

| 现象 | 原因 / 解 |
|---|---|
| 写成功但**读永不命中** | 未同时设置 `--prefix-caching-hash-algo sha256` 与固定 `PYTHONHASHSEED`（当前连接器会启动失败）；或所有实例 seed 不同；或 effective namespace / canonical object key 不一致 |
| 命中后输出/shape 错误 | 同一 namespace+key 被不同 dtype/page/shape/layout 复用；这是 type-safety violation。停写，bump source-controlled raw-layout ID 并同时发布所有 writer/reader |
| 每个 RDMA `put` 失败 `rc=-1` | `members` 指了 `--port` 而非 `--rdma-port` |
| `ibv_reg_mr` 失败 / 无 GPUDirect | GPU 节点没加载 `nvidia-peermem` |
| CUDA GET pinned allocation / MR 注册失败或吞吐下降 | v2.19 GET 需要按并发 payload 分配临时 pinned host staging，并执行 H2D copy + stream 同步；检查容器/systemd memlock 与宿主机 pinned-memory 容量，压测实际并发和块大小 |
| 首 token 偶发慢 ~2s | 每 DP rank 一次性 Triton JIT（非 bug）；预热可消 |
| 异构 HCA 的 SG 宽度不同 | binary SG 坐标把宽度纳入 key；不同宽度互相 cold miss。要共享就统一有效宽度 |

---

## 4. LMCache 对接

把 vLLM 的 KV cache 经 LMCache 卸载到 dfkv 集群。**两条路径，按 LMCache 运行模式选**：

1. **in-process `remote_storage_plugin`**（§4.1–4.4）：经典单进程 LMCache
   （`LMCacheConnectorV1`），`DfkvConnectorAdapter` + `DfkvConnector(RemoteConnector)`。
2. **MP-server L2 adapter**（§4.5）：LMCache 多进程 server（`lmcache server` +
   `LMCacheMPConnector`），**多 KV-group 模型（GLM-5.1/5.2 DSA、DeepSeek-V4-Flash）的
   唯一可用路径**，走 `dfkv_connector.l2_adapter.DfkvL2Adapter`。

### 4.1 前置条件与安装（in-process 路径）

| 角色 | 跑什么 | 要求 |
|---|---|---|
| **推理节点** | vLLM + LMCache + dfkv connector | GPU；vLLM、LMCache（`>=0.4.5,<0.5.7`；MP-server L2 adapter 需 ≥0.4.7，其接口按 0.4.7 / 0.5.0 / 0.5.3 / 0.5.4 的签名测试，真机端到端为 0.4.7；上限排除 0.5.7：它新增 adapter 未实现的抽象方法，且把 `lmcache.v1.storage_backend` 移到 `lmcache.inprocess.v1.storage_backend`，in-process connector 也无法 import。因此新装会解析到 0.5.6，要求 LMCache ≥0.5.7 的 vLLM 环境会出现依赖冲突）；connector 纯 Python（ctypes 调 `libdfkv.so`），无 ABI 匹配问题 |

网络：推理节点须能 TCP 连到每台缓存节点的 dfkv 端口；走 RDMA 则两端须在同一 IB/RoCE 网络。

```bash
source /path/to/your/vllm-venv/bin/activate
# 在源码仓或 release tarball 解压根目录执行；两个 sibling source root 必须一起保留。
python -m pip install integration/common integration/lmcache
export DFKV_LIB=<LIBDFKV>                        # 指向部署好的 libdfkv.so
```

### 4.2 LMCache 配置 `lmcache.yaml`

**TCP 版**（最简单，先跑通用这个）：

```yaml
chunk_size: 16            # 每 chunk 的 token 数；dfkv 不限块大小，可调大
local_cpu: false
save_chunk_meta: false
remote_storage_plugins: ["dfkv"]
extra_config:
  remote_storage_plugin.dfkv.module_path: dfkv_connector.adapter
  remote_storage_plugin.dfkv.class_name:  DfkvConnectorAdapter
  # 静态成员：name=ip:TCP端口 逗号分隔；末尾 /<group> 任意填
  remote_storage_plugin.dfkv.url:         dfkv://c1=<CACHE1_IP>:18800,c2=<CACHE2_IP>:18800/g1
  remote_storage_plugin.dfkv.membership:  static
  remote_storage_plugin.dfkv.lib:         <LIBDFKV>
```

**RDMA 版**：URL 用 **RDMA 端口**（server `--rdma-port`），并给 vLLM
进程加 `export DFKV_RDMA=1`。单 fabric 节点可直接使用自动 active-HCA 发现；
生产多 fabric 节点必须用 `DFKV_RDMA_DEV` 配置同一份有序全轨列表。in-process
LMCache 可启用 `rail_affinity=true`，connector 在各 worker native open 前按
`metadata.local_worker_id` 收窄为 primary + fallback；缺少本地 rank 元数据时启动失败。

**🔴 生产多模型 / 多租户隔离（in-process 隔离能力的天花板）**

in-process connector 的 canonical namespace（`remote_connector.py:93-117`）字段中
`model_name` 来自 LMCache upstream `KVCacheMetadata`（必有）；`tenant_id`/`model_revision`
经 `getattr(metadata, "tenant_id", "default")` 读取——**上游 KunCacheMetadata 不含这两个
字段**，因此 in-process **`tenant_id` / `model_revision` 全部固定为 `"default"`，无法配置**。
**layout 参数变化不能用 revision 隔离**。

因此 LMCache in-process **只暴露一个隔离维度**：

| 维度 | 配置位点 | 示例 |
|---|---|---|
| ① Group（ring） | **`lmcache.yaml` 的 `url`**（`dfkv://<mds列表>/<group>`）| `dfkv://10.201.3.10:28150/glm-prod-chat` |
| ③ tenant | ❌ 不可配 | — |
| ④ revision | ❌ 不可配 | — |

**生产两套模型/两业务线和配置变化的 tenant 隔离 → 用 MP-server L2 adapter（§4.5）**
（全部字段可设）；in-process 场景要用，只能按业务线分 **group**（同 ring 硬件共
享但 namespace=业务隔离）：

```yaml
# 业务 chat
remote_storage_plugin.dfkv.url: dfkv://10.201.3.10:28150,10.201.3.11:28150/glm-chat

# 业务 coder (同模型、同布局时)
remote_storage_plugin.dfkv.url: dfkv://10.201.3.10:28150,10.201.3.11:28150/glm-coder
```

🔴 **同 group 同 model_name 参数变化（dtype/量化/层宽度任一变）不允许同 key 复用，
必须分新的 `<新名>` group tag**（如 `glm` → `glm-nvfp4-m2`）——因为
in-process 没有 revision 字段可以在编码路径起隔离效应。换一种理解：
**in-process 的 group tag 包揽 tenant+revision 应该充填的 namespace 角色**。

### 4.3 启动 vLLM（in-process 路径）

```bash
export LMCACHE_USE_EXPERIMENTAL=True
export LMCACHE_CONFIG_FILE=/path/to/lmcache.yaml
export DFKV_LIB=<LIBDFKV>
export DFKV_RDMA=1        # 只有走 RDMA 才加（TCP 不要加）

vllm serve <model_path> \
    --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \
    --port 18200 --host 0.0.0.0
```

**验证**：
1. **连接器已加载**（vLLM 启动日志，且没回退 blackhole）：
   `Discovered adapter: DfkvConnectorAdapter` / `DfkvConnector ready: membership=... endpoint=... rdma_pools=1 ...`。
   affinity 启用时还必须逐 worker 出现
   `LMCache dfkv rail affinity: ... local_rank=N/... selected=... primary=...`。
2. **缓存命中**：同一请求发两遍（或同 `--seed` 的 bench 跑两遍），第二遍
   `External prefix cache hit rate` > 0、TTFT 明显下降；也可开 `DFKV_ACCESS_LOG_ENABLED=1`
   看 `batch_set`/`batch_get` 命中。
3. **数据落盘**：缓存节点 `du -sh <数据盘>/dfkv` 增长。

bench 示例：

```bash
vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
  --dataset-name random --random-input-len 16000 --random-output-len 100 \
  --model <model_path> --base-url http://127.0.0.1:18200 \
  --num-prompts 20 --max-concurrency 10 --seed 1109
```

### 4.4 配置项参考（in-process）

`extra_config` 插件键（`remote_storage_plugin.dfkv.*`）：

| 键 | 必填 | 说明 |
|---|---|---|
| `module_path` / `class_name` | 是 | 固定 `dfkv_connector.adapter` / `DfkvConnectorAdapter` |
| `url` | 是 | `dfkv://<endpoint>/<group>`。static 模式 endpoint=`name=ip:port,...`；mds 模式 endpoint=MDS `ip:port` 列表 |
| `membership` | 否 | **`mds`（默认）** 或 `static` |
| `lib` | 否 | `libdfkv.so` 路径（覆盖 `DFKV_LIB`） |
| `mds_poll_ms` | 否 | mds 模式轮询间隔，默认 3000 |
| `rail_affinity` | 否 | 默认 `false`；仅 in-process 路径按 LMCache `local_worker_id` 选择 per-worker primary |
| `rail_affinity_fallbacks` | 否 | 默认 `1`；均匀错开的 fallback 数（不取相邻轨），`0` 为严格 one-rank/one-rail |

也支持简写 URL 直连（`plugin://dfkv` 场景 URL 即成员串），此时 knob 全走默认
（membership=mds、lib 走 env）。

环境变量（连接器专属；通用项见 §1）：

| 变量 | 默认 | 说明 |
|---|---|---|
| `DFKV_CONNECTOR_GET_PARALLELISM` | 1 | 并行 batched-get 组数（GET worker 数，提高可降 TTFT；PUT 另有同样数量的 worker，exists 探测单独一个 worker，lookup 不排在 GET/PUT 之后） |
| `DFKV_CONNECTOR_BATCH_MAX_KEYS` | 512 | 单次 native 批量最大 key 数 |
| `DFKV_CONNECTOR_ASSUME_EXISTS` | 0 | 跳过远程 contains 检查（调试） |
| `DFKV_CONNECTOR_EXISTS_TTL_S` | 60 | 进程内 exists 缓存里“存在”结论的有效期（秒），到期后重新问 ring；`0` = 不过期。无论取值，GET 未命中会立即忘掉该 key。此前该缓存没有过期：server 淘汰后同一前缀一直“报命中 → 加载失败 → 重算 → 不重存”，直到进程重启 |

### 4.5 MP-server L2 adapter（`LMCacheMPConnector`，多 KV-group 模型）

LMCache 多进程 server 经 `L2AdapterInterface`（而非上面的 in-process
`remote_storage_plugins`）驱动远端层。`DfkvL2Adapter` 实现该接口，经 LMCache 内置
`plugin` L2 adapter 加载：

```bash
# 1) 启动 MP server，dfkv 作远端（L2）层：
lmcache server --port 6555 --max-workers 8 --l1-size-gb 80 \
  --eviction-policy LRU --chunk-size 256 \
  --l2-adapter '{"type":"plugin",
    "module_path":"dfkv_connector.l2_adapter",
    "class_name":"DfkvL2Adapter",
    "config_class_name":"DfkvL2AdapterConfig",
    "adapter_params":{
      "url":"dfkv://<mds_ip:port,...>/<group>",
      "membership":"mds",
      "lib":"/path/to/libdfkv.so",
      "model_name":"<exact-model-or-deployment-identity>"}}'

# 2) vLLM 指向 MP server（注意 --no-enable-prefix-caching 把全部 KV 复用交给 LMCache）：
vllm serve <model> --tensor-parallel-size 8 --no-enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both",
    "kv_connector_extra_config":{"lmcache.mp.port":6555}}'
```

`adapter_params` 完整字段（全部可选除非标注必填，经 `from_dict` 校验
`l2_adapter.py:150-165`）：

| 字段 | 必填 | 默认 | 说明 |
|---|---|---|---|
| `url` | ✅ | — | `dfkv://<endpoint>/<group>`。`membership="mds"`（默认）时 `<endpoint>` 是**逗号分隔的 MDS ip:port 列表**（多副本自动 failover/round-robin），`group` 是 client 可见的 ring 名。例：`"dfkv://10.201.3.10:28150,10.201.3.11:28150/glm"`。`membership="static"` 时 `<endpoint>` 是字面 member 字符串（如 `"smoke0064=192.168.5.1:28301"`），`group` 同义 |
| `membership` | — | `"mds"` | `"mds"`（生产推荐，动态发现 server）或 `"static"`（简单/测试场景） |
| `lib` | — | `DFKV_LIB` env / 系统路径 | `libdfkv.so` 路径（必须 v2 SOVERSION，无 v1.x 兼容） |
| `model_name` | ✅ | — | **MP-server 不会从 runtime metadata 自动提供**，须显式写（见下方「多模型隔离」约束），影响 canonical namespace |
| `tenant_id` | — | `"default"` | tenant 配额/billing 身份（`docs/ARCHITECTURE.md` §8），同模型多业务共用环时可显式区分（§5 key 隔离 §①） |
| `model_revision` | — | 同 `model_name` | 模型 revision/版本标签——同 model_name 但权重/布局变化时**必须区分**（§5 key 隔离 §②） |
| `mds_poll_ms` | — | `3000` | 客户端 MDS 环重新发现间隔（毫秒） |
| `num_workers` | — | `8` | 客户端 I/O 并发度 |
| `max_capacity_gb` | — | `0` | > 0 时启用 LMCache 聚合 L2 切割（见 §4.6.6）；0 = 容量交给 dfkv 自管 |
| `key_includes_model` | — | `false` | 把 `ObjectKey.model_name` 编进每个对象 key。一个 MP server 经同一 adapter 服务多个模型时必须打开：关闭时 key 只含 chunk hash、rank、group、salt，两个模型在这几项相同时共用 key，一个读到另一个的字节（adapter 看到第二个 model name 时告警一次）。默认关闭是为了升级不丢缓存：打开后每个 key 都变了，此前存的对象全部找不到（相当于冷启动一次）。也可以每个模型用自己的 adapter（不同 `model_name` 即不同 namespace）。打开后 `cache_salt` 超过 212 字节（放不进 256 字节的 key 分量）时以其 SHA-256 入 key |

**MDS 列表的填写规则**：全部可用 MDS 副本的 `ip:port` 以逗号拼接，无空格。
client 启动时挨个尝试，失败自动下位。若以后只改了一处且其他已死/未在，
该副本依旧可用（membership 由 lease 管投入，不由列表管断路）。
示例（生产 3 副本 MDS 署）：

```json
"adapter_params":{
  "url":"dfkv://10.201.3.10:28150,10.201.3.11:28150,10.201.3.12:28150/glm",
  "membership":"mds",
  "lib":"/dfkv/lib/libdfkv.so",
  "model_name":"glm-5.2",
  "model_revision":"2026-08-04-nvfp4-m2",
  "tenant_id":"prod-chat",
  "num_workers":16}
```

adapter 配置里与 `model_name`、`model_revision`、`tenant_id`、`key_includes_model`
只差一两个字符的未知键（如 `model_revison`）启动时拒绝，规则同 HiCache（§2.1）。

#### 多模型/多租户配置（对应 §5 四维度）

| 维度 | 配置位点 | 示例 |
|---|---|---|
| ① Group | `url` 末尾 `/<group>` | `dfkv://10.201.3.10:28150/glm-prod-chat` |
| ③ tenant_id | `adapter_params.tenant_id` | `"tenant_id":"prod-chat"` |
| ④ model_name | `adapter_params.model_name`（**必填**） | `"model_name":"glm-5.2"` |
| ④ model_revision | `adapter_params.model_revision` | `"model_revision":"nvfp4-2026-08"` |

完整生产示例（同模型同参数量化，两业务线分 group + 分 tenant）：

```json
// chat
{
  "adapter_params":{
    "url":"dfkv://10.201.3.10:28150,10.201.3.11:28150/glm-chat",
    "model_name":"glm-5.2",
    "model_revision":"nvfp4-2026-08",
    "tenant_id":"prod-chat"}
}
// coder
{
  "adapter_params":{
    "url":"dfkv://10.201.3.10:28150,10.201.3.11:28150/glm-coder",
    "model_name":"glm-5.2",
    "model_revision":"nvfp4-2026-08",
    "tenant_id":"prod-coder"}
}
```

**vs in-process**：只有 MP-server L2 adapter 能配置 tenant_id/model_revision；
in-process 上游 metadata 无这两项（见 §4.3 🔴）。对生产参与 tenant 配额或
参数变化隔离场景的**唯一选项是本 adapter**。MP-server API 不提供足以证明 byte-identical MLA replica 的 model/PP
元数据，因此对象 key 始终保留 `world_size/global_rank` identity，并拒绝手工折叠开关。
server 的 pinned L1 arena 在 LMCache 传入 `l1_memory_desc` 时自动注册 RDMA 零拷贝。
load 校验长度：命中的值长度必须等于目标 buffer 的长度（store 写的是整个 `byte_array`），否则按未命中报告并计入 `load_length_mismatches`（首次告警）——同 key 下另一布局（dtype、模型）存的值或被截断的值不再被当作本对象加载。adapter 配了 `serde_config`（LMCache 套 serde wrapper，值是序列化后变长的）时不做此校验。

实现要点：dfkv 无原生 eventfd，`DfkvL2Adapter` 用**后台 asyncio loop + 三个
`create_event_notifier`（store/lookup/load）+ done-callback** 把同步 ctypes 客户端桥接到
`L2AdapterInterface`；`ObjectKey` 经统一 codec 渲染为 §1.4 的 canonical object key。
已在 GLM-5.2（vLLM 0.23.0 + LMCache 0.4.7）真机验证：store → 重启（L1 清空）→ 从 dfkv
回载、prefill 跳过。单测 `integration/lmcache/tests/test_l2_adapter.py`（fake client）、
`test_l2_adapter_api.py`（对 LMCache 0.4.7 / 0.5.0 / 0.5.3 / 0.5.4 的 `L2AdapterInterface` 签名逐一校验：0.5.0 起 `submit_lookup_and_lock_task` 多一个位置参数 layout（0.5.3 起为 `group_layout_descs`），0.5.4 起 `Bitmap` 移到 `lmcache.lmcache_native`；此前 adapter 在 0.5.x 上能启动、第一次 prefetch 抛 `TypeError`，0.5.4 起直接 import 失败）+
集成测试 `test_l2_adapter_integration.py`（`DFKV_L2_URL`/`DFKV_L2_MEMBERSHIP` 指向真环）。

MP-server L2 adapter 只有一个共享 dfkv client，构造时没有单一物理 GPU local
rank，因此不应用 rank-local affinity；`adapter_params` 中也不接受这两个键。
需要 per-worker/HCA 映射时使用 §4.1–4.4 的 in-process 路径。

### 4.6 设计与实现

connector 移植自 dingofs 项目的 LMCache connector，与 HiCache 插件走同一套底层 KV 客户端。

**被取消 / 超时的 GET 与 L1 buffer。** LMCache 的阻塞 get 超过 `blocking_timeout_secs` 会
取消协程，但 native GET 在 worker 线程里停不下来，会继续往拿到的 L1 buffer 里写，直到返回。
connector 因此不在取消时把 buffer 还给 arena，而是等 native 调用返回后再还（还没开始执行的
调用立即还）；`batched_get`、`batched_get_non_blocking` 以及 native 调用抛错时同样处理。
此前取消时 buffer 立刻归还，迟到的写入会落在已被复用的 chunk 上（宿主进程内存损坏），批量
路径则在取消时整批不归还。

#### 4.6.1 整体架构（in-process 路径）

```
 vLLM (LMCacheConnectorV1, kv_both)
   └─ LMCache Engine
        └─ RemoteBackend ──创建──> DfkvConnectorAdapter (plugin://dfkv)
                                      └─ DfkvConnector(RemoteConnector)
                                           ├─ ExistsLRU            (本地存在性短路)
                                           └─ DfkvNativeClient     (ctypes + 线程池)
                                                └─ libdfkv.so (C ABI)
                                                     └─ KVClient ──一致性哈希──> dfkv cache nodes
```

- LMCache 把每个 prompt 切成 `chunk_size` token 的 **chunk**，对每个 chunk 做内容哈希得
  `CacheEngineKey`，再调 `RemoteConnector` 的 get/put/exists。
- `DfkvConnector` 把 `CacheEngineKey` 序列化成 binary object key，把 chunk 字节
  （`MemoryObj.byte_array`，LMCache 固定 host arena 的切片）经 `DfkvNativeClient`
  零拷贝交给 dfkv。
- dfkv `KVClient` 按 key 一致性哈希路由到 cache node，走 RDMA（或 TCP）读写。

#### 4.6.2 与 HiCache 插件的异同

| 维度 | HiCache（SGLang） | LMCache |
|---|---|---|
| 接口 | `HiCacheStorage`（batch_set_v1/get_v1…） | `RemoteConnector`（get/put/batched_\*…）/ L2 adapter |
| 底层 | `libdfkv.so`（ctypes）| 同 —— **相同** |
| key | canonical pool key（页 hash + 坐标/component） | canonical pool key（chunk hash + 坐标/component） |
| 块大小 | 固定页 | **任意**（`full_chunk_size_bytes`，可变长） |
| 零拷贝 buffer | SGLang host KV pool | LMCache `MixedMemoryAllocator` arena |

复用同一套 raw-value C ABI 与传输层；默认 namespace 含不同 layout ID，互不误读。

#### 4.6.3 相对 dingofs 版的两处实质改动

**① 任意块大小（含变长不满块）。** dingofs connector 把块硬编码 4 MiB（固定 io_uring
buffer）；dfkv 无此限制，直接存 LMCache 的 `full_chunk_size_bytes`（可几十 MiB）。
dfkv value 是 raw payload；权威存储长度保存在 store metadata 中并独立于 payload
返回。LMCache 的末个 chunk 可能不满，若用满块大小调用 fixed-size GET，会因
stored length 不等而 miss。变长 get 解决这个问题（另注：GET 目标 buffer
不可写/非连续时 native 层 fail-loud 抛错，向上冒泡为该 chunk miss，而非假命中，
见 **②** 的 pointers 一条）：
- C++：`KVClient::GetAuto(key, out, cap, *out_len)` /
  `BatchGetAuto(items, *out_lens)`；只要实际长度 `<= cap` 就返回 raw bytes 与长度。
- C ABI：`dfkv_get_auto` / `dfkv_batch_get_auto`。
- `BatchGetAuto` 复用 RDMA 零拷贝 `RangeInto` 路径：buffer 容量是上限，
  payload 直接散射进调用方 buffer，实际长度另行回传；connector 再调
  `reshape_partial_chunk(memory_obj, bytes_read)` 裁剪 shape。

**② pybind11 → ctypes。** dingofs 用 pybind11 原生模块（eventfd 完成队列）；dfkv 直接
ctypes 调 `libdfkv.so`（与 HiCache 插件一致）。C ABI 同步且内部线程安全：`dfkv_batch_*`
阻塞、内部线程池跨 owning node 并行 fan-out；成员 ring 有互斥锁，**一个 `dfkv_open_v2`
handle 可多线程共享**。`ctypes.CDLL` 调用期间释放 GIL，把阻塞调用派发到
`ThreadPoolExecutor` 即得真并发——无需原生 demux 线程或跨线程 Future 桥接。

#### 4.6.4 包结构与各文件职责

```
integration/lmcache/
├── pyproject.toml            # name="dfkv-connector"，纯 Python（py3-none-any wheel）
├── Makefile                  # make lib / wheel / install / test
└── src/dfkv_connector/
    ├── __init__.py           # 导出 DfkvConnector, DfkvConnectorAdapter
    ├── adapter.py            # ConnectorAdapter：dfkv:// URL + extra_config → connector
    ├── config.py             # parse_dfkv_url -> DfkvEndpoint（mds | static）
    ├── remote_connector.py   # DfkvConnector(RemoteConnector)
    ├── native_client.py      # DfkvNativeClient：ctypes + ThreadPoolExecutor
    ├── l2_adapter.py         # DfkvL2Adapter：MP-server L2 路径（asyncio + eventfd 桥）
    ├── key_mapper.py         # CacheEngineKey -> binary object key（完整 hash/ws/wid）
    ├── access_log.py         # 逐操作访问日志（默认关，DFKV_ACCESS_LOG_*）
    └── exists_cache.py       # ExistsLRU：「刚 put 又问存在」的远程往返短路
```

`native_client.py` 要点：
1. `load_lib(path)` 声明 v2 C ABI 的 `restype/argtypes`，包括
   `dfkv_open_v2`、raw-value get/batch/remove 和 memory registration；不探测或
   兼容 v1.x 构造符号。库路径优先级：显式 `lib` → `DFKV_LIB` →
   `$DFKV_BUILD/libdfkv.so` → dynamic-loader path。
2. 一个实例一个 handle：static/MDS 模式都在一次 `dfkv_open_v2` 中完成；
   对 `_collect_rdma_pools` 给出的区域调用 `dfkv_register_memory`，使 RDMA
   读写 host arena 切片无需逐操作 MR 注册；任何非零返回都会使启动失败，
   不会把 rejected arena 计作已注册。
3. 专用 `ThreadPoolExecutor(max_workers=get_parallelism)`，`loop.run_in_executor` 派发
   阻塞 ctypes 调用。`close()` 先停止接收新任务并等待已提交调用结束，再
   `dfkv_close`，避免 native handle 与在飞调用竞态。
4. 零拷贝指针：`(c_char*nbytes).from_buffer(mv)` 直接别名可写连续 buffer。PUT 对
   只读 buffer 退回 `from_buffer_copy` staging（数据先拷入 staging，再发 native）；
   **GET 不作 staging**——目标 buffer 不可写或非 C 连续时，在**所有 native 调用之前**
   `raise ValueError`（fail-loud，连接器上层把它当 miss 处理），绝不返回指向
   staging 副本的假命中。keepalive 对象保活到 C 调用返回。
5. 返回结构：`batch_set→(ok, per_key)`；`batch_get→(ok, per_key, lengths)`；
   `batch_exists→per_key`。

`remote_connector.py` 要点：put 按 `len(byte_array)` 真实大小存（不满块也按真实大小写）；
get 分配满块 buffer、变长 get 拿回 `(per_key, lengths)`，命中后满块直接返回、不满块
`reshape_partial_chunk` 裁剪，非法长度当安全 miss 丢弃；`batched_get*` 保持 LMCache
「连续前缀」语义；缓冲分配走 `local_cpu_backend.allocate(...)`（host arena 切片）。

#### 4.6.5 namespace、object key 与 raw layout

in-process connector 从 LMCache runtime metadata 取精确 `model_name`；MP-server
路径要求 `adapter_params.model_name`。namespace 始终绑定该 identity 与
`lmcache/raw-v1`，不接受 operator alias。

in-process `RemoteConnector` 原样保留 LMCache runtime `CacheEngineKey` 的
`world_size/worker_id`。replicated MLA 识别、rank 归一化和 single-writer 选择均由
LMCache `RemoteBackend` 负责；dfkv 不再二次折叠或条纹分工，避免 PP/sharded 内容别名，
也避免 LMCache 已选单 writer 后 connector 再丢弃部分 chunk。

LMCache 的 `CacheEngineKey` / `ObjectKey` 统一编码为 §1.4 的
self-delimiting binary pool key。完整 hash、框架给出的 world size/rank、cache group
和 salt/component 都是 identity；字段按长度分帧，因此 NUL、分隔符与非 UTF-8
字节不会截断或别名。MP-server 路径始终保留 `world_size/global_rank` identity；
在上游 API 能表达可验证的 replicated/sharded 布局之前，不折叠 rank。
dtype、chunk size、shape 或序列化顺序若在同一 model identity 下变化，必须 bump
source-controlled `lmcache/raw-v1` layout ID；dfkv raw value 没有 geometry guard。

成员发现：URL `dfkv://<endpoint>/<group>` 由 `membership` 决定解释——
**mds（默认）**把 endpoint/group 写入 v2 options，由 constructor 启动后台
发现；**static** 把 endpoint 作为字面成员串，`<group>` 不使用。MDS 模式首次
refresh 前 ring 可能为空，早期操作安全 miss（LMCache 重算）。

#### 4.6.6 remove / L2 淘汰与边界

- **remove 已支持**（dfkv 已有 `remove` RPC）：L2 adapter 设 `max_capacity_gb > 0` 即启用
  LMCache 的 L2EvictionController，超容量时 `DfkvL2Adapter.delete()` →
  `dfkv_batch_remove` 删块；in-process 的 `remove_sync` 同样由 `dfkv_remove` 支撑。
  需要带 remove RPC 的 `libdfkv.so`/`dfkv_server`（旧库经 `supports_remove()` 探测，
  delete 路径降级为记日志的 no-op）。默认 `max_capacity_gb = 0` = 容量交给 dfkv 各节点
  自己的 LRU。
- **无枚举**：dfkv 无 listing RPC，`list()` 返回 `[]`；`batched_contains` 未实现。
- **RDMA MR 注册**：`_collect_rdma_pools` 取 LMCache `MixedMemoryAllocator.buffer`
  （一块连续 pinned tensor）的 `(addr, length)`，一次注册覆盖全部流量。分页 / P2P
  allocator（`enable_p2p=true`，无单一 buffer）暂不支持——打 warning 并退回逐操作 MR 注册。
- **大 chunk**：dfkv 无 4 MiB cap，但部署前应用真实 `full_chunk_size_bytes` 冒烟一次，
  确认 wire frame 接受大 value（默认上限 §1.2 `DFKV_RDMA_MAX_PAYLOAD_BYTES`=64MiB）。

#### 4.6.7 测试

- **C++ gtest**：`test/client/get_auto_test.cc` —— `GetAuto`/`BatchGetAuto` 覆盖满块、
  不满块、cap 过小（miss）、实际长度回传和双节点批量混合大小。
- **Python 冒烟**：`test/python/dfkv_lmcache_native_smoke.py` —— `DfkvNativeClient` 对接
  本地 `dfkv_server`，put→exists→变长 get（满块+不满块）逐字节校验，无需 torch/lmcache。
- **L2 adapter**：`integration/lmcache/tests/test_l2_adapter.py`（单测，fake client）、
  `test_l2_adapter_integration.py`（真环集成）。

### 4.7 实测结果（历史实测，参考）

> ⚠️ 下表是 **vLLM 0.21 + LMCache 0.4.5** 旧栈上的历史实测（相对收益方向仍
> 可参考），v2.0.0 原生身份/传输栈下的绝对值需以新实测与新部署为准。

环境：单 GPU 主机（vLLM 0.21 + LMCache 0.4.5，历史实测）；dfkv = 2 节点 static 成员（TCP 18800 / RDMA
18801）；DeepSeek-R1-Distill-Qwen-32B（TP=1）；`chunk_size=16`（每 chunk ≈4 MiB）；
bench random 16000-in / 100-out，20 prompts，并发 10，同 `--seed`。冷遍写入约 **81 GB**。

| 遍次 | 传输 | External 命中率 | 时长(s) | Mean TTFT(ms) | Median TTFT(ms) | TPOT(ms) | 吞吐(tok/s) | 失败 |
|---|---|---|---|---|---|---|---|---|
| 冷（写入）| TCP | 0% | 181.6 | 62494 | 82321 | 114.1 | 1774 | 0/20 |
| 热（满命中）| TCP | 100% | 126.5 | 42495 | 55981 | 86.5 | 2547 | 0/20 |
| 热（满命中）| **RDMA** | **100%** | **68.7** | **21914** | **28638** | **57.4** | **4688** | 0/20 |

- 缓存复用（RDMA 满命中 vs 冷遍）：Mean TTFT **−65%**，吞吐 **+164%**。
- RDMA vs TCP（同 100% 命中）：Mean TTFT **−48%**，吞吐 **+84%**（TCP 下 KV 加载带宽是
  瓶颈，换 RDMA 后命中收益才完全释放）。
- `chunk_size=16` 每 chunk ≈4 MiB（旧 dingofs 上限），dfkv 正常存取——**任意块大小已验证**。

**纯传输对比**（并发 1、output 1、100% 命中，单请求只测「从 dfkv 加载 16000-token
prompt ≈4 GB KV」的 TTFT）：

| 传输 | Mean TTFT(ms) | Median TTFT(ms) | P99 TTFT(ms) | 时长(s) | 输入吞吐(tok/s) |
|---|---|---|---|---|---|
| TCP | 3842 | 4033 | 4059 | 76.9 | 4166 |
| **RDMA** | **1211** | **1259** | **1311** | **24.2** | **13212** |

即单请求 KV 加载 RDMA ≈1.2s vs TCP ≈3.8s，**TTFT −68%（约 3.2×）**，均 20/20 成功。

### 4.8 已知问题 / 排查

- **vLLM 在请求被中止时崩溃**（历史实测栈 LMCache 0.4.5 + vLLM 0.21 观察）：在该旧栈上 `FINISHED_ABORTED` 时
  scheduler 进程 `vllm_v1_adapter.request_finished` 会 `assert self.lmcache_engine is not
  None` 崩溃。**与 dfkv 无关**（任何 remote backend 都触发），正常完成请求不走该路径；上游已知。
- **启动日志没有 `DfkvConnector ready`**：查 `lmcache.yaml` 的 `module_path/class_name/url`，
  及 connector 是否装进了 vLLM 用的那个 Python 环境。
- **全部 miss / 连不上**：确认推理节点能连缓存节点端口（TCP 用 `--port`，RDMA 用
  `--rdma-port`）；RDMA 还要确认 `DFKV_RDMA=1` 已设、`DFKV_RDMA_DEV` 指向与 server
  服务轨**同一 IB fabric** 的本机设备（§1.2 🔴）。**建连成功但 op 全部超时/瞬败** =
  跨轨黑洞的典型签名——client 与 server 各自的设备在不同 fabric 上，换对设备即愈。
- **端口被占用**：换一组端口（`--port/--rdma-port` 与 yaml URL 同步改）。

---

## 5. 共池、namespace/object key 与 raw layout（跨连接器）

**可以共用同一个 dfkv 集群/哈希环。** members/MDS group、transport 与容量是
control plane；不同模型和 runtime 共用节点与 LRU，不等于共用 cache identity。

默认自动 namespace 同时包含精确 runtime model identity 和 connector layout ID：
`sglang-hicache/raw-v1`、`vllm-multiwr-v5` 或 `lmcache/raw-v1`。因此同名模型在不同
runtime 默认也隔离。object key 再编码 pool、完整内容 hash、DP/TP/PCP/DCP/PP
坐标、cache group、component 和可选 binary SG 坐标。

**不一致的 namespace 或 object key = cold miss。** 这适用于 model identity、
parallel coordinates、component 或 scatter width 的任何差异。

**相同 namespace+key = 相同 raw payload layout 的强约定。** dfkv 不在 value 中
保存或校验 dtype、page/chunk size、shape、层顺序或 geometry。用相同 identity
写入不同布局是 type-safety violation，可能覆盖成可命中但不可解释的 bytes。
布局变化时必须 bump connector 的 source-controlled layout ID；跨 runtime 共享
只允许代码级、可审查的相同 namespace 与 canonical object-key schema，并须证明
payload bytes 完全兼容。

共池铁律：**control plane 可共享；identity 不同是冷缓存；identity 相同必须 byte-compatible。**

### 5.1 多模型/多租户生产隔离四维度

生产环境跑多套模型或同模型多业务时，按四个维度组合隔离（独立起效，全组合生效）。
**建议全部四列都设**，否则撞上跨写/错读开头后很难查。

#### ① Group（环归属）

同一个 etcd 里多个 group = 各自的 membership/ring。**不同业务线分 group**
（`mds_group`；in-process LMCache 的 `url` 尾段；MP-server 的 `url` 尾段）。
server 只入一个 group（flag），client 只看到本组 server，无跨组走 wire 的场景。
特殊场景（如 K3 KV pool 供同一模型多个 DP rank 共享）则有意共用同 group。

#### ② canonical namespace（模型身份 + 布局）

每条 connector 启动时浇出一个 sources-controlled namespace descriptor：
`model_identity` + `model_revision` + `tenant_id` + `dtype` + `block_tokens` +
`num_layers` + `tp/dp/pp_size` + `group_layout`。这些都进 BlockKey 的 SHA-256，任一不同
均冷 miss。**同名模型但参数/布局不同（dtype、量化、TP 组布局、header/cache dtype）必须
靠显式 `model_revision` 或 `tenant_id` 隔离**，否则高概率复用到不可解释的
bytes（见下）。

#### ③ tenant_id（配额与计费）

`tenant_id` 进 BlockKey（64-bit tenant hash）**且**进配额 admission（default+strict hash
表，`dfkv_tenant_quota.py` 管理）。生产多模型共环时，为每个业务线分配一个
tenant_id（如 `prod-chat`、`prod-coder`、`dev-ab`），可以同时拿到
*该业务的 usage 配额*与*身份隔离*。tenant_id 只影响 identity/quota，**不构成 ACL**——
任何能到达端口的 client 都可以自报 tenant_hash（`docs/ARCHITECTURE.md` §8）。

#### ④ model_name / model_revision（显式模型版本标签）

- `model_name`：精确模型 identity（如 `glm-5.2`、`deepseek-v2-lite`）。MP-server/
  in-process LMCache 必填（不自动从 runtime metadata 提供）。
- `model_revision`：同 `model_name` 但权重、量化、并发点切边时间不同（如
  `2026-08-04-nvfp4-m2`、`fp8-ep16-团子`）时的**必修标签**。默认值 = `model_name`；
  不同时**必须显式设置**，否则同 model_name 不同布局会命中成 byte-incompatible 冷数据。

### 5.2 三套生产配置实例

**A. 同模型不同业务线（同 group + 不同 tenant）**

```jsonc
// 业务 chat: url="dfkv://mds.../glm", tenant_id="prod-chat",
//                model_name="glm-5.2", model_revision="nvfp4-2026-08"
// 业务 coder: url="dfkv://mds.../glm", tenant_id="prod-coder",
//                 model_name="glm-5.2", model_revision="nvfp4-2026-08"
```
**效果**：同一 ring；quota 独立；key identity 互不可见（tenant hash 不同）。
生产建议：为每个 tenant_id 在 `dfkv_tenant_quota.py` 预置配额。

**B. 同模型不同参数量化（同 group + 不同 model_revision）**

```jsonc
// v1: model_name="deepseek-v4-flash", model_revision="fp8-ep8-0731"
// v2: model_name="deepseek-v4-flash", model_revision="nvfp4-0731"
```
**效果**：同 ring；identity 互 miss；不会被拉错 layout。布局切换（如 FP8
屁股换 NVFP4）必须 bump model_revision，不允许沿用默认。

**C. 业务线与模型交叉（多 group + 多 tenant）**

```jsonc
// chat:  mds_group=glm-chat,  tenant_id=prod-chat,   model_name="glm-5.2"
// coder: mds_group=glm-coder, tenant_id=prod-coder,  model_name="glm-5.2"
// k3:    mds_group=gcp-chat,  tenant_id=kimi-k3,     model_name="kimi-k3"
```
**效果**：三 ring；各 server 只入自身 group；互不可见（group 本身就是权限边）。
注意 server 只入一个 group——多业务线要么加节点独属 group，要么共用 group 靠 A/B 两
种组合区分。

### 5.3 排障看 namespace 的第一眼

冷缓存/miss 但 server 写入看起来正常的首要排查对象就是 namespace：

1. **init 行**（access log，见 access_log.md §1）：核对 `init(r0 <model> ...) : ok <membership>` 里的 model 与 endpoint 是否对得上该实例应入的 group/预期 revision。
2. **client INFO**（`dfkvctl clients --group <g>`）：现册 client 自报的 model_hash（tenant hash 的入口）与 target model_name/model_revision 是否匹配。
3. **命中率的 identity 欺诈**（hit_rate_funnel.md §①）：model_identity/pcp/dcp/
  group_layout 任一与预期不同但在同一 MDS group，可用 `dfkv_mds_group_version_skew`
  指标看环内 client 是否跑错版本。

### 5.4 🔴 对生产环境的硬性警告

1. **布局变化必须 bump 显式 revision**：dtype、量化、层数、TP/PCP/DCP/PP 维度任一
变化都改变 layout。`model_revision`（connector 级）或 connector 内部
source-controlled layout ID 必须同步更新；dfkv 本身不保存 header。
2. **v2 与 v1.x 不能混 wire**：v2 client/server 只收 epoch 6（TCP）/8（RDMA）frame，v1.40 前的
frame 会被 fast-reject（`wire.h:92-108`）。混合代际升级走 MDS 双协议
（DFKV_MDS_ACCEPT_LEGACY）的受控迁移，不允许双写数据面。
3. **operator 自定义 namespace 别名被拒**（03d7035）：v2.0.0 起 connector 只接受
source-controlled layout ID，不允许 runtime 传入部署标签当 payload schema。
4. **🔴 跨实例 L3 复用必须全实例 `PYTHONHASHSEED=0`**：vLLM block hash 跨进程
确定性靠固定种子；不设时跨实例命中率呈静默 0（与 replicated-MLA 修复前同签名）。

---

## 相关文档

- [DEPLOY.md](DEPLOY.md) — dfkv 集群（server + MDS）标准部署
- [ARCHITECTURE.md](ARCHITECTURE.md) — 存储/协议架构（wire 协议、log 存储引擎、RAM 热层）
- [datapath-perf-notes.md](datapath-perf-notes.md) — RDMA 数据面性能笔记（depth-flat、SG coalescing）
- [access_log.md](access_log.md) / [METRICS.md](METRICS.md) / [tracing.md](tracing.md) — 可观测性
- `integration/vllm/README.md` · `integration/lmcache/README.md` — 包内快速参考
- `docs/superpowers/specs/2026-06-18-dfkv-vllm-store-connector-design.md` — vLLM 连接器设计文档
