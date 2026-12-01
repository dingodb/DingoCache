# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""Data classes for DfkvStoreConnector."""

import hashlib

from collections.abc import Iterable, MutableSequence, Sequence
from dfkv_common import pool_key_hash_field, shard_key_affixes
from dataclasses import dataclass
from itertools import product

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashListWithBlockSize,
)

logger = init_logger(__name__)

# Bind cache layout, manager policy and stable draft/lookahead semantics to a
# new identity. Older payloads may have incompatible layouts or draft tails;
# they must cold-miss rather than enter the current restore path.
VLLM_RAW_LAYOUT = b"vllm-multiwr-v5"


def requires_request_level_loads(kv_cache_config) -> bool:
    """Use request identities when physical groups cannot share a block grid."""
    from .cache_api import is_full_attention

    groups = getattr(
        kv_cache_config, "transfer_groups", kv_cache_config.kv_cache_groups
    )
    return len(groups) > 1 or any(
        not is_full_attention(group) for group in groups
    )

def key_diagnostic_label(key: bytes) -> str:
    """Return the standard non-reversible diagnostic label for a store key."""
    try:
        return f"len={len(key)} sha256={hashlib.sha256(key).hexdigest()[:16]}"
    except Exception:
        # Diagnostics must never turn a successfully transferred key into an
        # application-visible failure.
        return "<key unavailable>"


def split_block_contiguous_runs(
    shape: Sequence[int],
    strides: Sequence[int],
    element_size: int,
    logical_blocks: int | None = None,
) -> tuple[int, list[tuple[int, int]]]:
    """Return ``(block_stride, [(offset, size), ...])`` in bytes.

    Dimension 0 indexes kernel blocks. If their count is a multiple of the
    allocator's logical block count, fold those kernel tiles into each logical
    block before deriving runs. Padded/transposed dimensions remain explicit.
    """
    if len(shape) != len(strides) or not shape:
        raise ValueError("shape and strides must have the same non-zero rank")
    if element_size <= 0 or any(int(n) <= 0 for n in shape):
        raise ValueError("shape dimensions and element_size must be positive")
    if any(int(s) < 0 for s in strides):
        raise ValueError("negative KV-cache strides are not supported")
    if logical_blocks is not None:
        if logical_blocks <= 0 or int(shape[0]) % logical_blocks:
            raise ValueError(
                f"kernel block count {shape[0]} does not divide into "
                f"{logical_blocks} logical blocks"
            )
        tiles = int(shape[0]) // logical_blocks
        if tiles != 1:
            shape = (logical_blocks, tiles, *shape[1:])
            strides = (int(strides[0]) * tiles, int(strides[0]), *strides[1:])

    block_stride = int(strides[0]) * element_size
    if block_stride <= 0:
        raise ValueError("KV-cache block stride must be positive")

    run_elems = 1
    run_start = len(shape)
    for dim in range(len(shape) - 1, 0, -1):
        if int(strides[dim]) != run_elems:
            break
        run_elems *= int(shape[dim])
        run_start = dim

    run_size = run_elems * element_size
    prefix_ranges = [range(int(shape[d])) for d in range(1, run_start)]
    offsets: list[int] = []
    seen_offsets: set[int] = set()
    for indices in product(*prefix_ranges):
        offset = sum(
            index * int(strides[dim])
            for dim, index in enumerate(indices, start=1)
        ) * element_size
        if offset not in seen_offsets:
            seen_offsets.add(offset)
            offsets.append(offset)
    if not offsets:
        offsets.append(0)

    runs = [(offset, run_size) for offset in offsets]
    previous_end = 0
    for offset, size in sorted(runs):
        if offset < previous_end or offset + size > block_stride:
            raise ValueError(
                "KV-cache in-block runs overlap or exceed block stride: "
                f"offset={offset} size={size} block_stride={block_stride}"
            )
        previous_end = offset + size
    return block_stride, runs

@dataclass(frozen=True, slots=True)
class SgLayoutGeometry:
    """Immutable pointer-arithmetic plan for one registered KV-cache group."""

    segment_bases: tuple[int, ...]
    block_strides: tuple[int, ...]
    segment_sizes: tuple[int, ...]
    segment_capacities: tuple[int, ...]
    segments_per_block: int
    logical_bytes_per_block: int

    @classmethod
    def from_layout(
        cls, layout: Sequence[tuple[int, int, int]]
    ) -> "SgLayoutGeometry":
        bases = tuple(entry[0] for entry in layout)
        strides = tuple(entry[1] for entry in layout)
        sizes = tuple(entry[2] for entry in layout)
        return cls(
            segment_bases=bases,
            block_strides=strides,
            segment_sizes=sizes,
            segment_capacities=sizes,
            segments_per_block=len(layout),
            logical_bytes_per_block=sum(sizes),
        )




@dataclass
class KeyMetadata:
    """Metadata for constructing pool keys."""

    model_name: str
    dp_size: int
    dp_rank: int
    tp_size: int
    tp_rank: int
    pcp_size: int
    pcp_rank: int
    dcp_size: int
    dcp_rank: int
    pp_size: int
    pp_rank: int
    group_id: int = 0
    pool_name: str = "kv"
    # How many distinct TP shares the group's objects split into, 0 for
    # tp_size. A GQA group with fewer KV heads than TP ranks has one share
    # per head group, the same in every TP size that keeps one head per rank.
    tp_shares: int = 0
    # Absolute [begin, end) layers of this PP stage; None without PP.
    layers: tuple[int, int] | None = None


@dataclass(order=True)
class PoolKey:
    """Key for addressing KV cache blocks in the distributed store."""

    key_metadata: KeyMetadata
    chunk_hash: str | bytes

    def __hash__(self):
        return hash(
            (
                self.key_metadata.model_name,
                self.key_metadata.dp_size,
                self.key_metadata.dp_rank,
                self.key_metadata.tp_size,
                self.key_metadata.tp_rank,
                self.key_metadata.pcp_size,
                self.key_metadata.pcp_rank,
                self.key_metadata.dcp_size,
                self.key_metadata.dcp_rank,
                self.key_metadata.pp_size,
                self.key_metadata.pp_rank,
                self.key_metadata.group_id,
                self.key_metadata.pool_name,
                self.key_metadata.tp_shares,
                self.key_metadata.layers,
                self.chunk_hash,
            )
        )

    def to_bytes(self) -> bytes:
        prefix, suffix = key_affixes(self.key_metadata)
        return prefix + pool_key_hash_field(self.chunk_hash) + suffix


def key_shard(md: KeyMetadata) -> tuple:
    """Which share of a block ``md``'s objects hold (key schema v3).

    Empty for a full replica (an MLA latent without CP), so instances that
    differ only in TP or DP address the same object. A TP share is named by
    its index among the group's distinct shares together with their count;
    PCP/DCP shards hold interleaved tokens of a block and keep their
    coordinates; a PP stage names its absolute layer range.
    """
    shard = []
    if md.tp_rank >= 0:
        shares = md.tp_shares or md.tp_size
        if shares > 1:
            shard.append(("tp", shares, md.tp_rank))
    if md.pcp_size > 1:
        shard.append(("pcp", md.pcp_size, md.pcp_rank))
    if md.dcp_size > 1:
        shard.append(("dcp", md.dcp_size, md.dcp_rank))
    if md.pp_size > 1:
        if md.layers is None:
            raise ValueError("a PP stage's keys need its absolute layer range")
        shard.append(("layers", *md.layers))
    return tuple(shard)


def key_affixes(md: KeyMetadata) -> tuple[bytes, bytes]:
    """The bytes of ``md``'s keys before and after the chunk hash field:
    ``PoolKey(md, h).to_bytes() == prefix + pool_key_hash_field(h) + suffix``."""
    return shard_key_affixes(
        pool=md.pool_name,
        shard=key_shard(md),
        group_id=md.group_id,
        component=VLLM_RAW_LAYOUT.decode("ascii"),
    )


class ChunkedTokenDatabase:
    """Maps token positions to store keys and GPU memory addresses."""

    def __init__(
        self,
        metadata: KeyMetadata,
        block_size: int,
        hash_block_size: int | None = None,
        cacheable: bool = True,
    ):
        self.metadata = metadata
        self.block_size = block_size
        self.hash_block_size = hash_block_size or block_size
        self.cacheable = cacheable
        if cacheable and self.block_size % self.hash_block_size != 0:
            raise ValueError(
                f"block_size ({self.block_size}) must be a multiple of "
                f"hash_block_size ({self.hash_block_size})"
            )
        self.kv_caches_base_addr: list[int] = []
        self.block_len: list[int] = []
        # Per-layer segment layout: (base_addr, block_stride, block_content).
        # Multiple entries may represent disjoint contiguous runs of one
        # strided layer. prepare_value emits them in canonical layer/run/block
        # order and always addresses the real physical block IDs.
        self._seg_layout: list[tuple[int, int, int]] | None = None
        self._geometry: SgLayoutGeometry | None = None

    def _make_key_by_hash(self, chunk_hash: str | bytes) -> PoolKey:
        return PoolKey(self.metadata, chunk_hash)

    def set_kv_caches_base_addr(self, kv_caches_base_addr: list[int]):
        self.kv_caches_base_addr = list(kv_caches_base_addr)
        if self._seg_layout is None:
            self._geometry = None

    def set_block_len(self, block_len: list[int]):
        self.block_len = list(block_len)
        if self._seg_layout is None:
            self._geometry = None

    def set_seg_layout(self, seg_layout: list[tuple[int, int, int]]):
        """Install exact per-run ``(base, block_stride, block_content)``."""
        for base, stride, content in seg_layout:
            if base < 0 or stride <= 0 or content <= 0 or content > stride:
                raise ValueError(
                    f"invalid seg layout entry: base={base:#x} "
                    f"stride={stride} content={content}"
                )
        self._seg_layout = list(seg_layout)
        self._geometry = SgLayoutGeometry.from_layout(self._seg_layout)

    @property
    def geometry(self) -> SgLayoutGeometry:
        """Return the immutable geometry shared by every request for this layout."""
        geometry = self._geometry
        if geometry is not None:
            return geometry
        if len(self.kv_caches_base_addr) != len(self.block_len):
            raise ValueError("legacy KV base and block-length tables differ")
        layout = tuple(
            (base, length, length)
            for base, length in zip(
                self.kv_caches_base_addr, self.block_len, strict=True
            )
        )
        geometry = SgLayoutGeometry.from_layout(layout)
        self._geometry = geometry
        return geometry

    def descriptor_shape(
        self, start: int, end: int, block_ids: Sequence[int]
    ) -> tuple[int, int, int]:
        """Return ``(segment_count, logical_bytes, first_block_id)``."""
        if (
            start < 0
            or end <= start
            or start % self.block_size != 0
            or (end - start) % self.block_size != 0
        ):
            raise ValueError(
                f"token range [{start}, {end}) must align to "
                f"block_size={self.block_size}"
            )
        start_block = start // self.block_size
        nblocks = (end - start) // self.block_size
        available = max(0, min(nblocks, len(block_ids) - start_block))
        if available != nblocks:
            raise ValueError(
                f"block table has {available} ids for "
                f"{nblocks} requested blocks at index {start_block}"
            )
        geometry = self.geometry
        return (
            geometry.segments_per_block * nblocks,
            geometry.logical_bytes_per_block * nblocks,
            int(block_ids[start_block]),
        )

    def fill_descriptors(
        self,
        start: int,
        end: int,
        block_ids: Sequence[int],
        pointers: MutableSequence[int],
        sizes: MutableSequence[int],
        offset: int = 0,
    ) -> int:
        """Fill flat descriptor arrays and return the first unused index."""
        segment_count, _, _ = self.descriptor_shape(start, end, block_ids)
        if offset < 0 or len(pointers) - offset < segment_count:
            raise ValueError("pointer descriptor array is too small")
        if len(sizes) - offset < segment_count:
            raise ValueError("size descriptor array is too small")
        geometry = self.geometry
        start_block = start // self.block_size
        end_block = end // self.block_size
        cursor = offset
        for base, stride, content in zip(
            geometry.segment_bases,
            geometry.block_strides,
            geometry.segment_sizes,
            strict=True,
        ):
            for block_index in range(start_block, end_block):
                pointers[cursor] = base + int(block_ids[block_index]) * stride
                sizes[cursor] = content
                cursor += 1
        return cursor

    def prepare_value(
        self, start: int, end: int, block_ids: list[int]
    ) -> tuple[list[int], list[int], int]:
        """Return one logical chunk's complete, canonically ordered SG vector."""
        segment_count, _, first_block_id = self.descriptor_shape(
            start, end, block_ids
        )
        addr_list = [0] * segment_count
        size_list = [0] * segment_count
        self.fill_descriptors(start, end, block_ids, addr_list, size_list)
        return addr_list, size_list, first_block_id

    def process_tokens(
        self,
        token_len: int,
        block_hashes: list[BlockHash],
        mask_num: int = 0,
    ) -> Iterable[tuple[int, int, PoolKey]]:
        """Process tokens and yield (start_idx, end_idx, pool_key) tuples.

        Args:
            token_len: Total number of tokens.
            block_hashes: Block hashes computed at ``hash_block_size`` granularity.
                When ``block_size > hash_block_size`` consecutive hashes are merged
                up to the group's ``block_size`` via ``BlockHashListWithBlockSize``.
            mask_num: Number of tokens to skip from the beginning.
        """
        if not self.cacheable or not block_hashes:
            return
        if self.block_size == self.hash_block_size:
            chunk_hashes: Iterable[BlockHash] = block_hashes
        else:
            chunk_hashes = BlockHashListWithBlockSize(
                block_hashes, self.hash_block_size, self.block_size
            )
        for chunk_id, h in enumerate(chunk_hashes):
            start_idx = chunk_id * self.block_size
            if start_idx >= token_len:
                break
            end_idx = min(start_idx + self.block_size, token_len)
            if start_idx < mask_num:
                continue
            yield start_idx, end_idx, self._make_key_by_hash(h.hex())

    def chunk_hash(self, chunk_id: int, block_hashes: list[BlockHash]) -> BlockHash:
        """The hash ``process_tokens`` keys chunk ``chunk_id`` by."""
        if self.block_size == self.hash_block_size:
            return block_hashes[chunk_id]
        return BlockHashListWithBlockSize(
            block_hashes, self.hash_block_size, self.block_size
        )[chunk_id]

    def boundary_chunk(
        self, boundary: int, block_hashes: list[BlockHash]
    ) -> tuple[int, int, PoolKey] | None:
        """The whole block holding a prefix's last token, keyed by the hash
        of that prefix (``boundary`` tokens) rather than of the block's end.

        A partial hash hit stores and loads the block whole: every object of
        a group has one size, and a hit ending at ``boundary`` recomputes
        whatever follows it in the block.
        """
        if boundary % self.hash_block_size:
            raise ValueError(
                f"boundary {boundary} is not a multiple of "
                f"hash_block_size={self.hash_block_size}"
            )
        if (
            not self.cacheable
            or boundary <= 0
            or boundary > len(block_hashes) * self.hash_block_size
        ):
            return None
        start = (boundary - 1) // self.block_size * self.block_size
        key_hash = block_hashes[boundary // self.hash_block_size - 1]
        return start, start + self.block_size, self._make_key_by_hash(key_hash.hex())


@dataclass
class LoadSpec:
    """Specification for loading KV cache from external store."""

    vllm_cached_tokens: int
    kvpool_cached_tokens: int
    can_load: bool
    token_len: int = 0


@dataclass
class RequestTracker:
    """Tracks per-request state across scheduler ticks."""

    req_id: str
    token_len: int
    allocated_block_ids: tuple[list[int], ...]
    num_saved_tokens: int = 0
    token_ids: list[int] | None = None
    # Snapshot of the prefill range length at tracker creation time.
    # For a fresh request this is len(prompt). For a resumed-from-preemption
    # request it includes previously-generated tokens, which are re-prefilled.
    prefill_end_tokens: int = 0
    # A SAVE published the prompt's partial tail; it is due once per request.
    partial_tail_sent: bool = False
    # An offload-only SAVE carries recurrent states off the scheduler block
    # grid. Like the tail, it may read blocks while num_saved_tokens is 0.
    has_pending_offload: bool = False

    def reset(self) -> None:
        self.token_len = 0
        self.allocated_block_ids = ()
        self.num_saved_tokens = 0
        self.token_ids = None
        self.prefill_end_tokens = 0
        self.partial_tail_sent = False
        self.has_pending_offload = False

    def update(
        self,
        new_block_ids: tuple[list[int], ...] | list[int],
    ) -> None:
        # Backward-compat: accept a single list (broadcast to single group).
        if isinstance(new_block_ids, list):
            new_block_ids = (new_block_ids,)
        if len(new_block_ids) != len(self.allocated_block_ids):
            raise ValueError(
                f"Group count mismatch: tracker has "
                f"{len(self.allocated_block_ids)} groups, update has "
                f"{len(new_block_ids)}"
            )
        for existing, new in zip(self.allocated_block_ids, new_block_ids, strict=True):
            if new:
                existing.extend(new)


@dataclass
class ReqMeta:
    """Per-request metadata for store put/get operations."""

    req_id: str
    token_len_chunk: int
    block_ids: tuple[list[int], ...]
    block_hashes: list[BlockHash]

    can_save: bool | None = None
    load_spec: LoadSpec | None = None
    current_event: torch.cuda.Event | None = None
    # Assigned by the worker when registering a SAVE, never a cache-key field.
    save_generation: int = 0
    # Position the scheduled step computes up to (the tracker's token length);
    # None when unknown, which places no step-end restriction.
    step_end: int | None = None
    # Recurrent-state blocks vLLM committed in this step, as
    # {kv cache group: {boundary tokens: block id}}, from the engine's
    # boundary-state hand-off. None when the engine offers no hand-off.
    state_blocks: dict[int, dict[int, int]] | None = None

    token_ids: list[int] | None = None
    # Retention TTL the worker applies to this request's saved chunks (SET);
    # 0 = best-effort. Never part of a cache key.
    retain_ttl_s: int = 0
    # Set only on the SAVE that first covers the whole prompt with partial
    # hash hits enabled: the worker then publishes the prompt's partial tail.
    num_prompt_tokens: int | None = None
    # Cache groups this SAVE covers; None = all. The worker splits a SAVE of
    # a hybrid model into its mutable-source groups, which the model step
    # waits for, and the rest, which it does not.
    save_groups: frozenset[int] | None = None
    # Prompt and lookahead policy needed by manager-owned STORE masks and
    # BlockStored events. Zero/None retain the legacy metadata behavior.
    prefill_end_tokens: int | None = None
    num_hash_lookahead_tokens: int = 0

    @staticmethod
    def from_request_tracker(
        tracker: RequestTracker,
        block_size: int,
        load_spec: LoadSpec | None = None,
        skip_save: bool | None = False,
        block_hashes: list[BlockHash] | None = None,
        num_prompt_tokens: int | None = None,
        with_token_ids: bool = True,
        hash_block_size: int | None = None,
        num_hash_lookahead_tokens: int = 0,
    ) -> "ReqMeta | None":
        """Create ReqMeta from a RequestTracker.

        ``num_prompt_tokens`` (partial hash hits only) makes the first SAVE
        that covers the whole prompt publish its partial tail, even without
        a new scheduler block to save.
        """
        if block_hashes is None:
            block_hashes = []
        input_token_len = tracker.token_len

        chunk_boundary = cdiv(tracker.num_saved_tokens + 1, block_size) * block_size
        num_tokens_to_save = input_token_len // block_size * block_size
        if hash_block_size is not None:
            # Lookahead hashes can trail computed KV by L tokens. Never move
            # the durable watermark over a key the engine has not emitted.
            num_tokens_to_save = min(
                num_tokens_to_save,
                len(block_hashes) * hash_block_size // block_size * block_size,
            )

        publish_tail = (
            num_prompt_tokens is not None
            and not tracker.partial_tail_sent
            and 0 < num_prompt_tokens <= input_token_len
        )
        if hash_block_size is not None and num_prompt_tokens is not None:
            from .cache_api import reusable_prefix_length

            boundary = reusable_prefix_length(
                num_prompt_tokens,
                num_hash_lookahead_tokens=num_hash_lookahead_tokens,
                alignment_tokens=hash_block_size,
            )
            publish_tail = publish_tail and boundary > 0 and (
                boundary % block_size != 0
                and boundary <= len(block_hashes) * hash_block_size
            )
        skip_save = skip_save or (
            num_tokens_to_save < chunk_boundary and not publish_tail
        )
        # A ReqMeta must never carry both a save AND a load.
        # The save would also be wasted work — the bytes are being looked up
        # in the store right now. Later cached_reqs steps save new tokens
        # normally.
        if load_spec is not None and load_spec.can_load:
            skip_save = True
        if skip_save and load_spec is None:
            return None

        if not skip_save:
            tracker.num_saved_tokens = num_tokens_to_save
            tracker.partial_tail_sent |= publish_tail

        # Only KV events read the token ids; without them the request's
        # whole token list would be pickled to every worker every step.
        token_ids = None
        if with_token_ids and tracker.token_ids:
            token_ids = tracker.token_ids

        if load_spec is not None and load_spec.can_load:
            logger.debug(
                "Scheduled to load %d tokens for request %s",
                load_spec.kvpool_cached_tokens,
                tracker.req_id,
            )
        else:
            load_spec = None

        logger.debug(
            "request:%s, meta save spec:%s, meta load spec:%s",
            tracker.req_id,
            not skip_save,
            load_spec,
        )
        return ReqMeta(
            req_id=tracker.req_id,
            token_len_chunk=num_tokens_to_save,
            block_ids=tracker.allocated_block_ids,
            can_save=not skip_save,
            load_spec=load_spec,
            block_hashes=block_hashes,
            token_ids=token_ids,
            step_end=input_token_len,
            num_prompt_tokens=(
                num_prompt_tokens if publish_tail and not skip_save else None
            ),
            prefill_end_tokens=tracker.prefill_end_tokens or num_prompt_tokens,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )


class DfkvStoreConnectorMetadata(KVConnectorMetadata):
    """Metadata passed from scheduler to worker."""

    def __init__(self, preempted_req_ids: set[str]):
        self.requests: list[ReqMeta] = []
        self.preempted_req_ids = preempted_req_ids

    def add_request(self, req_meta: ReqMeta) -> None:
        self.requests.append(req_meta)
