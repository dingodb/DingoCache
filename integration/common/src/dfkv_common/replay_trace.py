"""Opt-in ordered IO/prefix evidence and its fail-closed stream validator.

This is an observation format, not a cache-key or payload replay encoder.  The
only object identities emitted are native BlockKey filenames (16 hex tenant
hash + 32 hex object digest).  They remain sensitive pseudonyms: protect trace
files and apply an explicit retention policy.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import struct
import threading
import time
from pathlib import Path

from .identity import namespace_tenant_hash, pool_key_hash_field

SCHEMA_VERSION = 1
_BLOCK_KEY = re.compile(r"[0-9a-f]{48}\Z")
_BLOCK_HASH = re.compile(r"[0-9a-f]{64}\Z")
_OPERATIONS = {"put", "get", "get_auto", "exist", "retain", "remove"}
_STATUSES = {
    0: "DFKV_ST_OK", 1: "DFKV_ST_NOT_FOUND", 2: "DFKV_ST_CACHE_FULL",
    3: "DFKV_ST_QUOTA_EXCEEDED", 4: "DFKV_ST_IO_ERROR",
    5: "DFKV_ST_INVALID", 6: "DFKV_ST_RESOURCE_EXHAUSTED",
    7: "DFKV_ST_NO_COMPATIBLE_RAIL", 8: "DFKV_ST_LENGTH_MISMATCH",
    9: "DFKV_ST_PEER_COOLING", 10: "DFKV_ST_NO_ROUTE",
    11: "DFKV_ST_BAD_ARGUMENT",
}
_RETAINS = {
    0: "DFKV_RET_MISS", 1: "DFKV_RET_HIT_UNPROTECTED",
    2: "DFKV_RET_PROTECTED_NEW", 3: "DFKV_RET_REFRESHED",
    4: "DFKV_RET_UPGRADED", 5: "DFKV_RET_UNCHANGED", 6: "DFKV_RET_DENIED",
    7: "DFKV_RET_UNSUPPORTED", 8: "DFKV_RET_SKIPPED_DEBOUNCE",
    9: "DFKV_RET_ERROR",
}
_INSTANCES = itertools.count()
_INSTANCES_LOCK = threading.Lock()


def block_key_filename(key_namespace: bytes, object_key: bytes) -> str:
    """The exact native ``ToBlockKey(...).Filename()`` identity.

    No random per-process fingerprint is used, so the same canonical namespace
    and object key match across ranks and capture processes.
    """
    if not isinstance(key_namespace, bytes) or not isinstance(object_key, bytes):
        raise TypeError("namespace and object key must be bytes")
    framed = (b"DFKVKEY2" + struct.pack("<Q", len(key_namespace)) +
              key_namespace + struct.pack("<Q", len(object_key)) + object_key)
    return (f"{namespace_tenant_hash(key_namespace):016x}" +
            hashlib.sha256(framed).hexdigest()[:32])


def _next_instance() -> int:
    with _INSTANCES_LOCK:
        return next(_INSTANCES)


class ReplayTraceWriter:
    """One exclusively-owned JSONL stream, optionally rotated by byte size.

    ``path_prefix`` is a prefix, not an existing file to truncate.  Every open
    adds role/pid/capture/generation and uses O_EXCL|O_NOFOLLOW with mode 0600.
    No directory is created or removed.  The normal constructor records unknown
    initial inventory; ``initial_inventory_empty=True`` is solely an explicit
    caller assertion and is never inferred by the connector.
    """

    def __init__(self, path_prefix, *, role: str, key_namespace: bytes,
                 coordinates=None, initial_inventory_empty: bool = False,
                 max_bytes: int = 64 << 20):
        if not path_prefix:
            raise ValueError("empty replay trace path")
        if role not in {"native", "connector-prefix", "connector-vllm", "test"}:
            raise ValueError("unsupported replay trace role")
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer")
        self._base = os.fspath(path_prefix)
        self._role = role
        self._key_namespace = key_namespace
        self._coordinates = dict(coordinates or {})
        self._initial_empty = bool(initial_inventory_empty)
        self._max_bytes = max_bytes
        self._lock = threading.RLock()
        self._capture_wall_ns = time.time_ns()
        self._capture_monotonic_ns = time.monotonic_ns()
        self._capture_id = (
            f"{self._capture_wall_ns}-{os.getpid()}-{_next_instance()}")
        self._generation = 0
        self._sequence = 0
        self._local_call_sequence = 0
        self._fd = None
        self._bytes = 0
        self._paths = []
        self._closed = False
        self._write_errors = 0
        self._dropped_total = 0
        self._pending_drops = []
        self._open_generation(0)
        self._append("start", {
            "reason": "capture_start",
            "initial_inventory": {
                "state": "empty" if self._initial_empty else "unknown",
                "object_count": 0 if self._initial_empty else None,
            },
        })

    @classmethod
    def from_env(cls, *, role: str, key_namespace: bytes, coordinates=None):
        """Read opt-in configuration once; return ``None`` when disabled/failed."""
        prefix = os.environ.get("DFKV_REPLAY_TRACE_PATH")
        if not prefix:
            return None
        raw_max = os.environ.get("DFKV_REPLAY_TRACE_MAX_BYTES")
        try:
            max_bytes = 64 << 20 if not raw_max else int(raw_max, 10)
            if max_bytes < 0:
                raise ValueError("negative rotation size")
            return cls(prefix, role=role, key_namespace=key_namespace,
                       coordinates=coordinates, max_bytes=max_bytes)
        except (OSError, TypeError, ValueError):
            # Observation setup cannot become a cache startup/runtime error.
            return None

    @staticmethod
    def mark():
        return {"wall_start_ns": time.time_ns(),
                "monotonic_start_ns": time.monotonic_ns()}

    @property
    def paths(self):
        with self._lock:
            return tuple(self._paths)

    def _path_for(self, generation):
        return (f"{self._base}.{self._role}.{os.getpid()}."
                f"{self._capture_id}.g{generation}.jsonl")

    def _open_generation(self, generation):
        path = self._path_for(generation)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        flags |= getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, 0o600)
        self._fd = fd
        self._generation = generation
        self._bytes = 0
        self._paths.append(path)

    def _base_record(self, record_type, sequence):
        return {
            "schema_version": SCHEMA_VERSION,
            "record_type": record_type,
            "capture_id": self._capture_id,
            "capture_start_epoch_ns": self._capture_wall_ns,
            "capture_start_monotonic_ns": self._capture_monotonic_ns,
            "sequence": sequence,
            "generation": self._generation,
        }

    @staticmethod
    def _line(record):
        return (json.dumps(record, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")

    def _write_line(self, line):
        view = memoryview(line)
        while view:
            count = os.write(self._fd, view)
            if count <= 0:
                raise OSError("short replay trace write")
            view = view[count:]
            self._bytes += count

    def _write_record(self, record_type, body):
        sequence = self._sequence
        self._sequence += 1
        record = self._base_record(record_type, sequence)
        record.update(body)
        try:
            self._write_line(self._line(record))
        except (OSError, TypeError, ValueError):
            self._write_errors += 1
            self._pending_drops.append(sequence)

    def _note_unsequenced_drop(self):
        self._write_errors += 1
        self._pending_drops.append(None)

    def _flush_drops(self):
        if not self._pending_drops or self._fd is None:
            return
        drops, self._pending_drops = self._pending_drops, []
        numbered = [seq for seq in drops if seq is not None]
        body = {
            "dropped_sequence_begin": min(numbered) if numbered else None,
            "dropped_sequence_end": max(numbered) if numbered else None,
            "dropped_count": len(drops),
            "expected_dropped_count": len(drops),
        }
        self._dropped_total += len(drops)
        self._write_record("drop", body)

    def _rotate(self):
        next_generation = self._generation + 1
        self._write_record("rotation", {"next_generation": next_generation})
        os.close(self._fd)
        self._fd = None
        try:
            self._open_generation(next_generation)
        except OSError:
            self._write_errors += 1
            return
        self._write_record("start", {
            "reason": "rotation",
            "initial_inventory": {
                "state": "carried_from_same_capture", "object_count": None,
            },
        })

    def _append(self, record_type, body):
        with self._lock:
            if self._closed:
                return
            self._flush_drops()
            if self._fd is None:
                self._sequence += 1
                self._pending_drops.append(self._sequence - 1)
                return
            estimated = len(body) * 8 if body else 0
            if (self._max_bytes and self._bytes and
                    self._bytes + estimated + 512 > self._max_bytes):
                self._rotate()
            if self._fd is None:
                self._sequence += 1
                self._pending_drops.append(self._sequence - 1)
                return
            self._flush_drops()
            self._write_record(record_type, body)

    def observation_failed(self):
        """Make an observation serialization/alignment failure visible."""
        try:
            with self._lock:
                self._dropped_total += 1
            self._append("drop", {
                "dropped_sequence_begin": None, "dropped_sequence_end": None,
                "dropped_count": 1, "expected_dropped_count": 1,
                "reason": "record_serialization_failed",
            })
        except Exception:
            pass

    def record_prefix(self, mark, *, operation, probe_operation, pages,
                      coordinates=None, refresh=None, result=None):
        """Append one complete logical prefix event; never truncate its pages."""
        wall_end = time.time_ns()
        monotonic_end = time.monotonic_ns()
        try:
            native_pages = build_prefix_pages(
                pages["logical_keys"], pages["native_pages"],
                pages["native_results"], self._key_namespace)
            body = {
                "operation": operation,
                "probe_operation": probe_operation,
                "namespace_layout_generation": block_key_filename(
                    self._key_namespace, b""),
                "coordinates": dict(self._coordinates if coordinates is None
                                    else coordinates),
                "wall_start_ns": mark["wall_start_ns"],
                "wall_end_ns": wall_end,
                "monotonic_start_ns": mark["monotonic_start_ns"],
                "monotonic_end_ns": monotonic_end,
                "parent": {"state": "unknown", "reason": "not_supplied"},
                "expected_page_count": len(pages["logical_keys"]),
                "page_count": len(native_pages),
                "pages": native_pages,
            }
            if refresh is not None:
                body["refresh"] = refresh
            if result is not None:
                body["result"] = result
            self._append("prefix_exists", body)
        except Exception:
            self.observation_failed()

    def begin_vllm_call(self):
        """Identify one actual connector-native invocation, not a user request.

        The ordinal is invocation order for this capture only.  It is neither a
        retry ordinal nor an identifier accepted by the native C ABI.
        """
        try:
            with self._lock:
                ordinal = self._local_call_sequence
                self._local_call_sequence += 1
                return {
                    "capture_id": self._capture_id,
                    "ordinal": ordinal,
                    **self.mark(),
                }
        except Exception:
            self.observation_failed()
            return None

    def record_vllm_put(self, call, end, *, request_id, save_generation,
                        keys, results, event_parents):
        """Record a completed vLLM SAVE PUT and its actually published events.

        ``event_parents[i]`` is ``(child_hash, parent_hash, parent_object_key)``
        only after that item's ``BlockStored`` event was published.  Otherwise
        it is ``None`` and parentage remains explicitly unknown.  No raw object,
        token, route, pointer, or native-status substitute is serialized.
        """
        try:
            if len(keys) != len(results) or len(keys) != len(event_parents):
                raise ValueError("vLLM PUT keys/results/events differ")
            if not isinstance(request_id, str) or not request_id:
                raise ValueError("missing actual vLLM request id")
            ordinal = call["ordinal"]
            items = []
            for index, (key, code, event) in enumerate(
                    zip(keys, results, event_parents)):
                if type(code) is not int or code not in (0, 1):
                    raise ValueError("invalid connector PUT result")
                if event is None:
                    source_kind = "connector_put_object"
                    parent = {
                        "state": "unknown",
                        "reason": "no_published_vllm_block_event",
                        "block_hash_hex": None,
                        "native_key": None,
                    }
                    block_hash_hex = None
                else:
                    child_hash, parent_hash, parent_object_key = event
                    if (not isinstance(child_hash, (bytes, bytearray))
                            or len(child_hash) != 32):
                        raise ValueError("invalid published vLLM child hash")
                    block_hash_hex = bytes(child_hash).hex()
                    source_kind = "vllm_block_event"
                    if parent_hash is None:
                        if parent_object_key is not None:
                            raise ValueError("vLLM root with a parent key")
                        parent = {
                            "state": "root", "reason": None,
                            "block_hash_hex": None, "native_key": None,
                        }
                    else:
                        if (not isinstance(parent_hash, (bytes, bytearray))
                                or len(parent_hash) != 32
                                or not isinstance(parent_object_key, bytes)):
                            raise ValueError("invalid published vLLM parent")
                        parent = {
                            "state": "parent",
                            "reason": None,
                            "block_hash_hex": bytes(parent_hash).hex(),
                            "native_key": block_key_filename(
                                self._key_namespace, parent_object_key),
                        }
                items.append({
                    "input_index": index,
                    "block_key": block_key_filename(self._key_namespace, key),
                    "vllm_block_hash_hex": block_hash_hex,
                    "output_available": True,
                    "returned": code == 0,
                    "connector_result_code": code,
                    "connector_result_semantics": (
                        "dfkv_device_client_batch_put_sg_0_ok_1_failed"),
                    "dfkv_item_status": None,
                    "source_kind": source_kind,
                    "parent": parent,
                })
            body = {
                "operation": "batch_put_sg",
                "source_component": "vllm_save_worker",
                "request": {
                    "id": request_id,
                    "authority": "vllm_req_meta_req_id",
                    "save_generation": save_generation,
                    "save_generation_scope": "connector_save_fence_only",
                },
                "local_call": {
                    # The record envelope already supplies capture scope. Keep
                    # capture identity out of nested semantic comparison data.
                    "id": f"vllm-put:{ordinal}",
                    "ordinal": ordinal,
                    "scope": "connector_capture_local_not_native_receipt",
                    "native_receipt": {
                        "state": "unknown", "reason": "not_supplied_by_c_abi"},
                    "retry_ordinal": {
                        "state": "unknown", "reason": "not_supplied"},
                },
                "wall_start_ns": call["wall_start_ns"],
                "wall_end_ns": end["wall_start_ns"],
                "monotonic_start_ns": call["monotonic_start_ns"],
                "monotonic_end_ns": end["monotonic_start_ns"],
                "expected_item_count": len(keys),
                "item_count": len(items),
                "items": items,
            }
            self._append("vllm_connector_put", body)
        except Exception:
            self.observation_failed()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._fd is None:
                return
            capture_end_epoch_ns = time.time_ns()
            capture_end_monotonic_ns = time.monotonic_ns()
            sync_failed = False
            try:
                os.fsync(self._fd)
            except OSError:
                sync_failed = True
                self._write_errors += 1
            self._flush_drops()
            after_end = self._sequence + 1
            self._write_record("end", {
                "capture_end_epoch_ns": capture_end_epoch_ns,
                "capture_end_monotonic_ns": capture_end_monotonic_ns,
                "initial_inventory_state_at_end": (
                    "empty" if self._initial_empty else "unknown"),
                "write_error_count": self._write_errors,
                "final_fsync_error": sync_failed,
                "expected_record_count": after_end,
                "dropped_record_count": self._dropped_total + len(self._pending_drops),
                "durability": "fsync_before_end",
            })
            os.close(self._fd)
            self._fd = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def build_prefix_pages(logical_keys, native_pages, native_results, key_namespace):
    """Project exact ordered producer inputs to safe structured prefix pages.

    Each native descriptor carries the actual bytes used for its BlockKey, a
    producer-supplied storage kind and optional explicit component/SG fields.
    No pool geometry is inferred or rebuilt here.  Raw object bytes are consumed
    only for their stable digest and are not present in the returned records.
    """
    if not (len(logical_keys) == len(native_pages) == len(native_results)):
        raise ValueError("prefix page/native/result lengths differ")
    projected = []
    for page_index, (logical, descriptors, results) in enumerate(
            zip(logical_keys, native_pages, native_results)):
        field = pool_key_hash_field(logical)
        if len(field) < 4 or struct.unpack_from("<I", field)[0] != len(field) - 4:
            raise ValueError("invalid pool key hash field")
        raw_hash = field[4:]
        native_items = []
        if len(descriptors) != len(results):
            raise ValueError("native key/result lengths differ")
        for native_index, (descriptor, present) in enumerate(zip(descriptors, results)):
            if present is not None and type(present) is not bool:
                raise ValueError("prefix probe result must be bool or None")
            key = descriptor["key"]
            item = {
                "native_input_index": native_index,
                "block_key": block_key_filename(key_namespace, key),
                "storage_kind": descriptor["storage_kind"],
                "component": descriptor.get("component"),
                "component_index": descriptor.get("component_index"),
                "sg_group": descriptor.get("sg_group"),
                "sg_width": descriptor.get("sg_width"),
                "present": bool(present) if present is not None else None,
                "present_semantics": "connector_boolean_result_not_dfkv_status",
                "dfkv_status": None,
                "output_available": present is not None,
            }
            native_items.append(item)
        projected.append({
            "input_index": page_index,
            "logical_page_hash_hex": raw_hash.hex(),
            "logical_page_hash_byte_length": len(raw_hash),
            "native_items": native_items,
        })
    return projected


def _reject_constant(value):
    raise ValueError(f"nonfinite JSON number: {value}")


def _parse_float(value):
    import math
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"nonfinite JSON number: {value}")
    return number


def _object_without_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _is_uint(value):
    return type(value) is int and value >= 0


def _is_bool(value):
    return type(value) is bool


def _is_block_key(value):
    return isinstance(value, str) and _BLOCK_KEY.fullmatch(value) is not None


def _validate_times(record, errors, prefix=""):
    for field in ("wall_start_ns", "wall_end_ns", "monotonic_start_ns",
                  "monotonic_end_ns"):
        if not _is_uint(record.get(field)):
            errors.append(f"invalid_{prefix}{field}")
    for kind in ("wall", "monotonic"):
        start, end = record.get(f"{kind}_start_ns"), record.get(f"{kind}_end_ns")
        if _is_uint(start) and _is_uint(end) and end < start:
            errors.append(f"{prefix}{kind}_time_reversed")


def _validate_segment_payload(operation, payload, expected_total, errors):
    is_put = operation == "put"
    lengths_field = "segment_lengths" if is_put else "segment_capacities"
    count_field = "length_descriptor_count" if is_put else "capacity_descriptor_count"
    lengths = payload.get(lengths_field)
    pointer_count = payload.get("pointer_descriptor_count")
    length_count = payload.get(count_field)
    if not isinstance(lengths, list) or not all(_is_uint(v) for v in lengths):
        errors.append("invalid_sg_segments")
        return
    if (not _is_uint(pointer_count) or pointer_count != len(lengths) or
            not _is_uint(length_count) or length_count != len(lengths)):
        errors.append("sg_descriptor_count_mismatch")
    if payload.get("sum_valid") is not True:
        errors.append("invalid_sg_sum")
    elif sum(lengths) != expected_total:
        errors.append("sg_total_length_mismatch")


def _validate_batch(record, errors):
    operation = record.get("operation")
    if operation not in _OPERATIONS:
        errors.append("unknown_batch_operation")
    _validate_times(record, errors)
    items = record.get("items")
    expected = record.get("expected_item_count")
    if (not isinstance(items, list) or not _is_uint(expected) or
            not _is_uint(record.get("item_count")) or
            record.get("item_count") != expected or len(items) != expected):
        errors.append("batch_item_count_mismatch")
        return
    if not _is_block_key(record.get("namespace_layout_generation")):
        errors.append("invalid_namespace_layout_generation")
    valid_kinds = {
        "put": {"contiguous_put", "scatter_gather_put"},
        "get": {"contiguous_get"},
        "get_auto": {"contiguous_get", "scatter_gather_get"},
        "exist": {"key_only"}, "retain": {"key_only"}, "remove": {"key_only"},
    }
    indices = []
    saw_sg = False
    for item in items:
        if not isinstance(item, dict):
            errors.append("invalid_batch_item")
            continue
        required = {"input_index", "block_key", "output_available", "returned",
                    "status", "status_code", "requested_length", "capacity",
                    "stored_length", "stored_length_semantics", "payload"}
        if operation == "retain":
            required |= {"retain_result", "retain_result_code"}
        if not required.issubset(item):
            errors.append("missing_batch_item_fields")
        indices.append(item.get("input_index"))
        if not _is_uint(item.get("input_index")):
            errors.append("invalid_input_index")
        if not _is_block_key(item.get("block_key")):
            errors.append("invalid_block_key")
        available = item.get("output_available")
        if not _is_bool(available):
            errors.append("missing_output_availability")
        if available is not True:
            errors.append("incomplete_item_output")
        returned = item.get("returned")
        if available is not True or not _is_bool(returned):
            errors.append("invalid_item_output")
        status, code = item.get("status"), item.get("status_code")
        if operation in {"put", "get", "get_auto"}:
            if (not _is_uint(code) or code not in _STATUSES or
                    status != _STATUSES[code]):
                errors.append("unknown_or_mismatched_item_status")
            elif returned is not (code == 0):
                errors.append("returned_status_mismatch")
        elif status is not None or code is not None:
            errors.append("unexpected_key_only_status")

        requested = item.get("requested_length")
        capacity = item.get("capacity")
        stored = item.get("stored_length")
        semantics = item.get("stored_length_semantics")
        if operation == "put":
            if not _is_uint(requested) or capacity is not None or stored is not None:
                errors.append("invalid_put_lengths")
            if semantics != "not_returned":
                errors.append("invalid_stored_length_semantics")
        elif operation in {"get", "get_auto"}:
            if requested is not None or not _is_uint(capacity):
                errors.append("invalid_get_capacity")
            if operation == "get":
                if stored is not None or semantics != "not_returned":
                    errors.append("exact_get_capacity_mislabelled_as_length")
            elif returned is True:
                if not _is_uint(stored) or semantics != "actual_stored_length":
                    errors.append("missing_actual_stored_length")
                elif _is_uint(capacity) and stored > capacity:
                    errors.append("stored_length_exceeds_capacity")
            elif stored is not None or semantics not in {"not_returned", "not_available"}:
                errors.append("missing_output_relabelled_as_zero_or_length")
        elif (requested is not None or capacity is not None or stored is not None or
              semantics != "not_returned"):
            errors.append("invalid_key_only_lengths")

        if operation == "retain":
            retain = item.get("retain_result_code")
            if (not _is_uint(retain) or retain not in _RETAINS or
                    item.get("retain_result") != _RETAINS[retain]):
                errors.append("unknown_or_mismatched_retain_result")
            elif returned is not (retain in {1, 2, 3, 4, 5, 6, 8}):
                errors.append("retain_returned_result_mismatch")
        elif "retain_result" in item or "retain_result_code" in item:
            errors.append("unexpected_retain_result")

        payload = item.get("payload")
        if (not isinstance(payload, dict) or
                payload.get("kind") not in valid_kinds.get(operation, set())):
            errors.append("unknown_or_mismatched_payload_descriptor_kind")
            continue
        kind = payload["kind"]
        is_sg = kind in {"scatter_gather_put", "scatter_gather_get"}
        saw_sg = saw_sg or is_sg
        if is_sg:
            if record.get("payload_form") != "scatter_gather":
                errors.append("missing_sg_payload_form")
            _validate_segment_payload(
                operation, payload, requested if operation == "put" else capacity, errors)
        elif "payload_form" in record:
            errors.append("unexpected_sg_payload_form")
        if any(key in item for key in ("pointer", "payload_bytes", "route_key", "value")):
            errors.append("unsafe_item_field")
    if saw_sg and record.get("payload_form") != "scatter_gather":
        errors.append("missing_sg_payload_form")
    if not saw_sg and "payload_form" in record:
        errors.append("unexpected_sg_payload_form")
    if indices != list(range(expected)):
        errors.append("original_item_order_broken")
    if operation == "retain":
        retention = record.get("retention")
        if not isinstance(retention, dict):
            errors.append("missing_retention")
        else:
            mode_code = retention.get("mode_code")
            expected_mode = {0: "set", 1: "refresh"}.get(mode_code) if _is_uint(mode_code) else None
            if expected_mode is None or retention.get("mode") != expected_mode:
                errors.append("missing_or_unknown_retain_mode")
            if (not _is_uint(retention.get("ttl_s")) or
                    not _is_uint(retention.get("min_refresh_ms")) or
                    not _is_bool(retention.get("no_debounce"))):
                errors.append("invalid_retention_parameters")
    elif "retention" in record:
        errors.append("unexpected_retention")


def _validate_prefix(record, errors):
    if record.get("operation") not in {"batch_exists", "batch_exists_v2_pool"}:
        errors.append("unknown_prefix_operation")
    if record.get("probe_operation") not in {"exist", "retain_refresh"}:
        errors.append("unknown_prefix_probe_operation")
    refresh = record.get("refresh")
    if record.get("probe_operation") == "retain_refresh":
        if not isinstance(refresh, dict) or refresh.get("mode") != "refresh":
            errors.append("missing_prefix_refresh_mode")
    if refresh is not None:
        if (not isinstance(refresh, dict) or refresh.get("mode") != "refresh" or
                not _is_uint(refresh.get("ttl_s")) or refresh.get("ttl_s") != 0 or
                not _is_bool(refresh.get("attempted"))):
            errors.append("invalid_prefix_refresh")
    _validate_times(record, errors, "prefix_")
    if (not isinstance(record.get("parent"), dict) or
            record["parent"].get("state") != "unknown"):
        errors.append("unverified_parent_relationship")
    if not _is_block_key(record.get("namespace_layout_generation")):
        errors.append("invalid_namespace_layout_generation")
    pages = record.get("pages")
    expected = record.get("expected_page_count")
    if (not isinstance(pages, list) or not _is_uint(expected) or
            len(pages) != expected or not _is_uint(record.get("page_count")) or
            record.get("page_count") != expected):
        errors.append("prefix_page_count_mismatch")
        return
    indices = []
    for page in pages:
        if not isinstance(page, dict):
            errors.append("invalid_prefix_page")
            continue
        indices.append(page.get("input_index"))
        if not _is_uint(page.get("input_index")):
            errors.append("invalid_prefix_input_index")
        digest = page.get("logical_page_hash_hex")
        declared_length = page.get("logical_page_hash_byte_length")
        if (not isinstance(digest, str) or not digest or len(digest) % 2 or
                re.fullmatch(r"[0-9a-f]+", digest) is None):
            errors.append("invalid_logical_page_hash")
        elif (not _is_uint(declared_length) or declared_length == 0 or
                len(bytes.fromhex(digest)) != declared_length):
            errors.append("logical_page_hash_length_mismatch")
        native_items = page.get("native_items")
        if not isinstance(native_items, list):
            errors.append("invalid_prefix_native_items")
            continue
        native_indices = []
        for item in native_items:
            if not isinstance(item, dict):
                errors.append("invalid_prefix_native_item")
                continue
            native_indices.append(item.get("native_input_index"))
            if not _is_uint(item.get("native_input_index")):
                errors.append("invalid_prefix_native_input_index")
            required = {"native_input_index", "block_key", "storage_kind",
                        "component", "component_index", "sg_group", "sg_width",
                        "present", "present_semantics", "dfkv_status",
                        "output_available"}
            if not required.issubset(item):
                errors.append("missing_prefix_native_item_fields")
            if item.get("output_available") is not True:
                errors.append("incomplete_prefix_output")
            if type(item.get("present")) is not bool:
                errors.append("invalid_prefix_presence")
            if (item.get("present_semantics") !=
                    "connector_boolean_result_not_dfkv_status" or
                    "dfkv_status" not in item or item.get("dfkv_status") is not None):
                errors.append("invalid_prefix_presence_semantics")
            if not _is_block_key(item.get("block_key")):
                errors.append("invalid_prefix_block_key")
            storage_kind = item.get("storage_kind")
            component = item.get("component")
            component_index = item.get("component_index")
            if not isinstance(component, str) or not _is_uint(component_index):
                errors.append("invalid_prefix_component")
            if storage_kind == "pool":
                if item.get("sg_group") is not None or item.get("sg_width") is not None:
                    errors.append("unexpected_pool_sg_geometry")
            elif storage_kind == "sg_group":
                if (not _is_uint(item.get("sg_group")) or
                        not _is_uint(item.get("sg_width")) or item.get("sg_width") == 0):
                    errors.append("invalid_sg_group_geometry")
            else:
                errors.append("unknown_prefix_storage_kind")
        if native_indices != list(range(len(native_items))):
            errors.append("original_native_order_broken")
    if indices != list(range(expected)):
        errors.append("original_page_order_broken")
    if (record.get("probe_operation") == "retain_refresh" and
            isinstance(refresh, dict) and _is_bool(refresh.get("attempted"))):
        has_native_items = any(
            isinstance(page, dict) and isinstance(page.get("native_items"), list) and
            bool(page["native_items"]) for page in pages)
        if refresh["attempted"] is not has_native_items:
            errors.append("retain_attempt_native_items_mismatch")


def _validate_vllm_put(record, errors):
    if record.get("operation") != "batch_put_sg":
        errors.append("unknown_vllm_put_operation")
    if record.get("source_component") != "vllm_save_worker":
        errors.append("unknown_vllm_put_source")
    _validate_times(record, errors, "vllm_put_")
    request = record.get("request")
    if not isinstance(request, dict):
        errors.append("invalid_vllm_request")
    else:
        if not isinstance(request.get("id"), str) or not request["id"]:
            errors.append("invalid_vllm_request_id")
        if request.get("authority") != "vllm_req_meta_req_id":
            errors.append("invalid_vllm_request_authority")
        generation = request.get("save_generation")
        if not _is_uint(generation) or generation == 0:
            errors.append("invalid_vllm_save_generation")
        if request.get("save_generation_scope") != "connector_save_fence_only":
            errors.append("invalid_vllm_save_generation_scope")
    local = record.get("local_call")
    local_id = None
    if not isinstance(local, dict):
        errors.append("invalid_vllm_local_call")
    else:
        ordinal = local.get("ordinal")
        local_id = local.get("id")
        if not _is_uint(ordinal) or local_id != f"vllm-put:{ordinal}":
            errors.append("invalid_vllm_local_call_id")
        if local.get("scope") != "connector_capture_local_not_native_receipt":
            errors.append("overclaimed_vllm_local_call_scope")
        if local.get("native_receipt") != {
                "state": "unknown", "reason": "not_supplied_by_c_abi"}:
            errors.append("unverified_vllm_native_receipt")
        if local.get("retry_ordinal") != {
                "state": "unknown", "reason": "not_supplied"}:
            errors.append("unverified_vllm_retry_ordinal")

    items = record.get("items")
    expected = record.get("expected_item_count")
    if (not isinstance(items, list) or not _is_uint(expected) or
            record.get("item_count") != expected or len(items) != expected):
        errors.append("vllm_put_item_count_mismatch")
        return local_id
    indices = []
    for item in items:
        if not isinstance(item, dict):
            errors.append("invalid_vllm_put_item")
            continue
        indices.append(item.get("input_index"))
        if not _is_uint(item.get("input_index")):
            errors.append("invalid_vllm_put_input_index")
        if not _is_block_key(item.get("block_key")):
            errors.append("invalid_vllm_put_block_key")
        code = item.get("connector_result_code")
        if type(code) is not int or code not in (0, 1):
            errors.append("invalid_vllm_connector_result")
        if item.get("returned") is not (code == 0):
            errors.append("vllm_connector_result_mismatch")
        if item.get("output_available") is not True:
            errors.append("incomplete_vllm_put_output")
        if item.get("connector_result_semantics") != (
                "dfkv_device_client_batch_put_sg_0_ok_1_failed"):
            errors.append("invalid_vllm_connector_result_semantics")
        if item.get("dfkv_item_status") is not None or "dfkv_item_status" not in item:
            errors.append("fabricated_vllm_native_item_status")
        source_kind = item.get("source_kind")
        parent = item.get("parent")
        if not isinstance(parent, dict):
            errors.append("invalid_vllm_parent")
            continue
        if source_kind == "vllm_block_event":
            digest = item.get("vllm_block_hash_hex")
            if not isinstance(digest, str) or not _BLOCK_HASH.fullmatch(digest):
                errors.append("invalid_vllm_child_hash")
            state = parent.get("state")
            if state not in {"root", "parent"} or parent.get("reason") is not None:
                errors.append("unverified_published_vllm_parent")
            elif state == "root":
                if parent.get("block_hash_hex") is not None or parent.get("native_key") is not None:
                    errors.append("invalid_vllm_root_parent")
            else:
                block_hash = parent.get("block_hash_hex")
                if (not isinstance(block_hash, str)
                        or not _BLOCK_HASH.fullmatch(block_hash)
                        or not _is_block_key(parent.get("native_key"))):
                    errors.append("invalid_vllm_declared_parent")
        elif source_kind == "connector_put_object":
            if item.get("vllm_block_hash_hex") is not None:
                errors.append("unpublished_vllm_hash_claim")
            if parent != {
                    "state": "unknown",
                    "reason": "no_published_vllm_block_event",
                    "block_hash_hex": None, "native_key": None}:
                errors.append("unverified_vllm_unknown_parent")
        else:
            errors.append("unknown_vllm_put_source_kind")
        if any(key in item for key in (
                "object_key", "parent_object_key", "token_ids", "payload_bytes",
                "route_key", "pointer", "value")):
            errors.append("unsafe_vllm_put_item_field")
    if indices != list(range(expected)):
        errors.append("original_vllm_put_order_broken")
    return local_id


def _validate_replay_trace(paths):
    """Return validation, ordered records and exact per-input read identities."""
    records = []
    errors = []
    input_files = []
    for candidate in paths:
        path = os.fspath(candidate)
        previous_sequence = None
        digest = hashlib.sha256()
        byte_count = 0
        read_complete = True
        try:
            with open(path, "rb") as stream:
                for line_number, line in enumerate(stream, 1):
                    byte_count += len(line)
                    digest.update(line)
                    if not line.endswith(b"\n"):
                        errors.append(f"partial_line:{path}:{line_number}")
                    try:
                        record = json.loads(
                            line, parse_constant=_reject_constant,
                            parse_float=_parse_float,
                            object_pairs_hook=_object_without_duplicate_keys)
                    except (UnicodeDecodeError, ValueError, TypeError, RecursionError):
                        errors.append(f"invalid_json:{path}:{line_number}")
                        continue
                    records.append(record)
                    if isinstance(record, dict) and _is_uint(record.get("sequence")):
                        sequence = record["sequence"]
                        if previous_sequence is not None and sequence <= previous_sequence:
                            errors.append(f"file_sequence_not_increasing:{path}")
                        previous_sequence = sequence
        except OSError:
            read_complete = False
            errors.append(f"io_error:{path}")
        input_files.append({
            "path": path,
            "byte_count": byte_count,
            "sha256": digest.hexdigest() if read_complete else None,
            "read_complete": read_complete,
        })

    by_sequence = {}
    capture_ids = set()
    vllm_call_ids = set()
    for record in records:
        if not isinstance(record, dict):
            errors.append("nonobject_record")
            continue
        capture_id = record.get("capture_id")
        if not isinstance(capture_id, str) or not capture_id:
            errors.append("invalid_capture_id")
        else:
            capture_ids.add(capture_id)
        sequence = record.get("sequence")
        if not _is_uint(sequence):
            errors.append("invalid_sequence")
            continue
        if sequence in by_sequence:
            errors.append("duplicate_sequence")
        else:
            by_sequence[sequence] = record
        if type(record.get("schema_version")) is not int or record["schema_version"] != SCHEMA_VERSION:
            errors.append("unsupported_schema_version")
        if (not _is_uint(record.get("capture_start_epoch_ns")) or
                not _is_uint(record.get("capture_start_monotonic_ns"))):
            errors.append("invalid_capture_start_timestamp")
        if not _is_uint(record.get("generation")):
            errors.append("invalid_generation")
        record_type = record.get("record_type")
        try:
            if record_type == "drop":
                errors.append("dropped_records")
                if (not _is_uint(record.get("dropped_count")) or
                        not _is_uint(record.get("expected_dropped_count")) or
                        record["dropped_count"] != record["expected_dropped_count"]):
                    errors.append("drop_count_mismatch")
            elif record_type == "batch_io":
                _validate_batch(record, errors)
            elif record_type == "prefix_exists":
                _validate_prefix(record, errors)
            elif record_type == "vllm_connector_put":
                local_id = _validate_vllm_put(record, errors)
                if local_id is not None:
                    if local_id in vllm_call_ids:
                        errors.append("duplicate_vllm_local_call_id")
                    vllm_call_ids.add(local_id)
            elif record_type not in {"start", "rotation", "end"}:
                errors.append("unknown_record_type")
        except (AttributeError, TypeError, ValueError, IndexError, KeyError,
                OverflowError, RecursionError):
            errors.append("invalid_record_schema")
    if len(capture_ids) != 1:
        errors.append("mixed_or_missing_capture_id")

    ordered = [by_sequence[sequence] for sequence in sorted(by_sequence)]
    if [record["sequence"] for record in ordered] != list(range(len(ordered))):
        errors.append("sequence_gap")
    starts = [record for record in ordered if record.get("record_type") == "start"]
    rotations = [record for record in ordered if record.get("record_type") == "rotation"]
    ends = [record for record in ordered if record.get("record_type") == "end"]
    if not ordered or ordered[0].get("record_type") != "start":
        errors.append("missing_start")
    if len(ends) != 1 or not ordered or ordered[-1].get("record_type") != "end":
        errors.append("missing_or_unterminated_end")

    initial_inventory_state = None
    capture_start = None
    active_generation = None
    rotation_generation = None
    ended = False
    if starts:
        first = starts[0]
        first_inventory = first.get("initial_inventory")
        if first.get("generation") != 0 or first.get("reason") != "capture_start":
            errors.append("invalid_initial_generation")
        if not isinstance(first_inventory, dict):
            errors.append("invalid_initial_inventory")
        elif first_inventory.get("state") == "unknown":
            initial_inventory_state = "unknown"
            if first_inventory != {"state": "unknown", "object_count": None}:
                errors.append("invalid_initial_inventory")
            errors.append("initial_inventory_unknown")
        elif (first_inventory == {"state": "empty", "object_count": 0} and
              _is_uint(first_inventory.get("object_count"))):
            initial_inventory_state = "empty"
        else:
            errors.append("untrusted_initial_inventory")
        capture_start = (first.get("capture_start_epoch_ns"),
                         first.get("capture_start_monotonic_ns"))
    for record in ordered:
        if capture_start is not None and (
                record.get("capture_start_epoch_ns"),
                record.get("capture_start_monotonic_ns")) != capture_start:
            errors.append("capture_start_changed")
        if ended:
            errors.append("record_after_end")
            continue
        record_type = record.get("record_type")
        generation = record.get("generation")
        if rotation_generation is not None:
            if (record_type != "start" or record.get("reason") != "rotation" or
                    generation != rotation_generation or
                    record.get("initial_inventory") != {
                        "state": "carried_from_same_capture", "object_count": None}):
                errors.append("broken_rotation_chain")
            else:
                active_generation = generation
                rotation_generation = None
            continue
        if record_type == "start":
            if record is not ordered[0]:
                errors.append("unexpected_start")
        elif record_type == "rotation":
            if (active_generation is None or generation != active_generation or
                    not _is_uint(record.get("next_generation")) or
                    record.get("next_generation") != active_generation + 1):
                errors.append("broken_rotation_chain")
            rotation_generation = active_generation + 1 if active_generation is not None else None
            active_generation = None
        elif record_type == "end":
            if active_generation is None or generation != active_generation:
                errors.append("end_outside_active_generation")
            if (not _is_uint(record.get("capture_end_epoch_ns")) or
                    not _is_uint(record.get("capture_end_monotonic_ns"))):
                errors.append("invalid_capture_end_timestamp")
            elif (_is_uint(record.get("capture_start_monotonic_ns")) and
                  record["capture_end_monotonic_ns"] < record["capture_start_monotonic_ns"]):
                errors.append("capture_monotonic_time_reversed")
            if record.get("durability") != "fsync_before_end":
                errors.append("invalid_final_durability")
            if not _is_uint(record.get("write_error_count")) or record["write_error_count"] != 0:
                errors.append("writer_io_error")
            if record.get("final_fsync_error") is not False:
                errors.append("invalid_final_fsync")
            if record.get("initial_inventory_state_at_end") != initial_inventory_state:
                errors.append("end_inventory_state_mismatch")
            ended = True
        elif active_generation is None or generation != active_generation:
            errors.append("record_outside_active_generation")
        if record is ordered[0] and record_type == "start":
            active_generation = 0
    if rotation_generation is not None:
        errors.append("rotation_without_next_start")
    if ordered:
        final = ordered[-1]
        if final.get("record_type") == "end":
            if (not _is_uint(final.get("expected_record_count")) or
                    final.get("expected_record_count") != final["sequence"] + 1):
                errors.append("end_expected_record_count_mismatch")
            dropped = sum(record.get("dropped_count", 0) for record in ordered
                          if record.get("record_type") == "drop" and
                          _is_uint(record.get("dropped_count")))
            if (not _is_uint(final.get("dropped_record_count")) or
                    final.get("dropped_record_count") != dropped):
                errors.append("end_dropped_record_count_mismatch")
    report = {
        "complete_for_replay": not errors,
        "errors": sorted(set(errors)),
        "capture_id": next(iter(capture_ids)) if len(capture_ids) == 1 else None,
        "record_count": len(ordered),
        "batch_count": sum(record.get("record_type") == "batch_io" for record in ordered),
        "prefix_event_count": sum(record.get("record_type") == "prefix_exists" for record in ordered),
        "rotation_count": len(rotations),
        "drop_count": sum(record.get("record_type") == "drop" for record in ordered),
    }
    vllm_put_count = sum(
        record.get("record_type") == "vllm_connector_put" for record in ordered)
    if vllm_put_count:
        # Keep the existing validation report shape for every legacy capture.
        report["vllm_connector_put_count"] = vllm_put_count
    return report, ordered, input_files


def validate_replay_trace(paths):
    """Fail closed unless every record belongs to one complete generation chain."""
    return _validate_replay_trace(paths)[0]


_COMPARISON_EXCLUDED_FIELDS = {
    "capture_id", "capture_start_epoch_ns", "capture_start_monotonic_ns",
    "capture_end_epoch_ns", "capture_end_monotonic_ns", "wall_start_ns",
    "wall_end_ns", "monotonic_start_ns", "monotonic_end_ns",
}


def _comparison_projection(record):
    return {key: value for key, value in record.items()
            if key not in _COMPARISON_EXCLUDED_FIELDS}


def _evaluate_replay_trace(paths):
    validation, records, input_files = _validate_replay_trace(paths)
    result = {
        "validation": validation,
        "input_files": input_files,
        "evaluation_state": "invalid" if validation["errors"] else "validated",
        "reason": "validation_failed" if validation["errors"] else None,
    }
    if not validation["complete_for_replay"]:
        if validation["errors"] == ["initial_inventory_unknown"]:
            result.update(evaluation_state="unknown", reason="initial_inventory_unknown")
        return result, []

    events = []
    encoded_projections = []
    capture_id = validation["capture_id"]
    for record in records:
        projection = _comparison_projection(record)
        encoded = json.dumps(projection, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=True, allow_nan=False).encode("ascii")
        encoded_projections.append(encoded)
        events.append({
            "event_id": (f"{capture_id}/g{record['generation']}"
                         f"/s{record['sequence']}"),
            "capture_id": capture_id,
            "generation": record["generation"],
            "sequence": record["sequence"],
            "record_type": record["record_type"],
            "projection_sha256": hashlib.sha256(encoded).hexdigest(),
        })
    result.update(
        source={"capture_id": capture_id, "schema_version": SCHEMA_VERSION},
        events=events,
        # Hashes are stable locators only. The comparator below compares the
        # complete canonical JSON bytes so bool/number and signed-zero values
        # cannot collapse through Python's type-coercing object equality.
        projection_sha256=hashlib.sha256(
            b"[" + b",".join(encoded_projections) + b"]").hexdigest(),
    )
    return result, encoded_projections


def compare_replay_traces(reference_paths, candidate_paths):
    """Compare only two finite, independently validated observation streams.

    Capture identity and measured timestamps are metadata, not compared cache
    behavior. Generation, sequence, complete ordered items and result/payload
    descriptors remain in the comparison. No parent/chain, ownership, eviction,
    or production hit-rate conclusion is inferred from these observations.
    Missing, malformed, mixed-capture and unknown-inventory inputs yield no
    equality verdict instead of comparing partial data.
    """
    reference = _evaluate_replay_trace(reference_paths)
    candidate = _evaluate_replay_trace(candidate_paths)
    result = {
        "comparison_scope": (
            "finite_validated_observations_without_capture_identity_or_timestamps"),
        "comparison_state": "not_established",
        "semantic_equal": None,
        "difference_count": None,
        "first_difference": None,
        "reference": reference[0],
        "candidate": candidate[0],
    }
    if reference[0]["evaluation_state"] != "validated" or \
            candidate[0]["evaluation_state"] != "validated":
        return result

    reference_events = reference[0]["events"]
    candidate_events = candidate[0]["events"]
    difference_count = 0
    first_difference = None
    for index, pair in enumerate(itertools.zip_longest(
            reference[1], candidate[1], fillvalue=None)):
        left, right = pair
        if left == right:
            continue
        difference_count += 1
        if first_difference is None:
            first_difference = {
                "alignment_index": index,
                "reference": (reference_events[index]
                              if index < len(reference_events) else None),
                "candidate": (candidate_events[index]
                              if index < len(candidate_events) else None),
            }
    result.update(
        comparison_state="compared",
        semantic_equal=difference_count == 0,
        difference_count=difference_count,
        first_difference=first_difference,
    )
    return result
