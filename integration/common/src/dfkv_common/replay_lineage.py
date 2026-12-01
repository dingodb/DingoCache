"""Strict, offline projection of declared vLLM parent metadata.

The input is finite connector metadata already held by the caller plus an
explicit native-key history inventory.  This module performs no I/O and does
not discover objects, routing anchors, generations, or chain owners.  It only
handles singleton ``BlockStored.block_hashes`` / ``parent_block_hash`` shapes
and their same-layout ``PoolKey`` object bytes; it is not a cross-connector
lineage format.

A null parent is a root only on an emitted ``vllm_block_event``.  In the real
worker that event shape excludes off-grid tail objects.  Placement-only and
unsupported source records never turn null, a route anchor, or a digest into a
root or parent.  Identical object declarations deduplicate only within one
request; equal native keys in different requests remain separate records.
Each nonempty request ID must be unique within one finite input: the supported
shape has no fragment/invocation discriminator, so repeated IDs are rejected
instead of being implicitly concatenated into fragments or a chain.
"""
from __future__ import annotations

import re
import struct

from .identity import pool_key_hash_field, shard_key_affixes
from .replay_trace import block_key_filename

SCHEMA_VERSION = 1
_POOL_MAGIC = b"DFKVPOOL\x03"
_NATIVE_KEY = re.compile(r"[0-9a-f]{48}\Z")
_PLACEMENT_SOURCES = {"offloaded", "placement", "route_anchor"}


def _record(request_id, path, *, child=None, parent=None,
            result="not_established", relation=None, reason=None):
    return {
        "request_id": request_id,
        "child_native_key": child,
        "parent_native_key": parent,
        "result": result,
        "relation": relation,
        "reason": reason,
        "path": path,
        "source_paths": [path],
    }


def _history(history_inventory):
    if not isinstance(history_inventory, (list, tuple)):
        return set(), ("invalid_history_inventory", "history_inventory")
    known = set()
    error = None
    for index, item in enumerate(history_inventory):
        path = f"history_inventory[{index}]"
        if not isinstance(item, dict):
            return set(), ("invalid_history_inventory", path)
        state = item.get("state")
        native_key = item.get("native_key")
        if state == "unknown":
            if native_key is not None:
                return set(), ("invalid_history_inventory", path + ".native_key")
            if error is None:
                error = ("history_inventory_incomplete", path)
        elif state == "known":
            if not isinstance(native_key, str) or not _NATIVE_KEY.fullmatch(native_key):
                return set(), ("invalid_history_inventory", path + ".native_key")
            known.add(native_key)
        else:
            return set(), ("invalid_history_inventory", path + ".state")
    return known, error


def _shard_axes(encoded):
    """Decode a v3 shard field's ``(axis, a, b)`` entries, None if malformed."""
    shard, offset = [], 0
    while offset < len(encoded):
        if len(encoded) - offset < 4:
            return None
        size = struct.unpack_from("<I", encoded, offset)[0]
        offset += 4
        if size == 0 or len(encoded) - offset < size + 8:
            return None
        try:
            axis = encoded[offset:offset + size].decode("ascii")
        except UnicodeDecodeError:
            return None
        offset += size
        a, b = struct.unpack_from("<II", encoded, offset)
        offset += 8
        shard.append((axis, a, b))
    return tuple(shard)


def _pool_affixes(object_key, child_hash):
    """Return affixes only for an exact canonical vLLM PoolKey encoding
    (key schema v3)."""
    if not isinstance(object_key, bytes) or not object_key.startswith(_POOL_MAGIC):
        return None
    offset = len(_POOL_MAGIC)

    def field(allow_empty=False):
        nonlocal offset
        if len(object_key) - offset < 4:
            return None
        size = struct.unpack_from("<I", object_key, offset)[0]
        offset += 4
        if (size == 0 and not allow_empty) or size > len(object_key) - offset:
            return None
        value = object_key[offset:offset + size]
        offset += size
        return value

    pool = field()
    page_hash = field()
    if pool is None or page_hash != child_hash.hex().encode("ascii"):
        return None
    shard = field(allow_empty=True)
    shard = None if shard is None else _shard_axes(shard)
    if shard is None or len(object_key) - offset < 4:
        return None
    group_id = struct.unpack_from("<I", object_key, offset)[0]
    offset += 4
    component = field()
    if component is None or len(component) > 256 or offset != len(object_key):
        return None
    try:
        prefix, suffix = shard_key_affixes(
            pool=pool, shard=shard, group_id=group_id, component=component)
    except (TypeError, ValueError):
        return None
    if object_key != prefix + pool_key_hash_field(child_hash.hex()) + suffix:
        return None
    return prefix, suffix


def _prepare(request_id, item, path, key_namespace):
    if not isinstance(item, dict):
        return _record(request_id, path, reason="invalid_object_metadata"), None
    source_kind = item.get("source_kind")
    if source_kind is None:
        return _record(request_id, path + ".source_kind",
                       reason="missing_source_kind"), None
    if source_kind != "vllm_block_event" and source_kind not in _PLACEMENT_SOURCES:
        return _record(request_id, path + ".source_kind",
                       reason="unsupported_source_kind"), None

    block_hashes = item.get("block_hashes")
    if (not isinstance(block_hashes, (list, tuple)) or len(block_hashes) != 1
            or not isinstance(block_hashes[0], bytes) or len(block_hashes[0]) != 32):
        return _record(request_id, path + ".block_hashes",
                       reason="invalid_child_block_hash"), None
    child_hash = block_hashes[0]
    object_key = item.get("object_key")
    affixes = _pool_affixes(object_key, child_hash)
    if affixes is None:
        return _record(request_id, path + ".object_key",
                       reason="noncanonical_object_key"), None
    child = block_key_filename(key_namespace, object_key)

    if source_kind in _PLACEMENT_SOURCES:
        result = _record(request_id, path + ".source_kind", child=child,
                         reason="placement_only")
        return result, (
            source_kind, object_key, child_hash, item.get("parent_block_hash"))
    if "parent_block_hash" not in item:
        return _record(request_id, path + ".parent_block_hash", child=child,
                       reason="missing_parent_metadata"), None
    parent_hash = item["parent_block_hash"]
    if parent_hash is None:
        result = _record(request_id, path, child=child, result="established",
                         relation="root")
        return result, (object_key, child_hash, None)
    if not isinstance(parent_hash, bytes) or len(parent_hash) != 32:
        return _record(request_id, path + ".parent_block_hash", child=child,
                       reason="invalid_parent_block_hash"), None
    prefix, suffix = affixes
    parent_object_key = prefix + pool_key_hash_field(parent_hash.hex()) + suffix
    parent = block_key_filename(key_namespace, parent_object_key)
    result = _record(request_id, path + ".parent_block_hash", child=child,
                     parent=parent, result="established", relation="parent")
    return result, (object_key, child_hash, parent_hash)


def project_replay_lineage(requests, history_inventory, *, key_namespace):
    """Project explicit connector objects into a canonical, request-scoped manifest.

    ``requests`` is a finite list of ``{"request_id", "objects"}`` records.
    Native child/parent keys use the exact supplied ``key_namespace`` and the
    canonical same-layout PoolKey affixes.  ``history_inventory`` contains only
    caller-declared ``known`` or ``unknown`` native-key entries.  Any unknown or
    malformed inventory suppresses every otherwise established edge; no absent
    digest is treated as a root or unique chain identity.
    """
    if not isinstance(key_namespace, bytes):
        return {"schema_version": SCHEMA_VERSION,
                "manifest_state": "not_established",
                "records": [_record(None, "key_namespace",
                                    reason="invalid_key_namespace")]}
    known, history_error = _history(history_inventory)
    if not isinstance(requests, (list, tuple)):
        return {"schema_version": SCHEMA_VERSION,
                "manifest_state": "not_established",
                "records": [_record(None, "requests", reason="invalid_requests")]}

    request_id_paths = {}
    for request_index, request in enumerate(requests):
        if isinstance(request, dict):
            request_id = request.get("request_id")
            if isinstance(request_id, str) and request_id:
                request_id_paths.setdefault(request_id, []).append(
                    f"requests[{request_index}]")
    duplicate_request_ids = {
        request_id: paths for request_id, paths in request_id_paths.items()
        if len(paths) > 1
    }
    emitted_duplicates = set()
    grouped = {}
    ungrouped = []
    for request_index, request in enumerate(requests):
        request_path = f"requests[{request_index}]"
        if not isinstance(request, dict):
            ungrouped.append(_record(None, request_path, reason="invalid_request"))
            continue
        request_id = request.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            ungrouped.append(_record(None, request_path + ".request_id",
                                     reason="invalid_request_id"))
            continue
        duplicate_paths = duplicate_request_ids.get(request_id)
        if duplicate_paths is not None:
            if request_id not in emitted_duplicates:
                result = _record(request_id, duplicate_paths[0] + ".request_id",
                                 reason="duplicate_request_id")
                result["source_paths"] = [
                    path + ".request_id" for path in duplicate_paths]
                ungrouped.append(result)
                emitted_duplicates.add(request_id)
            continue
        objects = request.get("objects")
        if not isinstance(objects, (list, tuple)):
            ungrouped.append(_record(request_id, request_path + ".objects",
                                     reason="invalid_objects"))
            continue
        for object_index, item in enumerate(objects):
            path = f"{request_path}.objects[{object_index}]"
            result, fingerprint = _prepare(request_id, item, path, key_namespace)
            if fingerprint is None:
                ungrouped.append(result)
                continue
            result["source_paths"] = [path]
            dedup_key = (request_id, result["child_native_key"])
            previous = grouped.get(dedup_key)
            if previous is None:
                grouped[dedup_key] = [result, fingerprint]
                continue
            previous_result, previous_fingerprint = previous
            previous_result["source_paths"].append(path)
            if fingerprint != previous_fingerprint:
                previous_result.update(
                    parent_native_key=None, result="not_established",
                    relation=None, reason="conflicting_duplicate_object")

    records = ungrouped + [value[0] for value in grouped.values()]
    for result in records:
        if result["result"] != "established":
            continue
        if history_error is not None:
            result.update(result="not_established", relation=None,
                          reason=history_error[0], path=history_error[1])
        elif (result["relation"] == "parent"
              and result["parent_native_key"] not in known):
            result.update(result="not_established", relation=None,
                          reason="parent_not_in_history")
    if history_error is not None and not records:
        records.append(_record(None, history_error[1], reason=history_error[0]))
    records.sort(key=lambda item: (
        item["request_id"] or "", item["child_native_key"] or "", item["path"]))
    return {
        "schema_version": SCHEMA_VERSION,
        "manifest_state": ("established" if history_error is None and all(
            item["result"] == "established" for item in records)
            else "not_established"),
        "records": records,
    }
