"""STO-18 offline comparison of cache eviction orders over prefix-page requests.

A request is the ordered page path of one prefix lookup, head first. Page k is
usable only when pages 0..k-1 are too, so the measure is the reusable prefix:
the pages present in an unbroken run from the head when the request arrives.
Object hits (pages present anywhere in the path) are reported next to it,
because the two diverge exactly when a policy loses heads.

Each request is replayed the way a prefix cache uses the store: probe from the
head, read the reusable prefix, write the rest. A page written again while
still present is not moved (a repeated PUT is a no-op in the store).

Policies (``base``):

- ``lru``: a read moves the page to the newest end; evict the oldest.
- ``fifo``: reads do not move pages; evict in insertion order.
- ``clock``: a read sets the page's reference bit; eviction takes the oldest
  page, but one with the bit set has it cleared and goes to the newest end
  instead (second chance). A newly written page starts with the bit clear.

Chain-aware variants of each:

- ``reverse``: the reads and writes of one request go tail first, so its head
  ends up newest instead of oldest.
- ``cascade``: evicting a page also drops every cached page whose path runs
  through it (they can no longer be part of a reusable prefix). A page's
  parent is the page before it in the first path it appeared in.

This models the order effect only, not either storage engine's extents,
segments, admission or relocation budget, nor routing across nodes.
"""
import random
from collections import OrderedDict, defaultdict

BASES = ("lru", "fifo", "clock")


def simulate(requests, capacity_pages, base, *, reverse=False, cascade=False):
    """Replay ``requests`` (iterables of hashable page ids, head first)."""
    if base not in BASES:
        raise ValueError(f"unknown policy: {base}")
    if capacity_pages <= 0:
        raise ValueError("capacity_pages must be positive")
    cache = OrderedDict()  # page -> reference bit, oldest first
    children = defaultdict(set)
    known = set()
    totals = {"requests": 0, "pages": 0, "reusable_pages": 0,
              "present_pages": 0, "evictions": 0, "cascade_evictions": 0}

    def evict_one():
        while True:
            page, referenced = cache.popitem(last=False)
            if base == "clock" and referenced:
                cache[page] = False
                continue
            totals["evictions"] += 1
            if not cascade:
                return
            stack = [page]
            while stack:
                for child in children.get(stack.pop(), ()):
                    if child in cache:
                        del cache[child]
                        totals["cascade_evictions"] += 1
                        stack.append(child)
            return

    for request in requests:
        path = list(request)
        totals["requests"] += 1
        totals["pages"] += len(path)
        for i, page in enumerate(path):
            if page not in known:
                known.add(page)
                if i:
                    children[path[i - 1]].add(page)
        reusable = 0
        while reusable < len(path) and path[reusable] in cache:
            reusable += 1
        totals["reusable_pages"] += reusable
        totals["present_pages"] += sum(page in cache for page in path)
        reads = path[:reusable]
        writes = path[reusable:]
        if reverse:
            reads.reverse()
            writes.reverse()
        for page in reads:
            if base == "lru":
                cache.move_to_end(page)
            elif base == "clock":
                cache[page] = True
        for page in writes:
            if page in cache:
                continue
            while len(cache) >= capacity_pages:
                evict_one()
            cache[page] = False
    pages = totals["pages"]
    totals["reusable_fraction"] = totals["reusable_pages"] / pages if pages else 0.0
    totals["object_hit_fraction"] = totals["present_pages"] / pages if pages else 0.0
    return totals


def compare(requests, capacities, bases=BASES):
    """Every base policy, plain and with each chain-aware variant, at every
    capacity, on the same request list."""
    requests = [list(request) for request in requests]
    out = []
    for capacity in capacities:
        for base in bases:
            for reverse, cascade in ((False, False), (True, False), (False, True)):
                name = base + ("_reverse" if reverse else "") + ("_cascade" if cascade else "")
                out.append(dict(simulate(requests, capacity, base,
                                         reverse=reverse, cascade=cascade),
                                policy=name, capacity_pages=capacity))
    return out


def synthetic_requests(*, seed, requests, prompts, prompt_pages, turn_pages,
                       max_turns, active, zipf_s=1.0):
    """Multi-turn chat: a shared system prompt (Zipf over ``prompts``) then
    each turn appends ``turn_pages`` pages unique to its conversation; every
    request is the conversation's whole path so far. ``active`` conversations
    are interleaved; one that reaches ``max_turns`` is replaced by a new one."""
    rng = random.Random(seed)
    weights = [1.0 / (rank + 1) ** zipf_s for rank in range(prompts)]
    next_id = 0

    def start():
        nonlocal next_id
        prompt = rng.choices(range(prompts), weights)[0]
        next_id += 1
        return {"id": next_id, "turns": 0,
                "path": [("p", prompt, i) for i in range(prompt_pages)]}

    conversations = [start() for _ in range(active)]
    out = []
    for _ in range(requests):
        slot = rng.randrange(active)
        conversation = conversations[slot]
        turn = conversation["turns"]
        conversation["path"].extend(
            ("c", conversation["id"], turn, i) for i in range(turn_pages))
        conversation["turns"] += 1
        out.append(list(conversation["path"]))
        if conversation["turns"] >= max_turns:
            conversations[slot] = start()
    return out


def requests_from_trace(paths):
    """Ordered page paths of the primary ``batch_exists`` events of one capture.

    A probe's path starts where the connector began probing, which can be
    after pages it already holds locally, and the store's writes come from the
    connector's own backups, not from these probes. So the replay approximates
    the store's traffic, and a parent is only known within one probe.

    The capture must validate; an unknown initial inventory is accepted because
    the simulation starts from an empty cache and the comparison is relative.
    """
    from dfkv_common import replay_trace

    report, records, _ = replay_trace._validate_replay_trace(paths)
    errors = [e for e in report["errors"] if e != "initial_inventory_unknown"]
    if errors:
        raise ValueError(f"replay trace does not validate: {errors}")
    return [[page["logical_page_hash_hex"] for page in record["pages"]]
            for record in records
            if record.get("record_type") == "prefix_exists"
            and record.get("operation") == "batch_exists"]


def main(argv=None):
    """``python -m dfkv_common.replay_policy --capacity N [--capacity M ...]
    TRACE_FILE...``: one JSON row per policy and capacity on stdout."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--capacity", type=int, action="append", required=True,
                        help="cache capacity in pages (repeatable)")
    parser.add_argument("traces", nargs="+", help="every generation of one capture")
    args = parser.parse_args(argv)
    requests = requests_from_trace(args.traces)
    for row in compare(requests, args.capacity):
        print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
