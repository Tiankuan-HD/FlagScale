"""Precomputed packed SFT steps. All ranks use the same immutable plan."""

import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(None)
def manifest(root):
    return json.loads((Path(root) / "steps.json").read_text())


def indices(row, dp, mode):
    key = "balanced" if mode in ("dp", "check", "all") else "local"
    return row[key][dp]


def replay(ds, mode):
    worker = torch.utils.data.get_worker_info()
    if (
        (worker and worker.num_workers != 1)
        or ds.world_size < 1
        or not ds.step_order
    ):
        raise ValueError("Packed replay requires one worker and fixed step ordering")
    root = Path(os.environ["PACK_DIR"])
    rows = manifest(root)
    count, costs = ds.step_order
    size = ds.world_size * count
    if ds.consumed_samples % size:
        raise ValueError("Packed replay requires a step boundary")
    for step in range(ds.consumed_samples // size, len(rows)):
        row = rows[step]
        if row.get("settings") != settings(ds, count, costs):
            raise ValueError("Cache settings do not match this dataset")
        packs = torch.load(root / f"{step}.pt", map_location="cpu", weights_only=True, mmap=True)
        for i in indices(row, ds.rank, mode):
            item = packs[i]
            if item["tokens"].numel() != row["lengths"][i]:
                raise ValueError(f"Invalid pack size at step {step} id {i}")
            yield item


def timed_next(iterator):
    started = time.perf_counter()
    batch = next(iterator)
    elapsed = time.perf_counter() - started
    if elapsed > 0.05:
        print(f"[pack-stall] rank={os.environ.get('RANK')} seconds={elapsed:.5f}", flush=True)
    return batch


def settings(ds, count, costs):
    return dict(dp=ds.world_size, count=count, capacity=ds.capacity, window=ds.window_size,
                seed=ds.seed, alignment=ds.pad_to_multiple, costs=list(costs))


def assign(costs, count):
    # Preserve each global step and cardinality. Avoid making a well-balanced step worse.
    size = len(costs)
    if count < 1 or not size or size % count:
        raise ValueError("Invalid step size")
    dp = size // count
    base = [list(range(i, i + count)) for i in range(0, size, count)]
    groups = [[] for _ in range(dp)]
    loads = [0] * dp
    for i in sorted(range(size), key=lambda i: -costs[i]):
        d = min((d for d in range(dp) if len(groups[d]) < count), key=loads.__getitem__)
        groups[d].append(i)
        loads[d] += costs[i]
    for _ in range(32):
        a, b = loads.index(max(loads)), loads.index(min(loads))
        gap = loads[a] - loads[b]
        if gap == 0:
            break
        delta, i, j = min(
            (abs(gap - 2 * (costs[i] - costs[j])), i, j) for i in groups[a] for j in groups[b]
        )
        if delta >= gap:
            break
        groups[a].remove(i)
        groups[b].remove(j)
        groups[a].append(j)
        groups[b].append(i)
        loads[a] += costs[j] - costs[i]
        loads[b] += costs[i] - costs[j]
    old = [sum(costs[i] for i in g) for g in base]
    if max(loads) >= max(old) or min(loads) < min(old):
        return base
    positions = sorted(range(count), key=lambda k: -min(k, count - 1 - k))
    result = [[0] * count for _ in range(dp)]
    for d, g in enumerate(groups):
        for p, i in zip(positions, sorted(g, key=lambda i: -costs[i])):
            result[d][p] = i
    return result


def build_cache(datasets, directory, num_steps, costs, count=16):
    """Write an immutable step plan from fresh online SFT dataset shards.

    Pass the shards in DP rank order and use the same three costs as training.
    Set PACK_DIR to this directory after publication of steps.json.
    """
    from .streaming_sft_dataset import order_packed_microbatches

    datasets = list(datasets)
    if num_steps < 1 or not datasets or count < 1 or len(costs) != 3:
        raise ValueError("Expected positive step count, DP shards and three cost weights")
    streams = []
    meta = settings(datasets[0], count, costs)
    size = count * len(datasets)
    for rank, ds in enumerate(datasets):
        if (ds.rank != rank or ds.world_size != len(datasets) or ds.consumed_samples
                or settings(ds, count, costs) != meta):
            raise ValueError("Incompatible SFT shard")
        streams.append(order_packed_microbatches(ds._packs(0), lambda: count, costs))
    out = Path(directory)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    steps = []
    for k in range(num_steps):
        items = [next(s) for s in streams for _ in range(count)]
        lens = [b["tokens"].numel() for b in items]
        if not all(0 < n <= meta["capacity"] and n % (meta["alignment"] or 1) == 0 for n in lens):
            raise ValueError("Invalid lengths")
        scores = []
        for b in items:
            ls = b["cu_seqlens"].diff().tolist()
            scores.append(
                costs[0] * sum(ls)
                + costs[1] * sum(x * x for x in ls)
                + costs[2] * int(b["loss_mask"].sum())
            )
        order = assign(scores, count)
        if sorted(sum(order, [])) != list(range(size)):
            raise ValueError("Invalid permutation")
        row = dict(
            settings=meta, lengths=lens,
            costs=scores,
            balanced=order,
            local=[list(range(i, i + count)) for i in range(0, size, count)],
        )
        for kind in ("local", "balanced"):
            totals = [sum(scores[i] for i in g) for g in row[kind]]
            row[kind + "_gap"] = (
                round(100 * (max(totals) - min(totals)) / (sum(totals) / len(datasets)), 3)
                if sum(totals)
                else 0.0
            )
        path = out / f"{k}.pt"
        torch.save(items, path)
        row["sha"] = hashlib.sha256(path.read_bytes()).hexdigest()
        steps.append(row)

    temp = out / "steps.json.tmp"
    temp.write_text(json.dumps(steps))
    temp.replace(out / "steps.json")
