"""Validate evaluation outputs before computing metrics."""

from collections import Counter


def validate_shards(parts, run_id=None, *, seeds=None):
    if not parts:
        raise ValueError("no shard files")
    run = parts[0].get("run")
    if run_id is not None and (not run or run.get("run_id") != run_id):
        raise ValueError("invalid shard run")
    keys = ["idxs", "hyps", "refs"]
    if seeds is not None:
        keys.extend(["seeds", "toks", "raw_ids"])
    for part in parts:
        if part.get("run") != run:
            raise ValueError("invalid shard settings")
        if (
            any(key not in part for key in keys)
            or len({len(part[k]) for k in keys}) != 1
        ):
            raise ValueError("invalid shard row lengths")
    if run and sorted(p["shard"] for p in parts) != list(range(run["nshards"])):
        raise ValueError("invalid shard membership")
    count = sum(len(part["idxs"]) for part in parts)
    if not count or (run and count != run["count"]):
        raise ValueError("invalid shard row count")
    if seeds is None:
        if sorted(i for part in parts for i in part["idxs"]) != list(range(count)):
            raise ValueError("invalid shard indices")
    else:
        # Unconditional workers restart indices at zero and partition by seed.
        observed = Counter(seed for part in parts for seed in part["seeds"])
        if (
            not seeds
            or count % len(seeds)
            or observed != Counter({int(seed): count // len(seeds) for seed in seeds})
        ):
            raise ValueError("invalid shard seed coverage")
