import pytest

from evaluation.shards import validate_shards


def shard(index, **changes):
    return dict(
        idxs=[index],
        hyps=["h"],
        refs=["r"],
        shard=index,
        run=dict(count=2, nshards=2, run_id="a", checkpoint="x", **changes),
    )


def test_require_matching_settings_and_complete_coverage():
    parts = [shard(1), shard(0)]
    validate_shards(parts, "a")
    with pytest.raises(ValueError):
        validate_shards(parts[:1], "a")
    with pytest.raises(ValueError):
        validate_shards([shard(1), shard(0, temperature=2)], "a")
    parts[0]["run"]["checkpoint"] = "y"
    with pytest.raises(ValueError):
        validate_shards(parts, "a")


def test_unconditional_ids_are_local_and_tokens_stay_aligned():
    parts = [shard(0), shard(1)]
    for i, part in enumerate(parts):
        part.update(idxs=[0], seeds=[i], toks=[[i]], raw_ids=[[i]])
    validate_shards(parts, "a", seeds=[0, 1])
    parts[0]["toks"] = []
    parts[1]["toks"].append([])
    with pytest.raises(ValueError):
        validate_shards(parts, "a", seeds=[0, 1])
