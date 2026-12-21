import pickle
import subprocess
import sys

import pytest


def merge(tmp_path, rows):
    paths = []
    for i, (indices, hyps) in enumerate(rows):
        path = tmp_path / f"shard_{i}.pkl"
        paths.append(str(path))
        path.write_bytes(
            pickle.dumps(dict(idxs=indices, hyps=hyps, refs=["1" * 81] * len(indices)))
        )
    return subprocess.run(
        [
            sys.executable,
            "scripts/eval_merge.py",
            "--config",
            "config/eval/sudoku-easy.yaml",
            "--files",
            *paths,
        ],
        text=True,
        capture_output=True,
    )


def test_current_files_and_cell_denominator(tmp_path):
    (tmp_path / "shard_9.pkl").write_bytes(b"old run")
    result = merge(tmp_path, [([0], ["1"])])
    assert result.returncode == 0, result.stderr
    assert "1.23" in result.stdout


@pytest.mark.parametrize("hyp", ["", "1" * 82, "0" * 81])
def test_malformed_board(tmp_path, hyp):
    result = merge(tmp_path, [([0], [hyp])])
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1].split()[-2] == "0.00"


@pytest.mark.parametrize(
    "rows",
    [
        [([0], ["1"]), ([0], ["2"])],
        [([0, 2], ["1", "2"])],
        [([0, 1], ["1"])],
    ],
)
def test_invalid_indices(tmp_path, rows):
    assert "invalid shard" in merge(tmp_path, rows).stderr


def test_wrong_run_cannot_replace_current_files(tmp_path):
    path = tmp_path / "shard_0.pkl"
    path.write_bytes(
        pickle.dumps(
            dict(
                idxs=[0],
                refs=["1" * 81],
                hyps=["1" * 81],
                run=dict(count=1, nshards=1, run_id="older"),
                shard=0,
            )
        )
    )
    result = subprocess.run(
        [
            sys.executable,
            "scripts/eval_merge.py",
            "--config",
            "configs/eval/sudoku-easy.yaml",
            "--files",
            str(path),
            "--run-id",
            "current",
        ],
        text=True,
        capture_output=True,
    )
    assert "invalid shard run" in result.stderr
