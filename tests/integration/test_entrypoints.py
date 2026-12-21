import importlib
from argparse import Namespace
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from utils.sample_generation import load_generation_config


@pytest.mark.parametrize("path", sorted(Path("scripts").glob("train_*.py")))
def test_import_experiment(path):
    assert callable(importlib.import_module("scripts." + path.stem).main)


@pytest.mark.parametrize("path", sorted(Path("configs/generation").glob("*.yaml")))
def test_generation_config(path, tmp_path):
    # LM1B shares its tokenizer with sibling checkpoint directories.
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    expected = OmegaConf.load(Path("configs/eval") / path.name)
    for filename in expected.checkpoints.values():
        target = (checkpoint / filename).resolve()
        assert target.is_relative_to(tmp_path.resolve())
        target.parent.mkdir(exist_ok=True, parents=True)
        target.touch()
    _, model = load_generation_config(path, Namespace(checkpoint_dir=str(checkpoint)))
    assert model.task == path.stem
    for folder in ("eval", "benchmark"):
        assert (Path("config") / folder / path.name).samefile(
            Path("configs") / folder / path.name
        )
