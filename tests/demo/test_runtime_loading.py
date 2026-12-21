from __future__ import annotations

import logging
from pathlib import Path
import sys
from unittest.mock import MagicMock

from omegaconf import OmegaConf
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.quant import MultiscaleResidualVectorQuantizer

def test_default_scratch_is_repo_local(monkeypatch):
    """DEFAULT_SCRATCH must not fall back to an ephemeral Claude /tmp path."""
    monkeypatch.delenv("NCM_DEMO_CKPT_DIR", raising=False)
    import importlib
    from demo.runtimes import common as runtimes

    importlib.reload(runtimes)
    assert "/private/tmp/claude-" not in runtimes.DEFAULT_SCRATCH
    assert "/tmp/claude-" not in runtimes.DEFAULT_SCRATCH
    assert Path(runtimes.DEFAULT_SCRATCH).resolve().is_relative_to(ROOT.resolve())


def _manual_levels(vals: list[int]):
    return OmegaConf.create({"use_manual_levels": True, "manual_levels": vals})


def test_small_codec_lab_generate_uses_vq_downsample():
    """SmallCodecLabRuntime.generate() must delegate downsampling to vq._downsample."""
    import demo.runtimes as runtimes

    levels = [1, 3, 5]
    L, C, V = 5, 8, 16

    vq = MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=[V, V, V],
        embed_dim=C,
        levels=_manual_levels(levels),
        decay=0.99,
        commitment_cost=0.25,
    ).eval()

    class _DummyEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = torch.nn.Embedding(32, C)

    class _DummyDecoder(torch.nn.Module):
        def forward(self, z):
            return torch.zeros(z.shape[0], z.shape[1], 32)

    class _DummyS1(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim = C
            self.encoder = _DummyEncoder()
            self.decoder = _DummyDecoder()
            self.vq = vq

    class _DummyS2(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l0_query = torch.nn.Parameter(torch.zeros(1, levels[0], C))
            self.heads = torch.nn.ModuleList([torch.nn.Linear(C, V) for _ in levels])

        def forward_partial(self, x_so_far, prefix):
            return x_so_far

    class _DummyPreTok:
        pad_token_id = 0

        def decode(self, ids, skip_special_tokens=True):
            return "ok"

    rt = object.__new__(runtimes.SmallCodecLabRuntime)
    rt.available = True
    rt.pre_tok = _DummyPreTok()
    rt.special_ids = {0}
    spec = {
        "id": "baseline",
        "label": "Baseline",
        "short": "Base",
        "kind": "rvq",
        "color": "#000",
    }
    rt.active_specs = [spec]
    rt.models = {
        "baseline": {
            "s1": _DummyS1(),
            "s2": _DummyS2(),
            "levels": levels,
        }
    }

    downsample_calls = []
    orig_downsample = vq._downsample

    def spy_downsample(z_blc, target_len):
        downsample_calls.append(int(target_len))
        return orig_downsample(z_blc, target_len)

    vq._downsample = spy_downsample
    out = rt.generate(seed=0, temperature=0.0)
    assert len(out["variants"]) == 1
    assert downsample_calls == [3, 5]


def test_demo_device_selection_supports_cuda(monkeypatch, tmp_path):
    """Official demo runtimes must pick CUDA when MPS is unavailable."""
    import demo.runtimes as runtimes

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert hasattr(runtimes, "_pick_demo_device")
    assert runtimes._pick_demo_device() == torch.device("cuda")

    ts_rt = runtimes.LargeTSRuntime(tmp_path / "ts", official_dir=tmp_path / "off", omp_showcase_dir=tmp_path / "omp")
    assert ts_rt.device_name == "cuda"
    assert ts_rt._official_device == torch.device("cuda")

    wmt_rt = runtimes.WMT14Runtime(tmp_path / "wmt_ckpt", tmp_path / "wmt_art", tmp_path / "wmt_data")
    assert wmt_rt.official_device_name == "cuda"

    sudoku_rt = runtimes.SudokuRuntime(tmp_path / "sudoku")
    assert sudoku_rt.device_name == "cuda"

    xsum_rt = runtimes.XSumRuntime(tmp_path / "xsum", official_dir=tmp_path / "xsum_off")
    assert xsum_rt.official_device_name == "cuda"


def test_lazy_checkpoint_load_logs_warning_instead_of_silent_pass(tmp_path, caplog):
    """Corrupt checkpoints/JSON must log a warning instead of silent pass."""
    import demo.runtimes as runtimes

    omp_dir = tmp_path / "ts_omp_showcase"
    omp_dir.mkdir()
    (omp_dir / "stage1_ts_omp_k6_s4.pt").write_bytes(b"corrupt")
    (omp_dir / "stage2_ts_omp_k6_s4.pt").write_bytes(b"corrupt")

    wmt_dir = tmp_path / "wmt_ckpt"
    wmt_dir.mkdir()
    (wmt_dir / "tier1_omp_probe_wmt14_n300_results.json").write_text("{bad json")

    with caplog.at_level(logging.WARNING, logger="demo.runtimes"):
        ts_rt = runtimes.LargeTSRuntime(tmp_path / "ts_empty", official_dir=tmp_path / "off", omp_showcase_dir=omp_dir)
        assert not ts_rt.omp_showcase_available
        wmt_rt = runtimes.WMT14Runtime(wmt_dir, tmp_path / "wmt_art", tmp_path / "wmt_data")
        assert wmt_rt.tier1_n300 == []

    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.name == "demo.runtimes" and r.levelno >= logging.WARNING
    ]
    assert len(warnings) >= 2


def test_wmt14_translate_allows_top_k_zero_and_temp_zero():
    """WMT14OfficialRuntime.translate must preserve top_k=0 and temp=0."""
    import demo.runtimes as runtimes

    captured = {}

    class _FakeModel:
        def generate(self, idx, prefix, **kwargs):
            captured.update(kwargs)
            # Return [B=1, K=2, L=4, C=8]
            return None, torch.zeros(1, 2, 4, 8)

    class _FakeCodec:
        def __init__(self):
            self.vq = MagicMock(levels=[2, 4])

        def decoder(self, lat):
            return torch.zeros(1, 4, 16)

    class _FakePre:
        pad_token_id = 0
        eos_token_id = 1

        def encode(self, text):
            return [2, 3, 4]

        def decode(self, ids, skip_special_tokens=True):
            return "hello"

    rt = object.__new__(runtimes.WMT14Runtime)
    rt._ensure_official_loaded = lambda: 0.0
    rt._official_pre = _FakePre()
    rt._official_codec = _FakeCodec()
    rt._official_model = _FakeModel()
    rt._official_device = torch.device("cpu")
    rt._official_cfg = OmegaConf.create({"model": {"prefix_len": 8}})
    rt.official_device_name = "cpu"

    rt.translate(
        german="Hallo Welt",
        temperature=0.0,
        top_k=0,
        soft_decisions=False,
        run_omp_probe=False,
    )
    assert captured["top_k"] == 0
    assert captured["temperature"] == 0.0

    # In soft_decisions mode, temperature=0.0 must still keep soft_temperature >= 0.05
    captured.clear()
    rt.translate(
        german="Hallo Welt",
        temperature=0.0,
        top_k=0,
        soft_decisions=True,
        run_omp_probe=False,
    )
    assert captured["soft_temperature"] >= 0.05
