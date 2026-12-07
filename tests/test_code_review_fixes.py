"""Regression tests for verified Group 1 & Group 2 code-review fixes."""

from __future__ import annotations

import logging
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock, patch

from omegaconf import OmegaConf
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.quant import MultiscaleResidualVectorQuantizer
from models.vqvae import VQVAE
from utils.fast_generation import enable_resize_matmuls


def test_default_scratch_not_hardcoded_claude_tmp(monkeypatch):
    """Finding #1: DEFAULT_SCRATCH must not fall back to an ephemeral Claude /tmp path."""
    monkeypatch.delenv("NCM_DEMO_CKPT_DIR", raising=False)
    import importlib
    import demo.runtimes as runtimes

    importlib.reload(runtimes)
    assert "/private/tmp/claude-" not in runtimes.DEFAULT_SCRATCH
    assert "/tmp/claude-" not in runtimes.DEFAULT_SCRATCH
    assert Path(runtimes.DEFAULT_SCRATCH).resolve().is_relative_to(ROOT.resolve())


def _manual_levels(vals: list[int]):
    return OmegaConf.create({"use_manual_levels": True, "manual_levels": vals})


def test_small_codec_lab_generate_uses_vq_downsample():
    """Finding #2: SmallCodecLabRuntime.generate() must delegate downsampling to vq._downsample."""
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
    """Finding #3: Official demo runtimes must pick CUDA when MPS is unavailable."""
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
    """Finding #4: Corrupt checkpoints/JSON must log a warning instead of silent pass."""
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
    """Finding #5 (server): WMT14OfficialRuntime.translate must preserve top_k=0 and temp=0."""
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


def test_app_js_resilient_init_and_zero_preserving_number_parsing():
    """Findings #5 (client) & #10: app.js must guard init() fetches and preserve 0 inputs."""
    app_js = (ROOT / "demo" / "static" / "app.js").read_text()

    # Must not use falsy-OR fallback on temp or top_k inputs
    assert 'Number($("xsum-official-temp")?.value) || 1.0' not in app_js
    assert 'Number($("wmt-temp").value) || 1.0' not in app_js
    assert 'Number($("wmt-topk").value) || 1' not in app_js

    # Must handle fetch failures via fetchMetaJson + catch instead of unguarded Promise.all
    assert "async function fetchMetaJson(" in app_js
    init_start = app_js.index("async function init()")
    init_end = app_js.index("/* ==================== TAB 1:", init_start)
    init_body = app_js[init_start:init_end]
    assert "fetchMetaJson(" in init_body
    assert "init().catch(" in app_js

    # Also verify parseNumber and fetchMetaJson behavior with node if installed
    node = subprocess.run(["which", "node"], capture_output=True, text=True)
    if node.returncode == 0:
        assert "function parseNumber(" in app_js
        fn_start = app_js.index("function parseNumber(")
        fn_end = app_js.index("}", fn_start) + 1
        fn_code = app_js[fn_start:fn_end]
        fm_start = app_js.index("async function fetchMetaJson(")
        fm_end = app_js.index("async function init()", fm_start)
        fm_code = app_js[fm_start:fm_end]
        js_check = f"""
        const vals = {{ zero: "0", empty: "", bad: "abc", two: "2.5" }};
        const $ = (id) => (id in vals ? {{ value: vals[id] }} : null);
        {fn_code}
        {fm_code}
        (async () => {{
          if (parseNumber("zero", 1.0) !== 0) process.exit(1);
          if (parseNumber("empty", 1.0) !== 1.0) process.exit(2);
          if (parseNumber("bad", 1.0) !== 1.0) process.exit(3);
          if (parseNumber("missing", 1.0) !== 1.0) process.exit(4);
          if (parseNumber("two", 1.0) !== 2.5) process.exit(5);
          global.fetch = async (url) => {{
            if (url === "/fail") throw new Error("network down");
            return {{ ok: false, status: 500, json: async () => ({{}}) }};
          }};
          const origErr = console.error;
          console.error = () => {{}};
          const r1 = await fetchMetaJson("/fail", {{ available: false }});
          const r2 = await fetchMetaJson("/500", {{ available: false }});
          console.error = origErr;
          if (r1.available !== false || r2.available !== false) process.exit(6);
        }})();
        """
        res = subprocess.run(["node", "-e", js_check], capture_output=True, text=True)
        assert res.returncode == 0, f"node JS check failed: {res.stderr}"


def test_train_cnndm_clean_ste_can_be_disabled():
    """Finding #6: scripts/train_cnndm.py --clean-ste must support --no-clean-ste."""
    import scripts.train_cnndm as train_cnndm

    captured = {}

    def fake_stage1(args):
        captured["clean_ste"] = args.clean_ste

    with patch.object(train_cnndm, "cmd_stage1", side_effect=fake_stage1):
        with patch.object(sys, "argv", ["train_cnndm.py", "stage1", "--variant", "baseline"]):
            train_cnndm.main()
        assert captured["clean_ste"] is True

        captured.clear()
        with patch.object(
            sys, "argv", ["train_cnndm.py", "stage1", "--variant", "baseline", "--no-clean-ste"]
        ):
            train_cnndm.main()
        assert captured["clean_ste"] is False


def test_vqvae_guards_quantizers_without_index_api():
    """Finding #7: VQVAE index methods must raise NotImplementedError on OMP/Hybrid quantizers."""
    omp_cfg = OmegaConf.create(
        {
            "clss": "multiscale_cholesky_omp_quantizer",
            "levels": {"use_manual_levels": True, "manual_levels": [2, 4]},
            "sparsity": 2,
            "commitment_cost": 0.25,
        }
    )
    model = VQVAE(
        in_vocab_size=32,
        context_length=4,
        embed_dim=8,
        vqvae_vocab_size=[16, 16],
        n_layers=1,
        vector_quantizer_config=omp_cfg,
    ).eval()
    x = torch.randint(0, 32, (1, 4))
    idx = torch.zeros(1, 6, dtype=torch.long)

    for fn, arg in [
        (model.encode, x),
        (model.decode, idx),
        (model.get_ncm_inputs, x),
        (model.reconstruct_multiscales, x),
    ]:
        with pytest.raises(NotImplementedError):
            fn(arg)


def test_enable_resize_matmuls_tracks_module_moves():
    """Finding #8: enable_resize_matmuls must register non-persistent buffers so .to() moves them."""
    vq = MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=[16, 16, 16],
        embed_dim=8,
        levels=_manual_levels([1, 2, 4]),
        decay=0.99,
        commitment_cost=0.25,
    ).eval()

    state_keys_before = set(vq.state_dict().keys())
    enable_resize_matmuls(vq)
    assert set(vq.state_dict().keys()) == state_keys_before

    # Resize matrices must be registered buffers so vq.to(...) moves them automatically
    resize_bufs = {
        name: buf for name, buf in vq.named_buffers() if name.startswith("_fast_resize_")
    }
    assert len(resize_bufs) >= 2

    # Move module to meta device to verify registered buffers follow .to() automatically
    vq_meta = vq.to("meta")
    for name, buf in vq_meta.named_buffers():
        if name.startswith("_fast_resize_"):
            assert buf.device.type == "meta"

    # Also verify actual forward execution after moving devices (cpu -> mps/cuda -> cpu when available)
    vq2 = MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=[16, 16, 16],
        embed_dim=8,
        levels=_manual_levels([1, 2, 4]),
        decay=0.99,
        commitment_cost=0.25,
    ).eval()
    enable_resize_matmuls(vq2)
    alt_dev = (
        torch.device("mps")
        if torch.backends.mps.is_available()
        else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    )
    vq2.to(alt_dev)
    q = torch.randn(1, 2, 8, device=alt_dev)
    out = vq2._up_to_full(q, 1, 4)
    assert out.device.type == alt_dev.type
    assert out.shape == (1, 4, 8)
    vq2.to("cpu")
    q_cpu = torch.randn(1, 2, 8, device="cpu")
    out_cpu = vq2._up_to_full(q_cpu, 1, 4)
    assert out_cpu.device.type == "cpu"
    assert out_cpu.shape == (1, 4, 8)


def test_restart_dead_codes_respects_per_level_thresholds():
    """Finding #9: _restart_dead_codes must not silently fall back to level-0 threshold."""
    vq = MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=[8, 8, 8],
        embed_dim=4,
        levels=_manual_levels([1, 2, 4]),
        decay=0.99,
        commitment_cost=0.25,
        restart_threshold=[0.0, 0.5, 2.0],
    )
    flat = torch.randn(4, 4)
    ema_cs = torch.full((8,), 1.0)  # < 2.0 (level 2), > 0.0 (level 0)
    ema_w = torch.zeros(8, 4)
    emb = vq.embeddings[2]

    # Omitting both threshold and level_idx when per-level thresholds exist must error
    with pytest.raises(ValueError):
        vq._restart_dead_codes(flat, ema_cs.clone(), ema_w.clone(), emb, threshold=None)

    # Passing level_idx=2 must use threshold=2.0 and revive codes (ema_cs=1.0 < 2.0)
    cs_l2 = ema_cs.clone()
    vq._restart_dead_codes(flat, cs_l2, ema_w.clone(), emb, threshold=None, level_idx=2)
    assert (cs_l2 > 1.0).all()
