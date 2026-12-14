"""Regression tests for demo/app.py and demo/runtimes.py."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import threading
import urllib.error
import urllib.request

import pytest
import torch

from demo.app import MAX_BODY_BYTES, _ReusableThreadingHTTPServer, make_handler
from demo.runtimes import (
    COLLAPSE_CHAR_REP_MAX,
    DemoRuntime,
    LargeTSRuntime,
    SudokuRuntime,
    WMT14Runtime,
    XSumRuntime,
    _sentence_bleu4,
    _text_metrics,
)
from models.next_concept import NextConceptTransformer


def test_text_metrics_respects_custom_special_ids_and_non_whitespace_char_rep():
    # Token IDs 0 and 1 should NOT be dropped when special_ids={99, 100}.
    m = _text_metrics("alpha   beta   delta", [0, 1, 2, 3, 4, 5, 99, 100], special_ids={99, 100})
    # Spaces in "alpha   beta   delta" must not inflate char_repeat_pct.
    assert m["char_repeat_pct"] == 0.0
    assert m["entropy"] == pytest.approx(1.792, abs=1e-2)  # ln(6) ≈ 1.7918

    # Punctuation-run collapse (> 15% non-whitespace adjacent repeats) must trigger collapse.
    punct_text = "word1 word2 word3 word4 ..............."
    m_punct = _text_metrics(punct_text, list(range(10, 40)), special_ids=set())
    assert m_punct["char_repeat_pct"] > COLLAPSE_CHAR_REP_MAX * 100.0
    assert m_punct["status"] == "collapse"


def test_sentence_bleu4_edge_cases():
    assert _sentence_bleu4("", "hello world") == 0.0
    assert _sentence_bleu4("hello world", "") == 0.0
    assert _sentence_bleu4("the cat sat on the mat", "the cat sat on the mat") == 100.0
    score = _sentence_bleu4("the cat sat on the mat", "the dog sat on the rug")
    assert 0.0 < score < 100.0


def test_runtimes_degrade_gracefully_when_dirs_missing(tmp_path: Path):
    empty = tmp_path / "missing"
    demo_rt = DemoRuntime(empty)
    xsum_rt = XSumRuntime(empty)
    tsl_rt = LargeTSRuntime(empty)
    wmt_rt = WMT14Runtime(empty, empty, empty)

    assert demo_rt.available is False
    assert xsum_rt.available is False
    assert tsl_rt.available is False
    assert wmt_rt.domain_available is False
    assert wmt_rt.official_available is False

    assert demo_rt.metadata()["available"] is False
    assert len(wmt_rt.metadata()["full_table"]) == 5


def test_wmt14_translate_forwards_top_p_and_soft_temperature_and_guards_empty(tmp_path: Path):
    wmt_rt = WMT14Runtime(tmp_path / "m", tmp_path / "m", tmp_path / "m")

    with pytest.raises(ValueError, match="must not be empty"):
        wmt_rt.translate("   ")

    # Wire lightweight mocks to verify exact kwargs passed to model.generate()
    captured = {}

    class _MockPre:
        pad_token_id = 0
        eos_token_id = 1

        def encode(self, text: str) -> list[int]:
            return [2, 3, 4] if text else []

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "decoded"

    class _MockVQ:
        levels = [1, 4]

    class _MockCodec:
        vq = _MockVQ()

        def decoder(self, z: torch.Tensor) -> torch.Tensor:
            return torch.zeros(1, 4, 8)

    class _MockModel:
        def generate(self, idx, prefix, **kwargs):
            captured.update(kwargs)
            return None, torch.zeros(1, 2, 4, 8)

    class _MockCfg:
        class model:
            prefix_len = 8

    wmt_rt.official_available = True
    wmt_rt.official_loaded = True
    wmt_rt._official_pre = _MockPre()
    wmt_rt._official_codec = _MockCodec()
    wmt_rt._official_model = _MockModel()
    wmt_rt._official_cfg = _MockCfg()
    wmt_rt._official_device = torch.device("cpu")

    # Case 1: hard sampling with top_k=5 must pass top_p=1.0 (NOT 0.0 which kills top_k)
    wmt_rt.translate("Hallo Welt", temperature=0.8, top_k=5, soft_decisions=False, run_omp_probe=False)
    assert captured["top_p"] == 1.0
    assert captured["top_k"] == 5
    assert captured["temperature"] == pytest.approx(0.8)
    assert captured["soft_decisions"] is False

    # Case 2: soft_decisions=True must forward temperature as soft_temperature
    captured.clear()
    wmt_rt.translate("Hallo Welt", temperature=0.6, top_k=1, soft_decisions=True, run_omp_probe=False)
    assert captured["soft_decisions"] is True
    assert captured["soft_temperature"] == pytest.approx(0.6)
    assert captured["top_p"] == 1.0

    # Case 3: OMP probe must track the model's generated translation, NOT a stale reference
    probed_targets = []
    wmt_rt._run_tier1_omp_probe = lambda text: probed_targets.append(text) or {"levels": []}
    wmt_rt.translate(
        "Ich habe Deutsch in der Schule gelernt",
        reference="Stale preset reference from another sentence",
        run_omp_probe=True,
    )
    assert probed_targets == ["decoded"]


def test_next_concept_sample_level_raw_top_p_one_enables_top_k():
    """Verify the underlying behavior that made top_p=0.0 a bug in Tab 7."""
    logits = torch.tensor([[[1.0, 0.95, 0.90, 0.85, 0.80, -10.0]]])
    # With top_p=0.0, even top_k=5 collapses to rank-0 across seeds.
    zeros = set()
    ones = set()
    for seed in range(20):
        torch.manual_seed(seed)
        zeros.add(int(NextConceptTransformer._sample_level_raw(None, logits, 1.0, 5, 0.0).item()))
        torch.manual_seed(seed)
        ones.add(int(NextConceptTransformer._sample_level_raw(None, logits, 1.0, 5, 1.0).item()))
    assert zeros == {0}
    assert len(ones) > 1


def test_http_handler_security_validation_and_static_allowlist(tmp_path: Path):
    empty = tmp_path / "missing"
    handler_cls = make_handler(
        DemoRuntime(empty),
        XSumRuntime(empty),
        LargeTSRuntime(empty),
        WMT14Runtime(empty, empty, empty),
    )
    server = _ReusableThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    def _req(path: str, raw_body: bytes | None = None, content_length: str | None = None):
        headers = {}
        if raw_body is not None:
            headers["Content-Type"] = "application/json"
        if content_length is not None:
            headers["Content-Length"] = content_length
        r = urllib.request.Request(base + path, data=raw_body, headers=headers)
        try:
            with urllib.request.urlopen(r, timeout=5) as resp:
                return resp.status, dict(resp.headers), resp.read()
        except urllib.error.HTTPError as err:
            return err.code, dict(err.headers), err.read()

    try:
        # Static allowlist works and blocks traversal
        st, hdrs, body = _req("/")
        assert st == 200 and b"/static/app.js" in body
        st, _, body = _req("/live")
        assert st == 200 and b"/static/live.js" in body
        st, _, body = _req("/static/styles.css")
        assert st == 200 and b"--accent" in body
        st, _, body = _req("/static/live.css")
        assert st == 200 and b"studio-grid" in body
        st, _, body = _req("/static/app.js")
        assert st == 200 and b"syncWmtSoftControls" in body
        st, _, body = _req("/static/live.js")
        assert st == 200 and b"/api/xsum/xray" in body
        st, _, _ = _req("/static/../app.py")
        assert st == 404

        # API metadata sets Cache-Control: no-store
        st, hdrs, body = _req("/api/meta")
        assert st == 200
        assert hdrs.get("Cache-Control") == "no-store"
        assert json.loads(body)["available"] is False

        # Malformed JSON -> 400
        st, _, _ = _req("/api/reconstruct", raw_body=b"{bad json")
        assert st == 400

        # Non-object JSON -> 400
        st, _, _ = _req("/api/reconstruct", raw_body=b"[1, 2, 3]")
        assert st == 400

        # Bad numeric parameter -> 400
        st, _, _ = _req("/api/perturb", raw_body=json.dumps({"text": "hi", "eps": "not-a-float"}).encode())
        assert st == 400

        # Empty German translation -> 400
        st, _, _ = _req("/api/wmt14/translate", raw_body=json.dumps({"german": "   "}).encode())
        assert st == 400

        # Empty official XSum article -> 400
        st, _, _ = _req("/api/xsum/official", raw_body=json.dumps({"article": "   "}).encode())
        assert st == 400

        # Oversized Content-Length -> 413 (rejected before reading body)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/api/reconstruct")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(MAX_BODY_BYTES + 16))
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 413
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_large_ts_runtime_codebook_vs_and_dynamic_stage1_pending(tmp_path: Path):
    assert LargeTSRuntime._normalize_codebook_vs(2048, 4) == [2048, 2048, 2048, 2048]
    assert LargeTSRuntime._normalize_codebook_vs([2048, 2048, 512, 512], 4) == [2048, 2048, 512, 512]

    # Stage 1 finished for omp1024 while Stage 2 is still in flight (plus a partial .pt write)
    (tmp_path / "stage1_hybrid_signed_omp1024_metrics.json").write_text(
        json.dumps({"final": {"content_token_acc": 0.9987, "rel_mse": 0.1953, "mean_flip_rate_eps005": 0.0364}})
    )
    (tmp_path / "stage1_hybrid_signed_omp1024.pt").write_bytes(b"not-a-valid-pt-yet")
    (tmp_path / "stage2_hybrid_signed_omp1024.pt").write_bytes(b"partial-write")

    rt = LargeTSRuntime(tmp_path)
    meta = rt.metadata()
    assert meta["available"] is False
    assert meta["variants"] == []
    assert [s["id"] for s in meta["all_specs"]] == [
        "baseline",
        "hybrid_signed",
        "hybrid_signed_omp1024",
        "hybrid_signed_omp512",
        "hybrid_signed_omp512_depth",
    ]
    b = meta["benchmarks"]["hybrid_signed_omp1024"]
    assert b["stage2_ready"] is False
    assert b["stage1"]["mean_flip_rate_eps005"] == pytest.approx(0.0364)
    assert b["t1"] == {}
    assert b["nucleus"] == {}


def test_xsum_runtime_includes_track_a_specs_and_phase3_table(tmp_path: Path):
    rt = XSumRuntime(tmp_path / "xsum_missing", track_a_dir=tmp_path / "track_a_missing")
    meta = rt.metadata()
    assert meta["available"] is False
    ids = [v["id"] for v in meta["variants"]]
    assert ids == [
        "showcase12l_ema_k9",
        "showcase12l_omp_s4_k5_shared",
        "baseline",
        "a2_k6_chol_s2_coupled",
        "s4_k5_coupled_s0",
        "s4_k4_shared_s0",
        "s8_k5_shared_s0",
    ]
    assert len(meta["phase3_table"]) >= 16
    assert any(r["highlight"] and r["k"] == 5 for r in meta["phase3_table"])
    assert len(meta["pareto_points"]) >= 8

    # Pool helper normalizes activations into [-1, 1] with exact target shape
    grid = XSumRuntime._pool_activation_grid(torch.randn(10, 384), n_bins=24)
    assert len(grid) == 10 and len(grid[0]) == 24
    assert all(-1.0 <= v <= 1.0 for row in grid for v in row)

    with pytest.raises(RuntimeError, match="not loaded"):
        rt.xray("Some BBC article text")


def test_multiscale_rvq_distances_and_wmt14_omp_probe(tmp_path: Path):
    """Regression test for _distances(flat_input, emb_w, level_idx) across demo runtimes."""
    from omegaconf import OmegaConf
    from models.quant import MultiscaleResidualVectorQuantizer

    vq = MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=[16, 16],
        embed_dim=8,
        levels=OmegaConf.create({"use_manual_levels": True, "manual_levels": [1, 4]}),
    ).eval()

    x = torch.randn(4, 8)
    d_with_idx = vq._distances(x, vq.embeddings[0].weight, 0)
    d_no_idx = vq._distances(x, vq.embeddings[0].weight)
    assert torch.allclose(d_with_idx, d_no_idx)

    # Exercise WMT14Runtime._run_tier1_omp_probe directly with a real MultiscaleResidualVectorQuantizer
    class _StubCodec:
        def __init__(self, vq_mod):
            self.vq = vq_mod
            self.embed_dim = 8

        def encode_z(self, x_ids):
            return torch.randn(1, 4, 8)

        def decoder(self, z):
            return torch.zeros(1, 4, 10)

    class _StubPre:
        pad_token_id = 0
        eos_token_id = 1

        def encode(self, text: str) -> list[int]:
            return [2, 3, 4]

        def decode(self, ids, skip_special_tokens=True):
            return "stub"

    wmt_rt = WMT14Runtime(tmp_path / "m", tmp_path / "m", tmp_path / "m")
    wmt_rt._official_codec = _StubCodec(vq)
    wmt_rt._official_pre = _StubPre()
    wmt_rt._official_cfg = OmegaConf.create({"tokenizer": {"vqvae": {"context_length": 4}}})
    wmt_rt._official_device = torch.device("cpu")

    probe = wmt_rt._run_tier1_omp_probe("hello world")
    assert len(probe["levels"]) == 2
    assert probe["elapsed_1nn_ms"] >= 0.0
    assert probe["elapsed_s4_ms"] >= 0.0
    for lvl in probe["levels"]:
        assert lvl["cum_ms_1nn"] >= 0.0
        assert lvl["cum_ms_s4"] >= 0.0
        assert lvl["cum_positions"] > 0

    # Exercise DemoRuntime._quantize_single_level on an rvq model as well
    demo_rt = DemoRuntime(tmp_path / "m")
    entry = {"s1": _StubCodec(vq), "spec": {"kind": "rvq"}, "levels": [1, 4]}
    q, codes, lvl_kind = demo_rt._quantize_single_level(entry, torch.randn(1, 4, 8), torch.zeros(1, 4, 8), 0)
    assert q.shape == (1, 4, 8)
    assert len(codes) == 1
    assert lvl_kind == "ema"

    # Exercise XSumRuntime official path & frozen-codebook OMP probe
    xsum_rt = XSumRuntime(tmp_path / "m")
    assert xsum_rt.official_available is False
    assert xsum_rt.metadata()["official_available"] is False
    with pytest.raises(ValueError, match="must not be empty"):
        xsum_rt.summarize_official("   ")

    xsum_rt._official_codec = _StubCodec(vq)
    xsum_rt._official_pre = _StubPre()
    xsum_rt._official_cfg = OmegaConf.create({"tokenizer": {"vqvae": {"context_length": 4}}})
    xsum_rt._official_device = torch.device("cpu")
    xsum_probe = xsum_rt._run_official_omp_probe("hello world")
    assert len(xsum_probe["levels"]) == 2
    assert xsum_probe["elapsed_1nn_ms"] >= 0.0
    assert xsum_probe["elapsed_s4_ms"] >= 0.0


def test_sudoku_runtime_validation_and_degradation(tmp_path: Path):
    rt = SudokuRuntime(tmp_path / "missing_sudoku")
    assert rt.available is False
    assert rt.metadata()["available"] is False
    assert len(rt.metadata()["presets"]) >= 10

    # Grid normalization & Sudoku validity check
    p0 = rt.presets[0]["puzzle"]
    s0 = rt.presets[0]["solution"]
    assert SudokuRuntime._normalize_grid81(p0.replace("0", ".")) == p0
    assert SudokuRuntime._is_valid_sudoku(s0) is True
    assert SudokuRuntime._is_valid_sudoku(p0) is False
    assert SudokuRuntime._is_valid_sudoku("1" * 81) is False
    assert SudokuRuntime._find_conflicts(s0) == []
    assert 0 in SudokuRuntime._find_conflicts("535" + s0[3:])
    assert any(p.get("impossible") for p in rt.presets)

    with pytest.raises(ValueError, match="exactly 81 cells"):
        rt.solve("12345")

    # Verify Level 0 stays 1-NN anchored (preventing OOD <BOS> collapse on Hard #909)
    from omegaconf import OmegaConf
    from models.quant import MultiscaleResidualVectorQuantizer

    vq = MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=[16, 16],
        embed_dim=8,
        levels=OmegaConf.create({"use_manual_levels": True, "manual_levels": [1, 89]}),
    ).eval()

    class _StubSudokuCodec:
        def __init__(self, vq_mod):
            self.vq = vq_mod

        def encode_z(self, x_ids):
            torch.manual_seed(0)
            return torch.randn(1, 89, 8) * 10.0

        def decoder(self, z):
            return torch.zeros(1, 89, 12)

    class _StubSudokuPre:
        def encode(self, text):
            return [1] * 89

    rt._codec = _StubSudokuCodec(vq)
    rt._pre = _StubSudokuPre()
    rt._device = torch.device("cpu")
    probe = rt._run_omp_probe(s0)
    assert len(probe["levels"]) == 2
    assert probe["levels"][0]["rel_mse_s4"] == probe["levels"][0]["rel_mse_1nn"]
    assert probe["levels"][1]["rel_mse_s4"] < probe["levels"][1]["rel_mse_1nn"]


def test_wmt14_fren_v2_runtime_and_http_route(tmp_path: Path, monkeypatch):
    empty = tmp_path / "missing"
    wmt_rt = WMT14Runtime(empty, empty, empty, fren_v2_dir=empty)
    assert wmt_rt.fren_v2_available is False
    meta = wmt_rt.metadata()
    assert meta["fren_v2_available"] is False
    assert len(meta["fren_v2_presets"]) >= 30
    assert meta["fren_v2_test_count"] == len(meta["fren_v2_presets"])
    assert meta["fren_v2_summary"]["bleu_hard_l0_soft_all"] == pytest.approx(17.37)

    # Also verify full 3,003-pool loader when newstest2014_fren_refs.json is present
    fren_dir = tmp_path / "fren_pool"
    fren_dir.mkdir()
    (fren_dir / "newstest2014_fren_refs.json").write_text(
        json.dumps({"test_sources": ["Bonjour le monde.", "Le chat dort."], "test_references": ["Hello world.", "The cat sleeps."]})
    )
    wmt_pool_rt = WMT14Runtime(empty, empty, empty, fren_v2_dir=fren_dir)
    assert wmt_pool_rt.metadata()["fren_v2_test_count"] == 2
    rnd = wmt_pool_rt.random_fren_v2_example()
    assert rnd["total"] == 2 and rnd["french"] in {"Bonjour le monde.", "Le chat dort."}

    with pytest.raises(ValueError, match="must not be empty"):
        wmt_rt.translate_fren_v2("   ")
    with pytest.raises(ValueError, match="Unsupported decode_mode"):
        wmt_rt.translate_fren_v2("Bonjour", decode_mode="invalid_mode")

    import demo.runtimes as rt_mod

    captured = {}

    def _fake_generate(gen, s1, prefix, pad_id, dev, dicts, **kwargs):
        captured.update(kwargs)
        traj = [torch.tensor([[2, 3, 1, 0]]), torch.tensor([[2, 3, 4, 1]])]
        return traj[-1], traj

    class _FakeTok:
        def __call__(self, text, **kwargs):
            return {"input_ids": [10, 11, 12]}

        def decode(self, ids, skip_special_tokens=True):
            return "hello world" if 4 in ids else "hello"

    monkeypatch.setattr(rt_mod, "generate_v2_batch", _fake_generate)
    wmt_rt.fren_v2_available = True
    wmt_rt.fren_v2_loaded = True
    wmt_rt._fren_v2_tok = _FakeTok()
    wmt_rt._fren_v2_eos_id = 1
    wmt_rt._fren_v2_pad_id = 0
    wmt_rt._fren_v2_device = torch.device("cpu")
    wmt_rt._fren_v2_meta = {
        "levels": [1, 4],
        "level_kinds": ["ema", "omp"],
        "sparsity": 4,
        "coherence_thresh": 0.60,
        "prefix_len": 8,
        "steps": 60000,
        "total_params": 197_280_000,
        "non_emb_params": 139_040_000,
    }

    handler_cls = make_handler(
        DemoRuntime(empty),
        XSumRuntime(empty),
        LargeTSRuntime(empty),
        wmt_rt,
    )
    server = _ReusableThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/wmt14/fren/translate",
            data=json.dumps({
                "french": "Bonjour le monde",
                "reference": "hello world",
                "decode_mode": "hard_l0_soft_all",
                "cfg_scale": 0.5,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            out = json.loads(resp.read().decode("utf-8"))
        assert out["translation"] == "hello world"
        assert out["level_texts"] == ["hello", "hello world"]
        assert out["level_kinds"] == ["ema", "omp"]
        assert out["decode_mode"] == "hard_l0_soft_all"
        assert out["cfg_scale"] == pytest.approx(0.5)
        assert captured["hard_l0"] is True
        assert captured["soft_ema"] is True
        assert captured["soft_omp"] is True
        assert captured["cfg_scale"] == pytest.approx(0.5)
        assert captured["return_trajectory"] is True

        # Multi-variant compare=True: wire k7_s4 + k11_ema and verify EMA-only suppresses soft_omp
        calls = []

        def _fake_generate_multi(gen, s1, prefix, pad_id, dev, dicts, **kwargs):
            calls.append((gen, dict(kwargs)))
            if gen == "gen_k11":
                traj = [torch.tensor([[2, 1, 0, 0]]), torch.tensor([[2, 3, 1, 0]]), torch.tensor([[2, 3, 4, 1]])]
            else:
                traj = [torch.tensor([[2, 3, 1, 0]]), torch.tensor([[2, 3, 4, 1]])]
            return traj[-1], traj

        monkeypatch.setattr(rt_mod, "generate_v2_batch", _fake_generate_multi)
        wmt_rt.fren_v2_variants = ["k7_s4", "k11_ema"]
        wmt_rt._fren_v2_models = {
            "k7_s4": {
                "s1": "s1_k7",
                "gen": "gen_k7",
                "dicts": None,
                "eos_id": 1,
                "pad_id": 0,
                "device": torch.device("cpu"),
                "meta": dict(wmt_rt._fren_v2_meta, variant="k7_s4"),
            },
            "k11_ema": {
                "s1": "s1_k11",
                "gen": "gen_k11",
                "dicts": None,
                "eos_id": 1,
                "pad_id": 0,
                "device": torch.device("cpu"),
                "meta": {
                    "variant": "k11_ema",
                    "levels": [1, 4, 8],
                    "level_kinds": ["ema", "ema", "ema"],
                    "sparsity": 1,
                    "coherence_thresh": 0.60,
                    "prefix_len": 8,
                    "steps": 50000,
                    "total_params": 178_550_000,
                    "non_emb_params": 120_310_000,
                },
            },
        }
        assert wmt_rt.metadata()["fren_v2_summaries"]["k11_ema"]["bleu_hard_l0_soft_all"] == pytest.approx(20.96)
        assert wmt_rt.metadata()["fren_v2_summaries"]["k8_s2_v2k"]["bleu_soft_all"] == pytest.approx(21.25)
        assert wmt_rt.metadata()["fren_v2_summaries"]["k8_s2_v2k"]["bleu_soft_all_cfg025"] == pytest.approx(21.79)

        req_cmp = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/wmt14/fren/translate",
            data=json.dumps({
                "french": "Bonjour le monde",
                "reference": "hello world",
                "variant": "k7_s4",
                "compare": True,
                "decode_mode": "hard_l0_soft_all",
                "cfg_scale": 0.0,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_cmp) as resp:
            assert resp.status == 200
            out_cmp = json.loads(resp.read().decode("utf-8"))
        assert out_cmp["variant"] == "k7_s4"
        assert "comparison" in out_cmp
        assert out_cmp["comparison"]["variant"] == "k11_ema"
        assert len(out_cmp["comparison"]["level_texts"]) == 3
        assert len(calls) == 2
        assert calls[0][0] == "gen_k7" and calls[0][1]["soft_omp"] is True and calls[0][1]["hard_l0"] is True
        assert calls[1][0] == "gen_k11" and calls[1][1]["soft_omp"] is False and calls[1][1]["hard_l0"] is True

        # Promote k8_s2_v2k as default compare partner when present
        calls.clear()
        wmt_rt.fren_v2_variants = ["k8_s2_v2k", "k11_ema", "k7_s4"]
        wmt_rt._fren_v2_models["k8_s2_v2k"] = {
            "s1": "s1_k8",
            "gen": "gen_k8",
            "dicts": None,
            "eos_id": 1,
            "pad_id": 0,
            "device": torch.device("cpu"),
            "meta": dict(wmt_rt._fren_v2_meta, variant="k8_s2_v2k", sparsity=2),
        }
        assert wmt_rt.metadata()["fren_v2_summary"]["variant"] == "k8_s2_v2k"
        req_k8_cmp = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/wmt14/fren/translate",
            data=json.dumps({
                "french": "Bonjour le monde",
                "reference": "hello world",
                "variant": "k11_ema",
                "compare": True,
                "decode_mode": "soft_all",
                "cfg_scale": 0.25,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_k8_cmp) as resp:
            assert resp.status == 200
            out_k8_cmp = json.loads(resp.read().decode("utf-8"))
        assert out_k8_cmp["variant"] == "k11_ema"
        assert out_k8_cmp["comparison"]["variant"] == "k8_s2_v2k"
        assert calls[0][0] == "gen_k11" and calls[0][1]["soft_omp"] is False
        assert calls[1][0] == "gen_k8" and calls[1][1]["soft_omp"] is True

        # Invalid variant -> 400
        req_bad = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/wmt14/fren/translate",
            data=json.dumps({"french": "Bonjour", "variant": "unknown_variant"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_bad)
        assert exc_info.value.code == 400

        # GET /api/wmt14/fren/random returns a valid newstest2014 example
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/wmt14/fren/random") as resp:
            assert resp.status == 200
            rand_sample = json.loads(resp.read().decode("utf-8"))
        assert rand_sample["french"] and rand_sample["english"]
        assert "newstest2014 #" in rand_sample["title"]
    finally:
        server.shutdown()
        server.server_close()


def test_demo_tab_hash_anchors():
    js_path = Path(__file__).resolve().parent.parent / "demo" / "static" / "app.js"
    src = js_path.read_text(encoding="utf-8")
    for slug in (
        "bbc-summarization",
        "bbc-race",
        "de-en-demo",
        "fr-en-demo",
        "tinystories",
        "sudoku",
        "benchmarks",
        "why-omp-fails",
    ):
        assert f'"{slug}"' in src or f"{slug}:" in src
    assert 'addEventListener("hashchange"' in src
    assert 'URLSearchParams(window.location.search).get("tab")' in src


def test_collapse_adjacent_tokens_and_track2_defaults():
    from demo.runtimes import _collapse_adjacent_tokens

    # Collapses consecutive identical tokens, skips PAD, stops at EOS, preserves non-adjacent repeats
    ids = torch.tensor([5, 5, 7, 0, 7, 8, 5, 1, 9, 9])
    assert _collapse_adjacent_tokens(ids, eos_id=1, pad_id=0) == [5, 7, 8, 5]
    assert _collapse_adjacent_tokens([1, 2, 2], eos_id=1, pad_id=0) == []
    assert _collapse_adjacent_tokens([4, 4, 4], eos_id=None, pad_id=None) == [4]






