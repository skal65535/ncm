"""Regression tests for bugs caught during adversarial code review."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.runtimes import PHASE3_XSUM_SUMMARY_TABLE, XSumRuntime
from scripts import polish_soft_decoder as psd


def test_benchmarks_table_k11_ema_params():
    """WMT14 Fr->En K=11 EMA must report 178.6M (not k8_s2_v2k's 173.3M)."""
    ema_rows = [r for r in PHASE3_XSUM_SUMMARY_TABLE if "WMT14 Fr→En EMA (K=11" in r["label"]]
    assert len(ema_rows) == 1
    assert ema_rows[0]["params"] == "178.6M"
    ood_rows = [r for r in PHASE3_XSUM_SUMMARY_TABLE if r["label"].startswith("OOD ")]
    assert len(ood_rows) == 3
    for row in ood_rows:
        assert "178.6M" in row["params"] and "173.3M" in row["params"]


def test_polish_selects_by_free_running_metric():
    """Polish checkpoint selection must prioritize free-running ROUGE/BLEU over teacher-forced CE."""
    assert hasattr(psd, "polish_primary_metric")
    assert psd.polish_primary_metric("cnndm") == "val_rouge1"
    assert psd.polish_primary_metric("xsum") == "val_rouge1"
    assert psd.polish_primary_metric("wmt14_fren") == "val_bleu_ctc"

    assert hasattr(psd, "is_better_polish_eval")
    # Teacher-forced CE improved (1.6 -> 1.2) while free-running ROUGE dropped (16.8 -> 16.5): MUST NOT replace best.
    assert psd.is_better_polish_eval(
        {"val_ce_soft": 1.20, "val_rouge1": 16.50},
        best_metric=16.80,
        best_ce=1.60,
        metric_key="val_rouge1",
    ) is False
    # Free-running ROUGE improved (16.8 -> 17.2): MUST replace best even if val_ce_soft is slightly higher.
    assert psd.is_better_polish_eval(
        {"val_ce_soft": 1.65, "val_rouge1": 17.20},
        best_metric=16.80,
        best_ce=1.60,
        metric_key="val_rouge1",
    ) is True
    # Exact tie on free-running metric -> break tie by lower val_ce_soft.
    assert psd.is_better_polish_eval(
        {"val_ce_soft": 1.40, "val_rouge1": 16.80},
        best_metric=16.80,
        best_ce=1.60,
        metric_key="val_rouge1",
    ) is True


def test_polish_synthesize_hard_l0():
    """synthesize_soft_latents(hard_l0=True) must select argmax hard embedding on level 0."""
    torch.manual_seed(0)
    B, L, C, V = 2, 4, 8, 5
    emb0 = nn.Embedding(V, C)
    emb1 = nn.Embedding(V, C)

    class DummyVQ:
        levels = [L, L]
        units = [SimpleNamespace(embedding=emb0), SimpleNamespace(embedding=emb1)]

        @staticmethod
        def _upsample(x, target_l):
            return x

        @staticmethod
        def _apply_quant_resi(x, li):
            return x

    s1 = SimpleNamespace(embed_dim=C, vq=DummyVQ())
    logits0 = torch.randn(B, L, V)
    logits1 = torch.randn(B, L, V)
    gt_targets = [torch.zeros(B, L, dtype=torch.long), torch.zeros(B, L, dtype=torch.long)]

    z_hard_l0 = psd.synthesize_soft_latents(
        s1, None, [logits0, logits1], gt_targets, [None, None], ["ema", "ema"],
        seq_len=L, te=1.0, to=0.5, mode="soft_all", device=torch.device("cpu"), hard_l0=True,
    )
    expected_l0 = emb0(logits0.argmax(dim=-1)).float()
    expected_l1 = (logits1 / 1.0).softmax(dim=-1) @ emb1.weight.float()
    torch.testing.assert_close(z_hard_l0, expected_l0 + expected_l1, atol=1e-5, rtol=1e-5)


def test_xray_handles_bf16_hidden_and_12l_baseline_fallback(monkeypatch):
    """xray() must cast bf16 h_out to float32 before fp32 heads and support showcase12l_ema_k9 baseline."""
    from demo import runtimes as rt

    class DummyLinear(nn.Module):
        def __init__(self, d_in, d_out):
            super().__init__()
            self.lin = nn.Linear(d_in, d_out)

        def forward(self, x):
            # Strict dtype match just like real nn.Linear on MPS/CUDA
            assert x.dtype == self.lin.weight.dtype, f"dtype mismatch: {x.dtype} vs {self.lin.weight.dtype}"
            return self.lin(x)

    class DummyS2(nn.Module):
        def __init__(self):
            super().__init__()
            self.levels = [4, 8]
            self.level_kinds = ["ema", "ema"]
            self.prefix_len = 8
            self.ctx_proj = nn.Linear(8, 8)
            self.ctx_ln = nn.LayerNorm(8)
            self.l0_query = nn.Parameter(torch.zeros(1, 4, 8))
            self.level_heads = nn.ModuleList([DummyLinear(8, 10), DummyLinear(8, 10)])
            self.blocks = nn.ModuleList()

        def encode_prefix(self, x):
            return self.ctx_ln(self.ctx_proj(x))

        def forward_single_level_hidden(self, h_prefix, cur_in, li, prefix_pad_mask=None):
            # Simulate autocast bfloat16 output!
            return torch.randn(1, self.levels[li], 8, dtype=torch.bfloat16)

        def forward_single_level(self, h_prefix, cur_in, li, prefix_pad_mask=None):
            return torch.randn(1, self.levels[li], 10, dtype=torch.float32)

    class DummyVQ:
        levels = [4, 8]
        units = [SimpleNamespace(embedding=nn.Embedding(10, 8)), SimpleNamespace(embedding=nn.Embedding(10, 8))]

        @staticmethod
        def _upsample(x, L):
            return x.repeat(1, L // x.shape[1], 1)

        @staticmethod
        def _apply_quant_resi(x, li):
            return x

        @staticmethod
        def _downsample(x, lv):
            return x[:, :lv, :]

    class DummyS1:
        embed_dim = 8
        vq = DummyVQ()

        @staticmethod
        def decoder(z):
            # Emit repeated tokens [5, 5, 6, 6, EOS, ...] to test CTC collapse on is_v2
            logits = torch.full((z.shape[0], z.shape[1], 50258), -10.0)
            seq = [5, 5, 6, 6, rt.XSUM_EOS_ID, rt.XSUM_PAD_ID, rt.XSUM_PAD_ID, rt.XSUM_PAD_ID]
            for i, tid in enumerate(seq[: z.shape[1]]):
                logits[:, i, tid] = 10.0
            return logits

    class DummyTok:
        @staticmethod
        def decode(ids, skip_special_tokens=True):
            return " ".join(f"w{i}" for i in ids)

    monkeypatch.setattr(rt, "XSUM_SUMMARY_LEN", 8)
    monkeypatch.setattr(rt, "encode_xsum_prefix", lambda gpt2, ids, dev: (torch.zeros(1, 8, 8), torch.zeros(1, 8, dtype=torch.bool)))
    monkeypatch.setattr(rt, "decode_summary_ids", lambda tok, ids: tok.decode([int(i) for i in ids if int(i) not in (rt.XSUM_EOS_ID, rt.XSUM_PAD_ID)]))
    monkeypatch.setattr(rt, "xsum_text_health", lambda texts: {"word_repeat_rate": 0.0})

    xr = XSumRuntime.__new__(XSumRuntime)
    xr.available = True
    xr.device = torch.device("cpu")
    xr.device_name = "cpu"
    xr.gpt2 = None
    xr.tok = DummyTok()
    xr.scorer = None
    xr._encode_article = lambda art: (torch.ones(1, 8, dtype=torch.long), 4)
    xr._trace_single_level_hidden_and_attn = lambda gen, hp, ci, li, pm, nd: (
        torch.zeros(1, gen.levels[li], 8),
        [1.0],
        torch.full((gen.levels[li], nd), 0.25),
    )

    s2_v2 = DummyS2()
    s2_ema = DummyS2()
    xr.variants = {
        "showcase12l_v2_goldilocks_k6_s2": {
            "spec": {"id": "showcase12l_v2_goldilocks_k6_s2", "label": "Goldilocks", "short": "Goldilocks", "color": "#059669"},
            "is_track_a": True,
            "is_v2": True,
            "s1": DummyS1(),
            "s2": s2_v2,
            "levels": [4, 8],
            "level_kinds": ["ema", "ema"],
            "sparsity": 2,
            "coherence_thresh": 0.60,
            "clamp_nonneg": True,
            "dicts_norm": [None, None],
        },
        "showcase12l_ema_k9": {
            "spec": {"id": "showcase12l_ema_k9", "label": "Baseline EMA 12L", "color": "#64748b"},
            "is_track_a": False,
            "is_v2": False,
            "s1": DummyS1(),
            "s2": s2_ema,
            "levels": [4, 8],
            "level_kinds": ["ema", "ema"],
            "sparsity": 1,
            "coherence_thresh": 1.0,
            "clamp_nonneg": False,
            "dicts_norm": None,
        },
    }

    out = xr.xray("Test BBC article.", variant="showcase12l_v2_goldilocks_k6_s2", temperature=0.0)
    # Must NOT crash on bf16 h_out, must collapse [5,5,6,6] -> [5,6] -> "w5 w6", and must populate 12L baseline!
    assert out["hero"]["summary"] == "w5 w6"
    assert out["baseline"] is not None
    assert out["baseline"]["id"] == "showcase12l_ema_k9"
