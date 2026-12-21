from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import polish_soft_decoder as psd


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
