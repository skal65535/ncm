"""Backend runtimes for the NCM Sparse Coding Interactive Playground.

Consolidates all model loading and inference behind clean, thread-safe runtimes:
- SmallCodecLabRuntime: shared 12-level Stage 1 + Stage 2 lab used by both
  TinyStories (Tabs 1-3) and WMT14 domain-transfer (Tab 7 Part B).
- XSumRuntime: Large XSum conditional summarization (Tab 5).
- LargeTSRuntime: Large TinyStories 36M scale check (Tab 6).
- WMT14OfficialRuntime: lazy-loaded 264M official NCM De->En translator +
  live Tier-1 frozen-codebook OMP probe (Tab 7 Part A).
"""

from __future__ import annotations

from collections import Counter
import json
import logging
import math
import os
from pathlib import Path
import pickle
import random
import threading
import time
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from models.common import Block, LayerNorm, apply_rotary_emb, precompute_rope_cos_sin
from models.vqvae import VQVAE
from tokenization.bpe_tokenizer import BPETokenizer

ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger(__name__)

# Single process-wide lock for all MPS inference & global RNG operations.
_MPS_LOCK = threading.Lock()


def _pick_demo_device() -> torch.device:
    """Pick preferred compute device (mps -> cuda -> cpu), matching training scripts."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _collapse_adjacent_tokens(
    ids: Sequence[int] | torch.Tensor,
    eos_id: int | None = None,
    pad_id: int | None = None,
) -> list[int]:
    """CTC-style consecutive identical-token collapse before EOS/PAD.

    Unlike `-inf` logit substitution (which forces alien #2 runner-up tokens into
    shifted parallel duplicate slots), collapsing consecutive identical tokens
    removes parallel stutters cleanly (+0.55 BLEU / -19 PPL on WMT14 Fr->En).
    """
    seq = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
    out: list[int] = []
    prev: int | None = None
    for tid in seq:
        tid_i = int(tid)
        if eos_id is not None and tid_i == eos_id:
            break
        if pad_id is not None and tid_i == pad_id:
            continue
        if tid_i == prev:
            continue
        out.append(tid_i)
        prev = tid_i
    return out


def _pick_penalized_tokens(
    logits: torch.Tensor,
    frequency: float = 0.25,
    adjacency: tuple[float, int, float] | None = (3.5, 4, 0.5),
    ignore_ids: tuple[int, ...] = (),
) -> torch.Tensor:
    """NCM decode-time frequency & adjacency penalty (CPU fp32 for MPS/CPU parity)."""
    if frequency <= 0.0 and not adjacency:
        return logits.argmax(dim=-1).cpu()
    x = logits.detach().float().cpu()
    batch, length, vocab = x.shape
    strength = float(adjacency[0]) if adjacency else 0.0
    window = int(adjacency[1]) if adjacency and len(adjacency) > 1 else 1
    decay = float(adjacency[2]) if adjacency and len(adjacency) > 2 else 1.0
    counts = torch.zeros((batch, vocab), dtype=torch.float32)
    out = torch.empty((batch, length), dtype=torch.long)
    ignore_set = set(int(i) for i in ignore_ids)
    scale = x.std(dim=-1, keepdim=True).clamp_min(1.0)  # (B, L, 1)
    history: list[torch.Tensor] = []
    for pos in range(length):
        step = x[:, pos, :].clone()
        sc = scale[:, pos, :]
        if frequency > 0.0:
            step = step - (frequency * sc) * counts
        if strength > 0.0 and window > 0:
            for dist, prev_tok in enumerate(reversed(history[-window:])):
                pen = -strength * (decay ** dist)
                for b in range(batch):
                    tid = int(prev_tok[b].item())
                    if tid not in ignore_set:
                        if dist == 0:
                            step[b, tid] = float("-inf")
                        else:
                            step[b, tid] += pen * float(sc[b, 0].item())
        tok = step.argmax(dim=-1)
        out[:, pos] = tok
        history.append(tok)
        for b in range(batch):
            tid = int(tok[b].item())
            if tid not in ignore_set:
                counts[b, tid] += 1.0
    return out

try:
    from rouge_score import rouge_scorer
    from transformers import GPT2Model
    from scripts.train_xsum import (
        EOS_ID as XSUM_EOS_ID,
        LEVELS as XSUM_LEVELS,
        PAD_ID as XSUM_PAD_ID,
        PREFIX_LEN as XSUM_PREFIX_LEN,
        S1_CODEBOOK_V as XSUM_CODEBOOK_V,
        S2_N_EMBD as XSUM_S2_N_EMBD,
        S2_N_HEAD as XSUM_S2_N_HEAD,
        S2_N_LAYER as XSUM_S2_N_LAYER,
        SUMMARY_LEN as XSUM_SUMMARY_LEN,
        XSumNextConceptGenerator,
        decode_summary_ids,
        encode_prefix_with_gpt2 as encode_xsum_prefix,
        generate_summaries_batch,
        get_tokenizer as get_xsum_tokenizer,
        load_stage1_checkpoint as load_xsum_s1,
        pick_device as pick_xsum_device,
        sample_logits as sample_xsum_logits,
        text_health_metrics as xsum_text_health,
        vq_step_z_hat as xsum_vq_step_z_hat,
    )
    from scripts.train_xsum_omp_s2 import (
        MultiAtomXSumGenerator,
        get_normalized_dicts as get_track_a_dicts,
    )
    _XSUM_DEPS_OK = True
except Exception:
    _XSUM_DEPS_OK = False

try:
    from scripts.train_xsum_v2_12l import (
        XSumV2Generator,
        _sample_omp_v2 as xsum_v2_sample_omp,
        _vq_step_from_emb as xsum_v2_vq_step_from_emb,
        build_stage1_model as build_xsum_v2_s1,
    )
    _XSUM_V2_DEPS_OK = True
except Exception:
    _XSUM_V2_DEPS_OK = False

try:
    from scripts.train_tinystories_large import (
        LEVELS as TS_LARGE_LEVELS,
        LargeTSNextConceptGenerator,
        decode_story_ids as decode_ts_large_story,
        generate_stories_batch as generate_ts_large_batch,
        load_bpe_tokenizer as load_ts_large_bpe,
        load_stage1_checkpoint as load_ts_large_s1,
        pick_device as pick_ts_large_device,
        story_health_metrics as ts_large_health,
    )
    _TS_LARGE_DEPS_OK = True
except Exception:
    _TS_LARGE_DEPS_OK = False

try:
    from scripts.train_tinystories_omp_showcase import (
        generate_ts_omp_batch,
        load_ts_omp_stage1,
        load_ts_omp_stage2,
    )
    _TS_OMP_SHOWCASE_DEPS_OK = True
except Exception:
    _TS_OMP_SHOWCASE_DEPS_OK = False

try:
    from models.next_concept import NextConceptTransformer
    from tokenization.cholesky_omp import BatchedCholeskyOMP
    from tokenization.vqvae_tokenizer import VQVAETokenizer
    from utils.generation import make_token_picker
    _WMT14_OFFICIAL_DEPS_OK = True
except Exception:
    _WMT14_OFFICIAL_DEPS_OK = False

try:
    from scripts.train_wmt14_fren_v2 import (
        WMT14OptionAGenerator,
        decode_qwen_ids,
        generate_v2_batch,
        get_normalized_dicts,
        get_qwen_tokenizer,
        load_stage1_checkpoint as load_fren_v2_stage1,
    )
    _WMT14_FREN_V2_DEPS_OK = True
except Exception:
    _WMT14_FREN_V2_DEPS_OK = False

DEFAULT_SCRATCH = os.environ.get(
    "NCM_DEMO_CKPT_DIR",
    str(ROOT / "artifacts" / "demo_ckpts"),
)

CONTEXT_LEN = 128
CODEBOOK_V = 512
N_EMBD, N_HEAD, N_LAYER = 128, 4, 3

# Consistent collapse thresholds aligned with RESULT2.md SS15 & Tab 6
COLLAPSE_ENTROPY_MIN = 3.0
COLLAPSE_WORD_REP_MAX = 0.35
COLLAPSE_CHAR_REP_MAX = 0.15

VARIANT_SPECS = [
    {
        "id": "baseline",
        "label": "Baseline (EMA 0-11)",
        "short": "Baseline EMA",
        "kind": "rvq",
        "color": "#38bdf8",
        "stage1_ckpt": "phase1_train_baseline_ckpt.pt",
        "stage2_ckpt": "phase2_train_baseline_gen_ckpt.pt",
        "summary": "1-NN EMA codebook across all 12 levels (Stage 1: 87.38%, Gen. PPL: 1,119)",
    },
    {
        "id": "track_d0",
        "label": "Pure abs() OMP (0-11)",
        "short": "Pure abs() OMP",
        "kind": "omp",
        "color": "#f87171",
        "stage1_ckpt": "phase1_train_track_b_s1_k12_ckpt.pt",
        "stage2_ckpt": "phase2_train_track_d0_gen_ckpt.pt",
        "summary": "Unit-sphere abs() Cholesky-OMP s=1 on all 12 levels (Stage 1: 92.6%, Gen. PPL: 4,960)",
    },
    {
        "id": "track_hybrid",
        "label": "Hybrid abs() (EMA 0-7, OMP 8-11)",
        "short": "Hybrid abs()",
        "kind": "hybrid",
        "color": "#fbbf24",
        "stage1_ckpt": "phase1_train_track_hybrid_ckpt.pt",
        "stage2_ckpt": "phase2_train_track_hybrid_gen_ckpt.pt",
        "summary": "EMA 0-7 + abs() OMP 8-11 under fixed STE (Stage 1: 93.00%, Gen. PPL: 1,534)",
    },
    {
        "id": "track_hybrid_signed",
        "label": "Hybrid Signed (EMA 0-7, signed OMP 8-11)",
        "short": "Hybrid Signed (Ours)",
        "kind": "hybrid",
        "color": "#34d399",
        "stage1_ckpt": "phase1_train_track_hybrid_signed_ckpt.pt",
        "stage2_ckpt": "phase2_train_track_hybrid_signed_gen_ckpt.pt",
        "summary": "Strongest result: EMA 0-7 + signed=True OMP 8-11 (Stage 1: 92.96%, Gen. PPL: 1,123)",
    },
]

# Verified benchmark table from RESULT2.md (SS1-SS18)
RESULT_POINTS = [
    {"id": "baseline_gen", "label": "Baseline (EMA)", "s1_acc": 87.38, "s2_acc": 36.8, "rel_mse": 0.674, "gen_ppl": 1119, "entropy": 4.109, "repeat": 16.0, "group": "baseline"},
    {"id": "track_a_gen", "label": "Track A (ITAD)", "s1_acc": 88.00, "s2_acc": 36.7, "rel_mse": 0.611, "gen_ppl": 1153, "entropy": 4.111, "repeat": 17.0, "group": "itad"},
    {"id": "control_a_gen", "label": "Control A (Grad. Euclid)", "s1_acc": 86.46, "s2_acc": 34.65, "rel_mse": 0.700, "gen_ppl": 1168, "entropy": 4.142, "repeat": 17.5, "group": "control"},
    {"id": "track_d0_gen", "label": "Pure abs() OMP (s=1)", "s1_acc": 92.60, "s2_acc": 21.4, "rel_mse": 0.661, "gen_ppl": 4960, "entropy": 4.057, "repeat": 10.5, "group": "omp"},
    {"id": "track_c1_gen", "label": "Pure abs() OMP (s=2)", "s1_acc": 95.97, "s2_acc": 13.8, "rel_mse": 0.668, "gen_ppl": 3940, "entropy": 3.721, "repeat": 17.5, "group": "omp"},
    {"id": "track_c1_signed_gen", "label": "Signed OMP (s=2)", "s1_acc": 95.87, "s2_acc": 15.8, "rel_mse": 0.778, "gen_ppl": 3278, "entropy": 4.550, "repeat": 8.0, "group": "signed"},
    {"id": "control_b0a_gen", "label": "Control B0a (Signed s=1)", "s1_acc": 92.76, "s2_acc": 20.5, "rel_mse": 0.770, "gen_ppl": 1697, "entropy": 4.355, "repeat": 4.1, "group": "signed"},
    {"id": "control_b0b_gen", "label": "Control B0b (abs+margin)", "s1_acc": 92.58, "s2_acc": 18.7, "rel_mse": 0.736, "gen_ppl": 6082, "entropy": 3.843, "repeat": 7.1, "group": "omp"},
    {"id": "track_hybrid_gen", "label": "Hybrid abs() (EMA+OMP)", "s1_acc": 93.00, "s2_acc": 26.9, "rel_mse": 0.737, "gen_ppl": 1534, "entropy": 4.194, "repeat": 18.5, "group": "hybrid"},
    {"id": "track_hybrid_l11_gen", "label": "Hybrid L11 only", "s1_acc": 91.47, "s2_acc": 38.93, "rel_mse": 0.740, "gen_ppl": 1576, "entropy": 4.252, "repeat": 15.1, "group": "hybrid"},
    {"id": "track_hybrid_signed_gen", "label": "Hybrid Signed (OURS)", "s1_acc": 92.96, "s2_acc": 28.3, "rel_mse": 0.699, "gen_ppl": 1123, "entropy": 4.153, "repeat": 15.0, "group": "ours"},
    {"id": "track_d0_gen_corr", "label": "OMP + Corrupt (collapse)", "s1_acc": 92.60, "s2_acc": 21.4, "rel_mse": 0.678, "gen_ppl": 228, "entropy": 2.540, "repeat": 47.5, "group": "collapse"},
    {"id": "track_c3_gen_corr", "label": "Coupled + Corrupt (collapse)", "s1_acc": 95.97, "s2_acc": 14.2, "rel_mse": 0.681, "gen_ppl": 455, "entropy": 2.740, "repeat": 50.5, "group": "collapse"},
    {"id": "control_b0a_upred_gen", "label": "Signed + u_pred (collapse)", "s1_acc": 92.76, "s2_acc": 21.1, "rel_mse": 0.758, "gen_ppl": 386, "entropy": 2.717, "repeat": 41.6, "group": "collapse"},
]

# Verified 3-seed TinyStories replication from RESULT2.md SS20
SEED_REPLICATION = [
    {"variant": "baseline_gen (EMA)", "seed": 0, "s1_acc": 87.38, "s2_acc": 36.80, "rel_mse": 0.674, "gen_ppl": 1118.67, "entropy": 4.109, "repeat": None, "group": "baseline"},
    {"variant": "baseline_gen (EMA)", "seed": 1, "s1_acc": 87.59, "s2_acc": 36.44, "rel_mse": 0.685, "gen_ppl": 1157.04, "entropy": 4.120, "repeat": 18.6, "group": "baseline"},
    {"variant": "baseline_gen (EMA)", "seed": 2, "s1_acc": 87.50, "s2_acc": 36.04, "rel_mse": 0.686, "gen_ppl": 1130.07, "entropy": 4.124, "repeat": 18.5, "group": "baseline"},
    {"variant": "track_hybrid_signed_gen (Ours)", "seed": 0, "s1_acc": 92.96, "s2_acc": 28.35, "rel_mse": 0.700, "gen_ppl": 1123.06, "entropy": 4.153, "repeat": 15.0, "group": "ours"},
    {"variant": "track_hybrid_signed_gen (Ours)", "seed": 1, "s1_acc": 92.90, "s2_acc": 28.21, "rel_mse": 0.698, "gen_ppl": 1133.66, "entropy": 4.164, "repeat": 14.2, "group": "ours"},
    {"variant": "track_hybrid_signed_gen (Ours)", "seed": 2, "s1_acc": 92.90, "s2_acc": 28.22, "rel_mse": 0.690, "gen_ppl": 1142.03, "entropy": 4.158, "repeat": 13.6, "group": "ours"},
]

# Single source of truth for WMT14 domain-transfer results (RESULT2.md SS15, SS19)
WMT14_FULL_TABLE = [
    {
        "variant": "baseline_gen_wmt14 (EMA 0-11)",
        "s1_acc": 59.22,
        "s2_acc": 83.46,
        "rel_mse": 0.511,
        "flip": 2.24,
        "gen_ppl": 4951,
        "entropy": 4.077,
        "word_rep": 5.6,
        "char_rep": None,
        "note": "Healthy baseline",
        "group": "baseline",
    },
    {
        "variant": "track_d0_gen_wmt14 (Pure abs() OMP 0-11)",
        "s1_acc": 68.06,
        "s2_acc": 76.84,
        "rel_mse": 0.188,
        "flip": 13.50,
        "gen_ppl": 5.95,
        "entropy": 1.003,
        "word_rep": 42.9,
        "char_rep": None,
        "note": "Severe collapse (6x flip rate)",
        "group": "collapse",
    },
    {
        "variant": "control_b0a_wmt14_gen (Signed all-OMP 0-11)",
        "s1_acc": 67.77,
        "s2_acc": 78.36,
        "rel_mse": 0.385,
        "flip": None,
        "gen_ppl": 1158,
        "entropy": 3.627,
        "word_rep": 4.0,
        "char_rep": 27.5,
        "note": "Punctuation collapse (SS15)",
        "group": "collapse",
    },
    {
        "variant": "track_hybrid_gen_wmt14 (EMA 0-7, abs OMP 8-11)",
        "s1_acc": 69.49,
        "s2_acc": 77.07,
        "rel_mse": 0.541,
        "flip": 6.47,
        "gen_ppl": 7758,
        "entropy": 4.198,
        "word_rep": 13.5,
        "char_rep": 6.7,
        "note": "Prevents char-collapse",
        "group": "hybrid",
    },
    {
        "variant": "track_hybrid_signed_gen_wmt14 (EMA 0-7, signed OMP 8-11)",
        "s1_acc": 68.69,
        "s2_acc": 78.08,
        "rel_mse": 0.544,
        "flip": None,
        "gen_ppl": 8281,
        "entropy": 4.346,
        "word_rep": 11.3,
        "char_rep": 5.7,
        "note": "No char-collapse; +6.7% vs abs()",
        "group": "warn",
    },
]

WMT14_DOMAIN_SPECS = [
    {
        "id": "baseline",
        "label": "WMT14 Baseline (EMA 0-11)",
        "short": "Baseline EMA",
        "kind": "rvq",
        "color": "#38bdf8",
        "stage1_ckpt": "phase1_train_baseline_wmt14_ckpt.pt",
        "stage2_ckpt": "phase2_train_baseline_gen_wmt14_ckpt.pt",
        "summary": "1-NN EMA across all 12 levels (S1: 59.2%, Flip@0.05: 2.2%, Gen. PPL: 4,951)",
    },
    {
        "id": "track_d0",
        "label": "WMT14 Pure abs() OMP (0-11)",
        "short": "Pure abs() OMP",
        "kind": "omp",
        "color": "#f87171",
        "stage1_ckpt": "phase1_train_track_b_s1_k12_wmt14_ckpt.pt",
        "stage2_ckpt": "phase2_train_track_d0_gen_wmt14_ckpt.pt",
        "summary": "All-OMP s=1 abs() (S1: 68.1%, Flip@0.05: 13.5%, Gen. PPL: 5.95 — severe collapse)",
    },
    {
        "id": "track_hybrid",
        "label": "WMT14 Hybrid abs() (EMA 0-7, OMP 8-11)",
        "short": "Hybrid abs()",
        "kind": "hybrid",
        "color": "#fbbf24",
        "stage1_ckpt": "phase1_train_track_hybrid_wmt14_ckpt.pt",
        "stage2_ckpt": "phase2_train_track_hybrid_gen_wmt14_ckpt.pt",
        "summary": "EMA 0-7 + abs() OMP 8-11 (S1: 69.5%, Flip@0.05: 6.5%, Gen. PPL: 7,758, no char-collapse)",
    },
    {
        "id": "track_hybrid_signed",
        "label": "WMT14 Hybrid Signed (EMA 0-7, signed OMP 8-11)",
        "short": "Hybrid Signed",
        "kind": "hybrid",
        "color": "#34d399",
        "stage1_ckpt": "phase1_train_track_hybrid_signed_wmt14_ckpt.pt",
        "stage2_ckpt": "phase2_train_track_hybrid_signed_gen_wmt14_ckpt.pt",
        "summary": "EMA 0-7 + signed OMP 8-11 (S1: 68.7%, Gen. PPL: 8,281, H=4.35, char-rep 5.7%)",
    },
]

XSUM_VARIANT_SPECS = [
    {
        "id": "showcase12l_ema_k9",
        "source": "xsum",
        "s1_source": "xsum",
        "s2_source": "showcase_12l",
        "is_track_a": False,
        "s1_file": "stage1_baseline.pt",
        "s2_file": "stage2_showcase12l_ema_k9.pt",
        "s1_metrics_file": "stage1_baseline_metrics.json",
        "s2_results_file": "stage2_showcase12l_ema_k9_results.json",
        "label": "Baseline EMA 12L (K=9, 100M)",
        "short": "Baseline EMA 12L (K=9)",
        "color": "#64748b",
        "description": "12L d=768 9-level EMA baseline (100.0M, T=210): 26.08/6.32/20.91 soft+CTC on unseen N=1,000 (227.0 PPL), 110.4 ms E2E",
    },
    {
        "id": "showcase12l_v2_goldilocks_k6_s2",
        "source": "showcase_12l_v2_goldilocks",
        "s1_source": "showcase_12l_v2_goldilocks",
        "s2_source": "showcase_12l_v2_goldilocks",
        "is_track_a": True,
        "is_v2": True,
        "s1_file": "stage1_k6_s2_v1k.pt",
        "s2_file": "stage2_v2_k6_s2_v1k.pt",
        "s1_metrics_file": "stage1_k6_s2_v1k_results.json",
        "s2_results_file": "stage2_v2_k6_s2_v1k_results.json",
        "label": "Goldilocks SNCM 12L (K=6 s=2 ★, 99.1M)",
        "short": "Goldilocks SNCM 12L (K=6 ★)",
        "color": "#059669",
        "description": "12L d=768 6-level SNCM 4 EMA + 2 s=2 OMP (99.1M, T=130, fine_drop=0.15 + sqrt-loss): 24.56/5.94/20.12 soft+CTC on unseen N=1,000 (172.7 PPL, −24% vs EMA; R2 tied p=0.086), 77.1 ms E2E (1.43×)",
    },
    {
        "id": "showcase12l_omp_s4_k5_shared",
        "source": "track_a",
        "s1_source": "track_a",
        "s2_source": "showcase_12l",
        "is_track_a": True,
        "s1_file": "stage1_s4_k5_coh60_s0.pt",
        "s2_file": "stage2_showcase12l_omp_s4_k5_shared.pt",
        "s1_metrics_file": "stage1_s4_k5_coh60_s0_results.json",
        "s2_results_file": "stage2_showcase12l_omp_s4_k5_shared_results.json",
        "label": "SNCM OMP s=4 Shared 12L (K=5, 99.5M)",
        "short": "SNCM OMP s=4 12L (K=5)",
        "color": "#0d9488",
        "description": "12L d=768 5-level SNCM 3 EMA + 2 s=4 OMP shared (99.5M, 4.7 ep): 22.27/4.35/17.62 greedy (4.2% rep), 68.6 ms E2E (1.62×)",
    },
    {
        "id": "baseline",
        "source": "xsum",
        "s1_file": "stage1_baseline.pt",
        "s2_file": "stage2_baseline.pt",
        "s1_metrics_file": "stage1_baseline_metrics.json",
        "s2_results_file": "stage2_baseline_results.json",
        "label": "Baseline EMA (K=9, 9 EMA)",
        "short": "Baseline EMA (K=9)",
        "color": "#64748b",
        "description": "9 EMA levels (52.0M): 90.8% S1, 11.52/1.60/9.71 greedy (36.8% rep), 12.2 ms NCM",
    },
    {
        "id": "a2_k6_chol_s2_coupled",
        "source": "track_a",
        "s1_file": "stage1_a2_k6_chol_s2_coh06.pt",
        "s2_file": "stage2_a2_k6_chol_s2_coupled.pt",
        "s1_metrics_file": "stage1_a2_k6_chol_s2_coh06_results.json",
        "s2_results_file": "stage2_a2_k6_chol_s2_coupled_results.json",
        "label": "Cholesky-OMP s=2 Coupled (K=6, 1.45×)",
        "short": "OMP s=2 (K=6)",
        "color": "#06b6d4",
        "description": "3 EMA + 3 s=2 OMP (51.5M): 94.5% S1, 15.90/1.48/12.77 greedy (12.7% rep), 8.4 ms NCM (1.45×)",
    },
    {
        "id": "s4_k5_coupled_s0",
        "source": "track_a",
        "s1_file": "stage1_s4_k5_coh60_s0.pt",
        "s2_file": "stage2_s4_k5_coupled_s0.pt",
        "s1_metrics_file": "stage1_s4_k5_coh60_s0_results.json",
        "s2_results_file": "stage2_s4_k5_coupled_s0_results.json",
        "label": "Cholesky-OMP s=4 Coupled (K=5, 1.69× ★)",
        "short": "OMP s=4 (K=5 ★)",
        "color": "#10b981",
        "description": "3 EMA + 2 s=4 OMP (54.2M): 95.3% S1, 16.83/1.82/13.57 3s greedy, 17.08/1.56/12.92 tail=0 (PPL 1039), 7.2 ms (1.69×)",
    },
    {
        "id": "s4_k4_shared_s0",
        "source": "track_a",
        "s1_file": "stage1_s4_k4_coh60_s0.pt",
        "s2_file": "stage2_s4_k4_shared_s0.pt",
        "s1_metrics_file": "stage1_s4_k4_coh60_s0_results.json",
        "s2_results_file": "stage2_s4_k4_shared_s0_results.json",
        "label": "Cholesky-OMP s=4 Shared (K=4, 2.09×, 46.3M)",
        "short": "OMP s=4 (K=4, 2.1×)",
        "color": "#a855f7",
        "description": "2 EMA + 2 s=4 OMP shared head (46.3M, 5.7M < EMA): 95.3% S1, 16.85/1.37/13.60 greedy (11.4% rep), 5.8 ms (2.09×)",
    },
    {
        "id": "s8_k5_shared_s0",
        "source": "track_a",
        "s1_file": "stage1_s8_k5_coh60_s0.pt",
        "s2_file": "stage2_s8_k5_shared_s0.pt",
        "s1_metrics_file": "stage1_s8_k5_coh60_s0_results.json",
        "s2_results_file": "stage2_s8_k5_shared_s0_results.json",
        "label": "Cholesky-OMP s=8 Shared (K=5 Frontier, 48.2M)",
        "short": "OMP s=8 (K=5)",
        "color": "#f59e0b",
        "description": "3 EMA + 2 s=8 OMP shared head (48.2M, 0.0% neg-α): 95.7% S1, 17.15/1.64/14.15 greedy, 17.43 R1 / 997 PPL tail=0",
    },
]

# Verified Pareto + Cross-Domain Headroom Law table (RESULT3.md Sections A-E5e)
PHASE3_XSUM_SUMMARY_TABLE = [
    {"group": "WMT14 Fr→En", "label": "WMT14 Fr→En EMA (K=11, newstest2014 N=3003)", "k": 11, "params": "178.6M", "s1_acc": "93.90%", "g_rouge": "BLEU 20.97 (chrF++ 47.00, CTC)", "g_rep": "0.0%", "s_rouge": "CFG=0.25: 21.33 / 47.74", "tail_rouge": "—", "ppl": "212.1 / 203.5", "ncm_ms": "4.23 ms L40S (1.00×)", "highlight": False},
    {"group": "WMT14 Fr→En", "label": "WMT14 Fr→En SNCM s=2 (K=8 v3 ★, N=3003)", "k": 8, "params": "173.3M", "s1_acc": "96.80%", "g_rouge": "BLEU 21.82 (chrF++ 48.61, CTC)", "g_rep": "0.0%", "s_rouge": "CFG=0.25: 22.34 / 49.19", "tail_rouge": "MBR M=8: 22.86 / 49.93", "ppl": "211.8 / 194.0", "ncm_ms": "3.14 ms L40S (1.35×)", "highlight": True},
    {"group": "WMT14 Fr→En", "label": "OOD FLORES-200 (N=2009, zero re-tuning)", "k": "8 vs 11", "params": "173.3M vs 178.6M", "s1_acc": "OOD", "g_rouge": "25.65 vs 24.38 (+1.27 BLEU, p<1e-4)", "g_rep": "0.1%", "s_rouge": "chrF++ 51.76 vs 50.10 (+1.66)", "tail_rouge": "—", "ppl": "169.3 vs 166.8", "ncm_ms": "19.8 vs 28.2 (1.42×)", "highlight": True},
    {"group": "WMT14 Fr→En", "label": "OOD WMT15 newstest2015 (N=1500)", "k": "8 vs 11", "params": "173.3M vs 178.6M", "s1_acc": "OOD", "g_rouge": "23.08 vs 22.39 (+0.69 BLEU)", "g_rep": "0.1%", "s_rouge": "chrF++ 47.34 vs 46.13 (+1.21, p<1e-4)", "tail_rouge": "—", "ppl": "270.5 vs 253.1", "ncm_ms": "19.6 vs 28.3 (1.44×)", "highlight": False},
    {"group": "WMT14 Fr→En", "label": "OOD OPUS-100 subtitles (N=2000)", "k": "8 vs 11", "params": "173.3M vs 178.6M", "s1_acc": "OOD", "g_rouge": "18.39 vs 18.44 (−0.05 BLEU)", "g_rep": "0.1%", "s_rouge": "chrF++ 42.59 vs 42.00 (+0.60, p=0.004)", "tail_rouge": "—", "ppl": "208.4 vs 186.8", "ncm_ms": "19.6 vs 28.4 (1.45×)", "highlight": False},
    {"group": "XSum 12L", "label": "XSum 12L EMA Baseline (K=9, unseen N=1000)", "k": 9, "params": "100.0M", "s1_acc": "90.84%", "g_rouge": "24.47 / 5.99 / 19.54 (hard+CTC)", "g_rep": "0.3%", "s_rouge": "26.08 / 6.32 / 20.91 (soft+CTC)", "tail_rouge": "—", "ppl": "205.2 / 227.0", "ncm_ms": "110.4 E2E (1.00×)", "highlight": False},
    {"group": "XSum 12L", "label": "XSum 12L Goldilocks SNCM s=2 (K=6 ★, N=1000)", "k": 6, "params": "99.1M", "s1_acc": "96.76%", "g_rouge": "21.71 / 5.30 / 17.98 (hard+CTC)", "g_rep": "0.2%", "s_rouge": "24.56 / 5.94 / 20.12 (R2 p=0.086)", "tail_rouge": "test256: 25.12/6.65/20.84", "ppl": "138.5 / 172.7 (−24%)", "ncm_ms": "77.1 E2E (1.43×)", "highlight": True},
    {"group": "XSum", "label": "Baseline EMA (K=9, 3-seed)", "k": 9, "params": "52.0M", "s1_acc": "90.84%", "g_rouge": "11.52 / 1.60 / 9.71", "g_rep": "36.8%", "s_rouge": "13.51 / 1.28 / 10.65", "tail_rouge": "—", "ppl": "487 / 1251", "ncm_ms": "12.2 (1.00×)", "highlight": False},
    {"group": "XSum", "label": "Tapered-V EMA (root-sparing, B3)", "k": 9, "params": "~52M", "s1_acc": "91.33%", "g_rouge": "12.08 / 1.50 / 10.20", "g_rep": "36.3%", "s_rouge": "13.88 / 1.41 / 10.98", "tail_rouge": "—", "ppl": "—", "ncm_ms": "—", "highlight": False},
    {"group": "XSum", "label": "Hybrid Signed s=1 (K=9, 3-seed)", "k": 9, "params": "52.0M", "s1_acc": "92.98%", "g_rouge": "13.85 / 1.42 / 11.28", "g_rep": "22.3%", "s_rouge": "14.04 / 1.12 / 11.00", "tail_rouge": "—", "ppl": "863 / 1910", "ncm_ms": "12.0 (1.02×)", "highlight": False},
    {"group": "XSum", "label": "Pure EMA Depth-Cut Control (K=6)", "k": 6, "params": "47.5M", "s1_acc": "88.46%", "g_rouge": "10.77 / 1.34 / 9.08", "g_rep": "42.0%", "s_rouge": "12.38 / 1.22 / 9.99", "tail_rouge": "—", "ppl": "685 / 1225", "ncm_ms": "8.2 (1.49×)", "highlight": False},
    {"group": "XSum", "label": "Cholesky-OMP s=2 Coupled (K=6, 3-seed)", "k": 6, "params": "51.5M", "s1_acc": "94.53%", "g_rouge": "15.90 / 1.48 / 12.77", "g_rep": "12.7%", "s_rouge": "14.52 / 0.80 / 11.31", "tail_rouge": "14.91 / 0.95 / 11.30", "ppl": "956 / 1762*", "ncm_ms": "8.4 (1.45×)", "highlight": False},
    {"group": "XSum", "label": "Cholesky-OMP s=4 Coupled (K=5, 3-seed ★)", "k": 5, "params": "54.2M", "s1_acc": "95.31%", "g_rouge": "16.83 / 1.82 / 13.57", "g_rep": "12.8%", "s_rouge": "15.77 / 0.82 / 12.03", "tail_rouge": "17.08 / 1.56 / 12.92", "ppl": "597 / 1039*", "ncm_ms": "7.2 (1.69×)", "highlight": True},
    {"group": "XSum", "label": "Cholesky-OMP s=4 Shared (K=5, 47.8M)", "k": 5, "params": "47.8M", "s1_acc": "95.33%", "g_rouge": "16.49 / 1.66 / 13.55", "g_rep": "13.3%", "s_rouge": "15.65 / 0.84 / 12.27", "tail_rouge": "17.01 / 1.18 / 13.13", "ppl": "560 / 1028*", "ncm_ms": "7.2 (1.71×)", "highlight": False},
    {"group": "XSum", "label": "Cholesky-OMP s=8 Shared (K=5 Frontier)", "k": 5, "params": "48.2M", "s1_acc": "95.70%", "g_rouge": "17.15 / 1.64 / 14.15", "g_rep": "16.4%", "s_rouge": "16.05 / 0.85 / 12.56", "tail_rouge": "17.43 / 1.07 / 13.82", "ppl": "620 / 997*", "ncm_ms": "—", "highlight": True},
    {"group": "XSum", "label": "Cholesky-OMP s=4 Shared (K=4, 2.09×)", "k": 4, "params": "46.3M", "s1_acc": "95.33%", "g_rouge": "16.85 / 1.37 / 13.60", "g_rep": "11.4%", "s_rouge": "15.21 / 0.68 / 11.45", "tail_rouge": "16.07 / 1.04 / 12.38", "ppl": "771 / 1339*", "ncm_ms": "5.8 (2.09×)", "highlight": False},
    {"group": "CNN/DM", "label": "CNN/DM 12L EMA Control (K=9, L=64, unseen N=1000)", "k": 9, "params": "100.0M", "s1_acc": "96.37%", "g_rouge": "15.28 / 1.98 / 11.21 (hard+CTC)", "g_rep": "0.8%", "s_rouge": "17.24 / 2.31 / 12.91 (soft+CTC)", "tail_rouge": "CFG=0.25: 17.48/2.43/13.01", "ppl": "124.9 / 124.7", "ncm_ms": "65.8 E2E (1.00×)", "highlight": False},
    {"group": "CNN/DM", "label": "CNN/DM 12L SNCM s=2 (K=6, L=64, zero-tuning)", "k": 6, "params": "99.1M", "s1_acc": "98.21%", "g_rouge": "14.93 / 1.80 / 10.98 (tied p=0.15)", "g_rep": "0.8%", "s_rouge": "16.35 / 1.96 / 12.41 (soft+CTC)", "tail_rouge": "CFG=0.25: 16.62/2.03/12.45", "ppl": "166.4 / 166.2", "ncm_ms": "47.7 E2E (1.38×)", "highlight": True},
    {"group": "CNN/DM", "label": "CNN/DM Baseline EMA (K=9, L=64)", "k": 9, "params": "52.0M", "s1_acc": "92.41%", "g_rouge": "8.80 / 0.51 / 6.95", "g_rep": "39.8%", "s_rouge": "12.11 / 0.48 / 8.58", "tail_rouge": "—", "ppl": "269 / 1131", "ncm_ms": "—", "highlight": False},
    {"group": "CNN/DM", "label": "CNN/DM OMP s=2 Coupled (K=6, 3+3)", "k": 6, "params": "51.5M", "s1_acc": "96.30%", "g_rouge": "15.21 / 0.79 / 11.01", "g_rep": "14.6%", "s_rouge": "14.78 / 0.50 / 10.00", "tail_rouge": "15.13 / 0.53 / 10.25", "ppl": "413 / 1017*", "ncm_ms": "—", "highlight": False},
    {"group": "CNN/DM", "label": "CNN/DM OMP s=4 Coupled (K=5, 3+2 ★)", "k": 5, "params": "54.2M", "s1_acc": "97.05%", "g_rouge": "13.35 / 0.83 / 10.51", "g_rep": "13.7%", "s_rouge": "15.52 / 0.45 / 10.45", "tail_rouge": "15.96 / 0.80 / 11.13", "ppl": "348 / 665*", "ncm_ms": "—", "highlight": True},
    {"group": "CNN/DM", "label": "CNN/DM OMP s=4 Coupled (K=6, 4+2 ★)", "k": 6, "params": "55.7M", "s1_acc": "97.04%", "g_rouge": "15.19 / 0.74 / 11.25", "g_rep": "13.2%", "s_rouge": "15.93 / 0.47 / 10.88", "tail_rouge": "15.19 / 0.50 / 10.71", "ppl": "422 / 724*", "ncm_ms": "—", "highlight": True},
    {"group": "WMT14 50k", "label": "WMT14 50k+Qwen3 EMA (K=9, N=3003)", "k": 9, "params": "52.0M", "s1_acc": "80.09%", "g_rouge": "chrF++ 13.04 (BLEU 0.19)", "g_rep": "32.6%", "s_rouge": "chrF++ 14.21", "tail_rouge": "—", "ppl": "TF MSE 0.436", "ncm_ms": "14.7 E2E", "highlight": False},
    {"group": "WMT14 50k", "label": "WMT14 50k+Qwen3 OMP s=4 (K=5 ★)", "k": 5, "params": "54.3M", "s1_acc": "86.70%", "g_rouge": "chrF++ 14.30 (BLEU 0.15)", "g_rep": "5.9%", "s_rouge": "chrF++ 15.20", "tail_rouge": "chrF++ 15.15 (BLEU 0.19)", "ppl": "TF MSE 0.163", "ncm_ms": "12.6 E2E", "highlight": True},
    {"group": "Code 50k", "label": "Python CodeSearchNet EMA (K=9, N=1000)", "k": 9, "params": "52.0M", "s1_acc": "96.55%", "g_rouge": "BLEU 9.82 (def 93.3%)", "g_rep": "18.4%", "s_rouge": "BLEU 9.67", "tail_rouge": "—", "ppl": "TF MSE 0.432", "ncm_ms": "16.4 E2E", "highlight": False},
    {"group": "Code 50k", "label": "Python CodeSearchNet OMP s=2 (K=6 ★)", "k": 6, "params": "51.5M", "s1_acc": "97.71%", "g_rouge": "BLEU 10.84 (def 98.5%)", "g_rep": "4.9%", "s_rouge": "BLEU 9.93", "tail_rouge": "—", "ppl": "TF MSE 0.198", "ncm_ms": "13.5 E2E", "highlight": True},
    {"group": "Code 50k", "label": "Python CodeSearchNet OMP s=4 (K=5)", "k": 5, "params": "54.3M", "s1_acc": "97.99%", "g_rouge": "BLEU 6.97 (over-compressed)", "g_rep": "8.4%", "s_rouge": "BLEU 7.59", "tail_rouge": "BLEU 7.60", "ppl": "TF MSE 0.136", "ncm_ms": "—", "highlight": False},
]

PARETO_FRONTIER_POINTS = [
    {"id": "ema_k9", "label": "EMA K=9 (52.0M)", "k": 9, "s": 1, "ms": 12.21, "r1": 11.52, "r2": 1.60, "rep": 36.8, "params": 52.0, "color": "#64748b", "group": "ema"},
    {"id": "ema_k6", "label": "EMA K=6 (47.5M)", "k": 6, "s": 1, "ms": 8.22, "r1": 10.77, "r2": 1.34, "rep": 42.0, "params": 47.5, "color": "#94a3b8", "group": "ema"},
    {"id": "s1_k9", "label": "s=1 K=9 (52.0M)", "k": 9, "s": 1, "ms": 12.00, "r1": 13.85, "r2": 1.42, "rep": 22.3, "params": 52.0, "color": "#3b82f6", "group": "omp"},
    {"id": "s2_k9", "label": "s=2 K=9 (56.1M)", "k": 9, "s": 2, "ms": 12.48, "r1": 15.48, "r2": 1.34, "rep": 14.4, "params": 56.1, "color": "#06b6d4", "group": "omp"},
    {"id": "s2_k6", "label": "s=2 K=6 (51.5M)", "k": 6, "s": 2, "ms": 8.40, "r1": 15.90, "r2": 1.48, "rep": 12.7, "params": 51.5, "color": "#14b8a6", "group": "omp"},
    {"id": "s4_k6", "label": "s=4 K=6 (59.8M)", "k": 6, "s": 4, "ms": 8.65, "r1": 17.20, "r2": 1.26, "rep": 13.6, "params": 59.8, "color": "#f59e0b", "group": "omp"},
    {"id": "s4_k5", "label": "s=4 K=5 coupled ★ (54.2M)", "k": 5, "s": 4, "ms": 7.21, "r1": 16.83, "r2": 1.82, "rep": 12.8, "params": 54.2, "color": "#10b981", "group": "star"},
    {"id": "s4_k5_sh", "label": "s=4 K=5 shared (47.8M)", "k": 5, "s": 4, "ms": 7.16, "r1": 16.49, "r2": 1.66, "rep": 13.3, "params": 47.8, "color": "#34d399", "group": "omp"},
    {"id": "s4_k4", "label": "s=4 K=4 coupled (52.7M, 2.1×)", "k": 4, "s": 4, "ms": 5.82, "r1": 17.07, "r2": 1.30, "rep": 9.8, "params": 52.7, "color": "#a855f7", "group": "omp"},
    {"id": "s4_k4_sh", "label": "s=4 K=4 shared (46.3M, 2.1×)", "k": 4, "s": 4, "ms": 5.83, "r1": 16.85, "r2": 1.37, "rep": 11.4, "params": 46.3, "color": "#c084fc", "group": "omp"},
]

TS_LARGE_VARIANT_SPECS = [
    {
        "id": "baseline",
        "label": "Large TinyStories Baseline (12 EMA, V=2048)",
        "short": "Baseline EMA",
        "color": "#38bdf8",
        "description": "16.0M S1 + 20.2M S2, 200k stories: 99.68% S1, 4.15% flip, 258.6 PPL @ T=1.0, 124.9 @ T=0.85",
    },
    {
        "id": "hybrid_signed",
        "label": "Hybrid Signed V=2048 (8 EMA + 4 OMP, clean_ste)",
        "short": "Hybrid Signed (V=2048)",
        "color": "#fbbf24",
        "description": "8 EMA + 4 signed-OMP (V=2048): 99.93% S1 (4.6x lower MSE), 8.61% flip, 200.0 PPL @ T=0.85",
    },
    {
        "id": "hybrid_signed_omp1024",
        "label": "Hybrid Signed OMP-V1024 (8 EMA V=2048 + 4 OMP V=1024)",
        "short": "Hybrid Signed (OMP V=1024)",
        "color": "#a78bfa",
        "description": "8 EMA (V=2048) + 4 signed-OMP (V=1024): 3.64% flip (lowest), 62.7% TF acc (highest), yet 178.9 PPL @ T=0.85",
    },
    {
        "id": "hybrid_signed_omp512",
        "label": "Hybrid Signed OMP-V512 (8 EMA V=2048 + 4 OMP V=512)",
        "short": "Hybrid Signed (OMP V=512)",
        "color": "#34d399",
        "description": "8 EMA (V=2048) + 4 signed-OMP (V=512): 4.06% flip, 152.1 PPL @ T=0.85 (~64% gap closed), lowest word-rep",
    },
    {
        "id": "hybrid_signed_omp512_depth",
        "label": "Hybrid OMP-V512 + Depth Revival (§22.5 Causal Test)",
        "short": "OMP V=512 + Depth",
        "color": "#f472b6",
        "description": "Revives L2–L4 (70–95% util) & cuts L11 burden 7.8×, but over-activates L0–L1 (260.6 PPL @ T=0.85)",
    },
]


class _Cfg:
    def __init__(self, **kw: Any):
        self.__dict__.update(kw)


class _BaseToyGenerator(nn.Module):
    """Shared block-diagonal RoPE transformer backbone for 12-level Stage 2 generators."""

    def __init__(self, vqvae_embed_dim: int, levels: list[int], sparsity: int, V: int):
        super().__init__()
        self.levels = levels
        self.sparsity = sparsity
        self.V = V
        n_levels = len(levels)

        cfg = _Cfg(n_embd=N_EMBD, n_head=N_HEAD, bias=True, dropout=0.0, use_qk_norm=True)
        self.wte = nn.Linear(vqvae_embed_dim, N_EMBD, bias=True)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(N_LAYER)])
        self.ln_f = LayerNorm(N_EMBD, bias=True)
        self.wle = nn.Embedding(n_levels, N_EMBD)

        head_dim = N_EMBD // N_HEAD
        pos_full = torch.cat(
            [torch.zeros(1, dtype=torch.long)]
            + [torch.arange(l, dtype=torch.long) for l in levels]
        )
        cos_full, sin_full = precompute_rope_cos_sin(pos_full, head_dim, 100000)
        self.register_buffer("rope_cos", cos_full, persistent=False)
        self.register_buffer("rope_sin", sin_full, persistent=False)

        level_id_target = torch.cat(
            [torch.full((l,), i, dtype=torch.long) for i, l in enumerate(levels)]
        )
        level_id_full = torch.cat([torch.full((1,), -1, dtype=torch.long), level_id_target])
        same_level = level_id_full[:, None] == level_id_full[None, :]
        is_prefix_col = level_id_full == -1
        can_attend = same_level | is_prefix_col[None, :]
        attn_mask = torch.where(can_attend, torch.zeros(()), torch.full((), float("-inf")))
        self.register_buffer("attn_mask", attn_mask.view(1, 1, *attn_mask.shape), persistent=False)
        self.register_buffer("level_id_target", level_id_target, persistent=False)

        self.l0_query = nn.Parameter(torch.zeros(1, levels[0], vqvae_embed_dim))

    def forward_partial(self, x_target_so_far: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        t_partial = x_target_so_far.shape[1]
        mask = self.attn_mask[:, :, : t_partial + 1, : t_partial + 1]
        cos, sin = self.rope_cos[: t_partial + 1], self.rope_sin[: t_partial + 1]
        h_target = self.wte(x_target_so_far) + self.wle(self.level_id_target[:t_partial])
        h_prefix = self.wte(prefix)
        h = torch.cat([h_prefix, h_target], dim=1)
        for block in self.blocks:
            h = block(h, attn_mask=mask, rope_cos_sin=(cos, sin))
        return self.ln_f(h)[:, 1:, :]


class MinimalGenerator(_BaseToyGenerator):
    def __init__(self, vqvae_embed_dim: int, levels: list[int], is_idx: bool, sparsity: int, V: int):
        super().__init__(vqvae_embed_dim, levels, sparsity, V)
        self.is_idx = is_idx
        if is_idx:
            self.heads = nn.ModuleList([nn.Linear(N_EMBD, V) for _ in levels])
        else:
            self.support_heads = nn.ModuleList(
                [nn.ModuleList([nn.Linear(N_EMBD, V) for _ in range(sparsity)]) for _ in levels]
            )
            self.alpha_heads = nn.ModuleList([nn.Linear(N_EMBD, sparsity) for _ in levels])


class HybridGenerator(_BaseToyGenerator):
    def __init__(self, vqvae_embed_dim: int, levels: list[int], level_kinds: list[str], sparsity: int, V: int):
        super().__init__(vqvae_embed_dim, levels, sparsity, V)
        self.level_kinds = level_kinds
        self.heads = nn.ModuleList()
        self.support_heads = nn.ModuleList()
        self.alpha_heads = nn.ModuleList()
        for kind in level_kinds:
            if kind == "ema":
                self.heads.append(nn.Linear(N_EMBD, V))
                self.support_heads.append(None)
                self.alpha_heads.append(None)
            else:
                self.heads.append(None)
                self.support_heads.append(nn.ModuleList([nn.Linear(N_EMBD, V) for _ in range(sparsity)]))
                self.alpha_heads.append(nn.Linear(N_EMBD, sparsity))


def _sample_from_logits(logits: torch.Tensor, temperature: float, gen_rng: torch.Generator) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(-1)
    probs = F.softmax(logits / temperature, dim=-1)
    orig_shape = probs.shape[:-1]
    flat = probs.reshape(-1, probs.shape[-1])
    idx = torch.multinomial(flat, 1, generator=gen_rng).squeeze(-1)
    return idx.reshape(orig_shape)


def _text_metrics(
    text: str,
    token_ids: list[int],
    special_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Compute unigram token entropy, adjacent word-repeat %, and non-whitespace char-repeat %."""
    skip = {0, 1} if special_ids is None else special_ids
    clean_ids = [t for t in token_ids if t not in skip]
    if clean_ids:
        counts = Counter(clean_ids)
        n = len(clean_ids)
        entropy = -sum((c / n) * math.log(c / n) for c in counts.values())
    else:
        entropy = 0.0

    words = text.split()
    if len(words) >= 2:
        word_rep = sum(1 for a, b in zip(words, words[1:]) if a == b) / (len(words) - 1)
    else:
        word_rep = 0.0

    # Match RESULT2.md SS15 / diag_wmt14_charrepeat.py: non-whitespace adjacent char repeats.
    chars = [c for c in text if not c.isspace()]
    if len(chars) >= 2:
        char_rep = sum(1 for a, b in zip(chars, chars[1:]) if a == b) / (len(chars) - 1)
    else:
        char_rep = 0.0

    collapsed = (
        entropy < COLLAPSE_ENTROPY_MIN
        or word_rep > COLLAPSE_WORD_REP_MAX
        or char_rep > COLLAPSE_CHAR_REP_MAX
    )
    return {
        "entropy": round(entropy, 3),
        "word_repeat_pct": round(word_rep * 100.0, 1),
        "char_repeat_pct": round(char_rep * 100.0, 1),
        "status": "collapse" if collapsed else "healthy",
    }


def _sentence_bleu4(reference: str, hypothesis: str) -> float:
    """Smoothed sentence-level BLEU-4 (0..100) using Chen & Cherry (+1) smoothing."""
    ref_toks = reference.strip().split()
    hyp_toks = hypothesis.strip().split()
    if not ref_toks or not hyp_toks:
        return 0.0
    bp = 1.0 if len(hyp_toks) >= len(ref_toks) else math.exp(1.0 - len(ref_toks) / len(hyp_toks))
    log_p = 0.0
    for n in range(1, 5):
        ref_ng = Counter(tuple(ref_toks[i : i + n]) for i in range(max(0, len(ref_toks) - n + 1)))
        hyp_ng = Counter(tuple(hyp_toks[i : i + n]) for i in range(max(0, len(hyp_toks) - n + 1)))
        total = sum(hyp_ng.values())
        matches = sum(min(c, ref_ng[g]) for g, c in hyp_ng.items())
        if n == 1:
            p = matches / total if total > 0 else 0.0
            if p == 0.0:
                return 0.0
        else:
            p = (matches + 1.0) / (total + 1.0)
        log_p += 0.25 * math.log(p)
    return round(bp * math.exp(log_p) * 100.0, 2)


class SmallCodecLabRuntime:
    """Reusable CPU runtime for 12-level Stage 1 + Stage 2 codec experiments.

    Used identically by both the TinyStories toy lab (Tabs 1-3) and the WMT14
    native-vocab domain-transfer lab (Tab 7 Part B). Degrades gracefully
    (`available=False`) if checkpoints or tokenizer files are missing.
    """

    def __init__(
        self,
        tok_dir: Path,
        ckpt_dir: Path,
        specs: list[dict[str, Any]],
        presets: list[dict[str, Any]],
    ):
        self.tok_dir = tok_dir
        self.ckpt_dir = ckpt_dir
        self.specs = specs
        self.presets = presets
        self.available = False
        self.pre_tok: BPETokenizer | None = None
        self.special_ids: set[int] = {0, 1}
        self.models: dict[str, dict[str, Any]] = {}
        self.active_specs: list[dict[str, Any]] = []

        tok_cfg_path = tok_dir / "config.yaml"
        if tok_cfg_path.exists():
            try:
                cfg = OmegaConf.load(tok_cfg_path).tokenizer.pre_tokenizer
                cfg.vocab_file_path = str(tok_dir / cfg.vocab_file_path)
                cfg.merges_file_path = str(tok_dir / cfg.merges_file_path)
                self.pre_tok = BPETokenizer.from_config(cfg)
                self.special_ids = {
                    i for i in (self.pre_tok.eos_token_id, self.pre_tok.pad_token_id) if i is not None
                }
            except Exception:
                self.pre_tok = None

        if self.pre_tok is None:
            return

        for spec in specs:
            s1_path = ckpt_dir / spec["stage1_ckpt"]
            s2_path = ckpt_dir / spec["stage2_ckpt"]
            if not s1_path.exists() or not s2_path.exists():
                continue

            ckpt = torch.load(s1_path, map_location="cpu", weights_only=False)
            s1 = VQVAE(
                **ckpt["common"],
                vqvae_vocab_size=ckpt["vqvae_vocab_size"],
                vector_quantizer_config=OmegaConf.create(ckpt["vq_cfg"]),
            )
            missing, unexpected = s1.load_state_dict(ckpt["state_dict"], strict=False)
            bad = [k for k in missing + unexpected if not k.endswith("ema_usage")]
            if bad:
                continue
            s1.eval()
            for p in s1.parameters():
                p.requires_grad_(False)

            levels = list(s1.vq.levels)
            if spec["kind"] == "hybrid":
                s2 = HybridGenerator(s1.embed_dim, levels, list(s1.vq.kinds), sparsity=1, V=CODEBOOK_V)
            else:
                s2 = MinimalGenerator(s1.embed_dim, levels, is_idx=(spec["kind"] == "rvq"), sparsity=1, V=CODEBOOK_V)
            s2_state = torch.load(s2_path, map_location="cpu", weights_only=True)
            s2.load_state_dict(s2_state)
            s2.eval()
            for p in s2.parameters():
                p.requires_grad_(False)

            self.models[spec["id"]] = {
                "spec": spec,
                "s1": s1,
                "s2": s2,
                "levels": levels,
            }
            self.active_specs.append(spec)

        self.available = len(self.active_specs) > 0

    def _encode_text(self, text: str) -> tuple[torch.Tensor, int]:
        assert self.pre_tok is not None
        raw_ids = self.pre_tok.encode(text)[:CONTEXT_LEN]
        real_len = len(raw_ids)
        padded = raw_ids + [self.pre_tok.pad_token_id] * (CONTEXT_LEN - real_len)
        return torch.tensor([padded], dtype=torch.long), real_len

    def _token_pieces(self, ids: list[int]) -> list[str]:
        assert self.pre_tok is not None
        return [self.pre_tok.decode([t], skip_special_tokens=False) for t in ids]

    @torch.no_grad()
    def _quantize_single_level(
        self,
        model_entry: dict[str, Any],
        z_rest: torch.Tensor,
        z_hat_prev: torch.Tensor,
        i: int,
    ) -> tuple[torch.Tensor, list[int], str]:
        s1 = model_entry["s1"]
        vq = s1.vq
        kind = model_entry["spec"]["kind"]
        levels = model_entry["levels"]
        level = levels[i]
        L = levels[-1]
        num_levels = len(levels)

        if kind == "rvq":
            flat_in = vq._down_for_quant(z_rest, i, level) if i != num_levels - 1 else z_rest
            cond = vq._align_cond(z_hat_prev, i, level)
            flat_in = vq._itad_forward(flat_in, cond, i)
            emb_i = vq.embeddings[i]
            idx = torch.argmin(vq._distances(flat_in.reshape(-1, s1.embed_dim), emb_i.weight, i), dim=1).view(1, level)
            q_blc = vq._itad_inverse(emb_i(idx), cond, i)
            quantized = vq._up_to_full(q_blc, i, L) if i != num_levels - 1 else q_blc
            quantized = vq._apply_quant_resi(quantized, i)
            return quantized, idx[0].tolist(), "ema"
        if kind == "omp":
            flat_in = vq._downsample(z_rest, level) if i != num_levels - 1 else z_rest
            u_hat, support, _ = vq.quantizers[i](flat_in)
            quantized = vq._upsample(u_hat, L) if i != num_levels - 1 else u_hat
            quantized = vq._apply_quant_resi(quantized, i)
            return quantized, support[0, :, 0].tolist(), "omp"

        flat_in = vq._downsample(z_rest, level) if i != num_levels - 1 else z_rest
        unit = vq.units[i]
        if vq.kinds[i] == "ema":
            q_blc, idx = unit(flat_in, training=False)
            codes = idx[0].tolist()
            lvl_kind = "ema"
        else:
            q_blc, support, _ = unit(flat_in)
            codes = support[0, :, 0].tolist()
            lvl_kind = "omp-signed" if unit.signed else "omp"
        quantized = vq._upsample(q_blc, L) if i != num_levels - 1 else q_blc
        quantized = vq._apply_quant_resi(quantized, i)
        return quantized, codes, lvl_kind

    @torch.no_grad()
    def _encode_level_by_level(self, model_entry: dict[str, Any], z: torch.Tensor):
        z_rest = z.float().clone()
        z_hat = torch.zeros_like(z_rest)
        codes_per_level: list[list[int]] = []
        z_hats: list[torch.Tensor] = []
        z_rests: list[torch.Tensor] = []
        level_kinds: list[str] = []

        for i in range(len(model_entry["levels"])):
            z_rests.append(z_rest.clone())
            quantized, codes, lvl_kind = self._quantize_single_level(model_entry, z_rest, z_hat, i)
            codes_per_level.append(codes)
            level_kinds.append(lvl_kind)
            z_hat = z_hat + quantized
            z_rest = z_rest - quantized
            z_hats.append(z_hat.clone())

        return codes_per_level, z_hats, z_rests, level_kinds

    @torch.no_grad()
    def reconstruct(self, text: str) -> dict[str, Any]:
        if not self.available or self.pre_tok is None:
            raise RuntimeError(f"Checkpoints are not loaded from {self.ckpt_dir}.")
        t0 = time.perf_counter()
        x, real_len = self._encode_text(text)
        target_ids = x[0, :real_len].tolist()
        target_pieces = self._token_pieces(target_ids)

        variants_out = []
        for spec in self.active_specs:
            entry = self.models[spec["id"]]
            s1 = entry["s1"]
            z = s1.encode_z(x)
            sig_power = float(z.pow(2).mean().item()) + 1e-12
            _, z_hats, _, level_kinds = self._encode_level_by_level(entry, z)

            trajectory = []
            for lvl_idx, zh in enumerate(z_hats):
                pred_ids = s1.decoder(zh).argmax(-1)[0, :real_len].tolist()
                matches = [a == b for a, b in zip(target_ids, pred_ids)]
                acc = sum(matches) / max(real_len, 1) if real_len > 0 else 0.0
                rel_mse = float((zh - z).pow(2).mean().item() / sig_power)
                trajectory.append({
                    "level": lvl_idx,
                    "size": entry["levels"][lvl_idx],
                    "kind": level_kinds[lvl_idx],
                    "acc": round(acc * 100.0, 2),
                    "rel_mse": round(rel_mse, 4),
                    "text": self.pre_tok.decode(pred_ids, skip_special_tokens=True),
                    "pieces": self._token_pieces(pred_ids),
                    "matches": matches,
                })

            final = trajectory[-1]
            variants_out.append({
                "id": spec["id"],
                "label": spec["label"],
                "short": spec["short"],
                "color": spec["color"],
                "levels": entry["levels"],
                "final_acc": final["acc"],
                "final_rel_mse": final["rel_mse"],
                "trajectory": trajectory,
            })

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "n_tokens": real_len,
            "target_text": self.pre_tok.decode(target_ids, skip_special_tokens=True),
            "target_pieces": target_pieces,
            "variants": variants_out,
        }

    @torch.no_grad()
    def perturb(self, text: str, eps: float, seed: int, mode: str) -> dict[str, Any]:
        if not self.available or self.pre_tok is None:
            raise RuntimeError(f"Checkpoints are not loaded from {self.ckpt_dir}.")
        t0 = time.perf_counter()
        x, real_len = self._encode_text(text)
        target_ids = x[0, :real_len].tolist()
        eps = float(max(0.0, min(eps, 0.5)))
        mode = "isolated" if mode == "isolated" else "cascaded"

        variants_out = []
        for spec in self.active_specs:
            entry = self.models[spec["id"]]
            s1 = entry["s1"]
            levels = entry["levels"]
            z = s1.encode_z(x)
            z_std = float(z.std().item())

            clean_codes, clean_zhats, clean_zrests, level_kinds = self._encode_level_by_level(entry, z)

            rng = torch.Generator().manual_seed(int(seed))
            noise = torch.randn(z.shape, generator=rng, dtype=z.dtype) * (eps * z_std)

            if mode == "cascaded":
                noisy_codes, noisy_zhats, _, _ = self._encode_level_by_level(entry, z + noise)
                final_noisy_zhat = noisy_zhats[-1]
            else:
                # Perturb each level's clean residual independently and accumulate the
                # resulting isolated quantized contributions into final_noisy_zhat.
                noisy_codes = []
                final_noisy_zhat = torch.zeros_like(clean_zhats[-1])
                for i in range(len(levels)):
                    zr = clean_zrests[i]
                    zr_std = float(zr.std().item())
                    n_i = torch.randn(zr.shape, generator=rng, dtype=zr.dtype) * (eps * zr_std)
                    z_hat_prev = clean_zhats[i - 1] if i > 0 else torch.zeros_like(zr)
                    quant_noisy, codes_noisy, _ = self._quantize_single_level(entry, zr + n_i, z_hat_prev, i)
                    noisy_codes.append(codes_noisy)
                    final_noisy_zhat = final_noisy_zhat + quant_noisy

            per_level_flips = []
            flip_rates = []
            for c_clean, c_noisy in zip(clean_codes, noisy_codes):
                flips = [1 if a != b else 0 for a, b in zip(c_clean, c_noisy)]
                per_level_flips.append(flips)
                flip_rates.append(round(sum(flips) / max(len(flips), 1) * 100.0, 1))

            clean_pred = s1.decoder(clean_zhats[-1]).argmax(-1)[0, :real_len].tolist()
            noisy_pred = s1.decoder(final_noisy_zhat).argmax(-1)[0, :real_len].tolist()
            clean_acc = sum(a == b for a, b in zip(target_ids, clean_pred)) / max(real_len, 1) if real_len > 0 else 0.0
            noisy_acc = sum(a == b for a, b in zip(target_ids, noisy_pred)) / max(real_len, 1) if real_len > 0 else 0.0

            variants_out.append({
                "id": spec["id"],
                "label": spec["label"],
                "short": spec["short"],
                "color": spec["color"],
                "levels": levels,
                "level_kinds": level_kinds,
                "mean_flip_pct": round(sum(flip_rates) / len(flip_rates), 1),
                "flip_rates": flip_rates,
                "flip_grid": per_level_flips,
                "clean_acc": round(clean_acc * 100.0, 1),
                "noisy_acc": round(noisy_acc * 100.0, 1),
                "noisy_text": self.pre_tok.decode(noisy_pred, skip_special_tokens=True),
            })

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "eps": eps,
            "mode": mode,
            "variants": variants_out,
        }

    @torch.no_grad()
    def generate(self, seed: int, temperature: float) -> dict[str, Any]:
        if not self.available or self.pre_tok is None:
            raise RuntimeError(f"Checkpoints are not loaded from {self.ckpt_dir}.")
        t0 = time.perf_counter()
        temperature = float(max(0.0, min(temperature, 2.0)))

        variants_out = []
        for spec in self.active_specs:
            entry = self.models[spec["id"]]
            s1 = entry["s1"]
            s2 = entry["s2"]
            vq = s1.vq
            kind = spec["kind"]
            levels = entry["levels"]
            L = levels[-1]

            gen_rng = torch.Generator().manual_seed(int(seed))
            prefix_id = torch.full((1, 1), self.pre_tok.pad_token_id, dtype=torch.long)
            prefix = s1.encoder.wte(prefix_id).detach()
            z_hat = torch.zeros(1, L, s1.embed_dim)
            x_so_far = s2.l0_query.clone()

            level_texts = []
            level_kinds = []
            final_ids: list[int] = []
            for level_idx, level in enumerate(levels):
                h = s2.forward_partial(x_so_far, prefix)
                h_level = h[:, -level:, :]

                if kind == "rvq":
                    idx_level = _sample_from_logits(s2.heads[level_idx](h_level), temperature, gen_rng)
                    z_q_level = vq.embeddings[level_idx](idx_level)
                    cond = vq._align_cond(z_hat, level_idx, level)
                    z_q_level = vq._itad_inverse(z_q_level, cond, level_idx)
                    quantized = vq._up_to_full(z_q_level, level_idx, L) if level_idx != len(levels) - 1 else z_q_level
                    quantized = vq._apply_quant_resi(quantized, level_idx)
                    level_kinds.append("ema")
                elif kind == "omp":
                    D = F.normalize(vq.quantizers[level_idx].dictionary, p=2, dim=-1)
                    alpha_pred = s2.alpha_heads[level_idx](h_level)
                    support_logits = torch.stack(
                        [head(h_level) for head in s2.support_heads[level_idx]], dim=2
                    )
                    support_pred = _sample_from_logits(support_logits, temperature, gen_rng)
                    u_hat = (alpha_pred.unsqueeze(-1) * D[support_pred]).sum(dim=2)
                    quantized = vq._upsample(u_hat, L) if level_idx != len(levels) - 1 else u_hat
                    quantized = vq._apply_quant_resi(quantized, level_idx)
                    level_kinds.append("omp")
                else:
                    unit = vq.units[level_idx]
                    if vq.kinds[level_idx] == "ema":
                        idx_level = _sample_from_logits(s2.heads[level_idx](h_level), temperature, gen_rng)
                        z_q_level = unit.embedding(idx_level)
                        level_kinds.append("ema")
                    else:
                        D = F.normalize(unit.dictionary, p=2, dim=-1)
                        alpha_pred = s2.alpha_heads[level_idx](h_level)
                        support_logits = torch.stack(
                            [head(h_level) for head in s2.support_heads[level_idx]], dim=2
                        )
                        support_pred = _sample_from_logits(support_logits, temperature, gen_rng)
                        z_q_level = (alpha_pred.unsqueeze(-1) * D[support_pred]).sum(dim=2)
                        level_kinds.append("omp-signed" if unit.signed else "omp")
                    quantized = vq._upsample(z_q_level, L) if level_idx != len(levels) - 1 else z_q_level
                    quantized = vq._apply_quant_resi(quantized, level_idx)

                z_hat = z_hat + quantized
                if level_idx + 1 < len(levels):
                    nxt = vq._downsample(z_hat, levels[level_idx + 1])
                    x_so_far = torch.cat([x_so_far, nxt], dim=1)

                tok_ids = s1.decoder(z_hat).argmax(-1)[0].tolist()
                level_texts.append(self.pre_tok.decode(tok_ids, skip_special_tokens=True))
                final_ids = tok_ids

            final_text = level_texts[-1]
            variants_out.append({
                "id": spec["id"],
                "label": spec["label"],
                "short": spec["short"],
                "color": spec["color"],
                "levels": levels,
                "level_kinds": level_kinds,
                "level_texts": level_texts,
                "text": final_text,
                "metrics": _text_metrics(final_text, final_ids, special_ids=self.special_ids),
            })

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "seed": int(seed),
            "temperature": temperature,
            "variants": variants_out,
        }


class DemoRuntime(SmallCodecLabRuntime):
    """TinyStories 4-model toy lab (Tabs 1-4)."""

    def __init__(self, ckpt_dir: Path):
        presets = self._load_presets(ckpt_dir)
        super().__init__(ROOT / "artifacts" / "tinystories", ckpt_dir, VARIANT_SPECS, presets)
        self.flip_data = self._load_flip_json(ckpt_dir)

    @staticmethod
    def _load_presets(ckpt_dir: Path) -> list[dict[str, str]]:
        presets: list[dict[str, str]] = []
        val_path = ckpt_dir / "ts_val_0.json"
        if val_path.exists():
            try:
                rows = json.loads(val_path.read_text()).get("rows", [])
                for i in [0, 3, 7, 12, 19, 25]:
                    if i < len(rows):
                        txt = rows[i]["row"]["text"].strip().replace("\n", " ")
                        presets.append({"title": f"TinyStories Val #{i}", "text": txt[:520]})
            except Exception:
                pass
        if not presets:
            presets.append({
                "title": "Sample Story",
                "text": (
                    "Once upon a time, there was a little girl named Lily who loved to play "
                    "in the garden. One sunny morning she found a tiny blue bird sitting on "
                    "the wooden fence."
                ),
            })
        return presets

    @staticmethod
    def _load_flip_json(ckpt_dir: Path) -> dict[str, Any] | None:
        p = ckpt_dir / "diag_flip_hybrid_signed_results.json"
        if p.exists():
            try:
                return json.loads(p.read_text())
            except Exception:
                return None
        return None

    def metadata(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "variants": self.active_specs,
            "presets": self.presets,
            "results": RESULT_POINTS,
            "seed_replication": SEED_REPLICATION,
            "wmt14_results": WMT14_FULL_TABLE,
            "flip_data": self.flip_data,
        }


class XSumRuntime:
    """Thread-safe runtime for Large XSum conditional summarization (Tab 5).

    Loads both standard XSum checkpoints (`artifacts/xsum_exp/`) and Track A
    multi-atom s=2 coupled checkpoints (`artifacts/track_a_omp_s2/`).
    """

    def __init__(
        self,
        xsum_dir: Path,
        track_a_dir: Path | None = None,
        showcase_12l_dir: Path | None = None,
        official_dir: Path | None = None,
    ):
        self.xsum_dir = xsum_dir
        self.track_a_dir = track_a_dir if track_a_dir is not None else (xsum_dir.parent / "track_a_omp_s2")
        self.showcase_12l_dir = showcase_12l_dir if showcase_12l_dir is not None else (xsum_dir.parent / "showcase_12l")
        self.showcase_12l_v2_goldilocks_dir = xsum_dir.parent / "showcase_12l_v2_goldilocks"
        self.official_dir = official_dir if official_dir is not None else (xsum_dir.parent / "xsum")
        self.available = False
        self.device_name = "cpu"
        self.variants: dict[str, dict[str, Any]] = {}
        self.presets: list[dict[str, Any]] = []
        self.benchmarks: dict[str, Any] = {}
        self.active_specs: list[dict[str, Any]] = []
        self.scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True) if _XSUM_DEPS_OK else None

        self.official_available = (
            _WMT14_OFFICIAL_DEPS_OK
            and (self.official_dir / "generator.pt").exists()
            and (self.official_dir / "tokenizer.pt").exists()
            and (ROOT / "config" / "eval" / "xsum.yaml").exists()
        )
        self.official_loaded = False
        self.official_device_name = str(_pick_demo_device())
        self._official_cfg: Any = None
        self._official_codec: Any = None
        self._official_model: Any = None
        self._official_pre: Any = None
        self._official_device: Any = None
        self._official_picker: Any = None
        self._official_omp_cache: dict[tuple[int, int], Any] = {}

        samples_path = xsum_dir / "test_samples_500.json"
        if samples_path.exists():
            raw = json.loads(samples_path.read_text())
            for i, row in enumerate(raw[:24]):
                summ = row["summary"].strip()
                title = f"BBC Test #{i}: {summ[:68]}{'...' if len(summ) > 68 else ''}"
                self.presets.append({
                    "idx": i,
                    "id": row.get("id", str(i)),
                    "title": title,
                    "document": row["document"].strip(),
                    "summary": summ,
                })

        if not _XSUM_DEPS_OK:
            return

        def _resolve_dir(src: str) -> Path:
            if src == "track_a":
                return self.track_a_dir
            if src == "showcase_12l":
                return self.showcase_12l_dir
            if src == "showcase_12l_v2_goldilocks":
                return self.showcase_12l_v2_goldilocks_dir
            return self.xsum_dir

        def _s1_dir_for(spec: dict[str, Any]) -> Path:
            return _resolve_dir(str(spec.get("s1_source", spec.get("source", "xsum"))))

        def _s2_dir_for(spec: dict[str, Any]) -> Path:
            return _resolve_dir(str(spec.get("s2_source", spec.get("source", "xsum"))))

        available_specs = [
            spec for spec in XSUM_VARIANT_SPECS
            if (not spec.get("is_v2", False) or _XSUM_V2_DEPS_OK)
            and (_s1_dir_for(spec) / spec["s1_file"]).exists()
            and (_s2_dir_for(spec) / spec["s2_file"]).exists()
        ]
        if not available_specs:
            return
        self.active_specs = available_specs

        self.device = pick_xsum_device()
        self.device_name = str(self.device)
        self.tok = get_xsum_tokenizer()
        self.gpt2 = GPT2Model.from_pretrained("gpt2", local_files_only=True).to(self.device).eval()
        for p in self.gpt2.parameters():
            p.requires_grad_(False)

        s1_cache: dict[str, Any] = {}
        for spec in self.active_specs:
            vid = spec["id"]
            s1_dir = _s1_dir_for(spec)
            s2_dir = _s2_dir_for(spec)
            s1_key = str(s1_dir / spec["s1_file"])
            is_v2 = bool(spec.get("is_v2", False))
            if s1_key not in s1_cache:
                if is_v2:
                    ck1 = torch.load(s1_key, map_location="cpu", weights_only=False)
                    s1_m, _, _, _ = build_xsum_v2_s1(
                        str(ck1.get("variant", "k6_s2_v1k")),
                        coherence_thresh=float(ck1.get("coherence_thresh", 0.60)),
                    )
                    s1_m.load_state_dict(ck1["state_dict"])
                    s1_m = s1_m.to(self.device).eval()
                    for p in s1_m.parameters():
                        p.requires_grad_(False)
                    s1_cache[s1_key] = s1_m
                else:
                    s1_cache[s1_key], _ = load_xsum_s1(s1_key, self.device)
            s1 = s1_cache[s1_key]
            s2_ckpt = torch.load(s2_dir / spec["s2_file"], map_location="cpu", weights_only=False)
            is_track_a = bool(spec.get("is_track_a", spec.get("source") == "track_a"))
            if is_v2:
                gen = XSumV2Generator(
                    vqvae_embed_dim=s1.embed_dim,
                    levels=s2_ckpt["levels"],
                    level_kinds=s2_ckpt["level_kinds"],
                    codebook_vs=s2_ckpt["codebook_vs"],
                    sparsity=int(s2_ckpt.get("sparsity", 2)),
                    head_mode=str(s2_ckpt.get("head_mode", "shared_coupled")),
                    prefix_len=int(s2_ckpt.get("prefix_len", XSUM_PREFIX_LEN)),
                    n_embd=int(s2_ckpt.get("n_embd", 768)),
                    n_layer=int(s2_ckpt.get("n_layer", 12)),
                    n_head=int(s2_ckpt.get("n_head", 12)),
                    dropout=0.0,
                )
            elif is_track_a:
                gen = MultiAtomXSumGenerator(
                    vqvae_embed_dim=s1.embed_dim,
                    levels=s2_ckpt["levels"],
                    level_kinds=s2_ckpt["level_kinds"],
                    codebook_v=s2_ckpt.get("codebook_v", XSUM_CODEBOOK_V),
                    sparsity=int(s2_ckpt.get("sparsity", 2)),
                    head_mode=str(s2_ckpt.get("head_mode", "coupled")),
                    prefix_len=int(s2_ckpt.get("prefix_len", XSUM_PREFIX_LEN)),
                    n_embd=int(s2_ckpt.get("n_embd", XSUM_S2_N_EMBD)),
                    n_layer=int(s2_ckpt.get("n_layer", XSUM_S2_N_LAYER)),
                    n_head=int(s2_ckpt.get("n_head", XSUM_S2_N_HEAD)),
                    dropout=0.0,
                )
            else:
                gen = XSumNextConceptGenerator(
                    vqvae_embed_dim=int(s2_ckpt.get("vqvae_embed_dim", s1.embed_dim)),
                    levels=s2_ckpt["levels"],
                    level_kinds=s2_ckpt["level_kinds"],
                    codebook_v=s2_ckpt["codebook_v"],
                    prefix_len=int(s2_ckpt.get("prefix_len", XSUM_PREFIX_LEN)),
                    n_embd=int(s2_ckpt.get("n_embd", XSUM_S2_N_EMBD)),
                    n_layer=int(s2_ckpt.get("n_layer", XSUM_S2_N_LAYER)),
                    n_head=int(s2_ckpt.get("n_head", XSUM_S2_N_HEAD)),
                    dropout=0.0,
                )
            gen.load_state_dict(s2_ckpt["state_dict"])
            gen.to(self.device).eval()
            for p in gen.parameters():
                p.requires_grad_(False)
            self.variants[vid] = {
                "spec": spec,
                "is_track_a": is_track_a,
                "is_v2": is_v2,
                "s1": s1,
                "s2": gen,
                "levels": list(s2_ckpt["levels"]),
                "level_kinds": list(s2_ckpt["level_kinds"]),
                "sparsity": int(s2_ckpt.get("sparsity", 1)),
                "coherence_thresh": float(s2_ckpt.get("coherence_thresh", 0.60 if is_v2 else 1.0)),
                "clamp_nonneg": bool(s2_ckpt.get("clamp_nonneg", is_v2)),
                "dicts_norm": get_track_a_dicts(s1.vq) if is_track_a else None,
            }

            s1_m_path = s1_dir / spec["s1_metrics_file"]
            s2_r_path = s2_dir / spec["s2_results_file"]
            s1_raw = json.loads(s1_m_path.read_text()) if s1_m_path.exists() else {}
            s1_m = s1_raw.get("final", s1_raw.get("final_val", {}))
            s2_r = json.loads(s2_r_path.read_text()) if s2_r_path.exists() else {}
            self.benchmarks[vid] = {
                "stage1": s1_m,
                "greedy": s2_r.get("final_greedy", {}),
                "sampled": s2_r.get("final_sampled", {}),
            }

        self.available = True

    def metadata(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "official_available": self.official_available,
            "official_loaded": self.official_loaded,
            "official_device": self.official_device_name,
            "device": self.device_name,
            "levels": list(XSUM_LEVELS) if _XSUM_DEPS_OK else [],
            "variants": self.active_specs if self.active_specs else XSUM_VARIANT_SPECS,
            "benchmarks": self.benchmarks,
            "phase3_table": PHASE3_XSUM_SUMMARY_TABLE,
            "pareto_points": PARETO_FRONTIER_POINTS,
            "presets": self.presets,
        }

    @staticmethod
    def _sync_device(dev: torch.device) -> None:
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    def _ensure_official_loaded(self) -> float:
        if self.official_loaded:
            return 0.0
        if not self.official_available:
            raise RuntimeError("Official Stanford XSum checkpoints are not available in artifacts/xsum/.")
        t0 = time.perf_counter()
        cfg = OmegaConf.load(ROOT / "config" / "eval" / "xsum.yaml")
        cfg.tokenizer.vqvae.checkpoint_path = str(self.official_dir / "tokenizer.pt")
        dev = _pick_demo_device()
        tok = VQVAETokenizer.from_config(cfg.tokenizer)
        codec = tok.vqvae.to(dev).eval()
        for p in codec.parameters():
            p.requires_grad_(False)
        model = NextConceptTransformer(vqvae_local=codec, config=cfg.model).to(dev).eval()
        ckpt = torch.load(self.official_dir / "generator.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"], strict=True)
        for p in model.parameters():
            p.requires_grad_(False)

        gen_cfg = cfg.generation
        allowance = ckpt.get("inference", {}).get("token_unigram")
        allowance = allowance.double() if allowance is not None else None
        freq = float(gen_cfg.get("frequency_penalty", 2.0))
        deficit = float(gen_cfg.get("frequency_deficit", 1.0))
        adj_raw = gen_cfg.get("adjacency_penalty", "5,4,0.5")
        adj = [float(v) for v in str(adj_raw).split(",")] if adj_raw else None

        self._official_cfg = cfg
        self._official_codec = codec
        self._official_model = model
        self._official_pre = tok.pre_tokenizer
        self._official_device = dev
        self._official_picker = make_token_picker(freq, deficit, adj, allowance)
        self.official_device_name = str(dev)
        self.official_loaded = True
        return round((time.perf_counter() - t0) * 1000.0, 1)

    @torch.no_grad()
    def _run_official_omp_probe(self, target_text: str) -> dict[str, Any]:
        """Compare frozen 1-NN vs. drop-in 4-Atom Cholesky-OMP on Stanford's official 60.6M XSum VQ-VAE."""
        codec = self._official_codec
        vq = codec.vq
        pre = self._official_pre
        dev = self._official_device
        eos_id = pre.eos_token_id
        pad_id = pre.pad_token_id
        ctx_len = int(self._official_cfg.tokenizer.vqvae.context_length)
        levels = [int(lv) for lv in vq.levels]
        num_levels = len(levels)
        L = levels[-1]

        raw_ids = pre.encode(target_text.strip())[:ctx_len]
        real_len = len(raw_ids)
        if real_len == 0:
            return {"levels": [], "mean_rel_mse_1nn": 0.0, "mean_rel_mse_s4": 0.0, "mse_drop_pct": 0.0}
        padded = raw_ids + [pad_id] * (ctx_len - real_len)
        x_tok = torch.tensor([padded], dtype=torch.long, device=dev)
        z = codec.encode_z(x_tok).float()

        for i in range(num_levels):
            emb_w = vq.embeddings[i].weight.float()
            V_i, C = emb_w.shape
            if (i, 4) not in self._official_omp_cache:
                D_norm = F.normalize(emb_w, p=2, dim=-1)
                omp = BatchedCholeskyOMP(num_atoms=V_i, dim=C, sparsity=4, eps=1e-4, signed=False).to(dev)
                omp.dictionary.data.copy_(D_norm)
                omp.eval()
                self._official_omp_cache[(i, 4)] = omp

        def _dec(ids_list: list[int]) -> str:
            return pre.decode([t for t in ids_list if t not in (eos_id, pad_id)], skip_special_tokens=True)

        z_rest = z.clone()
        z_hat_1nn = torch.zeros_like(z)
        z_rest_s4 = z.clone()
        z_hat_s4 = torch.zeros_like(z)
        per_level = []
        cum_ms_1nn = 0.0
        cum_ms_s4 = 0.0
        cum_positions = 0

        for i, level in enumerate(levels):
            emb_w = vq.embeddings[i].weight.float()
            _, C = emb_w.shape
            cum_positions += level

            self._sync_device(dev)
            t_nn = time.perf_counter()
            flat_in = vq._down_for_quant(z_rest, i, level) if i != num_levels - 1 else z_rest
            cond = vq._align_cond(z_hat_1nn, i, level)
            flat_in_itad = vq._itad_forward(flat_in, cond, i)
            u_flat = flat_in_itad.reshape(-1, C)
            dists = vq._distances(u_flat, emb_w, i)
            idx_1nn = torch.argmin(dists, dim=1)
            q_1nn = emb_w[idx_1nn]
            q_blc = vq._itad_inverse(q_1nn.view(1, level, C), cond, i)
            quant_1nn = vq._up_to_full(q_blc, i, L) if i != num_levels - 1 else q_blc
            quant_1nn = vq._apply_quant_resi(quant_1nn, i)
            z_hat_1nn = z_hat_1nn + quant_1nn
            z_rest = z_rest - quant_1nn
            self._sync_device(dev)
            ms_1nn = (time.perf_counter() - t_nn) * 1000.0
            cum_ms_1nn += ms_1nn

            self._sync_device(dev)
            t_s4 = time.perf_counter()
            flat_s4 = vq._down_for_quant(z_rest_s4, i, level) if i != num_levels - 1 else z_rest_s4
            cond_s4 = vq._align_cond(z_hat_s4, i, level)
            flat_s4_itad = vq._itad_forward(flat_s4, cond_s4, i)
            u_hat_s4_casc, _, _ = self._official_omp_cache[(i, 4)](flat_s4_itad)
            q_s4_blc = vq._itad_inverse(u_hat_s4_casc, cond_s4, i)
            quant_s4 = vq._up_to_full(q_s4_blc, i, L) if i != num_levels - 1 else q_s4_blc
            quant_s4 = vq._apply_quant_resi(quant_s4, i)
            z_hat_s4 = z_hat_s4 + quant_s4
            z_rest_s4 = z_rest_s4 - quant_s4
            self._sync_device(dev)
            ms_s4 = (time.perf_counter() - t_s4) * 1000.0
            cum_ms_s4 += ms_s4

            u_norm_sq = (u_flat ** 2).mean().clamp(min=1e-12)
            rel_1nn = float(((u_flat - q_1nn) ** 2).mean() / u_norm_sq)
            u_hat_s4_shared, _, _ = self._official_omp_cache[(i, 4)](flat_in_itad)
            rel_s4 = float(((u_flat - u_hat_s4_shared.reshape(-1, C)) ** 2).mean() / u_norm_sq)

            pred_1nn_lvl = codec.decoder(z_hat_1nn).argmax(-1)[0, :real_len].tolist()
            pred_s4_lvl = codec.decoder(z_hat_s4).argmax(-1)[0, :real_len].tolist()
            acc_1nn_lvl = sum(a == b for a, b in zip(raw_ids, pred_1nn_lvl)) / max(real_len, 1)
            acc_s4_lvl = sum(a == b for a, b in zip(raw_ids, pred_s4_lvl)) / max(real_len, 1)

            per_level.append({
                "level_idx": i,
                "level_len": int(level),
                "cum_positions": int(cum_positions),
                "rel_mse_1nn": round(rel_1nn, 4),
                "rel_mse_s4": round(rel_s4, 4),
                "drop_s4_pct": round((1.0 - rel_s4 / max(rel_1nn, 1e-8)) * 100.0, 1),
                "acc_1nn_pct": round(acc_1nn_lvl * 100.0, 1),
                "acc_s4_pct": round(acc_s4_lvl * 100.0, 1),
                "ms_1nn": round(ms_1nn, 2),
                "ms_s4": round(ms_s4, 2),
                "cum_ms_1nn": round(cum_ms_1nn, 1),
                "cum_ms_s4": round(cum_ms_s4, 1),
                "text_1nn": _dec(pred_1nn_lvl),
                "text_s4": _dec(pred_s4_lvl),
            })

        mean_1nn = sum(r["rel_mse_1nn"] for r in per_level) / len(per_level)
        mean_s4 = sum(r["rel_mse_s4"] for r in per_level) / len(per_level)
        idx_100_1nn = next((i for i, r in enumerate(per_level) if r["acc_1nn_pct"] >= 99.9), num_levels - 1)
        idx_100_s4 = next((i for i, r in enumerate(per_level) if r["acc_s4_pct"] >= 99.9), num_levels - 1)
        return {
            "target_text": _dec(raw_ids),
            "n_tokens": real_len,
            "levels": per_level,
            "mean_rel_mse_1nn": round(mean_1nn, 4),
            "mean_rel_mse_s4": round(mean_s4, 4),
            "mse_drop_pct": round((1.0 - mean_s4 / max(mean_1nn, 1e-8)) * 100.0, 1),
            "acc_1nn_pct": per_level[-1]["acc_1nn_pct"],
            "acc_s4_pct": per_level[-1]["acc_s4_pct"],
            "text_1nn": per_level[-1]["text_1nn"],
            "text_s4": per_level[-1]["text_s4"],
            "first_100_1nn": idx_100_1nn,
            "first_100_s4": idx_100_s4,
            "elapsed_1nn_ms": per_level[idx_100_1nn]["cum_ms_1nn"],
            "elapsed_s4_ms": per_level[idx_100_s4]["cum_ms_s4"],
            "total_1nn_ms": per_level[-1]["cum_ms_1nn"],
            "total_s4_ms": per_level[-1]["cum_ms_s4"],
            "positions_1nn": per_level[idx_100_1nn]["cum_positions"],
            "positions_s4": per_level[idx_100_s4]["cum_positions"],
            "total_positions": int(cum_positions),
        }

    @torch.inference_mode()
    def summarize_official(
        self,
        article: str,
        reference: str = "",
        temperature: float = 1.0,
        soft_decisions: bool = True,
        seed: int = 42,
        run_omp_probe: bool = True,
    ) -> dict[str, Any]:
        if not article.strip():
            raise ValueError("Article text must not be empty.")
        with _MPS_LOCK:
            first_load_ms = self._ensure_official_loaded()
            pre = self._official_pre
            codec = self._official_codec
            model = self._official_model
            dev = self._official_device
            self._sync_device(dev)
            t0 = time.perf_counter()

            pad_id = pre.pad_token_id
            eos_id = pre.eos_token_id
            prefix_len = int(self._official_cfg.model.prefix_len)
            levels = [int(lv) for lv in codec.vq.levels]

            src_ids = pre.encode(article.strip())[:prefix_len]
            n_doc_tokens = len(src_ids)
            if n_doc_tokens == 0:
                raise ValueError("Article encoded to zero tokens.")
            padded = src_ids + [pad_id] * (prefix_len - n_doc_tokens)
            prefix = torch.tensor([padded], dtype=torch.long, device=dev)

            torch.manual_seed(int(seed))
            temperature = float(max(0.0, min(temperature, 1.5)))
            soft = bool(soft_decisions)
            _, latents = model.generate(
                None,
                prefix,
                temperature=temperature,
                top_k=1,
                top_p=0.0,
                cfg_scale=0.0,
                cfg_null_eos=eos_id,
                soft_decisions=soft,
                soft_temperature=max(0.05, temperature) if soft else 1.0,
                use_kv_cache=True,
                return_latent=True,
                return_trajectory=True,
            )

            level_texts: list[str] = []
            for lvl_i in range(len(levels)):
                logits = codec.decoder(latents[:, lvl_i])
                if lvl_i == len(levels) - 1 and self._official_picker is not None:
                    out_ids = self._official_picker(logits.cpu())[0].tolist()
                else:
                    out_ids = logits.argmax(-1)[0].tolist()
                if eos_id in out_ids:
                    out_ids = out_ids[: out_ids.index(eos_id)]
                txt = pre.decode([t for t in out_ids if t not in (eos_id, pad_id)], skip_special_tokens=True)
                level_texts.append(txt)

            final_text = level_texts[-1]
            ref_clean = reference.strip()
            rouge = None
            level_rouges: list[float | None] = [None] * len(level_texts)
            if ref_clean and self.scorer is not None:
                sc_final = self.scorer.score(ref_clean, final_text)
                rouge = {
                    "rouge1": round(sc_final["rouge1"].fmeasure * 100.0, 2),
                    "rouge2": round(sc_final["rouge2"].fmeasure * 100.0, 2),
                    "rougeL": round(sc_final["rougeL"].fmeasure * 100.0, 2),
                }
                level_rouges = [
                    round(self.scorer.score(ref_clean, lt)["rouge1"].fmeasure * 100.0, 1)
                    for lt in level_texts
                ]

            self._sync_device(dev)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            probe = None
            if run_omp_probe:
                probe_target = final_text or ref_clean
                probe = self._run_official_omp_probe(probe_target)

            return {
                "elapsed_ms": elapsed_ms,
                "first_load_ms": first_load_ms,
                "device": self.official_device_name,
                "n_doc_tokens": n_doc_tokens,
                "levels": levels,
                "level_texts": level_texts,
                "level_rouges": level_rouges,
                "summary": final_text,
                "rouge": rouge,
                "soft_decisions": soft,
                "temperature": temperature,
                "omp_probe": probe,
            }

    def _encode_article(self, article: str) -> tuple[torch.Tensor, int]:
        ids = self.tok.encode(article.strip(), add_special_tokens=False)[:XSUM_PREFIX_LEN]
        n_tok = len(ids)
        if n_tok < XSUM_PREFIX_LEN:
            ids = ids + [XSUM_PAD_ID] * (XSUM_PREFIX_LEN - n_tok)
        return torch.tensor([ids], dtype=torch.long), n_tok

    @staticmethod
    def _pool_activation_grid(x_LD: torch.Tensor, n_bins: int = 24) -> list[list[float]]:
        """Downsample a (L, D) activation tensor into (L, n_bins) normalized to [-1, 1]."""
        xf = x_LD.detach().float().cpu()
        L, D = xf.shape
        bins = max(1, min(n_bins, D))
        # Adaptive average pool across feature dimension D -> bins
        pooled = F.adaptive_avg_pool1d(xf.unsqueeze(1), bins).squeeze(1)
        scale = float(pooled.std().item())
        if scale < 1e-6:
            scale = 1.0
        normed = torch.tanh(pooled / (1.8 * scale))
        return [[round(float(v), 3) for v in row] for row in normed.tolist()]

    @torch.no_grad()
    def _trace_single_level_hidden_and_attn(
        self,
        gen: Any,
        h_prefix: torch.Tensor,
        x_level: torch.Tensor,
        level_idx: int,
        pad_mask: torch.Tensor,
        n_doc_tokens: int,
    ) -> tuple[torch.Tensor, list[float], torch.Tensor]:
        """Run one Stage 2 level while recording per-layer norms and real cross-attention."""
        P = gen.prefix_len
        lv = gen.levels[level_idx]
        lv_emb = gen.wle.weight[level_idx].view(1, 1, -1)
        h_cur = gen.wte(x_level) + lv_emb
        h = torch.cat([h_prefix, h_cur], dim=1)

        mask = torch.zeros(1, 1, P + lv, P + lv, dtype=h.dtype, device=h.device)
        mask[:, :, :P, P:] = float("-inf")
        if pad_mask is not None:
            if hasattr(gen, "_prefix_pad_bias"):
                mask = mask + gen._prefix_pad_bias(pad_mask, P + lv, mask.dtype, h.device)
            elif hasattr(gen, "_build_mask"):
                mask = gen._build_mask(mask, pad_mask, P + lv)

        cos = getattr(gen, f"rope_cos_gen_{level_idx}", None)
        if cos is None:
            cos = getattr(gen, f"rope_cos_lvl_{level_idx}")
        sin = getattr(gen, f"rope_sin_gen_{level_idx}", None)
        if sin is None:
            sin = getattr(gen, f"rope_sin_lvl_{level_idx}")

        layer_energies: list[float] = []
        attn_accum: torch.Tensor | None = None
        n_attn = 0
        n_blocks = len(gen.blocks)
        n_valid = max(1, min(int(n_doc_tokens), P))

        for bi, blk in enumerate(gen.blocks):
            if bi >= n_blocks - 2:
                # Extract exact multi-head cross-attention from target queries -> BBC prefix keys
                x_ln = blk.ln_1(h)
                attn_mod = blk.attn
                B, T, C = x_ln.shape
                hd = C // attn_mod.n_head
                q, k, _ = attn_mod.c_attn(x_ln).split(
                    [attn_mod.n_embd, attn_mod._kv_dim, attn_mod._kv_dim], dim=2
                )
                q = q.view(B, T, attn_mod.n_head, hd).transpose(1, 2)
                k = k.view(B, T, attn_mod.n_kv_head, hd).transpose(1, 2)
                if attn_mod.n_kv_head != attn_mod.n_head:
                    k = k.repeat_interleave(attn_mod.n_head // attn_mod.n_kv_head, dim=1)
                if attn_mod.use_qk_norm:
                    q = attn_mod.q_norm(q)
                    k = attn_mod.k_norm(k)
                q = apply_rotary_emb(q, cos[:T], sin[:T])
                k = apply_rotary_emb(k, cos[:T], sin[:T])
                scores = torch.matmul(
                    q[:, :, P:, :].float(),
                    k[:, :, :n_valid, :].float().transpose(-2, -1),
                ) / math.sqrt(hd)
                probs = F.softmax(scores, dim=-1).mean(dim=1)[0]  # (lv, n_valid)
                attn_accum = probs if attn_accum is None else (attn_accum + probs)
                n_attn += 1

            h = blk(h, attn_mask=mask, rope_cos_sin=(cos, sin))
            layer_energies.append(round(float(h[0, P:, :].float().norm(dim=-1).mean().item()), 3))

        h_out = gen.ln_f(h)[:, P:, :]
        cross_attn = (attn_accum / float(max(n_attn, 1))).detach().cpu()
        return h_out, layer_energies, cross_attn

    @torch.no_grad()
    def _generate_track_a_stages(
        self,
        entry: dict[str, Any],
        prefix_ctx: torch.Tensor,
        pad_mask: torch.Tensor,
        temperature: float,
        top_p: float,
        seed: int,
        tail_temperature: float | None = None,
    ) -> list[torch.Tensor]:
        gen = entry["s2"]
        s1 = entry["s1"]
        B = prefix_ctx.shape[0]
        h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))
        g_cpu = torch.Generator(device=self.device if self.device.type != "mps" else "cpu")
        g_cpu.manual_seed(int(seed))

        z_hat = torch.zeros(B, XSUM_SUMMARY_LEN, s1.embed_dim, device=self.device)
        cur_in = gen.l0_query.expand(B, -1, -1)
        stage_ids: list[torch.Tensor] = []
        use_amp = self.device.type in ("mps", "cuda")

        for li in range(len(gen.levels)):
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                h_out = gen.forward_single_level_hidden(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
            h_out = h_out.float()
            if gen.level_kinds[li] == "omp":
                sup, alp = gen.level_heads[li].sample_level(
                    h_out,
                    entry["dicts_norm"][li],
                    temperature=temperature,
                    top_p=top_p,
                    generator=g_cpu,
                    coherence_thresh=entry["coherence_thresh"],
                    clamp_nonneg=entry["clamp_nonneg"],
                    tail_temperature=tail_temperature,
                )
                pred = (sup, alp)
            else:
                logits = gen.level_heads[li](h_out)
                if temperature > 0.0 and self.device.type == "mps":
                    pred = sample_xsum_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_cpu).to(self.device)
                else:
                    pred = sample_xsum_logits(logits, temperature=temperature, top_p=top_p, generator=g_cpu)

            z_hat, next_in = xsum_vq_step_z_hat(s1.vq, z_hat, li, pred)
            dec_logits = s1.decoder(z_hat)
            if li == len(gen.levels) - 1:
                stage_ids.append(
                    _pick_penalized_tokens(
                        dec_logits,
                        frequency=0.25,
                        adjacency=(3.5, 4, 0.5),
                        ignore_ids=(XSUM_EOS_ID, XSUM_PAD_ID),
                    )
                )
            else:
                stage_ids.append(dec_logits.argmax(dim=-1).cpu())
            if next_in is not None:
                cur_in = next_in
        return stage_ids

    @torch.no_grad()
    def _generate_ema_stages(
        self,
        entry: dict[str, Any],
        prefix_ctx: torch.Tensor,
        pad_mask: torch.Tensor,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> list[torch.Tensor]:
        gen = entry["s2"]
        s1 = entry["s1"]
        B = prefix_ctx.shape[0]
        h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))
        g_cpu = torch.Generator(device=self.device if self.device.type != "mps" else "cpu")
        g_cpu.manual_seed(int(seed))

        z_hat = torch.zeros(B, XSUM_SUMMARY_LEN, s1.embed_dim, device=self.device)
        cur_in = gen.l0_query.expand(B, -1, -1)
        stage_ids: list[torch.Tensor] = []
        use_amp = self.device.type in ("mps", "cuda")

        for li in range(len(gen.levels)):
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                out_li = gen.forward_single_level(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
            if gen.level_kinds[li] == "omp":
                logits, alpha = out_li
                if temperature > 0.0 and self.device.type == "mps":
                    idx_pred = sample_xsum_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_cpu).to(self.device)
                else:
                    idx_pred = sample_xsum_logits(logits, temperature=temperature, top_p=top_p, generator=g_cpu)
                pred = (idx_pred.unsqueeze(-1), alpha)
            else:
                logits = out_li
                if temperature > 0.0 and self.device.type == "mps":
                    pred = sample_xsum_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_cpu).to(self.device)
                else:
                    pred = sample_xsum_logits(logits, temperature=temperature, top_p=top_p, generator=g_cpu)

            z_hat, next_in = xsum_vq_step_z_hat(s1.vq, z_hat, li, pred)
            dec_logits = s1.decoder(z_hat)
            if li == len(gen.levels) - 1:
                stage_ids.append(
                    _pick_penalized_tokens(
                        dec_logits,
                        frequency=0.25,
                        adjacency=(3.5, 4, 0.5),
                        ignore_ids=(XSUM_EOS_ID, XSUM_PAD_ID),
                    )
                )
            else:
                stage_ids.append(dec_logits.argmax(dim=-1).cpu())
            if next_in is not None:
                cur_in = next_in
        return stage_ids

    @torch.no_grad()
    def _generate_v2_stages(
        self,
        entry: dict[str, Any],
        prefix_ctx: torch.Tensor,
        pad_mask: torch.Tensor,
        temperature: float,
        top_p: float,
        seed: int,
        tail_temperature: float | None = None,
    ) -> list[torch.Tensor]:
        """Soft-expectation coarse-to-fine decode + CTC collapse for 12L Goldilocks SNCM v2."""
        gen = entry["s2"]
        s1 = entry["s1"]
        B = prefix_ctx.shape[0]
        h_prefix = gen.encode_prefix(prefix_ctx)
        z_hat = torch.zeros(B, XSUM_SUMMARY_LEN, s1.embed_dim, device=self.device)
        cur_in = gen.l0_query.expand(B, -1, -1)
        stage_ids: list[torch.Tensor] = []
        use_amp = self.device.type in ("mps", "cuda")
        # Verified Goldilocks operating point: soft Te=0.70 / To=0.50 in default Greedy mode;
        # scale smoothly if user selects a custom temperature.
        soft_te = 0.70 if temperature <= 0.0 else max(0.35, min(float(temperature), 1.0))
        soft_to = 0.50 if tail_temperature is None or tail_temperature <= 0.0 else max(0.25, min(float(tail_temperature), 0.9))
        coh = float(entry.get("coherence_thresh", 0.60))

        for li in range(len(gen.levels)):
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                h_out = gen.forward_single_level_hidden(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
            h_out_f = h_out.float()
            if gen.level_kinds[li] == "omp":
                res, is_emb = xsum_v2_sample_omp(
                    gen.level_heads[li],
                    h_out_f,
                    None,
                    entry["dicts_norm"][li],
                    soft_omp=True,
                    soft_temp=soft_to,
                    coherence_thresh=coh,
                    cfg_scale=0.0,
                )
                z_hat, next_in = (
                    xsum_v2_vq_step_from_emb(s1.vq, z_hat, li, res)
                    if is_emb
                    else xsum_vq_step_z_hat(s1.vq, z_hat, li, res)
                )
            else:
                logits = gen.level_heads[li](h_out_f).float()
                probs = (logits / soft_te).softmax(dim=-1)
                q_blc = probs @ s1.vq.units[li].embedding.weight.float()
                z_hat, next_in = xsum_v2_vq_step_from_emb(s1.vq, z_hat, li, q_blc)

            dec_logits = s1.decoder(z_hat)
            raw_ids = dec_logits.argmax(dim=-1).cpu()
            if li == len(gen.levels) - 1:
                collapsed = _collapse_adjacent_tokens(raw_ids[0], eos_id=XSUM_EOS_ID, pad_id=XSUM_PAD_ID)
                stage_ids.append(torch.tensor([collapsed], dtype=torch.long))
            else:
                stage_ids.append(raw_ids)
            if next_in is not None:
                cur_in = next_in
        return stage_ids

    @torch.no_grad()
    def summarize(
        self,
        article: str,
        reference: str = "",
        temperature: float = 0.0,
        tail_temperature: float | None = None,
        top_p: float = 0.9,
        seed: int = 42,
    ) -> dict[str, Any]:
        if not self.available:
            raise RuntimeError("XSum checkpoints are not loaded.")
        if not article.strip():
            raise ValueError("Article text must not be empty.")
        t0 = time.perf_counter()
        temperature = float(max(0.0, min(temperature, 1.5)))
        if tail_temperature is not None:
            tail_temperature = float(max(0.0, min(tail_temperature, 1.5)))
        top_p = float(max(0.1, min(top_p, 1.0)))
        prefix_ids, n_doc_tokens = self._encode_article(article)

        variants_out = []
        with _MPS_LOCK:
            prefix_ctx, pad_mask = encode_xsum_prefix(self.gpt2, prefix_ids.long().to(self.device), self.device)
            for spec in self.active_specs:
                entry = self.variants[spec["id"]]
                tv0 = time.perf_counter()
                if entry.get("is_v2", False):
                    stage_tensors = self._generate_v2_stages(
                        entry,
                        prefix_ctx,
                        pad_mask,
                        temperature,
                        top_p,
                        int(seed),
                        tail_temperature=tail_temperature,
                    )
                elif entry["is_track_a"]:
                    stage_tensors = self._generate_track_a_stages(
                        entry,
                        prefix_ctx,
                        pad_mask,
                        temperature,
                        top_p,
                        int(seed),
                        tail_temperature=tail_temperature,
                    )
                else:
                    stage_tensors = self._generate_ema_stages(
                        entry,
                        prefix_ctx,
                        pad_mask,
                        temperature,
                        top_p,
                        int(seed),
                    )
                if self.device.type == "mps":
                    torch.mps.synchronize()
                var_ms = round((time.perf_counter() - tv0) * 1000.0, 1)
                stage_texts = [decode_summary_ids(self.tok, t[0]) for t in stage_tensors]
                final_text = stage_texts[-1]
                health = xsum_text_health([final_text])
                ref_clean = reference.strip()
                rouge = None
                stage_metrics = []
                for st in stage_texts:
                    st_health = xsum_text_health([st])
                    m: dict[str, Any] = {
                        "repeat_pct": round(st_health["word_repeat_rate"] * 100.0, 1),
                    }
                    if ref_clean:
                        sc_st = self.scorer.score(ref_clean, st)
                        m["rouge1"] = round(sc_st["rouge1"].fmeasure * 100.0, 1)
                        m["rouge2"] = round(sc_st["rouge2"].fmeasure * 100.0, 1)
                        m["rougeL"] = round(sc_st["rougeL"].fmeasure * 100.0, 1)
                    else:
                        m["rouge1"] = None
                        m["rouge2"] = None
                        m["rougeL"] = None
                    stage_metrics.append(m)
                if ref_clean:
                    sc = self.scorer.score(ref_clean, final_text)
                    rouge = {
                        "rouge1": round(sc["rouge1"].fmeasure * 100.0, 2),
                        "rouge2": round(sc["rouge2"].fmeasure * 100.0, 2),
                        "rougeL": round(sc["rougeL"].fmeasure * 100.0, 2),
                    }
                s_tag = f"omp-s{entry['sparsity']}" if entry["sparsity"] > 1 else "omp-signed"
                variants_out.append({
                    "id": spec["id"],
                    "label": spec["label"],
                    "short": spec["short"],
                    "color": spec["color"],
                    "levels": entry["levels"],
                    "sparsity": entry["sparsity"],
                    "elapsed_ms": var_ms,
                    "level_kinds": [
                        s_tag if k == "omp" else "ema" for k in entry["level_kinds"]
                    ],
                    "stage_texts": stage_texts,
                    "stage_metrics": stage_metrics,
                    "summary": final_text,
                    "rouge": rouge,
                    "health": health,
                })

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "device": self.device_name,
            "n_doc_tokens": n_doc_tokens,
            "temperature": temperature,
            "tail_temperature": tail_temperature,
            "top_p": top_p,
            "seed": int(seed),
            "variants": variants_out,
        }

    @torch.no_grad()
    def xray(
        self,
        article: str,
        reference: str = "",
        variant: str = "s4_k5_coupled_s0",
        temperature: float = 0.7,
        tail_temperature: float | None = 0.0,
        top_p: float = 0.9,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Full neural X-ray of a BBC article summarization pass for /live.

        Captures real Stage 2 cross-attention over BBC tokens, intermediate hidden
        layer activations (h_out), cumulative latent canvas (z_hat), per-token
        multi-atom OMP decompositions (atoms, alphas, s x s Gram matrix, residual
        decay), and a synchronized K=9 EMA baseline race trace.
        """
        if not self.available:
            raise RuntimeError("XSum checkpoints are not loaded.")
        if not article.strip():
            raise ValueError("Article text must not be empty.")
        if variant not in self.variants:
            # Fall back to first available Track A variant if default missing
            track_a_ids = [k for k, v in self.variants.items() if v["is_track_a"]]
            if not track_a_ids:
                raise ValueError(f"Unknown variant: {variant!r}")
            variant = track_a_ids[0]

        t0 = time.perf_counter()
        temperature = float(max(0.0, min(temperature, 1.5)))
        if tail_temperature is not None:
            tail_temperature = float(max(0.0, min(tail_temperature, 1.5)))
        top_p = float(max(0.1, min(top_p, 1.0)))

        prefix_ids, n_doc_tokens = self._encode_article(article)
        raw_doc_ids = prefix_ids[0, :n_doc_tokens].tolist()
        doc_tokens = [{"i": i, "text": self.tok.decode([tid])} for i, tid in enumerate(raw_doc_ids)]

        entry = self.variants[variant]
        gen = entry["s2"]
        s1 = entry["s1"]
        use_amp = self.device.type in ("mps", "cuda")

        with _MPS_LOCK:
            t_gpt0 = time.perf_counter()
            prefix_ctx, pad_mask = encode_xsum_prefix(self.gpt2, prefix_ids.long().to(self.device), self.device)
            if self.device.type == "mps":
                torch.mps.synchronize()
            gpt2_ms = round((time.perf_counter() - t_gpt0) * 1000.0, 2)

            # ---- Hero OMP model detailed trace ----
            h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))
            g_cpu = torch.Generator(device=self.device if self.device.type != "mps" else "cpu")
            g_cpu.manual_seed(int(seed))

            z_hat = torch.zeros(1, XSUM_SUMMARY_LEN, s1.embed_dim, device=self.device)
            cur_in = gen.l0_query.expand(1, -1, -1)
            prev_tok_ids: list[int] | None = None
            hero_steps: list[dict[str, Any]] = []
            cum_ms = 0.0
            final_tok_ids: list[int] = []

            for li in range(len(gen.levels)):
                kind = gen.level_kinds[li]
                omp_info = None
                ema_codes = None
                raw_omp_tensors = None

                # Time pure neural inference (apples-to-apples with K=9 EMA baseline)
                ts0 = time.perf_counter()
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                    h_out = gen.forward_single_level_hidden(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
                h_out = h_out.float()

                is_v2_entry = bool(entry.get("is_v2", False))
                z_prev = z_hat.clone()
                if is_v2_entry:
                    soft_te = 0.70 if temperature <= 0.0 else max(0.35, min(float(temperature), 1.0))
                    soft_to = 0.50 if tail_temperature is None or tail_temperature <= 0.0 else max(0.25, min(float(tail_temperature), 0.9))
                    if kind == "omp":
                        D_norm = entry["dicts_norm"][li]
                        res, is_emb = xsum_v2_sample_omp(
                            gen.level_heads[li],
                            h_out,
                            None,
                            D_norm,
                            soft_omp=True,
                            soft_temp=soft_to,
                            coherence_thresh=float(entry.get("coherence_thresh", 0.60)),
                            cfg_scale=0.0,
                        )
                        z_hat, next_in = (
                            xsum_v2_vq_step_from_emb(s1.vq, z_hat, li, res)
                            if is_emb
                            else xsum_vq_step_z_hat(s1.vq, z_hat, li, res)
                        )
                        sup_vis, alp_vis = gen.level_heads[li].sample_level(
                            h_out,
                            D_norm,
                            temperature=0.0,
                            coherence_thresh=float(entry.get("coherence_thresh", 0.60)),
                            clamp_nonneg=True,
                        )
                        raw_omp_tensors = (sup_vis, alp_vis, D_norm)
                    else:
                        logits = gen.level_heads[li](h_out).float()
                        probs = (logits / soft_te).softmax(dim=-1)
                        q_blc = probs @ s1.vq.units[li].embedding.weight.float()
                        z_hat, next_in = xsum_v2_vq_step_from_emb(s1.vq, z_hat, li, q_blc)
                        pred = logits.argmax(dim=-1)
                elif kind == "omp" and entry["is_track_a"]:
                    D_norm = entry["dicts_norm"][li]
                    sup, alp = gen.level_heads[li].sample_level(
                        h_out,
                        D_norm,
                        temperature=temperature,
                        top_p=top_p,
                        generator=g_cpu,
                        coherence_thresh=entry["coherence_thresh"],
                        clamp_nonneg=entry["clamp_nonneg"],
                        tail_temperature=tail_temperature,
                    )
                    pred = (sup, alp)
                    raw_omp_tensors = (sup, alp, D_norm)
                    z_hat, next_in = xsum_vq_step_z_hat(s1.vq, z_hat, li, pred)
                elif kind == "omp":
                    logits, alpha_pred = gen.level_heads[li](h_out)
                    idx = sample_xsum_logits(
                        logits.cpu() if (temperature > 0.0 and self.device.type == "mps") else logits,
                        temperature=temperature,
                        top_p=top_p,
                        generator=g_cpu,
                    ).to(self.device)
                    pred = (idx.unsqueeze(-1), alpha_pred.float().clamp_min(0.0))
                    z_hat, next_in = xsum_vq_step_z_hat(s1.vq, z_hat, li, pred)
                else:
                    logits = gen.level_heads[li](h_out)
                    if temperature > 0.0 and self.device.type == "mps":
                        pred = sample_xsum_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_cpu).to(self.device)
                    else:
                        pred = sample_xsum_logits(logits, temperature=temperature, top_p=top_p, generator=g_cpu)
                    z_hat, next_in = xsum_vq_step_z_hat(s1.vq, z_hat, li, pred)

                raw_tok_ids = s1.decoder(z_hat).argmax(dim=-1)[0].cpu().tolist()
                if is_v2_entry and li == len(gen.levels) - 1:
                    tok_ids_t = _collapse_adjacent_tokens(raw_tok_ids, eos_id=XSUM_EOS_ID, pad_id=XSUM_PAD_ID)
                else:
                    tok_ids_t = raw_tok_ids
                if self.device.type == "mps":
                    torch.mps.synchronize()
                step_ms = round((time.perf_counter() - ts0) * 1000.0, 2)
                cum_ms = round(cum_ms + step_ms, 2)

                # Extract X-Ray telemetry outside the neural latency timer
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                    _, layer_energies, cross_attn = self._trace_single_level_hidden_and_attn(
                        gen, h_prefix, cur_in, li, pad_mask, n_doc_tokens
                    )
                z_delta = (z_hat - z_prev)[0].float().norm(dim=-1).cpu()
                if kind == "ema":
                    ema_codes = [int(x) for x in pred[0].detach().cpu().tolist()]
                if raw_omp_tensors is not None:
                    sup, alp, D_norm = raw_omp_tensors
                    sup_cpu = sup[0].detach().cpu()
                    alp_cpu = alp[0].detach().float().cpu()
                    D_cpu = D_norm.detach().float().cpu()
                    s_dim = int(sup_cpu.shape[-1])
                    positions = []
                    max_offdiag = 0.0
                    neg_alpha_count = int((alp_cpu < 0).sum().item())
                    for p in range(sup_cpu.shape[0]):
                        a_ids = sup_cpu[p]
                        a_vals = alp_cpu[p]
                        vecs = D_cpu[a_ids]
                        gram_m = torch.matmul(vecs, vecs.t()).abs()
                        if s_dim > 1:
                            off = gram_m.clone()
                            off.fill_diagonal_(0.0)
                            max_offdiag = max(max_offdiag, float(off.max().item()))
                        weighted = vecs * a_vals.unsqueeze(-1)
                        total_vec = weighted.sum(dim=0)
                        total_norm = float(total_vec.norm().item()) + 1e-8
                        cum_frac = []
                        running = torch.zeros_like(total_vec)
                        for slot_i in range(s_dim):
                            running = running + weighted[slot_i]
                            rem = float((total_vec - running).norm().item()) / total_norm
                            cum_frac.append(round(max(0.0, min(1.0, 1.0 - rem)), 3))
                        positions.append({
                            "atoms": [int(x) for x in a_ids.tolist()],
                            "alphas": [round(float(x), 3) for x in a_vals.tolist()],
                            "gram": [[round(float(v), 3) for v in row] for row in gram_m.tolist()],
                            "cum_fit": cum_frac,
                        })
                    omp_info = {
                        "sparsity": s_dim,
                        "mean_alpha_per_slot": [round(float(v), 3) for v in alp_cpu.mean(dim=0).tolist()],
                        "max_gram_offdiag": round(max_offdiag, 3),
                        "neg_alpha_count": neg_alpha_count,
                        "positions": positions,
                    }

                # Decode individual tokens cleanly up to EOS/PAD
                tok_texts = []
                stopped = False
                for tid in tok_ids_t:
                    if tid in (XSUM_EOS_ID, XSUM_PAD_ID):
                        stopped = True
                    tok_texts.append("" if stopped else self.tok.decode([tid]))
                changed = [
                    True if prev_tok_ids is None else (tok_ids_t[i] != prev_tok_ids[i])
                    for i in range(len(tok_ids_t))
                ]
                prev_tok_ids = tok_ids_t
                final_tok_ids = tok_ids_t

                # Aggregate BBC cross-attention across this level's queries (normalized 0..1)
                level_doc_attn = cross_attn.mean(dim=0)  # (n_doc_tokens,)
                a_max = float(level_doc_attn.max().item()) + 1e-8
                doc_attn_norm = [round(float(v) / a_max, 3) for v in level_doc_attn.tolist()]

                # Per-summary-token top-12 BBC cross-attention for interactive word hover on final level
                token_doc_attn = None
                if li == len(gen.levels) - 1:
                    k_top = min(14, cross_attn.shape[1])
                    top_vals, top_idx = torch.topk(cross_attn, k=k_top, dim=-1)
                    token_doc_attn = []
                    for p in range(cross_attn.shape[0]):
                        row_max = float(top_vals[p, 0].item()) + 1e-8
                        token_doc_attn.append([
                            [int(top_idx[p, j].item()), round(float(top_vals[p, j].item()) / row_max, 3)]
                            for j in range(k_top)
                        ])

                hero_steps.append({
                    "level_idx": li,
                    "L_k": int(gen.levels[li]),
                    "kind": kind,
                    "elapsed_ms": step_ms,
                    "cum_ms": cum_ms,
                    "text": decode_summary_ids(self.tok, tok_ids_t),
                    "token_texts": tok_texts,
                    "changed_positions": changed,
                    "doc_attn": doc_attn_norm,
                    "token_doc_attn": token_doc_attn,
                    "layer_energies": layer_energies,
                    "h_grid": self._pool_activation_grid(h_out[0], n_bins=24),
                    "z_grid": self._pool_activation_grid(z_hat[0], n_bins=24),
                    "z_delta_norms": [round(float(v), 3) for v in z_delta.tolist()],
                    "ema_codes": ema_codes,
                    "omp": omp_info,
                })
                if next_in is not None:
                    cur_in = next_in

            hero_final_text = hero_steps[-1]["text"]
            hero_health = xsum_text_health([hero_final_text])
            hero_rouge = None
            if reference.strip():
                sc = self.scorer.score(reference.strip(), hero_final_text)
                hero_rouge = {
                    "rouge1": round(sc["rouge1"].fmeasure * 100.0, 2),
                    "rouge2": round(sc["rouge2"].fmeasure * 100.0, 2),
                    "rougeL": round(sc["rougeL"].fmeasure * 100.0, 2),
                }
            final_tokens = []
            stopped = False
            for pos_i, tid in enumerate(final_tok_ids):
                if tid in (XSUM_EOS_ID, XSUM_PAD_ID):
                    stopped = True
                final_tokens.append({
                    "pos": pos_i,
                    "id": int(tid),
                    "text": "" if stopped else self.tok.decode([tid]),
                    "is_pad": stopped,
                })

            # ---- Synchronized K=9 EMA Baseline Race ----
            baseline_out = None
            base_id = (
                "showcase12l_ema_k9"
                if (variant.startswith("showcase12l_") and "showcase12l_ema_k9" in self.variants)
                else ("baseline" if "baseline" in self.variants else ("showcase12l_ema_k9" if "showcase12l_ema_k9" in self.variants else None))
            )
            if base_id is not None:
                b_entry = self.variants[base_id]
                b_gen = b_entry["s2"]
                b_s1 = b_entry["s1"]
                b_h_prefix = b_gen.ctx_ln(b_gen.ctx_proj(prefix_ctx))
                b_rng = torch.Generator(device=self.device if self.device.type != "mps" else "cpu")
                b_rng.manual_seed(int(seed))
                b_z = torch.zeros(1, XSUM_SUMMARY_LEN, b_s1.embed_dim, device=self.device)
                b_in = b_gen.l0_query.expand(1, -1, -1)
                b_steps = []
                b_cum = 0.0
                for bli in range(len(b_gen.levels)):
                    bt0 = time.perf_counter()
                    with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                        b_logits = b_gen.forward_single_level(b_h_prefix, b_in, bli, prefix_pad_mask=pad_mask)
                    if temperature > 0.0 and self.device.type == "mps":
                        b_pred = sample_xsum_logits(b_logits.cpu(), temperature=temperature, top_p=top_p, generator=b_rng).to(self.device)
                    else:
                        b_pred = sample_xsum_logits(b_logits, temperature=temperature, top_p=top_p, generator=b_rng)
                    b_z_prev = b_z.clone()
                    b_z, b_next = xsum_vq_step_z_hat(b_s1.vq, b_z, bli, b_pred)
                    b_ids = b_s1.decoder(b_z).argmax(dim=-1)[0].cpu().tolist()
                    if self.device.type == "mps":
                        torch.mps.synchronize()
                    b_ms = round((time.perf_counter() - bt0) * 1000.0, 2)
                    b_cum = round(b_cum + b_ms, 2)
                    b_steps.append({
                        "level_idx": bli,
                        "L_k": int(b_gen.levels[bli]),
                        "elapsed_ms": b_ms,
                        "cum_ms": b_cum,
                        "text": decode_summary_ids(self.tok, b_ids),
                        "z_delta_mean": round(float((b_z - b_z_prev)[0].float().norm(dim=-1).mean().item()), 3),
                    })
                    if b_next is not None:
                        b_in = b_next
                b_text = b_steps[-1]["text"]
                b_rouge = None
                if reference.strip():
                    bsc = self.scorer.score(reference.strip(), b_text)
                    b_rouge = {
                        "rouge1": round(bsc["rouge1"].fmeasure * 100.0, 2),
                        "rouge2": round(bsc["rouge2"].fmeasure * 100.0, 2),
                        "rougeL": round(bsc["rougeL"].fmeasure * 100.0, 2),
                    }
                baseline_out = {
                    "id": base_id,
                    "label": b_entry["spec"]["label"],
                    "levels": b_entry["levels"],
                    "total_ms": b_cum,
                    "summary": b_text,
                    "rouge": b_rouge,
                    "health": xsum_text_health([b_text]),
                    "steps": b_steps,
                }

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "gpt2_ms": gpt2_ms,
            "device": self.device_name,
            "temperature": temperature,
            "tail_temperature": tail_temperature,
            "top_p": top_p,
            "seed": int(seed),
            "n_doc_tokens": n_doc_tokens,
            "doc_tokens": doc_tokens,
            "hero": {
                "id": entry["spec"]["id"],
                "label": entry["spec"]["label"],
                "short": entry["spec"]["short"],
                "color": entry["spec"]["color"],
                "levels": entry["levels"],
                "level_kinds": entry["level_kinds"],
                "sparsity": entry["sparsity"],
                "total_ms": cum_ms,
                "summary": hero_final_text,
                "rouge": hero_rouge,
                "health": hero_health,
                "final_tokens": final_tokens,
                "steps": hero_steps,
            },
            "baseline": baseline_out,
        }


class LargeTSRuntime:
    """Thread-safe runtime for Large TinyStories (36M, 200k stories, Tab 6).

    Dynamically discovers any completed Stage 1 + Stage 2 checkpoint pairs from
    TS_LARGE_VARIANT_SPECS (including in-flight V-sweep runs such as
    ``hybrid_signed_omp1024`` once their Stage 2 checkpoint lands on disk).
    """

    def __init__(self, ts_dir: Path, official_dir: Path | None = None, omp_showcase_dir: Path | None = None):
        self.ts_dir = ts_dir
        self.official_dir = official_dir if official_dir is not None else (ts_dir.parent / "tinystories")
        self.omp_showcase_dir = omp_showcase_dir if omp_showcase_dir is not None else (ts_dir.parent / "ts_omp_showcase")
        self.available = False
        self.device: torch.device | None = None
        self.device_name = str(_pick_demo_device())
        self.bpe_tok = None
        self.variants: dict[str, dict[str, Any]] = {}
        self.active_specs: list[dict[str, Any]] = []
        self.benchmarks: dict[str, Any] = {}

        # Official Stanford 12L K=12 TinyStories NCM (lazy-loaded)
        cfg_path = ROOT / "config" / "eval" / "tinystories.yaml"
        self.official_available = (
            _WMT14_OFFICIAL_DEPS_OK
            and cfg_path.exists()
            and (self.official_dir / "tokenizer.pt").exists()
            and (self.official_dir / "generator.pt").exists()
            and (self.official_dir / "bpe_vocab_8192.pickle").exists()
            and (self.official_dir / "bpe_merges_8192.pickle").exists()
        )
        self.official_loaded = False
        self._official_cfg = None
        self._official_codec = None
        self._official_model = None
        self._official_pre = None
        self._official_level0_probs = None
        self._official_device = torch.device(self.device_name)
        self._official_omp_cache: dict[tuple[int, int], Any] = {}

        # Trained 12L K=6 s=4 OMP TinyStories NCM (auto-discovered when steps >= 1000)
        self.omp_showcase_available = False
        self._omp_s1 = None
        self._omp_s2 = None
        self._omp_dicts = None
        self._omp_meta: dict[str, Any] = {}

        self.seed_presets = [
            {"seed": 7, "title": "Story Seed #7 (Default)"},
            {"seed": 42, "title": "Story Seed #42"},
            {"seed": 19, "title": "Story Seed #19"},
            {"seed": 101, "title": "Story Seed #101"},
            {"seed": 256, "title": "Story Seed #256"},
            {"seed": 777, "title": "Story Seed #777"},
        ]

        with _MPS_LOCK:
            self._sync_variants_locked()

    @staticmethod
    def _sync_device(dev: torch.device) -> None:
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    @staticmethod
    def _normalize_codebook_vs(raw_v: Any, num_levels: int) -> list[int]:
        if isinstance(raw_v, (list, tuple)):
            return [int(v) for v in raw_v]
        return [int(raw_v)] * num_levels

    def _refresh_benchmark_entry(self, vid: str) -> None:
        s1_m_path = self.ts_dir / f"stage1_{vid}_metrics.json"
        s2_r_path = self.ts_dir / f"stage2_{vid}_results.json"
        s1_m: dict[str, Any] = {}
        s2_r: dict[str, Any] = {}
        if s1_m_path.exists():
            try:
                s1_m = json.loads(s1_m_path.read_text()).get("final", {})
            except (OSError, json.JSONDecodeError):
                s1_m = self.benchmarks.get(vid, {}).get("stage1", {})
        if s2_r_path.exists():
            try:
                s2_r = json.loads(s2_r_path.read_text())
            except (OSError, json.JSONDecodeError):
                s2_r = {}
        if s1_m or s2_r or vid in self.variants:
            prev = self.benchmarks.get(vid, {})
            self.benchmarks[vid] = {
                "stage1": s1_m or prev.get("stage1", {}),
                "t1": s2_r.get("final_t1", prev.get("t1", {})),
                "nucleus": s2_r.get("final_nucleus", prev.get("nucleus", {})),
                "stage2_ready": vid in self.variants,
            }

    def _sync_omp_showcase_locked(self) -> None:
        if not _TS_OMP_SHOWCASE_DEPS_OK or not self.omp_showcase_dir.exists():
            return
        s1_path = self.omp_showcase_dir / "stage1_ts_omp_k6_s4.pt"
        s2_path = self.omp_showcase_dir / "stage2_ts_omp_k6_s4.pt"
        if not (s1_path.exists() and s2_path.exists()):
            return
        try:
            s2_mtime = s2_path.stat().st_mtime
            if self.omp_showcase_available and self._omp_meta.get("mtime") == s2_mtime:
                return
            meta_ckpt = torch.load(s2_path, map_location="cpu", weights_only=False)
            steps = int(meta_ckpt.get("steps", 0))
            if steps < 1000:
                return
            dev = self._official_device
            s1, _ = load_ts_omp_stage1(str(s1_path), dev)
            s2, _ = load_ts_omp_stage2(str(s2_path), dev)
            dicts = get_track_a_dicts(s1.vq)
            self._omp_s1 = s1
            self._omp_s2 = s2
            self._omp_dicts = dicts
            self._omp_meta = {
                "steps": steps,
                "mtime": s2_mtime,
                "levels": list(s2.levels),
                "level_kinds": list(s2.level_kinds),
                "sparsity": int(meta_ckpt.get("sparsity", 4)),
                "coherence_thresh": float(meta_ckpt.get("coherence_thresh", 0.60)),
                "n_params_M": round(sum(p.numel() for p in s2.parameters()) / 1e6, 2),
            }
            self.omp_showcase_available = True
        except Exception:
            logger.warning("Failed to load TS OMP showcase checkpoints from %s", self.omp_showcase_dir, exc_info=True)

    def _sync_variants_locked(self) -> None:
        self._sync_omp_showcase_locked()
        if _TS_LARGE_DEPS_OK and self.ts_dir.exists():
            for spec in TS_LARGE_VARIANT_SPECS:
                vid = spec["id"]
                if vid not in self.variants:
                    s1_path = self.ts_dir / f"stage1_{vid}.pt"
                    s2_path = self.ts_dir / f"stage2_{vid}.pt"
                    if s1_path.exists() and s2_path.exists():
                        try:
                            if self.device is None:
                                self.device = pick_ts_large_device()
                                self.device_name = str(self.device)
                                self.bpe_tok = load_ts_large_bpe()
                            s1, _ = load_ts_large_s1(str(s1_path), self.device)
                            s2_ckpt = torch.load(s2_path, map_location="cpu", weights_only=False)
                            levels = list(s2_ckpt["levels"])
                            codebook_vs = self._normalize_codebook_vs(s2_ckpt["codebook_v"], len(levels))
                            gen = LargeTSNextConceptGenerator(
                                vqvae_embed_dim=s2_ckpt["vqvae_embed_dim"],
                                levels=levels,
                                level_kinds=s2_ckpt["level_kinds"],
                                codebook_v=codebook_vs,
                                n_embd=s2_ckpt["n_embd"],
                                n_layer=s2_ckpt["n_layer"],
                                n_head=s2_ckpt["n_head"],
                                dropout=0.0,
                            )
                            gen.load_state_dict(s2_ckpt["state_dict"])
                            gen.to(self.device).eval()
                            for p in gen.parameters():
                                p.requires_grad_(False)
                            self.variants[vid] = {
                                "spec": spec,
                                "s1": s1,
                                "s2": gen,
                                "levels": levels,
                                "level_kinds": list(s2_ckpt["level_kinds"]),
                                "codebook_vs": codebook_vs,
                            }
                        except Exception:
                            logger.warning("Failed to load LargeTS variant %s from %s", vid, self.ts_dir, exc_info=True)
                self._refresh_benchmark_entry(vid)

        self.active_specs = [spec for spec in TS_LARGE_VARIANT_SPECS if spec["id"] in self.variants]
        self.available = self.official_available or self.omp_showcase_available or len(self.active_specs) > 0

    def _ensure_official_loaded(self) -> float:
        if self.official_loaded:
            return 0.0
        if not self.official_available:
            raise RuntimeError("Official TinyStories checkpoints are not available in artifacts/tinystories/.")
        t0 = time.perf_counter()
        cfg = OmegaConf.load(ROOT / "config" / "eval" / "tinystories.yaml")
        cfg.tokenizer.vqvae.checkpoint_path = str(self.official_dir / "tokenizer.pt")
        cfg.tokenizer.pre_tokenizer.vocab_file_path = str(self.official_dir / "bpe_vocab_8192.pickle")
        cfg.tokenizer.pre_tokenizer.merges_file_path = str(self.official_dir / "bpe_merges_8192.pickle")
        dev = self._official_device
        tok = VQVAETokenizer.from_config(cfg.tokenizer)
        codec = tok.vqvae.to(dev).eval()
        for p in codec.parameters():
            p.requires_grad_(False)
        model = NextConceptTransformer(vqvae_local=codec, config=cfg.model).to(dev).eval()
        ckpt = torch.load(self.official_dir / "generator.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"], strict=True)
        for p in model.parameters():
            p.requires_grad_(False)
        l0_probs = ckpt.get("inference", {}).get("level0_unigram")
        self._official_level0_probs = l0_probs.float().cpu() if l0_probs is not None else None
        self._official_cfg = cfg
        self._official_codec = codec
        self._official_model = model
        self._official_pre = tok.pre_tokenizer
        self.official_loaded = True
        return round((time.perf_counter() - t0) * 1000.0, 1)

    @torch.no_grad()
    def _run_official_omp_probe(self, story_text: str) -> dict[str, Any]:
        """Compare frozen 1-NN vs. frozen 4-Atom Cholesky-OMP on the official 12-level TinyStories VQ-VAE."""
        codec = self._official_codec
        vq = codec.vq
        pre = self._official_pre
        dev = self._official_device
        eos_id = pre.eos_token_id
        pad_id = pre.pad_token_id
        ctx_len = int(self._official_cfg.tokenizer.vqvae.context_length)
        levels = [int(lv) for lv in vq.levels]
        num_levels = len(levels)
        L = levels[-1]

        raw_ids = pre.encode(story_text.strip())[:ctx_len]
        real_len = len(raw_ids)
        if real_len == 0:
            return {"levels": [], "mean_rel_mse_1nn": 0.0, "mean_rel_mse_s4": 0.0, "mse_drop_pct": 0.0}
        padded = raw_ids + [pad_id] * (ctx_len - real_len)
        x_tok = torch.tensor([padded], dtype=torch.long, device=dev)
        z = codec.encode_z(x_tok).float()

        for i in range(num_levels):
            if (i, 4) not in self._official_omp_cache:
                emb_w = vq.embeddings[i].weight.float()
                V_i, C = emb_w.shape
                D_norm = F.normalize(emb_w, p=2, dim=-1)
                omp = BatchedCholeskyOMP(num_atoms=V_i, dim=C, sparsity=4, eps=1e-4, signed=False).to(dev)
                omp.dictionary.data.copy_(D_norm)
                omp.eval()
                self._official_omp_cache[(i, 4)] = omp

        def _dec(ids_list: list[int]) -> str:
            return pre.decode([t for t in ids_list if t not in (eos_id, pad_id)], skip_special_tokens=True)

        z_rest = z.clone()
        z_hat_1nn = torch.zeros_like(z)
        z_rest_s4 = z.clone()
        z_hat_s4 = torch.zeros_like(z)
        per_level = []
        cum_ms_1nn = 0.0
        cum_ms_s4 = 0.0
        cum_positions = 0

        for i, level in enumerate(levels):
            emb_w = vq.embeddings[i].weight.float()
            _, C = emb_w.shape
            cum_positions += level

            self._sync_device(dev)
            t_nn = time.perf_counter()
            flat_in = vq._down_for_quant(z_rest, i, level) if i != num_levels - 1 else z_rest
            cond = vq._align_cond(z_hat_1nn, i, level)
            flat_in_itad = vq._itad_forward(flat_in, cond, i)
            u_flat = flat_in_itad.reshape(-1, C)
            dists = vq._distances(u_flat, emb_w, i)
            idx_1nn = torch.argmin(dists, dim=1)
            q_1nn = emb_w[idx_1nn]
            q_blc = vq._itad_inverse(q_1nn.view(1, level, C), cond, i)
            quant_1nn = vq._up_to_full(q_blc, i, L) if i != num_levels - 1 else q_blc
            quant_1nn = vq._apply_quant_resi(quant_1nn, i)
            z_hat_1nn = z_hat_1nn + quant_1nn
            z_rest = z_rest - quant_1nn
            self._sync_device(dev)
            ms_1nn = (time.perf_counter() - t_nn) * 1000.0
            cum_ms_1nn += ms_1nn

            self._sync_device(dev)
            t_s4 = time.perf_counter()
            flat_s4 = vq._down_for_quant(z_rest_s4, i, level) if i != num_levels - 1 else z_rest_s4
            cond_s4 = vq._align_cond(z_hat_s4, i, level)
            flat_s4_itad = vq._itad_forward(flat_s4, cond_s4, i)
            u_hat_s4_casc, _, _ = self._official_omp_cache[(i, 4)](flat_s4_itad)
            q_s4_blc = vq._itad_inverse(u_hat_s4_casc, cond_s4, i)
            quant_s4 = vq._up_to_full(q_s4_blc, i, L) if i != num_levels - 1 else q_s4_blc
            quant_s4 = vq._apply_quant_resi(quant_s4, i)
            z_hat_s4 = z_hat_s4 + quant_s4
            z_rest_s4 = z_rest_s4 - quant_s4
            self._sync_device(dev)
            ms_s4 = (time.perf_counter() - t_s4) * 1000.0
            cum_ms_s4 += ms_s4

            u_norm_sq = (u_flat ** 2).mean().clamp(min=1e-12)
            rel_1nn = float(((u_flat - q_1nn) ** 2).mean() / u_norm_sq)
            u_hat_s4_ref, _, _ = self._official_omp_cache[(i, 4)](flat_in_itad)
            rel_s4 = float(((u_flat - u_hat_s4_ref.reshape(-1, C)) ** 2).mean() / u_norm_sq)

            pred_1nn_lvl = codec.decoder(z_hat_1nn).argmax(-1)[0, :real_len].tolist()
            pred_s4_lvl = codec.decoder(z_hat_s4).argmax(-1)[0, :real_len].tolist()
            acc_1nn_lvl = sum(a == b for a, b in zip(raw_ids, pred_1nn_lvl)) / max(real_len, 1)
            acc_s4_lvl = sum(a == b for a, b in zip(raw_ids, pred_s4_lvl)) / max(real_len, 1)

            per_level.append({
                "level_idx": i,
                "level_len": int(level),
                "cum_positions": int(cum_positions),
                "rel_mse_1nn": round(rel_1nn, 4),
                "rel_mse_s4": round(rel_s4, 4),
                "drop_s4_pct": round((1.0 - rel_s4 / max(rel_1nn, 1e-8)) * 100.0, 1),
                "acc_1nn_pct": round(acc_1nn_lvl * 100.0, 1),
                "acc_s4_pct": round(acc_s4_lvl * 100.0, 1),
                "ms_1nn": round(ms_1nn, 2),
                "ms_s4": round(ms_s4, 2),
                "cum_ms_1nn": round(cum_ms_1nn, 1),
                "cum_ms_s4": round(cum_ms_s4, 1),
                "text_1nn": _dec(pred_1nn_lvl),
                "text_s4": _dec(pred_s4_lvl),
            })

        mean_1nn = sum(r["rel_mse_1nn"] for r in per_level) / len(per_level)
        mean_s4 = sum(r["rel_mse_s4"] for r in per_level) / len(per_level)
        idx_100_1nn = next((i for i, r in enumerate(per_level) if r["acc_1nn_pct"] >= 99.9), num_levels - 1)
        idx_100_s4 = next((i for i, r in enumerate(per_level) if r["acc_s4_pct"] >= 99.9), num_levels - 1)
        return {
            "target_text": _dec(raw_ids),
            "n_tokens": real_len,
            "levels": per_level,
            "mean_rel_mse_1nn": round(mean_1nn, 4),
            "mean_rel_mse_s4": round(mean_s4, 4),
            "mse_drop_pct": round((1.0 - mean_s4 / max(mean_1nn, 1e-8)) * 100.0, 1),
            "first_100_1nn": idx_100_1nn,
            "first_100_s4": idx_100_s4,
            "elapsed_1nn_ms": per_level[idx_100_1nn]["cum_ms_1nn"],
            "elapsed_s4_ms": per_level[idx_100_s4]["cum_ms_s4"],
            "total_1nn_ms": per_level[-1]["cum_ms_1nn"],
            "total_s4_ms": per_level[-1]["cum_ms_s4"],
            "positions_1nn": per_level[idx_100_1nn]["cum_positions"],
            "positions_s4": per_level[idx_100_s4]["cum_positions"],
            "total_positions": int(cum_positions),
        }

    def metadata(self) -> dict[str, Any]:
        with _MPS_LOCK:
            self._sync_variants_locked()
            return {
                "available": self.available,
                "official_available": self.official_available,
                "omp_showcase_available": self.omp_showcase_available,
                "omp_showcase_meta": dict(self._omp_meta) if self.omp_showcase_available else None,
                "presets": self.seed_presets,
                "device": self.device_name,
                "levels": list(TS_LARGE_LEVELS) if _TS_LARGE_DEPS_OK else [],
                "variants": list(self.active_specs),
                "all_specs": TS_LARGE_VARIANT_SPECS,
                "benchmarks": {k: dict(v) for k, v in self.benchmarks.items()},
            }

    @torch.no_grad()
    def generate(
        self,
        seed: int = 42,
        temperature: float = 0.85,
        top_p: float = 0.9,
        mode: str = "probe",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        temperature = float(max(0.05, min(temperature, 1.5)))
        top_p = float(max(0.1, min(top_p, 1.0)))
        req_mode = "e2e" if str(mode).lower() == "e2e" else "probe"

        with _MPS_LOCK:
            self._sync_variants_locked()
            if not self.available:
                raise RuntimeError("TinyStories checkpoints are not loaded.")

            official_out = None
            omp_probe = None
            omp_showcase_out = None
            want_e2e = req_mode == "e2e" and self.omp_showcase_available and self._omp_s1 is not None and self._omp_s2 is not None

            if self.official_available:
                self._ensure_official_loaded()
                dev = self._official_device
                pre = self._official_pre
                codec = self._official_codec
                model = self._official_model
                eos_id = pre.eos_token_id
                pad_id = pre.pad_token_id
                levels = [int(lv) for lv in codec.vq.levels]

                self._sync_device(dev)
                t_off = time.perf_counter()
                torch.manual_seed(int(seed))
                g_cpu = torch.Generator(device="cpu").manual_seed(int(seed))
                if self._official_level0_probs is not None:
                    init_code = torch.multinomial(self._official_level0_probs, 1, generator=g_cpu).view(1, 1).to(dev)
                else:
                    init_code = torch.randint(0, int(codec.vq.vqvae_vocab_sizes[0]), (1, 1), generator=g_cpu).to(dev)
                prefix = torch.full((1, 1), eos_id, dtype=torch.long, device=dev)
                _, latents = model.generate(
                    init_code,
                    prefix,
                    temperature=temperature,
                    top_k=0,
                    top_p=top_p,
                    cfg_scale=0.0,
                    cfg_null_eos=eos_id,
                    soft_decisions=False,
                    use_kv_cache=True,
                    return_latent=True,
                    return_trajectory=True,
                )
                ts_picker = lambda lg: _pick_penalized_tokens(
                    lg, frequency=0.15, adjacency=(3.5, 4, 0.5), ignore_ids=(eos_id, pad_id)
                )
                level_texts: list[str] = []
                final_ids_t = None
                for lvl_i in range(len(levels)):
                    dec_lg = codec.decoder(latents[:, lvl_i])
                    raw_out = ts_picker(dec_lg)[0] if lvl_i == len(levels) - 1 else dec_lg.argmax(-1)[0].cpu()
                    final_ids_t = raw_out
                    out_list = raw_out.tolist()
                    if eos_id in out_list:
                        out_list = out_list[: out_list.index(eos_id)]
                    txt = pre.decode([t for t in out_list if t not in (eos_id, pad_id)], skip_special_tokens=True)
                    level_texts.append(txt)
                self._sync_device(dev)
                official_ms = round((time.perf_counter() - t_off) * 1000.0, 1)

                final_story = level_texts[-1]
                off_health = ts_large_health([final_story], [final_ids_t]) if _TS_LARGE_DEPS_OK else {}
                official_out = {
                    "label": "Official 1-NN EMA (12L, K=12)",
                    "levels": levels,
                    "level_kinds": ["ema"] * len(levels),
                    "stage_texts": level_texts,
                    "text": final_story,
                    "elapsed_ms": official_ms,
                    "health": off_health,
                }
                if not want_e2e:
                    omp_probe = self._run_official_omp_probe(final_story)

            if want_e2e:
                dev = self._official_device
                pre = self._official_pre if self.official_loaded else self.bpe_tok
                if pre is None and _TS_LARGE_DEPS_OK:
                    pre = load_ts_large_bpe()
                self._sync_device(dev)
                t_omp = time.perf_counter()
                omp_eos = pre.eos_token_id if hasattr(pre, "eos_token_id") else 0
                omp_pad = pre.pad_token_id if hasattr(pre, "pad_token_id") else 1
                omp_picker = lambda lg: _pick_penalized_tokens(
                    lg, frequency=0.15, adjacency=(3.5, 4, 0.5), ignore_ids=(omp_eos, omp_pad)
                )
                stages = generate_ts_omp_batch(
                    self._omp_s2,
                    self._omp_s1,
                    self._omp_dicts,
                    batch_size=1,
                    device=dev,
                    temperature=temperature,
                    top_p=top_p,
                    tail_temperature=0.0,
                    coherence_thresh=self._omp_meta["coherence_thresh"],
                    clamp_nonneg=True,
                    return_stages=True,
                    seed=int(seed),
                    token_picker=omp_picker,
                )
                stage_texts = [decode_ts_large_story(pre, st[0]) for st in stages]
                self._sync_device(dev)
                omp_ms = round((time.perf_counter() - t_omp) * 1000.0, 1)
                final_omp = stage_texts[-1]
                omp_health = ts_large_health([final_omp], [stages[-1][0]]) if _TS_LARGE_DEPS_OK else {}
                omp_showcase_out = {
                    "label": f"4-Atom OMP (12L, K={len(self._omp_meta['levels'])})",
                    "levels": list(self._omp_meta["levels"]),
                    "level_kinds": list(self._omp_meta["level_kinds"]),
                    "sparsity": self._omp_meta["sparsity"],
                    "steps": self._omp_meta["steps"],
                    "stage_texts": stage_texts,
                    "text": final_omp,
                    "elapsed_ms": omp_ms,
                    "health": omp_health,
                }

            variants_out = []
            if official_out is None and omp_showcase_out is None and self.device is not None and self.bpe_tok is not None:
                for spec in self.active_specs:
                    entry = self.variants[spec["id"]]
                    stages = generate_ts_large_batch(
                        entry["s2"],
                        entry["s1"],
                        batch_size=1,
                        device=self.device,
                        temperature=temperature,
                        top_p=top_p,
                        return_stages=True,
                        seed=int(seed),
                    )
                    stage_texts = [decode_ts_large_story(self.bpe_tok, st[0]) for st in stages]
                    final_text = stage_texts[-1]
                    health = ts_large_health([final_text], [stages[-1][0]])
                    variants_out.append({
                        "id": spec["id"],
                        "label": spec["label"],
                        "short": spec["short"],
                        "color": spec["color"],
                        "levels": list(entry["levels"]),
                        "level_kinds": [
                            "omp-signed" if k == "omp" else "ema" for k in entry["level_kinds"]
                        ],
                        "codebook_vs": list(entry["codebook_vs"]),
                        "stage_texts": stage_texts,
                        "text": final_text,
                        "health": health,
                    })
            device_name = self.device_name

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "device": device_name,
            "seed": int(seed),
            "temperature": temperature,
            "top_p": top_p,
            "mode": "e2e_race" if (official_out and omp_showcase_out) else ("probe_race" if official_out else "legacy"),
            "official": official_out,
            "omp_showcase": omp_showcase_out,
            "omp_probe": omp_probe,
            "variants": variants_out,
        }


class WMT14Runtime:
    """WMT14 Demo Runtime (Tab 7):
    1. Official 264M Pretrained NCM German->English Translator + live Tier-1 frozen-codebook OMP probe (lazy-loaded).
    2. SmallCodecLabRuntime for the 4 native-vocab WMT14 domain-transfer models (RESULT2.md SS19).
    """

    def __init__(
        self,
        ckpt_dir: Path,
        wmt14_art_dir: Path,
        wmt14_data_dir: Path,
        fren_v2_dir: Path | None = None,
    ):
        self.ckpt_dir = ckpt_dir
        self.art_dir = wmt14_art_dir
        self.data_dir = wmt14_data_dir
        self.fren_v2_dir = fren_v2_dir if fren_v2_dir is not None else (wmt14_art_dir.parent / "wmt14_fren_v2")
        self.official_available = False
        self.official_loaded = False
        self.official_device_name = str(_pick_demo_device())
        self._official_codec = None
        self._official_model = None
        self._official_pre = None
        self._official_cfg = None
        self._official_omp_cache: dict[tuple[int, int], Any] = {}

        self.fren_v2_available = False
        self.fren_v2_loaded = False
        self.fren_v2_device_name = str(_pick_demo_device())
        self.fren_v2_variants: list[str] = []
        self._fren_v2_models: dict[str, dict[str, Any]] = {}
        self._fren_v2_s1 = None
        self._fren_v2_gen = None
        self._fren_v2_tok = None
        self._fren_v2_eos_id = None
        self._fren_v2_pad_id = None
        self._fren_v2_dicts = None
        self._fren_v2_meta: dict[str, Any] = {}

        self.presets = self._load_presets()
        self._fren_v2_test_pool = self._load_fren_v2_test_pool()
        self.fren_v2_presets = self._load_fren_v2_presets()
        self.tier1_n300 = self._load_tier1_json()
        self.domain = SmallCodecLabRuntime(wmt14_art_dir, ckpt_dir, WMT14_DOMAIN_SPECS, self.presets)

        cfg_path = ROOT / "config" / "eval" / "wmt14.yaml"
        if (
            _WMT14_OFFICIAL_DEPS_OK
            and cfg_path.exists()
            and (wmt14_art_dir / "tokenizer.pt").exists()
            and (wmt14_art_dir / "generator.pt").exists()
        ):
            self.official_available = True

        if _WMT14_FREN_V2_DEPS_OK:
            for cand in ("k8_s2_v2k", "k11_ema", "k7_s4"):
                if (
                    (self.fren_v2_dir / f"stage1_{cand}.pt").exists()
                    and (self.fren_v2_dir / f"stage2_v2_{cand}.pt").exists()
                ):
                    self.fren_v2_variants.append(cand)
            self.fren_v2_available = len(self.fren_v2_variants) > 0

    @property
    def domain_available(self) -> bool:
        return self.domain.available

    @property
    def active_domain_specs(self) -> list[dict[str, Any]]:
        return self.domain.active_specs

    def _load_presets(self) -> list[dict[str, Any]]:
        curated: list[dict[str, Any]] = [
            {
                "idx": 0,
                "title": "NCM Blog: Es besteht allerdings die Sorge, dass kleine und mittlere Unternehmen...",
                "german": "Es besteht allerdings die Sorge, dass kleine und mittlere Unternehmen angreifbar gegenüber Hacking und Überwachung bleiben.",
                "english": "However, there is concern that small and medium-sized companies remain vulnerable to hacking and surveillance.",
            },
            {
                "idx": 42,
                "title": "newstest2014 #42: Das normalerweise eher langweilige Gebiet der Straßenplanung...",
                "german": "Das normalerweise eher langweilige Gebiet der Straßenplanung hat plötzlich eine intensive Debatte mit bunten Allianzen entfacht.",
                "english": "The usually dull arena of highway planning has suddenly spawned intense debate and colorful alliances.",
            },
            {
                "idx": 15,
                "title": "newstest2014 #15: Die Anlage ist mit farbigen LEDs ausgestattet, die so kräftig...",
                "german": "Die Anlage ist mit farbigen LEDs ausgestattet, die so kräftig leuchten, dass die Lichter von den Autofahrern beispielsweise auch bei tiefstehender Sonne gut zu erkennen sind.",
                "english": "The system is fitted with coloured LEDs, which are bright enough that drivers can easily see the lights, even when the sun is low in the sky.",
            },
            {
                "idx": 25,
                "title": "newstest2014 #25: Josef Winkler schreibt sich seit mehr als 30 Jahren...",
                "german": "Josef Winkler schreibt sich seit mehr als 30 Jahren die Nöte seiner Kindheit und Jugend von der Seele.",
                "english": "For more than 30 years, Josef Winkler has been writing from the heart, telling of the hardships of his childhood and youth.",
            },
            {
                "idx": 5,
                "title": "newstest2014 #5: Die Kluser-Ampel sichere sowohl Radfahrer als auch...",
                "german": "Die Kluser-Ampel sichere sowohl Radfahrer als auch Busfahrgäste und die Bergle-Bewohner.",
                "english": "The Kluser lights protect cyclists, as well as those travelling by bus and the residents of Bergle.",
            },
            {
                "idx": 70,
                "title": "newstest2014 #70: Doch die Mehrheit im Repräsentantenhaus verhinderte...",
                "german": "Doch die Mehrheit im Repräsentantenhaus verhinderte den Vorstoß und reagierte damit auf die Bedenken von Abgeordneten aus ländlichen Gebieten.",
                "english": "But the House leadership killed the proposal, acting on concerns of rural lawmakers.",
            },
            {
                "idx": 2,
                "title": "newstest2014 #2: Zwei Anlagen so nah beieinander: Absicht oder Schildbürgerstreich?",
                "german": "Zwei Anlagen so nah beieinander: Absicht oder Schildbürgerstreich?",
                "english": "Two sets of lights so close to one another: intentional or just a silly error?",
            },
            {
                "idx": 18,
                "title": "newstest2014 #18: Arnold erklärte die Technik der neuen Anlage...",
                "german": "Arnold erklärte die Technik der neuen Anlage: Diese ist mit zwei Radarsensoren ausgestattet.",
                "english": "Arnold explained the technology used by the new system: It is fitted with two radar sensors.",
            },
            {
                "idx": 33,
                "title": "newstest2014 #33: Vor allem die Schauspielerinnen kommen bei den...",
                "german": "Vor allem die Schauspielerinnen kommen bei den mitunter etwas fragwürdigen szenischen Umsetzungen dran.",
                "english": "In particular, the actresses play a major role in the sometimes rather dubious staging.",
            },
            {
                "idx": 45,
                "title": "newstest2014 #45: Die amerikanische Bürgerrechtsvereinigung (ACLU)...",
                "german": "Die amerikanische Bürgerrechtsvereinigung (ACLU) ist ebenfalls zutiefst besorgt und äußert eine Reihe von Datenschutzbedenken.",
                "english": "The American Civil Liberties Union is deeply concerned, too, raising a variety of privacy issues.",
            },
            {
                "idx": 110,
                "title": "newstest2014 #110: Zwei Atemschutzträger der Wehr machten sich...",
                "german": "Zwei Atemschutzträger der Wehr machten sich nach der ersten Überprüfung der Sachlage durch Hans Kammerer bereit, das Gebäude zu betreten.",
                "english": "Two fire fighters equipped with respiratory gear prepared to enter the building following the initial inspection of the situation by Hans Kammerer.",
            },
            {
                "idx": 158,
                "title": "newstest2014 #158: Ein wichtiges Wort bei der historischen Schulmauersanierung...",
                "german": "Ein wichtiges Wort bei der historischen Schulmauersanierung, die sogar schon für Filmaufnahmen benutzt wurde, wird das Landesdenkmalamt mitsprechen.",
                "english": "The Regional Memorial Authority will have a major say in the historic school wall renovation, which has even been used for filming.",
            },
            {
                "idx": 180,
                "title": "newstest2014 #180: Auf mexikanischer Seite liegt der Zugang in einem Gebäude...",
                "german": "Auf mexikanischer Seite liegt der Zugang in einem Gebäude, das 80 Meter von der Grenze entfernt ist.",
                "english": "On the Mexican side, the entrance is located in a building located 80 metres from the border.",
            },
            {
                "idx": 240,
                "title": "newstest2014 #240: Die Untersuchung kam zu dem Ergebnis, dass nicht auszuschließen...",
                "german": "Die Untersuchung kam zu dem Ergebnis, dass nicht auszuschließen sei, dass die Neigungsverhältnisse der Straße dazu führen könnten, dass längere Fahrzeuge aufsitzen.",
                "english": "The investigation came to the conclusion that it could not be ruled out that the inclination of the road could result in longer vehicles becoming stuck.",
            },
            {
                "idx": 420,
                "title": "newstest2014 #420: Das geschieht während des gesamten Flugprogramms.",
                "german": "Das geschieht während des gesamten Flugprogramms.",
                "english": "That will happen all through the flight program.",
            },
            {
                "idx": 500,
                "title": "newstest2014 #500: Anwälte müssen die höchsten Standards an Integrität...",
                "german": "Anwälte müssen die höchsten Standards an Integrität aufrechterhalten und in der Öffentlichkeit für Vertrauen und Zuversicht sorgen.",
                "english": "Solicitors should uphold the highest standards of integrity and should instil trust and confidence in the public.",
            },
            {
                "idx": 610,
                "title": "newstest2014 #610: Helfer können Eltern, Großeltern, Freunde, Vereine...",
                "german": "Helfer können Eltern, Großeltern, Freunde, Vereine und natürlich die Erzieher und Kinder selbst sein.",
                "english": "Helpers can include parents, grandparents, friends, organisations and, of course, the teachers and children themselves.",
            },
            {
                "idx": 720,
                "title": "newstest2014 #720: Vegane Ernährung erfordert pflanzliche Alternativen...",
                "german": "Vegane Ernährung erfordert pflanzliche Alternativen zu Eiern, Milch und Milchprodukten.",
                "english": "Vegan nutrition promotes vegetable alternatives to eggs, milk and dairy products.",
            },
            {
                "idx": 1200,
                "title": "newstest2014 #1200: „So funktioniert das nicht“, sagt Hasso Plattner...",
                "german": "„So funktioniert das nicht“, sagt Hasso Plattner, Vorsitzender des deutschen Softwareherstellers SAP.",
                "english": '"That\'s not the way," Hasso Plattner, chairman of German business software company SAP, says.',
            },
            {
                "idx": 1350,
                "title": "newstest2014 #1350: Das ist kein Kampf, zu dem man kleine Kinder...",
                "german": "Das ist kein Kampf, zu dem man kleine Kinder zu diesem Zeitpunkt zwingen sollte.",
                "english": "That is not a battle young children should have to take up at this point.",
            },
            {
                "idx": 1500,
                "title": "newstest2014 #1500: Auf der Strecke kann die Mail über etliche andere Server...",
                "german": "Auf der Strecke kann die Mail über etliche andere Server im Internet laufen.",
                "english": "En route, the mail can pass through any number of other servers on the Internet.",
            },
        ]
        presets = list(curated)
        seen_idx = {p["idx"] for p in curated}
        src_path = self.data_dir / "sources.pickle"
        ref_path = self.data_dir / "reference_translations.pickle"
        if src_path.exists() and ref_path.exists():
            with open(src_path, "rb") as f:
                sources = pickle.load(f)
            with open(ref_path, "rb") as f:
                refs = pickle.load(f)
            cand_idxs = [1, 2, 10, 55, 90, 110, 140, 180, 220, 260, 310, 380]
            for idx in cand_idxs:
                if idx not in seen_idx and idx < len(sources) and idx < len(refs):
                    de = str(sources[idx]).strip()
                    en = str(refs[idx]).strip()
                    short_de = de[:66] + ("..." if len(de) > 66 else "")
                    presets.append({
                        "idx": idx,
                        "title": f"newstest2014 #{idx}: {short_de}",
                        "german": de,
                        "english": en,
                    })
        return presets

    def _load_tier1_json(self) -> list[dict[str, Any]]:
        p = self.ckpt_dir / "tier1_omp_probe_wmt14_n300_results.json"
        if not p.exists():
            return []
        try:
            raw = json.loads(p.read_text())
            out = []
            for row in raw:
                out.append({
                    "level_idx": int(row["level_idx"]),
                    "level_len": int(row["level_len"]),
                    "rel_mse_1nn": round(float(row["1nn"]["rel_mse"]), 4),
                    "rel_mse_s1": round(float(row["omp_s1"]["rel_mse"]), 4),
                    "rel_mse_s2": round(float(row["omp_s2"]["rel_mse"]), 4),
                    "rel_mse_s4": round(float(row["omp_s4"]["rel_mse"]), 4),
                    "util_1nn": round(float(row["1nn"]["utilization"]) * 100.0, 1),
                    "util_s4": round(float(row["omp_s4"]["utilization"]) * 100.0, 1),
                })
            return out
        except Exception:
            logger.warning("Failed to parse WMT14 Tier-1 probe summary %s", p, exc_info=True)
            return []

    def _ensure_official_loaded(self) -> float:
        if self.official_loaded:
            return 0.0
        if not self.official_available:
            raise RuntimeError("Official pretrained WMT14 checkpoints are not available in artifacts/wmt14/.")
        t0 = time.perf_counter()
        cfg = OmegaConf.load(ROOT / "config" / "eval" / "wmt14.yaml")
        cfg.tokenizer.vqvae.checkpoint_path = str(self.art_dir / "tokenizer.pt")
        dev = _pick_demo_device()
        tok = VQVAETokenizer.from_config(cfg.tokenizer)
        codec = tok.vqvae.to(dev).eval()
        for p in codec.parameters():
            p.requires_grad_(False)
        model = NextConceptTransformer(vqvae_local=codec, config=cfg.model).to(dev).eval()
        ckpt = torch.load(self.art_dir / "generator.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"], strict=True)
        for p in model.parameters():
            p.requires_grad_(False)

        self._official_cfg = cfg
        self._official_codec = codec
        self._official_model = model
        self._official_pre = tok.pre_tokenizer
        self._official_device = dev
        self.official_device_name = str(dev)
        self.official_loaded = True
        return round((time.perf_counter() - t0) * 1000.0, 1)

    @staticmethod
    def _sync_device(dev: torch.device) -> None:
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def _run_tier1_omp_probe(self, english_text: str) -> dict[str, Any]:
        """Compare frozen 1-NN vs. frozen Cholesky-OMP (s=1,2,4) on the official 144M WMT14 VQ-VAE."""
        codec = self._official_codec
        vq = codec.vq
        pre = self._official_pre
        dev = self._official_device
        eos_id = pre.eos_token_id
        pad_id = pre.pad_token_id
        ctx_len = int(self._official_cfg.tokenizer.vqvae.context_length)
        levels = [int(lv) for lv in vq.levels]
        num_levels = len(levels)
        L = levels[-1]

        raw_ids = pre.encode(english_text.strip())[:ctx_len]
        real_len = len(raw_ids)
        if real_len == 0:
            return {"levels": [], "mean_rel_mse_1nn": 0.0, "mean_rel_mse_s4": 0.0, "mse_drop_pct": 0.0}
        padded = raw_ids + [pad_id] * (ctx_len - real_len)
        x_tok = torch.tensor([padded], dtype=torch.long, device=dev)
        z = codec.encode_z(x_tok).float()

        # Pre-populate OMP modules before timing so one-time initialization is excluded.
        for i in range(num_levels):
            emb_w = vq.embeddings[i].weight.float()
            V_i, C = emb_w.shape
            D_norm = None
            for s_val in (1, 2, 4):
                if (i, s_val) not in self._official_omp_cache:
                    if D_norm is None:
                        D_norm = F.normalize(emb_w, p=2, dim=-1)
                    omp = BatchedCholeskyOMP(num_atoms=V_i, dim=C, sparsity=s_val, eps=1e-4, signed=False).to(dev)
                    omp.dictionary.data.copy_(D_norm)
                    omp.eval()
                    self._official_omp_cache[(i, s_val)] = omp

        def _dec(ids_list: list[int]) -> str:
            return pre.decode([t for t in ids_list if t not in (eos_id, pad_id)], skip_special_tokens=True)

        z_rest = z.clone()
        z_hat_1nn = torch.zeros_like(z)
        z_rest_s4 = z.clone()
        z_hat_s4 = torch.zeros_like(z)
        per_level = []
        cum_ms_1nn = 0.0
        cum_ms_s4 = 0.0
        cum_positions = 0

        for i, level in enumerate(levels):
            emb_w = vq.embeddings[i].weight.float()
            _, C = emb_w.shape
            cum_positions += level

            # Timed 1-NN cascade step
            self._sync_device(dev)
            t_nn = time.perf_counter()
            flat_in = vq._down_for_quant(z_rest, i, level) if i != num_levels - 1 else z_rest
            cond = vq._align_cond(z_hat_1nn, i, level)
            flat_in_itad = vq._itad_forward(flat_in, cond, i)
            u_flat = flat_in_itad.reshape(-1, C)
            dists = vq._distances(u_flat, emb_w, i)
            idx_1nn = torch.argmin(dists, dim=1)
            q_1nn = emb_w[idx_1nn]
            q_blc = vq._itad_inverse(q_1nn.view(1, level, C), cond, i)
            quant_1nn = vq._up_to_full(q_blc, i, L) if i != num_levels - 1 else q_blc
            quant_1nn = vq._apply_quant_resi(quant_1nn, i)
            z_hat_1nn = z_hat_1nn + quant_1nn
            z_rest = z_rest - quant_1nn
            self._sync_device(dev)
            ms_1nn = (time.perf_counter() - t_nn) * 1000.0
            cum_ms_1nn += ms_1nn

            # Timed 4-Atom OMP cascade step
            self._sync_device(dev)
            t_s4 = time.perf_counter()
            flat_s4 = vq._down_for_quant(z_rest_s4, i, level) if i != num_levels - 1 else z_rest_s4
            cond_s4 = vq._align_cond(z_hat_s4, i, level)
            flat_s4_itad = vq._itad_forward(flat_s4, cond_s4, i)
            u_hat_s4_casc, _, _ = self._official_omp_cache[(i, 4)](flat_s4_itad)
            q_s4_blc = vq._itad_inverse(u_hat_s4_casc, cond_s4, i)
            quant_s4 = vq._up_to_full(q_s4_blc, i, L) if i != num_levels - 1 else q_s4_blc
            quant_s4 = vq._apply_quant_resi(quant_s4, i)
            z_hat_s4 = z_hat_s4 + quant_s4
            z_rest_s4 = z_rest_s4 - quant_s4
            self._sync_device(dev)
            ms_s4 = (time.perf_counter() - t_s4) * 1000.0
            cum_ms_s4 += ms_s4

            # Untimed per-level relative MSE comparison on the shared residual input
            u_norm_sq = (u_flat ** 2).mean().clamp(min=1e-12)
            rel_1nn = float(((u_flat - q_1nn) ** 2).mean() / u_norm_sq)
            rel_omp = {}
            for s_val in (1, 2, 4):
                u_hat_s, _, _ = self._official_omp_cache[(i, s_val)](flat_in_itad)
                rel_omp[s_val] = float(((u_flat - u_hat_s.reshape(-1, C)) ** 2).mean() / u_norm_sq)

            pred_1nn_lvl = codec.decoder(z_hat_1nn).argmax(-1)[0, :real_len].tolist()
            pred_s4_lvl = codec.decoder(z_hat_s4).argmax(-1)[0, :real_len].tolist()
            acc_1nn_lvl = sum(a == b for a, b in zip(raw_ids, pred_1nn_lvl)) / max(real_len, 1)
            acc_s4_lvl = sum(a == b for a, b in zip(raw_ids, pred_s4_lvl)) / max(real_len, 1)

            per_level.append({
                "level_idx": i,
                "level_len": int(level),
                "cum_positions": int(cum_positions),
                "rel_mse_1nn": round(rel_1nn, 4),
                "rel_mse_s1": round(rel_omp[1], 4),
                "rel_mse_s2": round(rel_omp[2], 4),
                "rel_mse_s4": round(rel_omp[4], 4),
                "drop_s4_pct": round((1.0 - rel_omp[4] / max(rel_1nn, 1e-8)) * 100.0, 1),
                "acc_1nn_pct": round(acc_1nn_lvl * 100.0, 1),
                "acc_s4_pct": round(acc_s4_lvl * 100.0, 1),
                "ms_1nn": round(ms_1nn, 2),
                "ms_s4": round(ms_s4, 2),
                "cum_ms_1nn": round(cum_ms_1nn, 1),
                "cum_ms_s4": round(cum_ms_s4, 1),
                "text_1nn": _dec(pred_1nn_lvl),
                "text_s4": _dec(pred_s4_lvl),
            })

        mean_1nn = sum(r["rel_mse_1nn"] for r in per_level) / len(per_level)
        mean_s4 = sum(r["rel_mse_s4"] for r in per_level) / len(per_level)
        idx_100_1nn = next((i for i, r in enumerate(per_level) if r["acc_1nn_pct"] >= 99.9), num_levels - 1)
        idx_100_s4 = next((i for i, r in enumerate(per_level) if r["acc_s4_pct"] >= 99.9), num_levels - 1)
        return {
            "target_text": _dec(raw_ids),
            "n_tokens": real_len,
            "levels": per_level,
            "mean_rel_mse_1nn": round(mean_1nn, 4),
            "mean_rel_mse_s4": round(mean_s4, 4),
            "mse_drop_pct": round((1.0 - mean_s4 / max(mean_1nn, 1e-8)) * 100.0, 1),
            "acc_1nn_pct": per_level[-1]["acc_1nn_pct"],
            "acc_s4_pct": per_level[-1]["acc_s4_pct"],
            "text_1nn": per_level[-1]["text_1nn"],
            "text_s4": per_level[-1]["text_s4"],
            "first_100_1nn": idx_100_1nn,
            "first_100_s4": idx_100_s4,
            "elapsed_1nn_ms": per_level[idx_100_1nn]["cum_ms_1nn"],
            "elapsed_s4_ms": per_level[idx_100_s4]["cum_ms_s4"],
            "total_1nn_ms": per_level[-1]["cum_ms_1nn"],
            "total_s4_ms": per_level[-1]["cum_ms_s4"],
            "positions_1nn": per_level[idx_100_1nn]["cum_positions"],
            "positions_s4": per_level[idx_100_s4]["cum_positions"],
            "total_positions": int(cum_positions),
        }

    @torch.inference_mode()
    def translate(
        self,
        german: str,
        reference: str = "",
        temperature: float = 0.85,
        top_k: int = 1,
        soft_decisions: bool = True,
        seed: int = 42,
        run_omp_probe: bool = True,
    ) -> dict[str, Any]:
        if not german.strip():
            raise ValueError("German source text must not be empty.")
        with _MPS_LOCK:
            first_load_ms = self._ensure_official_loaded()
            pre = self._official_pre
            codec = self._official_codec
            model = self._official_model
            dev = self._official_device
            self._sync_device(dev)
            t0 = time.perf_counter()
            pad_id = pre.pad_token_id
            eos_id = pre.eos_token_id
            prefix_len = int(self._official_cfg.model.prefix_len)
            levels = [int(l) for l in codec.vq.levels]

            src_ids = pre.encode(german.strip())[:prefix_len]
            n_src_tokens = len(src_ids)
            if n_src_tokens == 0:
                raise ValueError("German source text encoded to zero tokens.")
            padded = src_ids + [pad_id] * (prefix_len - n_src_tokens)
            prefix = torch.tensor([padded], dtype=torch.long, device=dev)

            torch.manual_seed(int(seed))
            temperature = float(max(0.0, min(temperature, 1.5)))
            top_k = int(max(0, min(top_k, 100)))
            soft = bool(soft_decisions)
            # top_p=1.0 disables nucleus pruning so top_k>1 actually samples in hard mode
            # (and top_k=0 performs unrestricted sampling); soft_temperature stays >=0.05.
            _, latents = model.generate(
                None,
                prefix,
                temperature=temperature,
                top_k=top_k,
                top_p=1.0,
                cfg_scale=0.0,
                cfg_null_eos=eos_id,
                soft_decisions=soft,
                soft_temperature=max(0.05, temperature) if soft else 1.0,
                use_kv_cache=True,
                return_latent=True,
                return_trajectory=True,
            )

            level_texts: list[str] = []
            for lvl_i in range(len(levels)):
                out_ids = codec.decoder(latents[:, lvl_i]).argmax(-1)[0].tolist()
                if eos_id in out_ids:
                    out_ids = out_ids[: out_ids.index(eos_id)]
                txt = pre.decode([t for t in out_ids if t not in (eos_id, pad_id)], skip_special_tokens=True)
                level_texts.append(txt)

            final_text = level_texts[-1]
            ref_clean = reference.strip()
            level_bleus = [_sentence_bleu4(ref_clean, lt) for lt in level_texts] if ref_clean else [None] * len(level_texts)
            bleu4 = level_bleus[-1] if ref_clean else None
            self._sync_device(dev)
            translate_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            probe = None
            if run_omp_probe:
                probe_target = final_text or ref_clean
                probe = self._run_tier1_omp_probe(probe_target)

            return {
                "elapsed_ms": translate_ms,
                "first_load_ms": first_load_ms,
                "device": self.official_device_name,
                "n_src_tokens": n_src_tokens,
                "levels": levels,
                "level_texts": level_texts,
                "level_bleus": level_bleus,
                "translation": final_text,
                "bleu4": bleu4,
                "soft_decisions": soft,
                "temperature": temperature,
                "top_k": top_k,
                "omp_probe": probe,
            }

    def _load_fren_v2_test_pool(self) -> list[tuple[int, str, str]]:
        refs_path = self.fren_v2_dir / "newstest2014_fren_refs.json"
        if not refs_path.exists():
            return []
        try:
            raw = json.loads(refs_path.read_text())
            srcs = raw.get("test_sources") or []
            refs = raw.get("test_references") or []
            pool: list[tuple[int, str, str]] = []
            for idx, (fr, en) in enumerate(zip(srcs, refs)):
                fr_s = str(fr).strip()
                en_s = str(en).strip()
                if fr_s:
                    pool.append((idx, fr_s, en_s))
            return pool
        except Exception:
            logger.warning("Failed to load WMT14 Fr->En newstest2014 pool %s", refs_path, exc_info=True)
            return []

    def random_fren_v2_example(self) -> dict[str, Any]:
        if self._fren_v2_test_pool:
            idx, fr, en = random.choice(self._fren_v2_test_pool)
            short_fr = fr[:64] + ("..." if len(fr) > 64 else "")
            return {
                "idx": idx,
                "total": len(self._fren_v2_test_pool),
                "title": f"newstest2014 #{idx}: {short_fr}",
                "french": fr,
                "english": en,
            }
        p = random.choice(self.fren_v2_presets)
        return {
            "idx": int(p["idx"]),
            "total": len(self.fren_v2_presets),
            "title": str(p["title"]),
            "french": str(p["french"]),
            "english": str(p["english"]),
        }

    def _load_fren_v2_presets(self) -> list[dict[str, Any]]:
        return [
            {
                "idx": 9,
                "title": "newstest2014 #9: L'American Civil Liberties Union est elle aussi très préoccupée...",
                "french": "L'American Civil Liberties Union est elle aussi très préoccupée et exprime son inquiétude concernant la protection de la vie privée.",
                "english": "The American Civil Liberties Union is deeply concerned, too, raising a variety of privacy issues.",
            },
            {
                "idx": 6,
                "title": "newstest2014 #6: Le secteur généralement sans intérêt de la planification...",
                "french": "Le secteur généralement sans intérêt de la planification des grands axes a soudain provoqué un débat fort animé et des alliances mouvementées.",
                "english": "The usually dull arena of highway planning has suddenly spawned intense debate and colorful alliances.",
            },
            {
                "idx": 10,
                "title": "newstest2014 #10: Et tandis que les membres du Congrès n'arrivent pas...",
                "french": "Et tandis que les membres du Congrès n'arrivent pas à se mettre d'accord pour savoir s'il faut continuer, plusieurs États n'ont pas attendu.",
                "english": "And while Congress can't agree on whether to proceed, several states are not waiting.",
            },
            {
                "idx": 15,
                "title": "newstest2014 #15: Il va y avoir du changement dans la façon dont nous payons...",
                "french": "Il va y avoir du changement dans la façon dont nous payons ces taxes.",
                "english": "There is going to be a change in how we pay these taxes.",
            },
            {
                "idx": 20,
                "title": "newstest2014 #20: La taxe fédérale elle-même, qui est de 18,4 cents...",
                "french": "La taxe fédérale elle-même, qui est de 18,4 cents par gallon, n'a pas augmenté depuis 20 ans.",
                "english": "The federal tax itself, 18.4 cents per gallon, hasn't gone up in 20 years.",
            },
            {
                "idx": 42,
                "title": "newstest2014 #42: Le concept n'est pas un succès universel.",
                "french": "Le concept n'est pas un succès universel.",
                "english": "The concept is not a universal hit.",
            },
            {
                "idx": 50,
                "title": "newstest2014 #50: La recherche de cette technologie a amené certaines agences...",
                "french": "La recherche de cette technologie a amené certaines agences d'État à faire appel à une petite start-up de Californie du nom de True Mileage.",
                "english": "The hunt for that technology has led some state agencies to a small California startup called True Mileage.",
            },
            {
                "idx": 90,
                "title": "newstest2014 #90: Space Oddity, à côté, était beaucoup plus grave.",
                "french": "Space Oddity, à côté, était beaucoup plus grave.",
                "english": "Space Oddity, by comparison, was much more solemn.",
            },
            {
                "idx": 135,
                "title": "newstest2014 #135: M. Snowden a écrit dans sa lettre qu'il avait fait l'objet...",
                "french": "M. Snowden a écrit dans sa lettre qu'il avait fait l'objet d'une campagne de persécution « grave et soutenue » qui l'avait forcé à quitter son pays.",
                "english": 'Mr Snowden said in his letter that he had faced a "severe and sustained" campaign of persecution that forced him from his home.',
            },
            {
                "idx": 180,
                "title": "newstest2014 #180: Frontier Airlines envisage de faire payer jusqu'à 100 $...",
                "french": "Frontier Airlines envisage de faire payer jusqu'à 100 $ aux passagers qui transportent des bagages à main sur ses vols.",
                "english": "Frontier Airlines plans to charge up to $100 for passengers to store carry-on luggage on board their flight.",
            },
            {
                "idx": 225,
                "title": "newstest2014 #225: Les allégations selon lesquelles la panne était due à une attaque...",
                "french": "Les allégations selon lesquelles la panne était due à une attaque de déni de service distribué [DSD] sont fausses.",
                "english": "Claims that the outage was caused by a distributed denial of service [DDoS] attack are not true.",
            },
            {
                "idx": 250,
                "title": "newstest2014 #250: Arnaud Montebourg, ministre du redressement productif...",
                "french": "Arnaud Montebourg, ministre du redressement productif, l'avait déjà annoncé, lundi 21 octobre.",
                "english": "Arnaud Montebourg, Minister of Industrial Recovery, had already announced this on Monday October 21.",
            },
            {
                "idx": 270,
                "title": "newstest2014 #270: Maintenant, imaginons que Titan achète à Goodyear...",
                "french": "Maintenant, imaginons que Titan achète à Goodyear l'usine fermée.",
                "english": "Now, let's imagine that Titan buys a closed factory from Goodyear.",
            },
            {
                "idx": 300,
                "title": "newstest2014 #300: Les dirigeants ont également rassurés les analystes...",
                "french": "Les dirigeants ont également rassurés les analystes et les médias jeudi en leur indiquant que le programme avançait conformément au calendrier.",
                "english": "Executives also reassured analysts and media on Thursday the program was progressing according to schedule.",
            },
            {
                "idx": 315,
                "title": "newstest2014 #315: Le retard dans la division Aéronautique représentait 32,9 Md$...",
                "french": "Le retard dans la division Aéronautique représentait 32,9 Md$ au 30 septembre, chiffre inchangé par rapport au 31 décembre de l'année précédente.",
                "english": "The backlog in the aerospace division was $32.9 billion as of September 30, unchanged from December 31.",
            },
            {
                "idx": 360,
                "title": "newstest2014 #360: Ils peuvent ainsi acquérir un écouteur, un chargeur...",
                "french": "Ils peuvent ainsi acquérir un écouteur, un chargeur ou bien encore un étui de rangement.",
                "english": "It means they can now get headphones, a charger or even a storage case.",
            },
            {
                "idx": 495,
                "title": "newstest2014 #495: Il a entravé l'enquête de la police autant qu'il a pu...",
                "french": "Il a entravé l'enquête de la police autant qu'il a pu pour lui permettre de poursuivre ses activités criminelles.",
                "english": "He thwarted the police's investigation as much as possible to enable them to continue in their criminal activities.",
            },
            {
                "idx": 765,
                "title": "newstest2014 #765: La Commission sénatoriale du renseignement a approuvé...",
                "french": "Dans ce contexte, la Commission sénatoriale du renseignement a approuvé jeudi un renforcement des contrôles sur les programmes gouvernementaux de surveillance mais a autorisé leur poursuite.",
                "english": "In this regard, the Senate Intelligence Committee approved strengthening of the controls on government surveillance programmes on Thursday, but still authorised them to proceed.",
            },
            {
                "idx": 810,
                "title": "newstest2014 #810: Omar Sultuane, un manifestant, a dit que les gens...",
                "french": "Omar Sultuane, un manifestant, a dit que les gens voulaient seulement de la stabilité.",
                "english": "Omar Sultuane, a demonstrator, said people just wanted stability.",
            },
            {
                "idx": 855,
                "title": "newstest2014 #855: Anne Hidalgo, candidate socialiste à la mairie de Paris...",
                "french": "Anne Hidalgo, candidate socialiste à la mairie de Paris doit y assister, et expliquera ensuite, lors d'une conférence de presse ses propositions en matière de funéraire.",
                "english": "Anne Hidalgo, socialist candidate for Paris mayorship, is expected to attend and will later explain her proposals on funerary matters at a press conference.",
            },
            {
                "idx": 900,
                "title": "newstest2014 #900: Les flammes se sont déclarées dans une maison...",
                "french": "Les flammes se sont déclarées dans une maison de trois logements répartis sur quatre étages située derrière la cour du Séminaire de Québec.",
                "english": "The fire started in a three-apartment house on four floors, situated behind the yard of the Quebec Seminary.",
            },
            {
                "idx": 1125,
                "title": "newstest2014 #1125: Stage Entertainment popularise des comédies musicales...",
                "french": "Stage Entertainment popularise des comédies musicales anglo-saxonnes de variété en les adaptant en français.",
                "english": "Stage Entertainment popularizes variety English musicals by adapting them into French.",
            },
            {
                "idx": 1350,
                "title": "newstest2014 #1350: Vous n'avez pas à vous précipiter pour une intervention...",
                "french": "Vous n'avez pas à vous précipiter pour une intervention chirurgicale qui est irréversible.",
                "english": "We don't have to rush into surgery that is irreversible.",
            },
            {
                "idx": 1395,
                "title": "newstest2014 #1395: Il en a eu l'idée après avoir lu une étude sur les méduses...",
                "french": "Il en a eu l'idée après avoir lu une étude sur les méduses et a convaincu des scientifiques chinois de recréer chimiquement la protéine brillante.",
                "english": "He came up with the idea after reading a research paper on jellyfish and convinced scientists in China to chemically recreate the glowing protein.",
            },
            {
                "idx": 1530,
                "title": "newstest2014 #1530: Il y a toujours eu une opposition nationale au projet...",
                "french": "Il y a toujours eu une opposition nationale au projet de création d'une Europe fédérale.",
                "english": "There has always been domestic opposition to the plan to create a federal Europe.",
            },
            {
                "idx": 1710,
                "title": "newstest2014 #1710: Le virus infecte de manière sélective les cellules du foie...",
                "french": "Le virus infecte de manière sélective les cellules du foie, qui commence alors à produire un flux régulier d'anticorps.",
                "english": "The virus selectively infects liver cells, which then start to make a steady stream of the antibodies.",
            },
            {
                "idx": 1935,
                "title": "newstest2014 #1935: FAA : Les passagers aériens peuvent désormais utiliser...",
                "french": "FAA : Les passagers aériens peuvent désormais utiliser des gadgets à bord des avions (mais pas passer un appel avec leur téléphone portable)",
                "english": "FAA: Air passengers can now use gadgets on planes (but not make cell phone calls)",
            },
            {
                "idx": 2025,
                "title": "newstest2014 #2025: Gazprom a indiqué que la construction devrait démarrer...",
                "french": "Gazprom a indiqué que la construction devrait démarrer dans d'autres pays situés en aval d'ici la fin de l'année.",
                "english": "Gazprom said construction should begin in other downstream countries by year's end.",
            },
            {
                "idx": 2205,
                "title": "newstest2014 #2205: NEC propose ainsi la reconnaissance de VIP...",
                "french": "NEC propose ainsi la reconnaissance de VIP à l'entrée d'un hôtel ou d'un magasin.",
                "english": "NEC is therefore proposing VIP recognition at the entrance of a hotel or store.",
            },
            {
                "idx": 2425,
                "title": "newstest2014 #2425: Les banques épluchent les messages instantanés...",
                "french": "Les banques épluchent les messages instantanés et les emails envoyés depuis des années pour trouver des cas d'actes répréhensibles.",
                "english": 'Banks are scouring through years" worth of instant messages and emails to search for instances of wrongdoing.',
            },
            {
                "idx": 2590,
                "title": "newstest2014 #2590: Plusieurs traders ont rapporté que l'action Renault...",
                "french": 'Plusieurs traders ont rapporté que l\'action Renault était affectée ce matin par le "warning".',
                "english": "Several traders reported that Renault shares had been affected by the warning this morning.",
            },
            {
                "idx": 2920,
                "title": "newstest2014 #2920: Il est probable qu'il aura un autre casque spécial dimanche...",
                "french": "Il est probable qu'il aura un autre casque spécial dimanche, pour la course, destiné à marquer son 4e titre mondial consécutif.",
                "english": "He will probably have another special helmet for the race on Sunday designed to mark his fourth consecutive world title.",
            },
        ]

    def _ensure_fren_v2_loaded(self, variant: str = "k7_s4") -> tuple[dict[str, Any], float]:
        if variant in self._fren_v2_models:
            return self._fren_v2_models[variant], 0.0
        # Backward-compat hook for tests that wire legacy single-model mocks directly.
        if self.fren_v2_loaded and self._fren_v2_meta and variant not in self.fren_v2_variants:
            return {
                "s1": self._fren_v2_s1,
                "gen": self._fren_v2_gen,
                "dicts": self._fren_v2_dicts,
                "eos_id": self._fren_v2_eos_id,
                "pad_id": self._fren_v2_pad_id,
                "device": self._fren_v2_device,
                "meta": self._fren_v2_meta,
            }, 0.0
        if not self.fren_v2_available or variant not in self.fren_v2_variants:
            raise RuntimeError(f"WMT14 Fr->En v2 variant {variant!r} checkpoints are not available in {self.fren_v2_dir}.")
        t0 = time.perf_counter()
        dev = _pick_demo_device()
        if self._fren_v2_tok is None:
            tok, eos_id, pad_id = get_qwen_tokenizer()
            self._fren_v2_tok = tok
            self._fren_v2_eos_id = int(eos_id)
            self._fren_v2_pad_id = int(pad_id)
        s1, _ = load_fren_v2_stage1(str(self.fren_v2_dir / f"stage1_{variant}.pt"), dev)
        dicts_norm = get_normalized_dicts(s1.vq)
        ckpt = torch.load(self.fren_v2_dir / f"stage2_v2_{variant}.pt", map_location="cpu", weights_only=False)
        codebook_v = ckpt.get("codebook_vs", int(ckpt["codebook_v"]))
        gen = WMT14OptionAGenerator(
            in_vocab_size=int(ckpt["in_vocab_size"]),
            vqvae_embed_dim=int(s1.embed_dim),
            levels=list(ckpt["levels"]),
            level_kinds=list(ckpt["level_kinds"]),
            codebook_v=codebook_v,
            sparsity=int(ckpt["sparsity"]),
            head_mode=str(ckpt["head_mode"]),
            prefix_len=int(ckpt["prefix_len"]),
            n_embd=int(ckpt["n_embd"]),
            n_layer=int(ckpt["n_layer"]),
            n_head=int(ckpt["n_head"]),
            dropout=0.0,
        ).to(dev)
        gen.load_state_dict(ckpt["state_dict"], strict=True)
        gen.eval()
        for p in gen.parameters():
            p.requires_grad_(False)

        bundle = {
            "s1": s1,
            "gen": gen,
            "dicts": dicts_norm,
            "eos_id": int(ckpt.get("eos_id", self._fren_v2_eos_id)),
            "pad_id": int(ckpt.get("pad_id", self._fren_v2_pad_id)),
            "device": dev,
            "meta": {
                "variant": variant,
                "levels": [int(lv) for lv in ckpt["levels"]],
                "level_kinds": list(ckpt["level_kinds"]),
                "sparsity": int(ckpt["sparsity"]),
                "coherence_thresh": float(ckpt.get("coherence_thresh", 0.60)),
                "prefix_len": int(ckpt["prefix_len"]),
                "steps": int(ckpt.get("steps", 50000)),
                "total_params": int(ckpt.get("total_params", 0)),
                "non_emb_params": int(ckpt.get("non_emb_params", 0)),
            },
        }
        self._fren_v2_models[variant] = bundle
        self.fren_v2_device_name = str(dev)
        self.fren_v2_loaded = True
        return bundle, round((time.perf_counter() - t0) * 1000.0, 1)

    def _run_fren_v2_single(
        self,
        variant: str,
        french: str,
        ref_clean: str,
        decode_mode: str,
        soft_ema: bool,
        soft_omp: bool,
        hard_l0: bool,
        soft_ema_temp: float | None,
        soft_omp_temp: float | None,
        cfg_scale: float,
        ctc_dedup: bool = True,
    ) -> dict[str, Any]:
        bundle, first_load_ms = self._ensure_fren_v2_loaded(variant)
        dev = bundle["device"]
        tok = self._fren_v2_tok
        s1 = bundle["s1"]
        gen = bundle["gen"]
        eos_id = bundle["eos_id"]
        pad_id = bundle["pad_id"]
        meta = bundle["meta"]
        prefix_len = int(meta["prefix_len"])
        has_omp = any(k == "omp" for k in meta["level_kinds"])

        # Track 2A optimal zero-training soft temperatures:
        # At CFG=0 (1x speed), k8_s2_v2k peaks at T_ema=0.85 / T_omp=0.70 (+0.32 BLEU, -7.9% PPL).
        # At CFG>0 (which implicitly sharpens logits by 1+w), 1.0 / 0.5 stays optimal.
        if soft_ema_temp is None:
            eff_ema_temp = 0.85 if (variant == "k8_s2_v2k" and cfg_scale == 0.0) else 1.0
        else:
            eff_ema_temp = float(max(0.1, min(soft_ema_temp, 1.5)))
        if soft_omp_temp is None:
            eff_omp_temp = 0.70 if (variant == "k8_s2_v2k" and cfg_scale == 0.0) else 0.5
        else:
            eff_omp_temp = float(max(0.1, min(soft_omp_temp, 1.5)))

        self._sync_device(dev)
        t0 = time.perf_counter()
        src_ids = tok(
            french.strip(),
            add_special_tokens=False,
            truncation=True,
            max_length=prefix_len,
        )["input_ids"]
        n_src_tokens = len(src_ids)
        if n_src_tokens == 0:
            raise ValueError("French source text encoded to zero tokens.")
        padded = src_ids + [pad_id] * (prefix_len - n_src_tokens)
        prefix = torch.tensor([padded], dtype=torch.long)

        _, traj_ids = generate_v2_batch(
            gen,
            s1,
            prefix,
            pad_id,
            dev,
            bundle["dicts"],
            soft_ema=soft_ema,
            soft_ema_temp=eff_ema_temp,
            soft_omp=(soft_omp and has_omp),
            soft_omp_temp=eff_omp_temp,
            coherence_thresh=float(meta["coherence_thresh"]),
            hard_l0=hard_l0,
            cfg_scale=cfg_scale,
            cfg_omp=True,
            eos_id=eos_id,
            return_trajectory=True,
        )

        level_texts = [decode_qwen_ids(tok, step_ids[0], eos_id, pad_id) for step_ids in traj_ids]
        if ctc_dedup and traj_ids:
            dedup_ids = _collapse_adjacent_tokens(traj_ids[-1][0], eos_id=eos_id, pad_id=pad_id)
            level_texts[-1] = decode_qwen_ids(tok, torch.tensor(dedup_ids, dtype=torch.long), eos_id, pad_id)
        final_text = level_texts[-1]
        level_bleus = [_sentence_bleu4(ref_clean, lt) for lt in level_texts] if ref_clean else [None] * len(level_texts)
        bleu4 = level_bleus[-1] if ref_clean else None
        self._sync_device(dev)
        translate_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "variant": variant,
            "elapsed_ms": translate_ms,
            "first_load_ms": first_load_ms,
            "device": self.fren_v2_device_name,
            "n_src_tokens": n_src_tokens,
            "levels": list(meta["levels"]),
            "level_kinds": list(meta["level_kinds"]),
            "sparsity": int(meta["sparsity"]),
            "level_texts": level_texts,
            "level_bleus": level_bleus,
            "translation": final_text,
            "bleu4": bleu4,
            "decode_mode": decode_mode,
            "soft_ema_temp": eff_ema_temp,
            "soft_omp_temp": eff_omp_temp,
            "cfg_scale": cfg_scale,
            "ctc_dedup": bool(ctc_dedup),
            "steps": int(meta["steps"]),
            "total_params_M": round(float(meta["total_params"]) / 1e6, 2),
            "non_emb_params_M": round(float(meta["non_emb_params"]) / 1e6, 2),
        }

    @torch.inference_mode()
    def translate_fren_v2(
        self,
        french: str,
        reference: str = "",
        variant: str = "",
        decode_mode: str = "hard_l0_soft_all",
        soft_ema_temp: float | None = None,
        soft_omp_temp: float | None = None,
        cfg_scale: float = 0.0,
        compare: bool = False,
        ctc_dedup: bool = True,
    ) -> dict[str, Any]:
        if not french.strip():
            raise ValueError("French source text must not be empty.")
        if not variant:
            variant = self.fren_v2_variants[0] if self.fren_v2_variants else "k8_s2_v2k"
        if variant not in ("k7_s4", "k11_ema", "k8_s2_v2k"):
            raise ValueError(f"Unsupported Fr->En v2 variant: {variant!r}")
        mode_map = {
            "hard_l0_soft_all": (True, True, True),
            "soft_all": (True, True, False),
            "soft_ema": (True, False, False),
            "hard": (False, False, False),
        }
        if decode_mode not in mode_map:
            raise ValueError(f"Unsupported decode_mode: {decode_mode!r}")
        soft_ema, soft_omp, hard_l0 = mode_map[decode_mode]
        cfg_scale = float(max(0.0, min(cfg_scale, 1.5)))
        ref_clean = reference.strip()

        with _MPS_LOCK:
            primary = self._run_fren_v2_single(
                variant, french, ref_clean, decode_mode,
                soft_ema, soft_omp, hard_l0, soft_ema_temp, soft_omp_temp, cfg_scale,
                ctc_dedup=ctc_dedup,
            )
            if compare:
                if variant == "k11_ema":
                    partner = "k8_s2_v2k" if "k8_s2_v2k" in self.fren_v2_variants else "k7_s4"
                else:
                    partner = "k11_ema"
                if partner in self.fren_v2_variants:
                    primary["comparison"] = self._run_fren_v2_single(
                        partner, french, ref_clean, decode_mode,
                        soft_ema, soft_omp, hard_l0, soft_ema_temp, soft_omp_temp, cfg_scale,
                        ctc_dedup=ctc_dedup,
                    )
            return primary

    def domain_reconstruct(self, text: str) -> dict[str, Any]:
        return self.domain.reconstruct(text)

    def domain_perturb(self, text: str, eps: float, seed: int, mode: str) -> dict[str, Any]:
        return self.domain.perturb(text, eps, seed, mode)

    def domain_generate(self, seed: int, temperature: float) -> dict[str, Any]:
        return self.domain.generate(seed, temperature)

    def metadata(self) -> dict[str, Any]:
        fren_summaries = {
            "k8_s2_v2k": {
                "variant": "k8_s2_v2k",
                "label": "SNCM K=8 v3 (6 EMA + 2 OMP s=2, V_omp=2048)",
                "levels": [1, 4, 8, 14, 22, 32, 48, 64],
                "level_kinds": ["ema", "ema", "ema", "ema", "ema", "ema", "omp", "omp"],
                "sparsity": 2,
                "steps": 50000,
                "total_params_M": 173.25,
                "non_emb_params_M": 115.00,
                "bleu_hard": 17.81,
                "bleu_soft_ema": 21.02,
                "bleu_soft_all": 21.25,
                "bleu_lc_soft_all": 21.94,
                "bleu_hard_l0_soft_all": 21.11,
                "bleu_lc_hard_l0_soft_all": 21.80,
                "bleu_soft_all_cfg025": 21.79,
                "bleu_lc_soft_all_cfg025": 22.51,
                "bleu_soft_all_ctc": 21.83,
                "bleu_soft_all_cfg025_ctc": 22.34,
                "bleu_mbr8_cfg025": 22.86,
                "bleu_hard_l0_cfg025": 21.50,
                "bleu_lc_hard_l0_cfg025": 22.26,
                "chrf_soft_all": 48.55,
                "chrf_soft_all_cfg025": 49.19,
                "chrf_hard_l0_soft_all": 48.23,
                "chrf_hard_l0_cfg025": 48.85,
                "rep_pct": 2.4,
                "rep_hard_l0_pct": 2.1,
                "l40s_ms_per_sent": 3.14,
            },
            "k7_s4": {
                "variant": "k7_s4",
                "label": "SNCM K=7 v2 (5 EMA + 2 OMP s=4)",
                "levels": [1, 4, 8, 16, 28, 44, 64],
                "level_kinds": ["ema", "ema", "ema", "ema", "ema", "omp", "omp"],
                "sparsity": 4,
                "steps": 60000,
                "total_params_M": 197.28,
                "non_emb_params_M": 139.04,
                "bleu_hard": 14.84,
                "bleu_soft_all": 16.48,
                "bleu_hard_l0_soft_all": 17.37,
                "bleu_lc_hard_l0_soft_all": 17.89,
                "bleu_hard_l0_cfg05": 17.38,
                "bleu_lc_hard_l0_cfg05": 17.97,
                "chrf_hard_l0_soft_all": 43.84,
                "chrf_hard_l0_cfg05": 44.90,
                "rep_pct": 5.3,
                "l40s_ms_per_sent": 2.83,
            },
            "k11_ema": {
                "variant": "k11_ema",
                "label": "EMA K=11 Baseline (11 EMA)",
                "levels": [1, 4, 8, 14, 20, 26, 32, 40, 48, 56, 64],
                "level_kinds": ["ema"] * 11,
                "sparsity": 1,
                "steps": 50000,
                "total_params_M": 178.55,
                "non_emb_params_M": 120.31,
                "bleu_hard": 17.72,
                "bleu_soft_all": 20.35,
                "bleu_hard_l0_soft_all": 20.96,
                "bleu_lc_hard_l0_soft_all": 21.58,
                "bleu_hard_l0_cfg025": 21.12,
                "bleu_lc_hard_l0_cfg025": 21.79,
                "chrf_hard_l0_soft_all": 47.09,
                "chrf_hard_l0_cfg025": 47.78,
                "rep_pct": 1.8,
                "l40s_ms_per_sent": 4.23,
            },
        }
        primary_key = "k8_s2_v2k" if "k8_s2_v2k" in self.fren_v2_variants else "k7_s4"
        return {
            "official_available": self.official_available,
            "official_loaded": self.official_loaded,
            "official_device": self.official_device_name,
            "fren_v2_available": self.fren_v2_available,
            "fren_v2_loaded": self.fren_v2_loaded,
            "fren_v2_variants": list(self.fren_v2_variants),
            "fren_v2_device": self.fren_v2_device_name,
            "fren_v2_presets": self.fren_v2_presets,
            "fren_v2_test_count": len(self._fren_v2_test_pool) or len(self.fren_v2_presets),
            "fren_v2_summary": fren_summaries[primary_key],
            "fren_v2_summaries": fren_summaries,
            "domain_available": self.domain_available,
            "domain_variants": self.active_domain_specs,
            "presets": self.presets,
            "full_table": WMT14_FULL_TABLE,
            "tier1_n300": self.tier1_n300,
        }


SUDOKU_PRESETS: list[dict[str, Any]] = [
    {
        "title": "Classic Hard #1 (30 clues · −1 lvl saved)",
        "puzzle": "530070000600195000098000060800060003400803001700020006060000280000419005000080079",
        "solution": "534678912672195348198342567859761423426853791713924856961537284287419635345286179",
    },
    {
        "title": "Diabolical #2 (24 clues · −1 lvl saved)",
        "puzzle": "000000907000420180000705026100904000050000040000507009920108000034059000507000000",
        "solution": "462831957795426183381795426173984265659312748248567319926178534834259671517643892",
    },
    {
        "title": "Hard #909 (24 clues)",
        "puzzle": "102009706000801039000000800300000670000000100060080004000000090009000305001407000",
        "solution": "182539746674821539953746821318954672495672183267183954826315497749268315531497268",
    },
    {
        "title": "Expert #808 (25 clues)",
        "puzzle": "890000003000020006043900000002098760060002000000070010100000000087000020300800104",
        "solution": "896751243571423896243986571412398765765142938938675412154239687687514329329867154",
    },
    {
        "title": "Hard #101 (25 clues)",
        "puzzle": "409000002100064000000050069000400000003006870000320600230009000006000005005047000",
        "solution": "469783152152964387387251469691478523523196874874325691238519746746832915915647238",
    },
    {
        "title": "Hard #1010 (25 clues)",
        "puzzle": "003805009000040000108070420094000000500008000000020001010000005045000972000034000",
        "solution": "423815769769342158158976423294153687531768294687429531816297345345681972972534816",
    },
    {
        "title": "Hard #303 (26 clues)",
        "puzzle": "700080064030000000062000009504078026080090015000000700000004000800030040006000092",
        "solution": "751983264938426157462715839514378926387692415629541783293164578875239641146857392",
    },
    {
        "title": "Medium-Hard #404 (27 clues)",
        "puzzle": "090001200300986000107000008700000085000000170060020000203000000900800703001732000",
        "solution": "698571234324986517157243968712394685439658172865127349273469851946815723581732496",
    },
    {
        "title": "Medium #606 (30 clues)",
        "puzzle": "600327000300001040590084000700060000000009001060032090910000000843000009270006430",
        "solution": "684327915327591846591684273759168324432759681168432597916843752843275169275916438",
    },
    {
        "title": "Easy #707 (33 clues)",
        "puzzle": "160000000070200000392560080006700043009012700007030620008047090743000060020000304",
        "solution": "165478239874293516392561487216785943439612758587934621658347192743129865921856374",
    },
    {
        "title": "Impossible #1 — Duplicate 5 in Row 1 (stress test)",
        "puzzle": "535070000600195000098000060800060003400803001700020006060000280000419005000080079",
        "solution": "",
        "impossible": True,
    },
    {
        "title": "Impossible #2 — Zero-Candidate Cell (stress test)",
        "puzzle": "530070000600195000098000060801060003402803001704020006060000280000419005000080079",
        "solution": "",
        "impossible": True,
    },
]


class SudokuRuntime:
    """Lazy-loaded Official Stanford 40M Sudoku-Hard NCM solver + 1-NN vs. 4-Atom OMP probe."""

    def __init__(self, art_dir: Path):
        self.art_dir = art_dir
        self.available = (
            _WMT14_OFFICIAL_DEPS_OK
            and (art_dir / "generator.pt").exists()
            and (art_dir / "tokenizer.pt").exists()
            and (ROOT / "config" / "eval" / "sudoku-hard.yaml").exists()
        )
        self.loaded = False
        self.device_name = str(_pick_demo_device())
        self.presets = list(SUDOKU_PRESETS)
        self._cfg: Any = None
        self._codec: Any = None
        self._model: Any = None
        self._pre: Any = None
        self._device: Any = None
        self._omp_cache: dict[tuple[int, int], Any] = {}

    @staticmethod
    def _sync_device(dev: torch.device) -> None:
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    @staticmethod
    def _normalize_grid81(text: str) -> str:
        cleaned = []
        for ch in str(text or ""):
            if ch in "123456789":
                cleaned.append(ch)
            elif ch in "0._":
                cleaned.append("0")
        grid = "".join(cleaned)
        if len(grid) != 81:
            raise ValueError(f"Sudoku grid must contain exactly 81 cells (digits 1-9 or 0/./_ for blanks); got {len(grid)}.")
        return grid

    @staticmethod
    def _is_valid_sudoku(grid81: str) -> bool:
        if len(grid81) != 81 or any(c not in "123456789" for c in grid81):
            return False
        target = set("123456789")
        for r in range(9):
            if set(grid81[r * 9 : (r + 1) * 9]) != target:
                return False
        for c in range(9):
            if {grid81[r * 9 + c] for r in range(9)} != target:
                return False
        for br in range(0, 9, 3):
            for bc in range(0, 9, 3):
                box = {grid81[(br + dr) * 9 + (bc + dc)] for dr in range(3) for dc in range(3)}
                if box != target:
                    return False
        return True

    @staticmethod
    def _find_conflicts(grid81: str) -> list[int]:
        """Return cell indices participating in duplicate-digit row/col/box conflicts."""
        bad: set[int] = set()
        if len(grid81) != 81:
            return []
        for r in range(9):
            seen: dict[str, int] = {}
            for c in range(9):
                idx = r * 9 + c
                d = grid81[idx]
                if d in "123456789":
                    if d in seen:
                        bad.add(idx)
                        bad.add(seen[d])
                    seen[d] = idx
        for c in range(9):
            seen = {}
            for r in range(9):
                idx = r * 9 + c
                d = grid81[idx]
                if d in "123456789":
                    if d in seen:
                        bad.add(idx)
                        bad.add(seen[d])
                    seen[d] = idx
        for br in range(0, 9, 3):
            for bc in range(0, 9, 3):
                seen = {}
                for dr in range(3):
                    for dc in range(3):
                        idx = (br + dr) * 9 + (bc + dc)
                        d = grid81[idx]
                        if d in "123456789":
                            if d in seen:
                                bad.add(idx)
                                bad.add(seen[d])
                            seen[d] = idx
        return sorted(bad)

    @staticmethod
    def _ids_to_grid81(ids: list[int]) -> str:
        if len(ids) < 89:
            return "0" * 81
        out = []
        for r in range(9):
            for c in range(9):
                v = int(ids[r * 10 + c])
                out.append(str(v) if 1 <= v <= 9 else "0")
        return "".join(out)

    def _ensure_loaded(self) -> float:
        if self.loaded:
            return 0.0
        if not self.available:
            raise RuntimeError("Official Sudoku checkpoints are not available in artifacts/sudoku/hard/.")
        t0 = time.perf_counter()
        cfg = OmegaConf.load(ROOT / "config" / "eval" / "sudoku-hard.yaml")
        cfg.tokenizer.vqvae.checkpoint_path = str(self.art_dir / "tokenizer.pt")
        dev = _pick_demo_device()
        tok = VQVAETokenizer.from_config(cfg.tokenizer)
        codec = tok.vqvae.to(dev).eval()
        for p in codec.parameters():
            p.requires_grad_(False)
        model = NextConceptTransformer(vqvae_local=codec, config=cfg.model).to(dev).eval()
        ckpt = torch.load(self.art_dir / "generator.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"], strict=True)
        for p in model.parameters():
            p.requires_grad_(False)
        self._cfg = cfg
        self._codec = codec
        self._model = model
        self._pre = tok.pre_tokenizer
        self._device = dev
        self.device_name = str(dev)
        self.loaded = True
        return round((time.perf_counter() - t0) * 1000.0, 1)

    @torch.no_grad()
    def _run_omp_probe(self, target_grid81: str) -> dict[str, Any]:
        codec = self._codec
        vq = codec.vq
        pre = self._pre
        dev = self._device
        levels = [int(lv) for lv in vq.levels]
        num_levels = len(levels)
        L = levels[-1]

        sol_rows = "|".join(target_grid81[i : i + 9] for i in range(0, 81, 9))
        sol_ids = pre.encode(sol_rows)
        x_tok = torch.tensor([sol_ids], dtype=torch.long, device=dev)
        z = codec.encode_z(x_tok).float()

        for i in range(num_levels):
            emb_w = vq.embeddings[i].weight.float()
            V_i, C = emb_w.shape
            if (i, 4) not in self._omp_cache:
                D_norm = F.normalize(emb_w, p=2, dim=-1)
                omp = BatchedCholeskyOMP(num_atoms=V_i, dim=C, sparsity=4, eps=1e-4, signed=False).to(dev)
                omp.dictionary.data.copy_(D_norm)
                omp.eval()
                self._omp_cache[(i, 4)] = omp

        z_rest = z.clone()
        z_hat_1nn = torch.zeros_like(z)
        z_rest_s4 = z.clone()
        z_hat_s4 = torch.zeros_like(z)
        per_level = []
        cum_ms_1nn = 0.0
        cum_ms_s4 = 0.0
        cum_positions = 0

        for i, level in enumerate(levels):
            emb_w = vq.embeddings[i].weight.float()
            _, C = emb_w.shape
            cum_positions += level

            self._sync_device(dev)
            t_nn = time.perf_counter()
            flat_in = vq._down_for_quant(z_rest, i, level) if i != num_levels - 1 else z_rest
            cond = vq._align_cond(z_hat_1nn, i, level)
            flat_in_itad = vq._itad_forward(flat_in, cond, i)
            u_flat = flat_in_itad.reshape(-1, C)
            idx_1nn = torch.argmin(vq._distances(u_flat, emb_w, i), dim=1)
            q_1nn = emb_w[idx_1nn]
            q_blc = vq._itad_inverse(q_1nn.view(1, level, C), cond, i)
            quant_1nn = vq._up_to_full(q_blc, i, L) if i != num_levels - 1 else q_blc
            quant_1nn = vq._apply_quant_resi(quant_1nn, i)
            z_hat_1nn = z_hat_1nn + quant_1nn
            z_rest = z_rest - quant_1nn
            self._sync_device(dev)
            ms_1nn = (time.perf_counter() - t_nn) * 1000.0
            cum_ms_1nn += ms_1nn

            self._sync_device(dev)
            t_s4 = time.perf_counter()
            flat_s4 = vq._down_for_quant(z_rest_s4, i, level) if i != num_levels - 1 else z_rest_s4
            cond_s4 = vq._align_cond(z_hat_s4, i, level)
            flat_s4_itad = vq._itad_forward(flat_s4, cond_s4, i)
            if i == 0:
                # Keep the coarse 1-position global anchor as 1-NN (hybrid SNCM) so
                # antipodal OMP weights on the large-norm L0 embedding never push z_hat OOD.
                idx_s4_l0 = torch.argmin(vq._distances(flat_s4_itad.reshape(-1, C), emb_w, i), dim=1)
                u_hat_s4_casc = emb_w[idx_s4_l0].view(1, level, C)
            else:
                u_hat_s4_casc, _, _ = self._omp_cache[(i, 4)](flat_s4_itad)
            q_s4_blc = vq._itad_inverse(u_hat_s4_casc, cond_s4, i)
            quant_s4 = vq._up_to_full(q_s4_blc, i, L) if i != num_levels - 1 else q_s4_blc
            quant_s4 = vq._apply_quant_resi(quant_s4, i)
            z_hat_s4 = z_hat_s4 + quant_s4
            z_rest_s4 = z_rest_s4 - quant_s4
            self._sync_device(dev)
            ms_s4 = (time.perf_counter() - t_s4) * 1000.0
            cum_ms_s4 += ms_s4

            u_norm_sq = (u_flat ** 2).mean().clamp(min=1e-12)
            rel_1nn = float(((u_flat - q_1nn) ** 2).mean() / u_norm_sq)
            if i == 0:
                rel_s4 = rel_1nn
            else:
                u_hat_s4_shared, _, _ = self._omp_cache[(i, 4)](flat_in_itad)
                rel_s4 = float(((u_flat - u_hat_s4_shared.reshape(-1, C)) ** 2).mean() / u_norm_sq)

            pred_1nn = self._ids_to_grid81(codec.decoder(z_hat_1nn).argmax(-1)[0].tolist())
            pred_s4 = self._ids_to_grid81(codec.decoder(z_hat_s4).argmax(-1)[0].tolist())
            cells_1nn = sum(a == b for a, b in zip(target_grid81, pred_1nn))
            cells_s4 = sum(a == b for a, b in zip(target_grid81, pred_s4))

            per_level.append({
                "level_idx": i,
                "level_len": int(level),
                "cum_positions": int(cum_positions),
                "rel_mse_1nn": round(rel_1nn, 4),
                "rel_mse_s4": round(rel_s4, 4),
                "drop_s4_pct": round((1.0 - rel_s4 / max(rel_1nn, 1e-8)) * 100.0, 1),
                "cells_1nn": int(cells_1nn),
                "cells_s4": int(cells_s4),
                "acc_1nn_pct": round(cells_1nn / 81.0 * 100.0, 1),
                "acc_s4_pct": round(cells_s4 / 81.0 * 100.0, 1),
                "ms_1nn": round(ms_1nn, 2),
                "ms_s4": round(ms_s4, 2),
                "cum_ms_1nn": round(cum_ms_1nn, 1),
                "cum_ms_s4": round(cum_ms_s4, 1),
                "grid_1nn": pred_1nn,
                "grid_s4": pred_s4,
            })

        mean_1nn = sum(r["rel_mse_1nn"] for r in per_level) / len(per_level)
        mean_s4 = sum(r["rel_mse_s4"] for r in per_level) / len(per_level)
        idx_100_1nn = next((i for i, r in enumerate(per_level) if r["cells_1nn"] == 81), num_levels - 1)
        idx_100_s4 = next((i for i, r in enumerate(per_level) if r["cells_s4"] == 81), num_levels - 1)
        return {
            "target_grid": target_grid81,
            "levels": per_level,
            "mean_rel_mse_1nn": round(mean_1nn, 4),
            "mean_rel_mse_s4": round(mean_s4, 4),
            "mse_drop_pct": round((1.0 - mean_s4 / max(mean_1nn, 1e-8)) * 100.0, 1),
            "first_100_1nn": idx_100_1nn,
            "first_100_s4": idx_100_s4,
            "elapsed_1nn_ms": per_level[idx_100_1nn]["cum_ms_1nn"],
            "elapsed_s4_ms": per_level[idx_100_s4]["cum_ms_s4"],
            "total_1nn_ms": per_level[-1]["cum_ms_1nn"],
            "total_s4_ms": per_level[-1]["cum_ms_s4"],
        }

    @torch.inference_mode()
    def solve(
        self,
        puzzle: str,
        solution: str = "",
        soft_temperature: float = 3.75,
        soft_decisions: bool = True,
        run_omp_probe: bool = True,
    ) -> dict[str, Any]:
        puzzle81 = self._normalize_grid81(puzzle)
        ref81 = self._normalize_grid81(solution) if solution and solution.strip() else ""
        n_clues = sum(1 for c in puzzle81 if c != "0")

        with _MPS_LOCK:
            first_load_ms = self._ensure_loaded()
            pre = self._pre
            codec = self._codec
            model = self._model
            dev = self._device
            self._sync_device(dev)
            t0 = time.perf_counter()

            rows = "|".join(puzzle81[i : i + 9] for i in range(0, 81, 9))
            prompt_ids = pre.encode("<BOS>" + rows + "<BOS>")
            prefix = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            soft = bool(soft_decisions)
            soft_temp = float(max(0.1, min(soft_temperature, 10.0)))
            levels = [int(lv) for lv in codec.vq.levels]

            _, latents = model.generate(
                None,
                prefix,
                temperature=0.0,
                top_k=0,
                top_p=1.0,
                cfg_scale=0.0,
                soft_decisions=soft,
                soft_temperature=soft_temp if soft else 1.0,
                use_kv_cache=True,
                return_latent=True,
                return_trajectory=True,
            )

            level_grids = [
                self._ids_to_grid81(codec.decoder(latents[:, lvl_i]).argmax(-1)[0].tolist())
                for lvl_i in range(len(levels))
            ]
            final_grid = level_grids[-1]
            self._sync_device(dev)
            solve_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            target_ref = ref81 or final_grid
            level_cells = [sum(a == b for a, b in zip(target_ref, g)) for g in level_grids]
            clue_overwrites = [
                {"idx": i, "given": puzzle81[i], "pred": final_grid[i]}
                for i in range(81)
                if puzzle81[i] != "0" and final_grid[i] != puzzle81[i]
            ]
            conflict_cells = self._find_conflicts(final_grid)
            clues_ok = len(clue_overwrites) == 0
            solved_valid = self._is_valid_sudoku(final_grid) and clues_ok
            exact_match = (final_grid == ref81) if ref81 else solved_valid

            probe = self._run_omp_probe(target_ref) if run_omp_probe else None

            return {
                "elapsed_ms": solve_ms,
                "first_load_ms": first_load_ms,
                "device": self.device_name,
                "puzzle": puzzle81,
                "reference": ref81,
                "n_clues": n_clues,
                "levels": levels,
                "level_grids": level_grids,
                "level_cells": level_cells,
                "solution": final_grid,
                "solved_valid": solved_valid,
                "exact_match": exact_match,
                "cells_correct": level_cells[-1],
                "conflict_cells": conflict_cells,
                "clue_overwrites": clue_overwrites,
                "soft_decisions": soft,
                "soft_temperature": soft_temp,
                "omp_probe": probe,
            }

    def metadata(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "loaded": self.loaded,
            "device": self.device_name,
            "presets": self.presets,
        }
