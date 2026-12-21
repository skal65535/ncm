from __future__ import annotations

import logging
import math
import os
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("demo.runtimes")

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
