"""Shared XSum and CNN/DailyMail scoring and paired bootstrap."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from rouge_score import rouge_scorer

from sncm.generators.multi_atom import text_health_metrics


@torch.inference_mode()
def score_predictions(
    preds: list[str],
    refs: list[str],
    gpt_lm,
    gpt_tok,
    device: torch.device,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Compute corpus metrics AND per-example ROUGE arrays (for paired bootstrap)."""
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1, r2, rl = [], [], []
    for p, r in zip(preds, refs):
        sc = scorer.score(r, p)
        r1.append(sc["rouge1"].fmeasure * 100.0)
        r2.append(sc["rouge2"].fmeasure * 100.0)
        rl.append(sc["rougeL"].fmeasure * 100.0)
    arrs = {"rouge1": np.array(r1), "rouge2": np.array(r2), "rougeL": np.array(rl)}
    m = {
        "rouge1": round(float(arrs["rouge1"].mean()), 2),
        "rouge2": round(float(arrs["rouge2"].mean()), 2),
        "rougeL": round(float(arrs["rougeL"].mean()), 2),
        **text_health_metrics(preds),
    }

    if gpt_lm is not None and gpt_tok is not None:
        use_amp = device.type in ("cuda", "mps")
        tot_nll, tot_tok = 0.0, 0
        sent_ppls = []
        for s_i in range(0, len(preds), 32):
            chunk = [t if t.strip() else "." for t in preds[s_i : s_i + 32]]
            enc = gpt_tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=96)
            g_ids = enc["input_ids"].to(device)
            g_m = enc["attention_mask"].to(device)
            if g_ids.shape[1] < 2:
                continue
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                g_lg = gpt_lm(input_ids=g_ids, attention_mask=g_m).logits[:, :-1, :]
            loss_t = F.cross_entropy(
                g_lg.float().reshape(-1, g_lg.size(-1)),
                g_ids[:, 1:].reshape(-1),
                reduction="none",
            ).view_as(g_ids[:, 1:])
            tm = g_m[:, 1:].float()
            tot_nll += float((loss_t * tm).sum().item())
            tot_tok += int(tm.sum().item())
            per_s = (loss_t * tm).sum(dim=1) / tm.sum(dim=1).clamp_min(1.0)
            sent_ppls.extend(torch.exp(per_s.clamp_max(20.0)).cpu().tolist())
        m["ppl_gpt2_med"] = round(math.exp(tot_nll / max(tot_tok, 1)), 2)
        m["median_ppl_gpt2_med"] = round(float(np.median(sent_ppls)), 2) if sent_ppls else None
    return m, arrs


def paired_bootstrap_delta(
    cand: dict[str, np.ndarray],
    base: dict[str, np.ndarray],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    """Compute paired bootstrap mean delta, 95% CI, and two-sided p-value for ROUGE-1/2/L."""
    rng = np.random.default_rng(seed)
    n = len(cand["rouge1"])
    out = {}
    idx = rng.integers(0, n, size=(n_resamples, n))
    for k in ("rouge1", "rouge2", "rougeL"):
        diff = cand[k] - base[k]
        obs = float(diff.mean())
        boot = diff[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p_le = float((boot <= 0.0).mean())
        p_ge = float((boot >= 0.0).mean())
        p_two = min(1.0, 2.0 * min(p_le, p_ge))
        out[k] = {
            "delta": round(obs, 3),
            "ci95_lo": round(float(lo), 3),
            "ci95_hi": round(float(hi), 3),
            "p_two_sided": round(p_two, 4),
        }
    return out
