"""Track C2: Non-News 50k-Vocab Domain — Python Code Generation (CodeSearchNet Python).

Tests whether the Track A hybrid signed Cholesky-OMP s=2 breakthrough (K=6, coupled head)
generalizes outside news summarization to a completely different structured domain:
  - Input prefix: Function name + docstring (PREFIX_LEN=96, frozen Qwen/Qwen3-0.6B, d=1024)
  - Target code:  Docstring-stripped, canonicalized Python function (ast.unparse), filtered
                  to 10..63 GPT-2 50k BPE tokens (100% ast.parse-valid ground truth, L=64).
  - Split:        Disjoint shards (train from 0000+0001.parquet; val & test from 0003.parquet,
                  excluding any repo seen in train).
  - Variants:     k9_ema (K=9 pure EMA baseline) vs. k6_s2 (K=6 3 EMA + 3 s=2 coupled OMP).
  - Metrics:      Exact Python ast.parse syntax-valid rate, ROUGE-1/2/L, BLEU, chrF++,
                  word/bigram repeat rate, Distinct-2/3, and ms/function latency.

Subcommands:
  prepare : Range-read Nan-Do/code-search-net-python parquet shards, strip docstrings via AST,
            filter to <=63 GPT-2 BPE tokens, and save tokenized train/val/test tensors.
  stage1  : Train Stage 1 VQ-VAE on Python code targets (5,000 steps).
  stage2  : Train Stage 2 conditional code generator with frozen Qwen3-0.6B & eval AST/BLEU/ROUGE.
"""
import argparse
import ast
import io
import json
import math
import os
import random
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import sacrebleu
import torch
import torch.nn.functional as F
from rouge_score import rouge_scorer
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_wmt14_c1 import (  # noqa: E402
    C1_VARIANTS,
    PREFIX_LEN,
    QWEN_CTX_DIM,
    QWEN_MODEL_ID,
    TARGET_LEN,
    _HTTPRangeFile,
    build_c1_stage1,
    encode_gpt2_targets,
    encode_prefix_with_qwen,
    encode_qwen_prefixes,
    generate_translations_batch,
)
from train_xsum_omp_s2 import (  # noqa: E402
    EOS_ID,
    IN_VOCAB_SIZE,
    S1_CODEBOOK_V,
    S2_DROPOUT,
    S2_N_EMBD,
    S2_N_HEAD,
    S2_N_LAYER,
    MultiAtomXSumGenerator,
    decode_summary_ids,
    evaluate_stage1,
    get_normalized_dicts,
    get_tokenizer as get_gpt2_tokenizer,
    load_stage1_checkpoint,
    pick_device,
    sync_device,
    text_health_metrics,
    vq_encode_targets,
    vq_level_kinds,
    vq_step_z_hat,
    vq_targets_to_ncm_input,
)

OUT_DIR = os.path.join(ROOT, "artifacts", "track_c", "code_c2")
PCA_INIT_PATH = os.path.join(ROOT, "artifacts", "xsum_exp", "gpt2_wte_pca256.pt")

CSN_TRAIN_SHARDS = [
    "https://huggingface.co/datasets/Nan-Do/code-search-net-python/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
    "https://huggingface.co/datasets/Nan-Do/code-search-net-python/resolve/refs%2Fconvert%2Fparquet/default/train/0001.parquet",
]
CSN_EVAL_SHARD = (
    "https://huggingface.co/datasets/Nan-Do/code-search-net-python/resolve/refs%2Fconvert%2Fparquet/default/train/0003.parquet"
)


def strip_docstring_and_canonicalize(code: str) -> str | None:
    """Parse Python function, strip leading docstring, and return canonical ast.unparse code."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    if not tree.body:
        return None
    fn = tree.body[0]
    if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.body:
        first = fn.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            fn.body = fn.body[1:]
        if not fn.body:
            return None
    try:
        cleaned = ast.unparse(tree).strip()
        ast.parse(cleaned)
        return cleaned
    except Exception:
        return None


def fetch_csn_pairs(
    urls: list[str],
    gpt2_tok,
    max_pairs: int,
    exclude_repos: set[str] | None = None,
    min_tokens: int = 10,
    max_tokens: int = TARGET_LEN - 1,
) -> tuple[list[str], list[str], set[str]]:
    prompts, codes, seen_repos = [], [], set()
    for url in urls:
        f = io.BufferedReader(_HTTPRangeFile(url), buffer_size=1024 * 1024)
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["repo", "func_name", "docstring", "summary", "code"])
            repos = tbl.column("repo").to_pylist()
            fnames = tbl.column("func_name").to_pylist()
            docs = tbl.column("docstring").to_pylist()
            sums = tbl.column("summary").to_pylist()
            raw_codes = tbl.column("code").to_pylist()

            cand_prompts, cand_codes, cand_repos = [], [], []
            for repo, fname, doc, summ, raw_code in zip(repos, fnames, docs, sums, raw_codes):
                if exclude_repos and repo in exclude_repos:
                    continue
                if not raw_code or len(raw_code) > 900:
                    continue
                doc_text = (doc or "").strip() or (summ or "").strip()
                if len(doc_text) < 12:
                    continue
                cleaned = strip_docstring_and_canonicalize(raw_code)
                if cleaned is None or len(cleaned) > 360:
                    continue
                prompt = f"# Function: {(fname or '').strip()}\n# Docstring: {doc_text[:400]}\n"
                cand_prompts.append(prompt)
                cand_codes.append(cleaned)
                cand_repos.append(repo or "")

            if not cand_codes:
                continue
            enc = gpt2_tok(cand_codes, add_special_tokens=False)["input_ids"]
            for p_txt, c_txt, repo, ids in zip(cand_prompts, cand_codes, cand_repos, enc):
                if min_tokens <= len(ids) <= max_tokens:
                    prompts.append(p_txt)
                    codes.append(c_txt)
                    seen_repos.add(repo)
                    if len(prompts) >= max_pairs:
                        return prompts, codes, seen_repos
    return prompts, codes, seen_repos


def cmd_prepare(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    tok_path = os.path.join(OUT_DIR, "code_c2_tokens.pt")
    if os.path.exists(tok_path) and not args.force:
        print(f"[c2:prepare] Already exists: {tok_path}", flush=True)
        return

    t0 = time.time()
    gpt2_tok = get_gpt2_tokenizer()
    qwen_tok = AutoTokenizer.from_pretrained(QWEN_MODEL_ID, local_files_only=True)
    qwen_pad_id = qwen_tok.pad_token_id if qwen_tok.pad_token_id is not None else qwen_tok.eos_token_id

    print(f"[c2:prepare] Fetching up to {args.n_train} short AST-valid Python functions from train shards...", flush=True)
    train_p, train_c, train_repos = fetch_csn_pairs(CSN_TRAIN_SHARDS, gpt2_tok, args.n_train)
    print(f"[c2:prepare] Collected train={len(train_p)} ({len(train_repos)} repos) in {time.time()-t0:.1f}s", flush=True)

    n_eval_total = args.n_val + args.n_test
    print(f"[c2:prepare] Fetching {n_eval_total} disjoint-repo val+test functions from shard 0003...", flush=True)
    eval_p, eval_c, _ = fetch_csn_pairs([CSN_EVAL_SHARD], gpt2_tok, n_eval_total, exclude_repos=train_repos)
    val_p, val_c = eval_p[:args.n_val], eval_c[:args.n_val]
    test_p, test_c = eval_p[args.n_val:args.n_val + args.n_test], eval_c[args.n_val:args.n_val + args.n_test]
    print(f"[c2:prepare] Collected val={len(val_p)}, test={len(test_p)} in {time.time()-t0:.1f}s", flush=True)

    payload = {
        "train_src": torch.from_numpy(encode_qwen_prefixes(qwen_tok, train_p, PREFIX_LEN)),
        "train_tgt": torch.from_numpy(encode_gpt2_targets(gpt2_tok, train_c, TARGET_LEN)),
        "val_src": torch.from_numpy(encode_qwen_prefixes(qwen_tok, val_p, PREFIX_LEN)),
        "val_tgt": torch.from_numpy(encode_gpt2_targets(gpt2_tok, val_c, TARGET_LEN)),
        "test_src": torch.from_numpy(encode_qwen_prefixes(qwen_tok, test_p, PREFIX_LEN)),
        "test_tgt": torch.from_numpy(encode_gpt2_targets(gpt2_tok, test_c, TARGET_LEN)),
        "qwen_pad_id": int(qwen_pad_id),
        "qwen_eos_id": int(qwen_tok.eos_token_id),
    }
    torch.save(payload, tok_path)
    with open(os.path.join(OUT_DIR, "test_refs.json"), "w") as f:
        json.dump({"prompts": test_p, "references": test_c}, f)
    print(f"[c2:prepare] Saved {tok_path} in {time.time()-t0:.1f}s total", flush=True)


def code_syntax_metrics(preds: list[str], refs: list[str]) -> dict:
    n = max(len(preds), 1)
    ast_valid = 0
    has_def = 0
    def_name_match = 0
    for p, r in zip(preds, refs):
        p_strip = p.strip()
        if p_strip.startswith("def ") or p_strip.startswith("async def "):
            has_def += 1
        try:
            pt = ast.parse(p_strip)
            if pt.body:
                ast_valid += 1
                rt = ast.parse(r.strip())
                if (
                    isinstance(pt.body[0], (ast.FunctionDef, ast.AsyncFunctionDef))
                    and rt.body
                    and isinstance(rt.body[0], (ast.FunctionDef, ast.AsyncFunctionDef))
                    and pt.body[0].name == rt.body[0].name
                ):
                    def_name_match += 1
        except SyntaxError:
            pass
    return {
        "ast_valid_rate": round(ast_valid / n, 4),
        "has_def_rate": round(has_def / n, 4),
        "func_name_exact_rate": round(def_name_match / n, 4),
    }


def cmd_stage1(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    print(f"[c2:stage1] variant={args.variant} steps={args.steps} bs={args.batch_size} seed={args.seed} device={device}", flush=True)
    data = torch.load(os.path.join(OUT_DIR, "code_c2_tokens.pt"), map_location="cpu", weights_only=True)
    train_tgt, val_tgt = data["train_tgt"], data["val_tgt"]
    n_train = train_tgt.shape[0]

    model, common, vocab_sizes, vq_cfg = build_c1_stage1(args.variant, coherence_thresh=args.coherence_thresh)
    if os.path.exists(PCA_INIT_PATH):
        init_w = torch.load(PCA_INIT_PATH, map_location="cpu", weights_only=True)
        with torch.no_grad():
            model.encoder.wte.weight.copy_(init_w)
            model.decoder.output_layer.weight.copy_(init_w)

    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = min(300, max(50, args.steps // 15))
    min_lr = args.lr * 0.1

    def get_lr(step):
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(args.steps - warmup, 1)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    use_amp = device.type in ("mps", "cuda")
    t0 = time.time()
    history = []

    for step in range(1, args.steps + 1):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        batch_idx = torch.randint(0, n_train, (args.batch_size,))
        x = train_tgt[batch_idx].long().to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, vq_loss, _, _, _ = model(x)
            recon_loss = F.cross_entropy(logits.reshape(-1, IN_VOCAB_SIZE), x.reshape(-1))
            loss = recon_loss + vq_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(
                f"[c2:s1:{args.variant}] step {step:5d}/{args.steps} "
                f"loss={loss.item():.4f} recon={recon_loss.item():.4f} vq={vq_loss.item():.4f} "
                f"lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_stage1(
                model, val_tgt, device, n_eval=1024, batch_size=64,
                compute_diagnostics=(step == args.steps),
            )
            ev["step"] = step
            ev["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev)
            print(
                f"  >>> VAL step {step}: content_acc={ev['content_token_acc']*100:.2f}% "
                f"val_ce={ev['val_ce']:.4f} rel_mse={ev['rel_mse']:.4f} "
                f"global_util={ev['global_codebook_util']*100:.1f}%",
                flush=True,
            )

    ckpt_path = os.path.join(OUT_DIR, f"stage1_{args.variant}.pt")
    torch.save({
        "variant": args.variant,
        "coherence_thresh": args.coherence_thresh,
        "common": common,
        "vqvae_vocab_size": vocab_sizes,
        "vq_cfg": vq_cfg,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "final_val": history[-1],
        "history": history,
    }, ckpt_path)
    res_path = os.path.join(OUT_DIR, f"stage1_{args.variant}_results.json")
    with open(res_path, "w") as f:
        json.dump({"variant": args.variant, "final_val": history[-1], "history": history}, f, indent=2)
    print(f"[c2:stage1] Saved {ckpt_path} & {res_path}", flush=True)


@torch.no_grad()
def evaluate_code_stage2(
    gen, frozen_s1, qwen, gpt2_tok, eval_src, eval_tgt, eval_refs, qwen_pad_id, qwen_eos_id,
    device, dicts_norm, n_eval=512, batch_size=32, temperature=0.0, coherence_thresh=1.0,
    clamp_nonneg=True, tail_temperature=None,
):
    gen.eval()
    n_levels = len(gen.levels)
    n_tf = min(256, eval_src.shape[0])
    tf_correct, tf_total = 0, 0
    tf_rel_mse = []
    for start in range(0, n_tf, batch_size):
        src = eval_src[start:start + batch_size].long().to(device)
        tgt = eval_tgt[start:start + batch_size].long().to(device)
        z = frozen_s1.encode_z(tgt)
        targets = vq_encode_targets(frozen_s1.vq, z)
        ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)
        x_target = torch.cat([gen.l0_query.expand(src.shape[0], -1, -1), ncm_in], dim=1)
        prefix_ctx, pad_mask = encode_prefix_with_qwen(qwen, src, qwen_pad_id, qwen_eos_id, device)
        outputs = gen(prefix_ctx, x_target, targets, dicts_norm, prefix_pad_mask=pad_mask)
        z_hat_pred = torch.zeros_like(z)
        for li in range(n_levels):
            if gen.level_kinds[li] == "omp":
                logits_list, alpha_pred = outputs[li]
                tgt_sup, _ = targets[li]
                pred_slots = []
                for k, lk in enumerate(logits_list):
                    pk = lk.argmax(-1)
                    pred_slots.append(pk)
                    tf_correct += (pk == tgt_sup[..., k]).sum().item()
                    tf_total += pk.numel()
                pred_sup = torch.stack(pred_slots, dim=-1)
                alp_use = alpha_pred.float().clamp_min(0.0) if clamp_nonneg else alpha_pred.float()
                z_hat_pred, _ = vq_step_z_hat(frozen_s1.vq, z_hat_pred, li, (pred_sup, alp_use))
            else:
                pred_idx = outputs[li].argmax(-1)
                tf_correct += (pred_idx == targets[li]).sum().item()
                tf_total += pred_idx.numel()
                z_hat_pred, _ = vq_step_z_hat(frozen_s1.vq, z_hat_pred, li, pred_idx)
        tf_rel_mse.append(((z_hat_pred - z).pow(2).mean() / z.pow(2).mean().clamp_min(1e-8)).item())

    preds = []
    n_run = min(n_eval, eval_src.shape[0])
    t0 = time.time()
    for start in range(0, n_run, batch_size):
        src = eval_src[start:start + batch_size]
        gen_ids = generate_translations_batch(
            gen, frozen_s1, qwen, src, qwen_pad_id, qwen_eos_id, device, dicts_norm,
            temperature=temperature, seed=42 + start, coherence_thresh=coherence_thresh,
            clamp_nonneg=clamp_nonneg, tail_temperature=tail_temperature,
        )
        for row in gen_ids:
            preds.append(decode_summary_ids(gpt2_tok, row))
    sync_device(device)
    gen_s = time.time() - t0

    refs_sub = eval_refs[:n_run]
    bleu = sacrebleu.corpus_bleu(preds, [refs_sub]).score
    chrf = sacrebleu.corpus_chrf(preds, [refs_sub], word_order=2).score
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1s, r2s, rls = [], [], []
    for p_txt, r_txt in zip(preds, refs_sub):
        sc = scorer.score(r_txt, p_txt)
        r1s.append(sc["rouge1"].fmeasure * 100.0)
        r2s.append(sc["rouge2"].fmeasure * 100.0)
        rls.append(sc["rougeL"].fmeasure * 100.0)
    r_scores = {
        "rouge1": round(float(np.mean(r1s)), 2),
        "rouge2": round(float(np.mean(r2s)), 2),
        "rougeL": round(float(np.mean(rls)), 2),
    }
    syn = code_syntax_metrics(preds, refs_sub)
    health = text_health_metrics(preds)
    gen.train()
    return {
        "teacher_forced_code_acc": round(tf_correct / max(tf_total, 1), 4),
        "teacher_forced_rel_mse": round(float(np.mean(tf_rel_mse)), 4),
        "bleu": round(float(bleu), 2),
        "chrf_pp": round(float(chrf), 2),
        **r_scores,
        **syn,
        "temperature": temperature,
        "n_eval": n_run,
        "ms_per_fn": round(1000.0 * gen_s / max(n_run, 1), 2),
        **health,
        "samples": [{"idx": i, "ref": refs_sub[i], "pred": preds[i]} for i in range(min(8, len(preds)))],
    }


def cmd_stage2(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    gpt2_tok = get_gpt2_tokenizer()
    data = torch.load(os.path.join(OUT_DIR, "code_c2_tokens.pt"), map_location="cpu", weights_only=True)
    train_src, train_tgt = data["train_src"], data["train_tgt"]
    test_src, test_tgt = data["test_src"], data["test_tgt"]
    qwen_pad_id, qwen_eos_id = int(data["qwen_pad_id"]), int(data["qwen_eos_id"])
    with open(os.path.join(OUT_DIR, "test_refs.json")) as f:
        test_refs = json.load(f)["references"]

    s1_ckpt_path = os.path.join(OUT_DIR, f"stage1_{args.variant}.pt")
    frozen_s1, s1_ckpt = load_stage1_checkpoint(s1_ckpt_path, device)
    levels = list(frozen_s1.vq.levels)
    level_kinds = vq_level_kinds(frozen_s1.vq)
    sparsity = int(getattr(frozen_s1.vq, "sparsity", 1))
    head_mode = C1_VARIANTS[args.variant]["head_mode"]
    coh_thresh = float(s1_ckpt.get("coherence_thresh", 0.60))
    clamp_nonneg = (sparsity == 1)
    dicts_norm = get_normalized_dicts(frozen_s1.vq)

    print(
        f"[c2:stage2] variant={args.variant} head_mode={head_mode} levels={levels} "
        f"kinds={level_kinds} s={sparsity} steps={args.steps} bs={args.batch_size} device={device}",
        flush=True,
    )

    qwen = AutoModel.from_pretrained(
        QWEN_MODEL_ID, dtype=torch.bfloat16
    ).to(device).eval()
    for p in qwen.parameters():
        p.requires_grad_(False)

    gen = MultiAtomXSumGenerator(
        vqvae_embed_dim=frozen_s1.embed_dim,
        levels=levels,
        level_kinds=level_kinds,
        codebook_v=S1_CODEBOOK_V,
        sparsity=sparsity,
        head_mode=head_mode,
        prefix_len=PREFIX_LEN,
        n_embd=S2_N_EMBD,
        n_layer=S2_N_LAYER,
        n_head=S2_N_HEAD,
        dropout=S2_DROPOUT,
        ctx_dim=QWEN_CTX_DIM,
    ).to(device)
    n_params = sum(p.numel() for p in gen.parameters())
    print(f"[c2:stage2] Generator trainable params: {n_params/1e6:.2f}M", flush=True)

    optimizer = torch.optim.AdamW(gen.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    warmup = min(200, max(50, args.steps // 15))
    min_lr = args.lr * 0.1

    def get_lr(step):
        if step <= warmup:
            return args.lr * step / warmup
        progress = (step - warmup) / max(args.steps - warmup, 1)
        return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    use_amp = device.type in ("mps", "cuda")
    n_train = train_src.shape[0]
    t0 = time.time()
    history = []

    gen.train()
    for step in range(1, args.steps + 1):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        batch_idx = torch.randint(0, n_train, (args.batch_size,))
        src = train_src[batch_idx].long().to(device)
        tgt = train_tgt[batch_idx].long().to(device)

        with torch.no_grad():
            prefix_ctx, pad_mask = encode_prefix_with_qwen(qwen, src, qwen_pad_id, qwen_eos_id, device)
            z = frozen_s1.encode_z(tgt)
            targets = vq_encode_targets(frozen_s1.vq, z)
            ncm_in = vq_targets_to_ncm_input(frozen_s1.vq, targets)

        x_target = torch.cat([gen.l0_query.expand(args.batch_size, -1, -1), ncm_in], dim=1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            outputs = gen(prefix_ctx, x_target, targets, dicts_norm, prefix_pad_mask=pad_mask)
            ce_loss = 0.0
            alpha_loss = 0.0
            for li in range(len(levels)):
                if level_kinds[li] == "omp":
                    logits_list, alpha_pred = outputs[li]
                    tgt_sup, tgt_alp = targets[li]
                    lv_ce = sum(
                        F.cross_entropy(lk.reshape(-1, S1_CODEBOOK_V), tgt_sup[..., k].reshape(-1))
                        for k, lk in enumerate(logits_list)
                    ) / float(len(logits_list))
                    ce_loss = ce_loss + lv_ce
                    alpha_loss = alpha_loss + F.mse_loss(alpha_pred.float(), tgt_alp.float())
                else:
                    ce_loss = ce_loss + F.cross_entropy(
                        outputs[li].reshape(-1, S1_CODEBOOK_V), targets[li].reshape(-1)
                    )
            loss = ce_loss + alpha_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            a_val = alpha_loss.item() if isinstance(alpha_loss, torch.Tensor) else float(alpha_loss)
            print(
                f"[c2:s2:{args.variant}] step {step:5d}/{args.steps} "
                f"loss={loss.item():.4f} ce={ce_loss.item():.4f} alpha={a_val:.4f} "
                f"lr={lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            n_ev = len(test_refs) if step == args.steps else 256
            ev_g = evaluate_code_stage2(
                gen, frozen_s1, qwen, gpt2_tok, test_src, test_tgt, test_refs,
                qwen_pad_id, qwen_eos_id, device, dicts_norm, n_eval=n_ev,
                batch_size=32, temperature=0.0, coherence_thresh=coh_thresh,
                clamp_nonneg=clamp_nonneg,
            )
            ev_g["step"] = step
            ev_g["elapsed_s"] = round(time.time() - t0, 1)
            history.append(ev_g)
            print(
                f"  >>> CODE TEST step {step} (greedy, N={n_ev}): "
                f"AST={ev_g['ast_valid_rate']*100:.1f}% def={ev_g['has_def_rate']*100:.1f}% "
                f"R1/2/L={ev_g['rouge1']:.2f}/{ev_g['rouge2']:.2f}/{ev_g['rougeL']:.2f} "
                f"BLEU={ev_g['bleu']:.2f} chrF++={ev_g['chrf_pp']:.2f} "
                f"rep={ev_g['word_repeat_rate']*100:.1f}%",
                flush=True,
            )

    ev_s = evaluate_code_stage2(
        gen, frozen_s1, qwen, gpt2_tok, test_src, test_tgt, test_refs,
        qwen_pad_id, qwen_eos_id, device, dicts_norm, n_eval=min(512, len(test_refs)),
        batch_size=32, temperature=0.7, coherence_thresh=coh_thresh,
        clamp_nonneg=clamp_nonneg,
    )
    print(
        f"  >>> CODE TEST final (T=0.7, N={ev_s['n_eval']}): "
        f"AST={ev_s['ast_valid_rate']*100:.1f}% "
        f"R1/2/L={ev_s['rouge1']:.2f}/{ev_s['rouge2']:.2f}/{ev_s['rougeL']:.2f} "
        f"BLEU={ev_s['bleu']:.2f} rep={ev_s['word_repeat_rate']*100:.1f}%",
        flush=True,
    )

    ev_s_tg = None
    if sparsity > 1:
        ev_s_tg = evaluate_code_stage2(
            gen, frozen_s1, qwen, gpt2_tok, test_src, test_tgt, test_refs,
            qwen_pad_id, qwen_eos_id, device, dicts_norm, n_eval=min(512, len(test_refs)),
            batch_size=32, temperature=0.7, coherence_thresh=coh_thresh,
            clamp_nonneg=clamp_nonneg, tail_temperature=0.0,
        )
        print(
            f"  >>> CODE TEST final (T=0.7, tail=0.0, N={ev_s_tg['n_eval']}): "
            f"AST={ev_s_tg['ast_valid_rate']*100:.1f}% def={ev_s_tg['has_def_rate']*100:.1f}% "
            f"R1/2/L={ev_s_tg['rouge1']:.2f}/{ev_s_tg['rouge2']:.2f}/{ev_s_tg['rougeL']:.2f} "
            f"BLEU={ev_s_tg['bleu']:.2f} chrF++={ev_s_tg['chrf_pp']:.2f} rep={ev_s_tg['word_repeat_rate']*100:.1f}%",
            flush=True,
        )

    ckpt_path = os.path.join(OUT_DIR, f"stage2_{args.variant}.pt")
    torch.save({
        "variant": args.variant,
        "head_mode": head_mode,
        "stage1_ckpt": s1_ckpt_path,
        "levels": levels,
        "level_kinds": level_kinds,
        "sparsity": sparsity,
        "coherence_thresh": coh_thresh,
        "clamp_nonneg": clamp_nonneg,
        "codebook_v": S1_CODEBOOK_V,
        "ctx_dim": QWEN_CTX_DIM,
        "prefix_len": PREFIX_LEN,
        "n_params": n_params,
        "state_dict": {k: v.cpu() for k, v in gen.state_dict().items()},
        "final_greedy": history[-1],
        "final_sampled": ev_s,
        "final_sampled_tail_greedy": ev_s_tg,
        "history": history,
    }, ckpt_path)
    res_path = os.path.join(OUT_DIR, f"stage2_{args.variant}_results.json")
    with open(res_path, "w") as f:
        json.dump({
            "variant": args.variant,
            "head_mode": head_mode,
            "levels": levels,
            "level_kinds": level_kinds,
            "sparsity": sparsity,
            "n_params_M": round(n_params / 1e6, 3),
            "steps": args.steps,
            "seed": args.seed,
            "final_greedy": history[-1],
            "final_sampled": ev_s,
            "final_sampled_tail_greedy": ev_s_tg,
            "history": history,
        }, f, indent=2)
    print(f"[c2:stage2] Saved {ckpt_path} & {res_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Track C2: Python Code Generation (50k BPE + Qwen3-0.6B)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare")
    pp.add_argument("--n-train", type=int, default=60000)
    pp.add_argument("--n-val", type=int, default=2000)
    pp.add_argument("--n-test", type=int, default=1000)
    pp.add_argument("--force", action="store_true")

    p1 = sub.add_parser("stage1")
    p1.add_argument("--variant", choices=list(C1_VARIANTS.keys()), required=True)
    p1.add_argument("--coherence-thresh", type=float, default=0.60)
    p1.add_argument("--steps", type=int, default=5000)
    p1.add_argument("--batch-size", type=int, default=64)
    p1.add_argument("--lr", type=float, default=1e-3)
    p1.add_argument("--log-every", type=int, default=500)
    p1.add_argument("--eval-every", type=int, default=1000)
    p1.add_argument("--seed", type=int, default=0)

    p2 = sub.add_parser("stage2")
    p2.add_argument("--variant", choices=list(C1_VARIANTS.keys()), required=True)
    p2.add_argument("--steps", type=int, default=3000)
    p2.add_argument("--batch-size", type=int, default=32)
    p2.add_argument("--lr", type=float, default=5e-4)
    p2.add_argument("--log-every", type=int, default=300)
    p2.add_argument("--eval-every", type=int, default=1000)
    p2.add_argument("--seed", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "stage1":
        cmd_stage1(args)
    elif args.cmd == "stage2":
        cmd_stage2(args)


if __name__ == "__main__":
    main()
