"""Measure compact output matrices on the frozen SNCM decoder."""

import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from teacher import DATA, OUT, scores
from scripts.eval_wmt14_fren_ood_control import load_variant, collapse_adjacent_tokens
from sncm.generators.translation import (
    generate_v2_batch,
    get_qwen_tokenizer,
    decode_qwen_ids,
)


def load():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tokens = torch.load(
        DATA / "wmt14_fren_tokens.pt", map_location="cpu", mmap=True, weights_only=True
    )
    text = json.loads((DATA / "newstest2014_fren_refs.json").read_text())
    tok, eos, pad = get_qwen_tokenizer()
    assert (eos, pad) == (tokens["eos_id"], tokens["pad_id"])
    parts = load_variant(DATA, "k8_s2_v2k", device)
    print("Device", device, flush=True)
    return device, tokens, text, tok, parts


@torch.no_grad()
def evaluate(context, split, sizes=(), indices=None):
    device, tokens, text, tok, (codec, gen, dictionaries, threshold) = context
    prefix = tokens[split + "_src"]
    refs = text[split + "_references"]
    if indices is not None:
        prefix = prefix[indices]
        refs = [refs[i] for i in indices]
    eos, pad = tokens["eos_id"], tokens["pad_id"]
    layer = codec.decoder.output_layer
    matrices = {}
    for k in sizes:
        ids = torch.from_numpy(np.load(OUT / f"ids_{k}.npy")).long().to(device)
        matrices[k] = (ids, layer.weight.index_select(0, ids))
    batches = {k: [] for k in (layer.out_features, *sizes)}

    # Score identical hidden states with each alternative vocabulary.
    def project(module, args, output):
        for k, (ids, weights) in matrices.items():
            local = F.linear(args[0], weights).argmax(-1)
            batches[k].append(ids[local].cpu())

    hook = layer.register_forward_hook(project)
    start = time.perf_counter()
    try:
        for i in range(0, len(prefix), 16):
            pred = generate_v2_batch(
                gen,
                codec,
                prefix[i : i + 16],
                pad,
                device,
                dictionaries,
                soft_ema_temp=0.85,
                soft_omp=True,
                soft_omp_temp=0.70,
                coherence_thresh=threshold,
                cache_prefix=True,
            )
            batches[layer.out_features].append(pred)
            if i % 512 == 0:
                print(split, i, round(time.perf_counter() - start, 1), flush=True)
    finally:
        hook.remove()
    results = {}
    for k, rows in batches.items():
        predictions = [
            decode_qwen_ids(tok, collapse_adjacent_tokens(row, eos, pad), eos, pad)
            for row in torch.cat(rows).tolist()
        ]
        metrics = scores(predictions, refs)
        print(k, metrics, flush=True)
        results[k] = dict(metrics=metrics, predictions=predictions)
    return results


if __name__ == "__main__":
    ctx = load()
    for split, sizes in [("val", (8192, 16384, 32768, 65536)), ("test", (32768,))]:
        results = evaluate(ctx, split, sizes)
        (OUT / f"student_{split}.json").write_text(
            json.dumps(results, ensure_ascii=False)
        )
