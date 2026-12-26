"""Fit on training rows only. Measure sequence budgets on validation."""

import json

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import torch

from teacher import DATA, OUT
from sncm.generators.translation import get_qwen_tokenizer, IN_VOCAB_SIZE


def shortlist(counts, size, eos, pad):
    if not 2 <= size <= len(counts) or eos == pad:
        raise ValueError("invalid vocabulary budget or special tokens")
    order = np.argsort(-counts.astype(np.int64), kind="stable")
    ids = order[(order != eos) & (order != pad)][: size - 2]
    return np.sort(np.r_[ids, eos, pad])


def budgets(encode, refs):
    results = {}
    for key, limit in [("val_sources", 96), ("val_references", 63)]:
        sizes = np.array([len(row) for row in encode(refs[key])])
        results[key] = dict(
            mean=float(sizes.mean()),
            overflow=int((sizes > limit).sum()),
            n=len(sizes),
            p95=int(np.percentile(sizes, 95)),
        )
    return results


def main(*, export_pairs=False):
    OUT.mkdir(exist_ok=True)
    data = torch.load(
        DATA / "wmt14_fren_tokens.pt", weights_only=True, mmap=True, map_location="cpu"
    )
    refs = json.loads((DATA / "newstest2014_fren_refs.json").read_text())
    tok, eos, pad = get_qwen_tokenizer()
    assert (data["eos_id"], data["pad_id"]) == (eos, pad)
    src, tgt = data["train_src"].numpy(), data["train_tgt"].numpy()
    counts = np.zeros(IN_VOCAB_SIZE, dtype=np.int64)
    for i in range(0, len(tgt), 32768):
        counts += np.bincount(tgt[i : i + 32768].ravel(), minlength=len(counts))
    for k in (8192, 16384, 32768, 65536):
        np.save(OUT / f"ids_{k}.npy", shortlist(counts, k, eos, pad))
    held = set(refs["val_sources"] + refs["test_sources"])
    sources, targets, indices = [], [], []

    def decode(batch):
        return tok.batch_decode(
            batch.tolist(), skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    for ids in (
        np.random.default_rng(42)
        .choice(len(src), 110592, replace=False)
        .reshape(-1, 2048)
    ):
        for idx, fr, en in zip(ids, decode(src[ids]), decode(tgt[ids])):
            if fr in held:
                continue
            held.add(fr)
            sources.append(fr)
            targets.append(en)
            indices.append(int(idx))
        if not (OUT / "train.json").exists() and len(indices) >= 1024:
            pilot = dict(
                indices=indices[:1024],
                sources=sources[:1024],
                references=targets[:1024],
            )
            (OUT / "train.json").write_text(json.dumps(pilot, ensure_ascii=False))
            print("Teacher input ready", flush=True)
        if len(indices) >= 100000:
            break
    if len(indices) < 100000:
        raise ValueError("too few distinct training sources")
    if export_pairs:
        path = OUT / "scale"
        path.mkdir(exist_ok=True)
        pairs = dict(
            indices=indices[:100000],
            sources=sources[:100000],
            references=targets[:100000],
        )
        (path / "train.json").write_text(json.dumps(pairs, ensure_ascii=False))
        return
    result = {
        "qwen": budgets(
            lambda texts: tok(texts, add_special_tokens=False).input_ids, refs
        )
    }
    for size in (32768, 65536):
        bpe = Tokenizer(models.BPE())
        bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        bpe.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=size,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<pad>", "<eos>"],
            show_progress=False,
        )
        bpe.train_from_iterator(
            (pair for pair in zip(sources[:100000], targets[:100000])), trainer
        )
        bpe.save(str(OUT / f"bpe_{size}.json"))
        result[str(size)] = budgets(
            lambda texts: [x.ids for x in bpe.encode_batch(texts)], refs
        )
        print(result, flush=True)
        (OUT / "budgets.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--export-pairs", action="store_true")
    main(export_pairs=parser.parse_args().export_pairs)
