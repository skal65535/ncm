"""Offline OPUS-MT scoring and sequence distillation. Keep split outputs separate."""

import argparse
import json
from pathlib import Path
import time

import ctranslate2 as ct
import sacrebleu
from transformers import MarianTokenizer

ROOT = Path(__file__).resolve().parents[2] / "artifacts"
DATA = ROOT / "wmt14_fren_v2"
OUT = ROOT / "fren_pilot"
MODEL = ROOT / "reference_fr_en"


def scores(hyp, ref):
    if not hyp or len(hyp) != len(ref):
        raise ValueError("unpaired hypotheses and references")
    return dict(
        n=len(hyp),
        bleu=sacrebleu.corpus_bleu(hyp, [ref]).score,
        chrfpp=sacrebleu.corpus_chrf(hyp, [ref], word_order=2).score,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["test", "train", "val"])
    parser.add_argument("--scale", action="store_true")
    args = parser.parse_args()
    if args.scale and args.split != "train":
        parser.error("--scale requires train")
    dest = OUT / "scale" if args.scale else OUT
    OUT.mkdir(exist_ok=True)
    converted = OUT / "opus_int8"
    if not converted.exists():
        ct.converters.TransformersConverter(str(MODEL)).convert(
            str(converted), quantization="int8"
        )
    tok = MarianTokenizer.from_pretrained(MODEL, local_files_only=True)
    mt = ct.Translator(
        str(converted),
        device="cpu",
        compute_type="int8",
        inter_threads=2,
        intra_threads=4,
    )
    if args.split == "train":
        pairs = json.loads((dest / "train.json").read_text())
        src, ref = pairs["sources"], pairs["references"]
    else:
        data = json.loads((DATA / "newstest2014_fren_refs.json").read_text())
        src, ref = data[args.split + "_sources"], data[args.split + "_references"]
    start = time.perf_counter()
    hyp = []
    for i in range(0, len(src), 128):
        shard = dest / f"part-{i:06}.json"
        if args.scale and shard.exists():
            cached = json.loads(shard.read_text())
            if cached["sources"] != src[i : i + 128] or len(
                cached["predictions"]
            ) != len(cached["sources"]):
                raise ValueError(f"Stale teacher shard {shard}")
            hyp.extend(cached["predictions"])
            continue
        encoded = [tok.tokenize(s) + [tok.eos_token] for s in src[i : i + 128]]
        if max(map(len, encoded)) > 512:
            raise ValueError("teacher prefix too long")
        rows = mt.translate_batch(
            encoded,
            max_batch_size=16,
            beam_size=4,
            max_input_length=512,
            max_decoding_length=256,
        )
        hyp.extend(
            tok.convert_tokens_to_string(row.hypotheses[0]).strip() for row in rows
        )
        if args.scale:
            tmp = shard.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    dict(sources=src[i : i + 128], predictions=hyp[i:]),
                    ensure_ascii=False,
                )
            )
            tmp.replace(shard)
        if i % 512 == 0:
            print(
                len(hyp),
                hyp[-1][:120],
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    metrics = scores(hyp, ref)
    print(metrics, flush=True)
    (dest / f"opus_{args.split}.json").write_text(
        json.dumps(
            dict(split=args.split, sources=src, predictions=hyp, metrics=metrics),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
