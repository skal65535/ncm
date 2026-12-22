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
    args = parser.parse_args()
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
        pairs = json.loads((OUT / "train.json").read_text())
        src, ref = pairs["sources"], pairs["references"]
    else:
        data = json.loads((DATA / "newstest2014_fren_refs.json").read_text())
        src, ref = data[args.split + "_sources"], data[args.split + "_references"]
    start = time.perf_counter()
    hyp = []
    for i in range(0, len(src), 128):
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
        if i % 512 == 0:
            print(
                len(hyp),
                hyp[-1][:120],
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    metrics = scores(hyp, ref)
    print(metrics, flush=True)
    (OUT / f"opus_{args.split}.json").write_text(
        json.dumps(
            dict(split=args.split, sources=src, predictions=hyp, metrics=metrics),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
