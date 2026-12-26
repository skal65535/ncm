"""Paired corpus BLEU changes and diagnostic slices for the Fr-En pilot."""

import json
from pathlib import Path
import re
import numpy as np
from sacrebleu.metrics import BLEU

ROOT = Path(__file__).resolve().parents[2] / "artifacts"
OUT = ROOT / "fren_pilot"


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def interval(a, b, ref):
    """Resample sentences together, recomputing corpus BLEU from sufficient stats."""
    metric = BLEU()
    if not len(a) == len(b) == len(ref) or not a:
        raise ValueError("unpaired sentences")
    stats = [np.asarray(metric._extract_corpus_statistics(x, [ref])) for x in (a, b)]

    def score(data):
        return metric._compute_score_from_stats(data.sum(axis=0).tolist()).score

    for data, x in zip(stats, (a, b)):
        assert np.isclose(score(data), metric.corpus_score(x, [ref]).score)
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(1000):
        ids = rng.integers(len(ref), size=len(ref))
        deltas.append(score(stats[1][ids]) - score(stats[0][ids]))
    return np.percentile(deltas, [2.5, 97.5]).round(3).tolist()


def main():
    text = json.loads((ROOT / "wmt14_fren_v2/newstest2014_fren_refs.json").read_text())
    res = read("student_test")
    ref = text["test_references"]
    src = text["test_sources"]
    base, small = [res[k]["predictions"] for k in ("151680", "32768")]
    teacher = read("opus_test")
    assert src == teacher["sources"]
    print("shortlist - full", interval(base, small, ref))
    for lo, hi in [(1, 10), (11, 20), (21, 40), (41, 10000)]:
        rows = [i for i, s in enumerate(src) if lo <= len(s.split()) <= hi]

        def select(strings):
            return [strings[i] for i in rows]

        print(
            lo,
            len(rows),
            [
                round(BLEU().corpus_score(select(p), [select(ref)]).score, 2)
                for p in (base, small, teacher["predictions"])
            ],
        )
    for pattern in (r"\b\d+\b", r"\b[A-Z][a-z]{2,}\b"):
        # Capitalized words are a proxy, not a named-entity annotation.
        matches = [
            set(re.findall(pattern, s)) & set(re.findall(pattern, r))
            for s, r in zip(src, ref)
        ]
        print(
            pattern,
            sum(map(len, matches)),
            [
                sum(
                    len(keys.intersection(re.findall(pattern, line)))
                    for keys, line in zip(matches, p)
                )
                for p in (base, small, teacher["predictions"])
            ],
        )
    frozen = read("student_val")["151680"]["predictions"]
    human = read("human_val")["151680"]["predictions"]
    for name in ("teacher", "mixed"):
        preds = read(name + "_val")["151680"]["predictions"]
        print(
            name,
            "vs human",
            interval(human, preds, text["val_references"]),
            "vs frozen",
            interval(frozen, preds, text["val_references"]),
        )


if __name__ == "__main__":
    main()
