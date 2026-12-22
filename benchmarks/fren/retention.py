"""Compare digit retention and adjacent repeats on validation outputs."""

import json
from pathlib import Path
import re


def diagnostics(src, refs, predictions):
    kept = total = repeated = 0

    def digits(text):
        return set(re.findall(r"\b\d+\b", text))

    for fr, en, pred in zip(src, refs, predictions, strict=True):
        expected = digits(fr) & digits(en)
        kept += len(expected & digits(pred))
        total += len(expected)
        words = pred.lower().split()
        repeated += any(a == b for a, b in zip(words, words[1:]))
    return dict(
        digits_kept=kept, digits_total=total, adjacent_repeat_sentences=repeated
    )


def main():
    from analysis import interval

    root = Path(__file__).resolve().parents[2] / "artifacts"
    out = root / "fren_pilot"
    refs = json.loads((root / "wmt14_fren_v2/newstest2014_fren_refs.json").read_text())
    pilot = json.loads((out / "teacher_val.json").read_text())["151680"]["predictions"]
    for path in [
        out / "student_val.json",
        out / "teacher_val.json",
        *sorted((out / "scale").glob("teacher-*.json")),
    ]:
        data = json.loads(path.read_text())
        if "results" in data:
            full = data["results"]["151680"]["predictions"]
            print(
                path.stem,
                "full vs pilot 95% BLEU interval",
                interval(pilot, full, refs["val_references"]),
            )
        for size, item in data.get("results", data).items():
            if size in ("151680", "32768"):
                print(
                    path.stem,
                    size,
                    round(item["metrics"]["bleu"], 3),
                    diagnostics(
                        refs["val_sources"], refs["val_references"], item["predictions"]
                    ),
                )


if __name__ == "__main__":
    main()
