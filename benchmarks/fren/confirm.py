"""Evaluate the validation-selected teacher-only run at both vocabulary sizes."""

import json

import torch

from student import load, evaluate
from teacher import OUT
from analysis import interval, read


if __name__ == "__main__":
    ctx = load()
    gen = ctx[-1][1]
    gen.load_state_dict(
        torch.load(OUT / "teacher.pt", map_location="cpu", weights_only=True)
    )
    results = evaluate(ctx, "test", (32768,))
    (OUT / "teacher_test.json").write_text(json.dumps(results, ensure_ascii=False))
    baseline = read("student_test")["151680"]["predictions"]
    for k, item in results.items():
        print(
            k,
            "vs frozen",
            interval(baseline, item["predictions"], ctx[2]["test_references"]),
        )
    print(
        "shortlist vs full after distillation",
        interval(
            results[151680]["predictions"],
            results[32768]["predictions"],
            ctx[2]["test_references"],
        ),
    )
