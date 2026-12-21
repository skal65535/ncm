from types import SimpleNamespace

import torch

from evaluation import xsum
from evaluation.summarization import paired_bootstrap_delta, score_predictions


def test_fresh_control_excludes_first_500_and_preserves_pairs(tmp_path, monkeypatch):
    docs = torch.arange(504).reshape(-1, 1)
    path = tmp_path / "tokens.pt"
    torch.save({"test_docs": docs, "test_sums": docs + 1}, path)
    monkeypatch.setattr(xsum, "ensure_xsum_data", lambda repo: (path, None))
    tok = SimpleNamespace(decode=lambda ids, **kwargs: str(ids[0]))
    selected, sums, refs, meta = xsum.load_control_split("test_fresh", 3, 42, tok)
    assert meta["pool_size"] == 4
    assert len(set(selected.flatten().tolist())) == 3
    assert selected.min() >= 500
    assert torch.equal(sums, selected + 1)
    assert refs == [str(i) for i in sums.flatten().tolist()]


def test_paired_rouge_preserves_per_example_order():
    refs = ["one two", "three four"]
    scores, arrays = score_predictions(
        [refs[0], "five six"], refs, None, None, torch.device("cpu")
    )
    assert scores["rouge2"] == 50
    assert arrays["rouge2"].tolist() == [100, 0]
    comparison = paired_bootstrap_delta(arrays, arrays)
    assert comparison["rouge2"] == dict(delta=0, ci95_lo=0, ci95_hi=0, p_two_sided=1)
