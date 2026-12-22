"""Small CPU checks for the optional Fr-En experiment environment."""

import numpy as np
import onnx
from onnx import helper, TensorProto
from onnx.reference import ReferenceEvaluator
import pytest

from analysis import interval
from compact import restrict
from distill import prepare
from vocabulary import shortlist


def test_shortlist_preserves_special_ids_and_breaks_ties_by_original_id():
    counts = np.array([3, 5, 0, 3, 2, 0])
    np.testing.assert_array_equal(shortlist(counts, 4, 5, 2), [0, 1, 2, 5])
    with pytest.raises(ValueError):
        shortlist(counts, 1, 5, 2)


def test_remap_argmax_to_original_token_ids():
    prefix = "codec.decoder.output_layer.weight."
    q = np.array([[1, 0], [4, 2], [0, 9], [2, 1]], dtype=np.int8)
    scales = np.array([1.0, 1.0, 1.0, 3.0], dtype=np.float32)
    nodes = [
        helper.make_node(
            "DequantizeLinear", [prefix + "q", prefix + "scale"], ["w"], axis=0
        ),
        helper.make_node("Transpose", ["w"], ["t"]),
        helper.make_node("MatMul", ["x", "t"], ["logits"]),
        helper.make_node("ArgMax", ["logits"], ["best"], axis=-1, keepdims=0),
        helper.make_node("Cast", ["best"], ["english"], to=TensorProto.INT32),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
        [helper.make_tensor_value_info("english", TensorProto.INT32, [2])],
        [
            onnx.numpy_helper.from_array(q, prefix + "q"),
            onnx.numpy_helper.from_array(scales, prefix + "scale"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    for invalid in [[0, 0], [2, 1], [-1, 1], [1, 4]]:
        with pytest.raises(ValueError):
            restrict(model, np.array(invalid))
    restrict(model, np.array([0, 2, 3]))
    pred = ReferenceEvaluator(model).run(None, {"x": np.eye(2, dtype=np.float32)})[0]
    np.testing.assert_array_equal(pred, [3, 2])


def test_reject_teacher_alignment_errors(tmp_path, monkeypatch):
    monkeypatch.setattr("distill.OUT", tmp_path)
    (tmp_path / "train.json").write_text('{"sources":["a","b"]}')
    (tmp_path / "opus_train.json").write_text('{"split":"train","sources":["b","a"]}')
    with pytest.raises(ValueError, match="match training"):
        prepare((None, None, None, None, None))


def test_paired_interval():
    sentences = ["one two three four", "a train is coming"]
    assert interval(sentences, sentences, sentences) == [0.0, 0.0]
    with pytest.raises(ValueError):
        interval(sentences, sentences[:1], sentences)


def test_scale_partial_shard_and_alignment(tmp_path):
    import json
    from scale import pairs_from_shards

    (tmp_path / "train.json").write_text(
        json.dumps({"sources": ["a", "b"], "indices": [0, 1]})
    )
    shard = tmp_path / "part-000000.json"
    shard.write_text(json.dumps({"sources": ["a", "b"], "predictions": ["A", "B"]}))
    train, labels = pairs_from_shards(tmp_path, 1)
    assert train["indices"] == [0] and labels["predictions"] == ["A"]
    shard.write_text(json.dumps({"sources": ["b", "a"], "predictions": ["B", "A"]}))
    with pytest.raises(ValueError, match="Unpaired"):
        pairs_from_shards(tmp_path, 2)


def test_diagnostics_count_per_sentence():
    from retention import diagnostics

    assert diagnostics(["1 2 2 3"], ["1 2 2"], ["1 1 3 the the"]) == {
        "digits_kept": 1,
        "digits_total": 2,
        "adjacent_repeat_sentences": 1,
    }
