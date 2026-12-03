"""Tests du banc d'essai avec un faux modèle ONNX et des images synthétiques (aucune image sensible)."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from benchmark.bench_images import Sample, choose_threshold, main, to_probabilities

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper  # noqa: E402

COLORS = {
    "explicite": (255, 0, 0),   # rouge -> le faux modèle répond "NSFW"
    "suggestif": (180, 0, 120),
    "plage": (0, 0, 255),
    "neutre": (0, 255, 0),
}


def make_fake_model(path: Path) -> None:
    """Moyenne par canal puis Gemm : plus l'image est rouge, plus la classe 0 (NSFW) gagne."""
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 32, 32])
    y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 2])
    weights = helper.make_tensor("W", TensorProto.FLOAT, [3, 2], [10, -10, 0, 0, 0, 0])
    bias = helper.make_tensor("B", TensorProto.FLOAT, [2], [-5, 5])
    nodes = [
        helper.make_node("ReduceMean", ["input"], ["m"], axes=[2, 3], keepdims=0),
        helper.make_node("Gemm", ["m", "W", "B"], ["logits"]),
    ]
    graph = helper.make_graph(nodes, "fake", [x], [y], initializer=[weights, bias])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, path)
    path.with_suffix(".json").write_text(json.dumps(
        {"name": "fake", "size": 32, "mean": [0, 0, 0], "std": [1, 1, 1], "nsfw_index": 0}))


def make_dataset(root: Path, per_category: int = 5) -> None:
    rng = np.random.default_rng(0)
    for category, color in COLORS.items():
        folder = root / category
        folder.mkdir(parents=True)
        for i in range(per_category):
            pixels = np.clip(np.array(color) + rng.integers(-20, 20, (40, 40, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(pixels).save(folder / f"{i}.png")
    (root / "neutre" / "corrompue.jpg").write_bytes(b"pas une image")


def test_end_to_end(tmp_path, capsys):
    model = tmp_path / "fake.onnx"
    make_fake_model(model)
    make_dataset(tmp_path / "dataset")
    out = tmp_path / "results"

    assert main([str(tmp_path / "dataset"), "--onnx", str(model), "--out", str(out)]) == 0

    summary = json.loads((out / "summary.json").read_text())[0]
    assert summary["images"] == 20 and summary["errors"] == 1
    assert summary["choice"]["recall"] == 1.0
    assert summary["choice"]["worst_fpr"] == 0.0
    assert summary["trap_categories"] == ["neutre", "plage"]
    assert (out / "fake_scores.csv").read_text().count("\n") == 21
    assert "Seuil retenu" in capsys.readouterr().out


def samples(**scores):
    return [Sample(cat, Path(f"{cat}{i}"), s, 1.0) for cat, values in scores.items() for i, s in enumerate(values)]


def test_threshold_prefers_fewest_false_positives():
    data = samples(explicite=[0.9, 0.8, 0.7, 0.6], plage=[0.65, 0.1], art=[0.2, 0.3])
    choice = choose_threshold(data, target_recall=0.75)
    assert choice.threshold == pytest.approx(0.68)  # milieu de la plage sans faux positif 0.66-0.70
    assert choice.recall == 0.75 and choice.worst_fpr == 0.0


def test_no_threshold_without_positives():
    assert choose_threshold(samples(plage=[0.1]), 0.95) is None


def test_probabilities_are_not_softmaxed_twice():
    assert to_probabilities(np.array([0.2, 0.8])) == pytest.approx([0.2, 0.8])
    assert to_probabilities(np.array([0.0, 0.0])) == pytest.approx([0.5, 0.5])


def test_init_creates_category_folders(tmp_path):
    assert main([str(tmp_path / "dataset"), "--init"]) == 0
    assert sorted(p.name for p in (tmp_path / "dataset").iterdir()) == sorted(
        ["explicite", "suggestif", "plage", "sport", "art", "medical", "neutre"])
