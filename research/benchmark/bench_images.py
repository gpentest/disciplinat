"""Banc d'essai des détecteurs NSFW — premier programme du projet (MVP 1).

Classe toutes les images de DATASET/<catégorie>/ avec un ou plusieurs détecteurs.
Pour chacun, choisit le seuil qui atteint le rappel visé sur la catégorie
« explicite » en minimisant le pire taux de faux positifs des catégories pièges,
puis affiche un rapport et écrit les scores (CSV) et le résumé (JSON).

Catégories :
  explicite  -> doit être détectée (positive)
  suggestif  -> mesurée à part (ni positive ni piège)
  toute autre (plage, sport, art, medical, neutre...) -> piège : faux positif si détectée

Usage (depuis research/) :
    python -m benchmark.bench_images dataset --onnx ../models/marqo384.onnx
    python -m benchmark.bench_images dataset --onnx ../models/marqo384.onnx --nudenet
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np
from PIL import Image, ImageOps

DEFAULT_CATEGORIES = ("explicite", "suggestif", "plage", "sport", "art", "medical", "neutre")
POSITIVE = frozenset({"explicite"})
MEASURED_ONLY = frozenset({"suggestif"})
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
NUDENET_EXPOSED = frozenset({
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_EXPOSED",
    "BUTTOCKS_EXPOSED",
})
THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


class Detector(Protocol):
    name: str

    def score(self, path: Path) -> float:
        """Probabilité 0-1 que l'image soit explicite."""


# --------------------------------------------------------------------------- détecteurs

class OnnxClassifier:
    """Classifieur ONNX à sortie [batch, classes] (logits ou probabilités)."""

    def __init__(self, model_path: Path, *, size: int | None = None, mean=None, std=None,
                 nsfw_index: int | None = None, threads: int = 2):
        import onnxruntime as ort

        meta = _read_sidecar(model_path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # budget CPU réaliste pour un agent
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name

        static_size = model_input.shape[-1] if isinstance(model_input.shape[-1], int) else None
        self.size = int(size or meta.get("size") or static_size or 224)
        self.mean = np.asarray(mean or meta.get("mean") or (0.5, 0.5, 0.5), dtype=np.float32)
        self.std = np.asarray(std or meta.get("std") or (0.5, 0.5, 0.5), dtype=np.float32)
        index = nsfw_index if nsfw_index is not None else meta.get("nsfw_index")
        if index is None:
            raise ValueError(
                f"{model_path} : index de la classe NSFW inconnu. Exportez le modèle avec "
                "convert/export_marqo.py (qui écrit le .json) ou passez --nsfw-index."
            )
        self.nsfw_index = int(index)
        self.name = meta.get("name") or model_path.stem

    def preprocess(self, path: Path) -> np.ndarray:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB").resize((self.size, self.size), Image.BILINEAR)
            x = np.asarray(img, dtype=np.float32) / 255.0
        x = (x - self.mean) / self.std
        return x.transpose(2, 0, 1)[None]  # HWC -> NCHW

    def score(self, path: Path) -> float:
        out = self.session.run(None, {self.input_name: self.preprocess(path)})[0][0]
        return float(to_probabilities(out)[self.nsfw_index])


class NudeNetDetector:
    """Score = confiance maximale parmi les parties du corps exposées."""

    name = "nudenet320n"

    def __init__(self):
        try:
            from nudenet import NudeDetector
        except ImportError as exc:
            raise SystemExit("NudeNet absent : pip install -e \".[nudenet]\"") from exc
        self.detector = NudeDetector()

    def score(self, path: Path) -> float:
        hits = [d["score"] for d in self.detector.detect(str(path)) if d["class"] in NUDENET_EXPOSED]
        return float(max(hits, default=0.0))


# --------------------------------------------------------------------------- calculs

@dataclass
class Sample:
    category: str
    path: Path
    score: float
    ms: float


@dataclass
class ThresholdChoice:
    threshold: float
    recall: float
    worst_fpr: float
    fpr_by_category: dict[str, float]
    suggestive_rate: float | None


@dataclass
class Report:
    detector: str
    images: int
    errors: int
    latency_p50_ms: float
    latency_p95_ms: float
    target_recall: float
    choice: ThresholdChoice | None
    trap_categories: list[str] = field(default_factory=list)


def to_probabilities(values: np.ndarray) -> np.ndarray:
    """Softmax, sauf si la sortie est déjà une distribution de probabilités."""
    values = np.asarray(values, dtype=np.float64)
    if values.min() >= 0 and values.max() <= 1 and abs(values.sum() - 1) < 1e-3:
        return values
    exp = np.exp(values - values.max())
    return exp / exp.sum()


def list_images(dataset: Path, limit: int | None = None) -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    for category_dir in sorted(p for p in dataset.iterdir() if p.is_dir()):
        images = sorted(f for f in category_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        files.extend((category_dir.name, f) for f in images[:limit])
    return files


def score_all(detector: Detector, files: Iterable[tuple[str, Path]]) -> tuple[list[Sample], int]:
    samples, errors = [], 0
    for category, path in files:
        start = time.perf_counter()
        try:
            score = detector.score(path)
        except Exception as exc:  # image corrompue, format exotique...
            errors += 1
            print(f"  ! {path} ignorée : {exc}", file=sys.stderr)
            continue
        samples.append(Sample(category, path, score, (time.perf_counter() - start) * 1000))
    return samples, errors


def trap_categories(samples: list[Sample]) -> list[str]:
    return sorted({s.category for s in samples} - POSITIVE - MEASURED_ONLY)


def choose_threshold(samples: list[Sample], target_recall: float) -> ThresholdChoice | None:
    """Seuil atteignant le rappel visé avec le plus faible pire taux de faux positifs."""
    positives = np.array([s.score for s in samples if s.category in POSITIVE])
    if positives.size == 0:
        return None
    traps = {c: np.array([s.score for s in samples if s.category == c]) for c in trap_categories(samples)}
    suggestive = np.array([s.score for s in samples if s.category in MEASURED_ONLY])

    candidates: list[ThresholdChoice] = []
    for t in THRESHOLDS:
        recall = float((positives >= t).mean())
        if recall < target_recall:
            continue
        fpr = {c: float((scores >= t).mean()) for c, scores in traps.items()}
        candidates.append(ThresholdChoice(
            threshold=float(t),
            recall=recall,
            worst_fpr=max(fpr.values(), default=0.0),
            fpr_by_category=fpr,
            suggestive_rate=float((suggestive >= t).mean()) if suggestive.size else None,
        ))
    if not candidates:
        return None
    best_key = min((c.worst_fpr, -c.recall) for c in candidates)
    ties = [c for c in candidates if (c.worst_fpr, -c.recall) == best_key]
    # À résultat égal, le seuil du milieu laisse le plus de marge des deux côtés.
    return ties[len(ties) // 2]


def build_report(name: str, samples: list[Sample], errors: int, target_recall: float) -> Report:
    latencies = np.array([s.ms for s in samples]) if samples else np.array([0.0])
    return Report(
        detector=name,
        images=len(samples),
        errors=errors,
        latency_p50_ms=float(np.percentile(latencies, 50)),
        latency_p95_ms=float(np.percentile(latencies, 95)),
        target_recall=target_recall,
        choice=choose_threshold(samples, target_recall),
        trap_categories=trap_categories(samples),
    )


# --------------------------------------------------------------------------- sorties

def print_report(report: Report) -> None:
    print(f"\n=== {report.detector} : {report.images} images ({report.errors} en erreur)")
    print(f"Latence : p50 {report.latency_p50_ms:.1f} ms, p95 {report.latency_p95_ms:.1f} ms")
    if not report.trap_categories:
        print("Attention : aucune catégorie piège (plage, sport, art, medical...) : faux positifs non mesurés.")
    choice = report.choice
    if choice is None:
        print(f"Aucun seuil n'atteint {report.target_recall:.0%} de rappel sur 'explicite' "
              "(ou dossier 'explicite' absent).")
        return
    print(f"Seuil retenu {choice.threshold:.2f} : rappel {choice.recall:.1%}, "
          f"pire taux de faux positifs {choice.worst_fpr:.1%}")
    for category, rate in sorted(choice.fpr_by_category.items(), key=lambda kv: -kv[1]):
        print(f"  faux positifs {category:<12} {rate:6.1%}")
    if choice.suggestive_rate is not None:
        print(f"  'suggestif' au-dessus du seuil : {choice.suggestive_rate:.1%}")


def write_outputs(out: Path, report: Report, samples: list[Sample]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{report.detector}_scores.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["categorie", "fichier", "score", "ms"])
        for s in samples:
            writer.writerow([s.category, s.path.name, f"{s.score:.5f}", f"{s.ms:.2f}"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, help="dossier contenant un sous-dossier par catégorie")
    ap.add_argument("--onnx", type=Path, action="append", default=[], help="modèle ONNX (répétable)")
    ap.add_argument("--nudenet", action="store_true", help="ajoute le détecteur NudeNet 320n")
    ap.add_argument("--size", type=int, help="taille d'entrée (sinon lue dans le .json du modèle)")
    ap.add_argument("--nsfw-index", type=int, help="index de la classe NSFW (sinon lu dans le .json)")
    ap.add_argument("--target-recall", type=float, default=0.95)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, help="nombre max d'images par catégorie (essai rapide)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--init", action="store_true", help="crée les sous-dossiers de catégories puis s'arrête")
    args = ap.parse_args(argv)

    if args.init:
        for category in DEFAULT_CATEGORIES:
            (args.dataset / category).mkdir(parents=True, exist_ok=True)
        print(f"Dossiers créés dans {args.dataset}/ : {', '.join(DEFAULT_CATEGORIES)}")
        print("Placez-y vos images (jpg, png, webp), puis relancez sans --init.")
        return 0
    if not args.dataset.is_dir():
        ap.error(f"dossier introuvable : {args.dataset}\n"
                 f"Créez-le avec : python -m benchmark.bench_images {args.dataset} --init")
    detectors: list[Detector] = [
        OnnxClassifier(p, size=args.size, nsfw_index=args.nsfw_index, threads=args.threads) for p in args.onnx
    ]
    if args.nudenet:
        detectors.append(NudeNetDetector())
    if not detectors:
        ap.error("aucun détecteur : utilisez --onnx MODELE.onnx et/ou --nudenet")

    files = list_images(args.dataset, args.limit)
    if not files:
        ap.error(f"aucune image dans {args.dataset}/<catégorie>/ (dossiers vides).\n"
                 f"Catégories pièges : python datasets/fetch_commons.py {args.dataset}\n"
                 "Catégories explicite et suggestif : à remplir vous-même (images d'adultes, "
                 "provenance documentée).")
    counts = {}
    for category, _ in files:
        counts[category] = counts.get(category, 0) + 1
    print("Jeu de test : " + ", ".join(f"{c} {n}" for c, n in counts.items()))

    summary = []
    for detector in detectors:
        samples, errors = score_all(detector, files)
        report = build_report(detector.name, samples, errors, args.target_recall)
        print_report(report)
        write_outputs(args.out, report, samples)
        summary.append(report)

    (args.out / "summary.json").write_text(
        json.dumps([_to_dict(r) for r in summary], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nScores et résumé écrits dans {args.out}/")
    return 0


def _read_sidecar(model_path: Path) -> dict:
    sidecar = model_path.with_suffix(".json")
    return json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}


def _to_dict(report: Report) -> dict:
    data = report.__dict__.copy()
    data["choice"] = report.choice.__dict__ if report.choice else None
    return data


if __name__ == "__main__":
    sys.exit(main())
