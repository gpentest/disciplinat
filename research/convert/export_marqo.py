"""Exporte Marqo/nsfw-image-detection-384 en ONNX et vérifie l'export (étape 2).

Produit deux fichiers :
  - <out>.onnx : le modèle
  - <out>.json : taille d'entrée, normalisation, labels, index de la classe NSFW,
                 lus automatiquement par benchmark/bench_images.py

Usage (depuis research/) :
    pip install -e ".[export]"
    python convert/export_marqo.py --out ../models/marqo384.onnx
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TOLERANCE = 1e-3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="Marqo/nsfw-image-detection-384", help="dépôt Hugging Face timm")
    ap.add_argument("--out", type=Path, default=Path("../models/marqo384.onnx"))
    ap.add_argument("--nsfw-index", type=int, help="à fournir si les labels du modèle ne sont pas lisibles")
    args = ap.parse_args()

    import onnxruntime as ort
    import timm
    import torch

    model = timm.create_model(f"hf_hub:{args.repo}", pretrained=True).eval()
    cfg = model.pretrained_cfg
    size = int(cfg["input_size"][-1])
    labels = list(cfg.get("label_names") or [])
    print(f"Modèle : {args.repo}")
    print(f"  entrée {size}x{size}, mean {cfg['mean']}, std {cfg['std']}, crop_pct {cfg.get('crop_pct')}")
    print(f"  labels : {labels or 'non fournis'}")

    nsfw_index = args.nsfw_index
    if nsfw_index is None:
        nsfw_index = next((i for i, name in enumerate(labels) if name.strip().lower() == "nsfw"), None)
    if nsfw_index is None:
        print("ERREUR : impossible de trouver la classe NSFW dans les labels. Relancez avec --nsfw-index.")
        return 1
    print(f"  index de la classe NSFW : {nsfw_index}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    example = torch.randn(1, 3, size, size)
    torch.onnx.export(
        model,
        example,
        str(args.out),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # Vérification : PyTorch et ONNX doivent donner les mêmes sorties.
    batch = torch.randn(4, 3, size, size)
    with torch.no_grad():
        expected = model(batch).numpy()
    session = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    got = session.run(None, {"input": batch.numpy()})[0]
    max_diff = float(np.abs(expected - got).max())
    print(f"Écart max PyTorch / ONNX : {max_diff:.2e} (tolérance {TOLERANCE:.0e})")
    if max_diff > TOLERANCE:
        print("ERREUR : l'export ONNX ne reproduit pas le modèle d'origine.")
        return 1

    sidecar = {
        "name": args.out.stem,
        "source": f"hf_hub:{args.repo}",
        "size": size,
        "mean": list(map(float, cfg["mean"])),
        "std": list(map(float, cfg["std"])),
        "labels": labels,
        "nsfw_index": nsfw_index,
        "max_abs_diff": max_diff,
    }
    args.out.with_suffix(".json").write_text(json.dumps(sidecar, indent=2, ensure_ascii=False))
    print(f"OK : {args.out} et {args.out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
