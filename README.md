# Shield — contrôle parental local

Moteur de détection de contenus sexuels qui fonctionne entièrement sur l'appareil
(Desktop → Android → iOS). Aucune image ne quitte la machine.

Étude technique complète : https://claude.ai/artifact/DY6sgysRtUBjvHYdtG9TEt

## Organisation

| Dossier | Contenu |
| --- | --- |
| `research/` | Python : banc d'essai, export et entraînement des modèles (jamais livré) |
| `crates/` | Moteur Rust commun (vision, OCR, texte, vidéo, politique, réseau…) |
| `desktop/` | Agent de session, service système, interface Tauri, installeurs |
| `browser-extension/` | Extension Manifest V3 |
| `android/`, `ios/` | Applications natives (phases 3 et 4) |
| `models/` | Manifeste des modèles (fichiers non versionnés) |
| `policy/` | Politique par défaut et listes de domaines |
| `tests/`, `docs/` | Tests transverses, décisions d'architecture |

## Démarrer : MVP 1, le banc d'essai

```bash
cd research
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # numpy, pillow, onnxruntime, pytest
pytest                              # vérifie l'installation (images synthétiques)

pip install -e ".[export]"          # torch, timm, onnx (~1-2 Go)
python convert/export_marqo.py      # -> ../models/marqo384.onnx + .json

# Préparer research/dataset/<catégorie>/ : explicite, suggestif, plage, sport, art, medical, neutre
python -m benchmark.bench_images dataset --onnx ../models/marqo384.onnx

pip install -e ".[nudenet]"         # optionnel, licence à vérifier
python -m benchmark.bench_images dataset --onnx ../models/marqo384.onnx --nudenet
```

Le rapport donne, par modèle, le seuil qui atteint 95 % de rappel sur `explicite`,
les faux positifs par catégorie piège et la latence. Les scores détaillés vont dans `research/results/`.

**Jeu de données** : uniquement des images d'adultes, de sources dont la licence est connue.
Il reste hors de Git (`.gitignore`) et ne doit jamais contenir d'images issues des appareils d'enfants.

## Rust

Le workspace se compile avec `cargo build` / `cargo test` une fois Rust installé (`rustup`).
