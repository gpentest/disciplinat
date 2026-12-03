# ADR 0001 — Moteur en Rust, traitement 100 % local

Statut : accepté — 2026-12-03

## Contexte
Le moteur doit tourner sur Windows, macOS, Linux, Android et iOS, analyser des images non fiables
et ne jamais envoyer de capture d'écran d'enfant vers un serveur.

## Décision
- Moteur commun en Rust, inférence ONNX Runtime (Core ML sur iOS).
- Python réservé à la recherche (`research/`), jamais livré.
- Aucune image ne quitte l'appareil ; le cloud ne sert qu'aux réglages chiffrés, listes et modèles signés.

## Conséquences
Courbe d'apprentissage Rust ; un seul moteur à maintenir ; argument de confidentialité vérifiable.
