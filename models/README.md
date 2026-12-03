# models/

Les fichiers de modèles (`.onnx`, `.tflite`, `.mlpackage`) ne sont pas versionnés.
Ils sont produits par `research/convert/` ou téléchargés, puis référencés dans
`manifest.json` (provenance, licence, empreinte sha256).

Chaque modèle exporté est accompagné d'un fichier `<nom>.json` (taille d'entrée,
normalisation, index de la classe NSFW) lu automatiquement par le banc d'essai.
