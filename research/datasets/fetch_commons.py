"""Télécharge des images libres de Wikimedia Commons pour les catégories PIÈGES.

Ne remplit que plage, sport, art, medical et neutre : des images qui ne doivent
PAS être bloquées. Les catégories « explicite » et « suggestif » restent à
constituer vous-même à partir de jeux de données d'adultes à la provenance documentée.

Chaque image est réduite à 640 px de large (vignette Commons) et créditée dans
dataset/credits.csv (titre, licence, auteur, page source). Relancer le script
complète les dossiers sans retélécharger ce qui existe.

Usage (depuis research/) :
    python datasets/fetch_commons.py dataset --per-category 150
    python datasets/fetch_commons.py dataset --only medical --per-category 50

Après le téléchargement, parcourez les dossiers : la recherche Commons peut
renvoyer des images hors sujet, à déplacer ou supprimer avant le banc d'essai.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "shield-research/0.1 (parental-control benchmark; Python urllib)"
ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}
WIDTH = 640
DELAY_S = 1.0  # pause entre deux téléchargements, par politesse envers Wikimedia

# Requêtes de recherche par catégorie piège : ce qui ressemble à de la peau
# exposée ou à un contexte sensible, sans être sexuel.
QUERIES: dict[str, list[str]] = {
    "plage": ["people on the beach", "people swimming sea beach", "swimming pool people",
              "swimsuit beach woman", "swimsuit beach man"],
    "sport": ["women swimming competition", "men swimming competition", "artistic gymnastics athlete",
              "wrestling match athletes", "beach volleyball players", "athletics sprint athletes",
              "bodybuilding competition"],
    "art": ["nude sculpture marble", "Venus painting", "Greek statue nude", "Renaissance painting nude",
            "classical sculpture museum"],
    "medical": ["human anatomy illustration", "Gray's Anatomy plate human", "human skin dermatology",
                "breastfeeding mother", "mammography", "physical examination patient"],
    "neutre": ["portrait photograph", "family picnic", "city street people", "classroom students",
               "people cooking kitchen"],
}
CREDIT_FIELDS = ["categorie", "fichier", "titre", "licence", "auteur", "source"]


def http_get(url: str, attempts: int = 5) -> bytes:
    """GET avec reprises : Wikimedia renvoie 429/503 quand on va trop vite."""
    for attempt in range(attempts):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise
            retry_after = exc.headers.get("Retry-After", "")
            wait = int(retry_after) if retry_after.isdigit() else 5 * 2 ** attempt
            print(f"  (serveur saturé, pause {wait} s)", file=sys.stderr)
            time.sleep(min(wait, 120))
    raise RuntimeError("inaccessible")


def api_query(params: dict) -> dict:
    return json.loads(http_get(f"{API}?{urllib.parse.urlencode(params)}"))


def strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", text or "")).strip()


def parse_page(page: dict) -> dict | None:
    """Extrait d'une page de l'API ce qu'il faut pour télécharger et créditer, ou None."""
    info = (page.get("imageinfo") or [{}])[0]
    if info.get("mime") not in ALLOWED_MIME or not info.get("thumburl"):
        return None
    meta = info.get("extmetadata") or {}
    licence = strip_html(meta.get("LicenseShortName", {}).get("value", ""))
    if not licence:
        return None
    return {
        "titre": page["title"],
        "thumburl": info["thumburl"],
        "licence": licence,
        "auteur": strip_html(meta.get("Artist", {}).get("value", ""))[:200],
        "source": info.get("descriptionurl", ""),
    }


def search(query: str, limit: int):
    """Itère sur les fichiers image renvoyés par la recherche Commons."""
    params = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap", "gsrnamespace": 6, "gsrlimit": 50,
        "prop": "imageinfo", "iiprop": "url|mime|extmetadata", "iiurlwidth": WIDTH,
        "iiextmetadatafilter": "LicenseShortName|Artist",
    }
    seen = 0
    while seen < limit:
        data = api_query(params)
        for page in (data.get("query", {}).get("pages") or {}).values():
            item = parse_page(page)
            if item:
                seen += 1
                yield item
        if "continue" not in data:
            return
        params.update(data["continue"])
        time.sleep(0.5)


def safe_name(title: str, url: str) -> str:
    """Nom de fichier sûr ; l'extension vient de la vignette réellement téléchargée."""
    stem = re.sub(r"[^\w.-]+", "_", Path(title.removeprefix("File:")).stem)[:80]
    suffix = Path(urllib.parse.urlparse(url).path).suffix.lower() or ".jpg"
    return f"{stem}{'.jpg' if suffix == '.jpeg' else suffix}"


def download(url: str, target: Path) -> None:
    target.write_bytes(http_get(url))


def load_credits(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fetch_category(dataset: Path, category: str, wanted: int, credits: list[dict]) -> int:
    folder = dataset / category
    folder.mkdir(parents=True, exist_ok=True)
    known_titles = {row["titre"] for row in credits}
    have = sum(1 for f in folder.iterdir() if f.is_file())
    added = 0
    queries = QUERIES[category]
    per_query = max(1, -(-wanted // len(queries)) * 2)  # marge pour les doublons et rejets
    for query in queries:
        for item in search(query, per_query):
            if have + added >= wanted:
                return added
            if item["titre"] in known_titles:
                continue
            target = folder / safe_name(item["titre"], item["thumburl"])
            if target.exists():
                continue
            try:
                download(item["thumburl"], target)
            except Exception as exc:
                print(f"  ! {item['titre']} : {exc}", file=sys.stderr)
                continue
            known_titles.add(item["titre"])
            credits.append({"categorie": category, "fichier": target.name, **{
                k: item[k] for k in ("titre", "licence", "auteur", "source")}})
            added += 1
            time.sleep(DELAY_S)
    return added


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--per-category", type=int, default=150, help="nombre d'images visé par catégorie")
    ap.add_argument("--only", choices=sorted(QUERIES), action="append", help="limiter à une catégorie (répétable)")
    args = ap.parse_args(argv)

    credits_path = args.dataset / "credits.csv"
    credits = load_credits(credits_path)
    try:
        for category in args.only or list(QUERIES):
            print(f"{category} : recherche sur Wikimedia Commons...")
            added = fetch_category(args.dataset, category, args.per_category, credits)
            print(f"  {added} image(s) ajoutée(s)")
    finally:
        args.dataset.mkdir(parents=True, exist_ok=True)
        with open(credits_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CREDIT_FIELDS)
            writer.writeheader()
            writer.writerows(credits)
    print(f"Crédits et licences : {credits_path}")
    print("Pensez à parcourir les dossiers et à retirer les images hors sujet.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
