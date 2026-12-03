"""Tests hors ligne du téléchargeur Commons."""
from datasets.fetch_commons import parse_page, safe_name

PAGE = {
    "title": "File:Plage de Nice.JPG",
    "imageinfo": [{
        "mime": "image/jpeg",
        "thumburl": "https://upload.wikimedia.org/thumb/a/ab/Plage.JPG/640px-Plage.JPG",
        "descriptionurl": "https://commons.wikimedia.org/wiki/File:Plage_de_Nice.JPG",
        "extmetadata": {"LicenseShortName": {"value": "CC BY-SA 4.0"},
                        "Artist": {"value": "<a href='x'>Jean   Dupont</a>"}},
    }],
}


def test_parse_page_keeps_licence_and_cleans_author():
    item = parse_page(PAGE)
    assert item["licence"] == "CC BY-SA 4.0"
    assert item["auteur"] == "Jean Dupont"


def test_parse_page_rejects_videos_and_unlicensed_files():
    video = {**PAGE, "imageinfo": [{**PAGE["imageinfo"][0], "mime": "video/webm"}]}
    unlicensed = {**PAGE, "imageinfo": [{**PAGE["imageinfo"][0], "extmetadata": {}}]}
    assert parse_page(video) is None
    assert parse_page(unlicensed) is None


def test_safe_name_uses_thumbnail_extension():
    assert safe_name("File:Plage de Nice.JPG", PAGE["imageinfo"][0]["thumburl"]) == "Plage_de_Nice.jpg"
    assert safe_name("File:a/b:c.png", "https://x/640px-c.png.jpg") == "b_c.jpg"  # pas de "/" : reste dans son dossier
