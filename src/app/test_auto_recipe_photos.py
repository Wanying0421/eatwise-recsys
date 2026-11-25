"""Photo identity, background loading and offline-cache checks; no network used."""
import base64
import json
from pathlib import Path
from threading import Event

from src.app import auto_recipe_photos as photos


GOOD = "https://img.sndimg.com/food/image/upload/v1/img/recipes/33/67/1/chicken.jpg"
OTHER = "https://img.sndimg.com/food/image/upload/v1/img/recipes/69/17/3/meatballs.jpg"


def make_cache(tmp_path, entries, online=False, downloader=None):
    index = tmp_path / "sources.json"
    index.write_text(json.dumps({"entries": entries}), encoding="utf-8")
    return photos.PhotoCache(tmp_path, index, online=online, downloader=downloader)


def test_photo_urls_must_match_the_exact_recipe_id():
    assert photos.exact_urls("r_33671", [GOOD, OTHER]) == [GOOD]
    assert photos.exact_urls("r_69173", [GOOD, OTHER]) == [OTHER]
    assert photos.exact_urls("r_33671", [GOOD.replace("img.sndimg.com", "example.com")]) == []
    assert photos.exact_urls("../../outside", [GOOD]) == []


def test_existing_photos_work_offline(tmp_path):
    content = b"existing-local-photo"
    (tmp_path / "r_33671.jpg").write_bytes(content)
    (tmp_path / "photos.json").write_text(json.dumps({
        "r_33671": {"file": "r_33671.jpg", "mime": "image/jpeg"}
    }), encoding="utf-8")
    cache = make_cache(tmp_path, {}, online=False)
    image = cache.image_for("r_33671")
    assert image["local"]
    assert base64.b64decode(image["uri"].split(",", 1)[1]) == content
    assert not cache.image_for("r_69173")["local"]


def test_foreign_recipe_file_is_never_reused(tmp_path):
    (tmp_path / "r_69173.jpg").write_bytes(b"another-recipe")
    (tmp_path / "photos.json").write_text(json.dumps({
        "r_33671": {"file": "r_69173.jpg", "mime": "image/jpeg"}
    }), encoding="utf-8")
    cache = make_cache(tmp_path, {}, online=False)
    assert not cache.image_for("r_33671")["local"]


def test_loading_does_not_wait_and_new_cache_works_offline(tmp_path):
    release = Event()
    entered = Event()
    calls = []
    content = b"downloaded-photo-bytes"

    def download(url):
        calls.append(url)
        entered.set()
        assert release.wait(5)
        return content, "jpg", "image/jpeg"

    cache = make_cache(tmp_path, {"r_33671": [GOOD]}, online=True, downloader=download)
    image = cache.image_for("r_33671")
    assert image["urls"] == [GOOD]
    assert entered.wait(5)
    assert not (tmp_path / "auto/r_33671.json").exists()
    # Another profile requesting the same recipe reuses the pending download.
    assert cache.image_for("r_33671")["urls"] == [GOOD]
    release.set()
    cache.work.join()
    assert calls == [GOOD]
    image = cache.image_for("r_33671")
    assert image["local"]
    offline = make_cache(tmp_path, {}, online=False)
    assert offline.image_for("r_33671")["local"]
    assert base64.b64decode(offline.image_for("r_33671")["uri"].split(",", 1)[1]) == content
    assert not list((tmp_path / "auto").glob("*.tmp"))


def test_failed_photo_uses_another_photo_of_the_same_recipe(tmp_path):
    alternate = GOOD.replace("chicken.jpg", "another-chicken.jpg")
    calls = []

    def download(url):
        calls.append(url)
        if url == GOOD:
            raise OSError("First photo disappeared")
        return b"another-valid-photo", "jpg", "image/jpeg"

    cache = make_cache(tmp_path, {"r_33671": [GOOD, alternate]}, online=True, downloader=download)
    cache.image_for("r_33671")
    cache.work.join()
    assert calls == [GOOD, alternate]
    assert cache.image_for("r_33671")["local"]
    assert cache.image_for("r_69173")["urls"] == []


def test_source_absent_or_offline_never_triggers_a_download(tmp_path):
    calls = []
    cache = make_cache(tmp_path, {"r_33671": [GOOD]}, online=False, downloader=calls.append)
    assert cache.image_for("r_33671")["urls"] == []
    assert cache.image_for("r_69173")["urls"] == []
    assert calls == []


def test_html_escapes_titles_and_shows_a_neutral_placeholder(tmp_path, monkeypatch):
    cache = make_cache(tmp_path, {}, online=False)
    monkeypatch.setattr(photos, "cache", lambda: cache)
    rendered = photos.photo_html("r_33671", '<script>alert("x")</script>', rank=3)
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "#3" in rendered
    assert photos.LEAF_URI in rendered
    assert "Photo unavailable" not in rendered
