"""Exact recipe photos shared by every profile, with a local offline cache.

The catalogue index is local. A small background queue downloads missing images;
the recommendation API never waits for this queue. EATWISE_PHOTOS_ONLINE=0 uses
only local files. No recipe is removed or reranked to obtain a photograph.
"""
import base64
import html
from io import BytesIO
import json
import os
from pathlib import Path
from queue import Full, Queue
import re
from threading import Lock, Thread
from time import monotonic
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen
from uuid import uuid4

from PIL import Image
import streamlit as st


PHOTO_DIR = Path(__file__).resolve().parent / "assets" / "recipe-photos"
INDEX_PATH = PHOTO_DIR / "catalog_photo_sources.json"
MIMES = {"JPEG": ("jpg", "image/jpeg"), "PNG": ("png", "image/png"),
         "WEBP": ("webp", "image/webp")}
LEAF = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360">
<rect width="640" height="360" fill="#EAF1E7"/>
<path d="M293 216c-6-47 22-73 69-76-4 46-29 77-69 76z" fill="#AABAAE"/>
<path d="M287 222l57-59" stroke="#FBF7EF" stroke-width="4" stroke-linecap="round"/>
</svg>'''
LEAF_URI = "data:image/svg+xml;base64," + base64.b64encode(LEAF.encode()).decode()


def read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def exact_urls(recipe_id, values):
    if not re.fullmatch(r"r_[0-9]+", str(recipe_id)):
        return []
    expected = int(recipe_id[2:])
    accepted = []
    for url in values if isinstance(values, list) else []:
        parsed = urlparse(str(url))
        match = re.search(r"/img/recipes/([0-9/]+)/[^/]+$", parsed.path)
        if (parsed.scheme == "https" and parsed.hostname == "img.sndimg.com"
                and match and int(match[1].replace("/", "")) == expected):
            accepted.append(str(url))
    return list(dict.fromkeys(accepted))[:3]


def download_image(url):
    with urlopen(Request(url, headers={"Accept": "image/*"}), timeout=8) as response:
        content = response.read(12 * 1024 * 1024 + 1)
    if len(content) > 12 * 1024 * 1024:
        raise ValueError("Image too large")
    with Image.open(BytesIO(content)) as image:
        if image.format not in MIMES or min(image.size) < 100:
            raise ValueError("Not a usable recipe image")
        suffix, mime = MIMES[image.format]
        image.verify()
    return content, suffix, mime


class PhotoCache:
    def __init__(self, folder, index_path, online=True, downloader=None):
        self.folder = Path(folder)
        self.auto = self.folder / "auto"
        self.entries = read_json(Path(index_path)).get("entries", {})
        self.online = online
        self.downloader = downloader or download_image
        self.work = Queue(maxsize=128)
        self.lock = Lock()
        self.pending = set()
        self.attempted = {}
        if online:
            for _ in range(3):
                Thread(target=self._worker, daemon=True).start()

    def _local(self, folder, recipe_id, entry):
        filename = entry.get("file", "")
        mime = entry.get("mime")
        if (not filename or Path(filename).name != filename
                or not filename.startswith(recipe_id + ".")
                or mime not in {item[1] for item in MIMES.values()}):
            return None
        try:
            content = (folder / filename).read_bytes()
        except OSError:
            return None
        return {"uri": "data:" + mime + ";base64," + base64.b64encode(content).decode(),
                "local": True, "urls": []}

    def image_for(self, recipe_id):
        if not re.fullmatch(r"r_[0-9]+", str(recipe_id)):
            return {"local": False, "urls": []}
        legacy = read_json(self.folder / "photos.json").get(recipe_id, {})
        local = self._local(self.folder, recipe_id, legacy)
        if local:
            return local
        entry = read_json(self.auto / (recipe_id + ".json"))
        local = self._local(self.auto, recipe_id, entry)
        if local:
            return local
        urls = exact_urls(recipe_id, self.entries.get(recipe_id, []))
        if self.online and urls:
            with self.lock:
                now = monotonic()
                if recipe_id not in self.pending and now - self.attempted.get(recipe_id, -1e10) >= 30:
                    try:
                        self.work.put_nowait((recipe_id, urls))
                        self.pending.add(recipe_id)
                        self.attempted[recipe_id] = now
                    except Full:
                        pass
            return {"local": False, "urls": urls}
        return {"local": False, "urls": []}

    def _worker(self):
        while True:
            recipe_id, urls = self.work.get()
            try:
                self.auto.mkdir(parents=True, exist_ok=True)
                ignore = self.auto / ".gitignore"
                if not ignore.exists():
                    ignore.write_text("*.tmp\n", encoding="utf-8")
                for url in urls:
                    temporary = None
                    metadata_temp = None
                    try:
                        content, suffix, mime = self.downloader(url)
                        filename = recipe_id + "." + suffix
                        temporary = self.auto / (recipe_id + "." + uuid4().hex + ".tmp")
                        temporary.write_bytes(content)
                        temporary.replace(self.auto / filename)
                        metadata = {"recipe_id": recipe_id, "file": filename, "mime": mime,
                                    "image_url": url, "status": "downloaded"}
                        metadata_temp = self.auto / (recipe_id + "." + uuid4().hex + ".tmp")
                        metadata_temp.write_text(json.dumps(metadata), encoding="utf-8")
                        metadata_temp.replace(self.auto / (recipe_id + ".json"))
                        break
                    except Exception:
                        # A photo failure must not break the recipe list.
                        continue
                    finally:
                        for path in (temporary, metadata_temp):
                            if path is not None:
                                path.unlink(missing_ok=True)
            except Exception:
                pass
            finally:
                with self.lock:
                    self.pending.discard(recipe_id)
                self.work.task_done()


@st.cache_resource(show_spinner=False)
def _cache(folder, index_path, stamp, online):
    return PhotoCache(folder, index_path, online=online)


def cache():
    try:
        stamp = INDEX_PATH.stat().st_mtime_ns
    except OSError:
        stamp = 0
    return _cache(str(PHOTO_DIR), str(INDEX_PATH), stamp,
                  os.getenv("EATWISE_PHOTOS_ONLINE", "1") != "0")


def photo_html(recipe_id, title="Recipe", rank=None):
    image = cache().image_for(str(recipe_id))
    sources = [image["uri"]] if image.get("uri") else image["urls"]
    backgrounds = [f'url("{quote(url, safe=":/?=&,%+;#")}")' for url in sources]
    backgrounds.append(f'url("{LEAF_URI}")')
    style = (
        "position:relative;width:100%;aspect-ratio:16/9;border-radius:16px;"
        "overflow:hidden;background-color:#EAF1E7;background-position:center;"
        "background-size:cover;background-image:" + ",".join(backgrounds)
    )
    label = title if sources else "No source photo for " + title
    badge = (f'<span style="position:absolute;top:12px;left:12px;background:#FBF7EF;'
             f'color:#17302A;padding:4px 12px;border-radius:999px;font-weight:700">'
             f'#{int(rank)}</span>') if rank is not None else ""
    return (f'<div class="ew-photo" role="img" aria-label="{html.escape(label, quote=True)}" '
            f'style="{html.escape(style, quote=True)}">{badge}</div>')


def render_photo(recipe_id, rank):
    st.markdown(photo_html(recipe_id, rank=rank), unsafe_allow_html=True)
