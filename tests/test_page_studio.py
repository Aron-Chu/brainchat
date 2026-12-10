"""Studio at /studio on the page's own server: a bundle in tmp_path, and the committed one."""

from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient

import pagekit
from chatbrain.page import studio

INDEX = (
    '<!doctype html><html><head><title>BrainChat Studio</title>'
    '<script type="module" crossorigin src="/studio/assets/index-abc.js"></script></head>'
    '<body><div id="root"></div></body></html>'
)


@pytest.fixture
def world(tmp_path):
    w = pagekit.build_world(tmp_path)
    yield w
    w.store.close()


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    root = tmp_path / "studio-bundle"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text(INDEX, encoding="utf-8")
    (root / "assets" / "index-abc.js").write_text("export const made_up = 1;\n", encoding="utf-8")
    (root / "favicon.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf-8")
    monkeypatch.setattr(studio, "STUDIO_DIR", root)
    return root


def test_studio_serves_its_page_for_every_link_with_the_page_headers(world, bundle):
    c = pagekit.client(world)
    for path in ("/studio", "/studio/", "/studio/fake3-s1/conversation?t=t1", "/studio/fake3-s1/m/2"):
        r = c.get(path)
        assert r.status_code == 200, path
        assert r.text == INDEX and r.headers["content-type"].startswith("text/html")
        assert r.headers["cache-control"] == "no-store"  # a rebuilt bundle shows on the next reload
        assert r.headers["x-frame-options"] == "DENY" and r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["referrer-policy"] == "same-origin"
        assert r.headers["content-security-policy"] == studio.csp()


def test_the_bare_address_opens_studio_and_the_older_page_stays_at_page(world, bundle):
    c = pagekit.client(world)
    r = c.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/studio"
    assert c.get("/").text == INDEX
    older = c.get("/page")
    assert older.status_code == 200 and "/static/page.js" in older.text
    link = re.search(r'href="(/\?stream=[^"&]+)"', older.text)
    assert link, "the older page links its streams as /?stream=…"
    r = c.get(link.group(1).replace("&amp;", "&"), follow_redirects=False)
    assert r.status_code == 200 and "/static/page.js" in r.text  # older links still open the page
    assert c.get("/?thread=nope", follow_redirects=False).status_code == 400  # still the page's own check


def test_studio_csp_is_the_pages_with_blob_and_cdn_images_only():
    page = pagekit.app_mod.SECURITY_HEADERS["Content-Security-Policy"]
    hosts = "https://static-cdn.jtvnw.net https://cdn.7tv.app https://cdn.betterttv.net https://cdn.frankerfacez.com"
    assert studio.csp() == page.replace("img-src 'self';", f"img-src 'self' blob: {hosts};")
    assert "script-src 'self';" in studio.csp() and "connect-src 'self';" in studio.csp()


def test_every_picture_the_api_names_is_on_a_host_studio_allows():
    from chatbrain.page import api as api_mod
    from chatbrain.page import pictures

    urls = [api_mod.emote_url(e) for e in ("tw-25", "7tv-01ABC", "bttv-0a1b", "ffz-7")]
    urls.append(pictures.picture_url(f"https://{pictures.PICTURE_HOST}/jtv_user_pictures/a.png"))
    for u in urls:
        assert u is not None and any(u.startswith(h + "/") for h in studio.IMAGE_HOSTS), u


def test_studio_assets_are_files_and_a_missing_one_is_404(world, bundle):
    c = pagekit.client(world)
    r = c.get("/studio/assets/index-abc.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert r.headers.get("cache-control") != "no-store"  # hashed names: the browser may keep them
    assert r.headers["x-content-type-options"] == "nosniff"
    assert c.get("/studio/assets/nope.js").status_code == 404  # never the page in a script's place
    assert c.get("/studio/assets/..%2Findex.html").status_code == 404  # nothing outside assets/
    r = c.get("/studio/favicon.svg")
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg+xml")


def test_studio_assets_are_gzipped_for_a_browser_that_takes_it(world, bundle):
    (bundle / "assets" / "big-abc.js").write_text("export const made_up = 1;\n" * 200, encoding="utf-8")
    c = pagekit.client(world)
    gz = c.get("/studio/assets/big-abc.js", headers={"accept-encoding": "gzip"})
    plain = c.get("/studio/assets/big-abc.js", headers={"accept-encoding": "identity"})
    assert gz.status_code == 200 and gz.headers.get("content-encoding") == "gzip"
    assert "content-encoding" not in plain.headers and gz.text == plain.text
    assert gz.headers["x-content-type-options"] == "nosniff"  # the page's headers still apply


def test_studio_answers_only_to_its_own_host(world, bundle):
    c = pagekit.client(world)
    other = TestClient(c.app, base_url="http://evil.example")
    assert other.get("/studio").status_code == 400  # DNS rebinding
    assert other.get("/studio/assets/index-abc.js").status_code == 400


def test_without_a_bundle_studio_says_how_to_build_it(world, tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "STUDIO_DIR", tmp_path / "no-bundle")
    c = pagekit.client(world)
    r = c.get("/studio")
    assert r.status_code == 404 and "npm run build:engine" in r.text
    assert c.get("/studio/assets/index-abc.js").status_code == 404  # not a 500 from a missing folder
    assert c.get("/page").status_code == 200  # the page itself is unchanged
    r = c.get("/", follow_redirects=False)
    assert r.status_code == 200 and "/static/page.js" in r.text  # no Studio to open: / stays the page
    assert not studio.built(tmp_path / "no-bundle")


# --- the bundle committed in page/studio/ -------------------------------------------------------------


def committed() -> str:
    if not studio.built():
        pytest.fail("page/studio/ has no Studio bundle; build it from the design lab (npm run build:engine)")
    return (studio.STUDIO_DIR / "index.html").read_text(encoding="utf-8")


def test_committed_bundle_names_its_lab_commit():
    committed()
    b = json.loads((studio.STUDIO_DIR / "BUILD.json").read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", b["lab_commit"]) and b["lab_branch"]
    assert b["lab_dirty"] is False  # built from a committed lab tree, so the commit says what it is
    assert b["base"] == "/studio/"


def test_committed_bundle_fits_the_page_csp():
    html = committed()
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html)  # no inline script
    assert "<title>BrainChat Studio</title>" in html
    for f in (studio.STUDIO_DIR / "assets").iterdir():
        if f.suffix in (".css", ".js"):
            assert not re.search(r"url\(\s*[\"']?data:", f.read_text(encoding="utf-8")), f.name  # fonts as files
    assert not list(studio.STUDIO_DIR.rglob("*.map"))  # no sourcemaps
    assert not (studio.STUDIO_DIR / "media").exists()  # no fixture clips


def test_committed_bundle_loads_from_the_page(world):
    html = committed()
    c = pagekit.client(world)
    assert c.get("/studio").text == html
    refs = re.findall(r'(?:src|href)="([^"]+)"', html)
    assert any(r.endswith(".js") for r in refs) and any(r.endswith(".css") for r in refs)
    for ref in refs:
        assert ref.startswith("/studio/"), ref
        assert c.get(ref).status_code == 200, ref
    # engine mode: the entry starts by loading the streams from this server (the fixture build drops
    # that branch), and a chunk reads /api/v1/world
    entry = next(r for r in refs if r.endswith(".js") and "/index-" in r)
    assert "Loading streams from BrainChat" in c.get(entry).text
    assert any("/api/v1/world" in f.read_text(encoding="utf-8") for f in (studio.STUDIO_DIR / "assets").glob("*.js"))


def test_committed_bundle_leaves_out_the_labs_mock_ups():
    # Draft, Clips and Find are the design lab's mock-ups (nothing is cut, made or searched): the
    # engine build drops their screens and every control that opened them. Their source stays in the lab.
    committed()
    assets = studio.STUDIO_DIR / "assets"
    for screen in ("DraftScreen", "ClipsScreen", "FindScreen"):
        assert not list(assets.glob(f"{screen}-*")), screen
    js = "".join(f.read_text(encoding="utf-8") for f in assets.glob("*.js"))
    for test_id in ("nav-find", "nav-clips", "composer-attach", "moment-draft", "clip-answer",
                    "answer-go-clips", "inspector-draft", "draft-rail", "connections-allow"):
        assert not re.search(rf"[`\"']{test_id}[`\"']", js), test_id
    # The first load reads the World's index; a stream's counts and Moments come when a screen needs them.
    assert "/api/v1/world/index" in js and "/api/v1/world/streams" in js


def test_committed_bundle_drops_the_labs_words_where_a_person_reads_them():
    # Lines the lab writes about its own demo clips, scenarios, lab bar, design sources and test data
    # are folded out of the engine build where a person would read them on a real stream.
    committed()
    js = "".join(f.read_text(encoding="utf-8") for f in (studio.STUDIO_DIR / "assets").glob("*.js"))
    for words in ("The demo clip is switched off in this scenario.", "Fresh start in the lab bar clears it.",
                  "Test data from the BrainChat lab.", "Has a demo clip", "no lab word for it",
                  "Speech waits on authored transcripts in the lab", "Per-minute counts wait on real counts",
                  "A Moment not in this scenario"):
        assert words not in js, words
    # What it says instead while a screen's streams load: the page's own loading line.
    assert js.count("Loading streams from BrainChat on this PC") >= 2
