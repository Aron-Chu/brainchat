"""Studio, the design lab's React page, served by the page's own server at ``/studio``.

The built bundle sits in ``studio/`` beside this module and is committed, so ``chatbrain page``
needs no Node. The design lab writes it (``npm run build:engine -- --out <this checkout>`` in
brainchat-design-lab); ``studio/BUILD.json`` names the lab branch and commit that made it.

- ``GET /studio/assets/<file>``: the bundle's hashed JS, CSS and fonts, as files, gzipped for a
  browser that accepts it (its JavaScript is about 1 MB, a quarter of that gzipped);
- ``GET /studio/favicon.svg``: its icon;
- ``GET /studio`` and any other ``GET /studio/<path>``: ``index.html``, so Studio's own router
  reads its link (``/studio/<stream>/<screen>…``) on load and on reload.

The page's bare address ``/`` redirects here while a bundle is built (``app.home``); the older
Moment page stays at ``/page``.

Studio reads ``GET /api/v1/world`` and asks through ``POST /api/v1/ask`` on the same origin
(``page.api``), so it has the page's Host check, its guard against posts from other sites and its
security headers. Two additions to its pictures: ``blob:``, for the Moment card it draws in the
browser when the clipboard won't take a picture, and ``IMAGE_HOSTS``, the public CDNs of Twitch,
7TV, BTTV and FFZ, for emotes and channel pictures (``api.emote_url``, ``pictures``). Nothing else
may load from another host. Without a bundle, ``/studio`` answers 404 and says how to build one.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.gzip import GZipMiddleware

from . import app as app_mod

STUDIO_DIR = Path(__file__).parent / "studio"
PREFIX = "/studio"
ASSETS = f"{PREFIX}/assets/"
# Emote pictures (``api.emote_url``) and channel pictures (``pictures.PICTURE_HOST``).
IMAGE_HOSTS = (
    "https://static-cdn.jtvnw.net",
    "https://cdn.7tv.app",
    "https://cdn.betterttv.net",
    "https://cdn.frankerfacez.com",
)
NO_BUNDLE = (
    "Studio isn't built into this checkout. In brainchat-design-lab run"
    " `npm run build:engine -- --out <this BrainChat checkout>`, then reload."
)


def csp() -> str:
    """The page's Content-Security-Policy, with ``blob:`` images (Studio's drawn card) and pictures
    from ``IMAGE_HOSTS`` (emotes and channel pictures) allowed."""
    page = app_mod.SECURITY_HEADERS["Content-Security-Policy"]
    out = page.replace("img-src 'self';", f"img-src 'self' blob: {' '.join(IMAGE_HOSTS)};")
    if out == page:
        raise RuntimeError("the page's CSP has no img-src 'self'; to widen for Studio")
    return out


def built(root: Path | None = None) -> bool:
    """Whether ``root`` (default ``STUDIO_DIR``) holds a Studio bundle."""
    return ((Path(root) if root is not None else STUDIO_DIR) / "index.html").is_file()


def add_routes(app: FastAPI, root: Path | None = None) -> None:
    """Serve the bundle in ``root`` (default ``STUDIO_DIR``, read when called) at ``/studio``."""
    root = Path(root) if root is not None else STUDIO_DIR
    headers = {"Content-Security-Policy": csp()}
    if (root / "assets").is_dir():  # a mount over a missing folder would fail every request (500)
        assets = GZipMiddleware(StaticFiles(directory=root / "assets"), minimum_size=1024)
        app.mount(ASSETS.rstrip("/"), assets, name="studio-assets")

    @app.get(PREFIX, include_in_schema=False)
    @app.get(PREFIX + "/{rest:path}", include_in_schema=False)
    def studio(rest: str = "") -> Response:
        if rest == "favicon.svg" and (root / "favicon.svg").is_file():
            return FileResponse(root / "favicon.svg", media_type="image/svg+xml")
        if rest.startswith("assets/"):  # only when the bundle has no assets folder
            return PlainTextResponse("No such file.", status_code=404)
        if not built(root):
            return PlainTextResponse(NO_BUNDLE, status_code=404)
        # read on every load: a rebuilt bundle shows on the next reload, no restart
        return HTMLResponse((root / "index.html").read_text(encoding="utf-8"), headers=headers)
