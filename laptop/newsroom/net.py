"""HTTP: one injectable fetch, one GET at a time, a pause between them, no retries.

``fetch(url, headers) -> (status, headers, body_bytes)`` is the only thing that touches the
network. Tests pass a fake. Any answer other than 2xx or 404 stops that source for the run.
"""

import email.utils
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import timezone

log = logging.getLogger("newsroom.net")

TIMEOUT_S = 10
PAUSE_S = 0.5
MAX_BODY = 5_000_000
_KEY_RE = re.compile(r"(?i)([?&]key=)[^&#\s]*")
# No proxies: urllib would otherwise pick up http_proxy/https_proxy from the environment.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def redact(text: str) -> str:
    """Hide any ``key=`` value in a URL or message."""
    return _KEY_RE.sub(r"\1REDACTED", text)


def urllib_fetch(url: str, headers: dict) -> tuple[int, dict, bytes]:
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with _OPENER.open(request, timeout=TIMEOUT_S) as resp:
            return resp.status, dict(resp.headers.items()), resp.read(MAX_BODY)
    except urllib.error.HTTPError as err:
        with err:
            return err.code, dict(err.headers.items()) if err.headers else {}, err.read(MAX_BODY)


class SourceStop(Exception):
    """A source is done for this run: HTTP 429/403/5xx, no answer, or the YouTube quota."""

    def __init__(self, source: str, reason: str, *, status=None, not_before=None, body=b""):
        super().__init__(f"{source}: {reason}")
        self.source, self.reason, self.status = source, reason, status
        self.not_before, self.body = not_before, body


def retry_after_ms(headers: dict, now_ms: int):
    value = (headers.get("retry-after") or "").strip()
    if not value:
        return None
    if value.isdigit():
        return now_ms + int(value) * 1000
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return int(when.timestamp() * 1000)


class Client:
    def __init__(self, fetch, user_agent: str, now_ms, sleep=time.sleep, pause_s: float = PAUSE_S):
        self.fetch, self.user_agent, self.now_ms = fetch, user_agent, now_ms
        self.sleep, self.pause_s = sleep, pause_s
        self.secrets: tuple[str, ...] = ()
        self._sent = False

    def clean(self, text: str) -> str:
        text = redact(text)
        for secret in self.secrets:
            if secret:
                text = text.replace(secret, "REDACTED")
        return text

    def get_json(self, source: str, base: str, params: dict | None = None):
        """GET ``base?params`` and return the parsed JSON, or None for a 404."""
        url = base + ("?" + urllib.parse.urlencode(params) if params else "")
        if self._sent:
            self.sleep(self.pause_s)
        self._sent = True
        headers = {"User-Agent": self.user_agent, "Accept": "application/json"}
        try:
            status, resp_headers, body = self.fetch(url, headers)
        except Exception as err:  # timeout, DNS, reset: stop the source, try again next run
            raise SourceStop(source, f"no answer ({type(err).__name__}: {self.clean(str(err))})") from None
        log.debug("GET %s -> %s", self.clean(url), status)
        resp_headers = {str(k).lower(): v for k, v in (resp_headers or {}).items()}
        if 200 <= status < 300:
            try:
                return json.loads(body)
            except ValueError:
                raise SourceStop(source, f"HTTP {status} but not JSON", status=status) from None
        if status == 404:
            return None
        raise SourceStop(
            source, f"HTTP {status}", status=status, body=body or b"",
            not_before=retry_after_ms(resp_headers, self.now_ms()),
        )
