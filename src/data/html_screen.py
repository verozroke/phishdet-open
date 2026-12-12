from __future__ import annotations

import gzip
import hashlib
import html
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from src.data.domains import domain_info

MARKERS_VERSION = "2026-12-08.1"

SCAN_BYTES = 262_144
SHORT_TEXT_CHARS = 50
STUB_MAX_TEXT_CHARS = 2_000

_NOT_WORD = r"(?<![a-z0-9-])"

MARKER_GROUPS: dict[str, tuple[str, ...]] = {
    "parked": (
        r"this domain (?:name )?(?:is|may be) for sale",
        r"buy this domain",
        r"domain (?:name )?is for sale",
        r"this (?:web ?)?page is parked",
        r"parked (?:free|domain)",
        r"domain parking",
        r"sedoparking",
        r"parkingcrew",
        r"parklogic",
        _NOT_WORD + r"bodis\.com",
        _NOT_WORD + r"above\.com",
        _NOT_WORD + r"dan\.com",
        _NOT_WORD + r"sedo\.com",
        r"afternic",
        r"hugedomains",
        r"undeveloped\.com",
        r"(?:this )?domain (?:name )?has expired",
    ),
    "suspended": (
        r"account (?:has been )?suspended",
        r"this (?:account|site|website) has been (?:suspended|disabled)",
        r"(?:site|page|website) has been (?:removed|taken down|blocked)",
        r"phishing (?:site|page|website) (?:has been )?(?:removed|blocked|detected)",
        r"this site has been reported",
        r"deceptive site ahead",
    ),
    "platform_not_found": (
        r"there isn'?t a github pages site here",
        r"deployment_not_found",
        r"the deployment could not be found",
        r"looks like you'?ve followed a broken link",
        r"404: not_found",
        r"no such app",
        r"web site not found",
        r"site not found",
        r"error 1001",
        r"dns resolution error",
    ),
    "server_default": (
        r"welcome to nginx!",
        r"apache2 (?:ubuntu|debian) default page",
        r"<title>\s*it works!?\s*</title>",
        r"iis windows server",
        r"test page for the (?:apache|nginx)",
        r"default web site page",
    ),
    "placeholder": (
        r"coming soon",
        r"under construction",
        r"future home of something quite cool",
    ),
    "directory_listing": (
        r"<title>\s*index of /",
        r"<h1>\s*index of /",
    ),
}

_COMPILED: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    g: tuple((p, re.compile(p)) for p in pats) for g, pats in MARKER_GROUPS.items()
}

_RE_INVISIBLE_OPEN = re.compile(r"<!--|<(script|style|template|noscript)\b", re.I)
_RE_TAG = re.compile(r"<[^<>]*>", re.S)
_RE_WS = re.compile(r"\s+")
_RE_TITLE = re.compile(r"<title\b[^>]*>(.*?)</title\s*>", re.S | re.I)
_RE_ACTIVE = re.compile(r"<(?:form|iframe|script|img|input|a|video|canvas|embed|object)\b", re.I)
_RE_META_REFRESH = re.compile(
    r"<meta\b(?=[^<>]*http-equiv\s*=\s*[\"']?refresh)[^<>]*content\s*=\s*[\"']?\s*\d*\s*;?\s*url\s*=\s*"
    r"[\"']?([^\"'>\s]+)",
    re.I | re.S,
)
_RE_JS_REDIRECT = re.compile(
    r"(?:location(?:\.href)?\s*=\s*|location\.(?:replace|assign)\(\s*)[\"'](https?://[^\"'\s]+)[\"']",
    re.I,
)


@dataclass(frozen=True, slots=True)
class PageScreen:

    body_bytes: int
    sha256: str
    text_chars: int
    has_active: bool
    empty: bool
    markers: dict[str, tuple[str, ...]] = field(default_factory=dict)
    meta_refresh_target: str | None = None
    js_redirect_target: str | None = None

    @property
    def marker_groups(self) -> tuple[str, ...]:
        return tuple(g for g in MARKER_GROUPS if self.markers.get(g))


def _strip_invisible(doc: str) -> str:
    lower = doc.lower()
    out: list[str] = []
    pos = 0
    while True:
        m = _RE_INVISIBLE_OPEN.search(doc, pos)
        if m is None:
            out.append(doc[pos:])
            break
        out.append(doc[pos:m.start()])
        out.append(" ")
        if m.group(1) is None:
            close = lower.find("-->", m.end())
            if close < 0:
                break
            pos = close + 3
        else:
            close = lower.find(f"</{m.group(1).lower()}", m.end())
            if close < 0:
                break
            end = lower.find(">", close)
            pos = len(doc) if end < 0 else end + 1
    return "".join(out)


def visible_text(doc: str) -> str:
    s = _strip_invisible(doc)
    s = _RE_TAG.sub(" ", s)
    return _RE_WS.sub(" ", html.unescape(s)).strip()


def find_markers(head_lower: str) -> dict[str, tuple[str, ...]]:
    out: dict[str, tuple[str, ...]] = {}
    for group, pats in _COMPILED.items():
        hits = tuple(p for p, rx in pats if rx.search(head_lower))
        if hits:
            out[group] = hits
    return out


def page_title(doc: str) -> str:
    m = _RE_TITLE.search(doc)
    return visible_text(m.group(1)) if m else ""


def screen_body(body: bytes, base_url: str | None = None) -> PageScreen:
    doc = body.decode("utf-8", errors="replace")
    text = visible_text(doc)
    head_lower = body[:SCAN_BYTES].decode("utf-8", errors="replace").lower()
    has_active = bool(_RE_ACTIVE.search(head_lower))
    empty = not doc.strip() or (not text and not has_active)
    meta = _RE_META_REFRESH.search(head_lower)
    meta_target: str | None = None
    if meta:
        target = html.unescape(meta.group(1)).strip()
        meta_target = urljoin(base_url, target) if base_url else target
        if not meta_target.lower().startswith(("http://", "https://")):
            meta_target = None
    js = _RE_JS_REDIRECT.search(head_lower)
    return PageScreen(
        body_bytes=len(body),
        sha256=hashlib.sha256(body).hexdigest(),
        text_chars=len(text),
        has_active=has_active,
        empty=empty,
        markers=find_markers(head_lower),
        meta_refresh_target=meta_target,
        js_redirect_target=js.group(1) if js else None,
    )


def read_body(path: Path) -> bytes:
    data = path.read_bytes()
    try:
        return gzip.decompress(data)
    except (OSError, EOFError):
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            return d.decompress(data)
        except zlib.error:
            return b""


def etld1_of(url: str | None) -> str | None:
    if not isinstance(url, str) or not url:
        return None
    try:
        host = urlsplit(url.strip()).hostname
    except ValueError:
        return None
    if not host:
        return None
    host = host.rstrip(".").lower()
    try:
        host = host.encode("idna").decode("ascii")
    except (UnicodeError, ValueError):
        pass
    return domain_info(host).etld1_private


def is_cross_etld1(src_url: str | None, dst_url: str | None) -> bool | None:
    a, b = etld1_of(src_url), etld1_of(dst_url)
    if a is None or b is None:
        return None
    return a != b
