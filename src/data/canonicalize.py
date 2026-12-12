from __future__ import annotations

import re
import string
from dataclasses import dataclass
from enum import Enum
from urllib.parse import quote, urlsplit

import idna

_DEFAULT_PORTS = {"http": 80, "https": 443}
_PCT = re.compile(r"%([0-9A-Fa-f]{2})")
_UNRESERVED = frozenset(string.ascii_letters + string.digits + "-._~")
_SAFE_ASCII = "".join(chr(c) for c in range(33, 127))


class RejectReason(str, Enum):

    EMPTY = "empty"
    BAD_SCHEME = "bad_scheme"
    PARSE_ERROR = "parse_error"
    EMPTY_HOST = "empty_host"
    BAD_PORT = "bad_port"
    BAD_IDN = "bad_idn"


class CanonicalizationError(ValueError):

    def __init__(self, reason: RejectReason, url: str) -> None:
        super().__init__(f"{reason.value}: {url[:200]!r}")
        self.reason = reason


@dataclass(frozen=True, slots=True)
class CanonicalURL:

    url: str
    scheme: str
    host: str
    port: int | None
    path: str
    query: str

    @property
    def is_homepage(self) -> bool:
        return self.path == "/" and not self.query


def _normalize_percent(text: str) -> str:

    def repl(m: re.Match[str]) -> str:
        ch = chr(int(m.group(1), 16))
        return ch if ch in _UNRESERVED else f"%{m.group(1).upper()}"

    return _PCT.sub(repl, text)


def _encode_component(text: str) -> str:
    return _normalize_percent(quote(text, safe=_SAFE_ASCII, encoding="utf-8", errors="strict"))


def _encode_host(host: str) -> str:
    host = host.strip().rstrip(".").lower()
    if not host:
        raise ValueError("empty")
    if host.startswith("[") or host.isascii():
        return host
    try:
        return idna.encode(host, uts46=True).decode("ascii")
    except idna.IDNAError:
        return host.encode("idna").decode("ascii")


def canonicalize(raw: str) -> CanonicalURL:
    text = (raw or "").strip()
    if not text:
        raise CanonicalizationError(RejectReason.EMPTY, raw or "")
    try:
        parts = urlsplit(text)
    except ValueError as exc:
        raise CanonicalizationError(RejectReason.PARSE_ERROR, text) from exc

    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS:
        raise CanonicalizationError(RejectReason.BAD_SCHEME, text)

    try:
        port = parts.port
    except ValueError as exc:
        raise CanonicalizationError(RejectReason.BAD_PORT, text) from exc

    hostname = parts.hostname or ""
    if not hostname:
        raise CanonicalizationError(RejectReason.EMPTY_HOST, text)
    try:
        host = _encode_host(hostname)
    except (UnicodeError, ValueError) as exc:
        raise CanonicalizationError(RejectReason.BAD_IDN, text) from exc
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"

    if port == _DEFAULT_PORTS[scheme]:
        port = None

    userinfo = ""
    if "@" in parts.netloc:
        userinfo = _encode_component(parts.netloc.rsplit("@", 1)[0]) + "@"

    try:
        path = _encode_component(parts.path) or "/"
        query = _encode_component(parts.query)
    except UnicodeError as exc:
        raise CanonicalizationError(RejectReason.PARSE_ERROR, text) from exc

    netloc = f"{userinfo}{host}" + (f":{port}" if port is not None else "")
    url = f"{scheme}://{netloc}{path}" + (f"?{query}" if query else "")
    return CanonicalURL(url=url, scheme=scheme, host=host, port=port, path=path, query=query)
