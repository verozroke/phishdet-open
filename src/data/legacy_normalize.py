from __future__ import annotations

from urllib.parse import urlparse, urlunparse


def legacy_normalize(url: str) -> str | None:
    u = (url or "").strip().lower()
    if not u:
        return None
    if not (u.startswith("http://") or u.startswith("https://")):
        u = "http://" + u
    try:
        s = u.strip()
        if "://" not in s:
            s = "http://" + s
        p = urlparse(s)
        scheme = (p.scheme or "http").lower()
        if scheme not in ("http", "https"):
            return None
        netloc = (p.netloc or "").lower()
        if not netloc:
            return None
        path = p.path or ""
        if path != "/":
            path = path.rstrip("/")
        if not path:
            path = "/"
        return urlunparse((scheme, netloc, path, "", "", ""))
    except Exception:  # noqa: BLE001 — как в легаси: любая ошибка разбора → невалидный URL
        return None
