from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import ipaddress
import logging
import socket
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx

from src.collector.models import utc_now_epoch
from src.collector.store import CollectorStore
from src.data.domains import is_non_public_host

logger = logging.getLogger("collector.html_fetch")

BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/128.0 Safari/537.36")
HTML_TYPES = ("text/html", "application/xhtml+xml")

Resolver = Callable[[str, int], Awaitable[list[str]]]


async def system_resolver(host: str, port: int) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return sorted({str(info[4][0]) for info in infos})


def is_public_address(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(ip.is_global) and not ip.is_multicast


async def check_target(url: str, resolver: Resolver) -> FetchOutcome | None:
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError as exc:
        return FetchOutcome("invalid_url", {"error": f"{type(exc).__name__}: {str(exc)[:200]}"})
    if parts.scheme not in ("http", "https"):
        return FetchOutcome("blocked_host", {"error": f"scheme {parts.scheme!r} not allowed"})
    if not host:
        return FetchOutcome("blocked_host", {"error": "empty host"})
    if is_non_public_host(host):
        return FetchOutcome("blocked_host", {"error": f"non-public host {host}"[:200]})
    try:
        addrs = await resolver(host, port)
    except (OSError, UnicodeError) as exc:
        return FetchOutcome("network_error", {"error": f"dns: {type(exc).__name__}: {str(exc)[:160]}"})
    if not addrs:
        return FetchOutcome("network_error", {"error": "dns: no addresses"})
    bad = [a for a in addrs if not is_public_address(a)]
    if bad:
        return FetchOutcome("blocked_host", {"error": f"resolves to non-public address {bad[0]}"[:200]})
    return None


@dataclass(frozen=True, slots=True)
class FetchConfig:

    max_bytes: int = 2_000_000
    timeout_s: float = 20.0
    max_redirects: int = 5
    concurrency: int = 16
    max_age_s: int = 48 * 3600
    user_agent: str = BROWSER_UA
    resolver: Resolver | None = None


@dataclass
class FetchOutcome:

    status: str
    fields: dict[str, object] = field(default_factory=dict)
    body: bytes = b""


def looks_like_html(content_type: str | None, head: bytes) -> bool:
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct:
        return ct in HTML_TYPES
    sniff = head[:1024].lstrip().lower()
    return sniff.startswith((b"<!doctype html", b"<html")) or b"<html" in sniff


def html_path(root: Path, source: str, url: str, fetched_at: int) -> Path:
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()
    day = datetime.fromtimestamp(fetched_at, tz=timezone.utc).strftime("%Y-%m-%d")
    return root / source / day / h[:2] / f"{h}.html.gz"


async def fetch_one(client: httpx.AsyncClient, url: str, cfg: FetchConfig) -> FetchOutcome:
    resolver = cfg.resolver or system_resolver
    t0 = time.monotonic()
    current, hops = url, 0
    try:
        while True:
            blocked = await check_target(current, resolver)
            if blocked is not None:
                if hops:
                    blocked.fields.update({"n_redirects": hops, "final_url": current})
                return blocked
            async with client.stream("GET", current) as resp:
                if resp.is_redirect:
                    if hops >= cfg.max_redirects:
                        return FetchOutcome("network_error", {"error": "TooManyRedirects", "n_redirects": hops,
                                                              "elapsed_ms": int((time.monotonic() - t0) * 1000)})
                    current = urljoin(str(resp.url), resp.headers["location"])
                    hops += 1
                    continue
                return await _read_response(resp, cfg, hops, t0)
    except httpx.TimeoutException as exc:
        return FetchOutcome("timeout", {"error": type(exc).__name__,
                                        "elapsed_ms": int((time.monotonic() - t0) * 1000)})
    except httpx.InvalidURL as exc:
        return FetchOutcome("invalid_url", {"error": f"{type(exc).__name__}: {str(exc)[:200]}"})
    except (httpx.HTTPError, ValueError) as exc:
        return FetchOutcome("network_error", {"error": f"{type(exc).__name__}: {str(exc)[:200]}"})


async def _read_response(resp: httpx.Response, cfg: FetchConfig, hops: int, t0: float) -> FetchOutcome:
    chunks: list[bytes] = []
    size = 0
    truncated = False
    try:
        async for chunk in resp.aiter_raw():
            chunks.append(chunk)
            size += len(chunk)
            if size > cfg.max_bytes:
                truncated = True
                break
        body = _decode(b"".join(chunks)[: cfg.max_bytes], resp.headers.get("content-encoding"))
    except httpx.StreamConsumed:
        full = resp.content
        truncated = len(full) > cfg.max_bytes
        body = full[: cfg.max_bytes]
    fields: dict[str, object] = {
        "http_status": resp.status_code,
        "final_url": str(resp.url),
        "n_redirects": hops,
        "content_type": resp.headers.get("content-type"),
        "n_bytes": len(body),
        "truncated": int(truncated),
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
    }
    if resp.status_code >= 400:
        return FetchOutcome("http_error", fields, body)
    if not looks_like_html(resp.headers.get("content-type"), body):
        return FetchOutcome("non_html", fields)
    return FetchOutcome("ok", fields, body)


def _decode(raw: bytes, encoding: str | None) -> bytes:
    enc = (encoding or "").lower().strip()
    try:
        if enc == "gzip":
            return gzip.decompress(raw)
        if enc == "deflate":
            import zlib

            return zlib.decompress(raw)
    except (OSError, EOFError, Exception):  # noqa: BLE001 — усечённый/битый поток: храним как есть
        return raw
    return raw


async def run_batch(store: CollectorStore, client: httpx.AsyncClient, out_root: Path, cfg: FetchConfig,
                    *, limit: int, now: int | None = None) -> dict[str, int]:
    now = utc_now_epoch() if now is None else now
    queue = store.pending_html(now=now, max_age_s=cfg.max_age_s, limit=limit)
    sem = asyncio.Semaphore(cfg.concurrency)
    counts: dict[str, int] = {}

    async def work(source: str, url: str) -> None:
        async with sem:
            try:
                out = await fetch_one(client, url, cfg)
            except Exception as exc:  # noqa: BLE001 — один URL не должен обрывать пакет (см. docstring модуля)
                logger.warning("unexpected error on %r: %s: %s", url[:200], type(exc).__name__, str(exc)[:200])
                out = FetchOutcome("error", {"error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        fetched_at = utc_now_epoch() if now is None else now
        if out.status in ("ok", "http_error") and out.body:
            path = html_path(out_root, source, url, fetched_at)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(gzip.compress(out.body, mtime=0))
            out.fields["path"] = str(path)
            out.fields["sha256"] = hashlib.sha256(out.body).hexdigest()
        store.record_html_fetch(source, url, attempt_at=fetched_at, status=out.status, fields=out.fields)
        counts[out.status] = counts.get(out.status, 0) + 1

    await asyncio.gather(*(work(s, u) for s, u, _ in queue))
    return counts


def build_async_client(cfg: FetchConfig, transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers={"User-Agent": cfg.user_agent, "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
                 "Accept-Encoding": "gzip, deflate"},
        timeout=httpx.Timeout(cfg.timeout_s),
        follow_redirects=False,
        transport=transport,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch raw HTML for fresh phishing URLs.")
    ap.add_argument("--db", type=Path, default=Path("data/collector/collector.sqlite"))
    ap.add_argument("--out", type=Path, default=Path("data/raw/html"))
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = FetchConfig(concurrency=args.concurrency)

    async def go() -> dict[str, int]:
        async with build_async_client(cfg) as client:
            with CollectorStore(args.db) as store:
                return await run_batch(store, client, args.out, cfg, limit=args.limit)

    counts = asyncio.run(go())
    logger.info("html batch: %s", counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
