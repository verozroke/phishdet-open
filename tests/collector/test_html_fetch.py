from __future__ import annotations

import asyncio
import gzip
import sqlite3
from pathlib import Path

import httpx
import pytest

import socket

import src.collector.html_fetch as hf
from src.collector.html_fetch import (FetchConfig, build_async_client, html_path, is_public_address, looks_like_html,
                                      run_batch)
from src.collector.models import FeedRecord
from src.collector.store import METHOD_GIT, METHOD_LIVE, CollectorStore

NOW = 2_000_000_000
PAGE = b"<!doctype html><html><body><form action='/x'><input type=password></form></body></html>"


def handler(req: httpx.Request) -> httpx.Response:
    host, path = req.url.host, req.url.path
    if host == "ok.example":
        return httpx.Response(200, content=PAGE, headers={"content-type": "text/html; charset=utf-8"})
    if host == "gz.example":
        return httpx.Response(200, content=gzip.compress(PAGE),
                              headers={"content-type": "text/html", "content-encoding": "gzip"})
    if host == "redir.example" and path == "/":
        return httpx.Response(302, headers={"location": "https://ok.example/landing"})
    if host == "pdf.example":
        return httpx.Response(200, content=b"%PDF-1.4", headers={"content-type": "application/pdf"})
    if host == "notype.example":
        return httpx.Response(200, content=b"  <html><p>x</p></html>")
    if host == "big.example":
        return httpx.Response(200, content=b"<html>" + b"a" * 5000, headers={"content-type": "text/html"})
    if host == "gone.example":
        return httpx.Response(404, content=b"<html>not found</html>", headers={"content-type": "text/html"})
    if host == "slow.example":
        raise httpx.ReadTimeout("slow", request=req)
    if host == "toint.example":
        return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data/"})
    if host == "todns.example":
        return httpx.Response(301, headers={"location": "http://internal.example/admin"})
    if host == "rel.example" and path == "/a":
        return httpx.Response(302, headers={"location": "/b"})
    if host == "rel.example" and path == "/b":
        return httpx.Response(200, content=PAGE, headers={"content-type": "text/html"})
    if host == "loop.example":
        return httpx.Response(302, headers={"location": f"https://loop.example/{int(path.strip('/') or 0) + 1}"})
    if host in ("internal.example", "meta.example", "mixed.example"):
        raise AssertionError(f"request to blocked host {host} must not be sent")
    raise httpx.ConnectError("dns", request=req)


FAKE_DNS = {"internal.example": ["10.0.0.5"], "meta.example": ["169.254.169.254"],
            "mixed.example": ["93.184.216.34", "192.168.1.10"], "cgnat.example": ["100.64.0.1"],
            "v6local.example": ["fe80::1"], "mapped.example": ["::ffff:10.1.2.3"]}


async def fake_resolver(host: str, port: int) -> list[str]:
    if host == "nxdomain.example":
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
    return FAKE_DNS.get(host, ["93.184.216.34"])


@pytest.fixture(autouse=True)
def _no_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hf, "system_resolver", fake_resolver)


def seed(store: CollectorStore, urls: list[str], observed_at: int = NOW - 60) -> None:
    store.ingest("openphish", [FeedRecord(u, "openphish") for u in urls], observed_at=observed_at,
                 method=METHOD_LIVE, ref=str(observed_at), now=observed_at)


def statuses(db: Path) -> dict[str, str]:
    conn = sqlite3.connect(db)
    try:
        return dict(conn.execute("SELECT url, html_status FROM urls").fetchall())
    finally:
        conn.close()


def run(store: CollectorStore, out: Path, cfg: FetchConfig, limit: int = 100) -> dict[str, int]:
    async def go() -> dict[str, int]:
        async with build_async_client(cfg, transport=httpx.MockTransport(handler)) as client:
            return await run_batch(store, client, out, cfg, limit=limit, now=NOW)

    return asyncio.run(go())


@pytest.fixture()
def env(tmp_path: Path) -> tuple[CollectorStore, Path]:
    store = CollectorStore(tmp_path / "db.sqlite")
    yield store, tmp_path / "html"
    store.close()


def test_statuses_and_storage(env: tuple[CollectorStore, Path]) -> None:
    store, out = env
    urls = ["https://ok.example/login", "https://gz.example/", "https://redir.example/",
            "https://pdf.example/f", "https://notype.example/", "https://gone.example/x",
            "https://slow.example/", "https://nxdomain.example/", "http://127.0.0.1/admin", "http://localhost/x"]
    seed(store, urls)
    counts = run(store, out, FetchConfig(max_bytes=1000))
    st = statuses(store.db_path)
    assert st["https://ok.example/login"] == "ok"
    assert st["https://gz.example/"] == "ok"
    assert st["https://redir.example/"] == "ok"
    assert st["https://pdf.example/f"] == "non_html"
    assert st["https://notype.example/"] == "ok"
    assert st["https://gone.example/x"] == "http_error"
    assert st["https://slow.example/"] == "timeout"
    assert st["https://nxdomain.example/"] == "network_error"
    assert st["http://127.0.0.1/admin"] == st["http://localhost/x"] == "blocked_host"
    assert sum(counts.values()) == len(urls)

    saved = html_path(out, "openphish", "https://gz.example/", NOW)
    assert gzip.decompress(saved.read_bytes()) == PAGE

    conn = sqlite3.connect(store.db_path)
    row = conn.execute("SELECT final_url, n_redirects FROM html_fetches WHERE url = ?",
                       ("https://redir.example/",)).fetchone()
    conn.close()
    assert row == ("https://ok.example/landing", 1)


def test_size_limit_truncates(env: tuple[CollectorStore, Path]) -> None:
    store, out = env
    seed(store, ["https://big.example/"])
    run(store, out, FetchConfig(max_bytes=100))
    conn = sqlite3.connect(store.db_path)
    n_bytes, truncated = conn.execute("SELECT n_bytes, truncated FROM html_fetches").fetchone()
    conn.close()
    assert n_bytes == 100 and truncated == 1


def test_queue_newest_first_and_expiry(env: tuple[CollectorStore, Path]) -> None:
    store, _ = env
    seed(store, ["https://old.example/"], observed_at=NOW - 3 * 24 * 3600)
    seed(store, ["https://mid.example/"], observed_at=NOW - 3600)
    seed(store, ["https://new.example/"], observed_at=NOW - 60)
    q = store.pending_html(now=NOW, max_age_s=48 * 3600, limit=10)
    assert [u for _, u, _ in q] == ["https://new.example/", "https://mid.example/"]
    assert statuses(store.db_path)["https://old.example/"] == "expired"


def test_historical_urls_never_fetched(env: tuple[CollectorStore, Path]) -> None:
    store, out = env
    store.ingest("openphish", [FeedRecord("https://ok.example/hist", "openphish")], observed_at=NOW - 10 ** 7,
                 method=METHOD_GIT, ref="c", now=NOW)
    assert run(store, out, FetchConfig()) == {}


def test_limit_respected(env: tuple[CollectorStore, Path]) -> None:
    store, out = env
    seed(store, [f"https://ok.example/p{i}" for i in range(7)])
    assert run(store, out, FetchConfig(), limit=3) == {"ok": 3}
    assert store.html_status_counts() == {"ok": 3, "pending": 4}


@pytest.mark.parametrize(
    ("ct", "head", "expected"),
    [("text/html; charset=utf-8", b"", True), ("application/xhtml+xml", b"", True),
     ("application/json", b"<html>", False), (None, b"\n <!DOCTYPE html>", True), (None, b"%PDF", False)],
)
def test_looks_like_html(ct: str | None, head: bytes, expected: bool) -> None:
    assert looks_like_html(ct, head) is expected


def test_bad_urls_do_not_abort_batch(env: tuple[CollectorStore, Path]) -> None:
    store, out = env
    bad = ["http://[::1/", "http://ex\u200bample.com/", "http://example.com:99999/"]
    good = [f"https://ok.example/p{i}" for i in range(5)]
    seed(store, bad + good)
    counts = run(store, out, FetchConfig())
    st = statuses(store.db_path)
    assert all(st[u] == "ok" for u in good)
    assert st["http://[::1/"] == "invalid_url" and st["http://ex\u200bample.com/"] == "invalid_url"
    assert st["http://example.com:99999/"] in {"invalid_url", "network_error", "error"}
    assert "pending" not in st.values() and sum(counts.values()) == len(bad) + len(good)


def test_unexpected_exception_recorded_as_error(env: tuple[CollectorStore, Path],
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    store, out = env
    seed(store, ["https://boom.example/", "https://ok.example/a"])
    import src.collector.html_fetch as hf

    real = hf.fetch_one

    async def flaky(client, url, cfg):  # type: ignore[no-untyped-def]
        if "boom" in url:
            raise RuntimeError("unexpected")
        return await real(client, url, cfg)

    monkeypatch.setattr(hf, "fetch_one", flaky)
    assert run(store, out, FetchConfig()) == {"error": 1, "ok": 1}
    assert statuses(store.db_path) == {"https://boom.example/": "error", "https://ok.example/a": "ok"}


@pytest.mark.parametrize(("addr", "public"), [
    ("93.184.216.34", True), ("2606:2800:220:1::1", True), ("10.0.0.5", False), ("172.16.3.4", False),
    ("192.168.1.1", False), ("127.0.0.1", False), ("169.254.169.254", False), ("100.64.0.1", False),
    ("0.0.0.0", False), ("::1", False), ("fe80::1%eth0", False), ("fc00::1", False), ("::ffff:10.1.2.3", False),
    ("224.0.0.1", False), ("not-an-ip", False),
])
def test_is_public_address(addr: str, public: bool) -> None:
    assert is_public_address(addr) is public


def test_ssrf_dns_and_redirects(env: tuple[CollectorStore, Path]) -> None:
    store, out = env
    urls = ["https://internal.example/", "https://meta.example/latest", "https://mixed.example/",
            "https://cgnat.example/", "https://v6local.example/", "https://mapped.example/",
            "https://toint.example/", "https://todns.example/", "https://rel.example/a", "https://loop.example/0",
            "ftp://ok.example/file"]
    seed(store, urls)
    counts = run(store, out, FetchConfig())
    st = statuses(store.db_path)
    for u in urls[:8]:
        assert st[u] == "blocked_host", u
    assert st["https://rel.example/a"] == "ok"
    assert st["https://loop.example/0"] == "network_error"
    assert st["ftp://ok.example/file"] == "blocked_host"
    assert sum(counts.values()) == len(urls)
    conn = sqlite3.connect(store.db_path)
    rows = dict(((u, (f, n, e)) for u, f, n, e in conn.execute(
        "SELECT url, final_url, n_redirects, error FROM html_fetches")))
    conn.close()
    assert rows["https://toint.example/"][:2] == ("http://169.254.169.254/latest/meta-data/", 1)
    assert "169.254.169.254" in rows["https://toint.example/"][2]
    assert rows["https://todns.example/"][:2] == ("http://internal.example/admin", 1)
    assert rows["https://rel.example/a"][:2] == ("https://rel.example/b", 1)
    assert rows["https://loop.example/0"][1] == 5 and rows["https://loop.example/0"][2] == "TooManyRedirects"


def test_dns_failure_is_network_error(env: tuple[CollectorStore, Path]) -> None:
    store, out = env
    seed(store, ["https://nxdomain.example/x"])
    run(store, out, FetchConfig())
    conn = sqlite3.connect(store.db_path)
    status, err = conn.execute("SELECT status, error FROM html_fetches").fetchone()
    conn.close()
    assert status == "network_error" and err.startswith("dns: gaierror")


def test_resolver_from_config_overrides_system(env: tuple[CollectorStore, Path]) -> None:
    store, out = env
    seed(store, ["https://ok.example/c"])

    async def everything_internal(host: str, port: int) -> list[str]:
        return ["10.9.8.7"]

    assert run(store, out, FetchConfig(resolver=everything_internal)) == {"blocked_host": 1}
