from __future__ import annotations

import gzip
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from datetime import datetime, timezone

from src.collector.http import FetchError, fetch_conditional, retry_after_seconds
from src.collector.poll import LockBusy, file_lock, poll_once
from src.collector.sources import SOURCES, SourceSpec
from src.collector.store import CollectorStore

FEED_V1 = b"http://a.example/login\nhttp://b.example/\n"
FEED_V2 = b"http://b.example/\nhttp://c.example/verify?id=1\n"


def client_for(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def no_sleep(_: float) -> None:
    return None


class TestFetchConditional:
    def test_200_returns_validators(self) -> None:
        def h(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=FEED_V1, headers={"ETag": '"v1"', "Last-Modified": "LM"})

        res = fetch_conditional(client_for(h), "https://feed.test/x", sleep=no_sleep)
        assert (res.status, res.content, res.etag, res.last_modified) == (200, FEED_V1, '"v1"', "LM")

    def test_sends_validators_and_handles_304(self) -> None:
        seen: dict[str, str | None] = {}

        def h(req: httpx.Request) -> httpx.Response:
            seen["inm"] = req.headers.get("If-None-Match")
            seen["ims"] = req.headers.get("If-Modified-Since")
            return httpx.Response(304)

        res = fetch_conditional(client_for(h), "https://feed.test/x", etag='"v1"',
                                last_modified="LM", sleep=no_sleep)
        assert res.not_modified and res.etag == '"v1"'
        assert seen == {"inm": '"v1"', "ims": "LM"}

    def test_retries_transient_then_succeeds(self) -> None:
        calls = {"n": 0}
        delays: list[float] = []

        def h(req: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(503) if calls["n"] < 3 else httpx.Response(200, content=b"ok")

        res = fetch_conditional(client_for(h), "https://feed.test/x", sleep=delays.append)
        assert res.content == b"ok" and calls["n"] == 3
        assert delays == [2.0, 4.0]

    def test_retries_transport_errors(self) -> None:
        calls = {"n": 0}

        def h(req: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.ConnectError("boom", request=req)
            return httpx.Response(200, content=b"ok")

        assert fetch_conditional(client_for(h), "https://feed.test/x", sleep=no_sleep).content == b"ok"

    def test_permanent_error_no_retry(self) -> None:
        calls = {"n": 0}

        def h(req: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(403)

        with pytest.raises(FetchError, match="403"):
            fetch_conditional(client_for(h), "https://feed.test/x", sleep=no_sleep)
        assert calls["n"] == 1

    def test_429_without_retry_after_fails_fast(self) -> None:
        calls = {"n": 0}
        delays: list[float] = []

        def h(req: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(429, headers={"Server": "cloudflare"})

        with pytest.raises(FetchError, match=r"rate limited.*Retry-After=None.*Server='cloudflare'"):
            fetch_conditional(client_for(h), "https://feed.test/x", sleep=delays.append)
        assert calls["n"] == 1 and delays == []

    def test_429_with_long_retry_after_fails_fast(self) -> None:
        calls = {"n": 0}

        def h(req: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(429, headers={"Retry-After": "3600"})

        with pytest.raises(FetchError, match="Retry-After='3600'"):
            fetch_conditional(client_for(h), "https://feed.test/x", sleep=no_sleep)
        assert calls["n"] == 1

    def test_429_with_short_retry_after_waits_exactly_then_succeeds(self) -> None:
        calls = {"n": 0}
        delays: list[float] = []

        def h(req: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(429, headers={"Retry-After": "7"})
            return httpx.Response(200, content=b"ok")

        res = fetch_conditional(client_for(h), "https://feed.test/x", sleep=delays.append)
        assert res.content == b"ok" and delays == [7.0]

    def test_gives_up_after_max_attempts(self) -> None:
        def h(req: httpx.Request) -> httpx.Response:
            return httpx.Response(509)

        with pytest.raises(FetchError, match="gave up after 3"):
            fetch_conditional(client_for(h), "https://feed.test/x", max_attempts=3, sleep=no_sleep)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("120", 120.0),
        (" 0 ", 0.0),
        ("-5", 0.0),
        ("Wed, 01 Oct 2026 16:10:00 GMT", 600.0),
        ("Wed, 01 Oct 2026 15:50:00 GMT", 0.0),
        ("soon", None),
    ],
)
def test_retry_after_seconds(value: str | None, expected: float | None) -> None:
    now = datetime(2026, 10, 1, 16, 0, 0, tzinfo=timezone.utc)
    assert retry_after_seconds(value, now=now) == expected


@pytest.fixture()
def spec() -> SourceSpec:
    base = SOURCES["openphish"]
    return SourceSpec(name=base.name, url="https://feed.test/feed.txt", parser=base.parser,
                      min_interval_s=3600, raw_suffix=base.raw_suffix)


class FakeFeed:

    def __init__(self) -> None:
        self.body = FEED_V1
        self.version = 1
        self.requests = 0

    def handler(self, req: httpx.Request) -> httpx.Response:
        self.requests += 1
        etag = f'"v{self.version}"'
        if req.headers.get("If-None-Match") == etag:
            return httpx.Response(304)
        return httpx.Response(200, content=self.body, headers={"ETag": etag})


def test_poll_end_to_end(tmp_path: Path, spec: SourceSpec) -> None:
    feed = FakeFeed()
    raw_dir = tmp_path / "raw"
    with CollectorStore(tmp_path / "db.sqlite") as store, client_for(feed.handler) as client:
        out1 = poll_once(spec, store, client, raw_dir, now=1_000_000)
        assert (out1.status, out1.n_records, out1.n_new) == ("ingested", 2, 2)
        raw_files = list(raw_dir.rglob("*.gz"))
        assert len(raw_files) == 1
        assert gzip.decompress(raw_files[0].read_bytes()) == FEED_V1

        out2 = poll_once(spec, store, client, raw_dir, now=1_000_100)
        assert out2.status == "skipped_interval" and feed.requests == 1

        out3 = poll_once(spec, store, client, raw_dir, now=1_004_000)
        assert out3.status == "not_modified"

        feed.body, feed.version = FEED_V2, 2
        out4 = poll_once(spec, store, client, raw_dir, now=1_008_000)
        assert (out4.status, out4.n_new) == ("ingested", 1)
        assert len(list(raw_dir.rglob("*.gz"))) == 2
        assert store.count_urls("openphish") == 3


def test_poll_same_content_without_etag_not_resaved(tmp_path: Path, spec: SourceSpec) -> None:
    def h(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=FEED_V1)

    raw_dir = tmp_path / "raw"
    with CollectorStore(tmp_path / "db.sqlite") as store, client_for(h) as client:
        poll_once(spec, store, client, raw_dir, now=0)
        out = poll_once(spec, store, client, raw_dir, now=10_000)
        assert out.status == "ingested" and out.n_new == 0
        assert len(list(raw_dir.rglob("*.gz"))) == 1


def test_poll_error_records_attempt(tmp_path: Path, spec: SourceSpec) -> None:
    def h(req: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    with CollectorStore(tmp_path / "db.sqlite") as store, client_for(h) as client:
        out = poll_once(spec, store, client, tmp_path / "raw", now=42)
        assert out.status == "error"
        st = store.get_fetch_state("openphish")
        assert st.last_attempt_at == 42 and st.last_success_at is None


def test_file_lock_is_exclusive(tmp_path: Path) -> None:
    lock = tmp_path / "x.lock"
    with file_lock(lock):
        with pytest.raises(LockBusy):
            with file_lock(lock):
                pass
    with file_lock(lock):
        pass


@pytest.mark.parametrize(("elapsed", "polled"), [(3600 - 24, True), (3600 - 600, True), (3600 - 601, False),
                                                 (100, False)])
def test_min_interval_has_slack_for_timer_jitter(tmp_path: Path, spec: SourceSpec, elapsed: int,
                                                 polled: bool) -> None:
    feed = FakeFeed()
    with CollectorStore(tmp_path / "db.sqlite") as store, client_for(feed.handler) as client:
        poll_once(spec, store, client, tmp_path / "raw", now=1_000_000)
        out = poll_once(spec, store, client, tmp_path / "raw", now=1_000_000 + elapsed)
    assert (out.status != "skipped_interval") is polled
    assert feed.requests == (2 if polled else 1)
