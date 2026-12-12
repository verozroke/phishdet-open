from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from src.collector.models import FeedRecord
from src.collector.store import (
    HTML_FRESH_WINDOW_S,
    HTML_PENDING,
    HTML_SKIPPED_HISTORICAL,
    METHOD_GIT,
    METHOD_LIVE,
    CollectorStore,
)


def rec(url: str, **kw: object) -> FeedRecord:
    return FeedRecord(url=url, source="openphish", **kw)  # type: ignore[arg-type]


def row(store: CollectorStore, url: str) -> sqlite3.Row:
    conn = sqlite3.connect(store.db_path)
    conn.row_factory = sqlite3.Row
    try:
        r = conn.execute("SELECT * FROM urls WHERE url = ?", (url,)).fetchone()
    finally:
        conn.close()
    assert r is not None
    return r


@pytest.fixture()
def store(tmp_path: Path) -> CollectorStore:
    s = CollectorStore(tmp_path / "c.sqlite")
    yield s
    s.close()


def test_first_ingest_counts_new(store: CollectorStore) -> None:
    stats = store.ingest("openphish", [rec("http://a"), rec("http://b")], observed_at=100,
                         method=METHOD_LIVE, ref="h1", now=100)
    assert (stats.n_records, stats.n_new) == (2, 2)
    r = row(store, "http://a")
    assert (r["first_seen_at"], r["last_seen_at"], r["n_snapshots"]) == (100, 100, 1)
    assert r["first_seen_method"] == METHOD_LIVE
    assert r["html_status"] == HTML_PENDING


def test_repeat_observation_updates_last_seen_only(store: CollectorStore) -> None:
    store.ingest("openphish", [rec("http://a")], observed_at=100, method=METHOD_LIVE, ref="h1")
    stats = store.ingest("openphish", [rec("http://a"), rec("http://c")], observed_at=200,
                         method=METHOD_LIVE, ref="h2")
    assert stats.n_new == 1
    r = row(store, "http://a")
    assert (r["first_seen_at"], r["last_seen_at"], r["n_snapshots"]) == (100, 200, 2)


def test_backfill_with_earlier_time_moves_first_seen_back(store: CollectorStore) -> None:
    store.ingest("openphish", [rec("http://a")], observed_at=500, method=METHOD_LIVE, ref="h1", now=500)
    store.ingest("openphish", [rec("http://a")], observed_at=50, method=METHOD_GIT, ref="c1", now=500)
    r = row(store, "http://a")
    assert r["first_seen_at"] == 50
    assert r["first_seen_method"] == METHOD_GIT
    assert r["last_seen_at"] == 500
    assert r["html_status"] == HTML_PENDING


def test_later_backfill_keeps_live_method(store: CollectorStore) -> None:
    store.ingest("openphish", [rec("http://a")], observed_at=50, method=METHOD_LIVE, ref="h1")
    store.ingest("openphish", [rec("http://a")], observed_at=90, method=METHOD_GIT, ref="c1")
    assert row(store, "http://a")["first_seen_method"] == METHOD_LIVE


def test_historical_only_urls_skip_html(store: CollectorStore) -> None:
    store.ingest("openphish", [rec("http://old")], observed_at=10, method=METHOD_GIT, ref="c0")
    assert row(store, "http://old")["html_status"] == HTML_SKIPPED_HISTORICAL


@pytest.mark.parametrize(
    ("age_s", "expected"),
    [(0, HTML_PENDING), (HTML_FRESH_WINDOW_S, HTML_PENDING), (HTML_FRESH_WINDOW_S + 1, HTML_SKIPPED_HISTORICAL)],
)
def test_html_status_depends_on_age_not_method(store: CollectorStore, age_s: int, expected: str) -> None:
    now = 1_000_000
    store.ingest("openphish", [rec("http://u")], observed_at=now - age_s, method=METHOD_GIT,
                 ref="c", now=now)
    assert row(store, "http://u")["html_status"] == expected


def test_live_poll_of_stale_observation_is_skipped(store: CollectorStore) -> None:
    store.ingest("openphish", [rec("http://s")], observed_at=0, method=METHOD_LIVE, ref="h",
                 now=HTML_FRESH_WINDOW_S * 3)
    assert row(store, "http://s")["html_status"] == HTML_SKIPPED_HISTORICAL


@pytest.mark.parametrize(
    ("verified_ago_s", "expected"),
    [(3600, HTML_PENDING), (HTML_FRESH_WINDOW_S, HTML_PENDING),
     (HTML_FRESH_WINDOW_S + 1, HTML_SKIPPED_HISTORICAL), (90 * 24 * 3600, HTML_SKIPPED_HISTORICAL)],
)
def test_fresh_ts_decides_html_status_for_live_poll(store: CollectorStore, verified_ago_s: int,
                                                    expected: str) -> None:
    now = 10_000_000
    r = FeedRecord(url="http://pt", source="phishtank", fresh_ts=now - verified_ago_s)
    store.ingest("phishtank", [r], observed_at=now, method=METHOD_LIVE, ref="h", now=now)
    got = row(store, "http://pt")
    assert got["html_status"] == expected
    assert got["first_seen_at"] == now


def test_fresh_ts_mixed_snapshot(store: CollectorStore) -> None:
    now = 10_000_000
    recs = [FeedRecord(url="http://new", source="phishtank", fresh_ts=now - 60),
            FeedRecord(url="http://old", source="phishtank", fresh_ts=now - 30 * 24 * 3600),
            FeedRecord(url="http://nots", source="phishtank")]
    store.ingest("phishtank", recs, observed_at=now, method=METHOD_LIVE, ref="h", now=now)
    assert row(store, "http://new")["html_status"] == HTML_PENDING
    assert row(store, "http://old")["html_status"] == HTML_SKIPPED_HISTORICAL
    assert row(store, "http://nots")["html_status"] == HTML_PENDING


def test_html_status_not_upgraded_by_later_fresh_observation(store: CollectorStore) -> None:
    store.ingest("openphish", [rec("http://o")], observed_at=0, method=METHOD_GIT, ref="c0",
                 now=10 * HTML_FRESH_WINDOW_S)
    store.ingest("openphish", [rec("http://o")], observed_at=10 * HTML_FRESH_WINDOW_S,
                 method=METHOD_LIVE, ref="h", now=10 * HTML_FRESH_WINDOW_S)
    assert row(store, "http://o")["html_status"] == HTML_SKIPPED_HISTORICAL


def test_source_ts_keeps_minimum_and_ignores_null(store: CollectorStore) -> None:
    store.ingest("phishtank", [FeedRecord("http://p", "phishtank", source_ts=300, source_id="7")],
                 observed_at=400, method=METHOD_LIVE, ref="h1")
    store.ingest("phishtank", [FeedRecord("http://p", "phishtank", source_ts=None)],
                 observed_at=500, method=METHOD_LIVE, ref="h2")
    store.ingest("phishtank", [FeedRecord("http://p", "phishtank", source_ts=250)],
                 observed_at=600, method=METHOD_LIVE, ref="h3")
    r = row(store, "http://p")
    assert r["source_ts"] == 250
    assert r["source_id"] == "7"


def test_same_url_different_sources_are_separate(store: CollectorStore) -> None:
    store.ingest("openphish", [rec("http://x")], observed_at=1, method=METHOD_LIVE, ref="a")
    store.ingest("phishtank", [FeedRecord("http://x", "phishtank")], observed_at=2,
                 method=METHOD_LIVE, ref="b")
    assert store.count_urls() == 2
    assert store.count_urls("openphish") == 1


def test_git_snapshot_idempotency_marker(store: CollectorStore) -> None:
    assert not store.has_git_snapshot("openphish", "c1")
    store.ingest("openphish", [rec("http://a")], observed_at=1, method=METHOD_GIT, ref="c1")
    assert store.has_git_snapshot("openphish", "c1")
    with pytest.raises(sqlite3.IntegrityError):
        store.ingest("openphish", [rec("http://a")], observed_at=1, method=METHOD_GIT, ref="c1")


def test_failed_ingest_is_atomic(store: CollectorStore) -> None:
    store.ingest("openphish", [rec("http://a")], observed_at=1, method=METHOD_GIT, ref="c1")
    with pytest.raises(sqlite3.IntegrityError):
        store.ingest("openphish", [rec("http://new")], observed_at=2, method=METHOD_GIT, ref="c1")
    assert store.count_urls() == 1


def test_fetch_state_roundtrip(store: CollectorStore) -> None:
    empty = store.get_fetch_state("openphish")
    assert empty.last_attempt_at is None
    store.update_fetch_state("openphish", attempt_at=10, success=True, etag='"e1"', sha256="s1")
    store.update_fetch_state("openphish", attempt_at=20, success=False)
    st = store.get_fetch_state("openphish")
    assert (st.last_attempt_at, st.last_success_at, st.etag, st.last_sha256) == (20, 10, '"e1"', "s1")


def test_n_new_across_lookup_chunks(tmp_path: Path) -> None:
    with CollectorStore(tmp_path / "c.sqlite") as store:
        first = store.ingest("openphish", [rec(f"http://h{i}.example/") for i in range(1200)],
                             observed_at=1, method=METHOD_GIT, ref="c1")
        second = store.ingest("openphish", [rec(f"http://h{i}.example/") for i in range(500, 1700)],
                              observed_at=2, method=METHOD_GIT, ref="c2")
        assert (first.n_new, second.n_new) == (1200, 500)
        assert store.count_urls("openphish") == 1700
        assert store.ingest("phishtank", [rec("http://h1.example/")], observed_at=3,
                            method=METHOD_GIT, ref="c3").n_new == 1
        assert store.has_git_snapshot("openphish", "c2") and not store.has_git_snapshot("openphish", "zz")
