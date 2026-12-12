from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import httpx
import pandas as pd
import pytest

from src.data.config import load_config
from src.data.benign_cc import (
    CANDIDATE_COLUMNS,
    crawls_in_window,
    extract_candidates,
    fetch_index_paths,
    parse_collinfo,
    select_files_evenly,
)

UTC = timezone.utc


def _row(url: str, host: str, reg: str, status: int = 200, mime: str = "text/html") -> dict[str, object]:
    return {
        "url": url, "url_host_name": host, "url_host_registered_domain": reg,
        "fetch_time": pd.Timestamp("2025-11-03 10:00:00"), "fetch_status": status,
        "content_mime_detected": mime, "warc_filename": "crawl-data/x.warc.gz",
        "warc_record_offset": 100, "warc_record_length": 2000,
        "url_surtkey": "ignored", "content_languages": "eng",
    }


@pytest.fixture()
def index_file(tmp_path: Path) -> Path:
    rows = [_row(f"https://www.pop.com/p{i}", "www.pop.com", "pop.com") for i in range(10)]
    rows += [_row(f"https://t{i}.pages.dev/", f"t{i}.pages.dev", "pages.dev") for i in range(4)]
    rows += [_row(f"https://t0.pages.dev/page{i}", "t0.pages.dev", "pages.dev") for i in range(5)]
    rows += [
        _row("https://unknown.org/", "unknown.org", "unknown.org"),
        _row("https://www.pop.com/404", "www.pop.com", "pop.com", status=404),
        _row("https://www.pop.com/f.pdf", "www.pop.com", "pop.com", mime="application/pdf"),
    ]
    path = tmp_path / "part-00000.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def run_extract(path: Path, cap: int = 3, seed: int = 1) -> pd.DataFrame:
    return extract_candidates(
        duckdb.connect(), str(path), "CC-MAIN-2025-47",
        allowed_domains={"pop.com", "pages.dev"}, platform_domains={"pages.dev"},
        per_group_cap=cap, seed=seed,
    )


def test_filters_and_columns(index_file: Path) -> None:
    df = run_extract(index_file, cap=100)
    assert list(df.columns) == CANDIDATE_COLUMNS
    assert not df["url"].str.contains("unknown.org|404|pdf").any()
    assert (df["crawl"] == "CC-MAIN-2025-47").all()
    assert len(df) == 10 + 4 + 5


def test_cap_per_domain_and_per_platform_tenant(index_file: Path) -> None:
    df = run_extract(index_file, cap=3)
    per = df.groupby("url_host_name").size()
    assert per["www.pop.com"] == 3
    assert per["t0.pages.dev"] == 3
    assert per[[f"t{i}.pages.dev" for i in range(1, 4)]].eq(1).all()


def test_deterministic_and_seed_dependent(index_file: Path) -> None:
    a, b = run_extract(index_file, seed=1), run_extract(index_file, seed=1)
    pd.testing.assert_frame_equal(a, b)
    picks = {tuple(run_extract(index_file, seed=s).query("url_host_name=='www.pop.com'")["url"]) for s in range(6)}
    assert len(picks) > 1


class TestSelectFiles:
    paths = [f"cc-index/table/cc-main/warc/crawl=X/subset=warc/part-{i:05d}.parquet" for i in range(300)]

    def test_even_coverage(self) -> None:
        sel = select_files_evenly(self.paths, 4, seed=7, salt="CC-MAIN-2025-47")
        idx = [self.paths.index(p) for p in sel]
        assert len(sel) == 4
        assert all(i * 75 <= v < (i + 1) * 75 for i, v in enumerate(idx))

    def test_deterministic_and_salted(self) -> None:
        a = select_files_evenly(self.paths, 4, 7, "CC-MAIN-2025-47")
        assert a == select_files_evenly(list(reversed(self.paths)), 4, 7, "CC-MAIN-2025-47")
        assert a != select_files_evenly(self.paths, 4, 7, "CC-MAIN-2025-51")

    def test_n_larger_than_list(self) -> None:
        assert select_files_evenly(self.paths[:3], 10, 1, "x") == sorted(self.paths[:3])


def test_collinfo_window() -> None:
    payload = [
        {"id": "CC-MAIN-2025-38", "from": "2025-09-05T00:00:00", "to": "2025-09-19T00:00:00"},
        {"id": "CC-MAIN-2025-43", "from": "2025-10-04T00:00:00", "to": "2025-10-18T00:00:00"},
        {"id": "CC-MAIN-2026-40", "from": "2026-09-25T00:00:00", "to": "2026-10-09T00:00:00"},
        {"id": "broken"},
    ]
    crawls = parse_collinfo(payload)
    win = crawls_in_window(crawls, datetime(2025, 10, 1, tzinfo=UTC), datetime(2026, 10, 1, tzinfo=UTC))
    assert [c.crawl_id for c in win] == ["CC-MAIN-2025-43"]


def test_fetch_index_paths_filters_subset() -> None:
    body = gzip.compress(
        b"cc-index/table/cc-main/warc/crawl=C/subset=warc/part-0.parquet\n"
        b"cc-index/table/cc-main/warc/crawl=C/subset=robotstxt/part-0.parquet\n"
        b"cc-index/table/cc-main/warc/crawl=C/subset=warc/part-1.parquet\n"
    )

    def h(req: httpx.Request) -> httpx.Response:
        assert req.url.path.endswith("/crawl-data/C/cc-index-table.paths.gz")
        return httpx.Response(200, content=body)

    paths = fetch_index_paths(httpx.Client(transport=httpx.MockTransport(h)), "C")
    assert paths == [
        "cc-index/table/cc-main/warc/crawl=C/subset=warc/part-0.parquet",
        "cc-index/table/cc-main/warc/crawl=C/subset=warc/part-1.parquet",
    ]


class TestCacheGuard:

    def test_accepts_matching_meta(self, tmp_path: Path) -> None:
        from src.data.benign_cc import SAMPLER_VERSION, check_cache

        sig = {"sampler_version": SAMPLER_VERSION, "tranco_sha256": "aa", "seed": 1}
        check_cache(tmp_path, sig)
        (tmp_path / "_meta.json").write_text(json.dumps(sig))
        check_cache(tmp_path, sig)

    def test_rejects_other_tranco_or_version(self, tmp_path: Path) -> None:
        from src.data.benign_cc import CacheMismatchError, check_cache

        sig = {"sampler_version": 2, "tranco_sha256": "aa"}
        (tmp_path / "_meta.json").write_text(json.dumps(sig))
        with pytest.raises(CacheMismatchError, match="tranco_sha256"):
            check_cache(tmp_path, {**sig, "tranco_sha256": "bb"})
        with pytest.raises(CacheMismatchError, match="sampler_version"):
            check_cache(tmp_path, {**sig, "sampler_version": 3})

    def test_legacy_cache_without_version_is_v1(self, tmp_path: Path) -> None:
        from src.data.benign_cc import CacheMismatchError, check_cache

        (tmp_path / "_meta.json").write_text(json.dumps({"seed": 1, "crawls": []}))
        with pytest.raises(CacheMismatchError, match="sampler_version"):
            check_cache(tmp_path, {"sampler_version": 2, "seed": 1})

    def test_signature_tracks_tranco_file(self, tmp_path: Path) -> None:
        from dataclasses import replace

        from src.data.benign_cc import cache_signature

        tr = tmp_path / "t.csv"
        tr.write_text("1,a.com\n")
        cfg = replace(load_config(Path("configs/corpus_v2.yaml")), tranco_path=tr)
        s1 = cache_signature(cfg)
        tr.write_text("1,b.com\n")
        assert cache_signature(cfg)["tranco_sha256"] != s1["tranco_sha256"]
        assert s1["tranco_list_id"] == cfg.tranco_list_id


def _load_by_executemany(con: duckdb.DuckDBPyConnection, name: str, domains: object) -> int:
    con.execute(f"CREATE OR REPLACE TEMP TABLE {name}(domain VARCHAR)")
    rows = [(d,) for d in sorted(domains)] if domains else []
    if rows:
        con.executemany(f"INSERT INTO {name} VALUES (?)", rows)
    return len(rows)


def test_vectorized_domain_load_gives_identical_candidates(index_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.benign_cc as bcc

    new = run_extract(index_file, cap=3, seed=5)
    monkeypatch.setattr(bcc, "load_domain_table", _load_by_executemany)
    old = run_extract(index_file, cap=3, seed=5)
    pd.testing.assert_frame_equal(new, old)


def test_domain_table_replaced_between_calls(index_file: Path) -> None:
    con = duckdb.connect()
    kw = dict(platform_domains={"pages.dev"}, per_group_cap=100, seed=1)
    both = extract_candidates(con, str(index_file), "C", allowed_domains={"pop.com", "pages.dev"}, **kw)
    only = extract_candidates(con, str(index_file), "C", allowed_domains={"pages.dev"}, **kw)
    assert (both["url_host_registered_domain"] == "pop.com").any()
    assert set(only["url_host_registered_domain"]) == {"pages.dev"}


def test_load_domain_table_empty_and_none() -> None:
    from src.data.benign_cc import load_domain_table

    con = duckdb.connect()
    for value in (None, set()):
        assert load_domain_table(con, "allowed", value) == 0
        assert con.execute("SELECT COUNT(*) FROM allowed").fetchone() == (0,)
    assert con.execute("SELECT data_type FROM information_schema.columns WHERE table_name='allowed'").fetchone() == ("VARCHAR",)


def test_load_domain_table_is_fast() -> None:
    import time

    from src.data.benign_cc import load_domain_table

    con = duckdb.connect()
    domains = {f"d{i}.example" for i in range(300_000)}
    t0 = time.monotonic()
    assert load_domain_table(con, "allowed", domains) == 300_000
    assert time.monotonic() - t0 < 5.0
    assert con.execute("SELECT COUNT(DISTINCT domain) FROM allowed").fetchone() == (300_000,)


def _http_exc(code: int) -> duckdb.HTTPException:
    return duckdb.HTTPException(f"HTTP Error: HTTP GET error on 'https://data.commoncrawl.org/x.parquet' (HTTP {code} Reason)")


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_http_exc(503), True),
        (_http_exc(500), True),
        (_http_exc(429), True),
        (_http_exc(404), False),
        (_http_exc(403), False),
        (duckdb.IOException("IO Error: Connection timed out"), True),
        (duckdb.IOException("IO Error: No files found that match the pattern"), False),
        (duckdb.BinderException("column not found"), False),
        (ValueError("bad"), False),
    ],
)
def test_is_transient(exc: BaseException, expected: bool) -> None:
    from src.data.benign_cc import is_transient

    assert is_transient(exc) is expected


def test_is_transient_httpx() -> None:
    from src.data.benign_cc import is_transient

    req = httpx.Request("GET", "https://data.commoncrawl.org/x")
    assert is_transient(httpx.HTTPStatusError("x", request=req, response=httpx.Response(503, request=req)))
    assert not is_transient(httpx.HTTPStatusError("x", request=req, response=httpx.Response(404, request=req)))
    assert is_transient(httpx.ConnectError("boom", request=req))


def test_with_retries_recovers_after_503() -> None:
    from src.data.benign_cc import with_retries

    calls = {"n": 0}
    delays: list[float] = []

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise _http_exc(503)
        return "ok"

    assert with_retries(flaky, "t", sleep=delays.append) == "ok"
    assert delays == [30.0, 60.0]


def test_with_retries_permanent_error_not_retried() -> None:
    from src.data.benign_cc import with_retries

    delays: list[float] = []

    def broken() -> None:
        raise _http_exc(404)

    with pytest.raises(duckdb.HTTPException):
        with_retries(broken, "t", sleep=delays.append)
    assert delays == []


def test_with_retries_gives_up_with_capped_backoff() -> None:
    from src.data.benign_cc import with_retries

    delays: list[float] = []

    def always() -> None:
        raise _http_exc(503)

    with pytest.raises(duckdb.HTTPException):
        with_retries(always, "t", attempts=8, sleep=delays.append)
    assert delays == [30.0, 60.0, 120.0, 240.0, 480.0, 600.0, 600.0]
