from __future__ import annotations

import gzip
import json
from dataclasses import replace
from pathlib import Path

import duckdb
import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data.benign_cc import (
    PLATFORM_SAMPLER_VERSION,
    CacheMismatchError,
    MonthTargets,
    RowGroup,
    cache_signature,
    candidate_files,
    crawls_from_meta,
    load_crawls,
    check_cache,
    is_homepage_url,
    md5_rank,
    extract_candidates,
    month_targets,
    prefix_range,
    read_row_groups,
    run,
    sampling_units,
    spread_order,
    supply,
    surt_prefix,
    van_der_corput,
)
from src.data.config import CorpusConfig, load_config

CRAWL = "CC-MAIN-2025-47"


def surt(url: str) -> str:
    rest = url.split("://", 1)[1]
    host, _, path = rest.partition("/")
    labels = host.split(".")
    if labels[0] == "www":
        labels = labels[1:]
    return ",".join(reversed(labels)) + ")/" + path


def row(url: str, reg: str, status: int = 200) -> dict[str, object]:
    host = url.split("://", 1)[1].split("/", 1)[0]
    return {
        "url_surtkey": surt(url), "url": url, "url_host_name": host, "url_host_registered_domain": reg,
        "fetch_time": pd.Timestamp("2025-11-15 10:00:00", tz="UTC"), "fetch_status": status,
        "content_mime_detected": "text/html", "warc_filename": "crawl-data/x.warc.gz",
        "warc_record_offset": 1, "warc_record_length": 2,
    }


def write_index(path: Path, rows: list[dict[str, object]], rg_size: int) -> None:
    df = pd.DataFrame(rows).sort_values("url_surtkey", ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path, row_group_size=rg_size)


def test_van_der_corput() -> None:
    assert [van_der_corput(i) for i in range(5)] == [0.0, 0.5, 0.25, 0.75, 0.125]


def test_spread_order_is_permutation_and_prefix_is_even() -> None:
    order = spread_order(100, 42, CRAWL)
    assert sorted(order) == list(range(100))
    first = sorted(order[:10])
    gaps = [b - a for a, b in zip(first, first[1:], strict=False)]
    assert max(gaps) <= 20
    assert spread_order(100, 42, CRAWL) == order
    assert spread_order(100, 42, "CC-MAIN-2025-51") != order
    assert spread_order(0, 1, "x") == [] and spread_order(1, 1, "x") == [0]


def test_surt_prefix_range_covers_tenants_only() -> None:
    lo, hi = prefix_range(surt_prefix("pages.dev"))
    assert (lo, hi) == ("dev,pages,", "dev,pages-")
    assert lo <= "dev,pages,foo)/x" < hi
    assert not lo <= "dev,pages)/" < hi
    assert not lo <= "dev,pagesx,a)/" < hi
    assert surt_prefix("ipfs.dweb.link") == "link,dweb,ipfs,"


@pytest.fixture()
def index_file(tmp_path: Path) -> Path:
    rows = [row(f"https://www.pop.com/p{i:02d}", "pop.com") for i in range(12)]
    rows += [row("https://www.pop.com/", "pop.com"), row("https://long.org/a", "long.org"),
             row("https://long.org/", "long.org"), row("https://www.pop.com/404", "pop.com", status=404)]
    rows += [row(f"https://t{i}.pages.dev/", "pages.dev") for i in range(5)]
    rows += [row(f"https://t0.pages.dev/x{i}", "pages.dev") for i in range(3)]
    rows += [row("https://pages.dev/", "pages.dev")]
    path = tmp_path / "idx" / "part-00000.parquet"
    write_index(path, rows, rg_size=6)
    return path


def test_read_row_groups_bounds_and_cache(index_file: Path) -> None:
    con = duckdb.connect()
    root = str(index_file.parent) + "/"
    cache = index_file.parent / "_rowgroups.json"
    rgs = read_row_groups(con, [index_file.name], root, cache)
    assert len(rgs) == 5 and [r.rg for r in rgs] == [0, 1, 2, 3, 4]
    assert all(r.smin is not None and r.smin <= r.smax for r in rgs)  # type: ignore[operator]
    assert rgs[0].smin == "com,pop)/"
    assert cache.exists() and read_row_groups(con, [], root, cache) == rgs


def test_row_group_bounds_limit_rows_and_homepage_first(index_file: Path) -> None:
    con = duckdb.connect()
    rgs = read_row_groups(con, [index_file.name], str(index_file.parent) + "/", index_file.parent / "_rg.json")
    first = rgs[0]
    df = extract_candidates(con, str(index_file), CRAWL, allowed_domains={"pop.com", "long.org"},
                            surt_bounds=(first.smin, first.smax), per_group_cap=2, seed=1)  # type: ignore[arg-type]
    assert len(df) == 2 and "https://www.pop.com/" in set(df["url"])
    assert set(df["sample"]) == {"general"}
    all_pop = extract_candidates(con, str(index_file), CRAWL, allowed_domains={"pop.com"}, per_group_cap=50, seed=1)
    assert "https://www.pop.com/404" not in set(all_pop["url"]) and len(all_pop) == 13


def test_platform_prefix_tenants_capped_per_host(index_file: Path) -> None:
    con = duckdb.connect()
    lo, hi = prefix_range(surt_prefix("pages.dev"))
    df = extract_candidates(con, str(index_file), CRAWL, surt_prefixes=[(lo, hi)], group_by_host=True,
                            per_group_cap=2, seed=1, sample="platform:pages.dev")
    assert "https://pages.dev/" not in set(df["url"])
    assert df.groupby("url_host_name").size().max() <= 2 and df["url_host_name"].nunique() == 5
    assert "https://t0.pages.dev/" in set(df["url"])
    assert set(df["sample"]) == {"platform:pages.dev"}


def test_row_group_overlaps() -> None:
    r = RowGroup("p", 0, 0, 10, "dev,a)/", "dev,pages,m)/", 1.0)
    assert r.overlaps(*prefix_range("dev,pages,"))
    assert not r.overlaps(*prefix_range("dev,workers,"))
    assert not RowGroup("p", 0, 0, 10, None, None, 1.0).overlaps("a", "b")


def _cfg(tmp_path: Path, **bc: object) -> CorpusConfig:
    tranco = tmp_path / "tranco.csv"
    tranco.write_text("1,pop.com\n2,pages.dev\n150000,long.org\n")
    base = load_config(Path("configs/corpus_v2.yaml"))
    return replace(base, tranco_path=tranco,
                   benign_cc=replace(base.benign_cc, out_dir=tmp_path / "cc", **bc))  # type: ignore[arg-type]


def test_month_targets(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, supply_margin=1.0, platform_supply_margin=None)
    phish = pd.DataFrame({
        "month": ["2025-11"] * 10,
        "is_platform_hosted": [False] * 6 + [True] * 4,
        "is_homepage": [True, True, True, False, False, False, True, True, True, True],
        "platform_key": [None] * 6 + ["pages.dev"] * 3 + ["github.io"],
    })
    t = month_targets(phish, cfg)["2025-11"]
    assert (t.home, t.deep) == (9, 9)
    assert t.popular == 11
    assert t.platform == {"github.io": 1, "pages.dev": 3}


def test_supply_counts() -> None:
    df = pd.DataFrame({"url": ["https://a.com/", "https://a.com/x", "http://b.org"],
                       "url_host_registered_domain": ["a.com", "a.com", "b.org"]})
    assert supply(df, {"a.com"}) == {"home": 2, "deep": 1, "popular": 2}


def _mock_client(paths: list[str]) -> httpx.Client:
    collinfo = [{"id": CRAWL, "from": "2025-11-10T00:00:00", "to": "2025-11-20T00:00:00"},
                {"id": "CC-MAIN-2024-10", "from": "2024-03-01T00:00:00", "to": "2024-03-10T00:00:00"}]

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("collinfo.json"):
            return httpx.Response(200, json=collinfo)
        if req.url.path.endswith("cc-index-table.paths.gz"):
            return httpx.Response(200, content=gzip.compress("\n".join(paths).encode()))
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_run_end_to_end_resumable_and_deterministic(tmp_path: Path) -> None:
    root = tmp_path / "cc-root"
    rel = [f"cc-index/table/cc-main/warc/crawl={CRAWL}/subset=warc/part-0000{i}.parquet" for i in range(2)]
    rows0 = [row(f"https://www.pop.com/p{i:02d}", "pop.com") for i in range(20)] + [row("https://www.pop.com/", "pop.com")]
    rows0 += [row(f"https://t{i}.pages.dev/", "pages.dev") for i in range(6)]
    rows1 = [row(f"https://long.org/a{i}", "long.org") for i in range(10)] + [row("https://long.org/", "long.org")]
    write_index(root / rel[0], rows0, rg_size=7)
    write_index(root / rel[1], rows1, rg_size=4)
    cfg = _cfg(tmp_path, min_row_groups_per_crawl=2, max_row_groups_per_crawl=7, per_group_cap=3,
               platform_max_row_groups=2)
    targets = {"2025-11": MonthTargets(home=1, deep=2, popular=1, platform={"pages.dev": 2}, platform_home_share=1.0)}

    files = run(cfg, targets=targets, client=_mock_client(rel), root=str(root) + "/", con=duckdb.connect())
    meta = json.loads((cfg.benign_cc.out_dir / "_meta.json").read_text())
    summ = meta["crawl_summary"][CRAWL]
    assert meta["crawls"] == [CRAWL] and meta["sampler_version"] == 2
    assert summ["month"] == "2025-11" and summ["general_enough"]
    assert 2 <= summ["general_row_groups"] < summ["row_groups_total"]
    assert summ["general_supply"]["home"] >= 1
    assert summ["platform_supply"]["pages.dev"] >= 2
    assert any(f.name.startswith("p3_pages_dev_") for f in files)
    assert files == candidate_files(cfg.benign_cc.out_dir)
    cands = pd.concat([pd.read_parquet(f) for f in files])
    assert not cands["url"].str.contains("pages.dev").any() or set(
        cands.loc[cands["url"].str.contains("pages.dev"), "sample"]) == {"platform:pages.dev"}

    mtimes = {f: f.stat().st_mtime_ns for f in files}
    again = run(cfg, targets=targets, client=_mock_client(rel), root=str(root) + "/", con=duckdb.connect())
    assert again == files and all(f.stat().st_mtime_ns == m for f, m in mtimes.items())

    (cfg.benign_cc.out_dir / CRAWL / "g_9999_000.parquet").write_bytes(b"")
    assert candidate_files(cfg.benign_cc.out_dir) == files


def test_candidate_files_legacy_fallback(tmp_path: Path) -> None:
    (tmp_path / "C").mkdir()
    pd.DataFrame({"url": ["https://a.com/"]}).to_parquet(tmp_path / "C" / "part.parquet")
    assert candidate_files(tmp_path) == [tmp_path / "C" / "part.parquet"]


def test_sampling_units_collapse_files_without_stats() -> None:
    rgs = [RowGroup("a", 0, 0, 5, "a", "b", 1.0), RowGroup("a", 0, 1, 5, "b", "c", 1.0),
           RowGroup("b", 1, 0, 5, None, None, 2.0), RowGroup("b", 1, 1, 7, None, None, 3.0),
           RowGroup("c", 2, 0, 0, "x", "y", 0.0)]
    units = sampling_units(rgs)
    assert [(u.file_idx, u.rg) for u in units] == [(0, 0), (0, 1), (1, -1)]
    assert units[2].rows == 12 and units[2].mbytes == 5.0


def _platform_index(tmp_path: Path, n_tenants: int = 48, rg_size: int = 6) -> tuple[Path, list[str]]:
    names = [f"{c}{i}" for i, c in zip(range(n_tenants), "abcdefghijklmnopqrstuvwxyz0123456789" * 2, strict=False)]
    rows = [row(f"https://{t}.pages.dev/", "pages.dev") for t in names]
    rows += [row(f"https://{t}.pages.dev/about", "pages.dev") for t in names]
    rows += [row(f"https://www.pop.com/p{i:02d}", "pop.com") for i in range(6)] + [row("https://www.pop.com/", "pop.com")]
    rel = f"cc-index/table/cc-main/warc/crawl={CRAWL}/subset=warc/part-00000.parquet"
    write_index(tmp_path / "cc-root" / rel, rows, rg_size=rg_size)
    return tmp_path / "cc-root", [rel]


def test_md5_rank_matches_duckdb() -> None:
    urls = pd.Series(["https://a.pages.dev/", "https://b.pages.dev/x", "https://пример.рф/"])
    con = duckdb.connect()
    for salt in ("", CRAWL):
        got = md5_rank(20260930, urls, salt).tolist()
        want = [con.execute("SELECT md5(CAST(? AS VARCHAR) || ?)", [f"20260930{salt}", u]).fetchone()[0]
                for u in urls]
        assert got == want
    assert md5_rank(1, urls, "A").tolist() != md5_rank(1, urls, "B").tolist()


def _reference_caps(full: pd.DataFrame, cap_home: int, cap_deep: int, seed: int, salt: str) -> pd.DataFrame:
    d = full.assign(_rk=md5_rank(seed, full["url"], salt).to_numpy(), _h=is_homepage_url(full["url"]).to_numpy())
    d = d.sort_values(["_rk", "url"], kind="stable")
    keep = pd.concat([d[d["_h"]].head(cap_home), d[~d["_h"]].head(cap_deep)])
    return keep.drop(columns=["_rk", "_h"]).sort_values("url", kind="stable").reset_index(drop=True)


@pytest.mark.parametrize(("cap_home", "cap_deep"), [(0, 0), (1, 0), (0, 2), (2, 1), (3, 3), (100, 100)])
def test_home_deep_caps_in_sql_equal_reference(index_file: Path, cap_home: int, cap_deep: int) -> None:
    con = duckdb.connect()
    lo, hi = prefix_range(surt_prefix("pages.dev"))
    kw = dict(surt_prefixes=[(lo, hi)], group_by_host=True, per_group_cap=2, seed=7, sample="platform:pages.dev",
              salt=CRAWL)
    full = extract_candidates(con, str(index_file), CRAWL, **kw)  # type: ignore[arg-type]
    capped = extract_candidates(con, str(index_file), CRAWL, max_home_rows=cap_home, max_deep_rows=cap_deep,
                                **kw)  # type: ignore[arg-type]
    home = is_homepage_url(capped["url"])
    assert home.sum() <= cap_home and (~home).sum() <= cap_deep
    ref = _reference_caps(full, cap_home, cap_deep, 7, CRAWL)
    pd.testing.assert_frame_equal(capped.reset_index(drop=True), ref,
                                  check_dtype=len(capped) > 0, check_index_type=len(capped) > 0)
    assert capped["url"].is_monotonic_increasing


def test_row_caps_validation(index_file: Path) -> None:
    con = duckdb.connect()
    with pytest.raises(ValueError):
        extract_candidates(con, str(index_file), CRAWL, per_group_cap=2, seed=7, max_home_rows=1)
    with pytest.raises(ValueError):
        extract_candidates(con, str(index_file), CRAWL, per_group_cap=2, seed=7, max_home_rows=-1, max_deep_rows=1)


def test_salt_changes_selection(index_file: Path) -> None:
    con = duckdb.connect()
    lo, hi = prefix_range(surt_prefix("pages.dev"))
    kw = dict(surt_prefixes=[(lo, hi)], group_by_host=True, per_group_cap=2, seed=7, sample="platform:pages.dev",
              max_home_rows=2, max_deep_rows=0)
    picks = {frozenset(extract_candidates(con, str(index_file), CRAWL, salt=f"C{i}", **kw)["url"])  # type: ignore[arg-type]
             for i in range(8)}
    assert len(picks) > 1


def test_month_targets_platform_home_share_and_margin(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, supply_margin=1.0, platform_supply_margin=2.0)
    phish = pd.DataFrame({
        "month": ["2025-11"] * 10,
        "is_platform_hosted": [False] * 6 + [True] * 4,
        "is_homepage": [True, True, True, False, False, False, True, True, True, False],
        "platform_key": [None] * 6 + ["pages.dev"] * 3 + ["github.io"],
    })
    t = month_targets(phish, cfg)["2025-11"]
    assert t.platform_home_share == 0.75
    assert t.platform == {"github.io": 2, "pages.dev": 5}
    assert (t.home, t.deep) == (9, 9)


def test_platform_reads_k_row_groups_with_home_deep_quotas(tmp_path: Path) -> None:
    root, rel = _platform_index(tmp_path)
    cfg = _cfg(tmp_path, min_row_groups_per_crawl=1, max_row_groups_per_crawl=2, per_group_cap=3,
               platform_min_row_groups=4, platform_max_row_groups=8)
    need = 8
    targets = {"2025-11": MonthTargets(home=0, deep=0, popular=0, platform={"pages.dev": need},
                                       platform_home_share=0.75)}
    run(cfg, targets=targets, client=_mock_client(rel), root=str(root) + "/", con=duckdb.connect())
    meta = json.loads((cfg.benign_cc.out_dir / "_meta.json").read_text())
    summ = meta["crawl_summary"][CRAWL]
    assert meta["platform_sampler_version"] == PLATFORM_SAMPLER_VERSION == 3
    info = summ["platform_row_groups"]["pages.dev"]
    assert (info["need_home"], info["need_deep"]) == (6, 2)
    assert (info["home_per_rg"], info["deep_per_rg"]) == (2, 1)
    assert info["available"] >= 8 and 4 <= info["read"] <= 8
    pfiles = [n for n in summ["selected"] if n.startswith("p3_pages_dev_")]
    assert len(pfiles) == info["read"]
    assert info["got_home"] >= 6 and info["got_deep"] >= 2
    per_file = [pd.read_parquet(cfg.benign_cc.out_dir / CRAWL / n) for n in pfiles]
    for d in per_file:
        h = is_homepage_url(d["url"])
        assert h.sum() <= 2 and (~h).sum() <= 1
    cands = pd.concat(per_file)
    assert cands.groupby("url_host_name").size().max() <= 2
    assert cands["url_host_name"].str[0].nunique() >= 4
    again = run(cfg, targets=targets, client=_mock_client(rel), root=str(root) + "/", con=duckdb.connect())
    assert sorted(f.name for f in again if f.name.startswith("p3_")) == sorted(pfiles)


def test_platform_continues_until_home_quota_met(tmp_path: Path) -> None:
    root, rel = _platform_index(tmp_path, n_tenants=12, rg_size=4)
    cfg = _cfg(tmp_path, min_row_groups_per_crawl=1, max_row_groups_per_crawl=1, per_group_cap=3,
               platform_min_row_groups=2, platform_max_row_groups=5)
    targets = {"2025-11": MonthTargets(home=0, deep=0, popular=0, platform={"pages.dev": 40},
                                       platform_home_share=0.5)}
    run(cfg, targets=targets, client=_mock_client(rel), root=str(root) + "/", con=duckdb.connect())
    info = json.loads((cfg.benign_cc.out_dir / "_meta.json").read_text())["crawl_summary"][CRAWL][
        "platform_row_groups"]["pages.dev"]
    assert info["read"] == 5 and (info["home_per_rg"], info["deep_per_rg"]) == (10, 10)


def test_v2_platform_files_are_not_reused(tmp_path: Path) -> None:
    root, rel = _platform_index(tmp_path)
    cfg = _cfg(tmp_path, min_row_groups_per_crawl=1, max_row_groups_per_crawl=1, per_group_cap=3,
               platform_min_row_groups=2, platform_max_row_groups=2)
    (cfg.benign_cc.out_dir / CRAWL).mkdir(parents=True)
    pd.DataFrame({"url": ["https://zz.pages.dev/x"]}).to_parquet(
        cfg.benign_cc.out_dir / CRAWL / "p2_pages_dev_0000_000.parquet")
    targets = {"2025-11": MonthTargets(home=0, deep=0, popular=0, platform={"pages.dev": 4})}
    files = run(cfg, targets=targets, client=_mock_client(rel), root=str(root) + "/", con=duckdb.connect())
    assert not any(f.name.startswith("p2_") for f in files) and any(f.name.startswith("p3_") for f in files)


def test_check_cache_ignores_platform_sampler_version(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    sig = cache_signature(cfg)
    out = cfg.benign_cc.out_dir
    out.mkdir(parents=True)
    old = {k: v for k, v in sig.items() if k != "platform_sampler_version"}
    (out / "_meta.json").write_text(json.dumps(old))
    check_cache(out, sig)
    (out / "_meta.json").write_text(json.dumps({**sig, "platform_sampler_version": 1}))
    check_cache(out, sig)
    (out / "_meta.json").write_text(json.dumps({**sig, "seed": 1}))
    with pytest.raises(CacheMismatchError):
        check_cache(out, sig)


def _down_client() -> httpx.Client:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.RemoteProtocolError("Server disconnected without sending a response.", request=req)
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_load_crawls_caches_and_falls_back(tmp_path: Path) -> None:
    out = tmp_path / "cc"
    crawls = load_crawls(_mock_client([]), out)
    assert [c.crawl_id for c in crawls] == ["CC-MAIN-2024-10", CRAWL] and (out / "_collinfo.json").exists()
    waits: list[float] = []
    again = load_crawls(_down_client(), out, sleep=waits.append)
    assert again == crawls and len(waits) == 2


def test_load_crawls_from_meta_when_no_cache(tmp_path: Path) -> None:
    out = tmp_path / "cc"
    out.mkdir()
    (out / "_meta.json").write_text(json.dumps({
        "crawls": ["CC-MAIN-2025-47", "CC-MAIN-2025-43"],
        "crawl_summary": {"CC-MAIN-2025-43": {"month": "2025-10"}, "CC-MAIN-2025-47": {"month": "2025-11"}}}))
    crawls = load_crawls(_down_client(), out, sleep=lambda _: None)
    assert [(c.crawl_id, c.month) for c in crawls] == [("CC-MAIN-2025-43", "2025-10"), ("CC-MAIN-2025-47", "2025-11")]
    cfg = load_config(Path("configs/corpus_v2.yaml"))
    from src.data.benign_cc import crawls_in_window
    assert len(crawls_in_window(crawls, cfg.window_start, cfg.window_end)) == 2
    assert crawls_from_meta({}) == []


def test_load_crawls_raises_without_fallback(tmp_path: Path) -> None:
    waits: list[float] = []
    with pytest.raises(httpx.RemoteProtocolError):
        load_crawls(_down_client(), tmp_path / "cc", sleep=waits.append)
    assert len(waits) == 7


def test_fallback_target_bounds_crawl_without_phishing_month(tmp_path: Path) -> None:
    root = tmp_path / "cc-root"
    rel = [f"cc-index/table/cc-main/warc/crawl={CRAWL}/subset=warc/part-00000.parquet"]
    rows0 = [row(f"https://www.pop.com/p{i:02d}", "pop.com") for i in range(12)] + [row("https://www.pop.com/", "pop.com")]
    rows0 += [row(f"https://t{i:02d}.pages.dev/", "pages.dev") for i in range(12)]
    write_index(root / rel[0], rows0, rg_size=50)
    donor = MonthTargets(home=1, deep=2, popular=1, platform={"pages.dev": 3}, platform_home_share=1.0)

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    cfg = _cfg(tmp_path / "a", min_row_groups_per_crawl=1, max_row_groups_per_crawl=2, per_group_cap=3)
    files = run(cfg, targets={}, fallback_target=donor, client=_mock_client(rel), root=str(root) + "/",
                con=duckdb.connect())
    summ = json.loads((cfg.benign_cc.out_dir / "_meta.json").read_text())["crawl_summary"][CRAWL]
    assert summ["target"]["platform"] == {"pages.dev": 3}
    assert summ["platform_supply"]["pages.dev"] == 3
    assert files

    cfg2 = _cfg(tmp_path / "b", min_row_groups_per_crawl=1, max_row_groups_per_crawl=2, per_group_cap=3)
    run(cfg2, targets={}, client=_mock_client(rel), root=str(root) + "/", con=duckdb.connect())
    summ2 = json.loads((cfg2.benign_cc.out_dir / "_meta.json").read_text())["crawl_summary"][CRAWL]
    assert summ2["target"] is None and summ2["platform_supply"]["pages.dev"] == 12
