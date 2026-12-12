from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import math
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeVar

import duckdb
import httpx
import numpy as np
import pandas as pd

from src.data.config import CorpusConfig, load_config

logger = logging.getLogger("data.benign_cc")

SAMPLER_VERSION = 2
PLATFORM_SAMPLER_VERSION = 3
PLATFORM_FILE_PREFIX = f"p{PLATFORM_SAMPLER_VERSION}_"

CC_DATA = "https://data.commoncrawl.org/"
CC_COLLINFO = "https://index.commoncrawl.org/collinfo.json"

CC_COLUMNS = (
    "url_surtkey",
    "url",
    "url_host_name",
    "url_host_registered_domain",
    "fetch_time",
    "fetch_status",
    "content_mime_detected",
    "warc_filename",
    "warc_record_offset",
    "warc_record_length",
)

CANDIDATE_COLUMNS = [
    "url",
    "url_host_name",
    "url_host_registered_domain",
    "fetch_time",
    "crawl",
    "warc_filename",
    "warc_record_offset",
    "warc_record_length",
    "sample",
]

HOMEPAGE_REGEX = r"^https?://[^/?#]+/?$"


@dataclass(frozen=True, slots=True)
class CrawlInfo:

    crawl_id: str
    start: datetime
    end: datetime

    @property
    def month(self) -> str:
        mid = self.start + (self.end - self.start) / 2
        return f"{mid.year:04d}-{mid.month:02d}"


def parse_collinfo(payload: list[dict[str, str]]) -> list[CrawlInfo]:
    out: list[CrawlInfo] = []
    for item in payload:
        try:
            start = datetime.fromisoformat(item["from"]).replace(tzinfo=timezone.utc)
            end = datetime.fromisoformat(item["to"]).replace(tzinfo=timezone.utc)
        except (KeyError, ValueError):
            continue
        out.append(CrawlInfo(item["id"], start, end))
    return sorted(out, key=lambda c: c.start)


def crawls_in_window(crawls: list[CrawlInfo], start: datetime, end: datetime) -> list[CrawlInfo]:
    return [c for c in crawls if c.start >= start and c.end < end]


def _get_json(client: httpx.Client, url: str) -> object:
    resp = client.get(url)
    resp.raise_for_status()
    return resp.json()


def crawls_from_meta(meta: dict[str, object]) -> list[CrawlInfo]:
    out: list[CrawlInfo] = []
    summ = meta.get("crawl_summary") or {}
    for cid in meta.get("crawls") or list(summ):  # type: ignore[union-attr]
        month = (summ.get(cid) or {}).get("month")  # type: ignore[union-attr]
        if not month:
            continue
        y, m = (int(x) for x in str(month).split("-"))
        mid = datetime(y, m, 15, tzinfo=timezone.utc)
        out.append(CrawlInfo(str(cid), mid, mid))
    return sorted(out, key=lambda c: c.start)


def load_crawls(client: httpx.Client, out_dir: Path, *, sleep: Callable[[float], None] = time.sleep) -> list[CrawlInfo]:
    cache = out_dir / "_collinfo.json"
    meta_path = out_dir / "_meta.json"
    fallback = cache.exists() or meta_path.exists()
    try:
        payload = with_retries(lambda: _get_json(client, CC_COLLINFO), "collinfo",
                               attempts=3 if fallback else RETRY_ATTEMPTS, sleep=sleep)
    except Exception as exc:  # noqa: BLE001 — ниже решается, есть ли запасной источник
        if cache.exists():
            logger.warning("collinfo unavailable (%s); using cached %s", str(exc).splitlines()[0][:160], cache)
            return parse_collinfo(json.loads(cache.read_text(encoding="utf-8")))
        if meta_path.exists():
            crawls = crawls_from_meta(json.loads(meta_path.read_text(encoding="utf-8")))
            if crawls:
                logger.warning("collinfo unavailable (%s); using crawl list from %s",
                               str(exc).splitlines()[0][:160], meta_path)
                return crawls
        raise
    out_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(payload), encoding="utf-8")
    return parse_collinfo(payload)  # type: ignore[arg-type]


def fetch_index_paths(client: httpx.Client, crawl_id: str) -> list[str]:
    resp = client.get(f"{CC_DATA}crawl-data/{crawl_id}/cc-index-table.paths.gz")
    resp.raise_for_status()
    lines = gzip.decompress(resp.content).decode("utf-8").splitlines()
    return sorted(ln.strip() for ln in lines if "subset=warc/" in ln and ln.strip().endswith(".parquet"))


T = TypeVar("T")
TRANSIENT_HTTP = frozenset({408, 425, 429, 500, 502, 503, 504})
_TRANSIENT_TEXT = ("timed out", "timeout", "connection reset", "could not establish connection",
                   "connection refused", "temporarily unavailable", "broken pipe")
RETRY_ATTEMPTS = 8
RETRY_BASE_S = 30.0
RETRY_CAP_S = 600.0


def is_transient(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in TRANSIENT_HTTP
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, duckdb.IOException):
        status = getattr(exc, "status_code", None)
        if isinstance(status, int) and status > 0:
            return status in TRANSIENT_HTTP
        m = re.search(r"\bHTTP (\d{3})\b", str(exc))
        if m:
            return int(m.group(1)) in TRANSIENT_HTTP
        msg = str(exc).lower()
        return any(t in msg for t in _TRANSIENT_TEXT)
    return False


def with_retries(fn: Callable[[], T], label: str, *, attempts: int = RETRY_ATTEMPTS,
                 base_s: float = RETRY_BASE_S, cap_s: float = RETRY_CAP_S,
                 sleep: Callable[[float], None] = time.sleep) -> T:
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 — классифицируется ниже
            if attempt >= attempts or not is_transient(exc):
                raise
            delay = min(cap_s, base_s * 2 ** (attempt - 1))
            logger.warning("%s: transient error (%s), retry %d/%d in %.0fs",
                           label, str(exc).splitlines()[0][-160:], attempt, attempts - 1, delay)
            sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def van_der_corput(i: int) -> float:
    q, denom = 0.0, 1.0
    while i:
        denom *= 2.0
        q += (i & 1) / denom
        i >>= 1
    return q


def spread_order(n: int, seed: int, salt: str) -> list[int]:
    if n <= 0:
        return []
    rng = np.random.default_rng([seed, *salt.encode("utf-8")])
    shift = float(rng.uniform())
    seen: set[int] = set()
    out: list[int] = []
    i = 0
    while len(out) < n and i < 16 * n + 16:
        k = min(int(((van_der_corput(i) + shift) % 1.0) * n), n - 1)
        if k not in seen:
            seen.add(k)
            out.append(k)
        i += 1
    out.extend(k for k in range(n) if k not in seen)
    return out


def select_evenly(items: list[str], n: int, seed: int, salt: str) -> list[str]:
    ordered = sorted(items)
    if n >= len(ordered):
        return ordered
    step = len(ordered) / n
    rng = np.random.default_rng([seed, *salt.encode("utf-8")])
    offset = rng.uniform(0, step)
    idx = sorted({min(int(offset + i * step), len(ordered) - 1) for i in range(n)})
    return [ordered[i] for i in idx]


select_files_evenly = select_evenly


def surt_prefix(domain: str) -> str:
    return ",".join(reversed(domain.lower().strip(".").split("."))) + ","


def prefix_range(prefix: str) -> tuple[str, str]:
    return prefix, prefix[:-1] + "-"


@dataclass(frozen=True, slots=True)
class RowGroup:

    path: str
    file_idx: int
    rg: int
    rows: int
    smin: str | None
    smax: str | None
    mbytes: float

    def overlaps(self, lo: str, hi: str) -> bool:
        return self.smin is not None and self.smax is not None and self.smin < hi and self.smax >= lo


def row_groups_from_metadata(meta: pd.DataFrame, paths: list[str], root: str) -> list[RowGroup]:
    idx = {root + p: i for i, p in enumerate(paths)}
    out: list[RowGroup] = []
    wanted = meta[meta["path_in_schema"].isin(CC_COLUMNS)]
    for (fname, rg), part in wanted.groupby(["file_name", "row_group_id"], sort=True):
        key = part[part["path_in_schema"] == "url_surtkey"]
        smin = key["stats_min_value"].iloc[0] if len(key) else None
        smax = key["stats_max_value"].iloc[0] if len(key) else None
        out.append(RowGroup(
            path=paths[idx[str(fname)]], file_idx=idx[str(fname)], rg=int(rg),
            rows=int(part["row_group_num_rows"].iloc[0]),
            smin=None if pd.isna(smin) else str(smin), smax=None if pd.isna(smax) else str(smax),
            mbytes=round(float(part["total_compressed_size"].sum()) / 1e6, 3),
        ))
    return sorted(out, key=lambda r: (r.file_idx, r.rg))


def sampling_units(rgs: list[RowGroup]) -> list[RowGroup]:
    out: list[RowGroup] = []
    by_file: dict[int, list[RowGroup]] = {}
    for r in rgs:
        by_file.setdefault(r.file_idx, []).append(r)
    for fidx in sorted(by_file):
        part = by_file[fidx]
        if all(r.smin is not None and r.smax is not None for r in part):
            out.extend(r for r in part if r.rows > 0)
        else:
            out.append(RowGroup(part[0].path, fidx, -1, sum(r.rows for r in part), None, None,
                                round(sum(r.mbytes for r in part), 3)))
    return out


def read_row_groups(con: duckdb.DuckDBPyConnection, paths: list[str], root: str, cache: Path) -> list[RowGroup]:
    if cache.exists():
        return [RowGroup(**d) for d in json.loads(cache.read_text(encoding="utf-8"))]
    t0 = time.monotonic()
    meta = with_retries(lambda: con.execute(
        """SELECT file_name, row_group_id, row_group_num_rows, path_in_schema,
                  stats_min_value, stats_max_value, total_compressed_size
           FROM parquet_metadata(?)""",
        [[root + p for p in paths]],
    ).df(), "row group metadata")
    rgs = row_groups_from_metadata(meta, paths, root)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps([asdict(r) for r in rgs]), encoding="utf-8")
    tmp.rename(cache)
    no_stats = sum(r.smin is None for r in rgs)
    logger.info("row groups: %d in %d files (%d without url_surtkey stats), %.1f MB readable, %.0fs",
                len(rgs), len(paths), no_stats, sum(r.mbytes for r in rgs), time.monotonic() - t0)
    return rgs


def load_domain_table(con: duckdb.DuckDBPyConnection, name: str, domains: Iterable[str] | None) -> int:
    df = pd.DataFrame({"domain": sorted(domains) if domains else []}, dtype="object")
    view = f"_{name}_df"
    con.register(view, df)
    try:
        con.execute(f"CREATE OR REPLACE TEMP TABLE {name} AS SELECT CAST(domain AS VARCHAR) AS domain FROM {view}")
    finally:
        con.unregister(view)
    return len(df)


def extract_candidates(
    con: duckdb.DuckDBPyConnection,
    parquet_uri: str,
    crawl_id: str,
    *,
    allowed_domains: set[str] | None = None,
    excluded_domains: set[str] | None = None,
    platform_domains: set[str] | None = None,
    surt_bounds: tuple[str, str] | None = None,
    surt_prefixes: list[tuple[str, str]] | None = None,
    group_by_host: bool = False,
    per_group_cap: int,
    seed: int,
    sample: str = "general",
    max_home_rows: int | None = None,
    max_deep_rows: int | None = None,
    salt: str = "",
) -> pd.DataFrame:
    capped_rows = max_home_rows is not None or max_deep_rows is not None
    if capped_rows and (max_home_rows is None or max_deep_rows is None):
        raise ValueError("max_home_rows and max_deep_rows must be given together")
    if capped_rows and (max_home_rows < 0 or max_deep_rows < 0):  # type: ignore[operator]
        raise ValueError(f"row caps must be >= 0, got {max_home_rows}, {max_deep_rows}")
    where = ["fetch_status = 200", "content_mime_detected = 'text/html'"]
    params: list[object] = [parquet_uri]
    if surt_bounds is not None:
        where.append("url_surtkey >= ? AND url_surtkey <= ?")
        params += [surt_bounds[0], surt_bounds[1]]
    if surt_prefixes:
        where.append("(" + " OR ".join("(url_surtkey >= ? AND url_surtkey < ?)" for _ in surt_prefixes) + ")")
        for lo, hi in surt_prefixes:
            params += [lo, hi]
    load_domain_table(con, "allowed", allowed_domains)
    load_domain_table(con, "excluded", excluded_domains)
    load_domain_table(con, "platforms", platform_domains)
    if allowed_domains is not None:
        where.append("url_host_registered_domain IN (SELECT domain FROM allowed)")
    if excluded_domains:
        where.append("url_host_registered_domain NOT IN (SELECT domain FROM excluded)")
    grp = ("url_host_name" if group_by_host else
           "CASE WHEN url_host_registered_domain IN (SELECT domain FROM platforms) "
           "THEN url_host_name ELSE url_host_registered_domain END")
    query = f"""
        WITH src AS (
            SELECT url, url_host_name, url_host_registered_domain, fetch_time,
                   warc_filename, warc_record_offset, warc_record_length
            FROM read_parquet(?)
            WHERE {" AND ".join(where)}
        ), keyed AS (
            SELECT *, {grp} AS grp,
                   regexp_matches(url, '{HOMEPAGE_REGEX}') AS is_home,
                   md5(CAST(? AS VARCHAR) || url) AS rk
            FROM src
        ), capped AS (
            SELECT url, url_host_name, url_host_registered_domain, fetch_time,
                   CAST(? AS VARCHAR) AS crawl, warc_filename, warc_record_offset, warc_record_length,
                   CAST(? AS VARCHAR) AS sample, rk, is_home
            FROM keyed
            QUALIFY row_number() OVER (PARTITION BY grp ORDER BY is_home DESC, rk) <= ?
        ), limited AS (
            SELECT * FROM capped
            {"QUALIFY row_number() OVER (PARTITION BY is_home ORDER BY rk, url) <= "
             "CASE WHEN is_home THEN ? ELSE ? END" if capped_rows else ""}
        )
        SELECT url, url_host_name, url_host_registered_domain, fetch_time, crawl,
               warc_filename, warc_record_offset, warc_record_length, sample
        FROM limited
        ORDER BY url
    """
    params += [f"{seed}{salt}", crawl_id, sample, per_group_cap]
    if capped_rows:
        params += [max_home_rows, max_deep_rows]
    return con.execute(query, params).df()


def md5_rank(seed: int, urls: pd.Series, salt: str = "") -> pd.Series:
    prefix = f"{seed}{salt}".encode("utf-8")
    return urls.map(lambda u: hashlib.md5(prefix + str(u).encode("utf-8")).hexdigest())  # noqa: S324 — не криптография


def is_homepage_url(urls: pd.Series) -> pd.Series:
    return urls.astype(str).str.match(HOMEPAGE_REGEX)


@dataclass(frozen=True, slots=True)
class MonthTargets:

    home: int
    deep: int
    popular: int
    platform: dict[str, int]
    platform_home_share: float = 0.5


def month_targets(phish: pd.DataFrame, cfg: CorpusConfig) -> dict[str, MonthTargets]:
    b, m = cfg.benign, cfg.benign_cc.supply_margin
    mp = cfg.benign_cc.platform_supply_margin or m
    listed = set(cfg.platform_suffixes) | set(cfg.extra_platform_domains)
    plat = phish[phish["is_platform_hosted"] & phish["platform_key"].isin(listed)]
    mix = plat["platform_key"].value_counts(normalize=True).to_dict() if len(plat) else {}
    w = b.nonplatform_weights
    pop_share = w.get("popular", 0.0) / max(sum(w.values()), 1e-9)
    out: dict[str, MonthTargets] = {}
    for month, part in phish.groupby("month", sort=True):
        n_benign = b.ratio * len(part)
        n_plat = n_benign * b.platform_share
        n_non = n_benign - n_plat
        non = part[~part["is_platform_hosted"]]
        h = float(non["is_homepage"].mean()) if len(non) else float(part["is_homepage"].mean())
        on_plat = part[part["is_platform_hosted"]]
        if not len(on_plat):
            on_plat = phish[phish["is_platform_hosted"]]
        hp = float(on_plat["is_homepage"].mean()) if len(on_plat) else 0.5
        out[str(month)] = MonthTargets(
            home=math.ceil(n_non * h * m),
            deep=math.ceil(n_non * (1 - h) * m),
            popular=math.ceil(n_non * pop_share * m),
            platform={k: math.ceil(n_plat * s * mp) for k, s in sorted(mix.items())},
            platform_home_share=round(hp, 4),
        )
    return out


def supply(df: pd.DataFrame, popular: set[str]) -> Counter[str]:
    home = is_homepage_url(df["url"])
    return Counter(home=int(home.sum()), deep=int((~home).sum()),
                   popular=int(df["url_host_registered_domain"].isin(popular).sum()))


def enough(have: Counter[str], t: MonthTargets) -> bool:
    return have["home"] >= t.home and have["deep"] >= t.deep and have["popular"] >= t.popular


class CacheMismatchError(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_signature(cfg: CorpusConfig) -> dict[str, object]:
    bc = cfg.benign_cc
    return {
        "sampler_version": SAMPLER_VERSION,
        "platform_sampler_version": PLATFORM_SAMPLER_VERSION,
        "tranco_list_id": cfg.tranco_list_id,
        "tranco_sha256": file_sha256(cfg.tranco_path),
        "tranco_top_n": bc.tranco_top_n,
        "per_group_cap": bc.per_group_cap,
        "platform_cap_per_tenant": bc.platform_cap_per_tenant,
        "platforms": sorted(set(cfg.platform_suffixes) | set(cfg.extra_platform_domains)),
        "seed": cfg.seed,
    }


def check_cache(out_dir: Path, signature: dict[str, object]) -> None:
    meta_path = out_dir / "_meta.json"
    if not meta_path.exists():
        return
    old = json.loads(meta_path.read_text(encoding="utf-8"))
    old.setdefault("sampler_version", 1)
    skip = {"platform_sampler_version"}
    diff = {k: (old[k], v) for k, v in signature.items() if k in old and k not in skip and old[k] != v}
    if diff:
        raise CacheMismatchError(
            f"кэш {out_dir} создан с другими параметрами {diff}; удалите каталог "
            f"(rm -r {out_dir}) или задайте другой benign_cc.out_dir"
        )
    missing = [k for k in signature if k not in old and k not in skip]
    if missing:
        logger.warning("cache %s has no %s; accepting", out_dir, missing)


def candidate_files(out_dir: Path) -> list[Path]:
    meta_path = out_dir / "_meta.json"
    if meta_path.exists():
        sel = json.loads(meta_path.read_text(encoding="utf-8")).get("selected")
        if sel is not None:
            return sorted(out_dir / crawl / name for crawl, names in sel.items() for name in names)
    return sorted(out_dir.glob("*/*.parquet"))


def load_tranco(path: Path, top_n: int) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=["rank", "domain"], dtype={"rank": int, "domain": str})
    df["domain"] = df["domain"].str.strip().str.lower()
    return df[df["rank"] <= top_n].reset_index(drop=True)


def _write(df: pd.DataFrame, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.rename(out)


def _cached_or_extract(out: Path, fn: Callable[[], pd.DataFrame], label: str, mbytes: float) -> pd.DataFrame:
    if out.exists():
        return pd.read_parquet(out)
    t0 = time.monotonic()
    df = with_retries(fn, label)
    _write(df, out)
    logger.info("%s: %d candidates, %.1f MB, %.0fs", label, len(df), mbytes, time.monotonic() - t0)
    return df


def sample_crawl(
    con: duckdb.DuckDBPyConnection,
    crawl: CrawlInfo,
    rgs: list[RowGroup],
    cfg: CorpusConfig,
    target: MonthTargets | None,
    *,
    root: str,
    allowed: set[str],
    platform_icann: set[str],
    popular: set[str],
) -> dict[str, object]:
    bc = cfg.benign_cc
    crawl_dir = bc.out_dir / crawl.crawl_id
    selected: list[str] = []
    t0 = time.monotonic()

    units = sampling_units(rgs)
    usable = [r for r in rgs if r.rows > 0]
    order = spread_order(len(units), cfg.seed, crawl.crawl_id)
    have: Counter[str] = Counter()
    n_general = 0
    for k in order:
        if n_general >= bc.max_row_groups_per_crawl:
            break
        if n_general >= bc.min_row_groups_per_crawl and (target is None or enough(have, target)):
            break
        r = units[k]
        name = f"g_{r.file_idx:04d}_{'all' if r.rg < 0 else f'{r.rg:03d}'}.parquet"
        bounds = (r.smin, r.smax) if r.smin is not None and r.smax is not None else None
        df = _cached_or_extract(
            crawl_dir / name,
            lambda r=r, bounds=bounds: extract_candidates(
                con, root + r.path, crawl.crawl_id, allowed_domains=allowed, excluded_domains=platform_icann,
                surt_bounds=bounds, per_group_cap=bc.per_group_cap, seed=cfg.seed, sample="general"),
            f"{crawl.crawl_id} general {name}", r.mbytes)
        have += supply(df, popular)
        selected.append(name)
        n_general += 1

    plat_got: dict[str, int] = {}
    plat_rgs: dict[str, dict[str, int | None]] = {}
    listed = sorted(set(cfg.platform_suffixes) | set(cfg.extra_platform_domains))
    for suffix in listed:
        need = target.platform.get(suffix, 0) if target is not None else sys.maxsize
        if need <= 0:
            continue
        lo, hi = prefix_range(surt_prefix(suffix))
        cands = [r for r in usable if r.overlaps(lo, hi)]
        if not cands:
            logger.warning("%s: no row groups for platform %s", crawl.crawl_id, suffix)
            plat_got[suffix] = 0
            plat_rgs[suffix] = {"available": 0, "read": 0, "home_per_rg": None, "deep_per_rg": None,
                                "need_home": None, "need_deep": None, "got_home": 0, "got_deep": 0}
            continue
        k_min = max(1, min(bc.platform_min_row_groups, len(cands)))
        if target is None:
            need_home = need_deep = sys.maxsize
            cap_home = cap_deep = None
        else:
            need_home = math.ceil(need * target.platform_home_share)
            need_deep = math.ceil(need * (1 - target.platform_home_share))
            cap_home, cap_deep = math.ceil(need_home / k_min), math.ceil(need_deep / k_min)
        got = got_home = n_read = 0
        for j, k in enumerate(spread_order(len(cands), cfg.seed, crawl.crawl_id + suffix)):
            if j >= bc.platform_max_row_groups or (j >= k_min and got_home >= need_home
                                                    and got - got_home >= need_deep):
                break
            r = cands[k]
            tail = f"{suffix.replace('.', '_')}_{r.file_idx:04d}_{r.rg:03d}.parquet"
            name = PLATFORM_FILE_PREFIX + tail
            df = _cached_or_extract(
                crawl_dir / name,
                lambda r=r, lo=lo, hi=hi, suffix=suffix: extract_candidates(
                    con, root + r.path, crawl.crawl_id, surt_bounds=(r.smin or lo, r.smax or hi),
                    surt_prefixes=[(lo, hi)], group_by_host=True, per_group_cap=bc.platform_cap_per_tenant,
                    seed=cfg.seed, sample=f"platform:{suffix}", max_home_rows=cap_home,
                    max_deep_rows=cap_deep, salt=crawl.crawl_id),
                f"{crawl.crawl_id} platform {name}", r.mbytes)
            got += len(df)
            got_home += int(is_homepage_url(df["url"]).sum())
            n_read += 1
            selected.append(name)
        plat_got[suffix] = got
        plat_rgs[suffix] = {"available": len(cands), "read": n_read, "home_per_rg": cap_home,
                            "deep_per_rg": cap_deep,
                            "need_home": None if target is None else need_home,
                            "need_deep": None if target is None else need_deep,
                            "got_home": got_home, "got_deep": got - got_home}

    summary: dict[str, object] = {
        "month": crawl.month,
        "row_groups_total": len(units),
        "general_row_groups": n_general,
        "general_supply": dict(have),
        "platform_supply": plat_got,
        "platform_sampler_version": PLATFORM_SAMPLER_VERSION,
        "platform_row_groups": plat_rgs,
        "target": asdict(target) if target is not None else None,
        "general_enough": bool(target is not None and enough(have, target)),
        "seconds": round(time.monotonic() - t0),
        "selected": sorted(selected),
    }
    logger.info("%s (%s): general rg=%d supply=%s target=%s; platforms=%d/%d; %.0fs",
                crawl.crawl_id, crawl.month, n_general, dict(have),
                None if target is None else {"home": target.home, "deep": target.deep, "popular": target.popular},
                sum(plat_got.values()), 0 if target is None else sum(target.platform.values()),
                time.monotonic() - t0)
    return summary


def run(
    cfg: CorpusConfig,
    *,
    targets: dict[str, MonthTargets] | None,
    client: httpx.Client | None = None,
    root: str = CC_DATA,
    max_crawls: int | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
    fallback_target: MonthTargets | None = None,
) -> list[Path]:
    bc = cfg.benign_cc
    own_client = client is None
    client = client or httpx.Client(timeout=120, follow_redirects=True)
    try:
        crawls = load_crawls(client, bc.out_dir)
        window = crawls_in_window(crawls, cfg.window_start, cfg.window_end)
        logger.info("crawls in window: %s", [c.crawl_id for c in window])
        signature = cache_signature(cfg)
        check_cache(bc.out_dir, signature)
        tranco = load_tranco(cfg.tranco_path, bc.tranco_top_n)
        platform_icann = set(cfg.platform_icann_domains())
        allowed = set(tranco["domain"]) - platform_icann
        popular = set(tranco.loc[tranco["rank"] <= cfg.benign.popular_top_n, "domain"]) - platform_icann
        if con is None:
            con = duckdb.connect()
            con.execute("INSTALL httpfs; LOAD httpfs;")
            for setting, value in (("enable_http_metadata_cache", "true"), ("parquet_metadata_cache", "true"),
                                   ("http_retries", "5"), ("http_retry_wait_ms", "2000"),
                                   ("http_retry_backoff", "2")):
                try:
                    con.execute(f"SET {setting} = {value}")
                except duckdb.Error:  # pragma: no cover — зависит от версии DuckDB
                    logger.info("DuckDB setting %s not available", setting)
        meta_path = bc.out_dir / "_meta.json"
        prev = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        crawl_summ: dict[str, object] = dict(prev.get("crawl_summary", {}))
        todo = window if max_crawls is None else window[:max_crawls]
        for crawl in todo:
            paths = with_retries(lambda crawl=crawl: fetch_index_paths(client, crawl.crawl_id), f"{crawl.crawl_id} index paths")
            rgs = read_row_groups(con, paths, root, bc.out_dir / crawl.crawl_id / "_rowgroups.json")
            target = None if targets is None else targets.get(crawl.month, fallback_target)
            if targets is not None and target is None:
                logger.warning("%s: no phishing month %s — only min_row_groups_per_crawl", crawl.crawl_id, crawl.month)
            crawl_summ[crawl.crawl_id] = sample_crawl(
                con, crawl, rgs, cfg, target, root=root, allowed=allowed,
                platform_icann=platform_icann, popular=popular)
            _write_meta(meta_path, signature, window, crawl_summ)
        _write_meta(meta_path, signature, window, crawl_summ)
        return candidate_files(bc.out_dir)
    finally:
        if own_client:
            client.close()


def _write_meta(path: Path, signature: dict[str, object], window: Iterable[CrawlInfo],
                crawl_summ: dict[str, object]) -> None:
    meta = {
        **signature,
        "crawls": [c.crawl_id for c in window],
        "crawl_summary": crawl_summ,
        "selected": {cid: s["selected"] for cid, s in crawl_summ.items()},  # type: ignore[index]
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def phishing_targets(cfg: CorpusConfig) -> dict[str, MonthTargets]:
    from src.data.build_corpus import Rejections, load_tranco_ranks, prepare_phishing

    phish = prepare_phishing(pd.read_parquet(cfg.feed_observations), cfg,
                             load_tranco_ranks(cfg.tranco_path), Rejections(), {})
    return month_targets(phish, cfg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample benign URL candidates from Common Crawl.")
    parser.add_argument("--config", type=Path, default=Path("configs/corpus_v2.yaml"))
    parser.add_argument("--crawls", type=int, default=None,
                        help="пробный запуск: обработать только первые N краулов окна")
    parser.add_argument("--targets-config", type=Path, default=None,
                        help="конфиг корпуса, из фишинга которого берутся цели (для краулов вне окна фишинга)")
    parser.add_argument("--targets-from-month", default=None,
                        help="месяц YYYY-MM из --targets-config, цели которого применяются ко всем краулам "
                             "без собственного месяца фишинга")
    args = parser.parse_args(argv)
    if (args.targets_config is None) != (args.targets_from_month is None):
        parser.error("--targets-config and --targets-from-month are used together")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    fallback: MonthTargets | None = None
    if args.targets_config is not None:
        donor = load_config(args.targets_config)
        if donor.benign_cc.out_dir.resolve() == cfg.benign_cc.out_dir.resolve():
            parser.error("benign_cc.out_dir must differ from the donor config (do not touch its candidates)")
        donor_targets = phishing_targets(donor)
        if args.targets_from_month not in donor_targets:
            parser.error(f"month {args.targets_from_month} not in {sorted(donor_targets)}")
        fallback = donor_targets[args.targets_from_month]
        logger.info("fallback targets from %s %s: home=%d deep=%d popular=%d platforms=%d", args.targets_config,
                    args.targets_from_month, fallback.home, fallback.deep, fallback.popular,
                    sum(fallback.platform.values()))
    try:
        targets = {} if fallback is not None else phishing_targets(cfg)
        files = run(cfg, targets=targets, max_crawls=args.crawls, fallback_target=fallback)
    except CacheMismatchError as exc:
        logger.error("%s", exc)
        return 2
    logger.info("done: %d candidate files", len(files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
