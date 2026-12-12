from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform as py_platform
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.artifacts import artifact_report
from src.data.canonicalize import CanonicalizationError, canonicalize
from src.data.config import CorpusConfig, load_config
from src.data.domains import PSL_SNAPSHOT_ID, as_frozenset, domain_info, is_non_public_host, platform_key

logger = logging.getLogger("data.build_corpus")

STRATA_NONPLATFORM = ("popular", "longtail")

CORPUS_SCHEMA = pa.schema(
    [
        pa.field("url_raw", pa.string(), nullable=False),
        pa.field("url_canonical", pa.string(), nullable=False),
        pa.field("label", pa.int8(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("first_seen_ts", pa.timestamp("ms", tz="UTC"), nullable=False),
        pa.field("month", pa.string(), nullable=False),
        pa.field("month_borrowed", pa.bool_(), nullable=False),
        pa.field("host", pa.string(), nullable=False),
        pa.field("etld1_icann", pa.string(), nullable=False),
        pa.field("etld1_private", pa.string(), nullable=False),
        pa.field("is_homepage", pa.bool_(), nullable=False),
        pa.field("is_platform_hosted", pa.bool_(), nullable=False),
        pa.field("benign_stratum", pa.string()),
        pa.field("n_snapshots", pa.int32()),
        pa.field("provenance", pa.string(), nullable=False),
        pa.field("corpus_version", pa.string(), nullable=False),
    ]
)


@dataclass
class Rejections:

    rows: list[tuple[str, str, str, str]] = field(default_factory=list)

    def add(self, cls: str, stage: str, reason: str, urls: Iterable[str]) -> None:
        self.rows.extend((cls, stage, reason, u) for u in urls)

    def counts(self) -> dict[str, int]:
        c = Counter(f"{cls}/{stage}/{reason}" for cls, stage, reason, _ in self.rows)
        return dict(sorted(c.items()))

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["class", "stage", "reason", "url"]).sort_values(
            ["class", "stage", "reason", "url"], kind="stable", ignore_index=True
        )


def stable_key(seed: int, values: pd.Series) -> pd.Series:
    prefix = f"{seed}|".encode()
    return values.map(lambda v: hashlib.sha256(prefix + str(v).encode("utf-8")).hexdigest()[:16])


def month_str(ts: pd.Series) -> pd.Series:
    return ts.dt.tz_convert("UTC").dt.strftime("%Y-%m")


def month_to_int(month: str) -> int:
    y, m = month.split("-")
    return int(y) * 12 + int(m) - 1


def to_utc(ts: pd.Series) -> pd.Series:
    ts = pd.to_datetime(ts, utc=True)
    return ts


def canonicalize_frame(df: pd.DataFrame, url_col: str, cls: str, rej: Rejections,
                       extra_platform: frozenset[str]) -> pd.DataFrame:
    canon, host, home, bad = [], [], [], []
    for u in df[url_col].tolist():
        try:
            c = canonicalize(u)
        except CanonicalizationError as exc:
            bad.append((u, exc.reason.value))
            canon.append(None), host.append(None), home.append(None)
            continue
        canon.append(c.url), host.append(c.host), home.append(c.is_homepage)
    out = df.assign(url_canonical=canon, host=host, is_homepage=home)
    for u, reason in bad:
        rej.add(cls, "canonicalize", reason, [u])
    out = out[out["url_canonical"].notna()].copy()
    infos = out["host"].map(lambda h: domain_info(h, extra_platform))
    out["etld1_icann"] = infos.map(lambda i: i.etld1_icann)
    out["etld1_private"] = infos.map(lambda i: i.etld1_private)
    out["is_platform_hosted"] = infos.map(lambda i: i.is_platform_hosted)
    out["platform_key"] = infos.map(platform_key)
    out["is_homepage"] = out["is_homepage"].astype(bool)
    return out


def cap_per_group(df: pd.DataFrame, group_cols: list[str], cap: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = df.assign(_k=stable_key(seed, df["url_canonical"])).sort_values(
        [*group_cols, "_k"], kind="stable"
    )
    rank = ordered.groupby(group_cols, sort=False).cumcount()
    keep = ordered[rank < cap].drop(columns="_k")
    drop = ordered[rank >= cap].drop(columns="_k")
    return keep, drop


def largest_remainder(total: int, weights: dict[str, float]) -> dict[str, int]:
    wsum = sum(weights.values())
    if total <= 0 or wsum <= 0:
        return {k: 0 for k in weights}
    raw = {k: total * w / wsum for k, w in weights.items()}
    out = {k: int(np.floor(v)) for k, v in raw.items()}
    rest = total - sum(out.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[:rest]:
        out[k] += 1
    return out


def load_tranco_ranks(path: Path) -> dict[str, int]:
    df = pd.read_csv(path, header=None, names=["rank", "domain"], dtype={"rank": int, "domain": str})
    df["domain"] = df["domain"].str.strip().str.lower()
    return dict(zip(df["domain"], df["rank"], strict=True))


def load_candidates(cand_dir: Path) -> pd.DataFrame:
    from src.data.benign_cc import candidate_files

    files = candidate_files(cand_dir)
    if not files:
        raise FileNotFoundError(f"no benign candidate files in {cand_dir} (run src.data.benign_cc)")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def read_extra_phishing(paths: Iterable[Path]) -> list[str]:
    urls: list[str] = []
    for p in paths:
        urls.extend(ln.strip() for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
    return urls


def phishing_exclusion_sets(obs: pd.DataFrame, extra_urls: list[str],
                            extra_platform: frozenset[str]) -> tuple[set[str], set[str]]:
    canon: set[str] = set()
    tenants: set[str] = set()
    from src.collector.store import BENIGN_SOURCES

    obs = obs[~obs["source"].isin(BENIGN_SOURCES)] if "source" in obs.columns else obs
    for u in [*obs["url_raw"].tolist(), *extra_urls]:
        try:
            c = canonicalize(u)
        except CanonicalizationError:
            continue
        canon.add(c.url)
        info = domain_info(c.host, extra_platform)
        if info.is_platform_hosted:
            tenants.add(info.etld1_private)
    return canon, tenants


def prepare_phishing(obs: pd.DataFrame, cfg: CorpusConfig, tranco: dict[str, int],
                     rej: Rejections, counts: dict[str, int]) -> pd.DataFrame:
    extra_platform = as_frozenset(cfg.extra_platform_domains)
    df = obs[obs["source"] == cfg.phishing.source].copy()
    df["first_seen_ts"] = to_utc(df["first_seen_ts"])
    in_win = (df["first_seen_ts"] >= cfg.window_start) & (df["first_seen_ts"] < cfg.window_end)
    df = df[in_win]
    counts["phishing_in_window_raw"] = len(df)

    df = canonicalize_frame(df, "url_raw", "phishing", rej, extra_platform)

    non_public = df["host"].map(is_non_public_host)
    rej.add("phishing", "clean", "non_public_host", df.loc[non_public, "url_raw"])
    df = df[~non_public]

    top_hosts = {d for d, r in tranco.items() if r <= cfg.phishing.tranco_bare_host_top_n}
    top_hosts |= {f"www.{d}" for d in top_hosts}
    bare_popular = df["is_homepage"] & df["host"].isin(top_hosts)
    rej.add("phishing", "clean", "popular_bare_homepage", df.loc[bare_popular, "url_raw"])
    df = df[~bare_popular]

    df = df.sort_values(["url_canonical", "first_seen_ts", "url_raw"], kind="stable")
    dup = df.duplicated("url_canonical", keep="first")
    rej.add("phishing", "dedup", "duplicate_canonical", df.loc[dup, "url_raw"])
    df = df[~dup].copy()

    df["month"] = month_str(df["first_seen_ts"])
    df, dropped = cap_per_group(df, ["etld1_private", "month"], cfg.phishing.max_per_group_per_month, cfg.seed)
    rej.add("phishing", "cap", "max_per_group_per_month", dropped["url_raw"])
    counts["phishing_final"] = len(df)

    return df.assign(
        label=1,
        source=f"{cfg.phishing.source}",
        month_borrowed=False,
        benign_stratum=None,
        provenance=df["first_seen_method"].astype(str),
    )


def assign_stratum(df: pd.DataFrame, cfg: CorpusConfig, tranco: dict[str, int]) -> pd.Series:
    listed = set(cfg.platform_suffixes) | set(cfg.extra_platform_domains)
    rank = df["etld1_icann"].map(tranco)

    def one(is_plat: bool, pkey: str | None, r: float) -> str:
        if is_plat:
            return "platform" if pkey in listed else "unlisted_platform"
        if pd.isna(r) or r > cfg.benign_cc.tranco_top_n:
            return "not_in_tranco"
        return "popular" if r <= cfg.benign.popular_top_n else "longtail"

    return pd.Series(
        [one(p, k, r) for p, k, r in zip(df["is_platform_hosted"], df["platform_key"], rank, strict=True)],
        index=df.index,
    )


def prepare_benign_pool(cands: pd.DataFrame, cfg: CorpusConfig, tranco: dict[str, int],
                        phish_canon: set[str], phish_tenants: set[str],
                        rej: Rejections, counts: dict[str, int]) -> pd.DataFrame:
    extra_platform = as_frozenset(cfg.extra_platform_domains)
    df = cands.rename(columns={"url": "url_raw"}).copy()
    df["first_seen_ts"] = to_utc(df["fetch_time"])
    in_win = (df["first_seen_ts"] >= cfg.window_start) & (df["first_seen_ts"] < cfg.window_end)
    df = df[in_win]
    counts["benign_candidates_in_window"] = len(df)

    df = canonicalize_frame(df, "url_raw", "benign", rej, extra_platform)
    df = df.sort_values(["url_canonical", "first_seen_ts", "url_raw"], kind="stable")
    dup = df.duplicated("url_canonical", keep="first")
    rej.add("benign", "dedup", "duplicate_canonical", df.loc[dup, "url_raw"])
    df = df[~dup].copy()

    conflict = df["url_canonical"].isin(phish_canon)
    counts["label_conflicts"] = int(conflict.sum())
    rej.add("benign", "contamination", "url_seen_in_phishing", df.loc[conflict, "url_raw"])
    df = df[~conflict].copy()

    df["benign_stratum"] = assign_stratum(df, cfg, tranco)
    bad_stratum = ~df["benign_stratum"].isin(["platform", *STRATA_NONPLATFORM])
    for reason, part in df[bad_stratum].groupby("benign_stratum"):
        rej.add("benign", "stratum", str(reason), part["url_raw"])
    df = df[~bad_stratum]

    tenant = (df["benign_stratum"] == "platform") & df["etld1_private"].isin(phish_tenants)
    rej.add("benign", "contamination", "platform_tenant_seen_in_phishing", df.loc[tenant, "url_raw"])
    df = df[~tenant]

    df, dropped = cap_per_group(df, ["etld1_private"], cfg.benign.max_per_group, cfg.seed)
    rej.add("benign", "cap", "max_per_group", dropped["url_raw"])
    df["month"] = month_str(df["first_seen_ts"])
    df["_m"] = df["month"].map(month_to_int)
    df["_k"] = stable_key(cfg.seed, df["url_canonical"])
    counts["benign_pool"] = len(df)
    return df


def month_cell_targets(phish_m: pd.DataFrame, phish_all: pd.DataFrame, cfg: CorpusConfig) -> dict[tuple[str, bool], int]:
    total = cfg.benign.ratio * len(phish_m)
    n_plat = int(round(total * cfg.benign.platform_share))
    n_non = total - n_plat
    split = largest_remainder(n_non, dict(cfg.benign.nonplatform_weights))
    split["platform"] = n_plat

    def home_share(is_plat: bool) -> float:
        part = phish_m[phish_m["is_platform_hosted"] == is_plat]
        if part.empty:
            part = phish_all[phish_all["is_platform_hosted"] == is_plat]
        return float(part["is_homepage"].mean()) if len(part) else 0.0

    targets: dict[tuple[str, bool], int] = {}
    for stratum, n in split.items():
        if cfg.benign.match_homepage_share:
            h = home_share(stratum == "platform")
            cells = largest_remainder(n, {"home": h, "deep": 1.0 - h}) if n else {"home": 0, "deep": 0}
            targets[(stratum, True)] = cells["home"]
            targets[(stratum, False)] = cells["deep"]
        else:
            targets[(stratum, None)] = n  # type: ignore[index]
    return targets


PLATFORM_CELL_PREFIX = "platform:"


def listed_platforms(cfg: CorpusConfig) -> frozenset[str]:
    return frozenset(cfg.platform_suffixes) | frozenset(cfg.extra_platform_domains)


def platform_mix(phish_all: pd.DataFrame, listed: Iterable[str]) -> dict[str, float]:
    listed = set(listed)
    plat = phish_all[phish_all["is_platform_hosted"].astype(bool) & phish_all["platform_key"].isin(listed)]
    if plat.empty:
        return {}
    return {str(k): float(v) for k, v in plat["platform_key"].value_counts(normalize=True).sort_index().items()}


def platform_home_shares(phish_m: pd.DataFrame, phish_all: pd.DataFrame, platforms: Iterable[str],
                         shrinkage: float) -> dict[str, float]:
    out: dict[str, float] = {}
    for p in platforms:
        all_p = phish_all.loc[phish_all["platform_key"] == p, "is_homepage"]
        m_p = phish_m.loc[phish_m["platform_key"] == p, "is_homepage"]
        h_window = float(all_p.mean()) if len(all_p) else 0.0
        denom = len(m_p) + shrinkage
        out[p] = float((m_p.sum() + shrinkage * h_window) / denom) if denom > 0 else h_window
    return out


def home_deep_split(n: int, home_share: float) -> tuple[int, int]:
    if n <= 0:
        return 0, 0
    cells = largest_remainder(n, {"home": home_share, "deep": 1.0 - home_share})
    return cells["home"], cells["deep"]


def feasible_n(home_share: float, cap_home: int, cap_deep: int) -> int:
    lim = []
    if home_share > 0:
        lim.append(cap_home / home_share)
    if home_share < 1:
        lim.append(cap_deep / (1.0 - home_share))
    total = cap_home + cap_deep
    n = max(0, min(int(np.floor(min(lim))) if lim else 0, total))

    def fits(k: int) -> bool:
        h, d = home_deep_split(k, home_share)
        return h <= cap_home and d <= cap_deep

    while n > 0 and not fits(n):
        n -= 1
    while n < total and fits(n + 1):
        n += 1
    return n


def allocate_platform_cells(n_plat: int, weights: dict[str, float], home_shares: dict[str, float],
                            capacity: dict[tuple[str, bool], int]) -> tuple[dict[tuple[str, bool], int], int]:
    alloc = {p: 0 for p in weights}
    room = {p: feasible_n(home_shares.get(p, 0.0), capacity.get((p, True), 0), capacity.get((p, False), 0))
            for p in weights}
    active = {p: w for p, w in weights.items() if w > 0 and room[p] > 0}
    remaining = max(0, int(n_plat))
    while remaining > 0 and active:
        share = largest_remainder(remaining, active)
        saturated = []
        for p in sorted(share):
            take = min(share[p], room[p] - alloc[p])
            alloc[p] += take
            remaining -= take
            if alloc[p] >= room[p]:
                saturated.append(p)
        if not saturated and remaining > 0:
            break
        for p in saturated:
            active.pop(p, None)
    cells: dict[tuple[str, bool], int] = {}
    for p in sorted(alloc):
        h, d = home_deep_split(alloc[p], home_shares.get(p, 0.0))
        cells[(p, True)], cells[(p, False)] = h, d
    return cells, remaining


def platform_capacity(rows: pd.DataFrame) -> dict[tuple[str, bool], int]:
    if rows.empty:
        return {}
    return {(str(p), bool(h)): int(n) for (p, h), n in rows.groupby(["platform_key", "is_homepage"]).size().items()}


PLATFORM_MONTH_MIN_ROWS = 100


def platform_homepage_summary(phish: pd.DataFrame, benign: pd.DataFrame, listed: Iterable[str],
                              min_rows_month: int = PLATFORM_MONTH_MIN_ROWS) -> dict[str, dict[str, float | int | None]]:
    listed = sorted(set(listed))
    ph = phish[phish["platform_key"].isin(listed)]
    bn = benign[(benign["benign_stratum"] == "platform") & benign["platform_key"].isin(listed)]
    n_ph_all, n_bn_all = len(ph), len(bn)
    out: dict[str, dict[str, float | int | None]] = {}
    for p in listed:
        hp = ph.loc[ph["platform_key"] == p, "is_homepage"]
        hb = bn.loc[bn["platform_key"] == p, "is_homepage"]
        sh_ph = len(hp) / n_ph_all if n_ph_all else 0.0
        sh_bn = len(hb) / n_bn_all if n_bn_all else 0.0
        diffs = []
        for month, hpm in ph.loc[ph["platform_key"] == p].groupby("month")["is_homepage"]:
            hbm = bn.loc[(bn["platform_key"] == p) & (bn["month"] == month), "is_homepage"]
            if len(hpm) >= min_rows_month and len(hbm) >= min_rows_month:
                diffs.append(abs(float(hbm.mean()) - float(hpm.mean())))
        out[p] = {
            "n_phishing": int(len(hp)),
            "n_benign": int(len(hb)),
            "homepage_share_phishing": round(float(hp.mean()), 4) if len(hp) else None,
            "homepage_share_benign": round(float(hb.mean()), 4) if len(hb) else None,
            "coverage": round(sh_bn / sh_ph, 4) if sh_ph > 0 else None,
            "max_monthly_diff": round(max(diffs), 4) if diffs else None,
        }
    return out


def _share(mask: pd.Series, values: pd.Series) -> float | None:
    part = values[mask.to_numpy()]
    return round(float(part.mean()), 4) if len(part) else None


def stratum_homepage_shares(phish_m: pd.DataFrame, benign_m: pd.DataFrame) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    if len(phish_m):
        pp = phish_m["is_platform_hosted"].astype(bool)
        out["homepage_share_phishing_platform"] = _share(pp, phish_m["is_homepage"])
        out["homepage_share_phishing_nonplatform"] = _share(~pp, phish_m["is_homepage"])
    else:
        out["homepage_share_phishing_platform"] = out["homepage_share_phishing_nonplatform"] = None
    if len(benign_m):
        bp = benign_m["benign_stratum"] == "platform"
        out["homepage_share_benign_platform"] = _share(bp, benign_m["is_homepage"])
        out["homepage_share_benign_nonplatform"] = _share(~bp, benign_m["is_homepage"])
    else:
        out["homepage_share_benign_platform"] = out["homepage_share_benign_nonplatform"] = None
    return out


def sample_benign(pool: pd.DataFrame, phish: pd.DataFrame, cfg: CorpusConfig,
                  counts: dict[str, int]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    used = np.zeros(len(pool), dtype=bool)
    pool = pool.reset_index(drop=True)
    picks: list[pd.DataFrame] = []
    report: list[dict[str, Any]] = []
    bw = cfg.benign.month_borrow_window
    per_platform = cfg.benign.match_homepage_share and cfg.benign.match_homepage_per_platform
    listed = listed_platforms(cfg)
    mix = platform_mix(phish, listed) if per_platform else {}

    for month in sorted(phish["month"].unique()):
        pm = phish[phish["month"] == month]
        mi = month_to_int(month)
        dist = (pool["_m"] - mi).abs()
        near = dist <= bw
        targets = month_cell_targets(pm, phish, cfg)
        chosen: list[int] = []
        shortfall = 0
        plat_residual: dict[bool, int] = {}
        if per_platform:
            n_plat = targets.pop(("platform", True)) + targets.pop(("platform", False))
            shares = platform_home_shares(pm, phish, mix, cfg.benign.platform_home_shrinkage)
            plat_free = (pool["benign_stratum"] == "platform") & ~used
            cap_same = platform_capacity(pool[plat_free & (dist == 0)])
            mix_m = platform_mix(pm, listed) or mix
            cells, residual = allocate_platform_cells(n_plat, mix_m, shares, cap_same)
            if residual:
                cap_near = platform_capacity(pool[plat_free & near])
                cap_rest = {k: v - cells.get(k, 0) for k, v in cap_near.items()}
                extra, residual = allocate_platform_cells(residual, mix_m, shares, cap_rest)
                cells = {k: cells.get(k, 0) + extra.get(k, 0) for k in set(cells) | set(extra)}
            for (p, h), n in sorted(cells.items()):
                if n > 0:
                    targets[(PLATFORM_CELL_PREFIX + p, h)] = n
            if residual:
                part = pm[pm["is_platform_hosted"].astype(bool)]
                h_all = float(part["is_homepage"].mean()) if len(part) else 0.0
                rh, rd = home_deep_split(residual, h_all)
                plat_residual = {True: rh, False: rd}

        def take(mask: pd.Series, n: int) -> int:
            if n <= 0:
                return 0
            sel_mask = (mask & near & ~used).to_numpy()
            cand = pool[sel_mask].assign(_d=dist.to_numpy()[sel_mask])
            cand = cand.sort_values(["_d", "_k"], kind="stable").head(n)
            idx = cand.index.to_numpy()
            used[idx] = True
            chosen.extend(idx.tolist())
            return len(idx)

        deficit: Counter[tuple[str, bool | None]] = Counter({("platform", h): n for h, n in plat_residual.items()})
        for (stratum, home), n in sorted(targets.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
            if stratum.startswith(PLATFORM_CELL_PREFIX):
                mask = (pool["benign_stratum"] == "platform") & (
                    pool["platform_key"] == stratum[len(PLATFORM_CELL_PREFIX):])
            else:
                mask = pool["benign_stratum"] == stratum
            if home is not None:
                mask &= pool["is_homepage"] == home
            got = take(mask, n)
            group = "platform" if stratum == "platform" or stratum.startswith(PLATFORM_CELL_PREFIX) else "nonplatform"
            deficit[(group, home)] += n - got
        everything = pd.Series(True, index=pool.index)
        for (group, home), need in sorted(deficit.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
            if need <= 0:
                continue
            same_home = everything if home is None else pool["is_homepage"] == home
            in_group = pool["benign_stratum"] == "platform"
            if group != "platform":
                in_group = ~in_group
            got = take(same_home & in_group, need)
            got += take(same_home, need - got)
            got += take(everything, need - got)
            shortfall += need - got

        sel = pool.loc[chosen].copy()
        sel["month_borrowed"] = sel["month"] != month
        sel["month"] = month
        picks.append(sel)
        report.append(
            {
                "month": month,
                "n_phishing": len(pm),
                "n_benign_target": cfg.benign.ratio * len(pm),
                "n_benign": len(sel),
                "shortfall": shortfall,
                "n_borrowed": int(sel["month_borrowed"].sum()),
                "homepage_share_phishing": round(float(pm["is_homepage"].mean()), 4),
                "homepage_share_benign": round(float(sel["is_homepage"].mean()), 4) if len(sel) else None,
                "platform_share_benign": round(float((sel["benign_stratum"] == "platform").mean()), 4)
                if len(sel) else None,
                **stratum_homepage_shares(pm, sel),
            }
        )
    benign = pd.concat(picks, ignore_index=True) if picks else pool.head(0)
    counts["benign_final"] = len(benign)
    counts["benign_shortfall_total"] = int(sum(r["shortfall"] for r in report))
    return benign.assign(
        label=0,
        n_snapshots=pd.NA,
        source="cc:" + benign["crawl"].astype(str),
        provenance=benign["warc_filename"].astype(str) + "#" + benign["warc_record_offset"].astype(str)
        + ":" + benign["warc_record_length"].astype(str),
    ), report


def code_version() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip() or "nogit"
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


def assemble(phish: pd.DataFrame, benign: pd.DataFrame, cfg: CorpusConfig, version: str) -> pa.Table:
    cols = [f.name for f in CORPUS_SCHEMA]
    both = pd.concat([phish, benign], ignore_index=True)
    both["corpus_version"] = f"{cfg.name}.{version}"
    both["first_seen_ts"] = pd.to_datetime(both["first_seen_ts"], utc=True).dt.floor("ms")
    both["n_snapshots"] = both["n_snapshots"].astype("Int32")
    both["label"] = both["label"].astype("int8")
    both = both[cols].sort_values(["month", "label", "url_canonical"], ascending=[True, False, True],
                                  kind="stable", ignore_index=True)
    return pa.Table.from_pandas(both, schema=CORPUS_SCHEMA, preserve_index=False).replace_schema_metadata(None)


def content_sha256(table: pa.Table, exclude: tuple[str, ...] = ("corpus_version",)) -> str:
    import pyarrow.compute as pc

    table = table.combine_chunks()
    h = hashlib.sha256()
    for name in table.column_names:
        if name in exclude:
            continue
        col = pc.fill_null(pc.cast(table.column(name), pa.string()), "")
        h.update(name.encode("utf-8") + b"\x00")
        for chunk in col.chunks:
            h.update("\x1f".join(chunk.to_pylist()).encode("utf-8") + b"\x1e")
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(cfg: CorpusConfig, *, obs: pd.DataFrame, candidates: pd.DataFrame, tranco: dict[str, int],
          extra_phishing_urls: list[str] | None = None, version: str | None = None) -> dict[str, Any]:
    rej = Rejections()
    counts: dict[str, int] = {}
    version = version or code_version()
    extra_platform = as_frozenset(cfg.extra_platform_domains)

    phish = prepare_phishing(obs, cfg, tranco, rej, counts)
    phish_canon, phish_tenants = phishing_exclusion_sets(obs, extra_phishing_urls or [], extra_platform)
    pool = prepare_benign_pool(candidates, cfg, tranco, phish_canon, phish_tenants, rej, counts)
    benign, monthly = sample_benign(pool, phish, cfg, counts)
    table = assemble(phish, benign, cfg, version)
    corpus = table.to_pandas()
    listed = listed_platforms(cfg)
    hosts = corpus["host"].drop_duplicates()
    pkey = dict(zip(hosts, hosts.map(lambda h: platform_key(domain_info(h, extra_platform))), strict=True))
    corpus_pk = corpus["host"].map(pkey).where(lambda s: s.isin(listed))
    report = artifact_report(corpus, platform_keys=corpus_pk)
    return {"table": table, "rejected": rej.frame(), "counts": {**counts, **rej.counts()},
            "monthly": monthly, "artifacts": report,
            "platform_homepage": platform_homepage_summary(phish, benign, listed)}


def run(cfg: CorpusConfig) -> Path:
    obs = pd.read_parquet(cfg.feed_observations)
    candidates = load_candidates(cfg.benign_cc.out_dir)
    tranco = load_tranco_ranks(cfg.tranco_path)
    extra = read_extra_phishing(cfg.extra_phishing_url_files)
    result = build(cfg, obs=obs, candidates=candidates, tranco=tranco, extra_phishing_urls=extra)

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = cfg.out_dir / f"{cfg.name}.parquet"
    pq.write_table(result["table"], corpus_path, compression="zstd")
    result["rejected"].to_parquet(cfg.out_dir / "rejected.parquet", index=False)
    (cfg.out_dir / "artifact_report.json").write_text(json.dumps(result["artifacts"], indent=2, ensure_ascii=False))

    cc_meta_path = cfg.benign_cc.out_dir / "_meta.json"
    import duckdb, pyarrow, tldextract  # noqa: E401 — версии для манифеста
    from src.data.benign_cc import candidate_files

    manifest = {
        "name": cfg.name,
        "built_at": datetime.now(tz=timezone.utc).isoformat(),
        "code_version": code_version(),
        "config": cfg.to_dict(),
        "psl_snapshot": PSL_SNAPSHOT_ID,
        "tranco_list_id": cfg.tranco_list_id,
        "common_crawl": json.loads(cc_meta_path.read_text()) if cc_meta_path.exists() else None,
        "versions": {"python": py_platform.python_version(), "pandas": pd.__version__,
                     "pyarrow": pyarrow.__version__, "duckdb": duckdb.__version__,
                     "tldextract": tldextract.__version__},
        "inputs_sha256": {
            str(cfg.feed_observations): sha256_file(cfg.feed_observations),
            str(cfg.tranco_path): sha256_file(cfg.tranco_path),
            "benign_candidates": hashlib.sha256(
                "".join(sha256_file(p) for p in candidate_files(cfg.benign_cc.out_dir)).encode()
            ).hexdigest(),
        },
        "output_sha256": sha256_file(corpus_path),
        "content_sha256": content_sha256(result["table"]),
        "rows": result["table"].num_rows,
        "counts": result["counts"],
        "monthly": result["monthly"],
        "platform_homepage": result["platform_homepage"],
        "artifact_alarms": result["artifacts"]["alarms"],
    }
    (cfg.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    logger.info("corpus: %s rows=%d alarms=%s", corpus_path, manifest["rows"], manifest["artifact_alarms"])
    return corpus_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the URL corpus.")
    parser.add_argument("--config", type=Path, default=Path("configs/corpus_v2.yaml"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    run(load_config(args.config))
    return 0


if __name__ == "__main__":
    sys.exit(main())
