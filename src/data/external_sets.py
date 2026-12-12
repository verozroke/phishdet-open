from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.build_corpus import (Rejections, canonicalize_frame, cap_per_group, load_candidates,
                                   load_tranco_ranks, month_str, phishing_exclusion_sets, prepare_benign_pool, to_utc)
from src.data.config import CorpusConfig
from src.data.domains import as_frozenset

PHISH_CAP = 50
EXTERNAL_COLUMNS: tuple[str, ...] = ("url_canonical", "label", "month", "etld1_icann", "etld1_private",
                                     "is_platform_hosted", "is_homepage", "platform_key", "benign_stratum", "source")


def phishtank_frame(table: pd.DataFrame, cfg: CorpusConfig) -> pd.DataFrame:
    df = canonicalize_frame(table, "url_raw", "phishing", Rejections(), as_frozenset(cfg.extra_platform_domains))
    df = df.sort_values(["url_canonical", "submission_time", "url_raw"], kind="stable")
    df = df[~df.duplicated("url_canonical", keep="first")].copy()
    df["month"] = month_str(to_utc(df["submission_time"]))
    return df.reset_index(drop=True)


def submitted_after(pt: pd.DataFrame, date: str) -> pd.DataFrame:
    start = pd.Timestamp(date, tz="UTC") + pd.Timedelta(days=1)
    ts = to_utc(pt["submission_time"])
    return pt[ts.notna() & (ts >= start)].reset_index(drop=True)


def external_phishing(pt: pd.DataFrame, corpus: pd.DataFrame, openphish_canon: set[str], *, seed: int,
                      max_per_group: int = PHISH_CAP) -> tuple[pd.DataFrame, dict[str, int]]:
    counts = {"phishtank_canonical": int(len(pt))}
    df = pt[~pt["url_canonical"].isin(openphish_canon) & ~pt["url_canonical"].isin(set(corpus["url_canonical"]))]
    counts["not_in_openphish_history"] = int(len(df))
    df = df[~df["etld1_private"].isin(set(corpus["etld1_private"]))]
    counts["domain_not_in_corpus"] = int(len(df))
    df, _ = cap_per_group(df, ["etld1_private"], max_per_group, seed)
    counts["after_cap"] = int(len(df))
    out = df.assign(label=1, benign_stratum=None, source="phishtank")
    return out[list(EXTERNAL_COLUMNS)].sort_values("url_canonical", kind="mergesort").reset_index(drop=True), counts


def external_benign(cfg_post: CorpusConfig, corpus: pd.DataFrame, feed_observations: pd.DataFrame,
                    extra_phish_urls: list[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    canon, tenants = phishing_exclusion_sets(feed_observations, extra_phish_urls,
                                             as_frozenset(cfg_post.extra_platform_domains))
    counts: dict[str, int] = {}
    pool = prepare_benign_pool(load_candidates(cfg_post.benign_cc.out_dir), cfg_post,
                               load_tranco_ranks(cfg_post.tranco_path), canon, tenants, Rejections(), counts)
    counts["pool_after_corpus_filters"] = int(len(pool))
    pool = pool[~pool["etld1_private"].isin(set(corpus["etld1_private"]))
                & ~pool["url_canonical"].isin(set(corpus["url_canonical"]))]
    counts["domain_not_in_corpus"] = int(len(pool))
    out = pool.assign(label=0, source="common_crawl_post")
    return out[list(EXTERNAL_COLUMNS)].sort_values("url_canonical", kind="mergesort").reset_index(drop=True), counts


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)
