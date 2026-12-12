from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.collector.models import FeedRecord, utc_now_epoch
from src.collector.store import BENIGN_SOURCES, HTML_PENDING, METHOD_BENIGN, CollectorStore
from src.data.build_corpus import (allocate_platform_cells, home_deep_split, largest_remainder, platform_home_shares,
                                   platform_mix)
from src.data.canonicalize import CanonicalizationError, canonicalize
from src.data.domains import as_frozenset, domain_info, platform_key

logger = logging.getLogger("collector.benign_queue")

BENIGN_SOURCE = "benign_cc"
assert BENIGN_SOURCE in BENIGN_SOURCES
POOL_COLUMNS: tuple[str, ...] = ("url", "url_canonical", "stratum", "is_homepage", "platform_key", "etld1_private",
                                 "crawl", "month")
NONPLATFORM_STRATA: tuple[str, ...] = ("popular", "longtail")


@dataclass(frozen=True, slots=True)
class QueueConfig:

    ratio: int = 2
    window_days: int = 7
    max_per_run: int = 3000
    platform_share: float = 0.15
    nonplatform_weights: dict[str, float] = field(default_factory=lambda: {"popular": 45.0, "longtail": 25.0})
    per_group_per_run: int = 1
    phishing_sources: tuple[str, ...] = ("openphish",)
    seed: int = 20260930


def load_platforms(corpus_config: Path) -> tuple[frozenset[str], frozenset[str]]:
    raw = yaml.safe_load(Path(corpus_config).read_text(encoding="utf-8"))
    plat = raw["platforms"]
    extra = as_frozenset(plat.get("extra_icann_domains", []))
    return as_frozenset(plat["psl_private_suffixes"]) | extra, extra


def build_pool(corpus: pd.DataFrame, extra_icann: frozenset[str]) -> pd.DataFrame:
    bn = corpus[corpus["label"] == 0]
    keys = bn["host"].map(lambda h: platform_key(domain_info(h, extra_icann)))
    pool = pd.DataFrame({
        "url": bn["url_raw"].astype(str).to_numpy(),
        "url_canonical": bn["url_canonical"].astype(str).to_numpy(),
        "stratum": bn["benign_stratum"].astype(str).to_numpy(),
        "is_homepage": bn["is_homepage"].astype(bool).to_numpy(),
        "platform_key": keys.where(bn["benign_stratum"] == "platform").to_numpy(),
        "etld1_private": bn["etld1_private"].astype(str).to_numpy(),
        "crawl": bn["source"].astype(str).str.removeprefix("cc:").to_numpy(),
        "month": bn["month"].astype(str).to_numpy(),
    })
    return pool.sort_values("url_canonical", kind="mergesort", ignore_index=True)


def export_pool(corpus_path: Path, corpus_config: Path, out: Path) -> int:
    corpus = pd.read_parquet(corpus_path, columns=["url_raw", "url_canonical", "label", "benign_stratum",
                                                   "is_homepage", "host", "etld1_private", "source", "month"])
    _, extra = load_platforms(corpus_config)
    pool = build_pool(corpus, extra)
    out.parent.mkdir(parents=True, exist_ok=True)
    pool.to_parquet(out, index=False)
    return len(pool)


def phishing_frame(urls: list[str], listed: frozenset[str], extra_icann: frozenset[str]) -> pd.DataFrame:
    rows = []
    for u in urls:
        try:
            c = canonicalize(u)
        except CanonicalizationError:
            continue
        info = domain_info(c.host, extra_icann)
        pk = platform_key(info)
        rows.append({"is_homepage": bool(c.is_homepage), "is_platform_hosted": bool(info.is_platform_hosted),
                     "platform_key": pk if pk in listed else None, "month": "window"})
    return pd.DataFrame(rows, columns=["is_homepage", "is_platform_hosted", "platform_key", "month"])


def rank_key(seed: int, urls: pd.Series) -> pd.Series:
    prefix = f"{seed}|".encode()
    return urls.map(lambda v: hashlib.sha256(prefix + str(v).encode("utf-8")).hexdigest()[:16])


def cell_targets(n: int, phish: pd.DataFrame, pool_free: pd.DataFrame, cfg: QueueConfig,
                 listed: frozenset[str]) -> tuple[dict[tuple[str, bool], int], int]:
    n_plat = int(round(n * cfg.platform_share))
    n_non = n - n_plat
    targets: dict[tuple[str, bool], int] = {}
    non = phish[~phish["is_platform_hosted"]] if len(phish) else phish
    h_non = float(non["is_homepage"].mean()) if len(non) else (float(phish["is_homepage"].mean()) if len(phish) else 0.5)
    for stratum, k in largest_remainder(n_non, dict(cfg.nonplatform_weights)).items():
        h, d = home_deep_split(k, h_non)
        targets[(stratum, True)], targets[(stratum, False)] = h, d
    plat_pool = pool_free[pool_free["stratum"] == "platform"]
    mix = platform_mix(phish, listed) if len(phish) else {}
    if mix:
        shares = platform_home_shares(phish, phish, mix, shrinkage=0.0)
    else:
        mix = plat_pool["platform_key"].value_counts(normalize=True).to_dict()
        shares = plat_pool.groupby("platform_key")["is_homepage"].mean().to_dict()
    capacity = {(str(p), bool(h)): int(c) for (p, h), c in plat_pool.groupby(["platform_key", "is_homepage"]).size().items()}
    cells, residual = allocate_platform_cells(n_plat, mix, shares, capacity)
    for (p, h), k in cells.items():
        if k > 0:
            targets[(f"platform:{p}", h)] = k
    return targets, residual


def select(pool_free: pd.DataFrame, targets: dict[tuple[str, bool], int], cfg: QueueConfig) -> tuple[pd.DataFrame, int]:
    ranked = pool_free.assign(_k=rank_key(cfg.seed, pool_free["url_canonical"])).sort_values(
        ["_k", "url_canonical"], kind="mergesort")
    used: dict[str, int] = {}
    picked: list[pd.DataFrame] = []
    short = 0
    for (cell, home), need in sorted(targets.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if need <= 0:
            continue
        if cell.startswith("platform:"):
            mask = (ranked["stratum"] == "platform") & (ranked["platform_key"] == cell.split(":", 1)[1])
        else:
            mask = ranked["stratum"] == cell
        cand = ranked[mask & (ranked["is_homepage"] == home)]
        take = []
        for idx, grp in zip(cand.index, cand["etld1_private"], strict=True):
            if used.get(grp, 0) >= cfg.per_group_per_run:
                continue
            used[grp] = used.get(grp, 0) + 1
            take.append(idx)
            if len(take) >= need:
                break
        short += need - len(take)
        picked.append(ranked.loc[take])
    out = pd.concat(picked) if picked else ranked.head(0)
    return out.drop(columns="_k"), short


def plan(store: CollectorStore, pool: pd.DataFrame, cfg: QueueConfig, *, now: int, listed: frozenset[str],
         extra_icann: frozenset[str]) -> dict[str, Any]:
    since = now - cfg.window_days * 86400
    phish_urls = store.html_ok_urls(cfg.phishing_sources, since=since)
    benign_ok = len(store.html_ok_urls([BENIGN_SOURCE], since=since))
    benign_pending = store.count_by_html_status(BENIGN_SOURCE, HTML_PENDING)
    deficit = cfg.ratio * len(phish_urls) - benign_ok - benign_pending
    n = max(0, min(deficit, cfg.max_per_run))
    known = store.known_urls(BENIGN_SOURCE)
    pool_free = pool[~pool["url"].isin(known)]
    info: dict[str, Any] = {"now": now, "window_days": cfg.window_days, "phishing_ok": len(phish_urls),
                            "benign_ok": benign_ok, "benign_pending": benign_pending, "deficit": int(deficit),
                            "n_target": int(n), "pool_total": int(len(pool)), "pool_free": int(len(pool_free))}
    if n == 0:
        return {**info, "selected": pool.head(0), "targets": {}, "shortfall": 0}
    phish = phishing_frame(phish_urls, listed, extra_icann)
    targets, residual = cell_targets(n, phish, pool_free, cfg, listed)
    chosen, short = select(pool_free, targets, cfg)
    return {**info, "selected": chosen, "targets": {f"{c}|{'home' if h else 'deep'}": k for (c, h), k in targets.items()},
            "shortfall": int(short + residual)}


def enqueue(store: CollectorStore, chosen: pd.DataFrame, *, now: int) -> int:
    records = [FeedRecord(url=r.url, source=BENIGN_SOURCE, extra={
        "url_canonical": r.url_canonical, "stratum": r.stratum, "is_homepage": bool(r.is_homepage),
        "platform_key": None if pd.isna(r.platform_key) else r.platform_key, "crawl": r.crawl, "month": r.month})
        for r in chosen.itertuples(index=False)]
    if not records:
        return 0
    stats = store.ingest(BENIGN_SOURCE, records, observed_at=now, method=METHOD_BENIGN,
                         ref=f"benign-queue:{now}", now=now)
    return stats.n_new


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live benign HTML queue (decision H1).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export-pool", help="ноутбук: пул из benign-части corpus_v2")
    e.add_argument("--corpus", type=Path, default=Path("data/corpus/corpus_v2/corpus_v2.parquet"))
    e.add_argument("--corpus-config", type=Path, default=Path("configs/corpus_v2.yaml"))
    e.add_argument("--out", type=Path, default=Path("data/interim/benign_pool.parquet"))
    q = sub.add_parser("enqueue", help="сервер: поставить benign-URL в очередь html_fetch")
    q.add_argument("--db", type=Path, default=Path("data/collector/collector.sqlite"))
    q.add_argument("--pool", type=Path, default=Path("data/interim/benign_pool.parquet"))
    q.add_argument("--corpus-config", type=Path, default=Path("configs/corpus_v2.yaml"))
    defaults = QueueConfig()
    q.add_argument("--ratio", type=int, default=defaults.ratio)
    q.add_argument("--window-days", type=int, default=defaults.window_days)
    q.add_argument("--max-per-run", type=int, default=defaults.max_per_run)
    q.add_argument("--dry-run", action="store_true", help="только план, без записи в базу")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if args.cmd == "export-pool":
        n = export_pool(args.corpus, args.corpus_config, args.out)
        logger.info("benign pool: %d rows -> %s", n, args.out)
        return 0
    if not args.pool.exists():
        logger.error("benign pool not found: %s (export-pool on the laptop, then scp; deploy/README.md §11)",
                     args.pool)
        return 1
    cfg = QueueConfig(ratio=args.ratio, window_days=args.window_days, max_per_run=args.max_per_run)
    listed, extra = load_platforms(args.corpus_config)
    pool = pd.read_parquet(args.pool, columns=list(POOL_COLUMNS))
    now = utc_now_epoch()
    with CollectorStore(args.db) as store:
        p = plan(store, pool, cfg, now=now, listed=listed, extra_icann=extra)
        n_new = 0 if args.dry_run else enqueue(store, p["selected"], now=now)
    summary = {k: v for k, v in p.items() if k != "selected"}
    summary.update({"selected": int(len(p["selected"])), "enqueued": n_new, "dry_run": bool(args.dry_run),
                    "config": asdict(cfg)})
    logger.info("benign queue: %s", json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
