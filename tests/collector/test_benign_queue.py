from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from src.collector import benign_queue as bq
from src.collector.export import export_parquet
from src.collector.models import FeedRecord
from src.collector.store import HTML_PENDING, METHOD_BENIGN, METHOD_LIVE, CollectorStore
from src.data.build_corpus import phishing_exclusion_sets

NOW = 2_000_000_000
ROOT = Path(__file__).resolve().parents[2]
LISTED = frozenset({"pages.dev", "github.io", "webflow.io", "weebly.com"})
EXTRA = frozenset({"weebly.com"})


def make_pool() -> pd.DataFrame:
    rows = []
    for i in range(300):
        rows.append((f"https://p{i // 3}.com/" + ("" if i % 10 < 3 else f"a{i}"), "popular", f"p{i // 3}.com"))
    for i in range(200):
        rows.append((f"https://l{i // 2}.org/" + ("" if i % 10 < 3 else f"b{i}"), "longtail", f"l{i // 2}.org"))
    for i in range(100):
        rows.append((f"https://g{i}.github.io/" + ("" if i % 2 else "post"), "platform", f"g{i}.github.io"))
        rows.append((f"https://w{i}.webflow.io/" + ("" if i % 2 else "about"), "platform", f"w{i}.webflow.io"))
    df = pd.DataFrame(rows, columns=["url", "stratum", "etld1_private"])
    df["url_canonical"] = df["url"]
    df["is_homepage"] = df["url"].str.match(r"^https://[^/]+/$")
    df["platform_key"] = df["url"].str.extract(r"\.(github\.io|webflow\.io)/")[0].where(df["stratum"] == "platform")
    df["crawl"], df["month"] = "CC-MAIN-2026-39", "2026-09"
    return df[list(bq.POOL_COLUMNS)]


def seed_phishing_ok(store: CollectorStore, urls: list[str], at: int = NOW - 3600) -> None:
    store.ingest("openphish", [FeedRecord(u, "openphish") for u in urls], observed_at=at, method=METHOD_LIVE,
                 ref=str(at), now=at)
    for u in urls:
        store.record_html_fetch("openphish", u, attempt_at=at, status="ok", fields={"http_status": 200})


PHISH = ([f"http://evil{i}.com/" + ("" if i < 7 else "login") for i in range(28)]
         + [f"https://ph{i}.github.io/repo/x.html" for i in range(6)] + [f"https://ph{i}.webflow.io/" for i in range(6)])


@pytest.fixture()
def store(tmp_path: Path) -> CollectorStore:
    s = CollectorStore(tmp_path / "db.sqlite")
    yield s
    s.close()


def test_plan_ratio_and_composition(store: CollectorStore) -> None:
    seed_phishing_ok(store, PHISH)
    p = bq.plan(store, make_pool(), bq.QueueConfig(), now=NOW, listed=LISTED, extra_icann=EXTRA)
    assert p["phishing_ok"] == 40 and p["n_target"] == 80 and p["shortfall"] == 0
    sel = p["selected"]
    assert len(sel) == 80
    plat = sel[sel["stratum"] == "platform"]
    assert len(plat) == 12
    gh, wf = plat[plat["platform_key"] == "github.io"], plat[plat["platform_key"] == "webflow.io"]
    assert len(gh) == len(wf) == 6 and not gh["is_homepage"].any() and wf["is_homepage"].all()
    non = sel[sel["stratum"] != "platform"]
    assert non["is_homepage"].mean() == pytest.approx(0.25, abs=0.02)
    assert (non["stratum"] == "popular").sum() == round(68 * 45 / 70)
    assert sel["etld1_private"].value_counts().max() == 1


def test_enqueue_then_controller_holds_ratio(store: CollectorStore) -> None:
    seed_phishing_ok(store, PHISH)
    pool, cfg = make_pool(), bq.QueueConfig()
    p = bq.plan(store, pool, cfg, now=NOW, listed=LISTED, extra_icann=EXTRA)
    assert bq.enqueue(store, p["selected"], now=NOW) == 80
    assert store.count_by_html_status(bq.BENIGN_SOURCE, HTML_PENDING) == 80
    again = bq.plan(store, pool, cfg, now=NOW + 60, listed=LISTED, extra_icann=EXTRA)
    assert again["n_target"] == 0
    queued = sorted(store.known_urls(bq.BENIGN_SOURCE))
    for i, u in enumerate(queued):
        store.record_html_fetch(bq.BENIGN_SOURCE, u, attempt_at=NOW + 600, status="ok" if i < 70 else "http_error",
                                fields={})
    third = bq.plan(store, pool, cfg, now=NOW + 3600, listed=LISTED, extra_icann=EXTRA)
    assert third["benign_ok"] == 70 and third["n_target"] == 10
    assert not set(third["selected"]["url"]) & set(queued)


def test_old_phishing_outside_window_ignored(store: CollectorStore) -> None:
    seed_phishing_ok(store, PHISH, at=NOW - 8 * 86400)
    assert bq.plan(store, make_pool(), bq.QueueConfig(), now=NOW, listed=LISTED, extra_icann=EXTRA)["n_target"] == 0


def test_max_per_run_and_shortfall(store: CollectorStore) -> None:
    seed_phishing_ok(store, PHISH)
    p = bq.plan(store, make_pool(), bq.QueueConfig(max_per_run=20), now=NOW, listed=LISTED, extra_icann=EXTRA)
    assert p["n_target"] == 20 and len(p["selected"]) == 20
    tiny = make_pool().head(5)
    q = bq.plan(store, tiny, bq.QueueConfig(), now=NOW, listed=LISTED, extra_icann=EXTRA)
    assert q["shortfall"] > 0 and len(q["selected"]) <= 5


def test_enqueued_rows_and_export_isolation(store: CollectorStore, tmp_path: Path) -> None:
    seed_phishing_ok(store, PHISH)
    p = bq.plan(store, make_pool(), bq.QueueConfig(), now=NOW, listed=LISTED, extra_icann=EXTRA)
    bq.enqueue(store, p["selected"], now=NOW)
    conn = sqlite3.connect(store.db_path)
    method, extra = conn.execute("SELECT first_seen_method, extra_json FROM urls WHERE source = ? LIMIT 1",
                                 (bq.BENIGN_SOURCE,)).fetchone()
    conn.close()
    assert method == METHOD_BENIGN and {"stratum", "is_homepage", "url_canonical"} <= set(json.loads(extra))
    out = tmp_path / "obs.parquet"
    assert export_parquet(store, out) == len(PHISH)
    assert export_parquet(store, out, include_benign=True) == len(PHISH) + 80
    obs = pd.read_parquet(out)
    canon, _ = phishing_exclusion_sets(obs, [], frozenset())
    assert not any("p1.com" in u or "l1.org" in u for u in canon)


def test_build_pool_from_corpus() -> None:
    corpus = pd.DataFrame({
        "url_raw": ["https://A.github.io/x", "https://www.ex.com/", "http://evil.com/"],
        "url_canonical": ["https://a.github.io/x", "https://www.ex.com/", "http://evil.com/"],
        "label": [0, 0, 1], "benign_stratum": ["platform", "popular", None], "is_homepage": [False, True, True],
        "host": ["a.github.io", "www.ex.com", "evil.com"], "etld1_private": ["a.github.io", "ex.com", "evil.com"],
        "source": ["cc:CC-MAIN-2026-39", "cc:CC-MAIN-2026-34", "openphish"], "month": ["2026-09", "2026-08", "2026-09"],
    })
    pool = bq.build_pool(corpus, EXTRA)
    assert list(pool.columns) == list(bq.POOL_COLUMNS) and len(pool) == 2
    gh = pool[pool["url_canonical"] == "https://a.github.io/x"].iloc[0]
    assert gh["platform_key"] == "github.io" and gh["url"] == "https://A.github.io/x" and gh["crawl"] == "CC-MAIN-2026-39"
    assert pd.isna(pool[pool["stratum"] == "popular"]["platform_key"].iloc[0])


def test_cli(store: CollectorStore, tmp_path: Path) -> None:
    seed_phishing_ok(store, PHISH)
    db = store.db_path
    assert bq.main(["enqueue", "--db", str(db), "--pool", str(tmp_path / "missing.parquet")]) == 1
    pool = tmp_path / "pool.parquet"
    make_pool().to_parquet(pool, index=False)
    cfg = str(ROOT / "configs/corpus_v2.yaml")
    assert bq.main(["enqueue", "--db", str(db), "--pool", str(pool), "--corpus-config", cfg, "--dry-run"]) == 0
    assert store.count_by_html_status(bq.BENIGN_SOURCE, HTML_PENDING) == 0
    assert bq.main(["enqueue", "--db", str(db), "--pool", str(pool), "--corpus-config", cfg]) == 0
    assert store.count_by_html_status(bq.BENIGN_SOURCE, HTML_PENDING) > 0


def test_export_pool_cli(tmp_path: Path) -> None:
    from tests.data.test_platform_cells import _cands, _cfg, _obs
    from tests.data.test_build_corpus import TRANCO
    from src.data.build_corpus import build

    table = build(_cfg(True), obs=_obs(), candidates=_cands(), tranco=TRANCO, version="t")["table"]
    corpus = tmp_path / "c.parquet"
    table.to_pandas().to_parquet(corpus, index=False)
    out = tmp_path / "pool.parquet"
    assert bq.main(["export-pool", "--corpus", str(corpus), "--corpus-config", str(ROOT / "configs/corpus_v2.yaml"),
                    "--out", str(out)]) == 0
    pool = pd.read_parquet(out)
    assert len(pool) == int((table.to_pandas()["label"] == 0).sum())
    assert set(pool.loc[pool["stratum"] == "platform", "platform_key"]) <= {"github.io", "webflow.io"}
