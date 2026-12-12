from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from src.collector.backfill_git import backfill, iter_feed_commits, repair_bare_repo, sync_repo
from src.collector.export import EXPORT_SCHEMA, export_parquet
from src.collector.store import METHOD_GIT, METHOD_LIVE, CollectorStore
from src.collector.models import FeedRecord

T0 = 1_730_000_000


def _commit(repo: Path, content: str, ts: int) -> None:
    (repo / "feed.txt").write_text(content)
    env = {
        **os.environ,
        "GIT_AUTHOR_DATE": f"@{ts} +0000",
        "GIT_COMMITTER_DATE": f"@{ts} +0000",
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
    }
    subprocess.run(["git", "-C", str(repo), "add", "feed.txt"], check=True, env=env)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", str(ts)], check=True, env=env)


@pytest.fixture()
def feed_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "feed"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _commit(repo, "http://a.example/\nhttp://b.example/\n", T0)
    _commit(repo, "http://b.example/\nhttp://c.example/\n", T0 + 43_200)
    (repo / "README.md").write_text("x")
    subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "r"],
        check=True,
    )
    _commit(repo, "http://c.example/\nhttp://d.example/?x=1\n", T0 + 86_400)
    return repo


def test_iter_feed_commits_chronological_and_filtered(feed_repo: Path) -> None:
    commits = list(iter_feed_commits(feed_repo))
    assert [c.committed_at for c in commits] == [T0, T0 + 43_200, T0 + 86_400]


def test_backfill_first_seen_equals_first_commit(feed_repo: Path, tmp_path: Path) -> None:
    with CollectorStore(tmp_path / "db.sqlite") as store:
        stats = backfill(feed_repo, store)
        assert (stats.commits_seen, stats.commits_ingested, stats.n_new_urls) == (3, 3, 4)
        rows = {r["url"]: r for r in store.iter_urls()}
        assert rows["http://a.example/"]["first_seen_at"] == T0
        assert rows["http://a.example/"]["last_seen_at"] == T0
        assert rows["http://b.example/"]["n_snapshots"] == 2
        assert rows["http://b.example/"]["last_seen_at"] == T0 + 43_200
        assert rows["http://d.example/?x=1"]["first_seen_at"] == T0 + 86_400
        assert all(r["first_seen_method"] == METHOD_GIT for r in rows.values())


def test_backfill_is_idempotent(feed_repo: Path, tmp_path: Path) -> None:
    with CollectorStore(tmp_path / "db.sqlite") as store:
        backfill(feed_repo, store)
        again = backfill(feed_repo, store)
        assert (again.commits_ingested, again.n_new_urls) == (0, 0)
        assert store.count_urls() == 4


def test_backfill_merges_with_live_observations(feed_repo: Path, tmp_path: Path) -> None:
    with CollectorStore(tmp_path / "db.sqlite") as store:
        store.ingest("openphish", [FeedRecord("http://c.example/", "openphish")],
                     observed_at=T0 + 999_999, method=METHOD_LIVE, ref="live")
        backfill(feed_repo, store)
        rows = {r["url"]: r for r in store.iter_urls()}
        c = rows["http://c.example/"]
        assert c["first_seen_at"] == T0 + 43_200 and c["first_seen_method"] == METHOD_GIT
        assert c["last_seen_at"] == T0 + 999_999


def test_export_parquet_schema_and_values(feed_repo: Path, tmp_path: Path) -> None:
    out = tmp_path / "obs.parquet"
    with CollectorStore(tmp_path / "db.sqlite") as store:
        backfill(feed_repo, store)
        n = export_parquet(store, out)
    table = pq.read_table(out)
    assert n == table.num_rows == 4
    assert table.schema.remove_metadata() == EXPORT_SCHEMA
    df = table.to_pandas()
    a = df.loc[df.url_raw == "http://a.example/"].iloc[0]
    assert int(a.first_seen_ts.timestamp()) == T0
    assert a.html_status == "skipped_historical"
    assert b"collector_schema_version" in table.schema.metadata


def test_backfill_queues_only_fresh_commits_for_html(feed_repo: Path, tmp_path: Path) -> None:
    now = T0 + 86_400 + 3_600
    with CollectorStore(tmp_path / "db.sqlite") as store:
        backfill(feed_repo, store, now=now)
        status = {r["url"]: r["html_status"] for r in store.iter_urls()}
    assert status["http://d.example/?x=1"] == "pending"
    assert status["http://a.example/"] == "skipped_historical"
    assert status["http://c.example/"] == "pending"
    assert status["http://b.example/"] == "skipped_historical"


def test_sync_repairs_bare_copy_without_empty_dirs(feed_repo: Path, tmp_path: Path) -> None:
    import shutil

    bare = tmp_path / "feed.git"
    subprocess.run(["git", "clone", "--bare", "-q", str(feed_repo), str(bare)], check=True)
    subprocess.run(["git", "-C", str(bare), "pack-refs", "--all"], check=True)
    shutil.rmtree(bare / "refs")
    shutil.rmtree(bare / "objects" / "info", ignore_errors=True)
    bad = subprocess.run(["git", "-C", str(bare), "rev-parse", "--git-dir"], capture_output=True, check=False)
    assert bad.returncode == 128
    _commit(feed_repo, "http://e.example/\n", T0 + 2 * 86_400)
    sync_repo(bare)
    assert (bare / "refs" / "heads").is_dir()
    assert len(list(iter_feed_commits(bare, "feed.txt"))) == 4
    assert repair_bare_repo(bare) == []
    assert repair_bare_repo(tmp_path) == []
