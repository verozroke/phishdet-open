from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from src.collector.models import utc_now_epoch
from src.collector.sources import parse_openphish_text
from src.collector.store import METHOD_GIT, CollectorStore

logger = logging.getLogger("collector.backfill_git")

DEFAULT_REMOTE = "https://github.com/openphish/public_feed.git"
DEFAULT_REPO = Path("data/external/openphish_public_feed.git")
FEED_PATH = "feed.txt"


@dataclass(frozen=True, slots=True)
class Commit:

    sha: str
    committed_at: int


@dataclass(frozen=True, slots=True)
class BackfillStats:

    commits_seen: int
    commits_ingested: int
    n_new_urls: int


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, errors="replace"
    )
    return result.stdout


BARE_REQUIRED_DIRS = ("refs/heads", "refs/tags", "objects/info")


def repair_bare_repo(repo: Path) -> list[str]:
    created: list[str] = []
    if not (repo / "HEAD").is_file() or not (repo / "objects").is_dir():
        return created
    for rel in BARE_REQUIRED_DIRS:
        d = repo / rel
        if not d.is_dir():
            d.mkdir(parents=True, exist_ok=True)
            created.append(rel)
    return created


def sync_repo(repo: Path, remote: str = DEFAULT_REMOTE) -> None:
    if not repo.exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--bare", "--quiet", remote, str(repo)], check=True)
    else:
        created = repair_bare_repo(repo)
        if created:
            logger.warning("repaired bare repo %s: created %s", repo, created)
        subprocess.run(
            ["git", "-C", str(repo), "fetch", "--quiet", "origin", "+refs/heads/*:refs/heads/*"],
            check=True,
        )


def iter_feed_commits(repo: Path, feed_path: str = FEED_PATH) -> Iterator[Commit]:
    out = _git(repo, "log", "--reverse", "--format=%H %ct", "--", feed_path)
    for line in out.splitlines():
        if line.strip():
            sha, ts = line.split()
            yield Commit(sha=sha, committed_at=int(ts))


def read_feed_at(repo: Path, commit: str, feed_path: str = FEED_PATH) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(repo), "show", f"{commit}:{feed_path}"], check=True, capture_output=True
    )
    return result.stdout


def backfill(
    repo: Path, store: CollectorStore, source: str = "openphish", *, now: int | None = None
) -> BackfillStats:
    now = utc_now_epoch() if now is None else now
    seen = ingested = n_new = 0
    for commit in iter_feed_commits(repo):
        seen += 1
        if store.has_git_snapshot(source, commit.sha):
            continue
        records = parse_openphish_text(read_feed_at(repo, commit.sha), source=source)
        stats = store.ingest(
            source,
            records,
            observed_at=commit.committed_at,
            method=METHOD_GIT,
            ref=commit.sha,
            now=now,
        )
        ingested += 1
        n_new += stats.n_new
        if ingested % 1000 == 0:
            logger.info("ingested %d commits, %d new urls so far", ingested, n_new)
    return BackfillStats(commits_seen=seen, commits_ingested=ingested, n_new_urls=n_new)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill OpenPhish first-seen from git history.")
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--remote", default=DEFAULT_REMOTE)
    parser.add_argument("--db", type=Path, default=Path("data/collector/collector.sqlite"))
    parser.add_argument("--no-sync", action="store_true", help="do not clone/fetch")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if not args.no_sync:
        sync_repo(args.repo, args.remote)
    with CollectorStore(args.db) as store:
        stats = backfill(args.repo, store)
    logger.info(
        "commits_seen=%d commits_ingested=%d new_urls=%d",
        stats.commits_seen, stats.commits_ingested, stats.n_new_urls,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
