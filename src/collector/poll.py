from __future__ import annotations

import argparse
import gzip
import hashlib
import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]
    import msvcrt

from src.collector.http import FetchError, build_client, fetch_conditional
from src.collector.models import utc_now_epoch
from src.collector.sources import SOURCES, SourceSpec
from src.collector.store import METHOD_LIVE, CollectorStore

logger = logging.getLogger("collector.poll")

DEFAULT_DB = Path("data/collector/collector.sqlite")
DEFAULT_RAW_DIR = Path("data/raw/feeds")
DEFAULT_USER_AGENT = os.environ.get(
    "PHISHDET_USER_AGENT",
    "phishdet-research/0.1 (Astana IT University master's research; non-commercial)",
)


@dataclass(frozen=True, slots=True)
class PollOutcome:

    status: str
    n_records: int = 0
    n_new: int = 0
    detail: str = ""


class LockBusy(RuntimeError):
    pass


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as fh:
        try:
            if fcntl is not None:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except (BlockingIOError, PermissionError, OSError) as exc:
            raise LockBusy(str(path)) from exc
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(fh, fcntl.LOCK_UN)
            else:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


def save_raw(raw_dir: Path, spec: SourceSpec, content: bytes, observed_at: int, sha256: str) -> Path:
    ts = datetime.fromtimestamp(observed_at, tz=timezone.utc)
    folder = raw_dir / spec.name / ts.strftime("%Y-%m")
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{ts.strftime('%Y%m%dT%H%M%SZ')}_{sha256[:8]}{spec.raw_suffix}"
    if spec.raw_suffix.endswith((".bz2", ".gz")):
        path = folder / stem
        path.write_bytes(content)
    else:
        path = folder / f"{stem}.gz"
        path.write_bytes(gzip.compress(content, mtime=0))
    return path


INTERVAL_SLACK_S = 10 * 60


def poll_once(
    spec: SourceSpec,
    store: CollectorStore,
    client: httpx.Client,
    raw_dir: Path,
    *,
    now: int | None = None,
    force: bool = False,
) -> PollOutcome:
    now = utc_now_epoch() if now is None else now
    state = store.get_fetch_state(spec.name)
    if not force and state.last_attempt_at is not None:
        elapsed = now - state.last_attempt_at
        if elapsed < spec.min_interval_s - INTERVAL_SLACK_S:
            return PollOutcome("skipped_interval", detail=f"{elapsed}s < {spec.min_interval_s}s")

    try:
        result = fetch_conditional(client, spec.url, etag=state.etag, last_modified=state.last_modified)
    except FetchError as exc:
        store.update_fetch_state(spec.name, attempt_at=now, success=False)
        return PollOutcome("error", detail=str(exc))

    if result.not_modified:
        store.update_fetch_state(spec.name, attempt_at=now, success=True)
        return PollOutcome("not_modified")

    sha256 = hashlib.sha256(result.content).hexdigest()
    records = spec.parser(result.content)
    raw_path = None
    if sha256 != state.last_sha256:
        raw_path = str(save_raw(raw_dir, spec, result.content, now, sha256))
    stats = store.ingest(
        spec.name,
        records,
        observed_at=now,
        method=METHOD_LIVE,
        ref=sha256,
        http_status=result.status,
        raw_path=raw_path,
        now=now,
    )
    store.update_fetch_state(
        spec.name,
        attempt_at=now,
        success=True,
        etag=result.etag,
        last_modified=result.last_modified,
        sha256=sha256,
    )
    return PollOutcome("ingested", n_records=stats.n_records, n_new=stats.n_new)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Poll one phishing feed once.")
    parser.add_argument("--source", required=True, choices=sorted(SOURCES))
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--force", action="store_true", help="ignore min interval")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    spec = SOURCES[args.source]
    lock_path = args.db.with_suffix(f".{spec.name}.lock")
    try:
        with file_lock(lock_path), CollectorStore(args.db) as store, build_client(DEFAULT_USER_AGENT) as client:
            outcome = poll_once(spec, store, client, args.raw_dir, force=args.force)
    except LockBusy:
        outcome = PollOutcome("locked", detail=str(lock_path))

    logger.info(
        "source=%s status=%s n_records=%d n_new=%d %s",
        spec.name, outcome.status, outcome.n_records, outcome.n_new, outcome.detail,
    )
    return 1 if outcome.status == "error" else 0


if __name__ == "__main__":
    sys.exit(main())
