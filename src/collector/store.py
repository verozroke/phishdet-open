from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from src.collector.models import FeedRecord, utc_now_epoch

SCHEMA_VERSION = 1

METHOD_LIVE = "live_poll"
METHOD_GIT = "git_history"
METHOD_BENIGN = "benign_queue"

BENIGN_SOURCES: frozenset[str] = frozenset({"benign_cc"})
HTML_PENDING = "pending"
HTML_SKIPPED_HISTORICAL = "skipped_historical"
HTML_EXPIRED = "expired"

HTML_FRESH_WINDOW_S = 24 * 3600

_SCHEMA = f"""
PRAGMA user_version = {SCHEMA_VERSION};

CREATE TABLE IF NOT EXISTS snapshots (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    source       TEXT    NOT NULL,
    observed_at  INTEGER NOT NULL,
    method       TEXT    NOT NULL,
    ref          TEXT    NOT NULL,
    http_status  INTEGER,
    n_records    INTEGER NOT NULL,
    n_new        INTEGER NOT NULL,
    raw_path     TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_snapshots_git
    ON snapshots(source, ref) WHERE method = '{METHOD_GIT}';
CREATE INDEX IF NOT EXISTS ix_snapshots_source_time ON snapshots(source, observed_at);

CREATE TABLE IF NOT EXISTS urls (
    source            TEXT    NOT NULL,
    url               TEXT    NOT NULL,
    first_seen_at     INTEGER NOT NULL,
    last_seen_at      INTEGER NOT NULL,
    n_snapshots       INTEGER NOT NULL,
    first_seen_method TEXT    NOT NULL,
    source_ts         INTEGER,
    source_id         TEXT,
    target            TEXT,
    extra_json        TEXT,
    html_status       TEXT    NOT NULL,
    PRIMARY KEY (source, url)
);
CREATE INDEX IF NOT EXISTS ix_urls_first_seen ON urls(first_seen_at);
CREATE INDEX IF NOT EXISTS ix_urls_html_status ON urls(html_status);

CREATE TABLE IF NOT EXISTS html_fetches (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    source        TEXT    NOT NULL,
    url           TEXT    NOT NULL,
    attempt_at    INTEGER NOT NULL,
    status        TEXT    NOT NULL,
    http_status   INTEGER,
    final_url     TEXT,
    n_redirects   INTEGER,
    content_type  TEXT,
    n_bytes       INTEGER,
    truncated     INTEGER,
    sha256        TEXT,
    path          TEXT,
    elapsed_ms    INTEGER,
    error         TEXT
);
CREATE INDEX IF NOT EXISTS ix_html_fetches_url ON html_fetches(source, url);

CREATE TABLE IF NOT EXISTS fetch_state (
    source           TEXT PRIMARY KEY,
    etag             TEXT,
    last_modified    TEXT,
    last_attempt_at  INTEGER,
    last_success_at  INTEGER,
    last_sha256      TEXT
);
"""

_UPSERT_URL = """
INSERT INTO urls (source, url, first_seen_at, last_seen_at, n_snapshots,
                  first_seen_method, source_ts, source_id, target, extra_json, html_status)
VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?)
ON CONFLICT (source, url) DO UPDATE SET
    first_seen_method = CASE WHEN excluded.first_seen_at < urls.first_seen_at
                             THEN excluded.first_seen_method ELSE urls.first_seen_method END,
    first_seen_at     = MIN(urls.first_seen_at, excluded.first_seen_at),
    last_seen_at      = MAX(urls.last_seen_at, excluded.last_seen_at),
    n_snapshots       = urls.n_snapshots + 1,
    source_ts         = CASE
                            WHEN urls.source_ts IS NULL THEN excluded.source_ts
                            WHEN excluded.source_ts IS NULL THEN urls.source_ts
                            ELSE MIN(urls.source_ts, excluded.source_ts)
                        END,
    source_id         = COALESCE(urls.source_id, excluded.source_id),
    target            = COALESCE(urls.target, excluded.target),
    extra_json        = COALESCE(urls.extra_json, excluded.extra_json)
"""


@dataclass(frozen=True, slots=True)
class IngestStats:

    snapshot_id: int
    n_records: int
    n_new: int


@dataclass(frozen=True, slots=True)
class FetchState:

    etag: str | None
    last_modified: str | None
    last_attempt_at: int | None
    last_success_at: int | None
    last_sha256: str | None


class CollectorStore:

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> CollectorStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._conn:
            yield self._conn

    def ingest(
        self,
        source: str,
        records: Iterable[FeedRecord],
        *,
        observed_at: int,
        method: str,
        ref: str,
        http_status: int | None = None,
        raw_path: str | None = None,
        now: int | None = None,
        html_fresh_window_s: int = HTML_FRESH_WINDOW_S,
    ) -> IngestStats:
        now = utc_now_epoch() if now is None else now

        def html_status_of(r: FeedRecord) -> str:
            ref_ts = observed_at if r.fresh_ts is None else r.fresh_ts
            return HTML_PENDING if (now - ref_ts) <= html_fresh_window_s else HTML_SKIPPED_HISTORICAL

        rows = [
            (
                source,
                r.url,
                observed_at,
                observed_at,
                method,
                r.source_ts,
                r.source_id,
                r.target,
                json.dumps(r.extra, sort_keys=True) if r.extra else None,
                html_status_of(r),
            )
            for r in records
        ]
        with self._tx() as conn:
            urls = {row[1] for row in rows}
            n_new = len(urls - self._existing_urls(conn, source, urls))
            conn.executemany(_UPSERT_URL, rows)
            cur = conn.execute(
                "INSERT INTO snapshots (source, observed_at, method, ref, http_status,"
                " n_records, n_new, raw_path) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (source, observed_at, method, ref, http_status, len(rows), n_new, raw_path),
            )
            snapshot_id = int(cur.lastrowid or 0)
        return IngestStats(snapshot_id=snapshot_id, n_records=len(rows), n_new=n_new)

    def has_git_snapshot(self, source: str, commit: str) -> bool:
        row = self._conn.execute(
            f"SELECT 1 FROM snapshots WHERE source = ? AND ref = ? AND method = '{METHOD_GIT}'",
            (source, commit),
        ).fetchone()
        return row is not None

    def get_fetch_state(self, source: str) -> FetchState:
        row = self._conn.execute(
            "SELECT etag, last_modified, last_attempt_at, last_success_at, last_sha256"
            " FROM fetch_state WHERE source = ?",
            (source,),
        ).fetchone()
        if row is None:
            return FetchState(None, None, None, None, None)
        return FetchState(*row)

    def update_fetch_state(
        self,
        source: str,
        *,
        attempt_at: int,
        success: bool,
        etag: str | None = None,
        last_modified: str | None = None,
        sha256: str | None = None,
    ) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO fetch_state (source, last_attempt_at) VALUES (?, ?)"
                " ON CONFLICT (source) DO UPDATE SET last_attempt_at = excluded.last_attempt_at",
                (source, attempt_at),
            )
            if success:
                conn.execute(
                    "UPDATE fetch_state SET last_success_at = ?,"
                    " etag = COALESCE(?, etag), last_modified = COALESCE(?, last_modified),"
                    " last_sha256 = COALESCE(?, last_sha256) WHERE source = ?",
                    (attempt_at, etag, last_modified, sha256, source),
                )

    def pending_html(self, *, now: int, max_age_s: int, limit: int) -> list[tuple[str, str, int]]:
        with self._tx() as conn:
            conn.execute(
                "UPDATE urls SET html_status = ? WHERE html_status = ? AND first_seen_at < ?",
                (HTML_EXPIRED, HTML_PENDING, now - max_age_s),
            )
        rows = self._conn.execute(
            "SELECT source, url, first_seen_at FROM urls WHERE html_status = ?"
            " ORDER BY first_seen_at DESC, url LIMIT ?",
            (HTML_PENDING, limit),
        ).fetchall()
        return [(str(a), str(b), int(c)) for a, b, c in rows]

    def record_html_fetch(self, source: str, url: str, *, attempt_at: int, status: str,
                          fields: dict[str, object]) -> None:
        cols = ["http_status", "final_url", "n_redirects", "content_type", "n_bytes",
                "truncated", "sha256", "path", "elapsed_ms", "error"]
        with self._tx() as conn:
            conn.execute(
                f"INSERT INTO html_fetches (source, url, attempt_at, status, {', '.join(cols)})"
                f" VALUES (?, ?, ?, ?, {', '.join('?' * len(cols))})",
                (source, url, attempt_at, status, *[fields.get(c) for c in cols]),
            )
            conn.execute("UPDATE urls SET html_status = ? WHERE source = ? AND url = ?", (status, source, url))

    def html_ok_urls(self, sources: Iterable[str], *, since: int) -> list[str]:
        src = sorted(set(sources))
        if not src:
            return []
        marks = ",".join("?" * len(src))
        rows = self._conn.execute(
            f"SELECT DISTINCT url FROM html_fetches WHERE status = 'ok' AND attempt_at >= ?"
            f" AND source IN ({marks}) ORDER BY url", (since, *src)).fetchall()
        return [str(u) for (u,) in rows]

    def count_by_html_status(self, source: str, status: str) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM urls WHERE source = ? AND html_status = ?",
                                      (source, status)).fetchone()[0])

    def known_urls(self, source: str) -> set[str]:
        return {str(u) for (u,) in self._conn.execute("SELECT url FROM urls WHERE source = ?", (source,))}

    def html_status_counts(self) -> dict[str, int]:
        rows = self._conn.execute("SELECT html_status, COUNT(*) FROM urls GROUP BY html_status").fetchall()
        return {str(k): int(v) for k, v in rows}

    def count_urls(self, source: str | None = None) -> int:
        if source is None:
            return int(self._conn.execute("SELECT COUNT(*) FROM urls").fetchone()[0])
        return self._count_urls(self._conn, source)

    def iter_urls(self) -> Iterator[sqlite3.Row]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield from conn.execute("SELECT * FROM urls ORDER BY source, first_seen_at, url")
        finally:
            conn.close()

    @staticmethod
    def _existing_urls(conn: sqlite3.Connection, source: str, urls: Iterable[str],
                       chunk: int = 500) -> set[str]:
        pending = list(urls)
        found: set[str] = set()
        for i in range(0, len(pending), chunk):
            part = pending[i:i + chunk]
            marks = ",".join("?" * len(part))
            found.update(u for (u,) in conn.execute(
                f"SELECT url FROM urls WHERE source = ? AND url IN ({marks})", (source, *part)))
        return found

    @staticmethod
    def _count_urls(conn: sqlite3.Connection, source: str) -> int:
        return int(conn.execute("SELECT COUNT(*) FROM urls WHERE source = ?", (source,)).fetchone()[0])
