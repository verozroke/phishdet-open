from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True, slots=True)
class FeedRecord:

    url: str
    source: str
    source_ts: int | None = None
    source_id: str | None = None
    target: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    fresh_ts: int | None = None


@dataclass(frozen=True, slots=True)
class FetchResult:

    status: int
    content: bytes
    etag: str | None = None
    last_modified: str | None = None

    @property
    def not_modified(self) -> bool:
        return self.status == 304


def utc_now_epoch() -> int:
    return int(datetime.now(tz=timezone.utc).timestamp())


def epoch_to_iso(ts: int | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def iso_to_epoch(value: str | None) -> int | None:
    if not value:
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp())
