from __future__ import annotations

import bz2
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

from src.collector.models import FeedRecord, iso_to_epoch

logger = logging.getLogger(__name__)

Parser = Callable[[bytes], list[FeedRecord]]


def is_http_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme.lower() in {"http", "https"} and bool(parts.netloc)


def parse_openphish_text(content: bytes, source: str = "openphish") -> list[FeedRecord]:
    text = content.decode("utf-8", errors="replace")
    seen: set[str] = set()
    records: list[FeedRecord] = []
    rejected = 0
    for line in text.splitlines():
        url = line.strip()
        if not url:
            continue
        if not is_http_url(url):
            rejected += 1
            continue
        if url in seen:
            continue
        seen.add(url)
        records.append(FeedRecord(url=url, source=source))
    if rejected:
        logger.warning("openphish: rejected %d non-http lines", rejected)
    return records


def parse_phishtank_json(content: bytes, source: str = "phishtank") -> list[FeedRecord]:
    raw = bz2.decompress(content) if content[:3] == b"BZh" else content
    payload = json.loads(raw.decode("utf-8", errors="replace"))
    if not isinstance(payload, list):
        raise ValueError("PhishTank payload must be a JSON list")
    seen: set[str] = set()
    records: list[FeedRecord] = []
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        url = str(entry.get("url") or "").strip()
        if not url or not is_http_url(url) or url in seen:
            continue
        seen.add(url)
        phish_id = entry.get("phish_id")
        records.append(
            FeedRecord(
                url=url,
                source=source,
                source_ts=iso_to_epoch(entry.get("submission_time")),
                fresh_ts=iso_to_epoch(entry.get("verification_time")),
                source_id=str(phish_id) if phish_id is not None else None,
                target=(entry.get("target") or None),
                extra={
                    "verification_time": entry.get("verification_time"),
                    "verified": entry.get("verified"),
                    "online": entry.get("online"),
                },
            )
        )
    return records


@dataclass(frozen=True, slots=True)
class SourceSpec:

    name: str
    url: str
    parser: Parser
    min_interval_s: int
    raw_suffix: str


SOURCES: dict[str, SourceSpec] = {
    "openphish": SourceSpec(
        name="openphish",
        url="https://openphish.com/feed.txt",
        parser=parse_openphish_text,
        min_interval_s=55 * 60,
        raw_suffix=".txt",
    ),
    "phishtank": SourceSpec(
        name="phishtank",
        url="http://data.phishtank.com/data/online-valid.json.bz2",
        parser=parse_phishtank_json,
        min_interval_s=6 * 3600,
        raw_suffix=".json.bz2",
    ),
}
