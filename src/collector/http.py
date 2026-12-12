from __future__ import annotations

import email.utils
import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone

import httpx

from src.collector.models import FetchResult

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({500, 502, 503, 504, 509})


class FetchError(RuntimeError):
    pass


def retry_after_seconds(value: str | None, *, now: datetime | None = None) -> float | None:
    if value is None:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return max(0.0, (when - now).total_seconds())


def fetch_conditional(
    client: httpx.Client,
    url: str,
    *,
    etag: str | None = None,
    last_modified: str | None = None,
    max_attempts: int = 4,
    backoff_base_s: float = 2.0,
    max_retry_after_s: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
) -> FetchResult:
    headers: dict[str, str] = {}
    if etag:
        headers["If-None-Match"] = etag
    if last_modified:
        headers["If-Modified-Since"] = last_modified

    last_error: str = "unknown"
    for attempt in range(1, max_attempts + 1):
        delay = backoff_base_s * (2 ** (attempt - 1))
        try:
            response = client.get(url, headers=headers)
        except httpx.TransportError as exc:
            last_error = f"transport:{type(exc).__name__}"
        else:
            if response.status_code == 304:
                return FetchResult(status=304, content=b"", etag=etag, last_modified=last_modified)
            if response.status_code == 200:
                return FetchResult(
                    status=200,
                    content=response.content,
                    etag=response.headers.get("ETag"),
                    last_modified=response.headers.get("Last-Modified"),
                )
            if response.status_code == 429:
                header = response.headers.get("Retry-After")
                wait = retry_after_seconds(header)
                if wait is None or wait > max_retry_after_s:
                    raise FetchError(
                        f"{url}: rate limited (HTTP 429, Retry-After={header!r}, "
                        f"Server={response.headers.get('Server')!r}); no retry until next scheduled poll"
                    )
                delay = wait
            elif response.status_code not in RETRYABLE_STATUS:
                raise FetchError(f"{url}: permanent HTTP {response.status_code}")
            last_error = f"http:{response.status_code}"

        if attempt < max_attempts:
            logger.warning("fetch %s failed (%s), retry %d in %.1fs", url, last_error, attempt, delay)
            sleep(delay)

    raise FetchError(f"{url}: gave up after {max_attempts} attempts ({last_error})")


def build_client(user_agent: str, timeout_s: float = 60.0) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": user_agent},
        timeout=httpx.Timeout(timeout_s),
        follow_redirects=True,
    )
