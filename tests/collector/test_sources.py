from __future__ import annotations

import bz2
import json

import pytest

from src.collector.models import iso_to_epoch
from src.collector.sources import SOURCES, is_http_url, parse_openphish_text, parse_phishtank_json


class TestIsHttpUrl:
    @pytest.mark.parametrize(
        "url",
        ["http://a.com", "https://x.y.z/path?q=1#f", "HTTPS://Example.COM/Login"],
    )
    def test_accepts_http_urls(self, url: str) -> None:
        assert is_http_url(url)

    @pytest.mark.parametrize("url", ["", "ftp://a.com", "example.com/path", "http://", "javascript:alert(1)"])
    def test_rejects_non_http(self, url: str) -> None:
        assert not is_http_url(url)


class TestParseOpenPhish:
    def test_basic_lines_and_whitespace(self) -> None:
        content = b"https://a.example/login\n\n  http://b.example/x?y=1  \r\n"
        recs = parse_openphish_text(content)
        assert [r.url for r in recs] == ["https://a.example/login", "http://b.example/x?y=1"]
        assert all(r.source == "openphish" and r.source_ts is None for r in recs)

    def test_preserves_case_query_fragment(self) -> None:
        url = "https://Evil.example/PayPal/Signin?Token=AbC#Frag"
        assert parse_openphish_text(url.encode())[0].url == url

    def test_deduplicates_within_snapshot_keeping_order(self) -> None:
        content = b"http://b.example\nhttp://a.example\nhttp://b.example\n"
        assert [r.url for r in parse_openphish_text(content)] == ["http://b.example", "http://a.example"]

    def test_drops_invalid_lines(self) -> None:
        content = b"not a url\nhttp://ok.example\nftp://x.example\n"
        assert [r.url for r in parse_openphish_text(content)] == ["http://ok.example"]

    def test_invalid_utf8_does_not_crash(self) -> None:
        recs = parse_openphish_text(b"http://ok.example/\xff\xfe\n")
        assert len(recs) == 1


def _phishtank_payload() -> list[dict[str, object]]:
    return [
        {
            "phish_id": 123,
            "url": "https://login.bank.example/verify",
            "submission_time": "2026-09-20T10:15:00+00:00",
            "verified": "yes",
            "verification_time": "2026-09-20T11:00:00+00:00",
            "online": "yes",
            "target": "Example Bank",
        },
        {"phish_id": 124, "url": "not-a-url", "submission_time": "2026-09-20T10:15:00+00:00"},
        {"phish_id": 125, "url": "https://login.bank.example/verify", "submission_time": None},
        {"phish_id": 126, "url": "http://other.example/", "submission_time": "bad", "target": "Other"},
        "garbage",
    ]


class TestParsePhishTank:
    def test_plain_json(self) -> None:
        recs = parse_phishtank_json(json.dumps(_phishtank_payload()).encode())
        assert [r.url for r in recs] == ["https://login.bank.example/verify", "http://other.example/"]
        first = recs[0]
        assert first.source == "phishtank"
        assert first.source_id == "123"
        assert first.target == "Example Bank"
        assert first.source_ts == iso_to_epoch("2026-09-20T10:15:00Z")
        assert first.extra["verification_time"] == "2026-09-20T11:00:00+00:00"
        assert first.fresh_ts == iso_to_epoch("2026-09-20T11:00:00Z")
        assert recs[1].fresh_ts is None

    def test_bz2_is_detected(self) -> None:
        raw = bz2.compress(json.dumps(_phishtank_payload()).encode())
        assert len(parse_phishtank_json(raw)) == 2

    def test_unparsable_submission_time_gives_none(self) -> None:
        recs = parse_phishtank_json(json.dumps(_phishtank_payload()).encode())
        assert recs[1].source_ts is None

    def test_non_list_payload_raises(self) -> None:
        with pytest.raises(ValueError):
            parse_phishtank_json(b'{"url": "http://a.example"}')


class TestIsoToEpoch:
    def test_z_suffix_and_offset_equal(self) -> None:
        assert iso_to_epoch("2026-01-01T00:00:00Z") == iso_to_epoch("2026-01-01T05:00:00+05:00")

    def test_naive_is_utc(self) -> None:
        assert iso_to_epoch("1970-01-01T00:01:00") == 60

    @pytest.mark.parametrize("value", [None, "", "yesterday"])
    def test_invalid(self, value: str | None) -> None:
        assert iso_to_epoch(value) is None


def test_registry_has_no_urlhaus() -> None:
    assert "urlhaus" not in SOURCES
    assert set(SOURCES) == {"openphish", "phishtank"}
