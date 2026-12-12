from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.legacy_normalize import legacy_normalize

LEGACY_CSV = Path.home() / Path("legacy/B_ppr111/python-phishing-research/data/processed/urls_clean.csv")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("HTTPS://Evil.COM/PayPal/Login/?Token=AbC#x", "https://evil.com/paypal/login"),
        ("example.com", "http://example.com/"),
        ("http://a.com/b/", "http://a.com/b"),
        ("ftp://a.com/x", "http://ftp://a.com/x"),
        ("", None),
    ],
)
def test_known(raw: str, expected: str | None) -> None:
    assert legacy_normalize(raw) == expected


@pytest.mark.skipif(not LEGACY_CSV.exists(), reason="legacy_v1 недоступен")
def test_idempotent_on_legacy_corpus() -> None:
    urls = pd.read_csv(LEGACY_CSV, usecols=["url"], dtype=str, keep_default_na=False, nrows=200_000)["url"]
    changed = sum(legacy_normalize(u) != u for u in urls)
    assert changed / len(urls) < 0.001
