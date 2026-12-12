from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.sensitivity import (ALWAYS_EXCLUDED, PlatformLists, describe, exclude_rows, load_platform_lists,
                                        platform_coverage, platform_keys, select_excluded, subset_masks)

ROOT = Path(__file__).resolve().parents[2]
LISTS = PlatformLists(listed=frozenset({"pages.dev", "github.io", "vercel.app", "weebly.com", "zeabur.app"}),
                      extra_icann=frozenset({"weebly.com"}))


def test_load_platform_lists_from_repo_config() -> None:
    lists = load_platform_lists(ROOT / "configs/corpus_v2.yaml")
    assert {"pages.dev", "github.io", "weebly.com", "godaddysites.com"} <= lists.listed
    assert lists.extra_icann == {"weebly.com", "godaddysites.com"}
    assert set(ALWAYS_EXCLUDED) <= lists.listed


def test_platform_keys() -> None:
    urls = ["https://a.pages.dev/login", "https://x.github.io/", "https://shop.weebly.com/p",
            "https://www.weebly.com/", "https://example.com/a", "https://user.dynv6.net/", "http://b.vercel.app"]
    keys = platform_keys(urls, LISTS)
    assert list(keys) == ["pages.dev", "github.io", "weebly.com", None, None, None, "vercel.app"]


def _toy() -> tuple[np.ndarray, np.ndarray]:
    keys = (["pages.dev"] * 40 + ["github.io"] * 40 + ["vercel.app"] * 10 + ["zeabur.app"] * 10
            + ["github.io"] * 60 + ["vercel.app"] * 30 + ["zeabur.app"] * 2 + [None] * 100)
    y = np.array([1] * 100 + [0] * 192)
    return np.array(keys, dtype=object), y


def test_coverage_and_selection() -> None:
    keys, y = _toy()
    cov = platform_coverage(keys, y, LISTS.listed)
    assert cov.loc["pages.dev", "coverage"] == 0.0
    assert cov.loc["github.io", "coverage"] == pytest.approx((60 / 92) / 0.4)
    assert cov.loc["zeabur.app", "coverage"] == pytest.approx((2 / 92) / 0.1)
    assert "weebly.com" not in cov.index
    excl = select_excluded(cov)
    assert excl == sorted({"pages.dev", "zeabur.app", "trycloudflare.com", "ipfs.dweb.link"})
    assert select_excluded(cov, always=(), threshold=0.0) == []
    assert "github.io" in select_excluded(cov, always=(), threshold=2.0)


def test_platform_without_phishing_not_selected() -> None:
    keys = np.array(["github.io", "vercel.app", "vercel.app"], dtype=object)
    cov = platform_coverage(keys, np.array([1, 0, 0]), LISTS.listed)
    assert np.isnan(cov.loc["vercel.app", "coverage"])
    assert "vercel.app" not in select_excluded(cov, always=())


def test_masks_and_describe() -> None:
    keys, y = _toy()
    excl = ["pages.dev", "zeabur.app"]
    mask = exclude_rows(keys, excl)
    assert mask.sum() == 52
    sub = subset_masks(mask[:120])
    assert len(sub["no_deficit"]) + len(sub["deficit_only"]) == 120
    assert set(sub["deficit_only"]) == set(np.flatnonzero(mask[:120]))
    info = describe(platform_coverage(keys, y, LISTS.listed), excl, mask, y, threshold=0.5, always=ALWAYS_EXCLUDED)
    assert info["excluded_rows"] == {"phishing": 50, "benign": 2, "phishing_share": 0.5,
                                     "benign_share": round(2 / 192, 4)}
    assert info["coverage"]["pages.dev"]["coverage"] == 0.0 and info["excluded_platforms"] == excl
    assert pd.Series(info["rule"]["always"]).tolist() == list(ALWAYS_EXCLUDED)
