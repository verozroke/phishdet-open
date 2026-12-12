from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis import paper2_tld as t
from src.experiments.paper2 import Split


@pytest.mark.parametrize(("url", "tld"), [
    ("https://a.b.example.co.uk/x", "uk"),
    ("http://Login.EXAMPLE.XYZ:8080/p?q=1", "xyz"),
    ("https://example.com./", "com"),
    ("https://localhost/", "localhost"),
    ("not a url", ""),
])
def test_tld_of(url: str, tld: str) -> None:
    assert t.tld_of(url) == tld


def test_phish_only_tld_mask() -> None:
    tlds = np.array(["com", "xyz", "com", "vip", "xyz", "de"])
    y = np.array([1, 1, 0, 1, 0, 0])
    mask, only = t.phish_only_tld_mask(tlds, y)
    assert only == ["vip"]
    assert mask.tolist() == [False, False, False, True, False, False]


def test_reweighted_fpr_matches_reference_mix() -> None:
    ref = np.array(["com"] * 50 + ["ru"] * 50)
    tl = np.array(["com"] * 90 + ["ru"] * 10)
    pred = np.array([0.0] * 90 + [1.0] * 10)
    fpr_w, cov = t.reweighted_fpr(pred, tl, ref)
    assert pred.mean() == pytest.approx(0.1)
    assert fpr_w == pytest.approx(0.5)
    assert cov == 1.0


def test_reweighted_fpr_drops_unknown_tld() -> None:
    ref = np.array(["com", "com"])
    fpr_w, cov = t.reweighted_fpr(np.array([0.0, 1.0]), np.array(["com", "cn"]), ref)
    assert fpr_w == 0.0 and cov == 0.5


def test_reweighted_fpr_empty() -> None:
    fpr_w, cov = t.reweighted_fpr(np.array([]), np.array([]), np.array(["com"]))
    assert np.isnan(fpr_w) and cov == 0.0


def _toy():
    y = np.array([1, 1, 1, 0, 0, 0, 1, 1, 0, 0])
    months = np.array(["2026-05"] * 4 + ["2026-06"] * 3 + ["2026-07"] * 3)
    tlds = np.array(["com", "vip", "com", "com", "ru", "com", "vip", "com", "com", "ru"])
    split = Split("temporal_fixed", "fix", np.arange(4), np.arange(4, 10), per_month=True)
    p = np.array([0.1, 0.6, 0.2, 0.9, 0.8, 0.7])
    return y, months, tlds, split, {"M": p}


def test_removal_rows_drops_only_phishing() -> None:
    y, months, tlds, split, probs = _toy()
    drop, _ = t.phish_only_tld_mask(tlds, y)
    rows = pd.DataFrame(t.removal_rows(split, probs, y=y, months=months, drop=drop, threshold=0.5))
    allrow = rows[rows["test_month"] == "all"].iloc[0]
    assert allrow["n_dropped"] == 1
    assert allrow["d_fpr"] == 0.0
    assert set(rows["test_month"]) == {"all", "2026-06", "2026-07"}


def test_reweight_rows_reference_is_training_benign() -> None:
    y, months, tlds, split, probs = _toy()
    rew = pd.DataFrame(t.reweight_rows(split, probs, y=y, months=months, tlds=tlds, threshold=0.5))
    jul = rew[rew["test_month"] == "2026-07"].iloc[0]
    assert jul["coverage"] == pytest.approx(0.5)
    assert jul["fpr"] == pytest.approx(1.0)
    assert jul["fpr_reweighted"] == pytest.approx(1.0)


def test_summary_and_tables() -> None:
    y, months, tlds, split, probs = _toy()
    drop, only = t.phish_only_tld_mask(tlds, y)
    rows = pd.DataFrame(t.removal_rows(split, probs, y=y, months=months, drop=drop, threshold=0.5))
    s = t.summary_table(rows)
    rew = pd.DataFrame(t.reweight_rows(split, probs, y=y, months=months, tlds=tlds, threshold=0.5))
    md = t.tables_md(s, rew, {"n_tlds": len(only), "n_rows": int(drop.sum()), "share_phish": 0.2}, ["M"])
    assert "E3b" in md and "| M |" in md
