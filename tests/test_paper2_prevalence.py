from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.analysis.paper2_prevalence import main, precision_at_prevalence, summarize


def test_formula_matches_confusion_counts() -> None:
    tp, fn, fp, tn = 80, 20, 10, 890
    p = precision_at_prevalence(tp / (tp + fn), fp / (fp + tn), (tp + fn) / 1000)
    assert p == pytest.approx(tp / (tp + fp))


def test_lower_prevalence_lowers_precision() -> None:
    vals = [precision_at_prevalence(0.77, 0.01, pi) for pi in (1 / 3, 0.1, 0.01, 0.001)]
    assert all(a > b for a, b in zip(vals, vals[1:]))
    assert vals[2] == pytest.approx(0.77 * 0.01 / (0.77 * 0.01 + 0.01 * 0.99))


def test_vectorised_and_degenerate() -> None:
    out = precision_at_prevalence(np.array([0.5, 0.0]), np.array([0.0, 0.0]), 0.01)
    assert out[0] == pytest.approx(1.0)
    assert math.isnan(out[1])


@pytest.mark.parametrize("pi", [0.0, 1.0, -0.1])
def test_invalid_prevalence(pi: float) -> None:
    with pytest.raises(ValueError):
        precision_at_prevalence(0.5, 0.01, pi)


def test_invalid_rates() -> None:
    with pytest.raises(ValueError):
        precision_at_prevalence(1.2, 0.01, 0.1)


def _per_split() -> pd.DataFrame:
    rows = []
    for split, (tpr, fpr) in enumerate([(0.70, 0.010), (0.80, 0.012)]):
        for model in ("Voting*", "Stacking*", "Other"):
            rows.append({"protocol": "gkf", "subset": "all", "test_month": "all", "split_id": f"r0_f{split}",
                         "model": model, "alpha": 0.01, "recall": tpr, "fpr": fpr})
    rows.append({"protocol": "temporal_fixed", "subset": "all", "test_month": "all", "split_id": "fixed",
                 "model": "Voting*", "alpha": 0.01, "recall": 0.1, "fpr": 0.5})
    return pd.DataFrame(rows)


def test_summarize_filters_and_averages() -> None:
    s = summarize(_per_split(), prevalences=(0.01,), models=("Voting*", "Stacking*"))
    assert set(s.model.astype(str)) == {"Voting*", "Stacking*"}
    r = s[s.model == "Voting*"].iloc[0]
    expect = np.mean([precision_at_prevalence(0.70, 0.010, 0.01), precision_at_prevalence(0.80, 0.012, 0.01)])
    assert r.precision_mean == pytest.approx(expect)
    assert r.n_splits == 2
    assert r.precision_min <= r.precision_mean <= r.precision_max


def test_main_writes_outputs(tmp_path) -> None:
    e6 = tmp_path / "e6"
    e6.mkdir()
    _per_split().to_csv(e6 / "per_split.csv", index=False)
    assert main(["--e6", str(e6), "--out", str(tmp_path / "out")]) == 0
    s = pd.read_csv(tmp_path / "out" / "summary.csv")
    assert {"precision_mean", "prevalence", "alpha"} <= set(s.columns)
    assert (tmp_path / "out" / "meta.json").exists() and (tmp_path / "out" / "tables.md").exists()
