from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from src.evaluation.stats import (corrected_resampled_ttest, holm, min_wilcoxon_p, paired_group_bootstrap,
                                  pairwise_tests, wilcoxon_p)


class TestCorrectedTTest:
    def test_matches_formula(self) -> None:
        d = np.array([0.01, 0.02, 0.015, 0.03, 0.005])
        res = corrected_resampled_ttest(d, n_train=800, n_test=200)
        var = d.var(ddof=1)
        t = d.mean() / math.sqrt((1 / 5 + 200 / 800) * var)
        assert res.t == pytest.approx(t)
        assert res.p == pytest.approx(2 * sps.t.sf(abs(t), df=4))
        assert res.df == 4

    def test_correction_is_more_conservative_than_plain_ttest(self) -> None:
        d = np.array([0.01, 0.02, 0.015, 0.03, 0.005, 0.012, 0.018, 0.02, 0.01, 0.025])
        plain = sps.ttest_1samp(d, 0.0).pvalue
        assert corrected_resampled_ttest(d, 800, 200).p > plain

    def test_zero_variance(self) -> None:
        assert corrected_resampled_ttest([0.0, 0.0, 0.0], 10, 5).p == 1.0
        res = corrected_resampled_ttest([0.1, 0.1, 0.1], 10, 5)
        assert res.p == 0.0 and math.isinf(res.t)

    def test_validation(self) -> None:
        with pytest.raises(ValueError):
            corrected_resampled_ttest([0.1], 10, 5)
        with pytest.raises(ValueError):
            corrected_resampled_ttest([0.1, 0.2], 0, 5)


class TestWilcoxonHolm:
    def test_min_p_for_five_pairs(self) -> None:
        assert min_wilcoxon_p(5) == pytest.approx(0.0625)
        assert wilcoxon_p([0.1, 0.2, 0.3, 0.4, 0.5]) == pytest.approx(0.0625)

    def test_all_zero_and_empty(self) -> None:
        assert wilcoxon_p([0, 0, 0]) == 1.0
        assert math.isnan(wilcoxon_p([]))

    def test_holm_known_example(self) -> None:
        adj = holm([0.01, 0.04, 0.03, 0.005])
        np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02])

    def test_holm_nan_and_cap(self) -> None:
        adj = holm([0.5, np.nan, 0.6])
        assert math.isnan(adj[1])
        assert adj[0] == pytest.approx(1.0) and adj[2] == pytest.approx(1.0)


def _per_split(n: int = 10, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        base = 0.80 + rng.normal(0, 0.01)
        for model, shift in (("A", 0.03), ("B", 0.0), ("C", 0.001)):
            rows.append({"model": model, "split_id": f"s{k}", "f1": base + shift + rng.normal(0, 0.002),
                         "fpr": 0.02 - shift / 10, "n_train": 800, "n_test": 200})
    return pd.DataFrame(rows)


class TestPairwise:
    def test_reference_family_and_order(self) -> None:
        st = pairwise_tests(_per_split(), "f1", reference="A", models=["A", "C", "B"])
        assert list(st["model_b"]) == ["C", "B"]
        assert (st["wins_a"] == 10).all()
        assert (st["p_nb_holm"] >= st["p_nb"]).all()
        assert st["p_nb_holm"].max() < 0.05

    def test_lower_is_better_wins(self) -> None:
        st = pairwise_tests(_per_split(), "fpr", reference="A", models=["A", "B"])
        assert int(st["wins_a"].iloc[0]) == 10

    def test_all_pairs_and_no_ttest(self) -> None:
        st = pairwise_tests(_per_split(), "f1", corrected_ttest=False)
        assert len(st) == 3 and st["p_nb"].isna().all()

    def test_unknown_reference(self) -> None:
        with pytest.raises(ValueError):
            pairwise_tests(_per_split(), "f1", reference="Z")


class TestBootstrap:
    def _data(self, n_groups: int = 200, seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        groups = np.repeat(np.arange(n_groups), 3).astype(str)
        y = np.repeat(rng.integers(0, 2, n_groups), 3)
        good = np.clip(y * 0.8 + rng.normal(0.1, 0.1, len(y)), 0, 1)
        return y, good, groups

    def test_identical_models(self) -> None:
        y, p, g = self._data()
        res = paired_group_bootstrap(y, p, p, g, n_boot=200)
        for r in res.values():
            assert r.diff == 0.0 and r.p == 1.0

    def test_better_model_detected_and_deterministic(self) -> None:
        y, good, g = self._data()
        bad = np.full(len(y), 0.4)
        r1 = paired_group_bootstrap(y, good, bad, g, metrics=("recall", "f1"), n_boot=300, seed=42)
        r2 = paired_group_bootstrap(y, good, bad, g, metrics=("recall", "f1"), n_boot=300, seed=42)
        assert r1["recall"].diff > 0.5 and r1["recall"].p < 0.01
        assert r1["recall"].ci_low > 0
        assert r1 == r2

    def test_unsupported_metric(self) -> None:
        y, p, g = self._data(20)
        with pytest.raises(ValueError):
            paired_group_bootstrap(y, p, p, g, metrics=("roc_auc",), n_boot=10)
