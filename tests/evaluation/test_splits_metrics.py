from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import METRICS, binarize, compute_metrics
from src.evaluation.splits import (
    assert_group_disjoint,
    fold_fingerprint,
    group_kfold_assignment,
    iter_folds,
    save_folds,
)


def _groups(n: int = 2000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sizes = rng.zipf(2.0, size=n).clip(max=50)
    return np.repeat([f"d{i}.com" for i in range(n)], sizes)


class TestGroupKFold:
    def test_groups_never_span_folds(self) -> None:
        g = _groups()
        fold = group_kfold_assignment(g, 5)
        assert_group_disjoint(g, fold)
        assert set(np.unique(fold)) == set(range(5))

    def test_invariant_to_row_order(self) -> None:
        g = _groups()
        perm = np.random.default_rng(1).permutation(len(g))
        a = group_kfold_assignment(g, 5)
        b = group_kfold_assignment(g[perm], 5)
        assert np.array_equal(a[perm], b)

    def test_balanced_like_sklearn_greedy(self) -> None:
        sizes = np.bincount(group_kfold_assignment(_groups(), 5))
        assert sizes.max() - sizes.min() <= 50

    def test_fixed_output_is_machine_independent(self) -> None:
        g = np.array(["a", "a", "a", "b", "b", "c", "d", "e", "f", "g"])
        assert group_kfold_assignment(g, 3).tolist() == [0, 0, 0, 1, 1, 2, 2, 0, 1, 2]

    def test_seed_changes_tie_breaking_only(self) -> None:
        g = np.concatenate([_groups(), np.repeat("giant.com", 500)])
        a, b = group_kfold_assignment(g, 5, seed=1), group_kfold_assignment(g, 5, seed=2)
        assert not np.array_equal(a, b)
        assert a[g == "giant.com"][0] == b[g == "giant.com"][0] == 0

    def test_too_few_groups(self) -> None:
        with pytest.raises(ValueError):
            group_kfold_assignment(np.array(["a", "a", "b"]), 5)

    def test_disjoint_check_detects_leak(self) -> None:
        with pytest.raises(AssertionError):
            assert_group_disjoint(np.array(["a", "a", "b"]), np.array([0, 1, 1]))

    def test_iter_folds_partition(self) -> None:
        fold = group_kfold_assignment(_groups(300), 5)
        seen = np.zeros(len(fold), int)
        for _, tr, te in iter_folds(fold):
            assert not set(tr) & set(te)
            seen[te] += 1
        assert (seen == 1).all()

    def test_save_and_fingerprint(self, tmp_path: Path) -> None:
        g = _groups(300)
        fold = group_kfold_assignment(g, 5)
        fp = save_folds(tmp_path / "f.parquet", fold, g)
        back = pd.read_parquet(tmp_path / "f.parquet")
        assert fp == fold_fingerprint(back["fold"].to_numpy())
        assert len(fp) == 64


class TestMetrics:
    def test_known_confusion(self) -> None:
        y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
        p = np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.1, 0.1, 0.1])
        m = compute_metrics(y, p)
        assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 4)
        assert m["precision"] == pytest.approx(2 / 3)
        assert m["recall"] == pytest.approx(2 / 3)
        assert m["fpr"] == pytest.approx(1 / 5)
        assert set(METRICS) <= set(m)

    def test_threshold_rules_at_boundary(self) -> None:
        p = np.array([0.5, 0.49, 0.51])
        assert binarize(p, rule="ge").tolist() == [1, 0, 1]
        assert binarize(p, rule="gt").tolist() == [0, 0, 1]

    def test_single_class_auc_nan_and_fpr_zero(self) -> None:
        m = compute_metrics(np.array([1, 1]), np.array([0.9, 0.2]))
        assert np.isnan(m["roc_auc"]) and m["fpr"] == 0.0
