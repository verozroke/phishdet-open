from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.temporal import TemporalSplit, expanding_window_splits, fixed_cutoff_split, split_indices

MONTHS = [f"2025-{m:02d}" for m in (10, 11, 12)] + [f"2026-{m:02d}" for m in range(1, 10)]


def test_expanding_window() -> None:
    splits = expanding_window_splits(MONTHS * 3, min_train_months=6)
    assert [s.split_id for s in splits] == [f"exp_2026-{m:02d}" for m in range(4, 10)]
    for s in splits:
        assert max(s.train_months) < s.test_months[0]
        assert len(s.train_months) == MONTHS.index(s.test_months[0])


def test_fixed_cutoff() -> None:
    s = fixed_cutoff_split(MONTHS, "2026-05")
    assert s.train_months[-1] == "2026-05" and s.test_months == ("2026-06", "2026-07", "2026-08", "2026-09")


def test_validation() -> None:
    with pytest.raises(ValueError):
        expanding_window_splits(MONTHS, min_train_months=12)
    with pytest.raises(ValueError):
        expanding_window_splits(["2026-13"], 1)
    with pytest.raises(ValueError):
        TemporalSplit("bad", ("2026-05",), ("2026-05",))


def test_group_disjoint_removes_seen_domains() -> None:
    month = np.array(["2026-01", "2026-01", "2026-02", "2026-02", "2026-02"])
    groups = np.array(["a.com", "b.com", "a.com", "c.com", "c.com"])
    s = TemporalSplit("t", ("2026-01",), ("2026-02",))
    idx = split_indices(month, groups, s)
    assert idx.train.tolist() == [0, 1] and idx.test.tolist() == [3, 4] and idx.n_removed_overlap == 1
    raw = split_indices(month, groups, s, group_disjoint=False)
    assert raw.test.tolist() == [2, 3, 4] and raw.n_removed_overlap == 0
