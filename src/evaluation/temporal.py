from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


@dataclass(frozen=True, slots=True)
class TemporalSplit:

    split_id: str
    train_months: tuple[str, ...]
    test_months: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.train_months or not self.test_months:
            raise ValueError("train and test months must be non-empty")
        if max(self.train_months) >= min(self.test_months):
            raise ValueError(f"{self.split_id}: test months must follow train months")


@dataclass(frozen=True, slots=True)
class SplitIndices:

    train: np.ndarray
    test: np.ndarray
    n_removed_overlap: int


def _check_months(months: Sequence[str]) -> list[str]:
    ms = sorted(set(months))
    bad = [m for m in ms if not _MONTH_RE.match(m)]
    if bad:
        raise ValueError(f"months must be 'YYYY-MM', got {bad[:3]}")
    return ms


def expanding_window_splits(months: Sequence[str], min_train_months: int) -> list[TemporalSplit]:
    ms = _check_months(months)
    if not 1 <= min_train_months < len(ms):
        raise ValueError(f"min_train_months must be in [1, {len(ms) - 1}]")
    return [TemporalSplit(f"exp_{ms[t]}", tuple(ms[:t]), (ms[t],)) for t in range(min_train_months, len(ms))]


def fixed_cutoff_split(months: Sequence[str], train_end: str) -> TemporalSplit:
    ms = _check_months(months)
    train = tuple(m for m in ms if m <= train_end)
    test = tuple(m for m in ms if m > train_end)
    return TemporalSplit(f"fix_{train_end}", train, test)


def split_indices(month: np.ndarray, groups: np.ndarray, split: TemporalSplit, *,
                  group_disjoint: bool = True) -> SplitIndices:
    month = np.asarray(month).astype(str)
    groups = np.asarray(groups).astype(str)
    train = np.flatnonzero(np.isin(month, split.train_months))
    test = np.flatnonzero(np.isin(month, split.test_months))
    removed = 0
    if group_disjoint and len(test):
        seen = np.isin(groups[test], np.unique(groups[train]))
        removed = int(seen.sum())
        test = test[~seen]
    return SplitIndices(train=train, test=test, n_removed_overlap=removed)
