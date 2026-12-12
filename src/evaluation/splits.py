from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd


def group_kfold_assignment(groups: pd.Series | np.ndarray, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    groups = np.asarray(groups).astype(str)
    unique, inverse = np.unique(groups, return_inverse=True)
    if len(unique) < n_splits:
        raise ValueError(f"n_splits={n_splits} > number of groups={len(unique)}")
    sizes = np.bincount(inverse)
    prefix = f"{seed}|".encode()
    tiebreak = np.array([hashlib.sha256(prefix + g.encode("utf-8")).hexdigest() for g in unique])
    order = np.lexsort((tiebreak, -sizes))
    load = np.zeros(n_splits, dtype=np.int64)
    group_fold = np.empty(len(unique), dtype=np.int8)
    for g in order:
        k = int(np.argmin(load))
        load[k] += sizes[g]
        group_fold[g] = k
    return group_fold[inverse]


def random_kfold_assignment(keys: pd.Series | np.ndarray, labels: pd.Series | np.ndarray, n_splits: int = 5,
                            seed: int = 42) -> np.ndarray:
    key_list = [str(k) for k in (keys.tolist() if hasattr(keys, "tolist") else keys)]
    labels = np.asarray(labels)
    if len(key_list) != len(labels):
        raise ValueError("keys and labels must have the same length")
    prefix = f"{seed}|".encode()
    h = np.array([hashlib.sha256(prefix + k.encode("utf-8")).digest() for k in key_list], dtype="S32")
    fold = np.empty(len(key_list), dtype=np.int8)
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        if len(idx) < n_splits:
            raise ValueError(f"class {cls!r}: {len(idx)} rows < n_splits={n_splits}")
        ordered = idx[np.argsort(h[idx], kind="stable")]
        fold[ordered] = np.arange(len(ordered)) % n_splits
    return fold


def group_overlap_share(groups: np.ndarray, train: np.ndarray, test: np.ndarray) -> float:
    if len(test) == 0:
        return float("nan")
    seen = pd.Index(pd.unique(pd.Series(np.asarray(groups, dtype=object)[train])))
    return float(seen.get_indexer(pd.Series(np.asarray(groups, dtype=object)[test])).__ge__(0).mean())


def iter_folds(fold: np.ndarray) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    for k in sorted(np.unique(fold)):
        yield int(k), np.flatnonzero(fold != k), np.flatnonzero(fold == k)


def assert_group_disjoint(groups: np.ndarray, fold: np.ndarray) -> None:
    per_group = pd.Series(fold).groupby(pd.Series(np.asarray(groups))).nunique()
    leaked = per_group[per_group > 1]
    if len(leaked):
        raise AssertionError(f"{len(leaked)} groups span several folds, e.g. {list(leaked.index[:3])}")


def fold_fingerprint(fold: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(fold, dtype=np.int8).tobytes()).hexdigest()


def save_folds(path: Path, fold: np.ndarray, groups: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"fold": fold, "group": groups}).to_parquet(path, index=False)
    return fold_fingerprint(fold)
