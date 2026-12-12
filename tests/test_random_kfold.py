from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.splits import group_overlap_share, random_kfold_assignment


def test_random_kfold_stratified_and_deterministic() -> None:
    keys = np.array([f"https://d{i % 7}.com/{i}" for i in range(100)])
    y = np.array([1] * 30 + [0] * 70)
    f1 = random_kfold_assignment(keys, y, n_splits=5, seed=42)
    assert np.array_equal(f1, random_kfold_assignment(keys, y, n_splits=5, seed=42))
    assert not np.array_equal(f1, random_kfold_assignment(keys, y, n_splits=5, seed=43))
    for k in range(5):
        assert (y[f1 == k] == 1).sum() == 6 and (y[f1 == k] == 0).sum() == 14


def test_random_kfold_order_independent() -> None:
    keys = np.array([f"u{i}" for i in range(40)])
    y = np.array([0, 1] * 20)
    perm = np.random.default_rng(0).permutation(40)
    a = random_kfold_assignment(keys, y, n_splits=4)
    b = random_kfold_assignment(keys[perm], y[perm], n_splits=4)
    assert np.array_equal(a[perm], b)


def test_random_kfold_errors() -> None:
    with pytest.raises(ValueError):
        random_kfold_assignment(np.array(["a", "b"]), np.array([1]), n_splits=2)
    with pytest.raises(ValueError):
        random_kfold_assignment(np.array(["a", "b", "c"]), np.array([1, 0, 0]), n_splits=2)


def test_group_overlap_share() -> None:
    g = np.array(["a", "a", "b", "c"])
    assert group_overlap_share(g, np.array([0, 2]), np.array([1, 3])) == 0.5
    assert np.isnan(group_overlap_share(g, np.array([0]), np.array([], dtype=int)))


def test_random_vs_gkf_and_default_protocols() -> None:
    from src.experiments.paper2 import DEFAULTS, OPT_IN_PROTOCOLS, PROTOCOLS, random_vs_gkf

    r = pd.DataFrame({"model": ["A", "A"], "f1": [0.9, 0.8], "recall": [0.9, 0.9]})
    g = pd.DataFrame({"model": ["A"], "f1": [0.7], "recall": [0.8]})
    out = random_vs_gkf(r, g, ["A", "B"], metrics=("f1", "recall"))
    assert out["model"].tolist() == ["A"]
    assert out["d_f1"].iloc[0] == pytest.approx(0.15) and out["d_recall"].iloc[0] == pytest.approx(0.1)
    default = [p for p in PROTOCOLS if p in DEFAULTS["protocols"] and p not in OPT_IN_PROTOCOLS]
    assert "random_kfold" not in default and "random_kfold" in DEFAULTS["protocols"]


def test_random_kfold_memory_independent_of_key_length() -> None:
    import tracemalloc

    keys = [f"https://d{i}.com/" + "a" * 10_000 for i in range(2_000)]
    y = np.array([0, 1] * 1_000)
    tracemalloc.start()
    fold = random_kfold_assignment(keys, y, n_splits=5)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(fold) == 2_000
    assert peak < 5_000_000, peak


def test_random_kfold_accepts_list_series_and_array() -> None:
    keys = [f"u{i}" for i in range(20)]
    y = np.array([0, 1] * 10)
    a = random_kfold_assignment(keys, y, n_splits=2)
    assert np.array_equal(a, random_kfold_assignment(pd.Series(keys), pd.Series(y), n_splits=2))
    assert np.array_equal(a, random_kfold_assignment(np.array(keys, dtype=object), y, n_splits=2))


def test_group_overlap_share_large_is_fast() -> None:
    import time

    rng = np.random.default_rng(0)
    g = np.array([f"d{i}.example.com" for i in rng.integers(0, 200_000, 400_000)], dtype=object)
    idx = np.arange(len(g))
    t = time.monotonic()
    share = group_overlap_share(g, idx[:320_000], idx[320_000:])
    assert time.monotonic() - t < 10
    assert 0.0 < share < 1.0
