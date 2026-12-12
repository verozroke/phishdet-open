from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.experiments import paper2_revision as rev


def _corpus(n_groups: int = 240, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ms = [f"2025-{m:02d}" for m in (10, 11, 12)] + [f"2026-{m:02d}" for m in range(1, 10)]
    months, groups, y = [], [], []
    for g in range(n_groups):
        start = int(rng.integers(0, 12))
        for j in range(int(rng.integers(1, 4))):
            months.append(ms[min(start + int(rng.integers(0, 2)), 11)])
            groups.append(f"g{g}.example")
            y.append(g % 3 == 0)
    return np.array(months), np.array(groups), np.array(y, dtype=np.int8)


def test_d1_splits_isolate_domains_and_time() -> None:
    months, groups, _ = _corpus()
    splits = rev.d1_splits(months, groups)
    assert len(splits) == 5
    period = set(np.flatnonzero(months <= rev.TRAIN_END))
    seen_a: set[int] = set()
    for s in splits:
        na = s.info["n_test_a"]
        a, b = s.test[:na], s.test[na:]
        assert set(s.train) <= period and set(a) <= period
        assert np.all(months[b] > rev.TRAIN_END)
        assert not set(groups[s.train]) & set(groups[s.test])
        seen_a |= set(a)
    assert seen_a == period


def test_subsample_by_group_takes_whole_groups_deterministically() -> None:
    months, groups, _ = _corpus()
    train = np.arange(len(groups))
    sub = rev.subsample_by_group(train, groups, target=100)
    assert 100 <= len(sub) < 100 + 3 and set(sub) <= set(train)
    kept = set(groups[sub])
    assert all((groups[train] == g).sum() == (groups[sub] == g).sum() for g in kept)
    assert np.array_equal(sub, rev.subsample_by_group(train, groups, target=100))
    assert not np.array_equal(sub, rev.subsample_by_group(train, groups, target=100, seed=7))
    assert len(rev.subsample_by_group(train, groups, target=10**9)) == len(train)


def test_d2_splits_keep_main_test_folds() -> None:
    from src.evaluation.splits import group_kfold_assignment, iter_folds

    months, groups, _ = _corpus()
    fold = group_kfold_assignment(groups, n_splits=5, seed=42)
    for s, (_, tr, te) in zip(rev.d2_splits(groups, target=150), iter_folds(fold), strict=True):
        assert np.array_equal(s.test, te) and set(s.train) <= set(tr) and len(s.train) < len(tr)
        assert not set(groups[s.train]) & set(groups[s.test])


def test_sliding_and_cutoff_splits() -> None:
    months, groups, _ = _corpus()
    sl = rev.sliding_splits(months, groups)
    assert [s.split_id for s in sl] == ["slide8_2026-07", "slide8_2026-08", "slide8_2026-09"]
    s = sl[0]
    assert sorted(set(months[s.train])) == ["2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04",
                                            "2026-05", "2026-06"]
    assert set(months[s.test]) == {"2026-07"} and not set(groups[s.train]) & set(groups[s.test])
    with pytest.raises(ValueError):
        rev.sliding_splits(months, groups, tests=("2025-12",))
    cut = rev.cutoff_splits(months, groups)
    assert [c.info["train_end"] for c in cut] == list(rev.EXTRA_CUTOFFS) and all(c.per_month for c in cut)
    assert max(months[cut[0].train].tolist()) == "2026-03" and min(months[cut[0].test].tolist()) > "2026-03"


def test_subset_splits_drop_rows_from_train_and_test() -> None:
    months, groups, y = _corpus()
    keep = y == 0
    for s in rev.subset_splits(keep, groups, "b4"):
        assert keep[s.train].all() and keep[s.test].all()
        assert not set(groups[s.train]) & set(groups[s.test])


def test_search_configs_fixed_set_with_default_first() -> None:
    cfgs = rev.search_configs()
    assert len(cfgs) == rev.N_CONFIGS == len(set(cfgs)) and cfgs[0] == rev.DEFAULT_NGRAM
    assert cfgs == rev.search_configs()
    assert all(c.C in rev.GRID_C and c.ngram in rev.GRID_NGRAM and c.vocab in rev.GRID_VOCAB for c in cfgs)
    assert len({c.name for c in cfgs}) == rev.N_CONFIGS


def _urls(n: int = 240, seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (np.arange(n) % 2).astype(np.int8)
    words = (["login", "verify", "secure", "account"], ["blog", "news", "docs", "shop"])
    urls = np.array([f"https://{words[t][int(rng.integers(0, 4))]}{int(rng.integers(0, 50))}.example/"
                     f"{words[int(rng.random() < 0.15) ^ t][int(rng.integers(0, 4))]}" for t in y])
    return urls, y, np.arange(n) % 3


def test_tune_ngram_resumable_and_keeps_best_oof(tmp_path: Path) -> None:
    urls, y, inner = _urls()
    cfgs = [rev.DEFAULT_NGRAM, rev.NgramConfig(0.1, (3, 5), 300_000, False), rev.NgramConfig(10.0, (2, 5), 300_000, True)]
    first = rev.tune_ngram(urls, y, inner, cfgs[:1], tmp_path / "s")
    assert set(first["trials"]) == {cfgs[0].name} and first["best"] == cfgs[0].name
    full = rev.tune_ngram(urls, y, inner, cfgs, tmp_path / "s")
    assert full["trials"][cfgs[0].name] == first["trials"][cfgs[0].name] and len(full["trials"]) == 3
    once = rev.tune_ngram(urls, y, inner, cfgs, tmp_path / "t")
    assert once == full
    assert np.array_equal(np.load(tmp_path / "s" / "oof_TFIDF_LR_tuned.npy"),
                          np.load(tmp_path / "t" / "oof_TFIDF_LR_tuned.npy"))
    from sklearn.metrics import log_loss

    oof = np.load(tmp_path / "s" / "oof_TFIDF_LR_tuned.npy")
    assert log_loss(y, np.clip(oof, 1e-15, 1 - 1e-15)) == pytest.approx(min(full["trials"].values()))
    assert json.loads((tmp_path / "s" / "trials.json").read_text()) == full
    assert full["tol"] == rev.LR_TOL_DEFAULT and all(len(v) == 3 for v in full["n_iter"].values())
    with pytest.raises(RuntimeError):
        rev.tune_ngram(urls, y, inner, cfgs, tmp_path / "s", tol=1e-6)
    tight = rev.tune_ngram(urls, y, inner, cfgs[:1], tmp_path / "u", tol=1e-8)
    assert sum(tight["n_iter"][cfgs[0].name]) >= sum(full["n_iter"][cfgs[0].name])


def test_default_config_reproduces_pipeline_of_main_run() -> None:
    from src.models.baselines import tfidf_lr

    urls, y, _ = _urls()
    tr, te = np.arange(0, 180), np.arange(180, 240)
    ref = tfidf_lr(42).fit(urls[tr], y[tr]).predict_proba(urls[te])[:, 1]
    vec = rev._vectorizer(rev.DEFAULT_NGRAM)
    got = rev._lr(rev.DEFAULT_NGRAM.C, 42).fit(vec.fit_transform(urls[tr]), y[tr]).predict_proba(vec.transform(urls[te]))[:, 1]
    assert np.allclose(ref, got, atol=1e-12)


def test_splits_scale_with_object_dtype_groups() -> None:
    import time

    rng = np.random.default_rng(0)
    n = 300_000
    groups = np.array([f"domain-{i}.example" for i in rng.integers(0, 150_000, n)], dtype=object)
    ms = np.array([f"2025-{m:02d}" for m in (10, 11, 12)] + [f"2026-{m:02d}" for m in range(1, 10)])
    months = ms[rng.integers(0, 12, n)]
    t = time.monotonic()
    d1 = rev.d1_splits(months, groups)
    rev.sliding_splits(months, groups)
    rev.subsample_by_group(d1[0].train, groups, target=50_000)
    assert time.monotonic() - t < 60
    assert rev.seen_in(np.array(["a", "b"], dtype=object), np.array(["b", "c"], dtype=object)).tolist() == [False, True]
