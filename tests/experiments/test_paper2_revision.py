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


def _tiny(tmp_path: Path) -> tuple[rev.Data, rev.Split, dict[str, int], Path]:
    urls, y, _ = _urls()
    groups = np.array([f"g{i // 2}.example" for i in range(len(y))])
    d = rev.Data(df=None, y=y, groups=groups, months=np.array(["2026-01"] * len(y)), urls=urls, Xa=np.zeros((len(y), 1)))  # type: ignore[arg-type]
    split = rev.Split("gkf", "r0_f0", np.arange(0, 180), np.arange(180, 240))
    return d, split, {"stacking_inner_splits": 3, "seed": 42}, tmp_path / "probs" / "r0_f0"


def test_parse_config_inverts_name_and_cgrid_keeps_vectorizer() -> None:
    for c in rev.search_configs():
        assert rev.parse_config(c.name) == c
    with pytest.raises(ValueError):
        rev.parse_config("C10_n3-6_v1000000_other")
    best = rev.NgramConfig(10.0, (3, 6), 1_000_000, True)
    grid = rev.cgrid_configs(best)
    assert grid[0] == best and [c.C for c in grid] == [10.0, 30.0, 100.0, 300.0]
    assert {c.vec_key for c in grid} == {best.vec_key}
    assert rev.cgrid_configs(best, [10, 30]) == grid[:2]


def test_select_config_prefers_lower_loss_then_smaller_c() -> None:
    a, b, c = (rev.NgramConfig(x, (3, 5), 300_000, False) for x in (10.0, 30.0, 100.0))
    assert rev.select_config([a, b, c], {a.name: 0.2, b.name: 0.1, c.name: 0.15}) == b
    assert rev.select_config([c, b, a], {a.name: 0.1, b.name: 0.1, c.name: 0.1}) == a


def test_run_tasks_resumable_and_assemble_matches_direct_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d, split, cfg, sdir = _tiny(tmp_path)
    c = rev.NgramConfig(30.0, (3, 5), 300_000, False)
    tasks = rev.split_tasks(split, d, cfg, sdir, [c])
    assert [t.part for t in tasks] == ["oof0", "oof1", "oof2", "test"]
    rev.run_tasks(tasks[:2], d, seed=42, tol=1e-6, max_iter=500, jobs=1)
    assert rev.assemble(split, d, cfg, sdir, c) is None
    calls: list[str] = []
    real = rev._fit_task

    def spy(*args: object) -> tuple[str, int, float]:
        calls.append(str(args[-1]))
        return real(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(rev, "_fit_task", spy)
    rev.run_tasks(tasks, d, seed=42, tol=1e-6, max_iter=500, jobs=1)
    assert sorted(calls) == sorted(t.label for t in tasks[2:])
    calls.clear()
    rev.run_tasks(tasks, d, seed=42, tol=1e-6, max_iter=500, jobs=1)
    assert calls == []
    got = rev.assemble(split, d, cfg, sdir, c)
    assert got is not None
    oof, test, iters = got
    assert len(oof) == 180 and len(test) == 60 and len(iters) == 4 and not np.isnan(oof).any()
    vec = rev._vectorizer(c)
    ref = rev._lr(c.C, 42, 1e-6, 500).fit(vec.fit_transform(d.urls[split.train]), d.y[split.train])
    assert np.array_equal(test, ref.predict_proba(vec.transform(d.urls[split.test]))[:, 1])
    inner = rev.group_kfold_assignment(d.groups[split.train], n_splits=3, seed=42)
    tr, va = np.flatnonzero(inner != 0), np.flatnonzero(inner == 0)
    vec = rev._vectorizer(c)
    ref = rev._lr(c.C, 42, 1e-6, 500).fit(vec.fit_transform(d.urls[split.train][tr]), d.y[split.train][tr])
    assert np.array_equal(oof[va], ref.predict_proba(vec.transform(d.urls[split.train][va]))[:, 1])
    assert len(set(d.groups[split.train][tr]) & set(d.groups[split.train][va])) == 0
    with pytest.raises(RuntimeError):
        rev.run_tasks(tasks, d, seed=42, tol=1e-4, max_iter=500, jobs=1)


def test_check_test_idx_detects_other_split(tmp_path: Path) -> None:
    d, split, _, sdir = _tiny(tmp_path)
    ref = tmp_path / "ref"
    ref.mkdir()
    sdir.mkdir(parents=True)
    np.save(ref / "test_idx.npy", split.test)
    rev._check_test_idx(split, sdir, ref)
    assert np.array_equal(np.load(sdir / "test_idx.npy"), split.test)
    np.save(ref / "test_idx.npy", split.test[::-1])
    with pytest.raises(RuntimeError):
        rev._check_test_idx(split, sdir, ref)


def test_star_ensembles_voting_is_mean_and_scores_cover_train() -> None:
    rng = np.random.default_rng(0)
    y = (np.arange(90) % 2).astype(np.int8)
    oof = {"a": np.clip(y * 0.6 + rng.random(90) * 0.4, 0, 1), "b": np.clip(y * 0.5 + rng.random(90) * 0.5, 0, 1)}
    test = {"a": rng.random(30), "b": rng.random(30)}
    train = rev.star_ensembles(test, oof, y, np.arange(90) % 3, [("_x", "a", "b")], 42)
    assert np.allclose(test["Voting*_x"], (test["a"] + test["b"]) / 2)
    assert set(train) == {"a", "b", "Voting*_x", "Stacking*_x"} and len(test["Stacking*_x"]) == 30
    assert not np.isnan(train["Stacking*_x"]).any()


def _rule_frames(sel_c: float, delta: float, diff: float, folds: int, p: float):  # type: ignore[no-untyped-def]
    import pandas as pd

    curve = pd.DataFrame([{"split_id": f"s{i}", "C": c, "selected": c == sel_c, "n_iter_max": 500}
                          for i in range(2) for c in (10.0, 30.0, 100.0, 300.0)])
    summ = pd.DataFrame([{"protocol": pr, "kind": k, "model": m, "f1": 0.9 + (delta if m == "TFIDF_LR_tuned" else 0),
                          "recall": 0.8 + (delta if m == "TFIDF_LR_tuned" else 0)}
                         for pr in ("gkf", "temporal_fixed") for k in ("t05", "t1pct")
                         for m in ("TFIDF_LR_c10", "TFIDF_LR_tuned")])
    stats = pd.DataFrame([{"model_a": "Stacking*_ngt", "model_b": "TFIDF_LR_tuned", "kind": "t1pct",
                           "metric": "recall", "diff": diff, "folds_a_better": folds, "n_folds": 5, "p_nb": p}])
    return curve, summ, stats


def test_rule_check_applies_preregistered_definitions() -> None:
    ok = rev.rule_check(*_rule_frames(100.0, 0.0015, 0.006, 5, 0.01), max_c=300.0, max_iter=20_000)
    assert ok["grid_bounded_everywhere"] and ok["plateau"] and not ok["hit_max_iter"]
    assert ok["stacking_vs_ngram_recall_t1pct"]["advantage_kept"]
    assert ok["selected_C"] == {"s0": 100.0, "s1": 100.0}
    bad = rev.rule_check(*_rule_frames(300.0, 0.0025, 0.006, 4, 0.01), max_c=300.0, max_iter=500)
    assert not bad["grid_bounded_everywhere"] and not bad["plateau"] and bad["hit_max_iter"]
    assert not bad["stacking_vs_ngram_recall_t1pct"]["advantage_kept"]
    assert not rev.rule_check(*_rule_frames(100.0, 0.0, -0.001, 0, 0.5), max_c=300.0, max_iter=20_000)[
        "stacking_vs_ngram_recall_t1pct"]["advantage_kept"]
