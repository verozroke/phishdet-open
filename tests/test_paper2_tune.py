from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

optuna = pytest.importorskip("optuna")
pytest.importorskip("catboost")

from src.evaluation.splits import group_kfold_assignment  # noqa: E402
from src.experiments import paper2_tune as e4  # noqa: E402
from src.experiments.paper2 import Split  # noqa: E402

TINY = e4.SearchSpace(depth=(2, 3), learning_rate=(0.1, 0.3), iterations=(10, 30, 10),
                      l2_leaf_reg=(1.0, 3.0), random_strength=(0.5, 2.0), bagging_temperature=(0.0, 1.0))


def _data(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.33).astype(np.int8)
    X = rng.normal(size=(n, 5)).astype(np.float32)
    X[:, 0] += 1.5 * y
    groups = np.array([f"g{i // 4}" for i in range(n)])
    return X, y, groups


def test_suggest_params_within_bounds() -> None:
    space = e4.SearchSpace()
    for s in range(20):
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=s))
        p = e4.suggest_params(study.ask(), space)
        assert space.depth[0] <= p["depth"] <= space.depth[1]
        assert space.learning_rate[0] <= p["learning_rate"] <= space.learning_rate[1]
        assert p["iterations"] % space.iterations[2] == 0
        assert space.iterations[0] <= p["iterations"] <= space.iterations[1]
        assert 0.0 <= p["bagging_temperature"] <= 1.0


def test_suggest_params_fixed_trial() -> None:
    fixed = {"depth": 6, "learning_rate": 0.05, "iterations": 500, "l2_leaf_reg": 3.0, "random_strength": 1.0,
             "bagging_temperature": 0.5}
    assert e4.suggest_params(optuna.trial.FixedTrial(fixed)) == fixed


def test_inner_oof_has_no_fold_leakage() -> None:
    X, y, groups = _data()
    inner = group_kfold_assignment(groups, n_splits=3, seed=42)
    params = {"depth": 2, "learning_rate": 0.2, "iterations": 20, "l2_leaf_reg": 1.0, "random_strength": 1.0,
              "bagging_temperature": 0.0}
    a = e4.inner_oof(params, X, y, inner, seed=42, threads=1)
    y2 = y.copy()
    y2[inner == 1] = 1 - y2[inner == 1]
    b = e4.inner_oof(params, X, y2, inner, seed=42, threads=1)
    assert np.allclose(a[inner == 1], b[inner == 1])
    assert not np.allclose(a[inner != 1], b[inner != 1])


def test_inner_oof_deterministic() -> None:
    X, y, groups = _data()
    inner = group_kfold_assignment(groups, n_splits=3, seed=42)
    params = {"depth": 3, "learning_rate": 0.1, "iterations": 20, "l2_leaf_reg": 2.0, "random_strength": 1.0,
              "bagging_temperature": 0.5}
    assert np.array_equal(e4.inner_oof(params, X, y, inner, seed=42, threads=1),
                          e4.inner_oof(params, X, y, inner, seed=42, threads=1))


def test_oof_logloss_clips() -> None:
    assert np.isfinite(e4.oof_logloss(np.array([0, 1]), np.array([1.0, 0.0])))


def test_tune_split_resumes_to_n_trials(tmp_path) -> None:
    X, y, groups = _data(240)
    inner = group_kfold_assignment(groups, n_splits=3, seed=42)
    storage = f"sqlite:///{tmp_path / 'o.db'}"
    s1 = e4.tune_split("s", storage, X, y, inner, n_trials=2, seed=42, threads=1, space=TINY, n_startup_trials=1)
    assert len(s1.trials) == 2
    s2 = e4.tune_split("s", storage, X, y, inner, n_trials=3, seed=42, threads=1, space=TINY, n_startup_trials=1)
    assert len(s2.trials) == 3
    s3 = e4.tune_split("s", storage, X, y, inner, n_trials=3, seed=42, threads=1, space=TINY, n_startup_trials=1)
    assert len(s3.trials) == 3


def test_tuned_ensembles_voting_is_mean() -> None:
    rng = np.random.default_rng(1)
    yt = (rng.random(100) < 0.4).astype(int)
    oof_a, oof_b = rng.random(100), rng.random(100)
    out = e4.tuned_ensembles(np.array([0.2, 0.8]), oof_a, np.array([0.4, 0.6]), oof_b, yt, seed=42)
    assert np.allclose(out["Voting*_tuned"], [0.3, 0.7])
    assert out["Stacking*_tuned"].shape == (2,)


def _fake_paper2_cache(tmp_path, X, y, groups, split: Split) -> dict:
    rng = np.random.default_rng(2)
    d = tmp_path / "paper2" / split.protocol / "probs" / split.split_id
    d.mkdir(parents=True)
    np.save(d / "test_idx.npy", split.test)
    te_y, tr_y = y[split.test], y[split.train]
    for m in ("CatBoost", "TFIDF_LR", "Voting_star", "Stacking_star"):
        np.save(d / f"{m}.npy", np.clip(rng.normal(0.3 + 0.4 * te_y, 0.15), 0, 1))
    for m in ("CatBoost", "TFIDF_LR"):
        np.save(d / f"oof_{m}.npy", np.clip(rng.normal(0.3 + 0.4 * tr_y, 0.15), 0, 1))
    return {"out_dir": str(tmp_path / "paper2"), "seed": 42, "stacking_inner_splits": 3}


def test_run_split_end_to_end_and_resume(tmp_path, monkeypatch) -> None:
    X, y, groups = _data(480)
    fold = group_kfold_assignment(groups, n_splits=4, seed=42)
    split = Split("gkf", "r0_f0", np.flatnonzero(fold != 0), np.flatnonzero(fold == 0), repeat=0, fold=0)
    cfg = _fake_paper2_cache(tmp_path, X, y, groups, split)
    out = tmp_path / "e4"
    probs = e4.run_split(split, Xa=X, y=y, groups=groups, cfg=cfg, out=out, n_trials=2, threads=1, space=TINY)
    assert set(probs) >= {e4.TUNED, "Voting*_tuned", "Stacking*_tuned", "CatBoost", "Voting*", "Stacking*"}
    assert all(len(p) == len(split.test) for p in probs.values())
    best = json.loads((out / "gkf" / "r0_f0" / "best_params.json").read_text())
    assert best["n_trials_complete"] == 2 and set(best["params"]) == set(e4.suggest_params(
        optuna.trial.FixedTrial(best["params"])))
    monkeypatch.setattr(e4, "tune_split", lambda *a, **k: (_ for _ in ()).throw(AssertionError("retuned")))
    again = e4.run_split(split, Xa=X, y=y, groups=groups, cfg=cfg, out=out, n_trials=2, threads=1, space=TINY)
    assert np.array_equal(again[e4.TUNED], probs[e4.TUNED])


def test_run_split_rejects_mismatched_cache(tmp_path) -> None:
    X, y, groups = _data(240)
    fold = group_kfold_assignment(groups, n_splits=4, seed=42)
    split = Split("gkf", "r0_f0", np.flatnonzero(fold != 0), np.flatnonzero(fold == 0), repeat=0, fold=0)
    cfg = _fake_paper2_cache(tmp_path, X, y, groups, split)
    bad = Split("gkf", "r0_f0", split.train, split.test[:-1], repeat=0, fold=0)
    with pytest.raises(RuntimeError):
        e4.run_split(bad, Xa=X, y=y, groups=groups, cfg=cfg, out=tmp_path / "e4", n_trials=1, threads=1, space=TINY)


def test_split_metrics_and_compare() -> None:
    rng = np.random.default_rng(3)
    n = 300
    y = (rng.random(n) < 0.33).astype(int)
    months = np.array(["2026-06"] * n)
    rows = []
    for k in range(3):
        split = Split("gkf", f"r0_f{k}", np.arange(0, 200), np.arange(200, n), repeat=0, fold=k)
        probs = {m: np.clip(rng.normal(0.3 + 0.4 * y[split.test], 0.2), 0, 1)
                 for m in ("CatBoost", e4.TUNED, "Voting*", "Voting*_tuned", "Stacking*", "Stacking*_tuned")}
        scores = {m: np.clip(rng.normal(0.3 + 0.4 * y[split.train], 0.2), 0, 1) for m in probs}
        rows += e4.split_metrics(split, probs, scores, y, months)
    df = pd.DataFrame(rows)
    assert {"op_recall", "op_fpr", "tpr_at_fpr_1pct"} <= set(df.columns)
    cmp = e4.compare_gkf(df)
    assert len(cmp) == 3 * 6 and cmp["tuned_better"].between(0, 3).all()


def test_select_splits_keeps_repeat_zero_only() -> None:
    s = [Split("gkf", f"r{r}_f{f}", np.arange(2), np.arange(2), repeat=r, fold=f) for r in range(2) for f in range(2)]
    s.append(Split("temporal_fixed", "fix_2026-05", np.arange(2), np.arange(2)))
    assert [x.split_id for x in e4.select_splits(s, None)] == ["r0_f0", "r0_f1", "fix_2026-05"]
    assert [x.split_id for x in e4.select_splits(s, ["r0_f1"])] == ["r0_f1"]
