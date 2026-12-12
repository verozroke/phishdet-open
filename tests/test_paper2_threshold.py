from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis import paper2_threshold as e6
from src.evaluation.splits import group_kfold_assignment
from src.experiments.paper2 import Split
from src.models.zoo import ensemble_specs


@pytest.mark.parametrize("alpha", [0.0, 0.005, 0.01, 0.02, 0.1, 0.5])
def test_threshold_keeps_train_fpr_at_most_alpha(alpha: float) -> None:
    rng = np.random.default_rng(0)
    s = rng.random(10_000)
    t = e6.threshold_at_fpr(s, alpha)
    assert (s >= t).mean() <= alpha + 1e-12


def test_threshold_is_smallest_on_distinct_scores() -> None:
    s = np.arange(100, dtype=float) / 100
    t = e6.threshold_at_fpr(s, 0.05)
    assert (s >= t).sum() == 5
    lower = np.nextafter(np.sort(s)[::-1][5], -np.inf)
    assert (s >= lower).sum() > 5


def test_threshold_conservative_with_ties() -> None:
    s = np.array([0.9] * 10 + [0.1] * 90)
    t = e6.threshold_at_fpr(s, 0.05)
    assert (s >= t).mean() == 0.0


def test_threshold_alpha_zero_above_max() -> None:
    s = np.array([0.2, 0.7, 0.4])
    t = e6.threshold_at_fpr(s, 0.0)
    assert t > 0.7 and not np.isinf(t)


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5])
def test_threshold_rejects_bad_alpha(bad: float) -> None:
    with pytest.raises(ValueError):
        e6.threshold_at_fpr(np.array([0.1, 0.2]), bad)


def test_threshold_rejects_empty() -> None:
    with pytest.raises(ValueError):
        e6.threshold_at_fpr(np.array([]), 0.01)


def test_metrics_at_counts_and_mcc() -> None:
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.1, 0.1, 0.1])
    m = e6.metrics_at(y, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 4)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["fpr"] == pytest.approx(1 / 5)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    from sklearn.metrics import matthews_corrcoef
    assert m["mcc"] == pytest.approx(matthews_corrcoef(y, (p >= 0.5).astype(int)))


def test_metrics_at_degenerate_mcc_is_zero() -> None:
    m = e6.metrics_at(np.array([1, 1]), np.array([0.9, 0.9]), 0.5)
    assert m["mcc"] == 0.0 and m["recall"] == 1.0


def test_oracle_recall_not_below_train_threshold_at_same_test_fpr() -> None:
    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.33).astype(int)
    p = np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1)
    orc = e6.oracle_recall(y, p, 0.01)
    t = e6.threshold_at_fpr(p[y == 0], 0.01)
    assert orc == pytest.approx(e6.metrics_at(y, p, t)["recall"])


def test_train_fpr_recall() -> None:
    y = np.array([0, 0, 1, 1])
    f, r = e6.train_fpr_recall(y, np.array([0.1, 0.6, 0.4, 0.9]), 0.5)
    assert (f, r) == (0.5, 0.5)


def _toy_train(n: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.33).astype(int)
    groups = np.array([f"g{i // 3}" for i in range(n)])
    inner = group_kfold_assignment(groups, n_splits=3, seed=42)
    oof = {m: np.clip(rng.normal(0.3 + 0.4 * y, 0.15), 0, 1) for m in e6.BRANCHES}
    return y, inner, oof


def test_train_scores_voting_matches_soft_vote() -> None:
    y, inner, oof = _toy_train()
    sc = e6.train_scores(oof, y, inner)
    assert np.allclose(sc["Voting"], 0.5 * oof["RandomForest"] + 0.5 * oof["TFIDF_LR"])
    assert np.allclose(sc["Voting*"], 0.5 * oof["CatBoost"] + 0.5 * oof["TFIDF_LR"])
    assert set(sc) == set(e6.MODELS)


def test_crossfit_stacking_uses_no_row_of_its_own_fold() -> None:
    y, inner, oof = _toy_train()
    spec = ensemble_specs()["Stacking*"]
    base = e6.crossfit_stacking(spec, oof, y, inner)
    y2 = y.copy()
    in0 = inner == 0
    y2[in0] = 1 - y2[in0]
    again = e6.crossfit_stacking(spec, oof, y2, inner)
    assert np.allclose(base[in0], again[in0])
    assert not np.allclose(base[~in0], again[~in0])


def test_crossfit_rejects_voting_spec() -> None:
    y, inner, oof = _toy_train()
    with pytest.raises(ValueError):
        e6.crossfit_stacking(ensemble_specs()["Voting"], oof, y, inner)


def _toy_split(tmp_path, per_month: bool = False):
    rng = np.random.default_rng(3)
    n = 1200
    y = (rng.random(n) < 0.33).astype(int)
    groups = np.array([f"d{i // 4}" for i in range(n)])
    months = np.where(np.arange(n) < 600, "2026-05", np.where(np.arange(n) < 900, "2026-06", "2026-07"))
    train, test = np.arange(600), np.arange(600, n)
    split = Split("temporal_fixed" if per_month else "gkf", "s0", train, test, per_month=per_month)
    d = tmp_path / "s0"
    d.mkdir()
    np.save(d / "test_idx.npy", test)
    for m in e6.MODELS:
        np.save(d / f"{m.replace('*', '_star')}.npy", np.clip(rng.normal(0.3 + 0.4 * y[test], 0.15), 0, 1))
    for m in e6.BRANCHES:
        np.save(d / f"oof_{m}.npy", np.clip(rng.normal(0.3 + 0.4 * y[train], 0.15), 0, 1))
    return split, y, groups, months


def test_load_and_evaluate_split(tmp_path) -> None:
    split, y, groups, months = _toy_split(tmp_path, per_month=True)
    sd = e6.load_split(split, tmp_path, groups, inner_splits=3, seed=42)
    mask = np.zeros(len(y), bool)
    mask[::2] = True
    rows = pd.DataFrame(e6.evaluate_split(sd, y, months, subsets={"half": mask}))
    assert len(rows) == len(e6.MODELS) * len(e6.ALPHAS) * 4
    assert set(rows["test_month"]) == {"all", "2026-06", "2026-07"}
    assert (rows["train_fpr"] <= rows["alpha"] + 1e-12).all()
    assert rows.groupby(["model", "alpha"])["threshold"].nunique().max() == 1


def test_load_split_rejects_mismatched_test(tmp_path) -> None:
    split, y, groups, _ = _toy_split(tmp_path)
    bad = Split("gkf", "s0", split.train, split.test[:-1])
    with pytest.raises(RuntimeError):
        e6.load_split(bad, tmp_path, groups, inner_splits=3, seed=42)


def test_load_split_rejects_short_oof(tmp_path) -> None:
    split, y, groups, _ = _toy_split(tmp_path)
    np.save(tmp_path / "s0" / "oof_CatBoost.npy", np.zeros(10))
    with pytest.raises(RuntimeError):
        e6.load_split(split, tmp_path, groups, inner_splits=3, seed=42)


def test_threshold_ignores_test_labels(tmp_path) -> None:
    split, y, groups, months = _toy_split(tmp_path)
    sd = e6.load_split(split, tmp_path, groups, inner_splits=3, seed=42)
    a = pd.DataFrame(e6.evaluate_split(sd, y, months))
    y2 = y.copy()
    y2[split.test] = 1 - y2[split.test]
    b = pd.DataFrame(e6.evaluate_split(sd, y2, months))
    assert np.allclose(a["threshold"], b["threshold"])
    assert not np.allclose(a["recall"], b["recall"])


def test_gkf_tests_and_bootstrap(tmp_path) -> None:
    split, y, groups, months = _toy_split(tmp_path)
    sd = e6.load_split(split, tmp_path, groups, inner_splits=3, seed=42)
    rows = pd.DataFrame(e6.evaluate_split(sd, y, months))
    rows2 = rows.copy()
    rows2["split_id"] = "s1"
    rows2["recall"] += 0.001 * np.arange(len(rows2))
    st = e6.gkf_tests(pd.concat([rows, rows2]))
    assert set(st["metric"]) == set(e6.STAT_METRICS)
    assert len(st) == 6 * len(e6.STAT_METRICS)
    vs = e6.gkf_tests_vs_tfidf(pd.concat([rows, rows2]))
    assert set(vs["model_a"]) == {"TFIDF_LR"} and len(vs) == 4 * len(e6.STAT_METRICS)
    thr = {m: 0.5 for m in e6.ENSEMBLES}
    bs = e6.e3b_bootstrap(sd, y, groups, thr, n_boot=50)
    assert len(bs) == 6 * 4 and bs["p_holm"].between(0, 1).all()
    assert (bs["p_holm"] >= bs["p"] - 1e-12).all()


def test_summarize_and_tables(tmp_path) -> None:
    split, y, groups, months = _toy_split(tmp_path)
    sd = e6.load_split(split, tmp_path, groups, inner_splits=3, seed=42)
    rows = pd.DataFrame(e6.evaluate_split(sd, y, months))
    s = e6.summarize(rows)
    assert len(s) == len(e6.MODELS) * len(e6.ALPHAS)
    md = e6.tables_md(s, pd.DataFrame(), None)
    assert "α = 0.01" in md and "Stacking*" in md
