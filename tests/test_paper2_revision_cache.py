from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis import paper2_rev_ensemble as ens
from src.analysis import paper2_rev_prevalence as prev
from src.analysis import paper2_rev_sources as src_
from src.analysis import paper2_rev_threshold as thr
from src.analysis import rev_common as rc


def test_confusion_and_rates_weighted() -> None:
    y = np.array([1, 1, 0, 0, 0])
    pred = np.array([1, 0, 1, 0, 0])
    assert rc.confusion(y, pred) == (1.0, 1.0, 1.0, 2.0)
    tp, fp, fn, tn = rc.confusion(y, pred, np.array([1, 1, 3, 1, 1]))
    assert (tp, fp, fn, tn) == (1.0, 3.0, 1.0, 2.0)
    r = rc.rates(tp, fp, fn, tn)
    assert r["fpr"] == pytest.approx(0.6) and r["recall"] == pytest.approx(0.5)
    assert rc.rates(0, 0, 0, 0) == {"f1": 0.0, "precision": 0.0, "recall": 0.0, "fpr": 0.0}


def test_group_counts_and_boot_rates_are_deterministic() -> None:
    rng = np.random.default_rng(0)
    y, pred = rng.integers(0, 2, 400), rng.integers(0, 2, 400)
    inv, ng = rc.group_index(rng.integers(0, 40, 400).astype(str))
    pg = rc.group_counts(y, pred, inv, ng)
    assert pg.sum() == 400 and tuple(pg.sum(axis=0)) == rc.confusion(y, pred)
    a, b = rc.boot_rates(pg, 50, 1), rc.boot_rates(pg, 50, 1)
    assert np.array_equal(a["f1"], b["f1"]) and len(a["fpr"]) == 50
    lo, hi = rc.ci(a["recall"])
    assert lo <= rc.rates(*pg.sum(axis=0))["recall"] <= hi
    assert rc.boot_p(np.array([0.1, 0.2, 0.3])) == 0.0 and rc.boot_p(np.array([-1.0, 1.0])) == 1.0


def test_platform_cells_merges_small_platforms() -> None:
    platform = np.array([False] * 4 + [True] * 10)
    key = np.array([None] * 4 + ["a.app"] * 6 + ["b.app"] * 3 + [None], dtype=object)
    y = np.array([0, 1, 0, 1] + [0, 0, 0, 1, 1, 1] + [0, 1, 1] + [1])
    cells = src_.platform_cells(platform, key, y, frozenset({"a.app", "b.app"}), min_cell=3)
    assert list(cells[:4]) == ["nonplatform"] * 4 and set(cells[4:10]) == {"a.app"}
    assert set(cells[10:]) == {"other_platform"}


def test_composition_weights_match_phishing_mix_and_drop_uncovered() -> None:
    cells = np.array(["n"] * 6 + ["p"] * 4 + ["q"] * 2, dtype=object)
    y = np.array([1, 1, 0, 0, 0, 0] + [1, 1, 1, 0] + [1, 1])
    w, dropped = src_.composition_weights(cells, y)
    assert dropped == pytest.approx(2 / 7)
    assert list(w[y == 1]) == [1, 1, 1, 1, 1, 0, 0]
    wb = pd.Series(w[y == 0]).groupby(cells[y == 0]).sum()
    assert wb.sum() == pytest.approx(5.0)
    assert wb["p"] / wb.sum() == pytest.approx(3 / 5)


def test_ranking_check_reports_spearman() -> None:
    rows = []
    for sub, shift in (("all", 0.0), ("clean", -0.02)):
        for i, m in enumerate(rc.MODELS):
            rows.append({"protocol": "gkf", "kind": "t05", "subset": sub, "model": m, "f1": 0.7 + 0.01 * i + shift,
                         "recall": 0.5})
    out = src_.ranking_check(pd.DataFrame(rows))
    assert out.loc[0, "spearman"] == pytest.approx(1.0) and out.loc[0, "best_subset"] == "Stacking*"


def _cells(n: int, rng: np.random.Generator, p_plat: float) -> pd.DataFrame:
    strat = np.where(rng.random(n) < p_plat, "platform", np.where(rng.random(n) < 0.6, "popular", "longtail"))
    key = np.where(strat == "platform", rng.choice(["a.app", "b.app"], n), None)
    tld = rng.choice(["com", "org", "net"], n)
    return thr.composition_cells(strat, key, tld)


def test_composition_cells_are_nested() -> None:
    c = thr.composition_cells(np.array(["platform", "popular"]), np.array(["a.app", None], dtype=object),
                              np.array(["app", "com"]))
    assert c.iloc[0].tolist() == ["platform", "platform|a.app", "platform|a.app"]
    assert c.iloc[1].tolist() == ["popular", "popular", "popular|com"]


def test_decompose_identity_and_pure_composition_shift() -> None:
    rng = np.random.default_rng(1)
    ctr, cte = _cells(6000, rng, 0.15), _cells(4000, rng, 0.5)
    rate = lambda c: np.where(c["stratum"] == "platform", 0.10, 0.01)  # noqa: E731 — FPR зависит только от страты
    ptr, pte = rng.random(6000) < rate(ctr), rng.random(4000) < rate(cte)
    res = thr.decompose(pte, cte, rng.integers(0, 500, 4000).astype(str), ptr, ctr, n_boot=200)
    parts = sum(res[f"d_{lvl}"] for lvl in thr.LEVELS) + res["residual_time"] + res["coverage_term"]
    assert parts == pytest.approx(res["excess"], abs=1e-12)
    assert res["d_stratum"] > 0.02
    assert res["residual_time_lo"] < 0 < res["residual_time_hi"]
    assert res["test_rows_in_ref_cells"] == pytest.approx(1.0)


def test_decompose_detects_within_cell_drift() -> None:
    rng = np.random.default_rng(2)
    ctr, cte = _cells(6000, rng, 0.15), _cells(6000, rng, 0.15)
    ptr, pte = rng.random(6000) < 0.01, rng.random(6000) < 0.04
    res = thr.decompose(pte, cte, np.arange(6000).astype(str), ptr, ctr, n_boot=200)
    assert res["residual_time_lo"] > 0.015
    assert abs(sum(res[f"d_{lvl}"] for lvl in thr.LEVELS)) < 0.01


def test_ece_perfect_and_miscalibrated() -> None:
    y = np.array([0] * 90 + [1] * 10)
    assert thr.ece(y, np.full(100, 0.1)) == pytest.approx(0.0)
    assert thr.ece(y, np.full(100, 0.9)) == pytest.approx(0.8)


def test_platt_is_monotone_so_quantile_decisions_do_not_change() -> None:
    from src.analysis.paper2_threshold import threshold_at_fpr

    rng = np.random.default_rng(3)
    y = (rng.random(4000) < 0.3).astype(int)
    s = np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1)
    f = thr.calibrators(s, y)["p3_platt"]
    t_raw, t_cal = threshold_at_fpr(s[y == 0], 0.01), threshold_at_fpr(f(s[y == 0]), 0.01)
    new = np.clip(rng.normal(0.5, 0.3, 1000), 0, 1)
    assert np.array_equal(new >= t_raw, f(new) >= t_cal)


def test_c2_summary_pools_counts() -> None:
    rows = [{"model": "Voting*", "procedure": "p1_all_train", "test_month": m, "tp": 80, "fp": fp, "fn": 20, "tn": 1000 - fp,
             "fpr": fp / 1000, "fpr_lo": fp / 1000 - 0.004, "fpr_hi": fp / 1000 + 0.004, "same_as_p1": True}
            for m, fp in (("2026-06", 10), ("2026-07", 30))]
    s = thr.c2_summary(pd.DataFrame(rows)).iloc[0]
    assert s["fpr"] == pytest.approx(0.02) and s["recall"] == pytest.approx(0.8)
    assert s["mean_abs_dev_fpr"] == pytest.approx(0.01) and s["months_ci_contains_target"] == 1


def test_formula_precision_matches_definition() -> None:
    assert prev.formula_precision(0.75, 0.01, 1 / 101) == pytest.approx(0.75 / (0.75 + 0.01 * 100))
    assert prev.formula_precision(0.0, 0.0, 0.5) == 0.0


def test_subsample_takes_whole_groups_up_to_target() -> None:
    group_n = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
    group_tp = np.vstack([group_n, np.zeros(5)])
    n, tp = prev.subsample_phishing(group_n, group_tp, target=6, n_repeats=20)
    assert np.all(n >= 6) and np.all(n <= 6 + 5 - 1)
    assert np.array_equal(tp[:, 0], n) and not tp[:, 1].any()
    n2, _ = prev.subsample_phishing(group_n, group_tp, target=6, n_repeats=20)
    assert np.array_equal(n, n2)
    n_all, _ = prev.subsample_phishing(group_n, group_tp, target=1000, n_repeats=2)
    assert np.all(n_all == 15)


def test_correction_counts() -> None:
    y = np.array([1, 1, 1, 0, 0, 0])
    base = np.array([0, 0, 1, 1, 0, 0])
    ensm = np.array([1, 0, 0, 0, 1, 0])
    c = ens.correction(y, base, ensm)
    assert (c["base_fn"], c["base_fp"], c["new_fn"], c["new_fp"]) == (2, 1, 1, 1)
    assert c["fn_fixed_share"] == 0.5 and c["fp_fixed_share"] == 1.0 and c["net_errors_change_share"] == 0.0


def test_error_association_extremes() -> None:
    y = np.array([1, 1, 0, 0] * 5)
    a = y.copy()
    a[:4] = 1 - a[:4]
    same = ens.error_association(y, a, a)
    assert same["phi"] == pytest.approx(1.0) and same["b_errors_where_a_right"] == 0.0
    b = y.copy()
    b[8:12] = 1 - b[8:12]
    disj = ens.error_association(y, a, b)
    assert disj["double_fault"] == 0.0 and disj["phi"] < 0 and disj["b_errors_where_a_right"] == 1.0


def test_nb_se_is_larger_than_naive() -> None:
    v = np.array([0.90, 0.91, 0.89, 0.92, 0.90])
    naive = v.std(ddof=1) / np.sqrt(len(v))
    assert ens.nb_se(v, n_train=800, n_test=200) > naive
