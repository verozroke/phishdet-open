from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps

HIGHER_IS_BETTER: dict[str, bool] = {
    "f1": True, "precision": True, "recall": True, "fpr": False, "roc_auc": True, "mcc": True,
    "pr_auc": True, "tpr_at_fpr_1pct": True,
}


@dataclass(frozen=True, slots=True)
class TTestResult:

    mean_diff: float
    t: float
    p: float
    df: int


def min_wilcoxon_p(n_pairs: int) -> float:
    return min(1.0, 2.0 / 2**n_pairs)


def corrected_resampled_ttest(diffs: Sequence[float], n_train: float, n_test: float) -> TTestResult:
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    j = len(d)
    if j < 2:
        raise ValueError("need at least 2 paired differences")
    if n_train <= 0 or n_test <= 0:
        raise ValueError("n_train and n_test must be positive")
    mean = float(d.mean())
    var = float(d.var(ddof=1))
    if var <= 1e-20:
        if abs(mean) <= 1e-12:
            return TTestResult(mean, 0.0, 1.0, j - 1)
        return TTestResult(mean, math.copysign(math.inf, mean), 0.0, j - 1)
    t = mean / math.sqrt((1.0 / j + n_test / n_train) * var)
    p = float(2.0 * sps.t.sf(abs(t), df=j - 1))
    return TTestResult(mean, float(t), p, j - 1)


def wilcoxon_p(diffs: Sequence[float]) -> float:
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan")
    if np.all(d == 0):
        return 1.0
    return float(sps.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def holm(pvalues: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    m = len(ok)
    if m == 0:
        return out
    order = ok[np.argsort(p[ok], kind="stable")]
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        out[idx] = running
    return out


def pairwise_tests(per_split: pd.DataFrame, metric: str, *, reference: str | None = None,
                   models: Sequence[str] | None = None, corrected_ttest: bool = True) -> pd.DataFrame:
    df = per_split[per_split["model"].isin(models)] if models is not None else per_split
    wide = df.pivot_table(index="split_id", columns="model", values=metric, aggfunc="first")
    sizes = df.groupby("split_id")[["n_train", "n_test"]].first()
    names = [m for m in models if m in wide.columns] if models is not None else list(wide.columns)
    if reference is not None:
        if reference not in names:
            raise ValueError(f"reference model {reference!r} not in results")
        pairs = [(reference, m) for m in names if m != reference]
    else:
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    hib = HIGHER_IS_BETTER.get(metric, True)
    rows = []
    for a, b in pairs:
        both = wide[[a, b]].dropna()
        d = (both[a] - both[b]).to_numpy()
        n = len(d)
        row: dict[str, object] = {
            "metric": metric, "model_a": a, "model_b": b, "n_pairs": n,
            "mean_a": float(both[a].mean()) if n else np.nan, "mean_b": float(both[b].mean()) if n else np.nan,
            "mean_diff": float(d.mean()) if n else np.nan,
            "wins_a": int(np.sum(d > 0) if hib else np.sum(d < 0)),
            "wins_b": int(np.sum(d < 0) if hib else np.sum(d > 0)),
            "p_wilcoxon": wilcoxon_p(d) if n else np.nan,
            "min_p_wilcoxon": min_wilcoxon_p(n) if n else np.nan,
        }
        if corrected_ttest and n >= 2:
            s = sizes.loc[both.index]
            res = corrected_resampled_ttest(d, float(s["n_train"].mean()), float(s["n_test"].mean()))
            row.update({"t_nb": res.t, "p_nb": res.p})
        else:
            row.update({"t_nb": np.nan, "p_nb": np.nan})
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out["p_wilcoxon_holm"] = holm(out["p_wilcoxon"].to_numpy())
        out["p_nb_holm"] = holm(out["p_nb"].to_numpy())
    return out


@dataclass(frozen=True, slots=True)
class BootstrapResult:

    diff: float
    ci_low: float
    ci_high: float
    p: float


def _metric_from_counts(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, tn: np.ndarray,
                        metric: str) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        if metric == "recall":
            v = tp / (tp + fn)
        elif metric == "precision":
            v = tp / (tp + fp)
        elif metric == "fpr":
            v = fp / (fp + tn)
        elif metric == "f1":
            v = 2 * tp / (2 * tp + fp + fn)
        elif metric == "mcc":
            num = tp * tn - fp * fn
            den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            v = num / den
        else:
            raise ValueError(f"bootstrap supports recall/precision/fpr/f1/mcc, not {metric}")
    return np.nan_to_num(v, nan=0.0)


def paired_group_bootstrap(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray, groups: np.ndarray,
                           *, metrics: Sequence[str] = ("f1", "recall", "fpr"), n_boot: int = 1000,
                           seed: int = 42, threshold: float = 0.5, alpha: float = 0.05,
                           chunk: int = 100) -> dict[str, BootstrapResult]:
    y = np.asarray(y_true).astype(np.int8)
    _, inv = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    n_groups = int(inv.max()) + 1
    per_group = {}
    for tag, prob in (("a", prob_a), ("b", prob_b)):
        pred = (np.asarray(prob, float) >= threshold).astype(np.int8)
        cells = {"tp": (pred == 1) & (y == 1), "fp": (pred == 1) & (y == 0),
                 "fn": (pred == 0) & (y == 1), "tn": (pred == 0) & (y == 0)}
        per_group[tag] = {k: np.bincount(inv, weights=v.astype(float), minlength=n_groups) for k, v in cells.items()}

    def point(tag: str, m: str) -> float:
        c = per_group[tag]
        return float(_metric_from_counts(*(np.array([c[k].sum()]) for k in ("tp", "fp", "fn", "tn")), m)[0])

    rng = np.random.default_rng(seed)
    boots = {m: [] for m in metrics}
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        draws = rng.integers(0, n_groups, size=(b, n_groups))
        w = np.stack([np.bincount(row, minlength=n_groups) for row in draws]).astype(float)
        sums = {tag: {k: w @ v for k, v in per_group[tag].items()} for tag in ("a", "b")}
        for m in metrics:
            va = _metric_from_counts(sums["a"]["tp"], sums["a"]["fp"], sums["a"]["fn"], sums["a"]["tn"], m)
            vb = _metric_from_counts(sums["b"]["tp"], sums["b"]["fp"], sums["b"]["fn"], sums["b"]["tn"], m)
            boots[m].append(va - vb)
        done += b
    out = {}
    for m in metrics:
        d = np.concatenate(boots[m])
        p = min(1.0, 2.0 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0))))
        lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
        out[m] = BootstrapResult(point("a", m) - point("b", m), float(lo), float(hi), p)
    return out
