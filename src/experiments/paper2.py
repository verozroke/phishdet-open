from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform as py_platform
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.exceptions import UndefinedMetricWarning

from src.evaluation.metrics import EXTRA_METRICS, METRICS, compute_metrics_ext
from src.evaluation.splits import (assert_group_disjoint, group_kfold_assignment, group_overlap_share, iter_folds,
                                   random_kfold_assignment, save_folds)
from src.evaluation.stats import HIGHER_IS_BETTER, paired_group_bootstrap, pairwise_tests
from src.evaluation.sensitivity import (SUBSETS, describe, exclude_rows, load_platform_lists, platform_coverage,
                                       platform_keys, select_excluded, subset_masks)
from src.evaluation.temporal import expanding_window_splits, fixed_cutoff_split, split_indices
from src.features.mode_a import extended_matrix, legacy_matrix
from src.models.zoo import (ALL_MODELS, BASE_MODELS, ensemble_specs, fit_predict, oof_probs,
                            required_base_models, stacking_branches)
from src.models.zoo import combine as combine_ensemble

logger = logging.getLogger("experiments.paper2")

ALL_METRICS: tuple[str, ...] = (*METRICS, *EXTRA_METRICS)
PROTOCOLS: tuple[str, ...] = ("gkf", "temporal_expanding", "temporal_fixed", "random_kfold")
OPT_IN_PROTOCOLS: frozenset[str] = frozenset({"random_kfold"})
REQUIRED_COLUMNS: tuple[str, ...] = ("url_canonical", "label", "month", "etld1_icann", "etld1_private",
                                     "is_platform_hosted")

DEFAULTS: dict[str, Any] = {
    "name": "paper2",
    "corpus": "data/corpus/corpus_v2/corpus_v2.parquet",
    "manifest": "data/corpus/corpus_v2/manifest.json",
    "out_dir": "results/paper2",
    "seed": 42,
    "group_col": "etld1_private",
    "feature_set": "extended",
    "threshold": 0.5,
    "star_booster": "CatBoost",
    "models": list(ALL_MODELS),
    "stacking_inner_splits": 3,
    "n_jobs": -1,
    "protocols": {
        "gkf": {"n_splits": 5, "repeats": 5},
        "temporal_expanding": {"min_train_months": 6, "group_disjoint": True},
        "temporal_fixed": {"train_end": "2026-05", "group_disjoint": True},
        "random_kfold": {"n_splits": 5},
    },
    "stats": {"reference": "Voting*", "metrics": ["f1", "mcc", "recall", "fpr", "roc_auc"],
              "bootstrap": {"n_boot": 1000, "metrics": ["f1", "recall", "fpr"]}},
    "figures": {"models": ["TFIDF_LR", "RandomForest", "CatBoost", "Voting", "Voting*", "Stacking*"]},
    "mlflow_uri": "sqlite:///mlflow.db",
    "sensitivity": {"enabled": True, "corpus_config": "configs/corpus_v2.yaml",
                    "always": ["pages.dev", "trycloudflare.com", "ipfs.dweb.link"], "coverage_below": 0.5,
                    "exclude_from_corpus": False},
}

PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")


def _atomic_write(path: Path, write: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    write(tmp)
    os.replace(tmp, path)


def save_npy(path: Path, arr: np.ndarray) -> None:
    def _w(tmp: Path) -> None:
        with open(tmp, "wb") as fh:
            np.save(fh, arr)
    _atomic_write(path, _w)


def save_text(path: Path, text: str) -> None:
    _atomic_write(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))

def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_config(path: Path | None) -> dict[str, Any]:
    user = yaml.safe_load(path.read_text(encoding="utf-8")) if path else {}
    cfg = _merge(DEFAULTS, user or {})
    unknown = set(cfg["models"]) - set(ALL_MODELS)
    if unknown:
        raise ValueError(f"unknown models in config: {sorted(unknown)}")
    if cfg["feature_set"] not in ("extended", "legacy23"):
        raise ValueError("feature_set must be 'extended' or 'legacy23'")
    return cfg


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_corpus(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"corpus lacks columns: {sorted(missing)}")
    if df["url_canonical"].duplicated().any():
        raise ValueError("url_canonical must be unique")
    df = df.sort_values(["month", "url_canonical"], kind="mergesort").reset_index(drop=True)
    df["label"] = df["label"].astype(np.int8)
    df["month"] = df["month"].astype(str)
    return df


def mode_a_matrix(df: pd.DataFrame, feature_set: str, cache: Path) -> np.ndarray:
    key = hashlib.sha256("\n".join(df["url_canonical"]).encode()).hexdigest()[:16]
    path = cache / f"mode_a_{feature_set}_{key}.parquet"
    if path.exists():
        X = pd.read_parquet(path)
    else:
        t = time.monotonic()
        if feature_set == "extended":
            X = extended_matrix(df["url_canonical"].tolist(), df["etld1_icann"].tolist(),
                                df["is_platform_hosted"].astype(bool).tolist())
        else:
            X = legacy_matrix(df["url_canonical"].tolist())
        cache.mkdir(parents=True, exist_ok=True)
        _atomic_write(path, lambda tmp: X.to_parquet(tmp, index=False))
        logger.info("Mode A %s: %s in %.0fs", feature_set, X.shape, time.monotonic() - t)
    return X.fillna(0.0).to_numpy(np.float32)


@dataclass
class Split:

    protocol: str
    split_id: str
    train: np.ndarray
    test: np.ndarray
    repeat: int = -1
    fold: int = -1
    n_removed_overlap: int = 0
    per_month: bool = False
    info: dict[str, Any] = field(default_factory=dict)


def make_splits(protocol: str, df: pd.DataFrame, cfg: dict[str, Any], out: Path) -> tuple[list[Split], dict[str, Any]]:
    groups = df[cfg["group_col"]].astype(str).to_numpy()
    pcfg = cfg["protocols"][protocol]
    info: dict[str, Any] = {}
    splits: list[Split] = []
    if protocol == "gkf":
        fps = {}
        for r in range(int(pcfg["repeats"])):
            fold = group_kfold_assignment(groups, n_splits=int(pcfg["n_splits"]), seed=int(cfg["seed"]) + r)
            assert_group_disjoint(groups, fold)
            fps[f"r{r}"] = save_folds(out / "gkf" / f"folds_r{r}.parquet", fold, groups)
            for k, tr, te in iter_folds(fold):
                splits.append(Split("gkf", f"r{r}_f{k}", tr, te, repeat=r, fold=k))
        info["fold_fingerprints"] = fps
    elif protocol == "temporal_expanding":
        for s in expanding_window_splits(df["month"].tolist(), int(pcfg["min_train_months"])):
            idx = split_indices(df["month"].to_numpy(), groups, s, group_disjoint=bool(pcfg["group_disjoint"]))
            splits.append(Split(protocol, s.split_id, idx.train, idx.test, n_removed_overlap=idx.n_removed_overlap,
                                info={"test_months": list(s.test_months)}))
    elif protocol == "temporal_fixed":
        s = fixed_cutoff_split(df["month"].tolist(), str(pcfg["train_end"]))
        idx = split_indices(df["month"].to_numpy(), groups, s, group_disjoint=bool(pcfg["group_disjoint"]))
        splits.append(Split(protocol, s.split_id, idx.train, idx.test, n_removed_overlap=idx.n_removed_overlap,
                            per_month=True, info={"train_months": list(s.train_months),
                                                  "test_months": list(s.test_months)}))
    elif protocol == "random_kfold":
        y = df["label"].to_numpy()
        fold = random_kfold_assignment(df["url_canonical"].to_numpy(), y, n_splits=int(pcfg["n_splits"]),
                                       seed=int(cfg["seed"]))
        info["fold_fingerprint"] = save_folds(out / "random_kfold" / "folds.parquet", fold, groups)
        overlap = []
        for k, tr, te in iter_folds(fold):
            share = group_overlap_share(groups, tr, te)
            overlap.append(share)
            splits.append(Split(protocol, f"f{k}", tr, te, fold=k, info={"test_group_seen_in_train": share}))
        info["test_group_seen_in_train_mean"] = float(np.mean(overlap))
    else:
        raise ValueError(f"unknown protocol {protocol}")
    return splits, info


def _fname(model: str) -> str:
    return model.replace("*", "_star")


def run_split(split: Split, *, Xa: np.ndarray, urls: np.ndarray, y: np.ndarray, groups: np.ndarray,
              cfg: dict[str, Any], prob_root: Path) -> dict[str, np.ndarray]:
    d = prob_root / split.split_id
    d.mkdir(parents=True, exist_ok=True)
    idx_file = d / "test_idx.npy"
    if idx_file.exists() and not np.array_equal(np.load(idx_file), split.test):
        raise RuntimeError(f"{split.split_id}: cached test indices differ — corpus or config changed; "
                           f"remove {prob_root}")
    save_npy(idx_file, split.test)
    timing_file = d / "fit_seconds.json"
    timing: dict[str, float] = json.loads(timing_file.read_text()) if timing_file.exists() else {}
    seed, n_jobs = int(cfg["seed"]), int(cfg["n_jobs"])
    models: list[str] = list(cfg["models"])
    star = str(cfg["star_booster"])
    tr, te = split.train, split.test
    probs: dict[str, np.ndarray] = {}

    for name in required_base_models(models, star):
        f = d / f"{_fname(name)}.npy"
        if f.exists():
            probs[name] = np.load(f)
            continue
        X = Xa if BASE_MODELS[name][0] == "A" else urls
        t = time.monotonic()
        probs[name] = fit_predict(name, X[tr], y[tr], X[te], seed=seed, n_jobs=n_jobs)
        timing[name] = round(time.monotonic() - t, 1)
        save_npy(f, probs[name].astype(np.float64))
        save_text(timing_file, json.dumps(timing, indent=1))
        logger.info("%-18s %-14s fit %.0fs", split.split_id, name, timing[name])

    oof: dict[str, np.ndarray] = {}
    branches = stacking_branches(models, star)
    if branches:
        inner = group_kfold_assignment(groups[tr], n_splits=int(cfg["stacking_inner_splits"]), seed=seed)
        for name in branches:
            f = d / f"oof_{_fname(name)}.npy"
            if f.exists():
                oof[name] = np.load(f)
                continue
            X = Xa if BASE_MODELS[name][0] == "A" else urls
            t = time.monotonic()
            oof[name] = oof_probs(name, X[tr], y[tr], inner, seed=seed, n_jobs=n_jobs)
            timing[f"oof_{name}"] = round(time.monotonic() - t, 1)
            save_npy(f, oof[name])
            save_text(timing_file, json.dumps(timing, indent=1))
            logger.info("%-18s OOF %-10s %.0fs", split.split_id, name, timing[f"oof_{name}"])

    specs = ensemble_specs(star)
    for m in models:
        if m in specs:
            probs[m] = combine_ensemble(specs[m], probs, y_train=y[tr], oof=oof, seed=seed)
            save_npy(d / f"{_fname(m)}.npy", probs[m])
    return {m: probs[m] for m in models}


def split_rows(split: Split, probs: dict[str, np.ndarray], *, y: np.ndarray, months: np.ndarray,
               cfg: dict[str, Any]) -> list[dict[str, Any]]:
    te = split.test
    parts: list[tuple[str, np.ndarray]] = [("all", np.arange(len(te)))]
    if split.per_month:
        parts += [(m, np.flatnonzero(months[te] == m)) for m in sorted(set(months[te]))]
    elif split.protocol == "temporal_expanding":
        parts = [(str(months[te][0]) if len(te) else "all", np.arange(len(te)))]
    rows = []
    for model, p in probs.items():
        for tag, sel in parts:
            yt = y[te][sel]
            m = compute_metrics_ext(yt, p[sel], threshold=float(cfg["threshold"]), rule="ge")
            rows.append({"protocol": split.protocol, "split_id": split.split_id, "repeat": split.repeat,
                         "fold": split.fold, "test_month": tag, "model": model, **m,
                         "n_train": int(len(split.train)), "n_test": int(len(sel)), "n_test_phish": int(yt.sum()),
                         "n_removed_overlap": split.n_removed_overlap})
    return rows


def sensitivity_rows(split: Split, probs: dict[str, np.ndarray], *, y: np.ndarray, months: np.ndarray,
                     excluded: np.ndarray, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    te = split.test
    tag = "all"
    if split.protocol == "temporal_expanding" and len(te):
        tag = str(months[te][0])
    rows = []
    for subset, sel in subset_masks(excluded[te]).items():
        if not len(sel):
            continue
        yt = y[te][sel]
        for model, p in probs.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UndefinedMetricWarning)
                warnings.filterwarnings("ignore", message="A single label was found")
                m = compute_metrics_ext(yt, p[sel], threshold=float(cfg["threshold"]), rule="ge")
            rows.append({"protocol": split.protocol, "split_id": split.split_id, "repeat": split.repeat,
                         "fold": split.fold, "test_month": tag, "subset": subset, "model": model, **m,
                         "n_train": int(len(split.train)), "n_test": int(len(sel)), "n_test_phish": int(yt.sum()),
                         "n_test_benign": int(len(yt) - yt.sum())})
    return rows


def sensitivity_deltas(per_split: pd.DataFrame, sens: pd.DataFrame,
                       metrics: tuple[str, ...] = ("f1", "recall", "fpr", "roc_auc")) -> pd.DataFrame:
    key = ["split_id", "test_month", "model"]
    nd = sens[sens["subset"] == "no_deficit"]
    merged = nd.merge(per_split[[*key, *metrics]], on=key, suffixes=("", "_all"))
    out = pd.DataFrame({m: merged[m] - merged[f"{m}_all"] for m in metrics})
    out["model"] = merged["model"].to_numpy()
    return out.groupby("model", sort=False)[list(metrics)].agg(["mean", "std"])


def sensitivity_tables(per_split: pd.DataFrame, sens: pd.DataFrame, models: list[str], excluded: list[str],
                       cfg: dict[str, Any], protocol: str, pdir: Path) -> list[str]:
    summ = sens.groupby(["subset", "model"], sort=False)[list(ALL_METRICS)].agg(["mean", "std"])
    summ.round(4).to_csv(pdir / "summary_sensitivity.csv")
    lines = [f"### Анализ чувствительности (вариант б): без платформ {', '.join(excluded)}", ""]
    if "no_deficit" in summ.index.get_level_values(0):
        nd = summ.loc["no_deficit"]
        n_te = sens[sens["subset"] == "no_deficit"].groupby("split_id")["n_test"].first()
        lines += [md_table(nd, models, title=f"Тест без этих платформ (в среднем {n_te.mean():.0f} URL на разбиение)"),
                  ""]
        d = sensitivity_deltas(per_split, sens)
        d.round(4).to_csv(pdir / "sensitivity_deltas.csv")
        head = "| Модель | " + " | ".join(f"Δ{m}" for m in d.columns.get_level_values(0).unique()) + " |"
        lines += ["**Разность «без платформ − весь тест»** (среднее ± std по разбиениям)", "", head,
                  "|---" * (len(d.columns.get_level_values(0).unique()) + 1) + "|"]
        for m in models:
            if m in d.index:
                cells = [f"{d.loc[m, (k, 'mean')]:+.4f} ± {d.loc[m, (k, 'std')]:.4f}"
                         for k in d.columns.get_level_values(0).unique()]
                lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
        ref = cfg["stats"]["reference"]
        if protocol == "gkf" and ref in models:
            sub = sens[sens["subset"] == "no_deficit"]
            for metric in cfg["stats"]["metrics"]:
                st = pairwise_tests(sub, metric, reference=ref, models=models, corrected_ttest=True)
                st.to_csv(pdir / f"stats_sensitivity_{metric}.csv", index=False)
                if metric == "f1":
                    lines += [f"**Сравнение {ref} с остальными по f1 на тесте без этих платформ** "
                              "(Nadeau–Bengio и Уилкоксон, поправка Холма)", "", stats_table(st, corrected=True), ""]
    if "deficit_only" in summ.index.get_level_values(0):
        do = sens[sens["subset"] == "deficit_only"]
        agg = do.groupby("model", sort=False).agg(recall=("recall", "mean"), recall_std=("recall", "std"),
                                                  fpr=("fpr", "mean"), n_phish=("n_test_phish", "mean"),
                                                  n_benign=("n_test_benign", "mean"))
        lines += ["**Только эти платформы** (почти один фишинг: полнота; FPR — на немногих benign)", "",
                  "| Модель | recall | FPR | phishing / разбиение | benign / разбиение |", "|---|---|---|---|---|"]
        for m in models:
            if m in agg.index:
                r = agg.loc[m]
                sd = "" if pd.isna(r["recall_std"]) else f" ± {r['recall_std']:.4f}"
                lines.append(f"| {m} | {r['recall']:.4f}{sd} | {r['fpr']:.4f} | {r['n_phish']:.0f} | {r['n_benign']:.0f} |")
        lines.append("")
    return lines


def prepare_sensitivity(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[list[str], np.ndarray, dict[str, Any]] | None:
    scfg = cfg.get("sensitivity") or {}
    if not scfg.get("enabled"):
        return None
    path = Path(scfg["corpus_config"])
    if not path.is_absolute() and not path.exists():
        path = Path(__file__).resolve().parents[2] / path
    lists = load_platform_lists(path)
    keys = platform_keys(df["url_canonical"].tolist(), lists)
    y = df["label"].to_numpy()
    cov = platform_coverage(keys, y, lists.listed)
    excluded = select_excluded(cov, always=scfg["always"], threshold=float(scfg["coverage_below"]))
    mask = exclude_rows(keys, excluded)
    info = describe(cov, excluded, mask, y, threshold=float(scfg["coverage_below"]), always=scfg["always"])
    return excluded, mask, info


def summarize(per_split: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    return per_split.groupby(by, sort=False)[list(ALL_METRICS)].agg(["mean", "std"])


def md_table(summary: pd.DataFrame, models: list[str], metrics: tuple[str, ...] = ALL_METRICS,
             title: str = "") -> str:
    head = "| Модель | " + " | ".join(metrics) + " |"
    lines = ([f"**{title}**", ""] if title else []) + [head, "|---" * (len(metrics) + 1) + "|"]
    for m in models:
        if m not in summary.index:
            continue
        cells = []
        for k in metrics:
            mu, sd = summary.loc[m, (k, "mean")], summary.loc[m, (k, "std")]
            cells.append(f"{mu:.4f}" + ("" if pd.isna(sd) else f" ± {sd:.4f}"))
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def month_table(per_split: pd.DataFrame, models: list[str], metric: str) -> str:
    wide = per_split[per_split["test_month"] != "all"].pivot_table(index="model", columns="test_month",
                                                                   values=metric, aggfunc="mean")
    cols = list(wide.columns)
    lines = [f"| {metric} | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for m in models:
        if m in wide.index:
            lines.append(f"| {m} | " + " | ".join(f"{wide.loc[m, c]:.4f}" for c in cols) + " |")
    return "\n".join(lines)


def stats_table(st: pd.DataFrame, *, corrected: bool) -> str:
    if st.empty:
        return "_нет сравнений_"
    cols = ["model_b", "mean_a", "mean_b", "mean_diff", "wins_a", "wins_b", "p_wilcoxon_holm"]
    if corrected:
        cols.insert(6, "p_nb_holm")
    lines = ["| " + " | ".join(cols) + " |", "|---" * len(cols) + "|"]
    for r in st.itertuples():
        vals = []
        for c in cols:
            v = getattr(r, c)
            vals.append(str(v) if isinstance(v, (str, int, np.integer)) else f"{v:.4f}")
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def plot_gkf(per_split: pd.DataFrame, models: list[str], metric: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = per_split[per_split["test_month"] == "all"]
    order = df.groupby("model")[metric].mean().reindex(models).dropna()
    order = order.sort_values(ascending=not HIGHER_IS_BETTER.get(metric, True))
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(order) + 1.2), dpi=200)
    for i, m in enumerate(order.index):
        v = df.loc[df["model"] == m, metric].to_numpy()
        ax.scatter(v, np.full(len(v), i), s=10, color="#9b9a95", alpha=0.7, linewidths=0, zorder=2)
        ax.errorbar(v.mean(), i, xerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", color=PALETTE[0],
                    ms=6, capsize=3, lw=1.5, zorder=3)
    ax.set_yticks(range(len(order)), order.index)
    ax.invert_yaxis()
    ax.set_xlabel(f"{metric} (точки — разбиения; маркер — среднее ± std)")
    ax.grid(axis="x", color="#e4e3df", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_by_month(per_split: pd.DataFrame, models: list[str], metric: str, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = per_split[per_split["test_month"] != "all"]
    wide = df.pivot_table(index="test_month", columns="model", values=metric, aggfunc="mean").sort_index()
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=200)
    for i, m in enumerate([m for m in models if m in wide.columns][: len(PALETTE)]):
        ax.plot(wide.index, wide[m], color=PALETTE[i], marker=MARKERS[i], ms=5, lw=2, label=m)
    ax.set_ylabel(metric)
    ax.set_xlabel("месяц теста")
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="y", color="#e4e3df", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def compose_tables(out: Path, header: list[str]) -> Path:
    parts = list(header)
    for protocol in PROTOCOLS:
        f = out / protocol / "tables.md"
        if f.exists():
            parts.append(f.read_text(encoding="utf-8"))
    path = out / "tables.md"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def log_mlflow(cfg: dict[str, Any], protocol: str, per_split: pd.DataFrame, meta: dict[str, Any],
               artifacts: list[Path]) -> None:
    try:
        import mlflow
    except ImportError:  # pragma: no cover
        logger.warning("mlflow not installed — skipping tracking")
        return
    mlflow.set_tracking_uri(cfg["mlflow_uri"])
    mlflow.set_experiment(f"{cfg['name']}_{protocol}")
    base = per_split[per_split["test_month"] == "all"] if protocol != "temporal_expanding" else per_split
    with mlflow.start_run(run_name=f"{cfg['name']}_{protocol}"):
        mlflow.log_params({"corpus_sha256": meta["corpus_sha256"][:16], "seed": cfg["seed"],
                           "group_col": cfg["group_col"], "feature_set": cfg["feature_set"],
                           "star_booster": cfg["star_booster"], "threshold": cfg["threshold"],
                           "rows": meta["rows"], **{f"p_{k}": v for k, v in cfg["protocols"][protocol].items()}})
        for k, v in meta.get("protocols", {}).get(protocol, {}).get("fold_fingerprints", {}).items():
            mlflow.log_param(f"folds_{k}", v[:16])
        for model, part in base.groupby("model", sort=False):
            with mlflow.start_run(run_name=str(model), nested=True):
                for step, r in enumerate(part.itertuples()):
                    for m in ALL_METRICS:
                        v = float(getattr(r, m))
                        if not np.isnan(v):
                            mlflow.log_metric(m, v, step=step)
                for m in ALL_METRICS:
                    mlflow.log_metric(f"{m}_mean", float(part[m].mean()))
        for a in artifacts:
            if a.exists():
                mlflow.log_artifact(str(a))


def delta_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:+.4f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def random_vs_gkf(random_rows: pd.DataFrame, gkf_rows: pd.DataFrame, models: list[str],
                  metrics: tuple[str, ...] = ("f1", "recall", "fpr", "roc_auc", "tpr_at_fpr_1pct")) -> pd.DataFrame:
    rows = []
    for m in models:
        a, b = random_rows[random_rows["model"] == m], gkf_rows[gkf_rows["model"] == m]
        if a.empty or b.empty:
            continue
        rows.append({"model": m, **{f"d_{k}": float(a[k].mean() - b[k].mean()) for k in metrics if k in a and k in b}})
    return pd.DataFrame(rows)


def run(cfg: dict[str, Any], protocols: list[str], *, use_mlflow: bool = True) -> Path:
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    corpus_path = Path(cfg["corpus"])
    df = load_corpus(corpus_path)
    sens = prepare_sensitivity(df, cfg)
    sens_info: dict[str, Any] | None = None
    excluded_mask: np.ndarray | None = None
    excluded: list[str] = []
    if sens is not None:
        excluded, excluded_mask, sens_info = sens
        sens_info["mode"] = "subset_eval"
        if cfg["sensitivity"].get("exclude_from_corpus"):
            df = df[~excluded_mask].reset_index(drop=True)
            sens_info["mode"] = "retrained_without"
            excluded_mask = None
        (out / "sensitivity.json").write_text(json.dumps(sens_info, indent=2, ensure_ascii=False))
        logger.info("sensitivity: exclude %s (%s)", excluded, sens_info["excluded_rows"])
    y = df["label"].to_numpy(np.int8)
    groups = df[cfg["group_col"]].astype(str).to_numpy()
    months = df["month"].to_numpy().astype(str)
    urls = df["url_canonical"].to_numpy()
    Xa = mode_a_matrix(df, cfg["feature_set"], out / "cache")
    models: list[str] = list(cfg["models"])
    logger.info("corpus %s: rows=%d phishing=%d groups=%d months=%s..%s", corpus_path, len(df), int(y.sum()),
                len(np.unique(groups)), min(months.tolist()), max(months.tolist()))

    meta_path = out / "meta.json"
    meta: dict[str, Any] = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    corpus_sha = sha256_file(corpus_path)
    if meta.get("corpus_sha256") not in (None, corpus_sha):
        raise RuntimeError("corpus changed since the cached run — use a new out_dir")
    manifest = Path(cfg["manifest"]) if cfg.get("manifest") else None
    import catboost, lightgbm, sklearn, xgboost  # noqa: E401 — версии в meta.json

    meta.update({
        "corpus": str(corpus_path), "corpus_sha256": corpus_sha,
        "manifest_sha256": sha256_file(manifest) if manifest and manifest.exists() else None,
        "rows": int(len(df)), "phishing": int(y.sum()), "groups": int(len(np.unique(groups))),
        "config": cfg, "sensitivity": sens_info,
        "versions": {"python": py_platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
                     "lightgbm": lightgbm.__version__, "catboost": catboost.__version__},
    })
    meta.setdefault("protocols", {})
    header = [f"# Результаты {cfg['name']}", "",
              f"Корпус: `{corpus_path}` (SHA-256 {corpus_sha[:16]}…), строк {len(df)}, "
              f"phishing {int(y.sum())}, групп ({cfg['group_col']}) {len(np.unique(groups))}. "
              f"Признаки Mode A: {cfg['feature_set']}; seed {cfg['seed']}; порог p ≥ {cfg['threshold']}.", ""]
    if sens_info is not None and sens_info["mode"] == "retrained_without":
        header += [f"**Прогон без платформ {', '.join(excluded)}** (переобучение; анализ чувствительности, "
                   f"вариант б): исключено {sens_info['excluded_rows']['phishing']} phishing и "
                   f"{sens_info['excluded_rows']['benign']} benign URL.", ""]
    ref = cfg["stats"]["reference"]
    fig_models = [m for m in cfg["figures"]["models"] if m in models]

    for protocol in protocols:
        t0 = time.monotonic()
        pdir = out / protocol
        pdir.mkdir(parents=True, exist_ok=True)
        splits, info = make_splits(protocol, df, cfg, out)
        meta["protocols"][protocol] = {**info, "splits": [
            {"split_id": s.split_id, "n_train": int(len(s.train)), "n_test": int(len(s.test)),
             "n_removed_overlap": s.n_removed_overlap, **s.info} for s in splits]}
        save_text(meta_path, json.dumps(meta, indent=2, ensure_ascii=False, default=str))
        rows: list[dict[str, Any]] = []
        sens_rows: list[dict[str, Any]] = []
        for s in splits:
            if len(s.test) == 0 or len(np.unique(y[s.train])) < 2:
                logger.warning("%s: empty test or single-class train — skipped", s.split_id)
                continue
            probs = run_split(s, Xa=Xa, urls=urls, y=y, groups=groups, cfg=cfg, prob_root=pdir / "probs")
            rows += split_rows(s, probs, y=y, months=months, cfg=cfg)
            if excluded_mask is not None:
                sens_rows += sensitivity_rows(s, probs, y=y, months=months, excluded=excluded_mask, cfg=cfg)
            if protocol == "temporal_fixed" and ref in probs:
                boot_rows = []
                for month in sorted(set(months[s.test])):
                    sel = np.flatnonzero(months[s.test] == month)
                    for other in models:
                        if other == ref:
                            continue
                        res = paired_group_bootstrap(
                            y[s.test][sel], probs[ref][sel], probs[other][sel], groups[s.test][sel],
                            metrics=cfg["stats"]["bootstrap"]["metrics"], n_boot=int(cfg["stats"]["bootstrap"]["n_boot"]),
                            seed=int(cfg["seed"]), threshold=float(cfg["threshold"]))
                        for metric, r in res.items():
                            boot_rows.append({"test_month": month, "metric": metric, "model_a": ref, "model_b": other,
                                              "diff": r.diff, "ci_low": r.ci_low, "ci_high": r.ci_high, "p": r.p})
                boot = pd.DataFrame(boot_rows)
                if len(boot):
                    from src.evaluation.stats import holm

                    boot["p_holm"] = np.nan
                    for (_, _), g in boot.groupby(["test_month", "metric"]):
                        boot.loc[g.index, "p_holm"] = holm(g["p"].to_numpy())
                boot.to_csv(pdir / "bootstrap.csv", index=False)
        per_split = pd.DataFrame(rows)
        per_split.to_csv(pdir / "per_split.csv", index=False)
        if per_split.empty:
            continue

        artifacts = [pdir / "per_split.csv"]
        tables: list[str] = []
        if protocol == "gkf":
            summ = summarize(per_split, ["model"])
            summ.round(4).to_csv(pdir / "summary.csv")
            r0 = summarize(per_split[per_split["repeat"] == 0], ["model"])
            r0.round(4).to_csv(pdir / "summary_r0.csv")
            n_rep = int(per_split["repeat"].nunique())
            tables += [f"## E2. GroupKFold по {cfg['group_col']}", "",
                       md_table(r0, models, title="Повтор 0 (5 фолдов, seed фолдов = seed) — стандартный протокол"),
                       "", md_table(summ, models, title=f"Все повторы ({n_rep} × {cfg['protocols']['gkf']['n_splits']} разбиений)"),
                       ""]
            for metric in cfg["stats"]["metrics"]:
                if ref not in models:
                    break
                st = pairwise_tests(per_split, metric, reference=ref, models=models, corrected_ttest=True)
                st.to_csv(pdir / f"stats_{metric}.csv", index=False)
                artifacts.append(pdir / f"stats_{metric}.csv")
                tables += [f"**Сравнение {ref} с остальными по {metric}** (t-тест Nadeau–Bengio и Уилкоксон, "
                           f"поправка Холма; пар: {st['n_pairs'].max() if len(st) else 0})", "",
                           stats_table(st, corrected=True), ""]
            plot_gkf(per_split, models, "f1", out / "fig_E2_f1_gkf.png")
            plot_gkf(per_split, models, "fpr", out / "fig_E2_fpr_gkf.png")
            artifacts += [out / "fig_E2_f1_gkf.png", out / "fig_E2_fpr_gkf.png"]
        elif protocol == "temporal_expanding":
            summ = summarize(per_split, ["model"])
            summ.round(4).to_csv(pdir / "summary.csv")
            tables += ["## E3a. Временное разбиение: расширяющееся окно", "",
                       md_table(summ, models, title="Среднее по тестовым месяцам"), "",
                       month_table(per_split, models, "recall"), "", month_table(per_split, models, "fpr"), ""]
            for metric in cfg["stats"]["metrics"]:
                if ref not in models:
                    break
                st = pairwise_tests(per_split, metric, reference=ref, models=models, corrected_ttest=False)
                st.to_csv(pdir / f"stats_{metric}.csv", index=False)
                artifacts.append(pdir / f"stats_{metric}.csv")
            plot_by_month(per_split, fig_models, "recall", out / "fig_E3_recall_expanding.png",
                          "Полнота на следующем месяце (обучение на всех предыдущих)")
            artifacts.append(out / "fig_E3_recall_expanding.png")
        elif protocol == "random_kfold":
            summ = summarize(per_split, ["model"])
            summ.round(4).to_csv(pdir / "summary.csv")
            tables += ["## E7. Для сравнения: случайный стратифицированный K-fold (не GroupKFold)", "",
                       f"_Только оценка завышения метрик «обычным» протоколом. В среднем "
                       f"{info['test_group_seen_in_train_mean']:.1%} URL теста принадлежат доменам (eTLD+1), "
                       f"встречавшимся в обучении._", "",
                       md_table(summ, models, title=f"{cfg['protocols']['random_kfold']['n_splits']} фолдов, seed {cfg['seed']}"), ""]
            gkf_r0 = out / "gkf" / "per_split.csv"
            if gkf_r0.exists():
                g = pd.read_csv(gkf_r0)
                cmp = random_vs_gkf(per_split, g[g["repeat"] == 0], models)
                cmp.round(4).to_csv(pdir / "random_vs_gkf.csv", index=False)
                artifacts.append(pdir / "random_vs_gkf.csv")
                tables += ["**Завышение: случайный K-fold − GroupKFold (повтор 0), среднее по 5 фолдам**", "",
                           delta_md(cmp), ""]
        else:
            summ = summarize(per_split[per_split["test_month"] == "all"], ["model"])
            summ.round(4).to_csv(pdir / "summary.csv")
            train_end = cfg["protocols"]["temporal_fixed"]["train_end"]
            tables += [f"## E3b. Временное разбиение: обучение до {train_end} включительно", "",
                       md_table(summ, models, title="Весь тестовый период"), "",
                       month_table(per_split, models, "recall"), "", month_table(per_split, models, "fpr"), "",
                       month_table(per_split, models, "f1"), ""]
            plot_by_month(per_split, fig_models, "recall", out / "fig_E3_recall_fixed.png",
                          f"Полнота по месяцам после границы обучения ({train_end})")
            plot_by_month(per_split, fig_models, "fpr", out / "fig_E3_fpr_fixed.png",
                          f"FPR по месяцам после границы обучения ({train_end})")
            artifacts += [out / "fig_E3_recall_fixed.png", out / "fig_E3_fpr_fixed.png", pdir / "bootstrap.csv"]
        if sens_rows:
            sens_df = pd.DataFrame(sens_rows)
            sens_df.to_csv(pdir / "per_split_sensitivity.csv", index=False)
            tables += sensitivity_tables(per_split, sens_df, models, excluded, cfg, protocol, pdir)
            artifacts += [pdir / "per_split_sensitivity.csv", pdir / "summary_sensitivity.csv"]
        removed = sum(s.n_removed_overlap for s in splits)
        if protocol not in ("gkf", "random_kfold"):
            tables += [f"_Групповая изоляция: из теста удалено {removed} URL доменов, встречавшихся в обучении._", ""]
        (pdir / "tables.md").write_text("\n".join(tables) + "\n", encoding="utf-8")
        compose_tables(out, header)
        save_text(meta_path, json.dumps(meta, indent=2, ensure_ascii=False, default=str))
        if use_mlflow:
            log_mlflow(cfg, protocol, per_split, meta, artifacts + [out / "tables.md", meta_path])
        logger.info("%s done in %.0fs", protocol, time.monotonic() - t0)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paper 2 experiments: 11 models x (GroupKFold, temporal).")
    ap.add_argument("--config", type=Path, default=Path("configs/paper2.yaml"))
    ap.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=None)
    ap.add_argument("--models", nargs="+", choices=ALL_MODELS, default=None)
    ap.add_argument("--repeats", type=int, default=None, help="перекрыть protocols.gkf.repeats")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true", help="синтетический корпус: проверка конвейера, числа не значимы")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--exclude-deficit-platforms", action="store_true",
                    help="анализ чувствительности (вариант б): переобучение без платформ с охватом benign < порога; "
                         "каталог по умолчанию — <out_dir>_no_deficit")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    cfg = load_config(args.config if args.config and args.config.exists() else None)
    if args.smoke:
        from src.experiments.synthetic import write_corpus

        smoke_dir = Path("results/paper2_smoke")
        cfg["corpus"] = str(write_corpus(smoke_dir / "synthetic_corpus.parquet", phish_per_month=40))
        cfg["manifest"] = None
        cfg["out_dir"] = str(smoke_dir)
        cfg["name"] = "paper2_smoke"
        cfg["protocols"]["gkf"]["repeats"] = 2
    if args.models:
        cfg["models"] = args.models
    if args.repeats is not None:
        cfg["protocols"]["gkf"]["repeats"] = args.repeats
    if args.exclude_deficit_platforms:
        cfg["sensitivity"]["enabled"] = True
        cfg["sensitivity"]["exclude_from_corpus"] = True
        if not args.out:
            cfg["out_dir"] = f"{cfg['out_dir']}_no_deficit"
    if args.out:
        cfg["out_dir"] = str(args.out)
    protocols = args.protocols or [p for p in PROTOCOLS if p in cfg["protocols"] and p not in OPT_IN_PROTOCOLS]
    out = run(cfg, protocols, use_mlflow=not args.no_mlflow and bool(os.environ.get("PHISHDET_NO_MLFLOW") is None))
    print((out / "tables.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
