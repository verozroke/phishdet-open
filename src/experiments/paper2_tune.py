from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.analysis.paper2_threshold import crossfit_stacking, metrics_at, threshold_at_fpr
from src.evaluation.metrics import compute_metrics_ext
from src.evaluation.splits import group_kfold_assignment, iter_folds
from src.evaluation.stats import corrected_resampled_ttest, paired_group_bootstrap
from src.experiments import paper2
from src.models.baselines import meta_lr, soft_vote
from src.models.zoo import EnsembleSpec

logger = logging.getLogger(__name__)

TUNED = "CatBoost_tuned"
COMPARED: tuple[tuple[str, str], ...] = (("CatBoost", TUNED), ("Voting*", "Voting*_tuned"),
                                         ("Stacking*", "Stacking*_tuned"))
MAIN_ALPHA = 0.01


@dataclass(frozen=True)
class SearchSpace:

    depth: tuple[int, int] = (4, 8)
    learning_rate: tuple[float, float] = (0.02, 0.3)
    iterations: tuple[int, int, int] = (300, 1500, 100)
    l2_leaf_reg: tuple[float, float] = (1.0, 10.0)
    random_strength: tuple[float, float] = (0.1, 10.0)
    bagging_temperature: tuple[float, float] = (0.0, 1.0)


def suggest_params(trial: Any, space: SearchSpace = SearchSpace()) -> dict[str, Any]:
    return {
        "depth": trial.suggest_int("depth", *space.depth),
        "learning_rate": trial.suggest_float("learning_rate", *space.learning_rate, log=True),
        "iterations": trial.suggest_int("iterations", space.iterations[0], space.iterations[1],
                                        step=space.iterations[2]),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", *space.l2_leaf_reg, log=True),
        "random_strength": trial.suggest_float("random_strength", *space.random_strength, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", *space.bagging_temperature),
    }


def make_catboost(params: dict[str, Any], *, seed: int, threads: int) -> Any:
    from catboost import CatBoostClassifier

    return CatBoostClassifier(**params, random_seed=seed, thread_count=threads, verbose=0,
                              allow_writing_files=False)


def inner_oof(params: dict[str, Any], X: np.ndarray, y: np.ndarray, inner_fold: np.ndarray, *,
              seed: int, threads: int) -> np.ndarray:
    oof = np.full(len(y), np.nan)
    for _, tr, va in iter_folds(inner_fold):
        oof[va] = make_catboost(params, seed=seed, threads=threads).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    if np.isnan(oof).any():
        raise RuntimeError("inner folds left rows without OOF prediction")
    return oof


def oof_logloss(y: np.ndarray, oof: np.ndarray) -> float:
    return float(log_loss(y, np.clip(oof, 1e-7, 1 - 1e-7), labels=[0, 1]))


def tune_split(study_name: str, storage: str, X: np.ndarray, y: np.ndarray, inner_fold: np.ndarray, *,
               n_trials: int, seed: int, threads: int, space: SearchSpace = SearchSpace(),
               n_startup_trials: int = 10) -> Any:
    import optuna

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup_trials)
    study = optuna.create_study(study_name=study_name, storage=storage, direction="minimize", sampler=sampler,
                                load_if_exists=True)
    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    left = max(0, n_trials - done)

    def objective(trial: Any) -> float:
        params = suggest_params(trial, space)
        t = time.monotonic()
        val = oof_logloss(y, inner_oof(params, X, y, inner_fold, seed=seed, threads=threads))
        trial.set_user_attr("seconds", round(time.monotonic() - t, 1))
        logger.info("%s trial %d: logloss=%.5f (%.0fs) %s", study_name, trial.number, val,
                    time.monotonic() - t, json.dumps(params))
        return val

    if left:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study.optimize(objective, n_trials=left, n_jobs=1, catch=())
    return study


def tuned_ensembles(cat_test: np.ndarray, cat_oof: np.ndarray, tfidf_test: np.ndarray, tfidf_oof: np.ndarray,
                    y_train: np.ndarray, *, seed: int) -> dict[str, np.ndarray]:
    meta = meta_lr(seed).fit(np.column_stack([cat_oof, tfidf_oof]), y_train)
    return {"Voting*_tuned": soft_vote(cat_test, tfidf_test, weights=(0.5, 0.5)),
            "Stacking*_tuned": meta.predict_proba(np.column_stack([cat_test, tfidf_test]))[:, 1]}


def train_side_scores(oof: dict[str, np.ndarray], y_train: np.ndarray, inner_fold: np.ndarray, *,
                      seed: int) -> dict[str, np.ndarray]:
    out = {"CatBoost": oof["CatBoost"], TUNED: oof[TUNED],
           "Voting*": soft_vote(oof["CatBoost"], oof["TFIDF_LR"]),
           "Voting*_tuned": soft_vote(oof[TUNED], oof["TFIDF_LR"])}
    for name, branch in (("Stacking*", "CatBoost"), ("Stacking*_tuned", TUNED)):
        spec = EnsembleSpec(name, "stacking", branch)
        out[name] = crossfit_stacking(spec, oof, y_train, inner_fold, seed=seed)
    return out


def split_metrics(split: paper2.Split, probs: dict[str, np.ndarray], train_scores: dict[str, np.ndarray],
                  y: np.ndarray, months: np.ndarray, *, threshold: float = 0.5,
                  alpha: float = MAIN_ALPHA) -> list[dict[str, Any]]:
    te = split.test
    ytr = y[split.train]
    parts: list[tuple[str, np.ndarray]] = [("all", np.arange(len(te)))]
    if split.per_month:
        parts += [(m, np.flatnonzero(months[te] == m)) for m in sorted(set(months[te]))]
    rows = []
    for model, p in probs.items():
        t_alpha = threshold_at_fpr(train_scores[model][ytr == 0], alpha)
        for tag, sel in parts:
            yt = y[te][sel]
            m = compute_metrics_ext(yt, p[sel], threshold=threshold, rule="ge")
            op = metrics_at(yt, p[sel], t_alpha)
            rows.append({"protocol": split.protocol, "split_id": split.split_id, "test_month": tag, "model": model,
                         **{k: m[k] for k in ("f1", "precision", "recall", "fpr", "roc_auc", "mcc", "pr_auc",
                                              "tpr_at_fpr_1pct")},
                         "op_threshold": t_alpha, "op_recall": op["recall"], "op_fpr": op["fpr"], "op_f1": op["f1"],
                         "n_train": int(len(split.train)), "n_test": int(len(sel)), "n_test_phish": int(yt.sum())})
    return rows


def compare_gkf(rows: pd.DataFrame, metrics: Sequence[str] = ("f1", "recall", "fpr", "roc_auc", "op_recall",
                                                              "op_fpr")) -> pd.DataFrame:
    g = rows[(rows["protocol"] == "gkf") & (rows["test_month"] == "all")]
    out = []
    for base, tuned in COMPARED:
        a = g[g["model"] == tuned].set_index("split_id")
        b = g[g["model"] == base].set_index("split_id")
        idx = a.index.intersection(b.index)
        if len(idx) < 2:
            continue
        for m in metrics:
            d = (a.loc[idx, m] - b.loc[idx, m]).to_numpy()
            res = corrected_resampled_ttest(d, float(a.loc[idx, "n_train"].mean()), float(a.loc[idx, "n_test"].mean()))
            better = d < 0 if m in ("fpr", "op_fpr") else d > 0
            out.append({"base": base, "tuned": tuned, "metric": m, "n_pairs": int(len(d)),
                        "mean_base": float(b.loc[idx, m].mean()), "mean_tuned": float(a.loc[idx, m].mean()),
                        "mean_diff": float(d.mean()), "tuned_better": int(better.sum()), "p_nb": res.p})
    return pd.DataFrame(out)


def compare_e3b(probs: dict[str, np.ndarray], y: np.ndarray, groups: np.ndarray, split: paper2.Split, *,
                n_boot: int, seed: int) -> pd.DataFrame:
    te = split.test
    out = []
    for base, tuned in COMPARED:
        res = paired_group_bootstrap(y[te], probs[tuned], probs[base], groups[te], metrics=("f1", "recall", "fpr"),
                                     n_boot=n_boot, seed=seed)
        for m, r in res.items():
            out.append({"base": base, "tuned": tuned, "metric": m, "diff": r.diff, "ci_low": r.ci_low,
                        "ci_high": r.ci_high, "p": r.p})
    return pd.DataFrame(out)


def select_splits(splits: list[paper2.Split], only: Sequence[str] | None) -> list[paper2.Split]:
    keep = [s for s in splits if s.protocol != "gkf" or s.repeat == 0]
    if only:
        keep = [s for s in keep if s.split_id in set(only)]
    return keep


def _save_npy(path: Path, arr: np.ndarray) -> None:
    paper2.save_npy(path, np.asarray(arr, dtype=np.float64))


def run_split(split: paper2.Split, *, Xa: np.ndarray, y: np.ndarray, groups: np.ndarray, cfg: dict[str, Any],
              out: Path, n_trials: int, threads: int, space: SearchSpace) -> dict[str, np.ndarray]:
    seed = int(cfg["seed"])
    cache = Path(cfg["out_dir"]) / split.protocol / "probs" / split.split_id
    if not np.array_equal(np.load(cache / "test_idx.npy"), split.test):
        raise RuntimeError(f"{split.split_id}: paper2 cache test indices differ from the split")
    d = out / split.protocol / split.split_id
    d.mkdir(parents=True, exist_ok=True)
    tr, te = split.train, split.test
    inner = group_kfold_assignment(groups[tr], n_splits=int(cfg["stacking_inner_splits"]), seed=seed)
    base = {m: np.load(cache / f"{paper2._fname(m)}.npy") for m in ("CatBoost", "TFIDF_LR", "Voting*", "Stacking*")}
    oof = {m: np.load(cache / f"oof_{paper2._fname(m)}.npy") for m in ("CatBoost", "TFIDF_LR")}
    for m, a in oof.items():
        if len(a) != len(tr):
            raise RuntimeError(f"{split.split_id}: oof_{m} has {len(a)} rows, train has {len(tr)}")

    final_test, final_oof = d / f"{TUNED}.npy", d / f"oof_{TUNED}.npy"
    params_file = d / "best_params.json"
    if not (final_test.exists() and final_oof.exists() and params_file.exists()):
        storage = f"sqlite:///{(out / 'optuna.db').resolve()}"
        study = tune_split(f"{split.protocol}__{split.split_id}", storage, Xa[tr], y[tr], inner,
                           n_trials=n_trials, seed=seed, threads=threads, space=space)
        best = study.best_trial
        params = dict(best.params)
        t = time.monotonic()
        cat_oof = inner_oof(params, Xa[tr], y[tr], inner, seed=seed, threads=threads)
        if not np.isclose(oof_logloss(y[tr], cat_oof), best.value, rtol=0, atol=1e-6):
            logger.warning("%s: recomputed OOF log-loss %.6f differs from trial %.6f (non-deterministic threads?)",
                           split.split_id, oof_logloss(y[tr], cat_oof), best.value)
        cat_test = make_catboost(params, seed=seed, threads=threads).fit(Xa[tr], y[tr]).predict_proba(Xa[te])[:, 1]
        _save_npy(final_oof, cat_oof)
        _save_npy(final_test, cat_test)
        paper2.save_text(params_file, json.dumps(
            {"params": params, "oof_logloss": best.value, "trial": best.number,
             "n_trials_complete": len([x for x in study.trials if x.state.name == "COMPLETE"]),
             "default_oof_logloss": oof_logloss(y[tr], oof["CatBoost"]),
             "final_fit_seconds": round(time.monotonic() - t, 1)}, indent=1))
    probs = {**base, TUNED: np.load(final_test)}
    oof[TUNED] = np.load(final_oof)
    probs.update(tuned_ensembles(probs[TUNED], oof[TUNED], base["TFIDF_LR"], oof["TFIDF_LR"], y[tr], seed=seed))
    for m in ("Voting*_tuned", "Stacking*_tuned"):
        _save_npy(d / f"{paper2._fname(m)}.npy", probs[m])
    return probs


def run(cfg: dict[str, Any], out: Path, *, protocols: Sequence[str] = ("gkf", "temporal_fixed"),
        only: Sequence[str] | None = None, n_trials: int = 50, threads: int | None = None,
        n_boot: int = 1000, space: SearchSpace = SearchSpace()) -> dict[str, Any]:
    import catboost
    import optuna

    threads = threads or (os.cpu_count() or 1)
    df = paper2.load_corpus(Path(cfg["corpus"]))
    y = df["label"].to_numpy(np.int8)
    groups = df[cfg["group_col"]].astype(str).to_numpy()
    months = df["month"].to_numpy().astype(str)
    Xa = paper2.mode_a_matrix(df, cfg["feature_set"], Path(cfg["out_dir"]) / "cache")
    out.mkdir(parents=True, exist_ok=True)
    meta = {"experiment": "E4", "model": "CatBoost (Mode A)", "objective": "OOF log-loss, inner GroupKFold",
            "n_trials": n_trials, "sampler": "TPESampler(seed, n_startup_trials=10)", "seed": int(cfg["seed"]),
            "threads": threads, "search_space": asdict(space), "inner_splits": int(cfg["stacking_inner_splits"]),
            "group_col": cfg["group_col"], "corpus_sha256": paper2.sha256_file(Path(cfg["corpus"])),
            "versions": {"python": sys.version.split()[0], "catboost": catboost.__version__,
                         "optuna": optuna.__version__}, "platform": platform.platform(), "splits": []}
    scratch = out / "_splits"
    rows: list[dict[str, Any]] = []
    boot: pd.DataFrame | None = None
    for proto in protocols:
        splits, _ = paper2.make_splits(proto, df, cfg, scratch)
        for s in select_splits(splits, only):
            t = time.monotonic()
            probs = run_split(s, Xa=Xa, y=y, groups=groups, cfg=cfg, out=out, n_trials=n_trials,
                              threads=threads, space=space)
            ytr = y[s.train]
            inner = group_kfold_assignment(groups[s.train], n_splits=int(cfg["stacking_inner_splits"]),
                                           seed=int(cfg["seed"]))
            cache = Path(cfg["out_dir"]) / proto / "probs" / s.split_id
            oof = {m: np.load(cache / f"oof_{paper2._fname(m)}.npy") for m in ("CatBoost", "TFIDF_LR")}
            oof[TUNED] = np.load(out / proto / s.split_id / f"oof_{TUNED}.npy")
            scores = train_side_scores(oof, ytr, inner, seed=int(cfg["seed"]))
            keep = {m: probs[m] for m in ("CatBoost", TUNED, "Voting*", "Voting*_tuned", "Stacking*",
                                          "Stacking*_tuned")}
            rows += split_metrics(s, keep, scores, y, months)
            if proto == "temporal_fixed":
                boot = compare_e3b(keep, y, groups, s, n_boot=n_boot, seed=int(cfg["seed"]))
            meta["splits"].append({"protocol": proto, "split_id": s.split_id, "seconds": round(time.monotonic() - t)})
            logger.info("%s %s done in %.0fs", proto, s.split_id, time.monotonic() - t)
    for f in sorted(scratch.rglob("*"), reverse=True):
        f.unlink() if f.is_file() else f.rmdir()
    if scratch.exists():
        scratch.rmdir()
    per_split = pd.DataFrame(rows)
    per_split.to_csv(out / "per_split.csv", index=False)
    summary = per_split.groupby(["protocol", "test_month", "model"], sort=False).mean(numeric_only=True)
    summary.reset_index().to_csv(out / "summary.csv", index=False)
    cmp = compare_gkf(per_split)
    if not cmp.empty:
        cmp.to_csv(out / "compare_gkf.csv", index=False)
    if boot is not None:
        boot.to_csv(out / "compare_e3b.csv", index=False)
    params = {f"{s['protocol']}/{s['split_id']}": json.loads(
        (out / s["protocol"] / s["split_id"] / "best_params.json").read_text()) for s in meta["splits"]}
    (out / "best_params.json").write_text(json.dumps(params, indent=1), encoding="utf-8")
    (out / "tables.md").write_text(tables_md(summary.reset_index(), cmp, boot, params), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


def tables_md(summary: pd.DataFrame, cmp: pd.DataFrame, boot: pd.DataFrame | None,
              params: dict[str, Any]) -> str:
    lines = ["# E4. CatBoost после подбора гиперпараметров (Optuna, вложенные групповые фолды)", "",
             "_Цель подбора — OOF log-loss на обучающей части; тест разбиения в подборе не участвует. "
             "«Рабочая точка» — порог при FPR 1 %, выбранный на обучающей части (как в E6)._", ""]
    for proto, title in (("gkf", "GroupKFold, повтор 0 (5 фолдов)"), ("temporal_fixed", "E3b (тест 06–09)")):
        s = summary[(summary["protocol"] == proto) & (summary["test_month"] == "all")]
        if s.empty:
            continue
        lines += [f"## {title}", "", "| Модель | F1 | Recall | FPR | ROC-AUC | TPR@FPR 1 % | Полнота при FPR 1 % "
                  "(порог по обучению) | FPR теста при нём |", "|---|---|---|---|---|---|---|---|"]
        for _, r in s.iterrows():
            lines.append(f"| {r['model']} | {r['f1']:.4f} | {r['recall']:.4f} | {r['fpr']:.4f} | {r['roc_auc']:.4f} | "
                         f"{r['tpr_at_fpr_1pct']:.4f} | {r['op_recall']:.4f} | {r['op_fpr']:.4f} |")
        lines.append("")
    if not cmp.empty:
        lines += ["## После подбора − по умолчанию (GroupKFold r0; t-тест Nadeau–Bengio по 5 фолдам)", "",
                  "| Сравнение | Метрика | По умолч. | После | Δ | Лучше на фолдах | p_NB |", "|---|---|---|---|---|---|---|"]
        for _, r in cmp.iterrows():
            lines.append(f"| {r['tuned']} − {r['base']} | {r['metric']} | {r['mean_base']:.4f} | {r['mean_tuned']:.4f} | "
                         f"{r['mean_diff']:+.4f} | {r['tuned_better']}/{r['n_pairs']} | {r['p_nb']:.4f} |")
        lines.append("")
    if boot is not None and not boot.empty:
        lines += ["## E3b: парный групповой бутстреп (после − до, порог 0,5)", "",
                  "| Сравнение | Метрика | Δ | 95 % ДИ | p |", "|---|---|---|---|---|"]
        for _, r in boot.iterrows():
            lines.append(f"| {r['tuned']} − {r['base']} | {r['metric']} | {r['diff']:+.4f} | "
                         f"[{r['ci_low']:+.4f}; {r['ci_high']:+.4f}] | {r['p']:.4f} |")
        lines.append("")
    lines += ["## Лучшие параметры", "", "| Разбиение | OOF log-loss (по умолч. → после) | Параметры |", "|---|---|---|"]
    for k, v in params.items():
        lines.append(f"| {k} | {v['default_oof_logloss']:.5f} → {v['oof_logloss']:.5f} | `{json.dumps(v['params'])}` |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=None)
    ap.add_argument("--config", type=Path, default=Path("configs/paper2.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results/paper2_e4"))
    ap.add_argument("--protocols", nargs="+", default=["gkf", "temporal_fixed"], choices=["gkf", "temporal_fixed"])
    ap.add_argument("--splits", nargs="*", default=None, help="только эти split_id (например r0_f0)")
    ap.add_argument("--n-trials", type=int, default=50)
    ap.add_argument("--threads", type=int, default=None, help="потоков CatBoost (по умолчанию — все ядра)")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    meta = run(paper2.load_config(args.config), args.out, protocols=args.protocols, only=args.splits,
               n_trials=args.n_trials, threads=args.threads, n_boot=args.n_boot)
    logger.info("E4 done: %d splits", len(meta["splits"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
