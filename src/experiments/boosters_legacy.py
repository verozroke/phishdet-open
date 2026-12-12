from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from src.data.domains import domain_info
from src.evaluation.metrics import METRICS, compute_metrics
from src.evaluation.splits import fold_fingerprint, iter_folds
from src.experiments.reproduce_legacy import load_legacy
from src.features.mode_a import extended_matrix
from src.models.baselines import soft_vote
from src.models.boosters import BOOSTERS

logger = logging.getLogger("experiments.boosters_legacy")

NIRM2_CLAIMED: dict[str, dict[str, float]] = {
    "XGBoost": {"f1": 0.7186, "recall": 0.6824, "precision": 0.7588, "fpr": 0.0137, "roc_auc": 0.9561},
    "LightGBM": {"f1": 0.7102, "recall": 0.6712, "precision": 0.7541, "fpr": 0.0140, "roc_auc": 0.9549},
    "CatBoost": {"f1": 0.7243, "recall": 0.6897, "precision": 0.7632, "fpr": 0.0133, "roc_auc": 0.9576},
}


def extended_for_legacy(df: pd.DataFrame, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_parquet(cache)
    hosts = [urlsplit(u).hostname or "" for u in df["url"]]
    platform = [domain_info(h).is_platform_hosted if h else False for h in hosts]
    X = extended_matrix(df["url"].tolist(), df["domain"].tolist(), platform)
    X.to_parquet(cache, index=False)
    return X


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=None)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--repro", type=Path, default=Path("results/reproduce_legacy"))
    ap.add_argument("--out", type=Path, default=Path("results/boosters_legacy"))
    ap.add_argument("--feature-sets", nargs="+", default=["legacy23", "extended"], choices=["legacy23", "extended"])
    ap.add_argument("--models", nargs="+", default=list(BOOSTERS), choices=list(BOOSTERS))
    ap.add_argument("--mlflow-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    df = load_legacy(args.data, None, 42)
    y = (df["label"] == "phishing").to_numpy(np.int8)
    folds_df = pd.read_parquet(args.repro / "folds.parquet")
    fold = folds_df["fold"].to_numpy()
    if not np.array_equal(folds_df["group"].to_numpy(), df["domain"].to_numpy()):
        raise RuntimeError("row order differs from reproduce_legacy folds")
    fp = fold_fingerprint(fold)
    logger.info("folds %s", fp[:16])

    feats = {"legacy23": pd.read_parquet(args.repro / "mode_a_legacy_features.parquet")}
    if "extended" in args.feature_sets:
        t = time.monotonic()
        feats["extended"] = extended_for_legacy(df, args.out / "mode_a_extended_features.parquet")
        logger.info("extended features %s in %.0fs", feats["extended"].shape, time.monotonic() - t)

    per_fold_path = args.out / "per_fold.csv"
    rows = pd.read_csv(per_fold_path).to_dict("records") if per_fold_path.exists() else []
    have = {(r["model"], r["features"], int(r["fold"])) for r in rows}
    prob_dir = args.out / "probs"
    prob_dir.mkdir(exist_ok=True)

    for k, tr, te in iter_folds(fold):
        tfidf_file = args.repro / "probs" / f"tfidf_fold{k}.npy"
        tfidf_p = np.load(tfidf_file) if tfidf_file.exists() else None
        for fs in args.feature_sets:
            X = feats[fs].fillna(0.0).to_numpy(np.float32)
            for name in args.models:
                if (name, fs, k) in have:
                    if tfidf_p is None or (f"Voting*[{name}+TFIDF]", fs, k) in have:
                        continue
                    cached = prob_dir / f"{name}_{fs}_fold{k}.npy"
                    prob = np.load(cached) if cached.exists() else BOOSTERS[name]().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                    m = compute_metrics(y[te], soft_vote(prob, tfidf_p), rule="ge")
                    rows.append({"model": f"Voting*[{name}+TFIDF]", "features": fs, "fold": k, **m, "fit_seconds": 0.0})
                    pd.DataFrame(rows).to_csv(per_fold_path, index=False)
                    continue
                t = time.monotonic()
                prob = BOOSTERS[name]().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                np.save(prob_dir / f"{name}_{fs}_fold{k}.npy", prob)
                variants = [(name, prob, "gt")]
                if tfidf_p is not None:
                    variants.append((f"Voting*[{name}+TFIDF]", soft_vote(prob, tfidf_p), "ge"))
                for model, p, rule in variants:
                    m = compute_metrics(y[te], p, rule=rule)  # type: ignore[arg-type]
                    rows.append({"model": model, "features": fs, "fold": k, **m,
                                 "fit_seconds": round(time.monotonic() - t, 1)})
                    logger.info("%-26s %-8s fold %d F1=%.4f P=%.4f R=%.4f FPR=%.4f AUC=%.4f", model, fs, k,
                                m["f1"], m["precision"], m["recall"], m["fpr"], m["roc_auc"])
                pd.DataFrame(rows).to_csv(per_fold_path, index=False)

    per_fold = pd.DataFrame(rows)
    summary = per_fold.groupby(["model", "features"])[list(METRICS)].agg(["mean", "std"]).round(4)
    summary.to_csv(args.out / "summary.csv")

    lines = ["| Модель | Признаки | F1 | Precision | Recall | FPR | ROC-AUC | MCC |", "|---|---|---|---|---|---|---|---|"]
    for (model, fs), r in summary.iterrows():
        cells = [f"{r[(m, 'mean')]:.4f} ± {r[(m, 'std')]:.4f}" for m in METRICS]
        f1, prec, rec, fpr, auc, mcc = cells
        lines.append(f"| {model} | {fs} | {f1} | {prec} | {rec} | {fpr} | {auc} | {mcc} |")
    lines += ["", "**Сравнение с «preliminary» значениями НИРМ №2 (legacy23 — ближайший аналог):**", "",
              "| Модель | Метрика | НИРМ №2 (не измерено) | Измерено (legacy23) | Измерено (extended) |", "|---|---|---|---|---|"]
    for name, claimed in NIRM2_CLAIMED.items():
        for m, v in claimed.items():
            a = summary.loc[(name, "legacy23"), (m, "mean")] if (name, "legacy23") in summary.index else float("nan")
            b = summary.loc[(name, "extended"), (m, "mean")] if (name, "extended") in summary.index else float("nan")
            lines.append(f"| {name} | {m} | {v:.4f} | {a:.4f} | {b:.4f} |")
    md = "\n".join(lines)
    (args.out / "boosters_summary.md").write_text(md + "\n", encoding="utf-8")
    (args.out / "meta.json").write_text(json.dumps({"fold_fingerprint": fp, "rows": int(len(df))}, indent=2))

    import mlflow

    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment("phase1_boosters_legacy")
    with mlflow.start_run(run_name="boosters_legacy_v1"):
        mlflow.log_params({"fold_fingerprint": fp[:16], "tuning": "none (library defaults)"})
        for (model, fs), part in per_fold.groupby(["model", "features"]):
            with mlflow.start_run(run_name=f"{model}|{fs}", nested=True):
                for r in part.itertuples():
                    for m in METRICS:
                        mlflow.log_metric(m, float(getattr(r, m)), step=int(r.fold))
        mlflow.log_artifact(str(args.out / "boosters_summary.md"))
    logger.info("\n%s", md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
