from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import METRICS, ThresholdRule, compute_metrics
from src.evaluation.splits import assert_group_disjoint, group_kfold_assignment, iter_folds, save_folds
from src.features.mode_a import LEGACY_FEATURES, legacy_matrix
from src.models.baselines import MODE_A_MODELS, SEED, TFIDF_PARAMS, random_forest, soft_vote, stacking_ab, tfidf_lr

logger = logging.getLogger("experiments.reproduce_legacy")

PUBLISHED: dict[str, dict[str, tuple[float, float]]] = {
    "DecisionTree": {"f1": (0.5758, 0.0258), "precision": (0.5380, 0.0413), "recall": (0.6207, 0.0056),
                     "fpr": (0.0394, 0.0078), "roc_auc": (0.7374, 0.0078), "mcc": (0.5442, 0.0275)},
    "RandomForest": {"f1": (0.6847, 0.0071), "precision": (0.7398, 0.0159), "recall": (0.6375, 0.0095),
                     "fpr": (0.0164, 0.0016), "roc_auc": (0.9496, 0.0026), "mcc": (0.6657, 0.0079)},
    "GradientBoosting": {"f1": (0.5500, 0.0150), "precision": (0.8460, 0.0107), "recall": (0.4075, 0.0153),
                         "fpr": (0.0054, 0.0004), "roc_auc": (0.9434, 0.0038), "mcc": (0.5687, 0.0127)},
    "TFIDF_LR": {"f1": (0.7350, 0.0323), "precision": (0.6219, 0.0473), "recall": (0.9008, 0.0082),
                 "fpr": (0.0406, 0.0085), "roc_auc": (0.9790, 0.0022), "mcc": (0.7267, 0.0309)},
    "Voting_soft": {"f1": (0.8377, 0.0264), "precision": (0.8115, 0.0453), "recall": (0.8666, 0.0057),
                    "fpr": (0.0149, 0.0046), "roc_auc": (0.9839, 0.0022), "mcc": (0.8261, 0.0279)},
    "Stacking": {"f1": (0.7309, 0.0342), "precision": (0.5979, 0.0456), "recall": (0.9428, 0.0019),
                 "fpr": (0.0469, 0.0093), "roc_auc": (0.9841, 0.0022), "mcc": (0.7289, 0.0320)},
}
RULE: dict[str, ThresholdRule] = {"DecisionTree": "gt", "RandomForest": "gt", "GradientBoosting": "gt",
                                  "TFIDF_LR": "gt", "Voting_soft": "ge", "Stacking": "ge"}
ALL_MODELS = ("DecisionTree", "RandomForest", "GradientBoosting", "TFIDF_LR", "Voting_soft", "Stacking")


def load_legacy(path: Path, sample_frac: float | None, seed: int, *, with_features: bool = True) -> pd.DataFrame:
    cols = ["url", "label", "domain", *(LEGACY_FEATURES if with_features else ())]
    df = pd.read_csv(path, usecols=cols,
                     dtype={"url": str, "label": str, "domain": str}, keep_default_na=False)
    df["label"] = df["label"].str.strip().str.lower()
    df["domain"] = df["domain"].str.strip().str.lower()
    df = df[(df["domain"] != "") & df["label"].isin(["benign", "phishing"])].reset_index(drop=True)
    if sample_frac:
        keep = pd.Series(df["domain"].unique()).sample(frac=sample_frac, random_state=seed)
        df = df[df["domain"].isin(set(keep))].reset_index(drop=True)
    return df


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize(per_fold: pd.DataFrame) -> pd.DataFrame:
    return per_fold.groupby("model")[list(METRICS)].agg(["mean", "std"])


def comparison_markdown(summary: pd.DataFrame) -> str:
    lines = ["| Модель | Метрика | Опубликовано | Воспроизведено | Δ | Δ / σ_pub |", "|---|---|---|---|---|---|"]
    for model in ALL_MODELS:
        if model not in summary.index:
            continue
        for m in METRICS:
            pm, ps = PUBLISHED[model][m]
            rm, rs = summary.loc[model, (m, "mean")], summary.loc[model, (m, "std")]
            z = (rm - pm) / ps if ps else float("nan")
            lines.append(f"| {model} | {m} | {pm:.4f} ± {ps:.4f} | {rm:.4f} ± {rs:.4f} | {rm - pm:+.4f} | {z:+.2f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Reproduce IEEE SIST 2026 results on legacy_v1.")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/reproduce_legacy"))
    ap.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=ALL_MODELS)
    ap.add_argument("--sample-frac", type=float, default=None, help="доля доменов (smoke-прогон)")
    ap.add_argument("--mlflow-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    import mlflow

    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment("phase1_reproduce_legacy" + ("_smoke" if args.sample_frac else ""))

    t0 = time.monotonic()
    feat_cache = args.out / "mode_a_legacy_features.parquet"
    lean = feat_cache.exists() and not args.sample_frac
    df = load_legacy(args.data, args.sample_frac, args.seed, with_features=not lean)
    y = (df["label"] == "phishing").to_numpy(np.int8)
    groups = df["domain"].to_numpy()
    logger.info("rows=%d phishing=%d groups=%d (%.0fs)", len(df), y.sum(), len(np.unique(groups)), time.monotonic() - t0)

    if lean:
        Xa_df = pd.read_parquet(feat_cache)
    else:
        Xa_df = legacy_matrix(df["url"].tolist())
        if not args.sample_frac:
            Xa_df.to_parquet(feat_cache, index=False)
    meta_path = args.out / "meta.json"
    if lean:
        parity_mismatch = json.loads(meta_path.read_text()).get("mode_a_parity_mismatch_rows") if meta_path.exists() else None
        old = None
    else:
        old = df[list(LEGACY_FEATURES)].apply(pd.to_numeric, errors="coerce").to_numpy()
        parity_mismatch = int((~np.isclose(Xa_df.to_numpy(), old, atol=1e-12, equal_nan=True)).any(axis=1).sum())
    logger.info("Mode A parity vs legacy table: %s mismatching rows of %d", parity_mismatch, len(df))
    Xa = Xa_df.fillna(0.0).to_numpy()
    del Xa_df, old
    df = df[["url", "label", "domain"]]
    urls = df["url"].to_numpy()

    fold = group_kfold_assignment(groups, n_splits=5, seed=args.seed)
    assert_group_disjoint(groups, fold)
    fingerprint = save_folds(args.out / "folds.parquet", fold, groups)
    logger.info("folds: %s  test sizes=%s", fingerprint[:16], np.bincount(fold).tolist())

    per_fold_path = args.out / "per_fold.csv"
    done = pd.read_csv(per_fold_path) if per_fold_path.exists() else pd.DataFrame(columns=["model", "fold"])
    rows: list[dict[str, object]] = done.to_dict("records")
    have = {(r["model"], int(r["fold"])) for r in rows}
    prob_dir = args.out / "probs"
    prob_dir.mkdir(exist_ok=True)

    def record(model: str, k: int, y_true: np.ndarray, prob: np.ndarray, fit_s: float) -> None:
        m = compute_metrics(y_true, prob, rule=RULE[model])
        rows.append({"model": model, "fold": k, **m, "fit_seconds": round(fit_s, 2)})
        pd.DataFrame(rows).to_csv(per_fold_path, index=False)
        logger.info("%-16s fold %d  F1=%.4f P=%.4f R=%.4f FPR=%.4f AUC=%.4f (%.0fs)",
                    model, k, m["f1"], m["precision"], m["recall"], m["fpr"], m["roc_auc"], fit_s)

    for k, tr, te in iter_folds(fold):
        for model in args.models:
            if (model, k) in have:
                continue
            t = time.monotonic()
            if model in MODE_A_MODELS:
                clf = MODE_A_MODELS[model]()
                prob = clf.fit(Xa[tr], y[tr]).predict_proba(Xa[te])[:, 1]
                if model == "RandomForest":
                    np.save(prob_dir / f"rf_fold{k}.npy", prob)
            elif model == "TFIDF_LR":
                prob = tfidf_lr(args.seed).fit(urls[tr], y[tr]).predict_proba(urls[te])[:, 1]
                np.save(prob_dir / f"tfidf_fold{k}.npy", prob)
            elif model == "Voting_soft":
                rf_p, tf_p = prob_dir / f"rf_fold{k}.npy", prob_dir / f"tfidf_fold{k}.npy"
                p_a = np.load(rf_p) if rf_p.exists() else random_forest(args.seed).fit(Xa[tr], y[tr]).predict_proba(Xa[te])[:, 1]
                p_b = np.load(tf_p) if tf_p.exists() else tfidf_lr(args.seed).fit(urls[tr], y[tr]).predict_proba(urls[te])[:, 1]
                prob = soft_vote(p_a, p_b)
            else:
                rf_p, tf_p = prob_dir / f"rf_fold{k}.npy", prob_dir / f"tfidf_fold{k}.npy"
                res = stacking_ab(Xa[tr], urls[tr], y[tr], groups[tr], Xa[te], urls[te], seed=args.seed,
                                  test_prob_a=np.load(rf_p) if rf_p.exists() else None,
                                  test_prob_b=np.load(tf_p) if tf_p.exists() else None)
                np.save(prob_dir / f"stacking_oof_fold{k}.npy", res.oof_train.astype(np.float32))
                logger.info("Stacking meta coef fold %d: %s", k, np.round(res.meta_coef, 4).tolist())
                prob = res.prob
            record(model, k, y[te], prob, time.monotonic() - t)

    per_fold = pd.DataFrame(rows)
    summary = summarize(per_fold)
    summary.round(4).to_csv(args.out / "summary.csv")
    md = comparison_markdown(summary)
    (args.out / "reproduced_vs_published.md").write_text(md + "\n", encoding="utf-8")
    meta = {"rows": int(len(df)), "phishing": int(y.sum()), "groups": int(len(np.unique(groups))),
            "fold_fingerprint": fingerprint, "mode_a_parity_mismatch_rows": parity_mismatch,
            "data_sha256": sha256_file(args.data), "sample_frac": args.sample_frac, "seed": args.seed,
            "tfidf_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in TFIDF_PARAMS.items()}}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))

    with mlflow.start_run(run_name="reproduce_legacy_v1"):
        mlflow.log_params({"fold_fingerprint": fingerprint[:16], "data_sha256": meta["data_sha256"][:16],
                           "rows": meta["rows"], "seed": args.seed, "sample_frac": args.sample_frac})
        for model, part in per_fold.groupby("model"):
            with mlflow.start_run(run_name=str(model), nested=True):
                mlflow.log_param("threshold_rule", RULE[str(model)])
                for r in part.itertuples():
                    for m in METRICS:
                        mlflow.log_metric(m, float(getattr(r, m)), step=int(r.fold))
                for m in METRICS:
                    mlflow.log_metric(f"{m}_mean", float(summary.loc[model, (m, "mean")]))
                    mlflow.log_metric(f"{m}_std", float(summary.loc[model, (m, "std")]))
        mlflow.log_artifact(str(args.out / "reproduced_vs_published.md"))
        mlflow.log_artifact(str(args.out / "meta.json"))
    logger.info("done in %.0fs\n%s", time.monotonic() - t0, md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
