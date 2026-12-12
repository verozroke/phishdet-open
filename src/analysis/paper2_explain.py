from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

SEED = 42
THRESHOLD = 0.5
ERROR_MODELS: tuple[str, ...] = ("CatBoost", "TFIDF_LR", "Voting_star", "Stacking_star")


def oriented_auc(y: np.ndarray, x: np.ndarray) -> tuple[float, int]:
    if np.unique(x).size < 2:
        return 0.5, 0
    auc = float(roc_auc_score(y, x))
    return (auc, 1) if auc >= 0.5 else (1.0 - auc, -1)


def univariate_table(X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    rows = []
    for col in X.columns:
        auc, direction = oriented_auc(y, X[col].to_numpy())
        rows.append({"feature": col, "auc": auc, "direction": direction,
                     "mean_phishing": float(X.loc[y == 1, col].mean()),
                     "mean_benign": float(X.loc[y == 0, col].mean())})
    return pd.DataFrame(rows).sort_values("auc", ascending=False, ignore_index=True)


def shap_direction(values: np.ndarray, shap: np.ndarray) -> float:
    if np.unique(values).size < 2 or np.unique(shap).size < 2:
        return 0.0
    return float(pd.Series(values).rank().corr(pd.Series(shap).rank()))


def group_metrics(y: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    pos, neg = mask & (y == 1), mask & (y == 0)
    return {"n_phishing": int(pos.sum()), "n_benign": int(neg.sum()),
            "recall": float(pred[pos].mean()) if pos.any() else float("nan"),
            "fpr": float(pred[neg].mean()) if neg.any() else float("nan"),
            "n_missed": int((~pred[pos].astype(bool)).sum()), "n_false_pos": int(pred[neg].astype(bool).sum())}


def subgroups(df: pd.DataFrame, X: pd.DataFrame) -> dict[str, np.ndarray]:
    tld = df["host"].str.rsplit(".", n=1).str[-1]
    benign_tlds = set(tld[df["label"] == 0])
    https = df["url_canonical"].str.startswith("https://")
    plat = X["is_platform_hosted"].to_numpy() > 0
    home = X["is_homepage"].to_numpy() > 0
    brand = (X[["brand_in_subdomain", "brand_in_path", "brand_in_registered"]].to_numpy() > 0).any(axis=1)
    out = {
        "all": np.ones(len(df), dtype=bool),
        "platform_hosted": plat, "own_domain": ~plat,
        "homepage": home, "deep_page": ~home,
        "brand_token": brand, "no_brand_token": ~brand,
        "https": https.to_numpy(), "http": ~https.to_numpy(),
        "tld_seen_in_benign": tld.isin(benign_tlds).to_numpy(),
        "tld_absent_in_benign": (~tld.isin(benign_tlds)).to_numpy(),
        "subdomain_levels_ge2": X["n_subdomain_levels"].to_numpy() >= 2,
        "url_length_ge100": X["url_length"].to_numpy() >= 100,
        "own_https_no_brand": ~plat & https.to_numpy() & ~brand,
        "platform_or_brand": plat | brand,
    }
    for name in ("com", "xyz", "top", "app", "dev", "io", "ru", "cn"):
        out[f"tld_{name}"] = (tld == name).to_numpy()
    return out


def tfidf_top_ngrams(pipe: object, k: int = 30) -> pd.DataFrame:
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]  # type: ignore[attr-defined]
    names = np.asarray(vec.get_feature_names_out())
    coef = clf.coef_.ravel()
    order = np.argsort(coef)
    rows = [{"side": "phishing", "rank": i + 1, "ngram": names[j], "coef": float(coef[j])}
            for i, j in enumerate(order[::-1][:k])]
    rows += [{"side": "benign", "rank": i + 1, "ngram": names[j], "coef": float(coef[j])}
             for i, j in enumerate(order[:k])]
    return pd.DataFrame(rows)


def paired_recall_gain(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, groups: np.ndarray, *,
                       n_boot: int = 1000, seed: int = SEED) -> dict[str, float]:
    pos = y == 1
    a, b, g = pred_a[pos].astype(float), pred_b[pos].astype(float), np.asarray(groups)[pos]
    codes, uniq = pd.factorize(pd.Series(g))
    k = len(uniq)
    sa, sb = np.bincount(codes, weights=a, minlength=k), np.bincount(codes, weights=b, minlength=k)
    n = np.bincount(codes, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, k, k), minlength=k)
        diffs[i] = ((w * sa).sum() - (w * sb).sum()) / (w * n).sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"n_phishing": int(pos.sum()), "recall_a": float(a.mean()), "recall_b": float(b.mean()),
            "diff": float(a.mean() - b.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def retrain_gain(df: pd.DataFrame, root: Path, models: tuple[str, ...] = ERROR_MODELS) -> pd.DataFrame:
    y, groups, months = df["label"].to_numpy(), df["etld1_private"].to_numpy(), df["month"].to_numpy()
    fixed = next((root / "temporal_fixed" / "probs").glob("fix_*"))
    fi = np.load(fixed / "test_idx.npy")
    rows = []
    for exp in sorted((root / "temporal_expanding" / "probs").glob("exp_*")):
        month = exp.name.removeprefix("exp_")
        ei = np.load(exp / "test_idx.npy")
        common = np.intersect1d(ei, fi[months[fi] == month])
        if len(common) == 0:
            continue
        for m in models:
            pe = pd.Series(np.load(exp / f"{m}.npy"), index=ei).loc[common].to_numpy() >= THRESHOLD
            pf = pd.Series(np.load(fixed / f"{m}.npy"), index=fi).loc[common].to_numpy() >= THRESHOLD
            rows.append({"test_month": month, "model": m, "n_common": int(len(common)),
                         **paired_recall_gain(y[common], pe, pf, groups[common])})
    return pd.DataFrame(rows)


def error_table(df: pd.DataFrame, X: pd.DataFrame, probs_dir: Path,
                models: tuple[str, ...] = ERROR_MODELS) -> pd.DataFrame:
    y = df["label"].to_numpy()
    preds: dict[str, np.ndarray] = {m: np.full(len(df), np.nan) for m in models}
    for f in sorted(probs_dir.glob("r0_f*")):
        idx = np.load(f / "test_idx.npy")
        for m in models:
            preds[m][idx] = np.load(f / f"{m}.npy")
    rows = []
    for g, mask in subgroups(df, X).items():
        for m in models:
            p = preds[m] >= THRESHOLD
            rows.append({"group": g, "model": m, **group_metrics(y, p, mask)})
    err = pd.DataFrame(rows)
    tot = err[err.group == "all"].set_index("model")
    err["share_phishing"] = err.n_phishing / err.model.map(tot.n_phishing)
    err["share_missed"] = err.n_missed / err.model.map(tot.n_missed)
    err["share_false_pos"] = err.n_false_pos / err.model.map(tot.n_false_pos)
    return err


def run(corpus: Path, features: Path, probs_dir: Path, out: Path, *, shap_n: int = 20_000,
        skip_tfidf: bool = False) -> dict[str, object]:
    from catboost import CatBoostClassifier, Pool

    from src.experiments.paper2 import load_corpus
    from src.models.baselines import tfidf_lr

    out.mkdir(parents=True, exist_ok=True)
    df = load_corpus(corpus)
    X = pd.read_parquet(features)
    if len(X) != len(df):
        raise ValueError(f"feature cache has {len(X)} rows, corpus {len(df)}")
    y = df["label"].to_numpy()

    uni = univariate_table(X, y)
    uni.to_csv(out / "univariate_auc.csv", index=False)
    logger.info("univariate AUC done")

    test = np.load(probs_dir / "r0_f0" / "test_idx.npy")
    train = np.setdiff1d(np.arange(len(df)), test)
    cb = CatBoostClassifier(random_seed=SEED, verbose=0, allow_writing_files=False, thread_count=-1)
    cb.fit(X.iloc[train], y[train])
    rng = np.random.default_rng(SEED)
    sample = np.sort(rng.choice(test, size=min(shap_n, len(test)), replace=False))
    sv = cb.get_feature_importance(Pool(X.iloc[sample], y[sample]), type="ShapValues")[:, :-1]
    shap = pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(sv).mean(axis=0),
                         "direction": [shap_direction(X.iloc[sample][c].to_numpy(), sv[:, i])
                                       for i, c in enumerate(X.columns)]})
    shap["share"] = shap["mean_abs_shap"] / shap["mean_abs_shap"].sum()
    shap = shap.sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    shap.to_csv(out / "shap_catboost.csv", index=False)
    logger.info("SHAP done")

    if not skip_tfidf:
        pipe = tfidf_lr(SEED)
        pipe.fit(df["url_canonical"].iloc[train], y[train])
        tfidf_top_ngrams(pipe).to_csv(out / "tfidf_top_ngrams.csv", index=False)
        logger.info("TF-IDF done")

    error_table(df, X, probs_dir).to_csv(out / "errors_by_group.csv", index=False)

    retrain_gain(df, probs_dir.parent.parent).to_csv(out / "retrain_gain.csv", index=False)
    logger.info("retrain gain done")

    summary = {"split": "r0_f0", "n_train": int(len(train)), "n_test": int(len(test)),
               "shap_sample": int(len(sample)), "seed": SEED,
               "top_shap": shap.head(10)[["feature", "share", "direction"]].to_dict("records"),
               "top_univariate": uni.head(10)[["feature", "auc", "direction"]].to_dict("records")}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Feature importance and error analysis for paper2.")
    ap.add_argument("--corpus", type=Path, default=Path("data/corpus/corpus_v2/corpus_v2.parquet"))
    ap.add_argument("--features", type=Path,
                    default=Path("results/paper2/cache/mode_a_extended_fff4eb30584b0ade.parquet"))
    ap.add_argument("--probs", type=Path, default=Path("results/paper2/gkf/probs"))
    ap.add_argument("--out", type=Path, default=Path("results/paper2_explain"))
    ap.add_argument("--shap-n", type=int, default=20_000)
    ap.add_argument("--skip-tfidf", action="store_true")
    ap.add_argument("--errors-only", action="store_true",
                    help="пересчитать только errors_by_group.csv по кэшу вероятностей (без обучения)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.errors_only:
        from src.experiments.paper2 import load_corpus

        df = load_corpus(args.corpus)
        X = pd.read_parquet(args.features)
        args.out.mkdir(parents=True, exist_ok=True)
        error_table(df, X, args.probs).to_csv(args.out / "errors_by_group.csv", index=False)
        return 0
    run(args.corpus, args.features, args.probs, args.out, shap_n=args.shap_n, skip_tfidf=args.skip_tfidf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
