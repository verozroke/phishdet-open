from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_metrics_ext
from src.features.mode_a import EXTENDED_FEATURES

logger = logging.getLogger(__name__)

SEED = 42
THRESHOLD = 0.5

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "host": ("host_length", "n_dots_host", "n_hyphens_host", "n_hyphens_registered", "n_digits_host",
             "digit_letter_ratio_host", "n_subdomain_levels", "host_entropy", "host_token_max_len",
             "tld_length", "has_ip", "has_port", "has_punycode"),
    "path": ("path_length", "query_length", "n_query_params", "path_depth", "n_pct_encoded",
             "has_double_slash_path", "path_entropy", "path_token_max_len", "path_token_mean_len",
             "is_homepage"),
    "url": ("url_length", "url_entropy", "has_at_symbol"),
    "lexical": ("n_suspicious_tokens", "brand_in_subdomain", "brand_in_path", "brand_in_registered"),
    "platform": ("is_platform_hosted",),
}


def check_groups(groups: dict[str, tuple[str, ...]], features: tuple[str, ...] = EXTENDED_FEATURES) -> None:
    flat = [f for g in groups.values() for f in g]
    dup = sorted({f for f in flat if flat.count(f) > 1})
    missing = sorted(set(features) - set(flat))
    unknown = sorted(set(flat) - set(features))
    if dup or missing or unknown:
        raise ValueError(f"feature groups invalid: dup={dup} missing={missing} unknown={unknown}")


def configurations(groups: dict[str, tuple[str, ...]] = FEATURE_GROUPS) -> dict[str, list[str]]:
    check_groups(groups)
    order = list(EXTENDED_FEATURES)
    cfgs: dict[str, list[str]] = {"all": order}
    for g, feats in groups.items():
        cfgs[f"only:{g}"] = [f for f in order if f in feats]
    for g, feats in groups.items():
        cfgs[f"drop:{g}"] = [f for f in order if f not in feats]
    return cfgs


def summarize(rows: pd.DataFrame, metrics: tuple[str, ...] = ("f1", "recall", "fpr", "roc_auc",
                                                                "tpr_at_fpr_1pct")) -> pd.DataFrame:
    base = rows[rows["config"] == "all"].set_index("fold")
    out = []
    for cfg, g in rows.groupby("config", sort=False):
        g = g.set_index("fold")
        rec: dict[str, object] = {"config": cfg, "n_features": int(g["n_features"].iloc[0])}
        for m in metrics:
            rec[m] = float(g[m].mean())
            rec[f"{m}_std"] = float(g[m].std(ddof=1)) if len(g) > 1 else float("nan")
            d = g[m] - base.loc[g.index, m]
            rec[f"d_{m}"] = float(d.mean())
        worse = (g["f1"] < base.loc[g.index, "f1"]).sum()
        rec["folds_f1_below_all"] = int(worse)
        out.append(rec)
    return pd.DataFrame(out)


def run(corpus: Path, features: Path, probs_dir: Path, out: Path) -> pd.DataFrame:
    from catboost import CatBoostClassifier

    from src.experiments.paper2 import load_corpus

    out.mkdir(parents=True, exist_ok=True)
    df = load_corpus(corpus)
    X = pd.read_parquet(features)
    if len(X) != len(df):
        raise ValueError(f"feature cache has {len(X)} rows, corpus {len(df)}")
    y = df["label"].to_numpy()
    folds = sorted(probs_dir.glob("r0_f*"))
    if len(folds) != 5:
        raise ValueError(f"expected 5 folds of repeat 0 in {probs_dir}, got {len(folds)}")
    cfgs = configurations()
    rows = []
    done = out / "per_fold.csv"
    prev = pd.read_csv(done) if done.exists() else pd.DataFrame(columns=["config", "fold"])
    for name, cols in cfgs.items():
        for f in folds:
            k = int(f.name.split("_f")[1])
            hit = prev[(prev["config"] == name) & (prev["fold"] == k)]
            if len(hit):
                rows.append(hit.iloc[0].to_dict())
                continue
            te = np.load(f / "test_idx.npy")
            tr = np.setdiff1d(np.arange(len(df)), te)
            model = CatBoostClassifier(random_seed=SEED, verbose=0, allow_writing_files=False, thread_count=-1)
            model.fit(X.iloc[tr][cols], y[tr])
            prob = model.predict_proba(X.iloc[te][cols])[:, 1]
            met = compute_metrics_ext(y[te], prob, threshold=THRESHOLD)
            rows.append({"config": name, "fold": k, "n_features": len(cols), **met})
            pd.DataFrame(rows).to_csv(done, index=False)
            logger.info("%s fold %d: f1=%.4f", name, k, met["f1"])
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(done, index=False)
    summ = summarize(per_fold)
    summ.to_csv(out / "summary.csv", index=False)
    (out / "meta.json").write_text(json.dumps({"model": "CatBoost (defaults)", "seed": SEED, "threshold": THRESHOLD,
                                               "folds": "paper2 gkf repeat 0", "groups": FEATURE_GROUPS},
                                              ensure_ascii=False, indent=2), encoding="utf-8")
    return summ


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mode A feature-group ablation (CatBoost, paper2 folds).")
    ap.add_argument("--corpus", type=Path, default=Path("data/corpus/corpus_v2/corpus_v2.parquet"))
    ap.add_argument("--features", type=Path,
                    default=Path("results/paper2/cache/mode_a_extended_fff4eb30584b0ade.parquet"))
    ap.add_argument("--probs", type=Path, default=Path("results/paper2/gkf/probs"))
    ap.add_argument("--out", type=Path, default=Path("results/paper2_ablation"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.corpus, args.features, args.probs, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
