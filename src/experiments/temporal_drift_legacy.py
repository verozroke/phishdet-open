from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.legacy_normalize import legacy_normalize
from src.evaluation.metrics import binarize
from src.experiments.reproduce_legacy import load_legacy
from src.features.mode_a import LEGACY_FEATURES, legacy_matrix
from src.models.baselines import SEED, TFIDF_PARAMS, random_forest, soft_vote, tfidf_lr
from src.models.boosters import catboost

logger = logging.getLogger("experiments.temporal_drift_legacy")


def prepare_new(obs_path: Path, train_urls: set[str]) -> pd.DataFrame:
    obs = pd.read_parquet(obs_path)
    obs = obs[obs["source"] == "openphish"]
    df = pd.DataFrame({"url": obs["url_raw"].map(legacy_normalize), "ts": obs["first_seen_ts"]})
    n_raw = len(df)
    df = df.dropna(subset=["url"]).sort_values(["url", "ts"]).drop_duplicates("url", keep="first")
    overlap = df["url"].isin(train_urls)
    stats = {"n_raw": n_raw, "n_normalized_unique": int(len(df)), "n_overlap_with_train": int(overlap.sum())}
    df = df[~overlap].copy()
    df["month"] = df["ts"].dt.tz_convert("UTC").dt.strftime("%Y-%m")
    df.attrs["stats"] = stats | {"n_eval": int(len(df))}
    return df.reset_index(drop=True)


def recall_table(months: pd.Series, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    frame = pd.DataFrame({"month": months.to_numpy(), **preds})
    by_month = frame.groupby("month").mean().reset_index()
    by_month.insert(1, "n_urls", frame.groupby("month").size().to_numpy())
    total = pd.DataFrame([{"month": "ALL", "n_urls": len(frame), **{k: float(v.mean()) for k, v in preds.items()}}])
    return pd.concat([by_month, total], ignore_index=True)


def plot(tab: pd.DataFrame, cv_recall: dict[str, float], out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink2, grid = "#fcfcfb", "#52514e", "#e4e3df"
    colors = {"Voting (RF+TF-IDF)": "#2a78d6", "TF-IDF+LR": "#eb6834", "RandomForest": "#1baf7a", "CatBoost": "#eda100"}
    t = tab[tab["month"] != "ALL"]
    x = np.arange(len(t))
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "figure.facecolor": surface})
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.set_facecolor(surface)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grid)
    ax.grid(axis="y", color=grid, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=ink2, labelsize=8)
    for name, color in colors.items():
        ax.plot(x, t[name] * 100, color=color, linewidth=2, label=name, zorder=3)
    ref = cv_recall.get("Voting (RF+TF-IDF)")
    if ref:
        ax.axhline(ref * 100, color=ink2, linestyle="--", linewidth=1)
        ax.text(len(t) - 0.5, ref * 100 + 1.5, f"полнота Voting при CV на корпусе статьи: {ref * 100:.1f} %",
                ha="right", fontsize=7.5, color=ink2)
    idx = [i for i, m in enumerate(t["month"]) if m.endswith(("-01", "-04", "-07", "-10"))]
    ax.set_xticks(idx, [t["month"].iloc[i] for i in idx])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Полнота (Recall), %", color=ink2)
    ax.legend(loc="lower left", frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    path = out / "fig_recall_by_month.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=None)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--obs", type=Path, default=Path("data/interim/feed_observations.parquet"))
    ap.add_argument("--repro", type=Path, default=Path("results/reproduce_legacy"))
    ap.add_argument("--out", type=Path, default=Path("results/temporal_drift"))
    ap.add_argument("--models-dir", type=Path, default=Path("models/legacy_v1"))
    ap.add_argument("--tfidf-domain-frac", type=float, default=0.5)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    df = load_legacy(args.data, None, SEED)[["url", "label", "domain"]]
    y = (df["label"] == "phishing").to_numpy(np.int8)
    Xa = pd.read_parquet(args.repro / "mode_a_legacy_features.parquet")[list(LEGACY_FEATURES)].fillna(0.0).to_numpy()
    new = prepare_new(args.obs, set(df["url"]))
    logger.info("new phishing: %s (%.0fs)", new.attrs["stats"], time.monotonic() - t0)
    Xn = legacy_matrix(new["url"].tolist()).fillna(0.0).to_numpy()
    logger.info("new features %s (%.0fs)", Xn.shape, time.monotonic() - t0)

    probs: dict[str, np.ndarray] = {}
    rf = random_forest(SEED).fit(Xa, y)
    probs["RandomForest"] = rf.predict_proba(Xn)[:, 1]
    del rf
    gc.collect()
    logger.info("RF done (%.0fs)", time.monotonic() - t0)

    cb = catboost(SEED).fit(Xa.astype(np.float32), y)
    probs["CatBoost"] = cb.predict_proba(Xn.astype(np.float32))[:, 1]
    cb.save_model(str(args.models_dir / "catboost_mode_a_legacy23.cbm"))
    del cb, Xa
    gc.collect()
    logger.info("CatBoost done (%.0fs)", time.monotonic() - t0)

    doms = pd.Series(df["domain"].unique()).sample(frac=args.tfidf_domain_frac, random_state=SEED)
    sub = df["domain"].isin(set(doms)).to_numpy()
    tf = tfidf_lr(SEED).fit(df["url"].to_numpy()[sub], y[sub])
    probs["TF-IDF+LR"] = tf.predict_proba(new["url"].to_numpy())[:, 1]
    joblib.dump(tf, args.models_dir / "tfidf_lr_legacy_half.joblib", compress=3)
    del tf
    gc.collect()
    logger.info("TF-IDF done on %d rows (%.0fs)", int(sub.sum()), time.monotonic() - t0)

    preds = {
        "RandomForest": binarize(probs["RandomForest"], rule="gt"),
        "CatBoost": binarize(probs["CatBoost"], rule="gt"),
        "TF-IDF+LR": binarize(probs["TF-IDF+LR"], rule="gt"),
        "Voting (RF+TF-IDF)": binarize(soft_vote(probs["RandomForest"], probs["TF-IDF+LR"]), rule="ge"),
        "Voting* (CatBoost+TF-IDF)": binarize(soft_vote(probs["CatBoost"], probs["TF-IDF+LR"]), rule="ge"),
    }
    tab = recall_table(new["month"], preds)
    tab.to_csv(args.out / "recall_by_month.csv", index=False)
    np.savez_compressed(args.out / "probs_new.npz", **{k.replace(" ", "_"): v.astype(np.float32) for k, v in probs.items()})

    rep = pd.read_csv(args.repro / "per_fold.csv")
    cv = {"RandomForest": float(rep.loc[rep.model == "RandomForest", "recall"].mean())}
    if (rep.model == "Voting_soft").any():
        cv["Voting (RF+TF-IDF)"] = float(rep.loc[rep.model == "Voting_soft", "recall"].mean())
    else:
        cv["Voting (RF+TF-IDF)"] = 0.8666
    fig = plot(tab, cv, args.out)

    model_card = {
        "trained_on": "legacy_v1 (IEEE SIST 2026 corpus), 1,798,838 URLs; TF-IDF on 50% of domains",
        "features_mode_a": list(LEGACY_FEATURES),
        "tfidf_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in TFIDF_PARAMS.items()},
        "ensemble": "0.5*CatBoost(Mode A) + 0.5*TF-IDF+LR(Mode B), threshold 0.5 (>=)",
        "preprocessing": "src.data.legacy_normalize (lowercase, no query/fragment)",
        "warning": "Demo model: trained on legacy_v1 with known artifacts; FPR on current benign traffic unknown.",
        "recall_openphish_2024_2026": float(tab.loc[tab.month == "ALL", "Voting* (CatBoost+TF-IDF)"].iloc[0]),
    }
    (args.models_dir / "model_card.json").write_text(json.dumps(model_card, indent=2, ensure_ascii=False))
    summary = {"stats": new.attrs["stats"], "cv_recall_reference": cv, "overall_recall":
               tab[tab.month == "ALL"].drop(columns=["month", "n_urls"]).iloc[0].round(4).to_dict(),
               "figure": str(fig), "elapsed_s": round(time.monotonic() - t0)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    logger.info("\n%s\n%s", tab.round(3).to_string(index=False), json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
