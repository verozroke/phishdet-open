from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.splits import group_kfold_assignment, iter_folds
from src.evaluation.stats import holm, paired_group_bootstrap, pairwise_tests
from src.experiments import paper2
from src.models.baselines import meta_lr, soft_vote
from src.models.zoo import EnsembleSpec, ensemble_specs

logger = logging.getLogger(__name__)

ALPHAS: tuple[float, ...] = (0.005, 0.01, 0.02)
MAIN_ALPHA = 0.01
ENSEMBLES: tuple[str, ...] = ("Voting", "Voting*", "Stacking", "Stacking*")
BRANCHES: tuple[str, ...] = ("RandomForest", "CatBoost", "TFIDF_LR")
MODELS: tuple[str, ...] = (*BRANCHES, *ENSEMBLES)
PROTOCOLS: tuple[str, ...] = ("gkf", "temporal_fixed")
STAT_METRICS: tuple[str, ...] = ("recall", "fpr", "f1", "mcc")


def threshold_at_fpr(benign_scores: np.ndarray, alpha: float) -> float:
    s = np.asarray(benign_scores, dtype=float)
    if s.size == 0:
        raise ValueError("no benign scores")
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must be in [0, 1)")
    desc = np.sort(s)[::-1]
    k = int(np.floor(alpha * s.size + 1e-12))
    return float(np.nextafter(desc[k], np.inf))


def train_fpr_recall(y: np.ndarray, scores: np.ndarray, t: float) -> tuple[float, float]:
    y = np.asarray(y).astype(bool)
    pred = np.asarray(scores, float) >= t
    fpr = float(pred[~y].mean()) if (~y).any() else 0.0
    rec = float(pred[y].mean()) if y.any() else 0.0
    return fpr, rec


def crossfit_stacking(spec: EnsembleSpec, oof: dict[str, np.ndarray], y: np.ndarray, inner_fold: np.ndarray,
                      *, seed: int = paper2.DEFAULTS["seed"]) -> np.ndarray:
    if spec.kind != "stacking":
        raise ValueError("crossfit_stacking needs a stacking spec")
    Z = np.column_stack([oof[spec.branch_a], oof[spec.branch_b]])
    out = np.full(len(y), np.nan)
    for _, tr, va in iter_folds(inner_fold):
        out[va] = meta_lr(seed).fit(Z[tr], y[tr]).predict_proba(Z[va])[:, 1]
    if np.isnan(out).any():
        raise RuntimeError("stacking cross-fit left rows without a score")
    return out


def train_scores(oof: dict[str, np.ndarray], y: np.ndarray, inner_fold: np.ndarray,
                 *, star_booster: str = "CatBoost", seed: int = 42) -> dict[str, np.ndarray]:
    specs = ensemble_specs(star_booster)
    scores: dict[str, np.ndarray] = {m: np.asarray(oof[m], float) for m in BRANCHES}
    for name in ENSEMBLES:
        spec = specs[name]
        if spec.kind == "voting":
            scores[name] = soft_vote(oof[spec.branch_a], oof[spec.branch_b], weights=spec.weights)
        else:
            scores[name] = crossfit_stacking(spec, oof, y, inner_fold, seed=seed)
    return scores


def metrics_at(y: np.ndarray, prob: np.ndarray, t: float) -> dict[str, float]:
    y = np.asarray(y).astype(np.int8)
    pred = (np.asarray(prob, float) >= t).astype(np.int8)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    den = float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn)
    mcc = (tp * tn - fp * fn) / np.sqrt(den) if den > 0 else 0.0
    return {"f1": f1, "precision": prec, "recall": rec, "fpr": fpr, "mcc": float(mcc),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def oracle_recall(y: np.ndarray, prob: np.ndarray, alpha: float) -> float:
    y = np.asarray(y).astype(bool)
    t = threshold_at_fpr(np.asarray(prob, float)[~y], alpha)
    return float((np.asarray(prob, float)[y] >= t).mean())


@dataclass
class SplitData:

    split: paper2.Split
    test_probs: dict[str, np.ndarray]
    oof: dict[str, np.ndarray]
    inner_fold: np.ndarray


def load_split(split: paper2.Split, prob_root: Path, groups: np.ndarray, *, inner_splits: int,
               seed: int) -> SplitData:
    d = prob_root / split.split_id
    idx = np.load(d / "test_idx.npy")
    if not np.array_equal(idx, split.test):
        raise RuntimeError(f"{split.split_id}: cached test indices differ from the reconstructed split")
    test_probs = {m: np.load(d / f"{paper2._fname(m)}.npy") for m in MODELS}
    oof = {m: np.load(d / f"oof_{paper2._fname(m)}.npy") for m in BRANCHES}
    for m, a in oof.items():
        if len(a) != len(split.train):
            raise RuntimeError(f"{split.split_id}: oof_{m} has {len(a)} rows, train has {len(split.train)}")
    for m, a in test_probs.items():
        if len(a) != len(split.test):
            raise RuntimeError(f"{split.split_id}: {m} has {len(a)} test rows, expected {len(split.test)}")
    inner = group_kfold_assignment(groups[split.train], n_splits=inner_splits, seed=seed)
    return SplitData(split, test_probs, oof, inner)


def evaluate_split(sd: SplitData, y: np.ndarray, months: np.ndarray, *, alphas: Sequence[float] = ALPHAS,
                   star_booster: str = "CatBoost", seed: int = 42,
                   subsets: dict[str, np.ndarray] | None = None) -> list[dict[str, Any]]:
    s = sd.split
    ytr, yte = y[s.train], y[s.test]
    tr_scores = train_scores(sd.oof, ytr, sd.inner_fold, star_booster=star_booster, seed=seed)
    parts: list[tuple[str, str, np.ndarray]] = [("all", "all", np.arange(len(s.test)))]
    if s.per_month:
        parts += [("all", m, np.flatnonzero(months[s.test] == m)) for m in sorted(set(months[s.test]))]
    for name, mask in (subsets or {}).items():
        parts.append((name, "all", np.flatnonzero(mask[s.test])))
    rows: list[dict[str, Any]] = []
    for model in MODELS:
        for a in alphas:
            t = threshold_at_fpr(tr_scores[model][ytr == 0], a)
            fpr_tr, rec_tr = train_fpr_recall(ytr, tr_scores[model], t)
            for subset, month, sel in parts:
                if not len(sel):
                    continue
                yt, pt = yte[sel], sd.test_probs[model][sel]
                m = metrics_at(yt, pt, t)
                orc = oracle_recall(yt, pt, a) if 0 < yt.sum() < len(yt) else float("nan")
                rows.append({"protocol": s.protocol, "split_id": s.split_id, "repeat": s.repeat, "fold": s.fold,
                             "subset": subset, "test_month": month, "model": model, "alpha": a,
                             "threshold": t, "train_fpr": fpr_tr, "train_recall": rec_tr, **m,
                             "oracle_recall": orc, "n_train": int(len(s.train)), "n_test": int(len(sel)),
                             "n_test_phish": int(yt.sum())})
    return rows


def gkf_tests(rows: pd.DataFrame, alpha: float = MAIN_ALPHA,
              metrics: Sequence[str] = STAT_METRICS) -> pd.DataFrame:
    sel = rows[(rows["protocol"] == "gkf") & (rows["subset"] == "all") & (rows["alpha"] == alpha)
               & (rows["model"].isin(ENSEMBLES))]
    out = [pairwise_tests(sel, m, models=list(ENSEMBLES)) for m in metrics]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def gkf_tests_vs_tfidf(rows: pd.DataFrame, alpha: float = MAIN_ALPHA,
                      metrics: Sequence[str] = STAT_METRICS) -> pd.DataFrame:
    names = ["TFIDF_LR", *ENSEMBLES]
    sel = rows[(rows["protocol"] == "gkf") & (rows["subset"] == "all") & (rows["alpha"] == alpha)
               & (rows["model"].isin(names))]
    out = [pairwise_tests(sel, m, reference="TFIDF_LR", models=names) for m in metrics]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def e3b_bootstrap(sd: SplitData, y: np.ndarray, groups: np.ndarray, thresholds: dict[str, float], *,
                  n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    s = sd.split
    yte, g = y[s.test], groups[s.test]
    dec = {m: (sd.test_probs[m] >= thresholds[m]).astype(float) for m in ENSEMBLES}
    res = []
    pairs = [(a, b) for i, a in enumerate(ENSEMBLES) for b in ENSEMBLES[i + 1:]]
    for a, b in pairs:
        bs = paired_group_bootstrap(yte, dec[a], dec[b], g, metrics=("recall", "fpr", "f1", "mcc"),
                                    n_boot=n_boot, seed=seed, threshold=0.5)
        for metric, r in bs.items():
            res.append({"model_a": a, "model_b": b, "metric": metric, "diff": r.diff, "ci_low": r.ci_low,
                        "ci_high": r.ci_high, "p": r.p})
    out = pd.DataFrame(res)
    out["p_holm"] = np.nan
    for metric, idx in out.groupby("metric").groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p"].to_numpy())
    return out


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    keys = ["protocol", "subset", "test_month", "model", "alpha"]
    cols = ["threshold", "train_fpr", "train_recall", "f1", "precision", "recall", "fpr", "mcc", "oracle_recall"]
    g = rows.groupby(keys, sort=False)[cols]
    mean, std = g.mean(), g.std(ddof=1)
    out = mean.join(std, lsuffix="", rsuffix="_std").reset_index()
    out["n_splits"] = g.size().to_numpy()
    return out


def _fmt(x: float, nd: int = 4) -> str:
    return "—" if pd.isna(x) else f"{x:.{nd}f}"


def tables_md(summary: pd.DataFrame, tests: pd.DataFrame, boot: pd.DataFrame | None,
              tests_tfidf: pd.DataFrame | None = None) -> str:
    lines = ["# E6. Порог при фиксированном FPR, выбранный на обучающей части", "",
             "_Порог t_α — по OOF-оценкам обучающей части разбиения (стекинг — мета-LR, кросс-обученная "
             "на внутренних фолдах); на тесте — модели, обученные на всей обучающей части. "
             "«Оракул» — полнота при пороге, подобранном на самом тесте (оптимистично)._", ""]
    for proto, title in (("gkf", "GroupKFold по `etld1_private`, 5 × 5"),
                         ("temporal_fixed", "E3b: обучение 2025-10…2026-05, тест 2026-06…09")):
        for a in ALPHAS:
            s = summary[(summary["protocol"] == proto) & (summary["subset"] == "all")
                        & (summary["test_month"] == "all") & (summary["alpha"] == a)]
            if s.empty:
                continue
            lines += [f"## {title}; α = {a:g}", "",
                      "| Модель | FPR теста | Полнота | Precision | F1 | MCC | Оракул: полнота | FPR обуч. | Порог |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for _, r in s.iterrows():
                sd = (lambda c: f" ± {r[c + '_std']:.4f}" if not pd.isna(r[c + "_std"]) else "")
                lines.append(f"| {r['model']} | {_fmt(r['fpr'])}{sd('fpr')} | {_fmt(r['recall'])}{sd('recall')} | "
                             f"{_fmt(r['precision'])} | {_fmt(r['f1'])} | {_fmt(r['mcc'])} | "
                             f"{_fmt(r['oracle_recall'])} | {_fmt(r['train_fpr'])} | {_fmt(r['threshold'], 3)} |")
            lines.append("")
    if not tests.empty:
        lines += [f"## Статтесты ансамблей при α = {MAIN_ALPHA:g} (GroupKFold, 25 разбиений; Холм по 6 парам)", "",
                  "| Метрика | A | B | A − B | Победы A / B | p_NB (Холм) | p_Wilcoxon (Холм) |", "|---|---|---|---|---|---|---|"]
        for _, r in tests.iterrows():
            lines.append(f"| {r['metric']} | {r['model_a']} | {r['model_b']} | {r['mean_diff']:+.4f} | "
                         f"{r['wins_a']} / {r['wins_b']} | {_fmt(r['p_nb_holm'])} | {_fmt(r['p_wilcoxon_holm'])} |")
        lines.append("")
    if tests_tfidf is not None and not tests_tfidf.empty:
        lines += [f"## TF-IDF+LR против ансамблей при α = {MAIN_ALPHA:g} (GroupKFold; Холм по 4 сравнениям)", "",
                  "| Метрика | A | B | A − B | Победы A / B | p_NB (Холм) | p_Wilcoxon (Холм) |", "|---|---|---|---|---|---|---|"]
        for _, r in tests_tfidf.iterrows():
            lines.append(f"| {r['metric']} | {r['model_a']} | {r['model_b']} | {r['mean_diff']:+.4f} | "
                         f"{r['wins_a']} / {r['wins_b']} | {_fmt(r['p_nb_holm'])} | {_fmt(r['p_wilcoxon_holm'])} |")
        lines.append("")
    if boot is not None and not boot.empty:
        lines += [f"## E3b: парный групповой бутстреп при α = {MAIN_ALPHA:g} (Холм по 6 парам на метрику)", "",
                  "| Метрика | A | B | A − B | 95 % ДИ | p (Холм) |", "|---|---|---|---|---|---|"]
        for _, r in boot.iterrows():
            lines.append(f"| {r['metric']} | {r['model_a']} | {r['model_b']} | {r['diff']:+.4f} | "
                         f"[{r['ci_low']:+.4f}; {r['ci_high']:+.4f}] | {_fmt(r['p_holm'])} |")
        lines.append("")
    return "\n".join(lines)


def run(cfg: dict[str, Any], out: Path, *, protocols: Sequence[str] = PROTOCOLS, max_splits: int | None = None,
        n_boot: int = 1000) -> dict[str, Any]:
    prob_base = Path(cfg["out_dir"])
    df = paper2.load_corpus(Path(cfg["corpus"]))
    y = df["label"].to_numpy()
    months = df["month"].to_numpy()
    groups = df[cfg["group_col"]].astype(str).to_numpy()
    seed, inner_splits, star = int(cfg["seed"]), int(cfg["stacking_inner_splits"]), str(cfg["star_booster"])
    sens = paper2.prepare_sensitivity(df, cfg)
    subsets = {"no_deficit": ~sens[1]} if sens is not None else {}
    out.mkdir(parents=True, exist_ok=True)
    scratch = out / "_splits"
    rows: list[dict[str, Any]] = []
    boot: pd.DataFrame | None = None
    n_done: dict[str, int] = {}
    for proto in protocols:
        splits, _ = paper2.make_splits(proto, df, cfg, scratch)
        if max_splits is not None:
            splits = splits[:max_splits]
        for s in splits:
            sd = load_split(s, prob_base / proto / "probs", groups, inner_splits=inner_splits, seed=seed)
            rows += evaluate_split(sd, y, months, star_booster=star, seed=seed, subsets=subsets)
            logger.info("%-16s %s done", proto, s.split_id)
            if proto == "temporal_fixed":
                ytr = y[s.train]
                tr = train_scores(sd.oof, ytr, sd.inner_fold, star_booster=star, seed=seed)
                thr = {m: threshold_at_fpr(tr[m][ytr == 0], MAIN_ALPHA) for m in ENSEMBLES}
                boot = e3b_bootstrap(sd, y, groups, thr, n_boot=n_boot, seed=seed)
        n_done[proto] = len(splits)
    per_split = pd.DataFrame(rows)
    summary = summarize(per_split)
    enough = "gkf" in protocols and n_done.get("gkf", 0) >= 2
    tests = gkf_tests(per_split) if enough else pd.DataFrame()
    tests_tfidf = gkf_tests_vs_tfidf(per_split) if enough else pd.DataFrame()
    per_split.to_csv(out / "per_split.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    if not tests.empty:
        tests.to_csv(out / "stats_gkf.csv", index=False)
    if not tests_tfidf.empty:
        tests_tfidf.to_csv(out / "stats_gkf_vs_tfidf.csv", index=False)
    if boot is not None:
        boot.to_csv(out / "bootstrap_e3b.csv", index=False)
    (out / "tables.md").write_text(tables_md(summary, tests, boot, tests_tfidf), encoding="utf-8")
    for f in scratch.rglob("*"):
        if f.is_file():
            f.unlink()
    for d in sorted(scratch.rglob("*"), reverse=True):
        d.rmdir()
    scratch.rmdir()
    meta = {"experiment": "E6", "alphas": list(ALPHAS), "main_alpha": MAIN_ALPHA, "models": list(MODELS),
            "protocols": n_done, "prob_cache": str(prob_base), "corpus": cfg["corpus"],
            "corpus_sha256": paper2.sha256_file(Path(cfg["corpus"])), "group_col": cfg["group_col"],
            "seed": seed, "stacking_inner_splits": inner_splits, "star_booster": star, "n_boot": n_boot,
            "subsets": list(subsets), "python": sys.version.split()[0], "platform": platform.platform()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=None)
    ap.add_argument("--config", type=Path, default=Path("configs/paper2.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results/paper2_e6"))
    ap.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=list(PROTOCOLS))
    ap.add_argument("--max-splits", type=int, default=None, help="только первые N разбиений протокола (проверка)")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = paper2.load_config(args.config)
    meta = run(cfg, args.out, protocols=args.protocols, max_splits=args.max_splits, n_boot=args.n_boot)
    logger.info("E6 done: %s", json.dumps(meta["protocols"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
