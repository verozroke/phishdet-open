from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analysis import rev_common as rc
from src.experiments import paper2

logger = logging.getLogger(__name__)

RATIOS: tuple[int, ...] = (10, 100)
N_REPEATS = 100
PROTOCOLS: tuple[str, ...] = ("gkf", "temporal_fixed")


def formula_precision(tpr: float, fpr: float, pi: float) -> float:
    den = tpr * pi + fpr * (1.0 - pi)
    return float(tpr * pi / den) if den > 0 else 0.0


def subsample_phishing(group_n: np.ndarray, group_tp: np.ndarray, target: float, n_repeats: int = N_REPEATS
                       ) -> tuple[np.ndarray, np.ndarray]:
    group_tp = np.atleast_2d(np.asarray(group_tp, float))
    ns, tps = [], []
    for r in range(n_repeats):
        order = np.random.default_rng(r).permutation(len(group_n))
        cum = np.cumsum(group_n[order])
        k = min(int(np.searchsorted(cum, target, side="left")) + 1, len(order))
        ns.append(cum[k - 1])
        tps.append(group_tp[:, order[:k]].sum(axis=1))
    return np.asarray(ns, float), np.asarray(tps)


def split_rows(ctx: rc.Context, split: paper2.Split, probs: dict[str, np.ndarray],
               ratios: Sequence[int] = RATIOS, n_repeats: int = N_REPEATS) -> list[dict[str, Any]]:
    te = split.test
    yt = ctx.y[te].astype(bool)
    n_ben = int((~yt).sum())
    inv, n_groups = rc.group_index(ctx.groups[te][yt])
    group_n = np.bincount(inv, minlength=n_groups).astype(float)
    keys = [(m, k) for m in rc.MODELS for k in rc.KINDS]
    pred = {mk: probs[mk[0]] >= rc.threshold_for(ctx, split, mk[0], mk[1]) for mk in keys}
    gtp = np.stack([np.bincount(inv, weights=pred[mk][yt].astype(float), minlength=n_groups) for mk in keys])
    rows: list[dict[str, Any]] = []
    for ratio in ratios:
        n_sub, tp_sub = subsample_phishing(group_n, gtp, n_ben / ratio, n_repeats)
        pi = 1.0 / (1.0 + ratio)
        for j, (model, kind) in enumerate(keys):
            fp = float(pred[(model, kind)][~yt].sum())
            tpr_full = float(pred[(model, kind)][yt].mean())
            fpr = fp / n_ben
            tp = tp_sub[:, j]
            with np.errstate(divide="ignore", invalid="ignore"):
                prec = np.nan_to_num(tp / (tp + fp))
                f1 = np.nan_to_num(2 * tp / (tp + fp + n_sub))
            rows.append({"protocol": split.protocol, "split_id": split.split_id, "model": model, "kind": kind,
                         "ratio": ratio, "pi": pi, "n_benign": n_ben, "n_phish_mean": float(n_sub.mean()),
                         "fpr": fpr, "recall_full": tpr_full, "recall_mean": float((tp / n_sub).mean()),
                         "precision_mean": float(prec.mean()), "precision_lo": rc.ci(prec)[0],
                         "precision_hi": rc.ci(prec)[1], "f1_mean": float(f1.mean()), "f1_lo": rc.ci(f1)[0],
                         "f1_hi": rc.ci(f1)[1], "precision_formula": formula_precision(tpr_full, fpr, pi)})
    return rows


def summarize(per_split: pd.DataFrame) -> pd.DataFrame:
    cols = ["fpr", "recall_full", "recall_mean", "precision_mean", "precision_lo", "precision_hi", "f1_mean",
            "f1_lo", "f1_hi", "precision_formula", "n_phish_mean"]
    g = per_split.groupby(["protocol", "kind", "ratio", "model"], sort=False)
    out = g[cols].mean()
    out["precision_std_splits"] = g["precision_mean"].std(ddof=1)
    out["n_splits"] = g.size()
    return out.reset_index()


def tables_md(summary: pd.DataFrame) -> str:
    lines = ["# E3. Соотношение классов 1:10 и 1:100 (прореживание фишинга по доменам, 100 повторов)", ""]
    names = {"gkf": "GroupKFold 5 × 5", "temporal_fixed": "фиксированная граница"}
    kinds = {"t05": "порог 0,5", "t1pct": "рабочая точка FPR 1 %"}
    for (proto, kind, ratio), part in summary.groupby(["protocol", "kind", "ratio"], sort=False):
        tab = part[["model", "precision_mean", "precision_lo", "precision_hi", "precision_formula", "f1_mean",
                    "f1_lo", "f1_hi", "recall_full", "fpr"]]
        lines += [f"## {names[proto]}, {kinds[kind]}, 1:{ratio}", "", rc.md_table(tab), ""]
    return "\n".join(lines)


def run(cfg: dict[str, Any], out: Path, *, max_splits: int | None = None, n_repeats: int = N_REPEATS,
        e6: Path = Path("results/paper2_e6/per_split.csv")) -> dict[str, Any]:
    ctx = rc.load_context(cfg, e6)
    rows: list[dict[str, Any]] = []
    for proto in PROTOCOLS:
        for split, probs in rc.iter_splits(ctx, proto, max_splits=max_splits):
            rows += split_rows(ctx, split, probs, n_repeats=n_repeats)
            logger.info("%-15s %s", proto, split.split_id)
    per_split = pd.DataFrame(rows)
    summary = summarize(per_split)
    out.mkdir(parents=True, exist_ok=True)
    per_split.to_csv(out / "per_split.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    (out / "tables.md").write_text(tables_md(summary), encoding="utf-8")
    meta = {"analysis": "E3", "ratios": list(RATIOS), "n_repeats": n_repeats, "models": list(rc.MODELS),
            "alpha": rc.ALPHA, "corpus_sha256": paper2.sha256_file(Path(cfg["corpus"])), "prob_cache": cfg["out_dir"]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=None)
    ap.add_argument("--config", type=Path, default=Path("configs/paper2.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results/paper2_revision/prevalence"))
    ap.add_argument("--max-splits", type=int, default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(paper2.load_config(args.config), args.out, max_splits=args.max_splits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
