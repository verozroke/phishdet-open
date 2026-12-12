from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_metrics_ext
from src.experiments import paper2

logger = logging.getLogger(__name__)

PROTOCOLS: tuple[str, ...] = ("gkf", "temporal_expanding", "temporal_fixed")
DELTA_METRICS: tuple[str, ...] = ("f1", "precision", "recall", "fpr", "roc_auc", "mcc", "tpr_at_fpr_1pct")


def tld_of(url: str) -> str:
    host = urlsplit(url).hostname or ""
    return host.rstrip(".").rsplit(".", 1)[-1].lower()


def phish_only_tld_mask(tlds: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, list[str]]:
    tlds = np.asarray(tlds).astype(str)
    y = np.asarray(y).astype(bool)
    only = sorted(set(tlds[y]) - set(tlds[~y]))
    return y & np.isin(tlds, only), only


def reweighted_fpr(pred: np.ndarray, tlds: np.ndarray, ref_tlds: np.ndarray) -> tuple[float, float]:
    pred = np.asarray(pred, float)
    tlds = np.asarray(tlds).astype(str)
    if not len(pred):
        return float("nan"), 0.0
    ref = pd.Series(np.asarray(ref_tlds).astype(str)).value_counts(normalize=True)
    keep = np.isin(tlds, ref.index.to_numpy())
    if not keep.any():
        return float("nan"), 0.0
    t = tlds[keep]
    cur = pd.Series(t).value_counts(normalize=True)
    w = ref.reindex(t).to_numpy() / cur.reindex(t).to_numpy()
    return float(np.sum(w * pred[keep]) / np.sum(w)), float(keep.mean())


def removal_rows(split: paper2.Split, probs: dict[str, np.ndarray], *, y: np.ndarray, months: np.ndarray,
                 drop: np.ndarray, threshold: float) -> list[dict[str, Any]]:
    te = split.test
    parts: list[tuple[str, np.ndarray]] = [("all", np.arange(len(te)))]
    if split.per_month:
        parts += [(m, np.flatnonzero(months[te] == m)) for m in sorted(set(months[te]))]
    elif split.protocol == "temporal_expanding" and len(te):
        parts = [(str(months[te][0]), np.arange(len(te)))]
    rows = []
    for tag, sel in parts:
        keep = sel[~drop[te][sel]]
        for model, p in probs.items():
            full = compute_metrics_ext(y[te][sel], p[sel], threshold=threshold, rule="ge")
            red = compute_metrics_ext(y[te][keep], p[keep], threshold=threshold, rule="ge")
            row: dict[str, Any] = {"protocol": split.protocol, "split_id": split.split_id, "repeat": split.repeat,
                                   "fold": split.fold, "test_month": tag, "model": model,
                                   "n_test": int(len(sel)), "n_dropped": int(len(sel) - len(keep)),
                                   "n_test_phish": int(y[te][sel].sum())}
            for k in DELTA_METRICS:
                row[k] = full[k]
                row[f"{k}_no_tld"] = red[k]
                row[f"d_{k}"] = red[k] - full[k]
            rows.append(row)
    return rows


def reweight_rows(split: paper2.Split, probs: dict[str, np.ndarray], *, y: np.ndarray, months: np.ndarray,
                  tlds: np.ndarray, threshold: float) -> list[dict[str, Any]]:
    tr, te = split.train, split.test
    ref = tlds[tr][y[tr] == 0]
    rows = []
    for m in sorted(set(months[te])):
        sel = te[(months[te] == m) & (y[te] == 0)]
        pos = np.flatnonzero(np.isin(te, sel))
        for model, p in probs.items():
            pred = (p[pos] >= threshold).astype(float)
            fpr_w, cov = reweighted_fpr(pred, tlds[sel], ref)
            rows.append({"protocol": split.protocol, "split_id": split.split_id, "test_month": m, "model": model,
                         "fpr": float(pred.mean()) if len(pred) else float("nan"), "fpr_reweighted": fpr_w,
                         "coverage": cov, "n_benign": int(len(sel))})
    return rows


def summary_table(rows: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in rows.columns if c in DELTA_METRICS or c.endswith("_no_tld") or c.startswith("d_")]
    g = rows.groupby(["protocol", "test_month", "model"], sort=False)
    out = g[cols].mean()
    out["n_splits"] = g.size()
    out["dropped_share_of_phish"] = g["n_dropped"].sum() / g["n_test_phish"].sum()
    return out.reset_index()


def tables_md(summary: pd.DataFrame, rew: pd.DataFrame, info: dict[str, Any], models: list[str]) -> str:
    lines = ["# Post hoc: TLD, отсутствующие у benign (найдено после просмотра метрик; вариант А, 17.10.2026)", "",
             f"_TLD только у фишинга: {info['n_tlds']} ({info['n_rows']} URL = {info['share_phish']:.2%} фишинга). "
             "Метрики по кэшу `paper2`, порог 0,5; удаляется только фишинг с этими TLD (FPR не меняется)._", ""]
    titles = {"gkf": "GroupKFold 5 × 5", "temporal_expanding": "E3a, расширяющееся окно (среднее по 6 месяцам)",
              "temporal_fixed": "E3b, граница 2026-05 (тест 06–09 целиком)"}
    for proto, title in titles.items():
        s = summary[(summary["protocol"] == proto)]
        s = s[s["test_month"] == "all"] if proto != "temporal_expanding" else (
            s.groupby("model", sort=False)[[c for c in s.columns if c not in ("protocol", "test_month", "model")]]
            .mean().reset_index())
        if s.empty:
            continue
        s = s.set_index("model").reindex([m for m in models if m in set(s["model"])])
        lines += [f"## {title}", "", "| Модель | F1 | F1 без TLD | ΔF1, п. п. | Δrecall, п. п. | ΔROC-AUC, п. п. |",
                  "|---|---|---|---|---|---|"]
        for m, r in s.iterrows():
            lines.append(f"| {m} | {r['f1']:.4f} | {r['f1_no_tld']:.4f} | {100 * r['d_f1']:+.2f} | "
                         f"{100 * r['d_recall']:+.2f} | {100 * r['d_roc_auc']:+.2f} |")
        lines.append("")
    if not rew.empty:
        lines += ["## E3b: FPR по месяцам — исходный / перевзвешенный к составу TLD benign обучения (coverage)", "",
                  "| Модель | " + " | ".join(sorted(rew["test_month"].unique())) + " |",
                  "|---|" + "---|" * rew["test_month"].nunique()]
        for m in [x for x in models if x in set(rew["model"])]:
            r = rew[rew["model"] == m].set_index("test_month").sort_index()
            cells = [f"{v.fpr:.4f} / {v.fpr_reweighted:.4f} ({v.coverage:.0%})" for v in r.itertuples()]
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def run(cfg: dict[str, Any], out: Path, protocols: tuple[str, ...] = PROTOCOLS) -> dict[str, Any]:
    df = paper2.load_corpus(Path(cfg["corpus"]))
    y = df["label"].to_numpy().astype(np.int8)
    months = df["month"].to_numpy()
    tlds = np.array([tld_of(u) for u in df["url_canonical"]])
    drop, only = phish_only_tld_mask(tlds, y)
    models = list(cfg["models"])
    thr = float(cfg["threshold"])
    out.mkdir(parents=True, exist_ok=True)
    scratch = out / "_splits"
    rows: list[dict[str, Any]] = []
    rew: list[dict[str, Any]] = []
    for proto in protocols:
        splits, _ = paper2.make_splits(proto, df, cfg, scratch)
        for s in splits:
            d = Path(cfg["out_dir"]) / proto / "probs" / s.split_id
            if not np.array_equal(np.load(d / "test_idx.npy"), s.test):
                raise RuntimeError(f"{proto}/{s.split_id}: cached test indices differ from the split")
            probs = {m: np.load(d / f"{paper2._fname(m)}.npy") for m in models}
            rows += removal_rows(s, probs, y=y, months=months, drop=drop, threshold=thr)
            if proto == "temporal_fixed":
                rew += reweight_rows(s, probs, y=y, months=months, tlds=tlds, threshold=thr)
        logger.info("%s: %d splits", proto, len(splits))
    for f in sorted(scratch.rglob("*"), reverse=True):
        f.unlink() if f.is_file() else f.rmdir()
    scratch.rmdir()
    per_split = pd.DataFrame(rows)
    summary = summary_table(per_split)
    rew_df = pd.DataFrame(rew)
    per_split.to_csv(out / "per_split.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    if not rew_df.empty:
        rew_df.to_csv(out / "fpr_reweighted_e3b.csv", index=False)
    info = {"n_tlds": len(only), "n_rows": int(drop.sum()), "share_phish": float(drop.sum() / y.sum())}
    (out / "tables.md").write_text(tables_md(summary, rew_df, info, models), encoding="utf-8")
    pd.Series(only, name="tld").to_csv(out / "phish_only_tlds.csv", index=False)
    meta = {"analysis": "post hoc TLD sensitivity (option A, 17.10.2026)", **info, "protocols": list(protocols),
            "threshold": thr, "corpus": cfg["corpus"], "corpus_sha256": paper2.sha256_file(Path(cfg["corpus"])),
            "prob_cache": cfg["out_dir"], "reweighting_reference": "benign of the training period of E3b",
            "python": sys.version.split()[0], "platform": platform.platform()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=None)
    ap.add_argument("--config", type=Path, default=Path("configs/paper2.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results/paper2_tld"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    meta = run(paper2.load_config(args.config), args.out)
    logger.info("done: %d TLD, %d URL", meta["n_tlds"], meta["n_rows"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
