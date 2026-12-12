from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analysis import rev_common as rc
from src.evaluation.stats import holm, paired_group_bootstrap
from src.experiments import paper2

logger = logging.getLogger(__name__)

BOOT_METRICS: tuple[str, ...] = ("f1", "recall", "fpr")
SEGMENTS: tuple[str, ...] = ("all", "platform", "nonplatform")


def correction(y: np.ndarray, base: np.ndarray, ens: np.ndarray) -> dict[str, float]:
    y, base, ens = (np.asarray(v).astype(bool) for v in (y, base, ens))
    fn_b, fp_b = y & ~base, ~y & base
    fixed_fn, fixed_fp = int((fn_b & ens).sum()), int((fp_b & ~ens).sum())
    new_fn, new_fp = int((y & base & ~ens).sum()), int((~y & ~base & ens).sum())
    n_err = int(fn_b.sum() + fp_b.sum())
    return {"base_fn": int(fn_b.sum()), "base_fp": int(fp_b.sum()),
            "fn_fixed_share": fixed_fn / fn_b.sum() if fn_b.any() else 0.0,
            "fp_fixed_share": fixed_fp / fp_b.sum() if fp_b.any() else 0.0,
            "new_fn": new_fn, "new_fp": new_fp,
            "net_errors_change_share": (new_fn + new_fp - fixed_fn - fixed_fp) / n_err if n_err else 0.0}


def error_association(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    y, a, b = (np.asarray(v).astype(bool) for v in (y, a, b))
    ea, eb = a != y, b != y
    n11, n10 = float((ea & eb).sum()), float((ea & ~eb).sum())
    n01, n00 = float((~ea & eb).sum()), float((~ea & ~eb).sum())
    den = np.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    q_den = n11 * n00 + n10 * n01
    return {"phi": float((n11 * n00 - n10 * n01) / den) if den > 0 else 0.0,
            "yule_q": float((n11 * n00 - n10 * n01) / q_den) if q_den > 0 else 0.0,
            "double_fault": n11 / len(y), "err_a": float(ea.mean()), "err_b": float(eb.mean()),
            "b_errors_where_a_right": n01 / (n01 + n11) if n01 + n11 else 0.0}


def run_f3(ctx: rc.Context, max_splits: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    corr, assoc = [], []
    seg_mask = {"all": np.ones(len(ctx.y), bool), "platform": ctx.platform, "nonplatform": ~ctx.platform}
    for proto in ("gkf", "temporal_fixed"):
        for split, probs in rc.iter_splits(ctx, proto, max_splits=max_splits):
            te = split.test
            yt = ctx.y[te]
            for kind in rc.KINDS:
                dec = {m: probs[m] >= rc.threshold_for(ctx, split, m, kind) for m in rc.MODELS}
                for seg in SEGMENTS:
                    sel = seg_mask[seg][te]
                    for ens in rc.ENSEMBLES:
                        corr.append({"protocol": proto, "split_id": split.split_id, "kind": kind, "segment": seg,
                                     "ensemble": ens, **correction(yt[sel], dec["TFIDF_LR"][sel], dec[ens][sel])})
                    assoc.append({"protocol": proto, "split_id": split.split_id, "kind": kind, "segment": seg,
                                  **error_association(yt[sel], dec["CatBoost"][sel], dec["TFIDF_LR"][sel])})
    c, a = pd.DataFrame(corr), pd.DataFrame(assoc)
    return (c.groupby(["protocol", "kind", "segment", "ensemble"], sort=False).mean(numeric_only=True).reset_index(),
            a.groupby(["protocol", "kind", "segment"], sort=False).mean(numeric_only=True).reset_index())


def nb_se(values: np.ndarray, n_train: float, n_test: float) -> float:
    v = np.asarray(values, float)
    return float(np.sqrt((1.0 / len(v) + n_test / n_train) * v.var(ddof=1)))


def temporal_drop(ctx: rc.Context, n_boot: int) -> pd.DataFrame:
    t = float(ctx.cfg["threshold"])
    gkf = pd.read_csv(Path(ctx.cfg["out_dir"]) / "gkf" / "per_split.csv")
    rows = []
    for proto in ("temporal_fixed", "temporal_expanding"):
        boots: dict[str, dict[str, list[np.ndarray]]] = {m: {k: [] for k in ("f1", "recall")} for m in rc.MODELS}
        point: dict[str, dict[str, list[float]]] = {m: {k: [] for k in ("f1", "recall")} for m in rc.MODELS}
        for i, (split, probs) in enumerate(rc.iter_splits(ctx, proto)):
            inv, ng = rc.group_index(ctx.groups[split.test])
            for m in rc.MODELS:
                pg = rc.group_counts(ctx.y[split.test], probs[m] >= t, inv, ng)
                b = rc.boot_rates(pg, n_boot, rc.SEED + i)
                r = rc.rates(*pg.sum(axis=0))
                for k in ("f1", "recall"):
                    boots[m][k].append(b[k])
                    point[m][k].append(r[k])
        for m in rc.MODELS:
            g = gkf[gkf["model"] == m]
            for k in ("f1", "recall"):
                est = float(np.mean(point[m][k]))
                bdist = np.mean(np.stack(boots[m][k]), axis=0)
                se_b = float(bdist.std(ddof=1))
                se_g = nb_se(g[k].to_numpy(), float(g["n_train"].mean()), float(g["n_test"].mean()))
                drop = float(g[k].mean()) - est
                se = float(np.hypot(se_b, se_g))
                rows.append({"protocol": proto, "model": m, "metric": k, "gkf_mean": float(g[k].mean()),
                             "temporal": est, "temporal_lo": rc.ci(bdist)[0], "temporal_hi": rc.ci(bdist)[1],
                             "drop": drop, "drop_lo": drop - 1.96 * se, "drop_hi": drop + 1.96 * se,
                             "se_boot": se_b, "se_gkf_nb": se_g})
    return pd.DataFrame(rows)


def pairwise_temporal(ctx: rc.Context, n_boot: int) -> pd.DataFrame:
    t = float(ctx.cfg["threshold"])
    out = []
    for proto in ("temporal_fixed", "temporal_expanding"):
        ys, gs, ps = [], [], {m: [] for m in rc.MODELS}
        for split, probs in rc.iter_splits(ctx, proto):
            ys.append(ctx.y[split.test])
            gs.append(ctx.groups[split.test])
            for m in rc.MODELS:
                ps[m].append(probs[m])
        y, g = np.concatenate(ys), np.concatenate(gs)
        p = {m: np.concatenate(v) for m, v in ps.items()}
        rows = []
        for i, a in enumerate(rc.MODELS):
            for b in rc.MODELS[i + 1:]:
                res = paired_group_bootstrap(y, p[a], p[b], g, metrics=BOOT_METRICS, n_boot=n_boot, seed=rc.SEED,
                                             threshold=t)
                rows += [{"protocol": proto, "model_a": a, "model_b": b, "metric": k, "diff": r.diff,
                          "ci_low": r.ci_low, "ci_high": r.ci_high, "p": r.p} for k, r in res.items()]
        df = pd.DataFrame(rows)
        df["p_holm"] = np.nan
        for _, idx in df.groupby("metric").groups.items():
            df.loc[idx, "p_holm"] = holm(df.loc[idx, "p"].to_numpy())
        out.append(df)
        logger.info("F4 pairwise %s done", proto)
    return pd.concat(out, ignore_index=True)


def retrain_gain(ctx: rc.Context, n_boot: int) -> pd.DataFrame:
    t = float(ctx.cfg["threshold"])
    (fix,) = rc.make_splits(ctx, "temporal_fixed")
    pf = rc.load_probs(ctx, fix)
    pos_f = pd.Series(np.arange(len(fix.test)), index=fix.test)
    rows = []
    for e, pe in rc.iter_splits(ctx, "temporal_expanding"):
        month = e.split_id.removeprefix("exp_")
        common = np.intersect1d(e.test, fix.test[ctx.months[fix.test] == month])
        if not len(common) or month == min(ctx.months[fix.test]):
            continue
        ie = pd.Series(np.arange(len(e.test)), index=e.test).loc[common].to_numpy()
        jf = pos_f.loc[common].to_numpy()
        for m in rc.MODELS:
            res = paired_group_bootstrap(ctx.y[common], pe[m][ie], pf[m][jf], ctx.groups[common],
                                         metrics=BOOT_METRICS, n_boot=n_boot, seed=rc.SEED, threshold=t)
            rows += [{"test_month": month, "model": m, "metric": k, "gain": r.diff, "ci_low": r.ci_low,
                      "ci_high": r.ci_high, "p": r.p, "n_common": int(len(common))} for k, r in res.items()]
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    for _, idx in df.groupby(["model", "metric"]).groups.items():
        df.loc[idx, "p_holm"] = holm(df.loc[idx, "p"].to_numpy())
    return df


def fit_cost(prob_root: Path, inner_splits: int) -> pd.DataFrame:
    recs = [json.loads(f.read_text()) for f in sorted(prob_root.glob("*/fit_seconds.json"))]
    t = pd.DataFrame(recs).mean()
    rows = [{"model": m, "fit_s": float(t[m]), "note": "одно обучение на обучающей части"}
            for m in ("RandomForest", "CatBoost", "TFIDF_LR") if m in t]
    for name, a in (("Voting", "RandomForest"), ("Voting*", "CatBoost")):
        rows.append({"model": name, "fit_s": float(t[a] + t["TFIDF_LR"]), "note": "две ветви"})
    for name, a in (("Stacking", "RandomForest"), ("Stacking*", "CatBoost")):
        rows.append({"model": name, "fit_s": float(t[a] + t["TFIDF_LR"] + t[f"oof_{a}"] + t["oof_TFIDF_LR"]),
                     "note": f"две ветви и {inner_splits} внутренних обучения каждой ветви"})
    out = pd.DataFrame(rows)
    out["relative_to_tfidf"] = out["fit_s"] / float(t["TFIDF_LR"])
    out["n_splits"] = len(recs)
    return out


def tables_md(corr: pd.DataFrame, assoc: pd.DataFrame, drop: pd.DataFrame, pairs: pd.DataFrame, gain: pd.DataFrame,
              cost: pd.DataFrame) -> str:
    lines = ["# Замечание 6: взаимодополняемость, статистика временной части, стоимость", "",
             "## F3. Ошибки n-граммной модели, исправленные ансамблем (средние по разбиениям)", "",
             rc.md_table(corr[corr["segment"] == "all"]), "", "### По сегментам, GroupKFold", "",
             rc.md_table(corr[(corr["segment"] != "all") & (corr["protocol"] == "gkf")]), "",
             "### Связь ошибок ветвей CatBoost (A) и TFIDF_LR (B)", "", rc.md_table(assoc), "",
             "## F4(а). Временные протоколы: интервалы и падение относительно GroupKFold (порог 0,5)", "",
             rc.md_table(drop), "",
             "## F4(б). Попарные разности моделей (значимые после Холма отмечены p_holm < 0,05)", ""]
    for proto in ("temporal_fixed", "temporal_expanding"):
        for k in BOOT_METRICS:
            part = pairs[(pairs["protocol"] == proto) & (pairs["metric"] == k)]
            lines += [f"### {proto}, {k}", "", rc.md_table(part[["model_a", "model_b", "diff", "ci_low", "ci_high",
                                                                  "p_holm"]]), ""]
    lines += ["## F4(в). Выигрыш переобучения на общих строках (расширяющееся окно − замороженная модель)", ""]
    for k in BOOT_METRICS:
        part = gain[gain["metric"] == k]
        lines += [f"### {k}", "", rc.md_table(part[["test_month", "model", "gain", "ci_low", "ci_high", "p_holm"]]), ""]
    lines += ["## F6. Время обучения (основной прогон, ноутбук автора)", "", rc.md_table(cost, "{:.1f}"), ""]
    return "\n".join(lines)


def run(cfg: dict[str, Any], out: Path, *, n_boot: int = rc.N_BOOT, max_splits: int | None = None,
        e6: Path = Path("results/paper2_e6/per_split.csv")) -> dict[str, Any]:
    ctx = rc.load_context(cfg, e6)
    out.mkdir(parents=True, exist_ok=True)
    corr, assoc = run_f3(ctx, max_splits)
    drop = temporal_drop(ctx, n_boot)
    pairs = pairwise_temporal(ctx, n_boot)
    gain = retrain_gain(ctx, n_boot)
    cost = fit_cost(Path(cfg["out_dir"]) / "gkf" / "probs", int(cfg["stacking_inner_splits"]))
    for name, df in (("f3_correction", corr), ("f3_error_association", assoc), ("f4_temporal_drop", drop),
                     ("f4_pairwise", pairs), ("f4_retrain_gain", gain), ("f6_fit_cost", cost)):
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "tables.md").write_text(tables_md(corr, assoc, drop, pairs, gain, cost), encoding="utf-8")
    meta = {"analysis": "F3, F4, F6", "n_boot": n_boot, "seed": rc.SEED, "models": list(rc.MODELS),
            "alpha": rc.ALPHA, "corpus_sha256": paper2.sha256_file(Path(cfg["corpus"])), "prob_cache": cfg["out_dir"]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=None)
    ap.add_argument("--config", type=Path, default=Path("configs/paper2.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results/paper2_revision/ensemble"))
    ap.add_argument("--n-boot", type=int, default=rc.N_BOOT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(paper2.load_config(args.config), args.out, n_boot=args.n_boot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
