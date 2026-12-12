from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.analysis import rev_common as rc
from src.analysis.paper2_threshold import load_split, threshold_at_fpr, train_scores
from src.experiments import paper2

logger = logging.getLogger(__name__)

LEVELS: tuple[str, ...] = ("stratum", "stratum_platform", "stratum_platform_tld")
PROCEDURES: tuple[str, ...] = ("p1_all_train", "p2_last1", "p2_last2", "p3_platt", "p3_isotonic",
                               "p4_retrain_monthly", "p5_prev_month_benign")


def composition_cells(stratum: np.ndarray, plat_key: np.ndarray, tld: np.ndarray) -> pd.DataFrame:
    s = pd.Series(stratum, dtype=object).astype(str)
    is_plat = (s == "platform").to_numpy()
    pk = pd.Series(plat_key, dtype=object).fillna("unlisted").astype(str)
    l2 = s.where(~is_plat, s + "|" + pk)
    l3 = l2.where(is_plat, s + "|" + pd.Series(tld, dtype=object).astype(str))
    return pd.DataFrame({LEVELS[0]: s.to_numpy(), LEVELS[1]: l2.to_numpy(), LEVELS[2]: l3.to_numpy()})


def reweighted(fp: np.ndarray, n: np.ndarray, p_ref: np.ndarray, fpr_ref: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    has = n > 0
    w = np.where(has, p_ref, 0.0)
    mass = w.sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cell = np.where(has, fp / np.where(has, n, 1.0), 0.0)
        rw = (w * cell).sum(axis=-1) / mass
        ref = (w * fpr_ref).sum(axis=-1) / mass
    return np.nan_to_num(rw), np.nan_to_num(ref), mass / p_ref.sum()


def decompose(pred_te: np.ndarray, cells_te: pd.DataFrame, groups_te: np.ndarray, pred_tr: np.ndarray,
              cells_tr: pd.DataFrame, *, n_boot: int = rc.N_BOOT, seed: int = rc.SEED) -> dict[str, Any]:
    pred_te, pred_tr = np.asarray(pred_te, bool), np.asarray(pred_tr, bool)
    fine = LEVELS[-1]
    cats = pd.Index(pd.unique(pd.concat([cells_tr[fine], cells_te[fine]])))
    code_te, code_tr = cats.get_indexer(cells_te[fine]), cats.get_indexer(cells_tr[fine])
    c3 = len(cats)
    inv, n_groups = rc.group_index(groups_te)
    ones = np.ones(len(pred_te))
    n_gc = sparse.csr_matrix((ones, (inv, code_te)), shape=(n_groups, c3))
    fp_gc = sparse.csr_matrix((pred_te.astype(float), (inv, code_te)), shape=(n_groups, c3))
    fine_tab = pd.concat([cells_tr, cells_te]).drop_duplicates(fine).set_index(fine, drop=False).reindex(cats)
    maps, p_ref, f_ref = {}, {}, {}
    n_tr3 = np.bincount(code_tr, minlength=c3).astype(float)
    fp_tr3 = np.bincount(code_tr, weights=pred_tr.astype(float), minlength=c3)
    for lvl in LEVELS:
        lc = pd.Index(pd.unique(fine_tab[lvl]))
        m = sparse.csr_matrix((np.ones(c3), (np.arange(c3), lc.get_indexer(fine_tab[lvl]))), shape=(c3, len(lc)))
        maps[lvl] = m
        n_l, fp_l = n_tr3 @ m, fp_tr3 @ m
        p_ref[lvl] = n_l / n_l.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            f_ref[lvl] = np.nan_to_num(fp_l / n_l)
    fpr_ref = float(pred_tr.mean())

    def stats(n3: np.ndarray, fp3: np.ndarray) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {"fpr_test": fp3.sum(axis=-1) / n3.sum(axis=-1)}
        prev = out["fpr_test"]
        for lvl in LEVELS:
            rw, ref, mass = reweighted(fp3 @ maps[lvl], n3 @ maps[lvl], p_ref[lvl], f_ref[lvl])
            out[f"fpr_rw_{lvl}"], out[f"d_{lvl}"] = rw, prev - rw
            prev = rw
        out["residual_time"] = rw - ref
        out["coverage_term"] = ref - fpr_ref
        out["excess"] = out["fpr_test"] - fpr_ref
        out["ref_mass_covered"] = mass
        return out

    n_all = np.asarray(n_gc.sum(axis=0)).ravel()
    fp_all = np.asarray(fp_gc.sum(axis=0)).ravel()
    point = {k: float(v) for k, v in stats(n_all, fp_all).items()}
    boots: dict[str, list[np.ndarray]] = {k: [] for k in point}
    for w in rc.boot_multiplicities(n_groups, n_boot, seed):
        b = stats(np.asarray(w @ n_gc), np.asarray(w @ fp_gc))
        for k in boots:
            boots[k].append(np.asarray(b[k], float))
    res: dict[str, Any] = {"fpr_ref": fpr_ref, "n_benign_test": int(len(pred_te)),
                           "test_rows_in_ref_cells": float((n_all * (n_tr3 > 0)).sum() / n_all.sum())}
    for k, v in point.items():
        lo, hi = rc.ci(np.concatenate(boots[k]))
        res[k], res[f"{k}_lo"], res[f"{k}_hi"] = v, lo, hi
    return res


def run_c1(ctx: rc.Context, n_boot: int) -> pd.DataFrame:
    cfg = ctx.cfg
    (split,) = rc.make_splits(ctx, "temporal_fixed")
    sd = load_split(split, Path(cfg["out_dir"]) / "temporal_fixed" / "probs", ctx.groups,
                    inner_splits=int(cfg["stacking_inner_splits"]), seed=int(cfg["seed"]))
    tr, te = split.train, split.test
    ytr, yte = ctx.y[tr], ctx.y[te]
    scores = train_scores(sd.oof, ytr, sd.inner_fold, star_booster=str(cfg["star_booster"]), seed=int(cfg["seed"]))
    cells = composition_cells(ctx.stratum, ctx.plat_key, ctx.tld)
    btr, bte = tr[ytr == 0], te[yte == 0]
    rows = []
    for model in rc.MODELS:
        t = threshold_at_fpr(scores[model][ytr == 0], rc.ALPHA)
        pred_tr = scores[model][ytr == 0] >= t
        pred_te = sd.test_probs[model][yte == 0] >= t
        parts = [("all", np.ones(len(bte), bool))] + [(m, ctx.months[bte] == m) for m in sorted(set(ctx.months[bte]))]
        for month, sel in parts:
            r = decompose(pred_te[sel], cells.iloc[bte[sel]].reset_index(drop=True), ctx.groups[bte[sel]],
                          pred_tr, cells.iloc[btr].reset_index(drop=True), n_boot=n_boot)
            rows.append({"model": model, "test_month": month, "threshold": t, **r})
        logger.info("C1 %s done", model)
    return pd.DataFrame(rows)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0.0, 1.0)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(idx, minlength=bins).astype(float)
    conf = np.bincount(idx, weights=p, minlength=bins)
    acc = np.bincount(idx, weights=y, minlength=bins)
    ok = n > 0
    return float(np.sum(np.abs(acc[ok] - conf[ok])) / n.sum())


def calibrators(scores: np.ndarray, y: np.ndarray, seed: int = rc.SEED) -> dict[str, Any]:
    platt = LogisticRegression(C=1e6, max_iter=1000, random_state=seed).fit(scores.reshape(-1, 1), y)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(scores, y)
    return {"p3_platt": lambda s: platt.predict_proba(np.asarray(s).reshape(-1, 1))[:, 1],
            "p3_isotonic": lambda s: iso.predict(np.asarray(s))}


def run_c2(ctx: rc.Context, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = ctx.cfg
    inner, seed, star = int(cfg["stacking_inner_splits"]), int(cfg["seed"]), str(cfg["star_booster"])
    root = Path(cfg["out_dir"])
    (fix,) = rc.make_splits(ctx, "temporal_fixed")
    fsd = load_split(fix, root / "temporal_fixed" / "probs", ctx.groups, inner_splits=inner, seed=seed)
    ytr, yte = ctx.y[fix.train], ctx.y[fix.test]
    fscores = train_scores(fsd.oof, ytr, fsd.inner_fold, star_booster=star, seed=seed)
    tr_months = ctx.months[fix.train]
    last = sorted(set(tr_months))
    test_months = sorted(set(ctx.months[fix.test]))
    exp = {s.split_id.removeprefix("exp_"): s for s in rc.make_splits(ctx, "temporal_expanding")}
    pos_fix = pd.Series(np.arange(len(fix.test)), index=fix.test)
    exp_data: dict[str, tuple[Any, ...]] = {}
    for month in test_months:
        e = exp[month]
        esd = load_split(e, root / "temporal_expanding" / "probs", ctx.groups, inner_splits=inner, seed=seed)
        common = np.intersect1d(e.test, fix.test[ctx.months[fix.test] == month])
        pe = pd.Series(np.arange(len(e.test)), index=e.test).loc[common].to_numpy()
        es_all = train_scores(esd.oof, ctx.y[e.train], esd.inner_fold, star_booster=star, seed=seed)
        exp_data[month] = (e, esd, common, pos_fix.loc[common].to_numpy(), pe, es_all)
        logger.info("C2 expanding step %s loaded", month)
    rows, calib = [], []
    for model in rc.MODELS:
        s_tr, s_te = fscores[model], fsd.test_probs[model]
        ben = ytr == 0
        thr = {"p1_all_train": threshold_at_fpr(s_tr[ben], rc.ALPHA),
               "p2_last1": threshold_at_fpr(s_tr[ben & np.isin(tr_months, last[-1:])], rc.ALPHA),
               "p2_last2": threshold_at_fpr(s_tr[ben & np.isin(tr_months, last[-2:])], rc.ALPHA)}
        cal_te: dict[str, np.ndarray] = {}
        for name, f in calibrators(s_tr, ytr, seed).items():
            thr[name] = threshold_at_fpr(f(s_tr[ben]), rc.ALPHA)
            cal_te[name] = f(s_te)
        for name, p in (("raw", s_te), *cal_te.items()):
            calib.append({"model": model, "scores": name, "brier": float(np.mean((p - yte) ** 2)), "ece": ece(yte, p)})
        prev_t = thr["p1_all_train"]
        for month in test_months:
            e, esd, common, pf, pe, es_all = exp_data[month]
            yc, gc = ctx.y[common], ctx.groups[common]
            es = es_all[model]
            t4 = threshold_at_fpr(es[ctx.y[e.train] == 0], rc.ALPHA)
            dec = {k: s_te[pf] >= thr[k] for k in ("p1_all_train", "p2_last1", "p2_last2")}
            dec.update({k: cal_te[k][pf] >= thr[k] for k in cal_te})
            dec["p4_retrain_monthly"] = esd.test_probs[model][pe] >= t4
            dec["p5_prev_month_benign"] = s_te[pf] >= prev_t
            used = {**thr, "p4_retrain_monthly": t4, "p5_prev_month_benign": prev_t}
            inv, ng = rc.group_index(gc)
            for proc in PROCEDURES:
                pg = rc.group_counts(yc, dec[proc], inv, ng)
                r = rc.rates(*pg.sum(axis=0))
                b = rc.boot_rates(pg, n_boot)
                rows.append({"model": model, "procedure": proc, "test_month": month, "threshold": used[proc],
                             "fpr": r["fpr"], "fpr_lo": rc.ci(b["fpr"])[0], "fpr_hi": rc.ci(b["fpr"])[1],
                             "recall": r["recall"], "recall_lo": rc.ci(b["recall"])[0],
                             "recall_hi": rc.ci(b["recall"])[1], "tp": pg[:, 0].sum(), "fp": pg[:, 1].sum(),
                             "fn": pg[:, 2].sum(), "tn": pg[:, 3].sum(), "n_common": int(len(common)),
                             "same_as_p1": bool(np.array_equal(dec[proc], dec["p1_all_train"]))})
            month_ben = (ctx.months[fix.test] == month) & (yte == 0)
            prev_t = threshold_at_fpr(s_te[month_ben], rc.ALPHA)
        logger.info("C2 %s done", model)
    return pd.DataFrame(rows), pd.DataFrame(calib)


def c2_summary(by_month: pd.DataFrame) -> pd.DataFrame:
    g = by_month.groupby(["model", "procedure"], sort=False)
    s = g[["tp", "fp", "fn", "tn"]].sum()
    out = pd.DataFrame({"fpr": s["fp"] / (s["fp"] + s["tn"]), "recall": s["tp"] / (s["tp"] + s["fn"]),
                        "mean_abs_dev_fpr": g["fpr"].apply(lambda v: float(np.mean(np.abs(v - rc.ALPHA)))),
                        "max_fpr": g["fpr"].max(), "months_ci_contains_target":
                            g.apply(lambda d: int(((d["fpr_lo"] <= rc.ALPHA) & (d["fpr_hi"] >= rc.ALPHA)).sum()),
                                    include_groups=False),
                        "same_as_p1_all_months": g["same_as_p1"].all()})
    return out.reset_index()


def tables_md(c1: pd.DataFrame, by_month: pd.DataFrame, summ: pd.DataFrame, calib: pd.DataFrame) -> str:
    pct = lambda v: 100.0 * v  # noqa: E731
    lines = ["# Замечание 3: порог FPR 1 % на будущих месяцах (по кэшу, без обучения)", "",
             "## C1. Разложение превышения FPR после фиксированной границы (процентные пункты)", "",
             "_Порог по внеблочным оценкам обучающей части (2025-10 … 2026-05). Вклады состава: что убирает "
             "перевзвешивание benign теста к составу обучающей части; остаток: рост FPR внутри одинаковых ячеек._", ""]
    for month in ("all", *sorted(m for m in c1["test_month"].unique() if m != "all")):
        part = c1[c1["test_month"] == month]
        tab = pd.DataFrame({"model": part["model"], "FPR теста, %": pct(part["fpr_test"]),
                            "FPR эталона, %": pct(part["fpr_ref"]), "превышение": pct(part["excess"])})
        for lvl, name in zip(LEVELS, ("страта", "платформа", "TLD"), strict=True):
            tab[name] = [f"{pct(v):+.2f} [{pct(lo):+.2f}; {pct(hi):+.2f}]" for v, lo, hi in
                         zip(part[f"d_{lvl}"], part[f"d_{lvl}_lo"], part[f"d_{lvl}_hi"], strict=True)]
        tab["остаток (время)"] = [f"{pct(v):+.2f} [{pct(lo):+.2f}; {pct(hi):+.2f}]" for v, lo, hi in
                                  zip(part["residual_time"], part["residual_time_lo"], part["residual_time_hi"],
                                      strict=True)]
        tab["покрытие строк"] = part["test_rows_in_ref_cells"].to_numpy()
        lines += [f"### Тест: {month}", "", rc.md_table(tab, "{:.2f}"), ""]
    lines += ["## C2. Процедуры выбора порога: весь тестовый период (общие строки)", ""]
    for metric in ("fpr", "recall", "mean_abs_dev_fpr"):
        wide = summ.pivot(index="model", columns="procedure", values=metric).reindex(rc.MODELS)[list(PROCEDURES)]
        lines += [f"### {metric}", "", rc.md_table(wide.reset_index()), ""]
    lines += ["### FPR по месяцам (Voting*, Stacking*, TFIDF_LR), %", ""]
    for model in ("Voting*", "Stacking*", "TFIDF_LR"):
        part = by_month[by_month["model"] == model]
        wide = (100 * part.pivot(index="procedure", columns="test_month", values="fpr")).reindex(list(PROCEDURES))
        lines += [f"**{model}**", "", rc.md_table(wide.reset_index(), "{:.2f}"), ""]
    lines += ["### Калибровка на тесте фиксированной границы", "",
              rc.md_table(calib.pivot(index="model", columns="scores", values="ece").reindex(rc.MODELS).reset_index()
                          .rename(columns=lambda c: c if c == "model" else f"ECE {c}")), "",
              rc.md_table(calib.pivot(index="model", columns="scores", values="brier").reindex(rc.MODELS).reset_index()
                          .rename(columns=lambda c: c if c == "model" else f"Brier {c}")), ""]
    return "\n".join(lines)


def run(cfg: dict[str, Any], out: Path, *, n_boot: int = rc.N_BOOT) -> dict[str, Any]:
    ctx = rc.load_context(cfg, None)
    out.mkdir(parents=True, exist_ok=True)
    c1 = run_c1(ctx, n_boot)
    c1.to_csv(out / "c1_decomposition.csv", index=False)
    by_month, calib = run_c2(ctx, n_boot)
    summ = c2_summary(by_month)
    by_month.to_csv(out / "c2_by_month.csv", index=False)
    summ.to_csv(out / "c2_summary.csv", index=False)
    calib.to_csv(out / "c2_calibration.csv", index=False)
    (out / "tables.md").write_text(tables_md(c1, by_month, summ, calib), encoding="utf-8")
    meta = {"analysis": "C1, C2", "alpha": rc.ALPHA, "n_boot": n_boot, "seed": rc.SEED, "levels": list(LEVELS),
            "procedures": list(PROCEDURES), "models": list(rc.MODELS),
            "corpus_sha256": paper2.sha256_file(Path(cfg["corpus"])), "prob_cache": cfg["out_dir"]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=None)
    ap.add_argument("--config", type=Path, default=Path("configs/paper2.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results/paper2_revision/threshold"))
    ap.add_argument("--n-boot", type=int, default=rc.N_BOOT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(paper2.load_config(args.config), args.out, n_boot=args.n_boot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
