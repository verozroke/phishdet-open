from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from src.analysis import rev_common as rc
from src.analysis.paper2_rev_threshold import LEVELS, composition_cells
from src.analysis.paper2_threshold import load_split, threshold_at_fpr, train_scores
from src.experiments import paper2

logger = logging.getLogger(__name__)

FINE = LEVELS[-1]
RANK_EDGES: tuple[int, ...] = (1_000, 10_000, 100_000, 1_000_000)
RANK_LABELS: tuple[str, ...] = ("le1k", "le10k", "le100k", "le1m", "unlisted")
HEADLINE: tuple[str, ...] = ("TFIDF_LR", "Voting*", "Stacking*")
EXTRA: tuple[str, ...] = ("home", "rank", "home_rank")


def rank_bucket(domains: np.ndarray, ranks: dict[str, int]) -> np.ndarray:
    r = np.array([ranks.get(str(d), 0) for d in domains], dtype=np.int64)
    idx = np.searchsorted(np.asarray(RANK_EDGES), r, side="left")
    idx[r <= 0] = len(RANK_EDGES)
    return np.asarray(RANK_LABELS, dtype=object)[idx]


def load_ranks(path: Path) -> dict[str, int]:
    t = pd.read_csv(path, header=None, names=["rank", "domain"])
    return dict(zip(t["domain"].astype(str), t["rank"].astype(int), strict=True))


def segment_of(cell: str, dimension: str) -> str | None:
    stratum, _, rest = cell.partition("|")
    rest = rest.split("|")[0]
    if dimension == "stratum":
        return stratum
    if dimension == "platform":
        return rest if stratum == "platform" else None
    if dimension == "tld":
        return rest if stratum != "platform" else None
    raise ValueError(f"unknown dimension {dimension!r}")


def contributions(pred_te: np.ndarray, cell_te: np.ndarray, groups_te: np.ndarray, pred_tr: np.ndarray,
                  cell_tr: np.ndarray, *, n_boot: int = rc.N_BOOT, seed: int = rc.SEED) -> dict[str, Any]:
    pred_te, pred_tr = np.asarray(pred_te, bool), np.asarray(pred_tr, bool)
    cats = pd.Index(pd.unique(pd.Series(cell_tr, dtype=object)))
    code_tr = cats.get_indexer(pd.Series(cell_tr, dtype=object))
    code_te = cats.get_indexer(pd.Series(cell_te, dtype=object))
    keep = code_te >= 0
    c = len(cats)
    n_tr = np.bincount(code_tr, minlength=c).astype(float)
    p_ref = n_tr / n_tr.sum()
    f_ref = np.bincount(code_tr, weights=pred_tr.astype(float), minlength=c) / n_tr
    inv, n_groups = rc.group_index(np.asarray(groups_te)[keep])
    n_gc = sparse.csr_matrix((np.ones(int(keep.sum())), (inv, code_te[keep])), shape=(n_groups, c))
    fp_gc = sparse.csr_matrix((pred_te[keep].astype(float), (inv, code_te[keep])), shape=(n_groups, c))

    def contrib(n: np.ndarray, fp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        has = n > 0
        w = np.where(has, p_ref, 0.0)
        mass = w.sum(axis=-1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            cell = np.where(has, fp / np.where(has, n, 1.0), 0.0)
            out = np.where(has, w * (cell - f_ref), 0.0) / mass
        return np.nan_to_num(out), mass[..., 0]

    n_all, fp_all = np.asarray(n_gc.sum(axis=0)).ravel(), np.asarray(fp_gc.sum(axis=0)).ravel()
    point, mass = contrib(n_all, fp_all)
    boot = np.concatenate([contrib(np.asarray(w @ n_gc), np.asarray(w @ fp_gc))[0]
                           for w in rc.boot_multiplicities(n_groups, n_boot, seed)])
    present = n_all > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        fpr_te = np.where(present, fp_all / np.where(present, n_all, 1.0), np.nan)
    cells = pd.DataFrame({"cell": cats.to_numpy(), "weight": np.where(present, p_ref, 0.0) / float(mass),
                          "n_test": n_all.astype(int), "fpr_test": fpr_te, "fpr_ref": f_ref,
                          "contribution": point})[present].reset_index(drop=True)
    lo, hi = rc.ci(boot.sum(axis=1))
    return {"cells": cells, "all_cells": cats.to_numpy(), "boot": boot, "mass": float(mass),
            "residual": float(point.sum()), "residual_lo": lo, "residual_hi": hi,
            "test_rows_in_ref_cells": float(keep.mean())}


def by_dimension(res: dict[str, Any], dimension: str) -> pd.DataFrame:
    seg = np.array([segment_of(str(c), dimension) for c in res["all_cells"]], dtype=object)
    cells = res["cells"].assign(segment=[segment_of(str(c), dimension) for c in res["cells"]["cell"]])
    rows = []
    for s in sorted({x for x in seg if x is not None}):
        part = cells[cells["segment"] == s]
        if not len(part):
            continue
        lo, hi = rc.ci(res["boot"][:, seg == s].sum(axis=1))
        w = float(part["weight"].sum())
        rows.append({"dimension": dimension, "segment": s, "n_test": int(part["n_test"].sum()), "weight": w,
                     "fpr_test_rw": float((part["weight"] * part["fpr_test"]).sum() / w),
                     "fpr_ref_rw": float((part["weight"] * part["fpr_ref"]).sum() / w),
                     "contribution": float(part["contribution"].sum()), "contribution_lo": lo,
                     "contribution_hi": hi,
                     "share_of_residual": float(part["contribution"].sum() / res["residual"])
                     if res["residual"] else float("nan")})
    return pd.DataFrame(rows)


def run_c3(ctx: rc.Context, ranks: dict[str, int], n_boot: int, top: int = 8
           ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    cfg = ctx.cfg
    (split,) = rc.make_splits(ctx, "temporal_fixed")
    sd = load_split(split, Path(cfg["out_dir"]) / "temporal_fixed" / "probs", ctx.groups,
                    inner_splits=int(cfg["stacking_inner_splits"]), seed=int(cfg["seed"]))
    tr, te = split.train, split.test
    ytr, yte = ctx.y[tr], ctx.y[te]
    scores = train_scores(sd.oof, ytr, sd.inner_fold, star_booster=str(cfg["star_booster"]), seed=int(cfg["seed"]))
    fine = composition_cells(ctx.stratum, ctx.plat_key, ctx.tld)[FINE].to_numpy()
    home = np.where(ctx.df["is_homepage"].to_numpy(bool), "home", "deep").astype(object)
    rank = rank_bucket(ctx.df["etld1_icann"].astype(str).to_numpy(), ranks)
    rank = np.where(ctx.stratum == "platform", "platform", rank).astype(object)
    extra = {"home": fine + "|" + home, "rank": fine + "|" + rank, "home_rank": fine + "|" + home + "|" + rank}
    btr, bte = tr[ytr == 0], te[yte == 0]
    months = ["all", *sorted(set(ctx.months[bte]))]
    seg_rows, extra_rows, top_rows = [], [], []
    residual_all: dict[str, float] = {}
    for model in rc.MODELS:
        t = threshold_at_fpr(scores[model][ytr == 0], rc.ALPHA)
        pred_tr, pred_te = scores[model][ytr == 0] >= t, sd.test_probs[model][yte == 0] >= t
        for month in months:
            sel = np.ones(len(bte), bool) if month == "all" else ctx.months[bte] == month
            res = contributions(pred_te[sel], fine[bte[sel]], ctx.groups[bte[sel]], pred_tr, fine[btr], n_boot=n_boot)
            base = {"model": model, "test_month": month, "residual": res["residual"],
                    "residual_lo": res["residual_lo"], "residual_hi": res["residual_hi"]}
            for dim in ("stratum", "platform", "tld") if month == "all" else ("stratum",):
                part = by_dimension(res, dim)
                if dim != "stratum":
                    part = part.reindex(part["contribution"].abs().sort_values(ascending=False).index).head(top)
                seg_rows += [{**base, **r} for r in part.to_dict("records")]
            if month != "all":
                continue
            residual_all[model] = res["residual"]
            cells = res["cells"].reindex(res["cells"]["contribution"].abs().sort_values(ascending=False).index)
            top_rows += [{"model": model, **r} for r in cells.head(top).to_dict("records")]
            extra_rows.append({"model": model, "level": FINE, "residual": res["residual"],
                               "residual_lo": res["residual_lo"], "residual_hi": res["residual_hi"],
                               "ref_mass_covered": res["mass"],
                               "test_rows_in_ref_cells": res["test_rows_in_ref_cells"]})
            for name in EXTRA:
                r = contributions(pred_te, extra[name][bte], ctx.groups[bte], pred_tr, extra[name][btr], n_boot=n_boot)
                extra_rows.append({"model": model, "level": f"{FINE}+{name}", "residual": r["residual"],
                                   "residual_lo": r["residual_lo"], "residual_hi": r["residual_hi"],
                                   "ref_mass_covered": r["mass"],
                                   "test_rows_in_ref_cells": r["test_rows_in_ref_cells"]})
        logger.info("C3 %s done", model)
    return pd.DataFrame(seg_rows), pd.DataFrame(extra_rows), pd.DataFrame(top_rows), residual_all


def tables_md(seg: pd.DataFrame, extra: pd.DataFrame, top: pd.DataFrame) -> str:
    pct = ["residual", "residual_lo", "residual_hi", "fpr_test_rw", "fpr_ref_rw", "contribution", "contribution_lo",
           "contribution_hi", "fpr_test", "fpr_ref"]

    def p(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c in pct:
            if c in out:
                out[c] = 100 * out[c]
        return out

    lines = ["# C3. Где находится остаток превышения FPR после фиксированной границы (post hoc)", "",
             "Порог t(1 %) по обучающей части; остаток — превышение FPR benign теста над эталоном при одинаковом "
             "составе (страта, платформа, TLD). Значения FPR и вкладов в процентных пунктах; `weight` — доля "
             "сегмента в составе эталона; `share_of_residual` — доля остатка.", ""]
    for model in HEADLINE:
        s = seg[seg["model"] == model]
        lines += [f"## {model}", "", "### По страте, весь период и по месяцам", "",
                  rc.md_table(p(s[s["dimension"] == "stratum"]).drop(columns=["model", "dimension"]), "{:.3f}"), ""]
        for dim, title in (("platform", "Платформы с наибольшим вкладом"), ("tld", "TLD с наибольшим вкладом")):
            part = p(s[(s["dimension"] == dim) & (s["test_month"] == "all")])
            lines += [f"### {title}", "", rc.md_table(part.drop(columns=[
                "model", "dimension", "test_month", "residual", "residual_lo", "residual_hi"]), "{:.3f}"), ""]
        lines += ["### Остаток после добавления признаков к ячейкам", "",
                  rc.md_table(p(extra[extra["model"] == model]).drop(columns=["model"]), "{:.3f}"), ""]
    lines += ["## Все модели: остаток после добавления признаков к ячейкам", "",
              rc.md_table(p(extra).pivot(index="model", columns="level", values="residual")
                          .reindex(list(rc.MODELS)).reset_index(), "{:.3f}"), "",
              "## Крупнейшие ячейки по модулю вклада", "",
              rc.md_table(p(top[top["model"].isin(HEADLINE)]), "{:.3f}"), ""]
    return "\n".join(lines)


def run(cfg: dict[str, Any], out: Path, *, tranco: Path, n_boot: int = rc.N_BOOT) -> dict[str, Any]:
    ctx = rc.load_context(cfg, None)
    out.mkdir(parents=True, exist_ok=True)
    seg, extra, top, residual = run_c3(ctx, load_ranks(tranco), n_boot)
    check = float("nan")
    c1_file = out / "c1_decomposition.csv"
    if c1_file.exists():
        c1 = pd.read_csv(c1_file)
        ref = c1[c1["test_month"] == "all"].set_index("model")["residual_time"]
        check = float(max(abs(residual[m] - ref[m]) for m in residual))
        if check > 1e-9:
            raise RuntimeError(f"C3 residual differs from C1 residual_time by {check:.2e}")
    seg.to_csv(out / "c3_residual_by_segment.csv", index=False)
    extra.to_csv(out / "c3_extra_levels.csv", index=False)
    top.to_csv(out / "c3_top_cells.csv", index=False)
    (out / "tables_residual.md").write_text(tables_md(seg, extra, top), encoding="utf-8")
    meta = {"analysis": "C3 (post hoc, 12.12.2026)", "alpha": rc.ALPHA, "n_boot": n_boot, "seed": rc.SEED,
            "rank_edges": list(RANK_EDGES), "tranco": str(tranco), "max_abs_diff_vs_c1_residual": check,
            "corpus_sha256": paper2.sha256_file(Path(cfg["corpus"])), "prob_cache": cfg["out_dir"]}
    (out / "meta_residual.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=None)
    ap.add_argument("--config", type=Path, default=Path("configs/paper2.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results/paper2_revision/threshold"))
    ap.add_argument("--tranco", type=Path, default=Path("data/external/tranco_top1m.csv"))
    ap.add_argument("--n-boot", type=int, default=rc.N_BOOT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(paper2.load_config(args.config), args.out, tranco=args.tranco, n_boot=args.n_boot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
