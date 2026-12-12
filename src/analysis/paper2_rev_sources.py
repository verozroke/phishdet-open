from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

from src.analysis import rev_common as rc
from src.evaluation.stats import pairwise_tests
from src.experiments import paper2

logger = logging.getLogger(__name__)

PROTOCOLS: tuple[str, ...] = ("gkf", "temporal_fixed")
MIN_CELL = 30
POPULAR_TOP_N = 100_000


def platform_cells(platform: np.ndarray, plat_key: np.ndarray, y: np.ndarray, listed: frozenset[str],
                   min_cell: int = MIN_CELL) -> np.ndarray:
    key = pd.Series(plat_key, dtype=object)
    tab = pd.DataFrame({"k": key, "y": np.asarray(y)})[key.isin(listed).to_numpy() & np.asarray(platform, bool)]
    cnt = tab.groupby(["k", "y"]).size().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)
    own = set(cnt.index[(cnt[0] >= min_cell) & (cnt[1] >= min_cell)])
    cells = np.where(key.isin(own).to_numpy(), key.to_numpy(), "other_platform").astype(object)
    cells[~np.asarray(platform, bool)] = "nonplatform"
    return cells


def composition_weights(cells: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    y = np.asarray(y).astype(bool)
    c = pd.Series(cells, dtype=object)
    n_ph, n_be = c[y].value_counts(), c[~y].value_counts()
    covered = [k for k in n_ph.index if n_be.get(k, 0) > 0]
    w = np.zeros(len(y))
    keep_ph = y & c.isin(covered).to_numpy()
    w[keep_ph] = 1.0
    dropped = 1.0 - (keep_ph.sum() / y.sum() if y.any() else 1.0)
    if not covered or not (~y).any():
        return w, float(dropped)
    share_ph = n_ph[covered] / n_ph[covered].sum()
    share_be = n_be / n_be.sum()
    ratio = (share_ph / share_be[covered]).to_dict()
    wb = c[~y].map(ratio).fillna(0.0).to_numpy()
    w[~y] = wb * ((~y).sum() / wb.sum()) if wb.sum() > 0 else 0.0
    return w, float(dropped)


def subset_rows(ctx: rc.Context, split: paper2.Split, probs: dict[str, np.ndarray],
                subsets: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    te = split.test
    yt = ctx.y[te]
    rows: list[dict[str, Any]] = []
    for name, keep in subsets.items():
        sel = np.flatnonzero(keep[te])
        w, dropped = None, 0.0
        if name == "reweighted":
            cells = platform_cells(ctx.platform[te][sel], ctx.plat_key[te][sel], yt[sel], ctx.listed)
            w, dropped = composition_weights(cells, yt[sel])
        for model in rc.MODELS:
            for kind in rc.KINDS:
                t = rc.threshold_for(ctx, split, model, kind)
                r = rc.rates(*rc.confusion(yt[sel], probs[model][sel] >= t, w))
                rows.append({"protocol": split.protocol, "split_id": split.split_id, "subset": name, "model": model,
                             "kind": kind, **r, "n_train": int(len(split.train)), "n_test": int(len(sel)),
                             "n_test_phish": int(yt[sel].sum()), "dropped_phish_share": dropped})
    return rows


def clean_info(ctx: rc.Context) -> dict[str, Any]:
    y = ctx.y.astype(bool)
    a, b = ctx.deficit & y, ctx.phish_only_tld & y
    n = int(y.sum())
    return {"phishing": n, "deficit_platforms": ctx.deficit_platforms,
            "phish_on_deficit_platforms": int(a.sum()), "phish_only_tld": int(b.sum()),
            "intersection": int((a & b).sum()), "union": int((a | b).sum()),
            "union_share": float((a | b).sum() / n), "benign_removed": int((ctx.deficit & ~y).sum()),
            "clean_rows": int((~ctx.deficit & ~ctx.phish_only_tld).sum())}


def tranco_shares(ctx: rc.Context, early: pd.DataFrame, popular_top_n: int = POPULAR_TOP_N) -> dict[str, Any]:
    rank = dict(zip(early["domain"], early["rank"], strict=True))
    df = ctx.df
    nonplat = (ctx.y == 0) & (ctx.stratum != "platform")
    dom = df.loc[nonplat, "etld1_icann"]
    r = dom.map(rank)
    strat = pd.Series(ctx.stratum[nonplat], index=dom.index)
    by_dom = pd.DataFrame({"d": dom, "in": r.notna()}).drop_duplicates("d")
    pop = strat == "popular"
    out = {"benign_nonplatform_urls": int(nonplat.sum()), "urls_in_early_list": float(r.notna().mean()),
           "domains": int(len(by_dom)), "domains_in_early_list": float(by_dom["in"].mean()),
           "popular_urls": int(pop.sum()),
           "popular_urls_in_early_list": float(r[pop].notna().mean()),
           "popular_urls_still_popular": float((r[pop] <= popular_top_n).mean()),
           "longtail_urls": int((~pop).sum()), "longtail_urls_in_early_list": float(r[~pop].notna().mean()),
           "longtail_urls_popular_in_early_list": float((r[~pop] <= popular_top_n).mean())}
    by_month = pd.DataFrame({"month": ctx.months[nonplat], "in": r.notna().to_numpy()}).groupby("month")["in"].mean()
    out["urls_in_early_list_by_month"] = {k: float(v) for k, v in by_month.items()}
    return out


def summarize(per_split: pd.DataFrame) -> pd.DataFrame:
    key = ["protocol", "split_id", "model", "kind"]
    base = per_split[per_split["subset"] == "all"][[*key, *rc.RATE_NAMES]]
    m = per_split.merge(base, on=key, suffixes=("", "_all"))
    for k in rc.RATE_NAMES:
        m[f"d_{k}"] = m[k] - m[f"{k}_all"]
    cols = [*rc.RATE_NAMES, *[f"d_{k}" for k in rc.RATE_NAMES]]
    g = m.groupby(["protocol", "subset", "kind", "model"], sort=False)
    out = g[cols].mean().join(g[list(rc.RATE_NAMES)].std(ddof=1), rsuffix="_std")
    out["n_test"] = g["n_test"].mean()
    out["dropped_phish_share"] = g["dropped_phish_share"].mean()
    out["n_splits"] = g.size()
    return out.reset_index()


def ranking_check(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (proto, kind), part in summary.groupby(["protocol", "kind"], sort=False):
        metric = "f1" if kind == "t05" else "recall"
        base = part[part["subset"] == "all"].set_index("model")[metric].reindex(rc.MODELS)
        for sub, p in part.groupby("subset", sort=False):
            if sub == "all":
                continue
            v = p.set_index("model")[metric].reindex(rc.MODELS)
            rho = float(sps.spearmanr(base, v).statistic)
            rows.append({"protocol": proto, "kind": kind, "metric": metric, "subset": sub, "spearman": rho,
                         "best_all": base.idxmax(), "best_subset": v.idxmax(),
                         "order_subset": " > ".join(v.sort_values(ascending=False).index)})
    return pd.DataFrame(rows)


def subset_stats(per_split: pd.DataFrame, subset: str) -> pd.DataFrame:
    out = []
    for kind, metric in (("t05", "f1"), ("t1pct", "recall")):
        sel = per_split[(per_split["protocol"] == "gkf") & (per_split["subset"] == subset) & (per_split["kind"] == kind)]
        if sel["split_id"].nunique() < 2:
            continue
        st = pairwise_tests(sel, metric, reference="Voting*", models=list(rc.MODELS))
        st.insert(0, "kind", kind)
        out.append(st)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def tables_md(summary: pd.DataFrame, rank: pd.DataFrame, info: dict[str, Any], stats: dict[str, pd.DataFrame],
              tranco: dict[str, Any] | None) -> str:
    lines = ["# Замечания 1 и 2: чувствительность к источникам (по кэшу, без обучения)", "",
             f"«Чистая» подвыборка: фишинг на платформах с дефицитом benign {info['phish_on_deficit_platforms']}, "
             f"фишинг с TLD только у фишинга {info['phish_only_tld']}, пересечение {info['intersection']}, "
             f"объединение {info['union']} ({info['union_share']:.2%} фишинга); удалено benign {info['benign_removed']}.", ""]
    if tranco is not None:
        lines += ["## A1. Ранний список Tranco", "", "```json", json.dumps(tranco, indent=1, ensure_ascii=False), "```", ""]
    names = {"gkf": "GroupKFold 5 × 5", "temporal_fixed": "фиксированная граница"}
    kinds = {"t05": "порог 0,5", "t1pct": "рабочая точка FPR 1 % (порог по обучающей части)"}
    for proto in PROTOCOLS:
        for kind in rc.KINDS:
            part = summary[(summary["protocol"] == proto) & (summary["kind"] == kind)]
            if part.empty:
                continue
            for metric in ("f1", "recall", "fpr", "precision"):
                wide = part.pivot(index="model", columns="subset", values=metric).reindex(rc.MODELS)
                wide = wide[[c for c in ("all", "nonplatform", "platform", "reweighted", "clean", "tranco_early")
                             if c in wide.columns]]
                lines += [f"## {names[proto]}, {kinds[kind]}: {metric}", "", rc.md_table(wide.reset_index()), ""]
    if not rank.empty:
        lines += ["## Сохранение ранжирования", "", rc.md_table(rank), ""]
    for sub, st in stats.items():
        if st.empty:
            continue
        cols = ["kind", "metric", "model_b", "mean_a", "mean_b", "mean_diff", "wins_a", "wins_b", "p_nb_holm"]
        lines += [f"## Voting* против остальных на подвыборке `{sub}` (GroupKFold, Холм по 6 сравнениям)", "",
                  rc.md_table(st[cols]), ""]
    return "\n".join(lines)


def run(cfg: dict[str, Any], out: Path, *, tranco_early: Path | None = None, protocols: Sequence[str] = PROTOCOLS,
        max_splits: int | None = None, e6: Path = Path("results/paper2_e6/per_split.csv")) -> dict[str, Any]:
    ctx = rc.load_context(cfg, e6)
    y = ctx.y.astype(bool)
    subsets: dict[str, np.ndarray] = {
        "all": np.ones(len(y), bool),
        "platform": ctx.platform,
        "nonplatform": ~ctx.platform,
        "reweighted": ~ctx.deficit,
        "clean": ~ctx.deficit & ~ctx.phish_only_tld,
        "no_deficit": ~ctx.deficit,
        "no_tld": ~ctx.phish_only_tld,
    }
    tranco: dict[str, Any] | None = None
    if tranco_early is not None:
        early = pd.read_csv(tranco_early, header=None, names=["rank", "domain"])
        tranco = tranco_shares(ctx, early)
        in_early = ctx.df["etld1_icann"].isin(set(early["domain"])).to_numpy()
        subsets["tranco_early"] = y | (ctx.stratum == "platform") | in_early
        tranco["file"] = str(tranco_early)
        tranco["sha256"] = paper2.sha256_file(tranco_early)
        tranco["benign_removed"] = int((~subsets["tranco_early"]).sum())
    rows: list[dict[str, Any]] = []
    for proto in protocols:
        for split, probs in rc.iter_splits(ctx, proto, max_splits=max_splits):
            rows += subset_rows(ctx, split, probs, subsets)
            logger.info("%-15s %s", proto, split.split_id)
    per_split = pd.DataFrame(rows)
    summary = summarize(per_split)
    rank = ranking_check(summary)
    info = clean_info(ctx)
    stats = {s: subset_stats(per_split, s) for s in ("clean", "tranco_early") if s in subsets}
    out.mkdir(parents=True, exist_ok=True)
    per_split.to_csv(out / "per_split.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    rank.to_csv(out / "ranking.csv", index=False)
    for s, st in stats.items():
        if not st.empty:
            st.to_csv(out / f"stats_{s}.csv", index=False)
    (out / "tables.md").write_text(tables_md(summary, rank, info, stats, tranco), encoding="utf-8")
    meta = {"analysis": "A1-A2, B1-B3", "models": list(rc.MODELS), "alpha": rc.ALPHA, "min_cell": MIN_CELL,
            "protocols": list(protocols), "clean": info, "tranco_early": tranco, "subsets": list(subsets),
            "corpus_sha256": paper2.sha256_file(Path(cfg["corpus"])), "prob_cache": cfg["out_dir"]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=None)
    ap.add_argument("--config", type=Path, default=Path("configs/paper2.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results/paper2_revision/sources"))
    ap.add_argument("--tranco-early", type=Path, default=None, help="ранний список Tranco (rank,domain без заголовка)")
    ap.add_argument("--max-splits", type=int, default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    meta = run(paper2.load_config(args.config), args.out, tranco_early=args.tranco_early, max_splits=args.max_splits)
    logger.info("done: %s", json.dumps(meta["clean"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
