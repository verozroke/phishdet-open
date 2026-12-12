from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src.analysis import paper2_threshold as e6
from src.analysis import rev_common as rc
from src.evaluation.splits import group_kfold_assignment, iter_folds
from src.evaluation.stats import corrected_resampled_ttest, holm, paired_group_bootstrap, pairwise_tests
from src.evaluation.temporal import fixed_cutoff_split, split_indices
from src.experiments import paper2
from src.experiments.paper2 import Split, save_npy, save_text
from src.models.baselines import TFIDF_PARAMS, meta_lr, soft_vote
from src.models.zoo import EnsembleSpec, ensemble_specs

logger = logging.getLogger("experiments.paper2_revision")

MODELS: tuple[str, ...] = rc.MODELS
TRAIN_END = "2026-05"
SLIDING_WIDTH = 8
SLIDING_TESTS: tuple[str, ...] = ("2026-07", "2026-08", "2026-09")
EXTRA_CUTOFFS: tuple[str, ...] = ("2026-03", "2026-04", "2026-06")
R1_PARTS: tuple[str, ...] = ("d1", "d2", "d3", "f5")
R3_PARTS: tuple[str, ...] = ("ext", "a3", "b4")

GRID_C: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0)
GRID_NGRAM: tuple[tuple[int, int], ...] = ((2, 5), (3, 5), (3, 6))
GRID_VOCAB: tuple[int, ...] = (300_000, 1_000_000)
GRID_SUBLINEAR: tuple[bool, ...] = (False, True)
N_CONFIGS = 20


@dataclass
class Data:

    df: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    months: np.ndarray
    urls: np.ndarray
    Xa: np.ndarray


def run_cfg(cfg: dict[str, Any], threads: int) -> dict[str, Any]:
    c = copy.deepcopy(cfg)
    c["models"] = list(MODELS)
    c["n_jobs"] = int(threads)
    return c


def load_data(cfg: dict[str, Any]) -> Data:
    df = paper2.load_corpus(Path(cfg["corpus"]))
    Xa = paper2.mode_a_matrix(df, cfg["feature_set"], Path(cfg["out_dir"]) / "cache")
    return Data(df, df["label"].to_numpy(np.int8), df[cfg["group_col"]].astype(str).to_numpy(),
                df["month"].to_numpy().astype(str), df["url_canonical"].to_numpy(), Xa)


def seen_in(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return pd.Index(values).isin(pd.unique(pd.Series(reference))) if len(values) else np.zeros(0, bool)


def d1_splits(months: np.ndarray, groups: np.ndarray, *, train_end: str = TRAIN_END, n_splits: int = 5,
              seed: int = 42) -> list[Split]:
    period = np.flatnonzero(months <= train_end)
    future = np.flatnonzero(months > train_end)
    fold = group_kfold_assignment(groups[period], n_splits=n_splits, seed=seed)
    out = []
    for k, tr, te in iter_folds(fold):
        train, test_a = period[tr], period[te]
        test_b = future[~seen_in(groups[future], groups[train])]
        out.append(Split("d1", f"d1_f{k}", train, np.concatenate([test_a, test_b]), fold=k,
                         n_removed_overlap=int(len(future) - len(test_b)), info={"n_test_a": int(len(test_a))}))
    return out


def subsample_by_group(train: np.ndarray, groups: np.ndarray, target: int, seed: int = 42) -> np.ndarray:
    inv, uniq = pd.factorize(groups[train], sort=True)
    cnt = np.bincount(inv, minlength=len(uniq))
    order = np.argsort([hashlib.sha256(f"{seed}|{u}".encode()).hexdigest() for u in uniq], kind="stable")
    cum = np.cumsum(cnt[order])
    k = min(int(np.searchsorted(cum, target, side="left")) + 1, len(order))
    keep = np.zeros(len(uniq), bool)
    keep[order[:k]] = True
    return train[keep[inv]]


def d2_splits(groups: np.ndarray, target: int, *, n_splits: int = 5, seed: int = 42) -> list[Split]:
    fold = group_kfold_assignment(groups, n_splits=n_splits, seed=seed)
    return [Split("d2", f"d2_f{k}", subsample_by_group(tr, groups, target, seed), te, repeat=0, fold=k,
                  info={"n_train_full": int(len(tr))}) for k, tr, te in iter_folds(fold)]


def sliding_splits(months: np.ndarray, groups: np.ndarray, *, tests: Sequence[str] = SLIDING_TESTS,
                   width: int = SLIDING_WIDTH) -> list[Split]:
    ms = sorted(set(months.tolist()))
    out = []
    for t in tests:
        i = ms.index(t)
        if i < width:
            raise ValueError(f"not enough months before {t} for a window of {width}")
        tr_months = ms[i - width:i]
        train = np.flatnonzero(np.isin(months, tr_months))
        test = np.flatnonzero(months == t)
        seen = seen_in(groups[test], groups[train])
        out.append(Split("d3", f"slide{width}_{t}", train, test[~seen], n_removed_overlap=int(seen.sum()),
                         info={"train_months": tr_months, "test_month": t}))
    return out


def cutoff_splits(months: np.ndarray, groups: np.ndarray, cutoffs: Sequence[str] = EXTRA_CUTOFFS) -> list[Split]:
    out = []
    for c in cutoffs:
        s = fixed_cutoff_split(months.tolist(), c)
        idx = split_indices(months, groups, s, group_disjoint=True)
        out.append(Split("f5", s.split_id, idx.train, idx.test, n_removed_overlap=idx.n_removed_overlap,
                         per_month=True, info={"train_end": c}))
    return out


def subset_splits(keep: np.ndarray, groups: np.ndarray, tag: str, *, n_splits: int = 5, seed: int = 42) -> list[Split]:
    fold = group_kfold_assignment(groups, n_splits=n_splits, seed=seed)
    return [Split(tag, f"{tag}_f{k}", tr[keep[tr]], te[keep[te]], repeat=0, fold=k)
            for k, tr, te in iter_folds(fold)]


def train_splits(splits: Sequence[Split], d: Data, cfg: dict[str, Any], prob_root: Path,
                 max_splits: int | None = None) -> None:
    for s in splits if max_splits is None else splits[:max_splits]:
        if (prob_root / s.split_id / f"{paper2._fname(MODELS[-1])}.npy").exists():
            continue
        t = time.monotonic()
        paper2.run_split(s, Xa=d.Xa, urls=d.urls, y=d.y, groups=d.groups, cfg=cfg, prob_root=prob_root)
        logger.info("%s trained in %.0fs (train %d, test %d)", s.split_id, time.monotonic() - t, len(s.train),
                    len(s.test))


def cached(split: Split, prob_root: Path) -> bool:
    return (prob_root / split.split_id / f"{paper2._fname(MODELS[-1])}.npy").exists()


def decisions(split: Split, prob_root: Path, d: Data, cfg: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    sd = e6.load_split(split, prob_root, d.groups, inner_splits=int(cfg["stacking_inner_splits"]),
                       seed=int(cfg["seed"]))
    ytr = d.y[split.train]
    tr = e6.train_scores(sd.oof, ytr, sd.inner_fold, star_booster=str(cfg["star_booster"]), seed=int(cfg["seed"]))
    out: dict[str, dict[str, np.ndarray]] = {"t05": {}, "t1pct": {}, "prob": {}}
    for m in MODELS:
        out["prob"][m] = sd.test_probs[m]
        out["t05"][m] = sd.test_probs[m] >= float(cfg["threshold"])
        out["t1pct"][m] = sd.test_probs[m] >= e6.threshold_at_fpr(tr[m][ytr == 0], rc.ALPHA)
    return out


def rate_rows(base: dict[str, Any], y: np.ndarray, dec: dict[str, dict[str, np.ndarray]],
              sel: np.ndarray | None = None) -> list[dict[str, Any]]:
    rows = []
    for kind in rc.KINDS:
        for m in MODELS:
            p = dec[kind][m] if sel is None else dec[kind][m][sel]
            yy = y if sel is None else y[sel]
            rows.append({**base, "kind": kind, "model": m, **rc.rates(*rc.confusion(yy, p)), "n_test": int(len(yy)),
                         "n_test_phish": int(yy.sum())})
    return rows


def evaluate_r1(d: Data, cfg: dict[str, Any], out: Path, main_root: Path, n_boot: int = rc.N_BOOT) -> None:
    seed = int(cfg["seed"])
    prob = out / "probs"
    rows: list[dict[str, Any]] = []
    lines = ["# R1. Дрейф против объёма обучающей выборки, скользящее окно, дополнительные границы", ""]

    d1 = [s for s in d1_splits(d.months, d.groups, seed=seed) if cached(s, prob)]
    for s in d1:
        dec = decisions(s, prob, d, cfg)
        na = s.info["n_test_a"]
        part = np.arange(len(s.test)) < na
        for tag, sel in (("a_same_period", part), ("b_future", ~part)):
            rows += rate_rows({"part": "d1", "split_id": s.split_id, "test": tag, "n_train": len(s.train)},
                              d.y[s.test], dec, sel)
    target = int(round(np.mean([len(s.train) for s in d1_splits(d.months, d.groups, seed=seed)])))
    d2 = [s for s in d2_splits(d.groups, target, seed=seed) if cached(s, prob)]
    main_gkf = {s.split_id: s for s in paper2.make_splits("gkf", d.df, {**cfg, "protocols": {
        **cfg["protocols"], "gkf": {"n_splits": 5, "repeats": 1}}}, out / "_folds")[0]}
    for s in d2:
        dec = decisions(s, prob, d, cfg)
        rows += rate_rows({"part": "d2", "split_id": s.split_id, "test": "subsampled_train", "n_train": len(s.train)},
                          d.y[s.test], dec)
        ms = main_gkf[f"r0_f{s.fold}"]
        if not np.array_equal(ms.test, s.test):
            raise RuntimeError(f"{s.split_id}: test rows differ from the main run fold")
        mdec = decisions(ms, main_root / "gkf" / "probs", d, cfg)
        rows += rate_rows({"part": "d2", "split_id": s.split_id, "test": "full_train", "n_train": len(ms.train)},
                          d.y[s.test], mdec)
    per = pd.DataFrame(rows)

    def diff_table(part: str, a: str, b: str, title: str) -> list[str]:
        p = per[per["part"] == part] if len(per) else per
        if p.empty:
            return []
        key = ["split_id", "kind", "model"]
        w = p[p["test"] == a].merge(p[p["test"] == b], on=key, suffixes=("_a", "_b"))
        res = []
        for (kind, model), g in w.groupby(["kind", "model"], sort=False):
            for metric in ("f1", "recall", "fpr"):
                diff = (g[f"{metric}_a"] - g[f"{metric}_b"]).to_numpy()
                tt = corrected_resampled_ttest(diff, float(g["n_train_a"].mean()), float(g["n_test_a"].mean())) \
                    if len(diff) >= 2 else None
                res.append({"kind": kind, "model": model, "metric": metric, a: float(g[f"{metric}_a"].mean()),
                            b: float(g[f"{metric}_b"].mean()), "diff": float(diff.mean()),
                            "diff_std": float(diff.std(ddof=1)) if len(diff) > 1 else np.nan,
                            "folds_positive": int((diff > 0).sum()), "n_folds": len(diff),
                            "p_nb": tt.p if tt else np.nan})
        t = pd.DataFrame(res)
        t.to_csv(out / f"{part}_diff.csv", index=False)
        return [f"## {title}", "", rc.md_table(t[t["metric"].isin(["f1", "recall"])]), ""]

    lines += diff_table("d1", "a_same_period", "b_future",
                        "D1. Эффект времени: отложенные домены того же периода (а) против будущих месяцев (б)")
    lines += diff_table("d2", "full_train", "subsampled_train",
                        f"D2. Эффект объёма: полная обучающая часть против прореженной до {target} строк")

    d3_rows = []
    exp = {s.split_id.removeprefix("exp_"): s for s in paper2.make_splits("temporal_expanding", d.df, cfg,
                                                                           out / "_folds")[0]}
    for s in sliding_splits(d.months, d.groups):
        t = s.info["test_month"]
        if not cached(s, prob) or t not in exp or not cached(exp[t], main_root / "temporal_expanding" / "probs"):
            continue
        dec_s = decisions(s, prob, d, cfg)
        dec_e = decisions(exp[t], main_root / "temporal_expanding" / "probs", d, cfg)
        common = np.intersect1d(s.test, exp[t].test)
        i_s = pd.Series(np.arange(len(s.test)), index=s.test).loc[common].to_numpy()
        i_e = pd.Series(np.arange(len(exp[t].test)), index=exp[t].test).loc[common].to_numpy()
        for m in MODELS:
            bs = paired_group_bootstrap(d.y[common], dec_e["prob"][m][i_e], dec_s["prob"][m][i_s], d.groups[common],
                                        metrics=("f1", "recall", "fpr"), n_boot=n_boot, seed=seed,
                                        threshold=float(cfg["threshold"]))
            for metric, r in bs.items():
                d3_rows.append({"test_month": t, "model": m, "metric": metric, "expanding_minus_sliding": r.diff,
                                "ci_low": r.ci_low, "ci_high": r.ci_high, "p": r.p, "n_common": int(len(common)),
                                "n_train_sliding": int(len(s.train)), "n_train_expanding": int(len(exp[t].train))})
    if d3_rows:
        d3 = pd.DataFrame(d3_rows)
        d3["p_holm"] = np.nan
        for _, idx in d3.groupby(["model", "metric"]).groups.items():
            d3.loc[idx, "p_holm"] = holm(d3.loc[idx, "p"].to_numpy())
        d3.to_csv(out / "d3_sliding_vs_expanding.csv", index=False)
        lines += ["## D3. Расширяющееся окно минус скользящее окно 8 месяцев (общие строки, порог 0,5)", "",
                  rc.md_table(d3[d3["metric"].isin(["recall", "f1"])][["test_month", "model", "metric",
                                                                         "expanding_minus_sliding", "ci_low",
                                                                         "ci_high", "p_holm"]]), ""]

    f5_rows: list[dict[str, Any]] = []
    for s in cutoff_splits(d.months, d.groups):
        if not cached(s, prob):
            continue
        dec = decisions(s, prob, d, cfg)
        mt = d.months[s.test]
        for month in ("all", *sorted(set(mt.tolist()))):
            sel = np.ones(len(mt), bool) if month == "all" else mt == month
            f5_rows += rate_rows({"part": "f5", "split_id": s.split_id, "train_end": s.info["train_end"],
                                  "test_month": month, "n_train": len(s.train)}, d.y[s.test], dec, sel)
    if f5_rows:
        f5 = pd.DataFrame(f5_rows)
        f5.to_csv(out / "f5_cutoffs.csv", index=False)
        allm = f5[(f5["test_month"] == "all")]
        for kind, metric in (("t05", "f1"), ("t05", "recall"), ("t1pct", "recall"), ("t1pct", "fpr")):
            w = allm[allm["kind"] == kind].pivot(index="model", columns="train_end", values=metric).reindex(MODELS)
            lines += [f"## F5. Граница обучения: {metric}, {'порог 0,5' if kind == 't05' else 'рабочая точка FPR 1 %'} "
                      "(весь тест после границы)", "", rc.md_table(w.reset_index()), ""]
    per.to_csv(out / "per_split.csv", index=False)
    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    _rm_tree(out / "_folds")


def _rm_tree(path: Path) -> None:
    if not path.exists():
        return
    for f in sorted(path.rglob("*"), reverse=True):
        f.unlink() if f.is_file() else f.rmdir()
    path.rmdir()


def run_r1(cfg: dict[str, Any], out: Path, *, threads: int, parts: Sequence[str] = R1_PARTS,
           max_splits: int | None = None, evaluate_only: bool = False) -> None:
    c = run_cfg(cfg, threads)
    d = load_data(c)
    seed = int(c["seed"])
    out.mkdir(parents=True, exist_ok=True)
    d1 = d1_splits(d.months, d.groups, seed=seed)
    target = int(round(np.mean([len(s.train) for s in d1])))
    plan = {"d1": d1, "d2": d2_splits(d.groups, target, seed=seed), "d3": sliding_splits(d.months, d.groups),
            "f5": cutoff_splits(d.months, d.groups)}
    meta = {"run": "R1", "threads": threads, "seed": seed, "models": list(MODELS), "train_end": TRAIN_END,
            "d2_target_rows": target, "sliding_width": SLIDING_WIDTH, "extra_cutoffs": list(EXTRA_CUTOFFS),
            "corpus_sha256": paper2.sha256_file(Path(c["corpus"])),
            "splits": {p: [{"split_id": s.split_id, "n_train": int(len(s.train)), "n_test": int(len(s.test)),
                            **s.info} for s in ss] for p, ss in plan.items()}}
    save_text(out / "meta.json", json.dumps(meta, indent=1, ensure_ascii=False, default=str))
    if not evaluate_only:
        for p in parts:
            train_splits(plan[p], d, c, out / "probs", max_splits)
    evaluate_r1(d, c, out, Path(cfg["out_dir"]))


@dataclass(frozen=True)
class NgramConfig:

    C: float
    ngram: tuple[int, int]
    vocab: int
    sublinear: bool

    @property
    def vec_key(self) -> tuple[tuple[int, int], int, bool]:
        return (self.ngram, self.vocab, self.sublinear)

    @property
    def name(self) -> str:
        return f"C{self.C:g}_n{self.ngram[0]}-{self.ngram[1]}_v{self.vocab}_{'sub' if self.sublinear else 'lin'}"


DEFAULT_NGRAM = NgramConfig(1.0, (3, 5), 300_000, False)


def search_configs(n: int = N_CONFIGS, seed: int = 42) -> list[NgramConfig]:
    grid = [NgramConfig(c, g, v, s) for c in GRID_C for g in GRID_NGRAM for v in GRID_VOCAB for s in GRID_SUBLINEAR]
    rest = [g for g in grid if g != DEFAULT_NGRAM]
    pick = np.random.default_rng(seed).choice(len(rest), size=min(n - 1, len(rest)), replace=False)
    return [DEFAULT_NGRAM, *[rest[i] for i in sorted(pick.tolist())]]


def _vectorizer(cfg: NgramConfig) -> TfidfVectorizer:
    params = {**TFIDF_PARAMS, "ngram_range": cfg.ngram, "max_features": cfg.vocab, "sublinear_tf": cfg.sublinear}
    return TfidfVectorizer(**params)  # type: ignore[arg-type]


LR_TOL_DEFAULT = 1e-4
LR_MAX_ITER = 2000


def _lr(C: float, seed: int, tol: float = LR_TOL_DEFAULT, max_iter: int = LR_MAX_ITER) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=max_iter, class_weight="balanced", random_state=seed, tol=tol)


def _fit_lr(Xtr: Any, ytr: np.ndarray, Xva: Any, C: float, seed: int, tol: float = LR_TOL_DEFAULT
            ) -> tuple[np.ndarray, int]:
    m = _lr(C, seed, tol).fit(Xtr, ytr)
    return m.predict_proba(Xva)[:, 1], int(m.n_iter_[0])


def tune_ngram(urls: np.ndarray, y: np.ndarray, inner_fold: np.ndarray, configs: Sequence[NgramConfig], sdir: Path,
               *, seed: int = 42, lr_jobs: int = 1, tol: float = LR_TOL_DEFAULT) -> dict[str, Any]:
    from joblib import Parallel, delayed

    sdir.mkdir(parents=True, exist_ok=True)
    tfile = sdir / "trials.json"
    state: dict[str, Any] = json.loads(tfile.read_text()) if tfile.exists() else {"trials": {}, "best": None}
    state.setdefault("n_iter", {})
    if state.setdefault("tol", tol) != tol:
        raise RuntimeError(f"{sdir}: cache was computed with tol={state['tol']}, requested {tol}; use another --out")
    by_vec: dict[tuple[Any, ...], list[NgramConfig]] = {}
    for c in configs:
        if c.name not in state["trials"]:
            by_vec.setdefault(c.vec_key, []).append(c)
    folds = list(iter_folds(inner_fold))
    for vec_key, group in by_vec.items():
        t = time.monotonic()
        mats = []
        for _, tr, va in folds:
            vec = _vectorizer(group[0])
            mats.append((vec.fit_transform(urls[tr]), y[tr], vec.transform(urls[va]), va))
        jobs = [(c, i) for c in group for i in range(len(folds))]
        res = Parallel(n_jobs=min(lr_jobs, len(jobs)))(
            delayed(_fit_lr)(mats[i][0], mats[i][1], mats[i][2], c.C, seed, tol) for c, i in jobs)
        for c in group:
            oof = np.zeros(len(y))
            iters = []
            for (cc, i), (p, n_it) in zip(jobs, res, strict=True):
                if cc == c:
                    oof[mats[i][3]] = p
                    iters.append(n_it)
            state["n_iter"][c.name] = iters
            ll = float(log_loss(y, np.clip(oof, 1e-15, 1 - 1e-15)))
            if c == DEFAULT_NGRAM:
                save_npy(sdir / "oof_TFIDF_LR_default.npy", oof)
            best = state["best"]
            if best is None or ll < state["trials"][best]:
                save_npy(sdir / "oof_TFIDF_LR_tuned.npy", oof)
                state["best"] = c.name
            state["trials"][c.name] = ll
        save_text(tfile, json.dumps(state, indent=1))
        logger.info("%s vec %s: %d configs in %.0fs", sdir.name, vec_key, len(group), time.monotonic() - t)
        del mats
    return state


def r2_split(split: Split, d: Data, cfg: dict[str, Any], sdir: Path, configs: Sequence[NgramConfig], *,
             lr_jobs: int, tol: float = LR_TOL_DEFAULT) -> None:
    seed = int(cfg["seed"])
    tr, te = split.train, split.test
    sdir.mkdir(parents=True, exist_ok=True)
    idx_file = sdir / "test_idx.npy"
    if idx_file.exists() and not np.array_equal(np.load(idx_file), te):
        raise RuntimeError(f"{split.split_id}: cached test indices differ")
    save_npy(idx_file, te)
    inner = group_kfold_assignment(d.groups[tr], n_splits=int(cfg["stacking_inner_splits"]), seed=seed)
    state = tune_ngram(d.urls[tr], d.y[tr], inner, configs, sdir, seed=seed, lr_jobs=lr_jobs, tol=tol)
    if len(state["trials"]) < len(configs) or (sdir / "TFIDF_LR_tuned.npy").exists():
        return
    best = next(c for c in configs if c.name == state["best"])
    t = time.monotonic()

    def final(c: NgramConfig) -> np.ndarray:
        vec = _vectorizer(c)
        m = _lr(c.C, seed, tol).fit(vec.fit_transform(d.urls[tr]), d.y[tr])
        return m.predict_proba(vec.transform(d.urls[te]))[:, 1]

    p_def = final(DEFAULT_NGRAM)
    save_npy(sdir / "TFIDF_LR_default.npy", p_def)
    save_npy(sdir / "TFIDF_LR_tuned.npy", p_def if best == DEFAULT_NGRAM else final(best))
    logger.info("%s: best %s (OOF log-loss %.5f, default %.5f), final fit %.0fs", split.split_id, best.name,
                state["trials"][best.name], state["trials"].get(DEFAULT_NGRAM.name, float("nan")),
                time.monotonic() - t)


def r2_models(split: Split, sdir: Path, main_dir: Path, e4_dir: Path | None, d: Data, cfg: dict[str, Any]
              ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    seed = int(cfg["seed"])
    ytr = d.y[split.train]
    inner = group_kfold_assignment(d.groups[split.train], n_splits=int(cfg["stacking_inner_splits"]), seed=seed)
    test = {"TFIDF_LR": np.load(sdir / "TFIDF_LR_default.npy"), "CatBoost": np.load(main_dir / "CatBoost.npy"),
            "TFIDF_LR_tuned": np.load(sdir / "TFIDF_LR_tuned.npy")}
    oof = {"TFIDF_LR": np.load(sdir / "oof_TFIDF_LR_default.npy"), "CatBoost": np.load(main_dir / "oof_CatBoost.npy"),
           "TFIDF_LR_tuned": np.load(sdir / "oof_TFIDF_LR_tuned.npy")}
    pairs = [("", "CatBoost", "TFIDF_LR"), ("_ngt", "CatBoost", "TFIDF_LR_tuned")]
    if e4_dir is not None and (e4_dir / "CatBoost_tuned.npy").exists():
        test["CatBoost_tuned"] = np.load(e4_dir / "CatBoost_tuned.npy")
        oof["CatBoost_tuned"] = np.load(e4_dir / "oof_CatBoost_tuned.npy")
        pairs.append(("_both", "CatBoost_tuned", "TFIDF_LR_tuned"))
    return test, star_ensembles(test, oof, ytr, inner, pairs, seed)


def star_ensembles(test: dict[str, np.ndarray], oof: dict[str, np.ndarray], ytr: np.ndarray, inner: np.ndarray,
                   pairs: Sequence[tuple[str, str, str]], seed: int) -> dict[str, np.ndarray]:
    train = {k: v for k, v in oof.items()}
    for suffix, a, b in pairs:
        test[f"Voting*{suffix}"] = soft_vote(test[a], test[b])
        train[f"Voting*{suffix}"] = soft_vote(oof[a], oof[b])
        spec = EnsembleSpec(f"Stacking*{suffix}", "stacking", a, b)
        meta = meta_lr(seed).fit(np.column_stack([oof[a], oof[b]]), ytr)
        test[f"Stacking*{suffix}"] = meta.predict_proba(np.column_stack([test[a], test[b]]))[:, 1]
        train[f"Stacking*{suffix}"] = e6.crossfit_stacking(spec, oof, ytr, inner, seed=seed)
    return train


def evaluate_r2(d: Data, cfg: dict[str, Any], out: Path, splits: Sequence[Split], main_root: Path,
                e4_root: Path | None, n_boot: int = rc.N_BOOT) -> None:
    rows, trials, env = [], [], []
    done: list[tuple[Split, dict[str, np.ndarray], dict[str, float]]] = []
    for s in splits:
        sdir = out / "probs" / s.split_id
        if not (sdir / "TFIDF_LR_tuned.npy").exists():
            continue
        e4_dir = None if e4_root is None else e4_root / s.protocol / s.split_id
        test, train = r2_models(s, sdir, main_root / s.protocol / "probs" / s.split_id, e4_dir, d, cfg)
        ytr, yte = d.y[s.train], d.y[s.test]
        thr = {m: e6.threshold_at_fpr(train[m][ytr == 0], rc.ALPHA) for m in test}
        for m, p in test.items():
            for kind, t in (("t05", float(cfg["threshold"])), ("t1pct", thr[m])):
                rows.append({"protocol": s.protocol, "split_id": s.split_id, "model": m, "kind": kind,
                             **rc.rates(*rc.confusion(yte, p >= t)), "n_train": len(s.train), "n_test": len(s.test)})
        st = json.loads((sdir / "trials.json").read_text())
        trials += [{"split_id": s.split_id, "config": k, "oof_logloss": v, "best": k == st["best"]}
                   for k, v in st["trials"].items()]
        done.append((s, test, thr))
        ref = np.load(main_root / s.protocol / "probs" / s.split_id / "TFIDF_LR.npy")
        env.append({"split_id": s.split_id, "max_abs_diff": float(np.abs(test["TFIDF_LR"] - ref).max()),
                    "decisions_differ": int(((test["TFIDF_LR"] >= 0.5) != (ref >= 0.5)).sum()), "n_test": len(ref)})
    if not rows:
        return
    per = pd.DataFrame(rows)
    per.to_csv(out / "per_split.csv", index=False)
    tr = pd.DataFrame(trials)
    tr.to_csv(out / "trials.csv", index=False)
    lines = ["# R2. Подбор параметров n-граммной модели и ансамбли с настроенной ветвью", "",
             "## Лучшие конфигурации (внеблочный log-loss на внутренних групповых фолдах)", ""]
    best = tr[tr["best"]].merge(tr[tr["config"] == DEFAULT_NGRAM.name][["split_id", "oof_logloss"]], on="split_id",
                                suffixes=("", "_default"))
    lines += [rc.md_table(best[["split_id", "config", "oof_logloss", "oof_logloss_default"]], "{:.5f}"), ""]
    env_df = pd.DataFrame(env)
    env_df.to_csv(out / "environment_check.csv", index=False)
    same = bool((env_df["decisions_differ"] == 0).all())
    lines += ["## Сверка окружения: конфигурация по умолчанию, обученная в этом прогоне, против кэша основного прогона",
              "", ("_Вероятности совпадают: окружение то же._" if same else
                   "_Вероятности расходятся: окружение отличается от основного прогона. Строки `TFIDF_LR`, `Voting*`, "
                   "`Stacking*` ниже посчитаны по модели этого прогона, а не по кэшу._"), "",
              rc.md_table(env_df, "{:.6f}"), ""]
    g = per[per["protocol"] == "gkf"]
    summ = per.groupby(["protocol", "kind", "model"], sort=False)[list(rc.RATE_NAMES)].mean().reset_index()
    summ.to_csv(out / "summary.csv", index=False)
    for proto in ("gkf", "temporal_fixed"):
        for kind in rc.KINDS:
            part = summ[(summ["protocol"] == proto) & (summ["kind"] == kind)]
            if len(part):
                lines += [f"## {proto}, {'порог 0,5' if kind == 't05' else 'рабочая точка FPR 1 %'}", "",
                          rc.md_table(part[["model", *rc.RATE_NAMES]]), ""]
    comps = [("TFIDF_LR_tuned", "TFIDF_LR"), ("Voting*_ngt", "Voting*"), ("Stacking*_ngt", "Stacking*"),
             ("Voting*_ngt", "TFIDF_LR_tuned"), ("Stacking*_ngt", "TFIDF_LR_tuned"),
             ("Voting*_both", "TFIDF_LR_tuned"), ("Stacking*_both", "TFIDF_LR_tuned")]
    st_rows = gkf_comparisons(g, comps)
    if st_rows:
        st_df = pd.DataFrame(st_rows)
        st_df.to_csv(out / "stats_gkf.csv", index=False)
        lines += ["## GroupKFold, повтор 0: парные сравнения (t-тест Надо и Бенджио, 5 фолдов, без поправки)", "",
                  rc.md_table(st_df), ""]
    b_rows = fixed_comparisons(done, comps, d, cfg, n_boot)
    if b_rows:
        bdf = pd.DataFrame(b_rows)
        bdf.to_csv(out / "bootstrap_fixed.csv", index=False)
        lines += ["## Фиксированная граница: парный групповой бутстреп", "", rc.md_table(bdf), ""]
    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")


def gkf_comparisons(g: pd.DataFrame, comps: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
    st_rows = []
    for a, b in comps:
        for kind, metric in (("t05", "f1"), ("t1pct", "recall"), ("t1pct", "fpr")):
            w = g[g["kind"] == kind].pivot(index="split_id", columns="model", values=metric)
            if a not in w or b not in w or len(w) < 2:
                continue
            diff = (w[a] - w[b]).to_numpy()
            sz = g.groupby("split_id")[["n_train", "n_test"]].first().loc[w.index]
            tt = corrected_resampled_ttest(diff, float(sz["n_train"].mean()), float(sz["n_test"].mean()))
            st_rows.append({"model_a": a, "model_b": b, "kind": kind, "metric": metric, "mean_a": float(w[a].mean()),
                            "mean_b": float(w[b].mean()), "diff": float(diff.mean()),
                            "folds_a_better": int((diff > 0).sum()), "n_folds": len(diff), "p_nb": tt.p})
    return st_rows


def fixed_comparisons(done: Sequence[tuple[Split, dict[str, np.ndarray], dict[str, float]]],
                      comps: Sequence[tuple[str, str]], d: Data, cfg: dict[str, Any], n_boot: int
                      ) -> list[dict[str, Any]]:
    b_rows: list[dict[str, Any]] = []
    for s, test, thr in done:
        if s.protocol != "temporal_fixed":
            continue
        for a, b in comps:
            if a not in test or b not in test:
                continue
            for kind in rc.KINDS:
                da = (test[a] >= (thr[a] if kind == "t1pct" else float(cfg["threshold"]))).astype(float)
                db = (test[b] >= (thr[b] if kind == "t1pct" else float(cfg["threshold"]))).astype(float)
                bs = paired_group_bootstrap(d.y[s.test], da, db, d.groups[s.test], metrics=("f1", "recall", "fpr"),
                                            n_boot=n_boot, seed=int(cfg["seed"]), threshold=0.5)
                b_rows += [{"model_a": a, "model_b": b, "kind": kind, "metric": k, "diff": r.diff, "ci_low": r.ci_low,
                            "ci_high": r.ci_high, "p": r.p} for k, r in bs.items()]
    return b_rows


def r2_splits(d: Data, cfg: dict[str, Any], scratch: Path) -> list[Split]:
    one = {**cfg, "protocols": {**cfg["protocols"], "gkf": {"n_splits": 5, "repeats": 1}}}
    gkf, _ = paper2.make_splits("gkf", d.df, one, scratch)
    fix, _ = paper2.make_splits("temporal_fixed", d.df, cfg, scratch)
    _rm_tree(scratch)
    return [*gkf, *fix]


def run_r2(cfg: dict[str, Any], out: Path, *, threads: int, lr_jobs: int = 6, split_ids: Sequence[str] | None = None,
           max_configs: int | None = None, evaluate_only: bool = False,
           e4_root: Path | None = Path("results/paper2_e4"), tol: float = LR_TOL_DEFAULT) -> None:
    c = run_cfg(cfg, threads)
    d = load_data(c)
    out.mkdir(parents=True, exist_ok=True)
    configs = search_configs()[:max_configs] if max_configs else search_configs()
    splits = r2_splits(d, c, out / "_folds")
    todo = [s for s in splits if split_ids is None or s.split_id in split_ids]
    meta = {"run": "R2", "threads": threads, "lr_jobs": lr_jobs, "seed": int(c["seed"]), "lr_tol": tol,
            "grid": {"C": GRID_C, "ngram": GRID_NGRAM, "vocab": GRID_VOCAB, "sublinear_tf": GRID_SUBLINEAR},
            "configs": [x.name for x in configs], "default": DEFAULT_NGRAM.name,
            "splits": [s.split_id for s in splits], "corpus_sha256": paper2.sha256_file(Path(c["corpus"]))}
    save_text(out / "meta.json", json.dumps(meta, indent=1, ensure_ascii=False, default=str))
    if not evaluate_only:
        for s in todo:
            r2_split(s, d, c, out / "probs" / s.split_id, configs, lr_jobs=lr_jobs, tol=tol)
    evaluate_r2(d, c, out, splits, Path(cfg["out_dir"]), e4_root if e4_root and e4_root.exists() else None)


EXTRA_C: tuple[float, ...] = (30.0, 100.0, 300.0)
CGRID_MAX_ITER = 20_000
CONV_TOL = 1e-6
BASE_RUN = Path("results/paper2_revision/r2_tol1e-06")
PLATEAU = 0.002
CONV_ENSEMBLES: tuple[str, ...] = ("Voting", "Voting*", "Stacking", "Stacking*")
VARIANTS: tuple[str, ...] = ("default", "converged")
HEADLINE: tuple[tuple[str, str], ...] = (("t05", "f1"), ("t1pct", "recall"))


def parse_config(name: str) -> NgramConfig:
    c, n, v, s = name.split("_")
    lo, hi = n[1:].split("-")
    cfg = NgramConfig(float(c[1:]), (int(lo), int(hi)), int(v[1:]), s == "sub")
    if cfg.name != name:
        raise ValueError(f"cannot parse n-gram configuration name {name!r}")
    return cfg


def cgrid_configs(best: NgramConfig, extra_c: Sequence[float] = EXTRA_C) -> list[NgramConfig]:
    out = [best]
    for c in extra_c:
        cand = NgramConfig(float(c), best.ngram, best.vocab, best.sublinear)
        if cand not in out:
            out.append(cand)
    return out


@dataclass(frozen=True)
class FitTask:

    split_id: str
    config: NgramConfig
    part: str
    train: np.ndarray
    test: np.ndarray
    dest: Path

    @property
    def label(self) -> str:
        return f"{self.split_id} {self.config.name} {self.part}"

    @property
    def done(self) -> bool:
        return self.dest.with_suffix(".json").exists()


def _inner(split: Split, d: Data, cfg: dict[str, Any]) -> np.ndarray:
    return group_kfold_assignment(d.groups[split.train], n_splits=int(cfg["stacking_inner_splits"]),
                                  seed=int(cfg["seed"]))


def split_tasks(split: Split, d: Data, cfg: dict[str, Any], sdir: Path, configs: Sequence[NgramConfig]
                ) -> list[FitTask]:
    tasks = []
    folds = list(iter_folds(_inner(split, d, cfg)))
    for c in configs:
        for k, tr, va in folds:
            tasks.append(FitTask(split.split_id, c, f"oof{k}", split.train[tr], split.train[va],
                                 sdir / "parts" / f"{c.name}_oof{k}.npy"))
        tasks.append(FitTask(split.split_id, c, "test", split.train, split.test, sdir / "parts" / f"{c.name}_test.npy"))
    return tasks


def _fit_task(urls_tr: np.ndarray, y_tr: np.ndarray, urls_te: np.ndarray, c: NgramConfig, seed: int, tol: float,
              max_iter: int, dest: Path, label: str) -> tuple[str, int, float]:
    t = time.monotonic()
    vec = _vectorizer(c)
    m = _lr(c.C, seed, tol, max_iter).fit(vec.fit_transform(urls_tr), y_tr)
    save_npy(dest, m.predict_proba(vec.transform(urls_te))[:, 1])
    n_it = int(m.n_iter_[0])
    save_text(dest.with_suffix(".json"), json.dumps({"n_iter": n_it, "max_iter": max_iter, "tol": tol}))
    return label, n_it, time.monotonic() - t


def run_tasks(tasks: Sequence[FitTask], d: Data, *, seed: int, tol: float, max_iter: int, jobs: int) -> None:
    from joblib import Parallel, delayed

    for t in tasks:
        f = t.dest.with_suffix(".json")
        if f.exists() and json.loads(f.read_text())["tol"] != tol:
            raise RuntimeError(f"{f}: cache was computed with another tol; use another --out")
    todo = [t for t in tasks if not t.done]
    logger.info("fits: %d to run, %d cached", len(todo), len(tasks) - len(todo))
    if not todo:
        return
    for t in todo:
        t.dest.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    res = Parallel(n_jobs=min(jobs, len(todo)), return_as="generator_unordered")(
        delayed(_fit_task)(d.urls[t.train], d.y[t.train], d.urls[t.test], t.config, seed, tol, max_iter, t.dest,
                           t.label) for t in todo)
    for i, (label, n_it, sec) in enumerate(res, 1):
        logger.info("fit %d/%d done: %s, %d iterations, %.0fs (elapsed %.0fs)", i, len(todo), label, n_it, sec,
                    time.monotonic() - start)


def assemble(split: Split, d: Data, cfg: dict[str, Any], sdir: Path, c: NgramConfig
             ) -> tuple[np.ndarray, np.ndarray, list[int]] | None:
    tasks = split_tasks(split, d, cfg, sdir, [c])
    if not all(t.done for t in tasks):
        return None
    oof = np.full(len(split.train), np.nan)
    pos = {int(k): va for k, _, va in iter_folds(_inner(split, d, cfg))}
    for t in tasks[:-1]:
        oof[pos[int(t.part[3:])]] = np.load(t.dest)
    if np.isnan(oof).any():
        raise RuntimeError(f"{split.split_id} {c.name}: out-of-fold scores are incomplete")
    iters = [int(json.loads(t.dest.with_suffix(".json").read_text())["n_iter"]) for t in tasks]
    return oof, np.load(tasks[-1].dest), iters


def _check_test_idx(split: Split, sdir: Path, ref_dir: Path) -> None:
    for f in (sdir / "test_idx.npy", ref_dir / "test_idx.npy"):
        if f.exists() and not np.array_equal(np.load(f), split.test):
            raise RuntimeError(f"{split.split_id}: test indices differ from {f}")
    save_npy(sdir / "test_idx.npy", split.test)


def _env_row(split_id: str, what: str, got: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    return {"split_id": split_id, "what": what, "max_abs_diff": float(np.abs(got - ref).max()),
            "decisions_differ": int(((got >= 0.5) != (ref >= 0.5)).sum()), "n": len(ref)}


def _env_lines(env: pd.DataFrame, title: str) -> list[str]:
    if not len(env):
        return [f"## {title}", "", "_Эталона для сверки нет._", ""]
    same = bool((env["decisions_differ"] == 0).all())
    return [f"## {title}", "", ("_Решения совпадают на всех строках: окружение то же._" if same else
                                "_Есть расхождения: окружение отличается от прогона-эталона; пришлите эту таблицу._"),
            "", rc.md_table(env, "{:.2e}"), ""]


def conv_models(split: Split, sdir: Path, main_dir: Path, d: Data, cfg: dict[str, Any]
                ) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, float]], list[int], float] | None:
    got = assemble(split, d, cfg, sdir, DEFAULT_NGRAM)
    if got is None:
        return None
    seed = int(cfg["seed"])
    ytr, inner = d.y[split.train], _inner(split, d, cfg)
    specs = ensemble_specs(cfg.get("star_booster", "CatBoost"))
    branch_b = {"default": (np.load(main_dir / "oof_TFIDF_LR.npy"), np.load(main_dir / "TFIDF_LR.npy")),
                "converged": (got[0], got[1])}
    probs: dict[str, dict[str, np.ndarray]] = {}
    thr: dict[str, dict[str, float]] = {}
    for variant, (oof_b, test_b) in branch_b.items():
        oof = {"RandomForest": np.load(main_dir / "oof_RandomForest.npy"),
               "CatBoost": np.load(main_dir / "oof_CatBoost.npy"), "TFIDF_LR": oof_b}
        test = {"RandomForest": np.load(main_dir / "RandomForest.npy"), "CatBoost": np.load(main_dir / "CatBoost.npy"),
                "TFIDF_LR": test_b}
        train = e6.train_scores(oof, ytr, inner, star_booster=cfg.get("star_booster", "CatBoost"), seed=seed)
        for name in CONV_ENSEMBLES:
            spec = specs[name]
            a, b = spec.branch_a, spec.branch_b
            if spec.kind == "voting":
                test[name] = soft_vote(test[a], test[b], weights=spec.weights)
            else:
                meta = meta_lr(seed).fit(np.column_stack([oof[a], oof[b]]), ytr)
                test[name] = meta.predict_proba(np.column_stack([test[a], test[b]]))[:, 1]
        probs[variant] = test
        thr[variant] = {m: e6.threshold_at_fpr(train[m][ytr == 0], rc.ALPHA) for m in MODELS}
    files = {"Voting": "Voting.npy", "Voting*": "Voting_star.npy", "Stacking": "Stacking.npy",
             "Stacking*": "Stacking_star.npy"}
    self_check = max(float(np.abs(probs["default"][m] - np.load(main_dir / f)).max()) for m, f in files.items())
    return probs, thr, got[2], self_check


def evaluate_conv(d: Data, cfg: dict[str, Any], out: Path, splits: Sequence[Split], main_root: Path,
                  base_run: Path | None, max_iter: int = LR_MAX_ITER) -> None:
    rows, env, iters, checks = [], [], [], []
    for s in splits:
        sdir = out / "probs" / s.split_id
        res = conv_models(s, sdir, main_root / s.protocol / "probs" / s.split_id, d, cfg)
        if res is None:
            continue
        probs, thr, n_it, self_check = res
        yte = d.y[s.test]
        for variant in VARIANTS:
            for m in MODELS:
                for kind, t in (("t05", float(cfg["threshold"])), ("t1pct", thr[variant][m])):
                    rows.append({"split_id": s.split_id, "variant": variant, "model": m, "kind": kind,
                                 **rc.rates(*rc.confusion(yte, probs[variant][m] >= t)),
                                 "n_train": len(s.train), "n_test": len(s.test)})
        iters.append({"split_id": s.split_id, "n_iter_min": min(n_it), "n_iter_max": max(n_it),
                      "hit_max_iter": int(max(n_it) >= max_iter)})
        checks.append({"split_id": s.split_id, "ensembles_vs_cache_max_abs_diff": self_check})
        bdir = None if base_run is None else base_run / "probs" / s.split_id
        if bdir is not None and (bdir / "TFIDF_LR_default.npy").exists():
            got = assemble(s, d, cfg, sdir, DEFAULT_NGRAM)
            assert got is not None
            env.append(_env_row(s.split_id, "test", got[1], np.load(bdir / "TFIDF_LR_default.npy")))
            env.append(_env_row(s.split_id, "oof", got[0], np.load(bdir / "oof_TFIDF_LR_default.npy")))
    if not rows:
        return
    per = pd.DataFrame(rows)
    per.to_csv(out / "per_split.csv", index=False)
    pd.DataFrame(iters).to_csv(out / "n_iter.csv", index=False)
    env_df = pd.DataFrame(env)
    env_df.to_csv(out / "environment_check.csv", index=False)
    n_done = per["split_id"].nunique()
    agg = per.groupby(["variant", "kind", "model"], sort=False)[list(rc.RATE_NAMES)].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    summ = agg.reset_index()
    summ.to_csv(out / "summary.csv", index=False)
    lines = ["# Сошедшаяся n-граммная модель на разбиениях групповой проверки", "",
             f"Готово разбиений: {n_done} из {len(splits)}. Вариант `default`: n-граммная ветвь из кэша основного "
             "прогона; `converged`: ветвь этого прогона. RandomForest и CatBoost в обоих вариантах из кэша.", "",
             f"Самопроверка: ансамбли варианта `default`, пересчитанные этим кодом, отличаются от сохранённых в кэше "
             f"не больше чем на {max(c['ensembles_vs_cache_max_abs_diff'] for c in checks):.2e}.", "",
             f"Число итераций L-BFGS: от {min(i['n_iter_min'] for i in iters)} до "
             f"{max(i['n_iter_max'] for i in iters)}; предел достигнут в {sum(i['hit_max_iter'] for i in iters)} "
             "разбиениях.", ""]
    lines += _env_lines(env_df, "Сверка окружения: n-граммная модель против конфигурации по умолчанию прогона-основы")
    for kind in rc.KINDS:
        for variant in VARIANTS:
            part = summ[(summ["kind"] == kind) & (summ["variant"] == variant)].drop(columns=["variant", "kind"])
            lines += [f"## {'Порог 0,5' if kind == 't05' else 'Рабочая точка FPR 1 %'}, вариант {variant}", "",
                      rc.md_table(part), ""]
    d_rows, r_rows, t_rows = [], [], []
    sz = per.groupby("split_id")[["n_train", "n_test"]].first()
    for kind, metric in (*HEADLINE, ("t1pct", "fpr")):
        w = per[per["kind"] == kind].pivot_table(index="split_id", columns=["variant", "model"], values=metric)
        for m in ("TFIDF_LR", *CONV_ENSEMBLES):
            diff = (w["converged"][m] - w["default"][m]).to_numpy()
            p = corrected_resampled_ttest(diff, float(sz["n_train"].mean()), float(sz["n_test"].mean())).p \
                if len(diff) >= 2 else float("nan")
            d_rows.append({"kind": kind, "metric": metric, "model": m, "default": float(w["default"][m].mean()),
                           "converged": float(w["converged"][m].mean()), "diff": float(diff.mean()),
                           "splits_higher": int((diff > 0).sum()), "n_splits": len(diff), "p_nb": p})
    for kind, metric in HEADLINE:
        order = {}
        for variant in VARIANTS:
            part = per[(per["kind"] == kind) & (per["variant"] == variant)]
            order[variant] = list(part.groupby("model")[metric].mean().sort_values(ascending=False, kind="stable").index)
            if n_done >= 2:
                tt = pairwise_tests(part, metric, reference="TFIDF_LR", models=["TFIDF_LR", *CONV_ENSEMBLES])
                t_rows += [{"variant": variant, "kind": kind, **r} for r in
                           tt[["metric", "model_a", "model_b", "mean_a", "mean_b", "mean_diff", "wins_a", "wins_b",
                               "p_nb", "p_nb_holm"]].to_dict("records")]
        r_rows.append({"kind": kind, "metric": metric, "order_default": " > ".join(order["default"]),
                       "order_converged": " > ".join(order["converged"]),
                       "same_order": order["default"] == order["converged"]})
    diff_df, rank_df = pd.DataFrame(d_rows), pd.DataFrame(r_rows)
    diff_df.to_csv(out / "diff_vs_default.csv", index=False)
    rank_df.to_csv(out / "ranking.csv", index=False)
    lines += ["## Разность «сошедшаяся минус по умолчанию» (t-тест Надо и Бенджио)", "", rc.md_table(diff_df), "",
              "## Порядок семи моделей по среднему", "", rc.md_table(rank_df), ""]
    if t_rows:
        tests = pd.DataFrame(t_rows)
        tests.to_csv(out / "stats_vs_ngram.csv", index=False)
        lines += ["## n-граммная модель против ансамблей (Надо и Бенджио, Холм по 4 сравнениям)", "",
                  rc.md_table(tests), ""]
    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")


def run_conv(cfg: dict[str, Any], out: Path, *, threads: int, lr_jobs: int = 6, tol: float = CONV_TOL,
             base_run: Path | None = BASE_RUN, max_iter: int = LR_MAX_ITER, max_splits: int | None = None,
             evaluate_only: bool = False) -> None:
    c = run_cfg(cfg, threads)
    d = load_data(c)
    out.mkdir(parents=True, exist_ok=True)
    splits, _ = paper2.make_splits("gkf", d.df, c, out / "_folds")
    _rm_tree(out / "_folds")
    main_root = Path(cfg["out_dir"])
    meta = {"run": "conv", "lr_jobs": lr_jobs, "seed": int(c["seed"]), "lr_tol": tol, "lr_max_iter": max_iter,
            "config": DEFAULT_NGRAM.name, "splits": [s.split_id for s in splits],
            "base_run": None if base_run is None else str(base_run),
            "corpus_sha256": paper2.sha256_file(Path(c["corpus"]))}
    save_text(out / "meta.json", json.dumps(meta, indent=1, ensure_ascii=False, default=str))
    if not evaluate_only:
        tasks: list[FitTask] = []
        for s in splits[:max_splits]:
            sdir = out / "probs" / s.split_id
            sdir.mkdir(parents=True, exist_ok=True)
            _check_test_idx(s, sdir, main_root / s.protocol / "probs" / s.split_id)
            tasks += split_tasks(s, d, c, sdir, [DEFAULT_NGRAM])
        run_tasks(tasks, d, seed=int(c["seed"]), tol=tol, max_iter=max_iter, jobs=lr_jobs)
    evaluate_conv(d, c, out, splits, main_root, base_run, max_iter)


def cgrid_plan(split: Split, base_run: Path, extra_c: Sequence[float], tol: float) -> list[NgramConfig]:
    state = json.loads((base_run / "probs" / split.split_id / "trials.json").read_text())
    if state["tol"] != tol:
        raise RuntimeError(f"{base_run}: base run used tol={state['tol']}, requested {tol}")
    return cgrid_configs(parse_config(state["best"]), extra_c)


def select_config(configs: Sequence[NgramConfig], loss: dict[str, float]) -> NgramConfig:
    return min(configs, key=lambda c: (loss[c.name], c.C))


def cgrid_models(split: Split, sdir: Path, base_dir: Path, main_dir: Path, e4_dir: Path | None, d: Data,
                 cfg: dict[str, Any], configs: Sequence[NgramConfig]) -> dict[str, Any] | None:
    parts = {c.name: assemble(split, d, cfg, sdir, c) for c in configs}
    if any(v is None for v in parts.values()):
        return None
    ytr, inner = d.y[split.train], _inner(split, d, cfg)
    loss = {k: float(log_loss(ytr, np.clip(v[0], 1e-15, 1 - 1e-15))) for k, v in parts.items()}  # type: ignore[index]
    best, base = select_config(configs, loss), configs[0]
    test = {"TFIDF_LR": np.load(base_dir / "TFIDF_LR_default.npy"), "CatBoost": np.load(main_dir / "CatBoost.npy"),
            "TFIDF_LR_c10": parts[base.name][1], "TFIDF_LR_tuned": parts[best.name][1]}  # type: ignore[index]
    oof = {"TFIDF_LR": np.load(base_dir / "oof_TFIDF_LR_default.npy"),
           "CatBoost": np.load(main_dir / "oof_CatBoost.npy"),
           "TFIDF_LR_c10": parts[base.name][0], "TFIDF_LR_tuned": parts[best.name][0]}  # type: ignore[index]
    pairs = [("_c10", "CatBoost", "TFIDF_LR_c10"), ("_ngt", "CatBoost", "TFIDF_LR_tuned")]
    if e4_dir is not None and (e4_dir / "CatBoost_tuned.npy").exists():
        test["CatBoost_tuned"] = np.load(e4_dir / "CatBoost_tuned.npy")
        oof["CatBoost_tuned"] = np.load(e4_dir / "oof_CatBoost_tuned.npy")
        pairs.append(("_both", "CatBoost_tuned", "TFIDF_LR_tuned"))
    train = star_ensembles(test, oof, ytr, inner, pairs, int(cfg["seed"]))
    curve = {c.name: {"C": c.C, "oof_logloss": loss[c.name], "n_iter": parts[c.name][2],  # type: ignore[index]
                      "oof": parts[c.name][0], "test": parts[c.name][1]} for c in configs}  # type: ignore[index]
    return {"test": test, "train": train, "curve": curve, "best": best}


CGRID_COMPS: tuple[tuple[str, str], ...] = (
    ("TFIDF_LR_tuned", "TFIDF_LR_c10"), ("Voting*_ngt", "Voting*_c10"), ("Stacking*_ngt", "Stacking*_c10"),
    ("Voting*_c10", "TFIDF_LR_c10"), ("Stacking*_c10", "TFIDF_LR_c10"),
    ("Voting*_ngt", "TFIDF_LR_tuned"), ("Stacking*_ngt", "TFIDF_LR_tuned"),
    ("Voting*_both", "TFIDF_LR_tuned"), ("Stacking*_both", "TFIDF_LR_tuned"))


def rule_check(curve: pd.DataFrame, summ: pd.DataFrame, stats: pd.DataFrame, *, max_c: float, max_iter: int
               ) -> dict[str, Any]:
    sel = curve[curve["selected"]]
    out: dict[str, Any] = {"selected_C": {r.split_id: float(r.C) for r in sel.itertuples()},
                           "grid_bounded_everywhere": bool((sel["C"] < max_c).all()),
                           "hit_max_iter": bool((curve["n_iter_max"] >= max_iter).any()), "delta": {}}
    ok = True
    for proto in ("gkf", "temporal_fixed"):
        for kind, metric in HEADLINE:
            part = summ[(summ["protocol"] == proto) & (summ["kind"] == kind)].set_index("model")[metric]
            if "TFIDF_LR_tuned" not in part:
                ok = False
                continue
            delta = float(part["TFIDF_LR_tuned"] - part["TFIDF_LR_c10"])
            out["delta"][f"{proto}_{kind}_{metric}"] = delta
            ok = ok and abs(delta) <= PLATEAU
    out["plateau"] = bool(ok and len(out["delta"]) == 4)
    out["plateau_threshold"] = PLATEAU
    if len(stats):
        row = stats[(stats["model_a"] == "Stacking*_ngt") & (stats["model_b"] == "TFIDF_LR_tuned")
                    & (stats["kind"] == "t1pct") & (stats["metric"] == "recall")]
        if len(row):
            r = row.iloc[0]
            kept = bool(r["diff"] > 0 and r["folds_a_better"] == r["n_folds"] and r["p_nb"] < 0.05)
            out["stacking_vs_ngram_recall_t1pct"] = {"diff": float(r["diff"]), "folds": int(r["folds_a_better"]),
                                                     "n_folds": int(r["n_folds"]), "p_nb": float(r["p_nb"]),
                                                     "advantage_kept": kept}
    return out


def evaluate_cgrid(d: Data, cfg: dict[str, Any], out: Path, splits: Sequence[Split], main_root: Path,
                   base_run: Path, e4_root: Path | None, extra_c: Sequence[float], tol: float, max_iter: int,
                   n_boot: int = rc.N_BOOT) -> None:
    rows, curve, env = [], [], []
    done: list[tuple[Split, dict[str, np.ndarray], dict[str, float]]] = []
    for s in splits:
        sdir, base_dir = out / "probs" / s.split_id, base_run / "probs" / s.split_id
        configs = cgrid_plan(s, base_run, extra_c, tol)
        e4_dir = None if e4_root is None else e4_root / s.protocol / s.split_id
        res = cgrid_models(s, sdir, base_dir, main_root / s.protocol / "probs" / s.split_id, e4_dir, d, cfg, configs)
        if res is None:
            continue
        test, train, best = res["test"], res["train"], res["best"]
        ytr, yte = d.y[s.train], d.y[s.test]
        thr = {m: e6.threshold_at_fpr(train[m][ytr == 0], rc.ALPHA) for m in test}
        for m, p in test.items():
            for kind, t in (("t05", float(cfg["threshold"])), ("t1pct", thr[m])):
                rows.append({"protocol": s.protocol, "split_id": s.split_id, "model": m, "kind": kind,
                             **rc.rates(*rc.confusion(yte, p >= t)), "n_train": len(s.train), "n_test": len(s.test)})
        for name, c in res["curve"].items():
            t1 = e6.threshold_at_fpr(c["oof"][ytr == 0], rc.ALPHA)
            at05, at1 = rc.rates(*rc.confusion(yte, c["test"] >= float(cfg["threshold"]))), \
                rc.rates(*rc.confusion(yte, c["test"] >= t1))
            curve.append({"protocol": s.protocol, "split_id": s.split_id, "config": name, "C": c["C"],
                          "oof_logloss": c["oof_logloss"], "selected": name == best.name,
                          "n_iter_min": min(c["n_iter"]), "n_iter_max": max(c["n_iter"]),
                          "f1_t05": at05["f1"], "recall_t1pct": at1["recall"], "fpr_t1pct": at1["fpr"]})
        save_text(sdir / "trials.json", json.dumps(
            {"trials": {k: v["oof_logloss"] for k, v in res["curve"].items()}, "best": best.name,
             "base_best": configs[0].name, "n_iter": {k: v["n_iter"] for k, v in res["curve"].items()},
             "tol": tol, "max_iter": max_iter}, indent=1))
        done.append((s, test, thr))
        env.append(_env_row(s.split_id, "test", test["TFIDF_LR_c10"], np.load(base_dir / "TFIDF_LR_tuned.npy")))
        env.append(_env_row(s.split_id, "oof", train["TFIDF_LR_c10"], np.load(base_dir / "oof_TFIDF_LR_tuned.npy")))
    if not rows:
        return
    per, cur, env_df = pd.DataFrame(rows), pd.DataFrame(curve), pd.DataFrame(env)
    per.to_csv(out / "per_split.csv", index=False)
    cur.to_csv(out / "curve.csv", index=False)
    env_df.to_csv(out / "environment_check.csv", index=False)
    summ = per.groupby(["protocol", "kind", "model"], sort=False)[list(rc.RATE_NAMES)].mean().reset_index()
    summ.to_csv(out / "summary.csv", index=False)
    lines = ["# Расширенная сетка C настроенной n-граммной модели", "",
             f"Готово разбиений: {len(done)} из {len(splits)}. `_c10`: лучшая конфигурация прогона-основы, обученная "
             "заново; `_tuned` и `_ngt`: конфигурация, выбранная по внеблочному log-loss среди расширенных значений C; "
             "`_both`: с CatBoost из E4.", ""]
    lines += _env_lines(env_df, "Сверка окружения: конфигурация основы, обученная заново, против прогона-основы")
    lines += ["## Кривая по C (выбор по `oof_logloss`; метрики теста описательные)", "",
              rc.md_table(cur.drop(columns=["protocol", "config"])), ""]
    mean_curve = cur[cur["protocol"] == "gkf"].groupby("C")[["oof_logloss", "f1_t05", "recall_t1pct", "fpr_t1pct"]] \
        .mean().reset_index()
    lines += ["## Кривая по C, среднее по фолдам групповой проверки", "", rc.md_table(mean_curve), ""]
    for proto in ("gkf", "temporal_fixed"):
        for kind in rc.KINDS:
            part = summ[(summ["protocol"] == proto) & (summ["kind"] == kind)]
            if len(part):
                lines += [f"## {proto}, {'порог 0,5' if kind == 't05' else 'рабочая точка FPR 1 %'}", "",
                          rc.md_table(part[["model", *rc.RATE_NAMES]]), ""]
    st_df = pd.DataFrame(gkf_comparisons(per[per["protocol"] == "gkf"], CGRID_COMPS))
    if len(st_df):
        st_df.to_csv(out / "stats_gkf.csv", index=False)
        lines += ["## GroupKFold, повтор 0: парные сравнения (t-тест Надо и Бенджио, без поправки)", "",
                  rc.md_table(st_df), ""]
    b_rows = fixed_comparisons(done, CGRID_COMPS, d, cfg, n_boot)
    if b_rows:
        bdf = pd.DataFrame(b_rows)
        bdf.to_csv(out / "bootstrap_fixed.csv", index=False)
        lines += ["## Фиксированная граница: парный групповой бутстреп", "", rc.md_table(bdf), ""]
    check = rule_check(cur, summ, st_df, max_c=max(float(x) for x in extra_c), max_iter=max_iter)
    check["complete"] = len(done) == len(splits)
    save_text(out / "rule_check.json", json.dumps(check, indent=1, ensure_ascii=False))
    lines += ["## Проверка правил, записанных до прогона", "", "```json",
              json.dumps(check, indent=1, ensure_ascii=False), "```", ""]
    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")


def run_cgrid(cfg: dict[str, Any], out: Path, *, threads: int, lr_jobs: int = 6, tol: float = CONV_TOL,
              base_run: Path = BASE_RUN, extra_c: Sequence[float] = EXTRA_C, max_iter: int = CGRID_MAX_ITER,
              split_ids: Sequence[str] | None = None, evaluate_only: bool = False,
              e4_root: Path | None = Path("results/paper2_e4")) -> None:
    c = run_cfg(cfg, threads)
    d = load_data(c)
    out.mkdir(parents=True, exist_ok=True)
    splits = r2_splits(d, c, out / "_folds")
    meta = {"run": "cgrid", "lr_jobs": lr_jobs, "seed": int(c["seed"]), "lr_tol": tol, "lr_max_iter": max_iter,
            "extra_C": list(extra_c), "base_run": str(base_run), "splits": [s.split_id for s in splits],
            "configs": {s.split_id: [x.name for x in cgrid_plan(s, base_run, extra_c, tol)] for s in splits},
            "corpus_sha256": paper2.sha256_file(Path(c["corpus"]))}
    save_text(out / "meta.json", json.dumps(meta, indent=1, ensure_ascii=False, default=str))
    if not evaluate_only:
        tasks: list[FitTask] = []
        for s in splits:
            if split_ids is not None and s.split_id not in split_ids:
                continue
            sdir = out / "probs" / s.split_id
            sdir.mkdir(parents=True, exist_ok=True)
            _check_test_idx(s, sdir, base_run / "probs" / s.split_id)
            tasks += split_tasks(s, d, c, sdir, cgrid_plan(s, base_run, extra_c, tol))
        tasks.sort(key=lambda t: -t.config.C)
        run_tasks(tasks, d, seed=int(c["seed"]), tol=tol, max_iter=max_iter, jobs=lr_jobs)
    evaluate_cgrid(d, c, out, splits, Path(cfg["out_dir"]), base_run,
                   e4_root if e4_root and e4_root.exists() else None, extra_c, tol, max_iter)


def augmented(d: Data, ext: pd.DataFrame, cfg: dict[str, Any]) -> tuple[Data, Split]:
    from src.features.mode_a import extended_matrix

    if cfg["feature_set"] != "extended":
        raise ValueError("external evaluation supports feature_set 'extended' only")
    Xe = extended_matrix(ext["url_canonical"].tolist(), ext["etld1_icann"].tolist(),
                         ext["is_platform_hosted"].astype(bool).tolist()).fillna(0.0).to_numpy(np.float32)
    n = len(d.y)
    both = Data(pd.concat([d.df, ext], ignore_index=True), np.concatenate([d.y, ext["label"].to_numpy(np.int8)]),
                np.concatenate([d.groups, ext[cfg["group_col"]].astype(str).to_numpy()]),
                np.concatenate([d.months, ext["month"].astype(str).to_numpy()]),
                np.concatenate([d.urls, ext["url_canonical"].to_numpy()]), np.vstack([d.Xa, Xe]))
    return both, Split("ext", "full_corpus", np.arange(n), np.arange(n, n + len(ext)))


def evaluate_ext(both: Data, split: Split, ext: pd.DataFrame, corpus: pd.DataFrame, cfg: dict[str, Any], out: Path,
                 counts: dict[str, Any], n_boot: int = rc.N_BOOT) -> None:
    dec = decisions(split, out / "probs", both, cfg)
    y = ext["label"].to_numpy()
    lines = ["# R3. Внешняя проверка: модели обучены на всём corpus_v2", "", "```json",
             json.dumps(counts, indent=1, ensure_ascii=False), "```", ""]
    rows = []
    ph = y == 1
    if ph.any():
        seg = {"all": ph, "platform": ph & ext["is_platform_hosted"].to_numpy(bool),
               "nonplatform": ph & ~ext["is_platform_hosted"].to_numpy(bool)}
        seg.update({f"month:{m}": ph & (ext["month"].to_numpy() == m) for m in sorted(ext.loc[ph, "month"].unique())})
        for name, sel in seg.items():
            if sel.sum() < 30:
                continue
            inv, ng = rc.group_index(ext.loc[sel, cfg["group_col"]].astype(str).to_numpy())
            for kind in rc.KINDS:
                for m in MODELS:
                    pg = rc.group_counts(y[sel], dec[kind][m][sel], inv, ng)
                    b = rc.boot_rates(pg, n_boot)["recall"]
                    rows.append({"set": "phishtank", "segment": name, "kind": kind, "model": m, "metric": "recall",
                                 "value": rc.rates(*pg.sum(axis=0))["recall"], "ci_low": rc.ci(b)[0],
                                 "ci_high": rc.ci(b)[1], "n": int(sel.sum())})
    be = y == 0
    if be.any():
        cb = corpus[corpus["label"] == 0]
        share = cb.groupby(["benign_stratum", "is_homepage"]).size() / len(cb)
        cell = list(zip(ext["benign_stratum"], ext["is_homepage"].astype(bool), strict=True))
        w = np.array([share.get(c, 0.0) if b else 0.0 for c, b in zip(cell, be, strict=True)])
        cnt = pd.Series(cell)[be].value_counts()
        w = np.where(be, w / np.array([cnt.get(c, 1) for c in cell]), 0.0)
        inv, ng = rc.group_index(ext.loc[be, cfg["group_col"]].astype(str).to_numpy())
        strata = {"weighted": be, **{f"stratum:{s}": be & (ext["benign_stratum"].to_numpy() == s)
                                     for s in ("popular", "longtail", "platform")}}
        for kind in rc.KINDS:
            for m in MODELS:
                for name, sel in strata.items():
                    if sel.sum() < 30:
                        continue
                    ww = w[sel] if name == "weighted" else None
                    i2, n2 = rc.group_index(ext.loc[sel, cfg["group_col"]].astype(str).to_numpy())
                    pg = rc.group_counts(y[sel], dec[kind][m][sel], i2, n2, ww)
                    b = rc.boot_rates(pg, n_boot)["fpr"]
                    rows.append({"set": "benign_post_window", "segment": name, "kind": kind, "model": m,
                                 "metric": "fpr", "value": rc.rates(*pg.sum(axis=0))["fpr"], "ci_low": rc.ci(b)[0],
                                 "ci_high": rc.ci(b)[1], "n": int(sel.sum())})
    res = pd.DataFrame(rows)
    res.to_csv(out / "external.csv", index=False)
    for (st, kind), part in res.groupby(["set", "kind"], sort=False):
        w_ = part.pivot(index="model", columns="segment", values="value").reindex(MODELS)
        lines += [f"## {st}, {'порог 0,5' if kind == 't05' else 'рабочая точка FPR 1 % (порог по всему корпусу)'}", "",
                  rc.md_table(w_.reset_index()), ""]
    (out / "tables_external.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate_subset_retrain(d: Data, cfg: dict[str, Any], out: Path, tag: str, keep: np.ndarray, main_root: Path) -> None:
    seed = int(cfg["seed"])
    main = {s.split_id: s for s in paper2.make_splits("gkf", d.df, {**cfg, "protocols": {
        **cfg["protocols"], "gkf": {"n_splits": 5, "repeats": 1}}}, out / "_folds")[0]}
    rows = []
    for s in subset_splits(keep, d.groups, tag, seed=seed):
        if not cached(s, out / "probs"):
            continue
        dec = decisions(s, out / "probs", d, cfg)
        rows += rate_rows({"split_id": s.split_id, "variant": "retrained_on_subset", "n_train": len(s.train)},
                          d.y[s.test], dec)
        ms = main[f"r0_f{s.fold}"]
        mdec = decisions(ms, main_root / "gkf" / "probs", d, cfg)
        sel = keep[ms.test]
        if not np.array_equal(ms.test[sel], s.test):
            raise RuntimeError(f"{s.split_id}: subset test rows differ from the main fold")
        rows += rate_rows({"split_id": s.split_id, "variant": "full_model_subset_eval", "n_train": len(ms.train)},
                          d.y[ms.test], mdec, sel)
    _rm_tree(out / "_folds")
    if not rows:
        return
    per = pd.DataFrame(rows)
    per.to_csv(out / f"{tag}_per_split.csv", index=False)
    summ = per.groupby(["kind", "model", "variant"], sort=False)[list(rc.RATE_NAMES)].mean().unstack("variant")
    flat = pd.DataFrame({f"{m}_{v}": summ[(m, v)] for m in ("f1", "recall", "fpr")
                         for v in ("retrained_on_subset", "full_model_subset_eval")}).reset_index()
    flat.to_csv(out / f"{tag}_summary.csv", index=False)
    (out / f"tables_{tag}.md").write_text(
        f"# R3. Переобучение на подвыборке `{tag}` против оценки полной модели на тех же строках\n\n"
        + rc.md_table(flat) + "\n", encoding="utf-8")


def run_r3(cfg: dict[str, Any], out: Path, *, threads: int, parts: Sequence[str] = R3_PARTS,
           phishtank: Path | None = None, post_config: Path | None = None, tranco_early: Path | None = None,
           evaluate_only: bool = False, max_splits: int | None = None, ext_table: pd.DataFrame | None = None,
           phishtank_after: str | None = None) -> None:
    c = run_cfg(cfg, threads)
    d = load_data(c)
    out.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"run": "R3", "threads": threads, "seed": int(c["seed"]), "models": list(MODELS),
                            "corpus_sha256": paper2.sha256_file(Path(c["corpus"]))}
    if "ext" in parts:
        counts: dict[str, Any] = {}
        ext = ext_table
        if ext is None:
            ext, counts = build_external(c, d.df, phishtank, post_config, phishtank_after)
        if ext is not None and len(ext):
            ext.to_parquet(out / "external_rows.parquet", index=False)
            both, split = augmented(d, ext, c)
            if not evaluate_only:
                train_splits([split], both, c, out / "probs")
            if cached(split, out / "probs"):
                evaluate_ext(both, split, ext, d.df, c, out, counts)
            meta["external"] = counts
        else:
            logger.warning("ext: no external tables given (use --phishtank and/or --post-config) — skipped")
    ctx: rc.Context | None = None
    subsets: dict[str, np.ndarray] = {}
    if "b4" in parts or "a3" in parts:
        ctx = rc.load_context(c, None)
    if "b4" in parts and ctx is not None:
        subsets["b4"] = ~ctx.deficit & ~ctx.phish_only_tld
    if "a3" in parts and ctx is not None:
        if tranco_early is None or not tranco_early.exists():
            logger.warning("a3: early Tranco list not given (--tranco-early) — skipped")
        else:
            early = set(pd.read_csv(tranco_early, header=None, names=["rank", "domain"])["domain"])
            subsets["a3"] = (d.y == 1) | (ctx.stratum == "platform") | d.df["etld1_icann"].isin(early).to_numpy()
    for tag, keep in subsets.items():
        if not evaluate_only:
            train_splits(subset_splits(keep, d.groups, tag, seed=int(c["seed"])), d, c, out / "probs", max_splits)
        evaluate_subset_retrain(d, c, out, tag, keep, Path(cfg["out_dir"]))
        meta[tag] = {"rows_kept": int(keep.sum()), "rows_removed": int((~keep).sum())}
    save_text(out / "meta.json", json.dumps(meta, indent=1, ensure_ascii=False, default=str))


def build_external(cfg: dict[str, Any], corpus: pd.DataFrame, phishtank: Path | None, post_config: Path | None,
                   phishtank_after: str | None = None) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    from src.data.config import load_config as load_corpus_config
    from src.data.external_sets import (external_benign, external_phishing, phishtank_frame, read_table,
                                        submitted_after)

    ccfg = load_corpus_config(cfg["sensitivity"]["corpus_config"])
    obs = pd.read_parquet(ccfg.feed_observations)
    parts, counts = [], {}
    pt = None
    if phishtank is not None and phishtank.exists():
        from src.data.build_corpus import phishing_exclusion_sets
        from src.data.domains import as_frozenset

        pt = phishtank_frame(read_table(phishtank), ccfg)
        canon, _ = phishing_exclusion_sets(obs, [], as_frozenset(ccfg.extra_platform_domains))
        pt_eval = pt if phishtank_after is None else submitted_after(pt, phishtank_after)
        ph, counts["phishtank"] = external_phishing(pt_eval, corpus, canon, seed=ccfg.seed)
        if phishtank_after is not None:
            counts["phishtank"] = {"table": str(phishtank), "table_canonical": int(len(pt)),
                                   "submitted_after": phishtank_after, **counts["phishtank"]}
        parts.append(ph)
    if post_config is not None and post_config.exists():
        pcfg = load_corpus_config(post_config)
        if (pcfg.benign_cc.out_dir / "_meta.json").exists():
            be, counts["benign_post_window"] = external_benign(
                pcfg, corpus, obs, [] if pt is None else pt["url_raw"].tolist())
            parts.append(be)
        else:
            logger.warning("ext: no candidates in %s — external benign skipped", pcfg.benign_cc.out_dir)
    if not parts:
        return None, counts
    return pd.concat(parts, ignore_index=True), counts


def smoke_base(root: Path, threads: int) -> dict[str, Any]:
    from src.experiments.synthetic import write_corpus

    cfg = paper2.load_config(None)
    cfg["corpus"] = str(write_corpus(root / "synthetic_corpus.parquet", phish_per_month=40))
    cfg["manifest"] = None
    cfg["out_dir"] = str(root / "paper2")
    cfg["name"] = "paper2_revision_smoke"
    cfg["protocols"]["gkf"]["repeats"] = 1
    paper2.run(run_cfg(cfg, threads), ["gkf", "temporal_expanding", "temporal_fixed"], use_mlflow=False)
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paper 2 revision runs R1-R3 (resumable).")
    ap.add_argument("run", choices=("r1", "r2", "r3", "conv", "cgrid"))
    ap.add_argument("--config", type=Path, default=Path("configs/paper2.yaml"))
    ap.add_argument("--out", type=Path, default=None, help="по умолчанию results/paper2_revision/<run>")
    ap.add_argument("--threads", type=int, default=8, help="потоки RF и CatBoost; не менять при возобновлении")
    ap.add_argument("--only", nargs="+", default=None, help="части прогона (r1: d1 d2 d3 f5; r3: ext a3 b4)")
    ap.add_argument("--max-splits", type=int, default=None, help="только первые N разбиений каждой части (проверка)")
    ap.add_argument("--evaluate-only", action="store_true", help="не обучать, пересчитать таблицы из кэша")
    ap.add_argument("--smoke", action="store_true", help="синтетический корпус: проверка конвейера")
    ap.add_argument("--lr-jobs", type=int, default=6, help="r2: параллельные обучения логистической регрессии")
    ap.add_argument("--splits", nargs="+", default=None, help="r2: только эти разбиения (r0_f0 … fix_2026-05)")
    ap.add_argument("--max-configs", type=int, default=None, help="r2: только первые N конфигураций (проверка)")
    ap.add_argument("--lr-tol", type=float, default=None,
                    help="критерий остановки L-BFGS (r2: по умолчанию 1e-4, при другом значении каталог вывода — "
                         "r2_tol<значение>; conv и cgrid: по умолчанию 1e-6)")
    ap.add_argument("--base-run", type=Path, default=BASE_RUN,
                    help="conv, cgrid: прогон r2 с тем же tol (лучшие конфигурации разбиений и сверка окружения)")
    ap.add_argument("--extra-c", type=float, nargs="+", default=list(EXTRA_C),
                    help="cgrid: значения C сверх лучшего значения основы")
    ap.add_argument("--lr-max-iter", type=int, default=None,
                    help="conv, cgrid: предел итераций L-BFGS (по умолчанию 2000 и 20000)")
    ap.add_argument("--phishtank", type=Path, default=Path("data/external/phishtank/phishtank_2026-10-02.parquet"))
    ap.add_argument("--post-config", type=Path, default=Path("configs/corpus_v2_post.yaml"))
    ap.add_argument("--phishtank-after", default=None, metavar="YYYY-MM-DD",
                    help="r3, post hoc: только записи PhishTank, поданные позже даты; только часть ext, без внешнего "
                         "benign; каталог вывода — r3_pt_after_<дата>")
    ap.add_argument("--tranco-early", type=Path, default=Path("data/external/tranco_2025-09-28.csv"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    late = args.run in ("conv", "cgrid")
    args.lr_tol = (CONV_TOL if late else LR_TOL_DEFAULT) if args.lr_tol is None else args.lr_tol
    if args.smoke:
        root = Path("results/paper2_revision_smoke")
        cfg = smoke_base(root, args.threads)
        out = args.out or root / args.run
    else:
        cfg = paper2.load_config(args.config)
        name = args.run if args.run != "r2" or args.lr_tol == LR_TOL_DEFAULT else f"r2_tol{args.lr_tol:g}"
        if args.run == "r3" and args.phishtank_after:
            name = f"r3_pt_after_{args.phishtank_after}"
        if late:
            name = f"conv_tol{args.lr_tol:g}" if args.run == "conv" else "r2_cgrid"
        out = args.out or Path("results/paper2_revision") / name
    if args.run == "r1":
        run_r1(cfg, out, threads=args.threads, parts=args.only or R1_PARTS, max_splits=args.max_splits,
               evaluate_only=args.evaluate_only)
    elif args.run == "r2":
        run_r2(cfg, out, threads=args.threads, lr_jobs=args.lr_jobs, split_ids=args.splits,
               max_configs=args.max_configs or (3 if args.smoke else None), evaluate_only=args.evaluate_only,
               e4_root=None if args.smoke else Path("results/paper2_e4"), tol=args.lr_tol)
    elif late:
        base = args.base_run
        if args.smoke:
            base = Path("results/paper2_revision_smoke") / "r2_base"
            run_r2(cfg, base, threads=args.threads, lr_jobs=args.lr_jobs, max_configs=3, e4_root=None, tol=args.lr_tol)
        if args.run == "conv":
            run_conv(cfg, out, threads=args.threads, lr_jobs=args.lr_jobs, tol=args.lr_tol, base_run=base,
                     max_iter=args.lr_max_iter or LR_MAX_ITER, max_splits=args.max_splits,
                     evaluate_only=args.evaluate_only)
        else:
            run_cgrid(cfg, out, threads=args.threads, lr_jobs=args.lr_jobs, tol=args.lr_tol, base_run=base,
                      extra_c=args.extra_c, max_iter=args.lr_max_iter or CGRID_MAX_ITER, split_ids=args.splits,
                      evaluate_only=args.evaluate_only, e4_root=None if args.smoke else Path("results/paper2_e4"))
    else:
        ext = smoke_external(cfg) if args.smoke else None
        post_hoc = bool(args.phishtank_after) and not args.smoke
        run_r3(cfg, out, threads=args.threads,
               parts=("ext",) if post_hoc else args.only or (("ext", "b4") if args.smoke else R3_PARTS),
               phishtank=args.phishtank, post_config=None if post_hoc else args.post_config,
               tranco_early=args.tranco_early, evaluate_only=args.evaluate_only, max_splits=args.max_splits,
               ext_table=ext, phishtank_after=args.phishtank_after if post_hoc else None)
    for f in sorted(out.glob("tables*.md")):
        print(f.read_text(encoding="utf-8"))
    return 0


def smoke_external(cfg: dict[str, Any]) -> pd.DataFrame:
    from src.data.external_sets import EXTERNAL_COLUMNS
    from src.experiments.synthetic import make_corpus

    base = pd.read_parquet(cfg["corpus"])
    ext = make_corpus(n_months=2, phish_per_month=60, seed=7, start="2026-10")
    ext = ext[~ext["etld1_private"].isin(set(base["etld1_private"]))
              & ~ext["url_canonical"].isin(set(base["url_canonical"]))].drop_duplicates("url_canonical")
    ext = ext.assign(platform_key=None, source="synthetic")
    return ext[list(EXTERNAL_COLUMNS)].reset_index(drop=True)


if __name__ == "__main__":
    raise SystemExit(main())
