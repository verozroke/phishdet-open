from __future__ import annotations

import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.paper2_tld import phish_only_tld_mask, tld_of
from src.experiments import paper2

MODELS: tuple[str, ...] = ("RandomForest", "CatBoost", "TFIDF_LR", "Voting", "Voting*", "Stacking", "Stacking*")
ENSEMBLES: tuple[str, ...] = ("Voting", "Voting*", "Stacking", "Stacking*")
ALPHA = 0.01
N_BOOT = 1000
SEED = 42
KINDS: tuple[str, ...] = ("t05", "t1pct")
RATE_NAMES: tuple[str, ...] = ("f1", "precision", "recall", "fpr")


@dataclass
class Context:

    cfg: dict[str, Any]
    df: pd.DataFrame
    y: np.ndarray
    months: np.ndarray
    groups: np.ndarray
    platform: np.ndarray
    plat_key: np.ndarray
    listed: frozenset[str]
    deficit: np.ndarray
    deficit_platforms: list[str]
    tld: np.ndarray
    phish_only_tld: np.ndarray
    stratum: np.ndarray
    thresholds: dict[tuple[str, str, str], float]


def load_thresholds(e6_per_split: Path, alpha: float = ALPHA) -> dict[tuple[str, str, str], float]:
    e6 = pd.read_csv(e6_per_split)
    sel = e6[(e6["subset"] == "all") & (e6["test_month"] == "all") & np.isclose(e6["alpha"], alpha)]
    return {(r.protocol, r.split_id, r.model): float(r.threshold) for r in sel.itertuples()}


def load_context(cfg: dict[str, Any], e6_per_split: Path | None = Path("results/paper2_e6/per_split.csv")) -> Context:
    df = paper2.load_corpus(Path(cfg["corpus"]))
    y = df["label"].to_numpy(np.int8)
    sens = paper2.prepare_sensitivity(df, cfg)
    if sens is None:
        raise ValueError("sensitivity section must be enabled in the config")
    excluded, deficit, _ = sens
    from src.evaluation.sensitivity import load_platform_lists, platform_keys

    cc = Path(cfg["sensitivity"]["corpus_config"])
    if not cc.is_absolute() and not cc.exists():
        cc = Path(__file__).resolve().parents[2] / cc
    lists = load_platform_lists(cc)
    plat_key = platform_keys(df["url_canonical"].tolist(), lists)
    tld = np.array([tld_of(u) for u in df["url_canonical"]], dtype=object)
    phish_only, _ = phish_only_tld_mask(tld, y)
    stratum = df["benign_stratum"].astype(object).where(y == 0, "phishing").to_numpy()
    thr = load_thresholds(e6_per_split) if e6_per_split is not None and e6_per_split.exists() else {}
    return Context(cfg=cfg, df=df, y=y, months=df["month"].to_numpy().astype(str),
                   groups=df[cfg["group_col"]].astype(str).to_numpy(),
                   platform=df["is_platform_hosted"].to_numpy(bool), plat_key=plat_key, listed=lists.listed,
                   deficit=np.asarray(deficit, bool), deficit_platforms=list(excluded), tld=tld,
                   phish_only_tld=np.asarray(phish_only, bool), stratum=stratum, thresholds=thr)


def make_splits(ctx: Context, protocol: str) -> list[paper2.Split]:
    with tempfile.TemporaryDirectory() as tmp:
        splits, _ = paper2.make_splits(protocol, ctx.df, ctx.cfg, Path(tmp))
    return splits


def load_probs(ctx: Context, split: paper2.Split, models: Sequence[str] = MODELS,
               prob_root: Path | None = None) -> dict[str, np.ndarray]:
    d = (prob_root or Path(ctx.cfg["out_dir"]) / split.protocol / "probs") / split.split_id
    if not np.array_equal(np.load(d / "test_idx.npy"), split.test):
        raise RuntimeError(f"{split.split_id}: cached test indices differ from the reconstructed split")
    return {m: np.load(d / f"{paper2._fname(m)}.npy") for m in models}


def iter_splits(ctx: Context, protocol: str, models: Sequence[str] = MODELS,
                max_splits: int | None = None) -> Iterator[tuple[paper2.Split, dict[str, np.ndarray]]]:
    splits = make_splits(ctx, protocol)
    for s in splits if max_splits is None else splits[:max_splits]:
        yield s, load_probs(ctx, s, models)


def threshold_for(ctx: Context, split: paper2.Split, model: str, kind: str) -> float:
    if kind == "t05":
        return float(ctx.cfg["threshold"])
    if kind == "t1pct":
        return ctx.thresholds[(split.protocol, split.split_id, model)]
    raise ValueError(f"unknown threshold kind {kind!r}")


def confusion(y: np.ndarray, pred: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float, float, float]:
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    return (float(w[pred & y].sum()), float(w[pred & ~y].sum()), float(w[~pred & y].sum()),
            float(w[~pred & ~y].sum()))


def rates(tp: Any, fp: Any, fn: Any, tn: Any) -> dict[str, Any]:
    tp, fp, fn, tn = (np.asarray(v, float) for v in (tp, fp, fn, tn))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {"f1": 2 * tp / (2 * tp + fp + fn), "precision": tp / (tp + fp), "recall": tp / (tp + fn),
               "fpr": fp / (fp + tn)}
    return {k: (float(np.nan_to_num(v)) if v.ndim == 0 else np.nan_to_num(v)) for k, v in out.items()}


def group_counts(y: np.ndarray, pred: np.ndarray, inv: np.ndarray, n_groups: int,
                 w: np.ndarray | None = None) -> np.ndarray:
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    cells = (pred & y, pred & ~y, ~pred & y, ~pred & ~y)
    return np.column_stack([np.bincount(inv, weights=w * c, minlength=n_groups) for c in cells])


def group_index(groups: np.ndarray) -> tuple[np.ndarray, int]:
    _, inv = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    return inv, int(inv.max()) + 1 if len(inv) else 0


def boot_multiplicities(n_groups: int, n_boot: int = N_BOOT, seed: int = SEED, chunk: int = 100) -> Iterator[np.ndarray]:
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        draws = rng.integers(0, n_groups, size=(b, n_groups))
        yield np.stack([np.bincount(row, minlength=n_groups) for row in draws]).astype(float)
        done += b


def boot_rates(per_group: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {k: [] for k in RATE_NAMES}
    for w in boot_multiplicities(len(per_group), n_boot, seed):
        s = w @ per_group
        r = rates(s[:, 0], s[:, 1], s[:, 2], s[:, 3])
        for k in RATE_NAMES:
            parts[k].append(r[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


def ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    lo, hi = np.quantile(np.asarray(values, float), [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def boot_p(diffs: np.ndarray) -> float:
    d = np.asarray(diffs, float)
    return float(min(1.0, 2.0 * min(np.mean(d <= 0), np.mean(d >= 0))))


def md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v)
                 else ("" if (not isinstance(v, str) and pd.isna(v)) else str(v)) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
