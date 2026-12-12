from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import yaml

from src.data.domains import as_frozenset, domain_info, platform_key

ALWAYS_EXCLUDED: tuple[str, ...] = ("pages.dev", "trycloudflare.com", "ipfs.dweb.link")
COVERAGE_THRESHOLD = 0.5
SUBSETS: tuple[str, ...] = ("no_deficit", "deficit_only")


@dataclass(frozen=True, slots=True)
class PlatformLists:

    listed: frozenset[str]
    extra_icann: frozenset[str]


def load_platform_lists(corpus_config: Path) -> PlatformLists:
    raw = yaml.safe_load(Path(corpus_config).read_text(encoding="utf-8"))
    plat = raw["platforms"]
    extra = as_frozenset(plat.get("extra_icann_domains", []))
    return PlatformLists(listed=as_frozenset(plat["psl_private_suffixes"]) | extra, extra_icann=extra)


def platform_keys(urls: Sequence[str], lists: PlatformLists) -> np.ndarray:
    hosts = pd.Series([urlsplit(u).hostname or "" for u in urls])
    uniq = hosts.drop_duplicates()
    keys = dict(zip(uniq, uniq.map(lambda h: platform_key(domain_info(h, lists.extra_icann)) if h else None),
                    strict=True))
    out = hosts.map(keys).to_numpy(dtype=object)
    return np.where(pd.Series(out).isin(lists.listed).to_numpy(), out, None)


def platform_coverage(keys: np.ndarray, y: np.ndarray, listed: Iterable[str]) -> pd.DataFrame:
    listed = sorted(set(listed))
    y = np.asarray(y).astype(int)
    k = pd.Series(keys, dtype=object)
    on = k.isin(listed).to_numpy()
    n_ph = pd.Series(k[on & (y == 1)]).value_counts()
    n_bn = pd.Series(k[on & (y == 0)]).value_counts()
    tab = pd.DataFrame({"n_phishing": n_ph, "n_benign": n_bn}).reindex(listed).fillna(0).astype(int)
    tab = tab[(tab["n_phishing"] > 0) | (tab["n_benign"] > 0)]
    tot_ph, tot_bn = int(tab["n_phishing"].sum()), int(tab["n_benign"].sum())
    tab["share_phishing"] = tab["n_phishing"] / tot_ph if tot_ph else 0.0
    tab["share_benign"] = tab["n_benign"] / tot_bn if tot_bn else 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        tab["coverage"] = np.where(tab["share_phishing"] > 0, tab["share_benign"] / tab["share_phishing"], np.nan)
    tab.index.name = "platform"
    return tab.sort_values("n_phishing", ascending=False, kind="mergesort")


def select_excluded(coverage: pd.DataFrame, *, always: Iterable[str] = ALWAYS_EXCLUDED,
                    threshold: float = COVERAGE_THRESHOLD) -> list[str]:
    low = coverage.index[(coverage["coverage"] < threshold).to_numpy()].tolist()
    return sorted(set(low) | set(always))


def exclude_rows(keys: np.ndarray, excluded: Iterable[str]) -> np.ndarray:
    return pd.Series(keys, dtype=object).isin(set(excluded)).to_numpy()


def subset_masks(excluded_mask_test: np.ndarray) -> dict[str, np.ndarray]:
    return {"no_deficit": np.flatnonzero(~excluded_mask_test), "deficit_only": np.flatnonzero(excluded_mask_test)}


def describe(coverage: pd.DataFrame, excluded: Sequence[str], mask: np.ndarray, y: np.ndarray, *,
             threshold: float, always: Sequence[str]) -> dict[str, Any]:
    y = np.asarray(y).astype(int)
    return {
        "rule": {"coverage_below": threshold, "always": list(always),
                 "decision": "автор, 05.10.2026 (вариант б) и 07.10.2026 (правило)"},
        "excluded_platforms": list(excluded),
        "excluded_rows": {"phishing": int((mask & (y == 1)).sum()), "benign": int((mask & (y == 0)).sum()),
                          "phishing_share": round(float(mask[y == 1].mean()), 4) if (y == 1).any() else None,
                          "benign_share": round(float(mask[y == 0].mean()), 4) if (y == 0).any() else None},
        "coverage": {p: {"n_phishing": int(r.n_phishing), "n_benign": int(r.n_benign),
                         "coverage": None if pd.isna(r.coverage) else round(float(r.coverage), 4)}
                     for p, r in coverage.iterrows()},
    }
