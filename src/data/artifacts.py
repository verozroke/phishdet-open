from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

ALARM_THRESHOLD = 0.75


def roc_auc(y: np.ndarray | pd.Series, score: np.ndarray | pd.Series) -> float:
    y_arr = np.asarray(y).astype(bool)
    n_pos = int(y_arr.sum())
    n_neg = int(y_arr.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(np.asarray(score, dtype=float)).rank(method="average").to_numpy()
    return float((ranks[y_arr].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def separability(auc: float) -> float:
    return float("nan") if np.isnan(auc) else max(auc, 1.0 - auc)


def structural_probes(df: pd.DataFrame) -> pd.DataFrame:
    url = df["url_canonical"]
    rest = url.str.replace(r"^https?://[^/]+", "", regex=True)
    path = rest.str.split("?", n=1).str[0]
    query = rest.str.split("?", n=1).str[1].fillna("")
    host_dots = df["host"].str.count(r"\.")
    etld_dots = df["etld1_icann"].str.count(r"\.")
    months = sorted(df["month"].unique())
    month_idx = df["month"].map({m: i for i, m in enumerate(months)})
    return pd.DataFrame(
        {
            "is_homepage": df["is_homepage"].astype(int),
            "url_length": url.str.len(),
            "path_length": path.str.len(),
            "path_slashes": path.str.count("/"),
            "n_subdomain_levels": (host_dots - etld_dots).clip(lower=0),
            "has_query": (query != "").astype(int),
            "n_query_params": query.map(lambda q: 0 if not q else q.count("&") + 1),
            "is_https": url.str.startswith("https://").astype(int),
            "has_www": df["host"].str.startswith("www.").astype(int),
            "is_platform_hosted": df["is_platform_hosted"].astype(int),
            "month_index": month_idx,
        }
    )


PLATFORM_PROBE_MIN_ROWS = 200
PLATFORM_PROBE_MIN_PER_CLASS = 30


def homepage_within_platforms(df: pd.DataFrame, platform_keys: pd.Series,
                              min_rows: int = PLATFORM_PROBE_MIN_ROWS,
                              min_per_class: int = PLATFORM_PROBE_MIN_PER_CLASS) -> dict[str, dict[str, float | int]]:
    out: dict[str, dict[str, float | int]] = {}
    keys = pd.Series(platform_keys.to_numpy(), index=df.index)
    for p, idx in keys.dropna().groupby(keys.dropna()).groups.items():
        part = df.loc[idx]
        n_pos = int(part["label"].sum())
        if len(part) < min_rows or min(n_pos, len(part) - n_pos) < min_per_class:
            continue
        auc = roc_auc(part["label"].to_numpy(), part["is_homepage"].astype(int).to_numpy())
        out[str(p)] = {"n": int(len(part)), "auc": round(auc, 4), "separability": round(separability(auc), 4)}
    return dict(sorted(out.items()))


def artifact_report(df: pd.DataFrame, top_tlds: int = 20, platform_keys: pd.Series | None = None) -> dict[str, Any]:
    y = df["label"].to_numpy()
    probes = structural_probes(df)
    features = {}
    for name in probes.columns:
        auc = roc_auc(y, probes[name])
        features[name] = {"auc": round(auc, 4), "separability": round(separability(auc), 4)}

    tld = df["host"].str.rsplit(".", n=1).str[-1]
    tld_report = {}
    for t in tld.value_counts().head(top_tlds).index:
        ind = (tld == t).astype(int)
        auc = roc_auc(y, ind)
        tld_report[t] = {
            "share_phishing": round(float(ind[df["label"] == 1].mean()), 4),
            "share_benign": round(float(ind[df["label"] == 0].mean()), 4),
            "separability": round(separability(auc), 4),
        }

    by_class = (
        probes.assign(label=df["label"].to_numpy())
        .groupby("label")[["is_homepage", "is_https", "has_www", "is_platform_hosted", "has_query"]]
        .mean()
        .round(4)
    )
    alarms = [n for n, v in features.items() if v["separability"] > ALARM_THRESHOLD]
    alarms += [f"tld:{t}" for t, v in tld_report.items() if v["separability"] > ALARM_THRESHOLD]
    within = homepage_within_platforms(df, platform_keys) if platform_keys is not None else {}
    alarms += [f"is_homepage@{p}" for p, v in within.items() if v["separability"] > ALARM_THRESHOLD]
    out = {
        "alarm_threshold": ALARM_THRESHOLD,
        "features": features,
        "tld_indicators": tld_report,
        "class_shares": {str(k): v for k, v in by_class.to_dict(orient="index").items()},
        "alarms": alarms,
    }
    if platform_keys is not None:
        out["homepage_within_platform"] = within
    return out
