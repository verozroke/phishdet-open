from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

from src.data.build_corpus import largest_remainder, stable_key

VERDICTS: tuple[str, ...] = ("ok", "wrong", "unclear")
REVIEW_SEED = 20261001
E4_SEED = 20261207
E4_SAMPLES: dict[str, int] = {"phishing_e4": 150, "benign_popular": 75, "benign_longtail": 75}


def defang(url: str) -> str:
    scheme, sep, rest = url.partition("://")
    if not sep:
        return url.replace(".", "[.]")
    host, slash, tail = rest.partition("/")
    return f"{scheme.replace('http', 'hxxp')}://{host.replace('.', '[.]')}{slash}{tail}"


def sample_review(corpus: pd.DataFrame, *, n: int = 200, seed: int = REVIEW_SEED) -> pd.DataFrame:
    parts = {
        "phishing": corpus[corpus["label"] == 1],
        "benign_platform": corpus[(corpus["label"] == 0) & (corpus["benign_stratum"] == "platform")],
    }
    out = []
    for name, part in parts.items():
        if len(part) < n:
            raise ValueError(f"{name}: only {len(part)} rows, need {n}")
        key = stable_key(seed, part["url_canonical"])
        pick = part.assign(_k=key).sort_values("_k", kind="mergesort").head(n)
        out.append(pd.DataFrame({
            "sample": name,
            "label": pick["label"].map({1: "phishing", 0: "benign"}).to_numpy(),
            "month": pick["month"].to_numpy(),
            "benign_stratum": pick["benign_stratum"].to_numpy() if "benign_stratum" in pick else None,
            "etld1_private": pick["etld1_private"].to_numpy(),
            "url_defanged": [defang(u) for u in pick["url_canonical"]],
            "url_canonical": pick["url_canonical"].to_numpy(),
            "verdict": "",
            "evidence": "",
            "comment": "",
        }))
    df = pd.concat(out, ignore_index=True)
    df.insert(0, "review_id", [f"{s[:2]}{i:03d}" for s, i in zip(df["sample"], df.groupby("sample").cumcount())])
    return df


def _review_frame(name: str, pick: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "sample": name,
        "label": pick["label"].map({1: "phishing", 0: "benign"}).to_numpy(),
        "month": pick["month"].to_numpy(),
        "benign_stratum": pick["benign_stratum"].to_numpy(),
        "etld1_private": pick["etld1_private"].to_numpy(),
        "url_defanged": [defang(u) for u in pick["url_canonical"]],
        "url_canonical": pick["url_canonical"].to_numpy(),
        "verdict": "",
        "evidence": "",
        "comment": "",
    })


def sample_review_e4(corpus: pd.DataFrame, exclude_urls: set[str], *, sizes: dict[str, int] | None = None,
                     seed: int = E4_SEED) -> pd.DataFrame:
    sizes = dict(E4_SAMPLES if sizes is None else sizes)
    pool = corpus[~corpus["url_canonical"].isin(exclude_urls)]
    parts = {"phishing_e4": pool[pool["label"] == 1],
             "benign_popular": pool[(pool["label"] == 0) & (pool["benign_stratum"] == "popular")],
             "benign_longtail": pool[(pool["label"] == 0) & (pool["benign_stratum"] == "longtail")]}
    prefix = {"phishing_e4": "pe", "benign_popular": "bp", "benign_longtail": "bl"}
    out = []
    for name, part in parts.items():
        per_month = largest_remainder(sizes[name], part["month"].value_counts().sort_index().astype(float).to_dict())
        keyed = part.assign(_k=stable_key(seed, part["url_canonical"]))
        picks = []
        for month, n in per_month.items():
            m = keyed[keyed["month"] == month].sort_values("_k", kind="mergesort")
            if len(m) < n:
                raise ValueError(f"{name}: month {month} has {len(m)} rows, need {n}")
            picks.append(m.head(n))
        pick = pd.concat(picks).sort_values(["month", "_k"], kind="mergesort")
        frame = _review_frame(name, pick)
        frame.insert(0, "review_id", [f"{prefix[name]}{i:03d}" for i in range(len(frame))])
        out.append(frame)
    return pd.concat(out, ignore_index=True)


def summarize_all(reviews: pd.DataFrame, stratum_shares: dict[str, float]) -> pd.DataFrame:
    by = summarize(reviews)
    rows = by.to_dict("records")
    ph = by[by["sample"].isin(["phishing", "phishing_e4"])]
    if len(ph):
        k, ok = int(ph["wrong"].sum()), int(ph["ok"].sum())
        lo, hi = wilson(k, k + ok)
        rows.append({"sample": "phishing_all", "n": int(ph["n"].sum()), "ok": ok, "wrong": k,
                     "unclear": int(ph["unclear"].sum()), "noise_rate": k / (k + ok) if k + ok else float("nan"),
                     "ci95_low": lo, "ci95_high": hi})
    names = {"popular": "benign_popular", "longtail": "benign_longtail", "platform": "benign_platform"}
    have = by.set_index("sample")
    if all(n in have.index for n in names.values()):
        est = sum(stratum_shares[s] * have.loc[n, "noise_rate"] for s, n in names.items())
        half = math.sqrt(sum((stratum_shares[s] * (have.loc[n, "ci95_high"] - have.loc[n, "ci95_low"]) / 2) ** 2
                             for s, n in names.items()))
        rows.append({"sample": "benign_weighted", "n": int(sum(have.loc[n, "n"] for n in names.values())),
                     "ok": int(sum(have.loc[n, "ok"] for n in names.values())),
                     "wrong": int(sum(have.loc[n, "wrong"] for n in names.values())),
                     "unclear": int(sum(have.loc[n, "unclear"] for n in names.values())),
                     "noise_rate": est, "ci95_low": max(0.0, est - half), "ci95_high": min(1.0, est + half)})
    return pd.DataFrame(rows)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarize(review: pd.DataFrame) -> pd.DataFrame:
    v = review["verdict"].fillna("").astype(str).str.strip().str.lower()
    bad = sorted(set(v) - set(VERDICTS))
    if bad:
        raise ValueError(f"unfilled or invalid verdicts: {bad} (allowed: {VERDICTS})")
    rows = []
    for name, g in review.assign(verdict=v).groupby("sample", sort=False):
        k, ok, unclear = int((g["verdict"] == "wrong").sum()), int((g["verdict"] == "ok").sum()), \
            int((g["verdict"] == "unclear").sum())
        lo, hi = wilson(k, k + ok)
        rows.append({"sample": name, "n": len(g), "ok": ok, "wrong": k, "unclear": unclear,
                     "noise_rate": k / (k + ok) if k + ok else float("nan"), "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Manual label review for corpus_v2.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--corpus", type=Path, default=Path("data/corpus/corpus_v2/corpus_v2.parquet"))
    s.add_argument("--out", type=Path, default=Path("data/corpus/corpus_v2/manual_review.csv"))
    s.add_argument("--n", type=int, default=200)
    m = sub.add_parser("summarize")
    m.add_argument("--review", type=Path, default=Path("data/corpus/corpus_v2/manual_review.csv"))
    e = sub.add_parser("sample-e4")
    e.add_argument("--corpus", type=Path, default=Path("data/corpus/corpus_v2/corpus_v2.parquet"))
    e.add_argument("--previous", type=Path, default=Path("data/corpus/corpus_v2/manual_review.csv"))
    e.add_argument("--out", type=Path, default=Path("data/corpus/corpus_v2/manual_review_e4.csv"))
    a = sub.add_parser("summarize-all")
    a.add_argument("--corpus", type=Path, default=Path("data/corpus/corpus_v2/corpus_v2.parquet"))
    a.add_argument("--reviews", type=Path, nargs="+",
                   default=[Path("data/corpus/corpus_v2/manual_review.csv"),
                            Path("data/corpus/corpus_v2/manual_review_e4.csv")])
    a.add_argument("--out", type=Path, default=Path("data/corpus/corpus_v2/manual_review_all_summary.csv"))
    args = ap.parse_args(argv)
    if args.cmd == "sample-e4":
        if args.out.exists():
            print(f"{args.out} already exists — not overwriting")
            return 1
        prev = pd.read_csv(args.previous, keep_default_na=False, encoding="utf-8-sig")
        df = sample_review_e4(pd.read_parquet(args.corpus), set(prev["url_canonical"]))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False, encoding="utf-8-sig")
        print(f"written {len(df)} rows → {args.out}")
        return 0
    if args.cmd == "summarize-all":
        corpus = pd.read_parquet(args.corpus, columns=["label", "benign_stratum"])
        shares = corpus.loc[corpus["label"] == 0, "benign_stratum"].value_counts(normalize=True).to_dict()
        rev = pd.concat([pd.read_csv(f, keep_default_na=False, encoding="utf-8-sig") for f in args.reviews],
                        ignore_index=True)
        res = summarize_all(rev, shares)
        print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        res.to_csv(args.out, index=False)
        return 0
    if args.cmd == "sample":
        if args.out.exists():
            print(f"{args.out} already exists — not overwriting (удалите файл вручную, если нужна новая выгрузка)")
            return 1
        df = sample_review(pd.read_parquet(args.corpus), n=args.n)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False, encoding="utf-8-sig")
        print(f"written {len(df)} rows → {args.out}")
    else:
        res = summarize(pd.read_csv(args.review, keep_default_na=False, encoding="utf-8-sig"))
        print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        res.to_csv(args.review.with_name("manual_review_summary.csv"), index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
