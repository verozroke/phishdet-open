from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.canonicalize import CanonicalizationError, canonicalize
from src.data.domains import domain_info, platform_key

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"


def js_divergence(p: pd.Series, q: pd.Series) -> float:
    idx = p.index.union(q.index)
    p = p.reindex(idx, fill_value=0).to_numpy(float)
    q = q.reindex(idx, fill_value=0).to_numpy(float)
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def enrich(obs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for u, ts in zip(obs["url_raw"], obs["first_seen_ts"], strict=True):
        try:
            c = canonicalize(u)
        except CanonicalizationError:
            continue
        info = domain_info(c.host)
        rows.append((c.url, ts, c.host, info.etld1_icann, info.etld1_private, info.is_platform_hosted,
                     platform_key(info), c.is_homepage, c.scheme == "https", c.host.rsplit(".", 1)[-1]))
    df = pd.DataFrame(rows, columns=["url", "ts", "host", "etld1_icann", "etld1_private", "platform",
                                     "platform_key", "homepage", "https", "tld"])
    df = df.drop_duplicates("url")
    df["month"] = df["ts"].dt.tz_convert("UTC").dt.strftime("%Y-%m")
    return df


def monthly_table(df: pd.DataFrame, baseline_months: list[str]) -> pd.DataFrame:
    base = df[df["month"].isin(baseline_months)]
    base_tld = base["tld"].value_counts()
    base_plat = base["platform_key"].fillna("(none)").value_counts()
    out = []
    for m, part in df.groupby("month"):
        out.append({
            "month": m, "n_urls": len(part), "n_etld1_private": part["etld1_private"].nunique(),
            "share_platform": part["platform"].mean(), "share_homepage": part["homepage"].mean(),
            "share_https": part["https"].mean(), "top_tld": part["tld"].value_counts().index[0],
            "js_tld_vs_base": js_divergence(part["tld"].value_counts(), base_tld),
            "js_platform_vs_base": js_divergence(part["platform_key"].fillna("(none)").value_counts(), base_plat),
        })
    return pd.DataFrame(out)


def _style(ax) -> None:  # type: ignore[no-untyped-def]
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _month_ticks(ax, months: list[str]) -> None:  # type: ignore[no-untyped-def]
    idx = [i for i, m in enumerate(months) if m.endswith(("-01", "-04", "-07", "-10"))]
    ax.set_xticks(idx, [months[i] for i in idx], rotation=0)


def make_figures(tab: pd.DataFrame, df: pd.DataFrame, out: Path, window_start: str) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "text.color": INK,
                         "axes.labelcolor": INK2, "figure.facecolor": SURFACE})
    months = tab["month"].tolist()
    x = np.arange(len(months))
    wi = months.index(window_start) if window_start in months else None
    paths: list[Path] = []

    def shade(ax) -> None:  # type: ignore[no-untyped-def]
        if wi is not None:
            ax.axvspan(wi - 0.5, len(months) - 0.5, color="#f0efec", zorder=0)
            ax.text(wi, ax.get_ylim()[1], "  окно corpus_v2", va="top", ha="left", color=INK2, fontsize=8)

    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    _style(ax)
    ax.bar(x, tab["n_urls"], width=0.7, color=S1, zorder=2)
    ax.set_ylabel("Новые уникальные URL за месяц")
    _month_ticks(ax, months)
    shade(ax)
    last = len(months) - 1
    ax.annotate("сентябрь 2026\nнеполный", (last, tab["n_urls"].iloc[-1]), xytext=(0, 14),
                textcoords="offset points", ha="center", fontsize=7, color=INK2)
    fig.tight_layout()
    paths.append(out / "fig_phish_monthly_volume.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    _style(ax)
    series = [("share_platform", "На хостинг-платформах", S1), ("share_homepage", "Главная страница", S2),
              ("share_https", "Схема HTTPS", S3)]
    ends = {col: tab[col].iloc[-1] * 100 for col, _, _ in series}
    placed: dict[str, float] = {}
    for col in sorted(ends, key=ends.get):
        y_lab = ends[col]
        if placed:
            y_lab = max(y_lab, max(placed.values()) + 6)
        placed[col] = y_lab
    for col, label, color in series:
        ax.plot(x, tab[col] * 100, color=color, linewidth=2, label=label, zorder=3)
        ax.text(x[-1] + 0.4, placed[col], label, color=INK, fontsize=8, va="center")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Доля URL, %")
    _month_ticks(ax, months)
    shade(ax)
    ax.set_xlim(-0.6, len(months) + 5.5)
    ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=3, bbox_to_anchor=(0, 1.16))
    fig.tight_layout()
    paths.append(out / "fig_phish_structure_shares.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    _style(ax)
    for col, label, color in [("js_tld_vs_base", "Распределение TLD", S1),
                              ("js_platform_vs_base", "Распределение платформ", S2)]:
        ax.plot(x, tab[col], color=color, linewidth=2, marker="o", markersize=3.5, label=label, zorder=3)
    ax.set_ylabel("JS-дивергенция к базе\n(ноя 2024 – апр 2025)")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    _month_ticks(ax, months)
    shade(ax)
    fig.tight_layout()
    paths.append(out / "fig_phish_drift_js.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)

    first = df[df["month"] < window_start]
    second = df[df["month"] >= window_start]
    top = pd.concat([first["platform_key"], second["platform_key"]]).value_counts().head(10).index[::-1]
    a = first["platform_key"].value_counts(normalize=True).reindex(top, fill_value=0) * 100
    b = second["platform_key"].value_counts(normalize=True).reindex(top, fill_value=0) * 100
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(top))
    ax.barh(y + 0.19, a.values, height=0.36, color=S1, label=f"до окна ({first['month'].min()} – {first['month'].max()})")
    ax.barh(y - 0.19, b.values, height=0.36, color=S2, label=f"окно corpus_v2 ({second['month'].min()} – {second['month'].max()})")
    ax.set_yticks(y, list(top))
    ax.set_xlabel("Доля среди фишинговых URL на хостинг-платформах за период, %")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    paths.append(out / "fig_phish_top_platforms.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=None)
    ap.add_argument("--obs", type=Path, default=Path("data/interim/feed_observations.parquet"))
    ap.add_argument("--out", type=Path, default=Path("results/phishing_drift"))
    ap.add_argument("--window-start", default="2025-10")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    obs = pd.read_parquet(args.obs)
    obs = obs[obs["source"] == "openphish"]
    df = enrich(obs)
    months = sorted(df["month"].unique())
    full = [m for m in months if m >= "2024-11"]
    baseline = full[:6]
    tab = monthly_table(df, baseline)
    tab.to_csv(args.out / "monthly.csv", index=False)
    figs = make_figures(tab, df, args.out, args.window_start)
    summary = {
        "n_urls": int(len(df)), "first": str(df["ts"].min()), "last": str(df["ts"].max()),
        "baseline_months": baseline, "n_etld1_icann": int(df["etld1_icann"].nunique()),
        "n_etld1_private": int(df["etld1_private"].nunique()),
        "share_platform": round(float(df["platform"].mean()), 4),
        "share_homepage": round(float(df["homepage"].mean()), 4),
        "share_https": round(float(df["https"].mean()), 4),
        "top_tlds": df["tld"].value_counts(normalize=True).head(10).round(4).to_dict(),
        "top_platforms": df["platform_key"].value_counts(normalize=True).head(10).round(4).to_dict(),
        "figures": [str(p) for p in figs],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
