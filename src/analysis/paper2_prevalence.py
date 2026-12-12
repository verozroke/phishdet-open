from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PREVALENCES: tuple[float, ...] = (1 / 3, 0.10, 0.01, 0.001)
MODELS: tuple[str, ...] = ("RandomForest", "CatBoost", "TFIDF_LR", "Voting", "Voting*", "Stacking", "Stacking*")


def precision_at_prevalence(tpr: np.ndarray | float, fpr: np.ndarray | float,
                            prevalence: float) -> np.ndarray | float:
    if not 0.0 < prevalence < 1.0:
        raise ValueError(f"prevalence must be in (0, 1), got {prevalence}")
    tpr_a, fpr_a = np.asarray(tpr, dtype=float), np.asarray(fpr, dtype=float)
    if np.any((tpr_a < 0) | (tpr_a > 1) | (fpr_a < 0) | (fpr_a > 1)):
        raise ValueError("tpr and fpr must be in [0, 1]")
    num = tpr_a * prevalence
    den = num + fpr_a * (1.0 - prevalence)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    return float(out) if np.ndim(out) == 0 else out


def summarize(per_split: pd.DataFrame, prevalences: tuple[float, ...] = PREVALENCES,
              models: tuple[str, ...] = MODELS, protocol: str = "gkf", subset: str = "all") -> pd.DataFrame:
    d = per_split[(per_split.protocol == protocol) & (per_split.subset == subset) & (per_split.test_month == "all")]
    rows = []
    for (model, alpha), g in d.groupby(["model", "alpha"], sort=False):
        if model not in models:
            continue
        for pi in prevalences:
            p = precision_at_prevalence(g.recall.to_numpy(), g.fpr.to_numpy(), pi)
            rows.append({"model": model, "alpha": float(alpha), "prevalence": float(pi),
                         "tpr_mean": float(g.recall.mean()), "fpr_mean": float(g.fpr.mean()),
                         "precision_mean": float(np.nanmean(p)), "precision_min": float(np.nanmin(p)),
                         "precision_max": float(np.nanmax(p)),
                         "precision_of_means": float(precision_at_prevalence(g.recall.mean(), g.fpr.mean(), pi)),
                         "n_splits": int(len(g))})
    out = pd.DataFrame(rows)
    out["model"] = pd.Categorical(out.model, categories=list(models), ordered=True)
    return out.sort_values(["alpha", "model", "prevalence"], ascending=[True, True, False]).reset_index(drop=True)


def to_markdown(s: pd.DataFrame, alpha: float = 0.01) -> str:
    t = s[s.alpha == alpha].pivot_table(index="model", columns="prevalence", values="precision_mean", observed=True)
    t = t[sorted(t.columns, reverse=True)]
    head = "| Модель | " + " | ".join(f"π = {c:.3g}" for c in t.columns) + " |"
    lines = [f"Точность при целевом FPR {alpha:.1%} (порог по обучающей части, GroupKFold 5 × 5)", "", head,
             "|" + "---|" * (len(t.columns) + 1)]
    lines += [f"| {m} | " + " | ".join(f"{v:.3f}" for v in r) + " |" for m, r in t.iterrows()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Точность рабочей точки E6 при сценариях доли фишинга")
    ap.add_argument("--e6", type=Path, default=Path("results/paper2_e6"))
    ap.add_argument("--out", type=Path, default=Path("results/paper2_prevalence"))
    a = ap.parse_args(argv)
    ps = pd.read_csv(a.e6 / "per_split.csv")
    s = summarize(ps)
    a.out.mkdir(parents=True, exist_ok=True)
    s.to_csv(a.out / "summary.csv", index=False)
    (a.out / "tables.md").write_text("\n\n".join(to_markdown(s, al) for al in sorted(s.alpha.unique())) + "\n",
                                     encoding="utf-8")
    meta = {"experiment": "precision at assumed phishing prevalence (from E6 operating points)",
            "formula": "precision = TPR*pi / (TPR*pi + FPR*(1-pi))",
            "source": str(a.e6 / "per_split.csv"), "protocol": "gkf", "subset": "all",
            "prevalences_assumed": list(PREVALENCES), "note": "prevalences are scenarios, not measurements",
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(to_markdown(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
