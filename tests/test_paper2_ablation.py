from __future__ import annotations

import pandas as pd
import pytest

from src.analysis.paper2_ablation import FEATURE_GROUPS, check_groups, configurations, summarize
from src.features.mode_a import EXTENDED_FEATURES


def test_groups_partition_all_features() -> None:
    check_groups(FEATURE_GROUPS)
    assert sum(len(g) for g in FEATURE_GROUPS.values()) == len(EXTENDED_FEATURES)


def test_check_groups_rejects_bad_partition() -> None:
    with pytest.raises(ValueError):
        check_groups({"a": ("url_length",), "b": ("url_length",)})
    bad = dict(FEATURE_GROUPS)
    bad["host"] = bad["host"][1:]
    with pytest.raises(ValueError):
        check_groups(bad)


def test_configurations_shapes_and_order() -> None:
    c = configurations()
    assert c["all"] == list(EXTENDED_FEATURES)
    for g, feats in FEATURE_GROUPS.items():
        assert set(c[f"only:{g}"]) == set(feats)
        assert set(c[f"drop:{g}"]) == set(EXTENDED_FEATURES) - set(feats)
        assert c[f"drop:{g}"] == [f for f in EXTENDED_FEATURES if f not in feats]


def test_summarize_deltas_against_all() -> None:
    rows = pd.DataFrame({
        "config": ["all", "all", "only:x", "only:x"], "fold": [0, 1, 0, 1], "n_features": [31, 31, 3, 3],
        "f1": [0.8, 0.9, 0.7, 0.95], "recall": [0.8] * 4, "fpr": [0.1] * 4, "roc_auc": [0.9] * 4,
        "tpr_at_fpr_1pct": [0.5] * 4,
    })
    s = summarize(rows).set_index("config")
    assert s.loc["all", "d_f1"] == 0.0
    assert s.loc["only:x", "d_f1"] == pytest.approx(-0.025)
    assert s.loc["only:x", "folds_f1_below_all"] == 1
