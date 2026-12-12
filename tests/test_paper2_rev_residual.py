from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis import paper2_rev_residual as c3
from src.analysis.paper2_rev_threshold import LEVELS, composition_cells, decompose


def _benign(n: int, seed: int, shift: float) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    stratum = rng.choice(["popular", "longtail", "platform"], size=n, p=[0.5, 0.3, 0.2])
    plat = np.where(stratum == "platform", rng.choice(["github.io", "vercel.app"], size=n), None)
    tld = rng.choice(["com", "org", "net", "xyz"], size=n, p=[0.6, 0.2, 0.15, 0.05])
    cells = composition_cells(stratum, plat, tld)
    rate = 0.01 + shift * (stratum == "platform") + 0.5 * shift * (tld == "org")
    pred = rng.random(n) < rate
    groups = np.array([f"d{int(i)}.example" for i in rng.integers(0, n // 3, size=n)])
    return pred, cells, groups


def test_contributions_sum_to_c1_residual_and_split_by_segment() -> None:
    pred_tr, cells_tr, _ = _benign(6000, 0, 0.0)
    pred_te, cells_te, groups_te = _benign(4000, 1, 0.03)
    res = c3.contributions(pred_te, cells_te[LEVELS[-1]].to_numpy(), groups_te, pred_tr,
                           cells_tr[LEVELS[-1]].to_numpy(), n_boot=200)
    ref = decompose(pred_te, cells_te, groups_te, pred_tr, cells_tr, n_boot=50)
    assert res["residual"] == pytest.approx(ref["residual_time"], abs=1e-12)
    assert res["cells"]["contribution"].sum() == pytest.approx(res["residual"], abs=1e-12)
    assert res["cells"]["weight"].sum() == pytest.approx(1.0)
    assert res["residual_lo"] < res["residual"] < res["residual_hi"]
    by_stratum = c3.by_dimension(res, "stratum")
    assert by_stratum["contribution"].sum() == pytest.approx(res["residual"], abs=1e-12)
    assert by_stratum["share_of_residual"].sum() == pytest.approx(1.0)
    top = by_stratum.set_index("segment")["contribution"]
    assert top["platform"] > top["popular"] and top["platform"] > top["longtail"]
    plat, tld = c3.by_dimension(res, "platform"), c3.by_dimension(res, "tld")
    assert set(plat["segment"]) == {"github.io", "vercel.app"}
    assert plat["contribution"].sum() + tld["contribution"].sum() == pytest.approx(res["residual"], abs=1e-12)


def test_cells_absent_from_reference_are_dropped() -> None:
    pred_tr, cells_tr, _ = _benign(3000, 2, 0.0)
    pred_te, cells_te, groups_te = _benign(1000, 3, 0.02)
    fine_te = cells_te[LEVELS[-1]].to_numpy().copy()
    fine_te[:50] = "popular|zz"
    res = c3.contributions(pred_te, fine_te, groups_te, pred_tr, cells_tr[LEVELS[-1]].to_numpy(), n_boot=20)
    assert res["test_rows_in_ref_cells"] == pytest.approx(0.95)
    assert "popular|zz" not in set(res["cells"]["cell"])


def test_segment_of_and_rank_bucket() -> None:
    assert c3.segment_of("platform|github.io", "stratum") == "platform"
    assert c3.segment_of("platform|github.io", "platform") == "github.io"
    assert c3.segment_of("platform|github.io", "tld") is None
    assert c3.segment_of("popular|com|home", "tld") == "com" and c3.segment_of("longtail|org", "platform") is None
    with pytest.raises(ValueError):
        c3.segment_of("popular|com", "month")
    ranks = {"a.com": 1, "b.com": 1000, "c.com": 1001, "d.com": 100_000, "e.com": 999_999}
    got = c3.rank_bucket(np.array(["a.com", "b.com", "c.com", "d.com", "e.com", "f.com"]), ranks)
    assert list(got) == ["le1k", "le1k", "le10k", "le100k", "le1m", "unlisted"]
