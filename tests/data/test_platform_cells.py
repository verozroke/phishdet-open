from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.data.artifacts import artifact_report, homepage_within_platforms
from src.data.build_corpus import (
    allocate_platform_cells,
    build,
    feasible_n,
    home_deep_split,
    platform_home_shares,
    platform_homepage_summary,
    platform_mix,
)
from tests.data.test_build_corpus import TRANCO, cand_row, make_cfg, obs_row

OCT = "2025-10-15 12:00:00"


def _phish_frame(rows: list[tuple[str | None, bool, str]]) -> pd.DataFrame:
    return pd.DataFrame({"platform_key": [r[0] for r in rows], "is_homepage": [r[1] for r in rows],
                         "month": [r[2] for r in rows], "is_platform_hosted": [r[0] is not None for r in rows]})


class TestHelpers:
    def test_platform_mix_only_listed(self) -> None:
        ph = _phish_frame([("a.dev", True, "m")] * 3 + [("b.io", False, "m")] + [("other.net", True, "m")] * 4
                          + [(None, True, "m")] * 10)
        assert platform_mix(ph, {"a.dev", "b.io"}) == {"a.dev": 0.75, "b.io": 0.25}
        assert platform_mix(ph[ph["platform_key"].isna()], {"a.dev"}) == {}

    def test_home_shares_shrink_to_window(self) -> None:
        rows = [("a.dev", True, "m1")] * 4 + [("a.dev", True, "m2")] * 6 + [("a.dev", False, "m2")] * 10
        ph = _phish_frame(rows)
        m1 = ph[ph["month"] == "m1"]
        assert platform_home_shares(m1, ph, ["a.dev"], shrinkage=0.0)["a.dev"] == pytest.approx(1.0)
        assert platform_home_shares(m1, ph, ["a.dev"], shrinkage=4.0)["a.dev"] == pytest.approx((4 + 4 * 0.5) / 8)
        assert platform_home_shares(m1.head(0), ph, ["a.dev"], shrinkage=20.0)["a.dev"] == pytest.approx(0.5)

    @pytest.mark.parametrize(("h", "cap_home", "cap_deep", "expected"), [
        (0.5, 10, 10, 20), (0.5, 3, 10, 7),
        (0.0, 0, 7, 7), (1.0, 5, 0, 5), (0.0, 9, 0, 0), (0.7, 0, 100, 0),
    ])
    def test_feasible_n(self, h: float, cap_home: int, cap_deep: int, expected: int) -> None:
        n = feasible_n(h, cap_home, cap_deep)
        assert n == expected
        hh, dd = home_deep_split(n, h)
        assert hh <= cap_home and dd <= cap_deep

    def test_feasible_n_is_maximal(self) -> None:
        rng = np.random.default_rng(42)
        for _ in range(200):
            h, ch, cd = float(rng.uniform()), int(rng.integers(0, 50)), int(rng.integers(0, 50))
            n = feasible_n(h, ch, cd)
            hh, dd = home_deep_split(n + 1, h)
            assert hh > ch or dd > cd


class TestAllocate:
    def test_proportional_when_capacity_suffices(self) -> None:
        cells, rest = allocate_platform_cells(100, {"a": 0.5, "b": 0.5}, {"a": 0.2, "b": 1.0},
                                              {("a", True): 500, ("a", False): 500, ("b", True): 500})
        assert rest == 0
        assert cells == {("a", True): 10, ("a", False): 40, ("b", True): 50, ("b", False): 0}

    def test_missing_platform_redistributed_with_own_home_share(self) -> None:
        w = {"pages": 0.5, "gh": 0.25, "wf": 0.25}
        h = {"pages": 0.7, "gh": 0.0, "wf": 1.0}
        cap = {("gh", False): 1000, ("wf", True): 1000}
        cells, rest = allocate_platform_cells(200, w, h, cap)
        assert rest == 0
        assert cells[("pages", True)] + cells[("pages", False)] == 0
        assert cells[("gh", False)] == 100 and cells[("gh", True)] == 0
        assert cells[("wf", True)] == 100 and cells[("wf", False)] == 0

    def test_saturated_platform_keeps_home_share(self) -> None:
        cells, rest = allocate_platform_cells(100, {"gh": 0.5, "wf": 0.5}, {"gh": 0.0, "wf": 1.0},
                                              {("gh", False): 10, ("gh", True): 999, ("wf", True): 999})
        assert rest == 0
        assert cells[("gh", True)] == 0 and cells[("gh", False)] == 10 and cells[("wf", True)] == 90

    def test_residual_when_everything_exhausted(self) -> None:
        cells, rest = allocate_platform_cells(50, {"a": 1.0}, {"a": 0.5}, {("a", True): 5, ("a", False): 5})
        assert sum(cells.values()) == 10 and rest == 40

    def test_sum_and_determinism(self) -> None:
        rng = np.random.default_rng(42)
        for _ in range(50):
            names = [f"p{i}" for i in range(6)]
            w = dict(zip(names, rng.dirichlet(np.ones(6)), strict=True))
            h = {p: float(rng.uniform()) for p in names}
            cap = {(p, b): int(rng.integers(0, 80)) for p in names for b in (True, False)}
            n = int(rng.integers(0, 300))
            a, ra = allocate_platform_cells(n, w, h, cap)
            b, rb = allocate_platform_cells(n, dict(reversed(list(w.items()))), h, cap)
            assert a == b and ra == rb
            assert sum(a.values()) + ra == n
            assert all(a[k] <= cap[k] for k in a)


def _obs() -> pd.DataFrame:
    rows = [obs_row(f"http://evil{i}.com/login", OCT) for i in range(20)]
    rows += [obs_row(f"http://bad{i}.com/", OCT) for i in range(10)]
    rows += [obs_row(f"https://ph{i}.github.io/repo/login.html", OCT) for i in range(10)]
    rows += [obs_row(f"https://ph{i}.webflow.io/", OCT) for i in range(10)]
    rows += [obs_row(f"https://ph{i}.pages.dev/", OCT) for i in range(10)]
    return pd.DataFrame(rows)


def _cands() -> pd.DataFrame:
    rows = []
    for j in range(4):
        rows += [cand_row(f"https://www.p{j}.com/", OCT)] + [cand_row(f"https://www.p{j}.com/a{k}", OCT) for k in range(20)]
    for j in range(10):
        rows += [cand_row(u, OCT) for u in (f"https://l{j}.com/", f"http://l{j}.com/", f"https://www.l{j}.com/",
                                            f"http://www.l{j}.com/")]
        rows += [cand_row(f"https://l{j}.com/b{k}", OCT) for k in range(10)]
    for j in range(40):
        rows += [cand_row(f"https://bn{j}.github.io/", OCT), cand_row(f"https://bn{j}.github.io/post", OCT)]
        rows += [cand_row(f"https://bw{j}.webflow.io/", OCT), cand_row(f"https://bw{j}.webflow.io/about", OCT)]
    return pd.DataFrame(rows)


def _cfg(per_platform: bool) -> object:
    cfg = make_cfg(platform_share=0.25, max_per_group=100, match_homepage_per_platform=per_platform,
                   platform_home_shrinkage=20.0, nonplatform_weights={"popular": 1.0, "longtail": 2.0})
    return replace(cfg, platform_suffixes=("pages.dev", "github.io", "webflow.io"))


def _benign_platform(res: dict[str, object]) -> pd.DataFrame:
    df = res["table"].to_pandas()  # type: ignore[union-attr]
    bn = df[(df["label"] == 0) & (df["benign_stratum"] == "platform")]
    return bn.assign(platform=bn["host"].str.split(".", n=1).str[1])


def test_build_matches_homepage_share_per_platform() -> None:
    res = build(_cfg(True), obs=_obs(), candidates=_cands(), tranco=TRANCO, version="test")
    bn = _benign_platform(res)
    by = bn.groupby("platform")["is_homepage"].agg(["mean", "size"])
    assert by.loc["github.io", "mean"] == 0.0 and by.loc["webflow.io", "mean"] == 1.0
    assert by.loc["github.io", "size"] == by.loc["webflow.io", "size"]
    m = res["monthly"][0]  # type: ignore[index]
    assert m["shortfall"] == 0 and m["platform_share_benign"] == pytest.approx(0.25, abs=0.02)
    summ = res["platform_homepage"]  # type: ignore[index]
    assert summ["pages.dev"]["n_benign"] == 0 and summ["pages.dev"]["coverage"] == 0.0
    assert summ["github.io"]["homepage_share_benign"] == summ["github.io"]["homepage_share_phishing"] == 0.0
    assert summ["webflow.io"]["coverage"] == pytest.approx(1.5)


def test_stratum_mode_reproduces_artifact() -> None:
    res = build(_cfg(False), obs=_obs(), candidates=_cands(), tranco=TRANCO, version="test")
    bn = _benign_platform(res)
    assert bn.loc[bn["platform"] == "github.io", "is_homepage"].mean() > 0.2


def test_nonplatform_deficit_prefers_nonplatform_rows() -> None:
    cfg = _cfg(True)
    cands = _cands()
    cands = cands[~cands["url"].str.match(r"^https://www\.p\d\.com/$")]
    res = build(cfg, obs=_obs(), candidates=cands, tranco=TRANCO, version="test")
    m = res["monthly"][0]  # type: ignore[index]
    assert m["platform_share_benign"] == pytest.approx(0.25, abs=0.02)
    assert m["homepage_share_benign_nonplatform"] == pytest.approx(m["homepage_share_phishing_nonplatform"], abs=0.03)


def test_summary_monthly_diff_threshold() -> None:
    ph = pd.DataFrame({"platform_key": ["a"] * 200, "is_homepage": [True] * 100 + [False] * 100, "month": ["m"] * 200})
    bn = pd.DataFrame({"platform_key": ["a"] * 200, "is_homepage": [True] * 140 + [False] * 60, "month": ["m"] * 200,
                       "benign_stratum": ["platform"] * 200})
    s = platform_homepage_summary(ph, bn, ["a"])
    assert s["a"]["max_monthly_diff"] == pytest.approx(0.2)
    assert platform_homepage_summary(ph, bn, ["a"], min_rows_month=500)["a"]["max_monthly_diff"] is None


def test_probe_within_platform() -> None:
    n = 300
    df = pd.DataFrame({"label": [1] * n + [0] * n, "is_homepage": [False] * n + [True] * (n // 2) + [False] * (n // 2)})
    keys = pd.Series(["github.io"] * (2 * n))
    out = homepage_within_platforms(df, keys)
    assert out["github.io"]["separability"] == pytest.approx(0.75)
    tiny = pd.DataFrame({"label": [1] * 250 + [0] * 2, "is_homepage": [False] * 250 + [True] * 2})
    assert homepage_within_platforms(tiny, pd.Series(["trycloudflare.com"] * 252)) == {}


def test_artifact_report_alarm_within_platform() -> None:
    n = 400
    df = pd.DataFrame({
        "url_canonical": [f"https://t{i}.github.io/repo/x" for i in range(n)] + [f"https://u{i}.github.io/" for i in range(n)],
        "label": [1] * n + [0] * n, "month": ["2025-10"] * (2 * n), "is_platform_hosted": [True] * (2 * n),
    })
    df["host"] = df["url_canonical"].str.extract(r"^https://([^/]+)")[0]
    df["etld1_icann"] = "github.io"
    df["is_homepage"] = df["url_canonical"].str.endswith(".io/")
    rep = artifact_report(df, platform_keys=pd.Series(["github.io"] * (2 * n)))
    assert "is_homepage@github.io" in rep["alarms"] and "is_homepage" in rep["alarms"]
    assert "homepage_within_platform" not in artifact_report(df)


def test_content_sha256_ignores_code_version() -> None:
    from src.data.build_corpus import content_sha256

    cfg = _cfg(True)
    a = build(cfg, obs=_obs(), candidates=_cands(), tranco=TRANCO, version="aaaa")["table"]
    b = build(cfg, obs=_obs(), candidates=_cands(), tranco=TRANCO, version="bbbb")["table"]
    shuffled = build(cfg, obs=_obs().sample(frac=1.0, random_state=42), tranco=TRANCO, version="cccc",
                     candidates=_cands().sample(frac=1.0, random_state=42))["table"]
    assert content_sha256(a) == content_sha256(b) == content_sha256(shuffled)
    assert content_sha256(a, exclude=()) != content_sha256(b, exclude=())
    other = build(replace(cfg, seed=8), obs=_obs(), candidates=_cands(), tranco=TRANCO, version="aaaa")["table"]
    assert content_sha256(other) != content_sha256(a)


def test_content_sha256_independent_of_chunking(tmp_path) -> None:
    import pyarrow.parquet as pq

    from src.data.build_corpus import content_sha256

    table = build(_cfg(True), obs=_obs(), candidates=_cands(), tranco=TRANCO, version="t")["table"]
    path = tmp_path / "c.parquet"
    pq.write_table(table, path, row_group_size=7)
    back = pq.read_table(path)
    assert back.column(0).num_chunks > 1
    assert content_sha256(back) == content_sha256(table)
