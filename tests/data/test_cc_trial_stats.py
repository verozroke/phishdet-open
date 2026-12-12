from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from src.data.cc_trial_stats import main, platform_table, stratum_table, tenant_label
from src.data.config import load_config


def _cfg(tmp_path: Path):  # type: ignore[no-untyped-def]
    tranco = tmp_path / "tranco.csv"
    tranco.write_text("1,google.com\n2,example.com\n150000,rare.org\n3,pages.dev\n4,github.io\n")
    base = load_config(Path("configs/corpus_v2.yaml"))
    return replace(base, tranco_path=tranco, benign_cc=replace(base.benign_cc, out_dir=tmp_path / "cc"))


def test_strata_and_homepages(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    urls = ["https://www.google.com/", "https://google.com/maps/x", "https://example.com/a?b=1",
            "https://rare.org/", "https://foo.pages.dev/", "https://bar.github.io/p", "https://nolist.net/x"]
    out = cfg.benign_cc.out_dir / "CC-MAIN-2025-43"
    out.mkdir(parents=True)
    pd.DataFrame({"url": urls, "fetch_time": pd.Timestamp("2025-10-20", tz="UTC")}).to_parquet(out / "p1.parquet")
    df, tab = stratum_table(cfg)
    assert tab.loc["popular", "total"] == 3 and tab.loc["popular", "homepage"] == 1
    assert tab.loc["longtail", "homepage"] == 1
    assert tab.loc["platform", "total"] == 2
    assert tab.loc["not_in_tranco", "total"] == 1
    assert abs(tab["share"].sum() - 1.0) < 0.01
    assert set(df["sample"]) == {"general"}


def test_main_prints_summary(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    cfg = _cfg(tmp_path)
    out = cfg.benign_cc.out_dir / "CC-MAIN-2025-47"
    out.mkdir(parents=True)
    pd.DataFrame({"url": ["https://a.com/", "https://t.pages.dev/"], "sample": ["general", "platform:pages.dev"],
                  "fetch_time": pd.Timestamp("2025-11-15", tz="UTC")}).to_parquet(out / "g_0000_000.parquet")
    (cfg.benign_cc.out_dir / "_meta.json").write_text(
        '{"selected": {"CC-MAIN-2025-47": ["g_0000_000.parquet"]}, "crawl_summary": {"CC-MAIN-2025-47": '
        '{"month": "2025-11", "general_row_groups": 1, "row_groups_total": 9, "general_supply": {"home": 1}, '
        '"target": {"home": 5, "deep": 1, "popular": 1, "platform": {"pages.dev": 1}}, "general_enough": false, '
        '"platform_supply": {"pages.dev": 1}, "seconds": 3}}}')
    monkeypatch.setattr("src.data.cc_trial_stats.load_config", lambda _: cfg)
    assert main([]) == 0
    text = capsys.readouterr().out
    assert "цели месяца" in text and "enough=False" in text and "разнообразие" in text


def test_main_without_files(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cfg = _cfg(tmp_path)
    monkeypatch.setattr("src.data.cc_trial_stats.load_config", lambda _: cfg)
    assert main([]) == 1


def test_tenant_label() -> None:
    assert tenant_label("foo.pages.dev", "pages.dev") == "foo"
    assert tenant_label("Shop.Foo.pages.dev", "pages.dev") == "foo"
    assert tenant_label("pages.dev", "pages.dev") is None
    assert tenant_label("foo.notpages.dev", "pages.dev") is None


def test_platform_table_flags_slice_and_deficit() -> None:
    cands = pd.DataFrame({
        "sample": ["platform:blogspot.com"] * 4 + ["platform:github.io"] * 2 + ["general"],
        "url_host_name": ["aa.blogspot.com", "ab.blogspot.com", "ac.blogspot.com", "ba.blogspot.com",
                          "x.github.io", "y.github.io", "a.com"],
    })
    summ = {
        "C1": {"target": {"platform": {"blogspot.com": 3, "github.io": 2, "pages.dev": 5}},
               "platform_row_groups": {"blogspot.com": {"available": 12, "read": 8, "rows_per_rg": 1},
                                       "github.io": {"available": 1, "read": 1, "rows_per_rg": 2},
                                       "pages.dev": {"available": 1, "read": 1, "rows_per_rg": 5}}},
        "C2": {"target": {"platform": {"blogspot.com": 1}},
               "platform_row_groups": {"blogspot.com": {"available": 12, "read": 8, "rows_per_rg": 1}}},
    }
    tab = platform_table(cands, summ)
    assert tab.loc["blogspot.com", "target"] == 4 and tab.loc["blogspot.com", "candidates"] == 4
    assert tab.loc["blogspot.com", "first_chars"] == 2 and tab.loc["blogspot.com", "tenant_range"] == "aa..ba"
    assert (tab.loc["blogspot.com", "rg_read"], tab.loc["blogspot.com", "rg_available"]) == (16, 24)
    assert tab.loc["pages.dev", "candidates"] == 0 and bool(tab.loc["pages.dev", "deficit"])
    assert not bool(tab.loc["github.io", "deficit"])
    assert abs(tab["share_pool"].sum() - 1.0) < 0.01 and tab.loc["pages.dev", "share_target"] == round(5 / 11, 3)
    assert platform_table(cands[cands["sample"] == "general"], {}).empty


def test_platform_table_home_share_vs_quota() -> None:
    cands = pd.DataFrame({"sample": ["platform:github.io"] * 4,
                          "url_host_name": ["a.github.io", "b.github.io", "c.github.io", "d.github.io"],
                          "url": ["https://a.github.io/", "https://b.github.io/", "https://c.github.io/x",
                                  "https://d.github.io/y"]})
    summ = {"C1": {"target": {"platform": {"github.io": 4}},
                   "platform_row_groups": {"github.io": {"available": 1, "read": 1, "need_home": 3, "need_deep": 1}}}}
    tab = platform_table(cands, summ)
    assert tab.loc["github.io", "home_share"] == 0.5 and tab.loc["github.io", "home_target"] == 0.75
