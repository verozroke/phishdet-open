from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.paper2_rev_labels import cross_check
from src.data.config import load_config
from src.data.external_sets import EXTERNAL_COLUMNS, external_phishing, phishtank_frame, submitted_after
from src.data.manual_review import sample_review_e4, summarize_all
from src.data.phishtank_table import COLUMNS, union_frames

CFG = load_config(Path("configs/corpus_v2.yaml"))


def _pt() -> pd.DataFrame:
    t = pd.Timestamp("2026-09-15T00:00:00Z")
    urls = ["http://Evil.example/login", "http://evil.example/login#frag", "https://a.pages.dev/x",
            "https://known.example/p", "https://new-one.example/a", "notaurl"]
    urls += [f"https://many.example/{i}" for i in range(60)]
    return pd.DataFrame({"url_raw": urls, "phish_id": [str(i) for i in range(len(urls))],
                         "submission_time": [t] * len(urls), "verification_time": [t] * len(urls), "target": "Other"})


def _corpus() -> pd.DataFrame:
    return pd.DataFrame({
        "url_canonical": ["https://known.example/p", "https://shop.example/", "https://b.pages.dev/", "http://evil.example/login"],
        "label": [0, 0, 1, 1], "month": ["2026-09"] * 4,
        "etld1_private": ["known.example", "shop.example", "b.pages.dev", "evil.example"],
        "is_platform_hosted": [False, False, True, False],
        "benign_stratum": ["popular", "longtail", None, None]})


def test_phishtank_frame_canonicalizes_and_dedups() -> None:
    pt = phishtank_frame(_pt(), CFG)
    assert pt["url_canonical"].is_unique and "notaurl" not in set(pt["url_raw"])
    assert (pt["url_canonical"] == "http://evil.example/login").sum() == 1
    assert set(pt["month"]) == {"2026-09"}
    row = pt[pt["url_canonical"] == "https://a.pages.dev/x"].iloc[0]
    assert row["is_platform_hosted"] and row["etld1_private"] == "a.pages.dev"


def test_external_phishing_filters_history_corpus_domains_and_caps() -> None:
    pt = phishtank_frame(_pt(), CFG)
    ext, counts = external_phishing(pt, _corpus(), {"https://new-one.example/a"}, seed=1)
    assert tuple(ext.columns) == EXTERNAL_COLUMNS and set(ext["label"]) == {1}
    kept = set(ext["etld1_private"])
    assert kept == {"a.pages.dev", "many.example"}
    assert (ext["etld1_private"] == "many.example").sum() == 50 and counts["after_cap"] == 51
    again, _ = external_phishing(pt, _corpus(), {"https://new-one.example/a"}, seed=1)
    assert ext.equals(again)


def test_cross_check_counts_urls_and_domains() -> None:
    summary, by = cross_check(_corpus(), phishtank_frame(_pt(), CFG))
    assert summary["phishing_url_match"] == 1 and summary["phishing_url_match_share"] == 0.5
    assert summary["benign_url_match"] == 1 and summary["benign_domain_match"] == 1
    assert summary["benign_domain_match_share"] == 0.5
    pop = by[(by["class"] == "benign") & (by["group"] == "popular")].iloc[0]
    assert pop["url_match"] == 1 and pop["n"] == 1


def _big_corpus() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    months = [f"2026-{m:02d}" for m in range(1, 7)]
    rows = []
    for i in range(6000):
        label = int(i % 3 == 0)
        strat = None if label else ["popular", "longtail", "platform"][i % 5 % 3]
        rows.append({"url_canonical": f"https://d{i}.example/{i}", "label": label,
                     "month": months[int(rng.integers(0, 6))] if i % 7 else "2026-06",
                     "benign_stratum": strat, "etld1_private": f"d{i}.example"})
    return pd.DataFrame(rows)


def test_sample_e4_sizes_strata_months_and_exclusion() -> None:
    corpus = _big_corpus()
    excluded = set(corpus["url_canonical"].iloc[:300])
    s = sample_review_e4(corpus, excluded)
    assert s["sample"].value_counts().to_dict() == {"phishing_e4": 150, "benign_popular": 75, "benign_longtail": 75}
    assert not set(s["url_canonical"]) & excluded and s["url_canonical"].is_unique
    assert set(s.loc[s["sample"] == "benign_popular", "benign_stratum"]) == {"popular"}
    assert list(s.columns) == ["review_id", "sample", "label", "month", "benign_stratum", "etld1_private",
                               "url_defanged", "url_canonical", "verdict", "evidence", "comment"]
    ph = corpus[(corpus["label"] == 1) & ~corpus["url_canonical"].isin(excluded)]
    expect = ph["month"].value_counts(normalize=True) * 150
    got = s[s["sample"] == "phishing_e4"]["month"].value_counts()
    assert (got - expect.reindex(got.index)).abs().max() < 1.0
    assert s.equals(sample_review_e4(corpus, excluded))
    assert s["review_id"].str[:2].value_counts().to_dict() == {"pe": 150, "bp": 75, "bl": 75}


def test_summarize_all_weights_benign_strata() -> None:
    def part(sample: str, n: int, wrong: int) -> pd.DataFrame:
        return pd.DataFrame({"sample": sample, "verdict": ["wrong"] * wrong + ["ok"] * (n - wrong)})

    rev = pd.concat([part("phishing", 200, 2), part("phishing_e4", 150, 1), part("benign_platform", 200, 0),
                     part("benign_popular", 75, 0), part("benign_longtail", 75, 3)], ignore_index=True)
    out = summarize_all(rev, {"popular": 0.535, "longtail": 0.315, "platform": 0.15}).set_index("sample")
    assert out.loc["phishing_all", "wrong"] == 3 and out.loc["phishing_all", "n"] == 350
    assert out.loc["benign_weighted", "noise_rate"] == pytest.approx(0.315 * 3 / 75)
    assert out.loc["benign_weighted", "ci95_low"] <= out.loc["benign_weighted", "noise_rate"] <= \
        out.loc["benign_weighted", "ci95_high"]


def _dump(urls: list[str], times: list[str], ids: list[str]) -> pd.DataFrame:
    t = pd.to_datetime(times, utc=True).astype("datetime64[ms, UTC]")
    return pd.DataFrame({"url_raw": urls, "phish_id": ids, "submission_time": t, "verification_time": t,
                         "target": "Other"}, columns=list(COLUMNS))


def test_union_frames_keeps_record_of_earliest_dump_and_is_sorted() -> None:
    early = _dump(["https://b.example/", "https://a.example/"], ["2026-09-29", "2026-09-30"], ["1", "2"])
    late = _dump(["https://a.example/", "https://c.example/"], ["2026-11-01", "2026-11-02"], ["9", "3"])
    u = union_frames([early, late])
    assert u["url_raw"].tolist() == ["https://a.example/", "https://b.example/", "https://c.example/"]
    assert u.loc[u["url_raw"] == "https://a.example/", "phish_id"].item() == "2"
    assert list(u.columns) == list(COLUMNS)
    pd.testing.assert_frame_equal(union_frames([early, late, late]), u)
    with pytest.raises(ValueError):
        union_frames([])


def test_submitted_after_boundary_is_end_of_day_utc_and_drops_missing_times() -> None:
    pt = pd.DataFrame({"url_canonical": ["u1", "u2", "u3", "u4"],
                       "submission_time": pd.to_datetime(["2026-09-30T23:59:59Z", "2026-10-01T00:00:00Z",
                                                          "2026-12-07T09:00:00Z", None], utc=True)})
    assert submitted_after(pt, "2026-09-30")["url_canonical"].tolist() == ["u2", "u3"]
    assert submitted_after(pt, "2026-12-07").empty


def test_build_external_with_phishtank_after_filters_before_domain_rules(tmp_path: Path) -> None:
    pt = phishtank_frame(_pt(), CFG)
    late = pt.assign(submission_time=pd.Timestamp("2026-10-05T00:00:00Z"))
    both = pd.concat([pt.iloc[:3], late.iloc[3:]], ignore_index=True)
    kept = submitted_after(both, "2026-09-30")
    assert len(kept) == len(pt) - 3
    out, counts = external_phishing(kept, _corpus(), set(), seed=CFG.seed)
    assert counts["phishtank_canonical"] == len(kept) and set(out["url_canonical"]) <= set(kept["url_canonical"])

