from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data import corpus_report, manual_review
from src.data.manual_review import defang, sample_review, summarize, wilson


def _corpus(n_ph: int = 250, n_pl: int = 230) -> pd.DataFrame:
    rows = [{"url_canonical": f"https://ph{i}.example.com/login", "label": 1, "month": "2026-01",
             "benign_stratum": None, "etld1_private": f"ph{i}.example.com"} for i in range(n_ph)]
    rows += [{"url_canonical": f"https://site{i}.pages.dev/", "label": 0, "month": "2026-02",
              "benign_stratum": "platform", "etld1_private": f"site{i}.pages.dev"} for i in range(n_pl)]
    rows += [{"url_canonical": f"https://www.news{i}.com/a", "label": 0, "month": "2026-02",
              "benign_stratum": "popular", "etld1_private": f"news{i}.com"} for i in range(300)]
    return pd.DataFrame(rows)


def test_defang() -> None:
    assert defang("https://a.b.com/x.php?q=1.2") == "hxxps://a[.]b[.]com/x.php?q=1.2"
    assert defang("http://a.io") == "hxxp://a[.]io"


def test_sample_deterministic_and_disjoint() -> None:
    a, b = sample_review(_corpus()), sample_review(_corpus().sample(frac=1, random_state=3))
    assert len(a) == 400 and a["review_id"].is_unique
    assert set(a["url_canonical"]) == set(b["url_canonical"])
    assert set(a.loc[a["sample"] == "benign_platform", "url_canonical"]).isdisjoint(
        a.loc[a["sample"] == "phishing", "url_canonical"])
    assert (a.loc[a["sample"] == "benign_platform", "benign_stratum"] == "platform").all()


def test_sample_too_small() -> None:
    with pytest.raises(ValueError):
        sample_review(_corpus(n_pl=10))


def test_summarize_and_wilson() -> None:
    df = sample_review(_corpus())
    df["verdict"] = "ok"
    df.loc[df.index[:10], "verdict"] = "wrong"
    df.loc[df.index[10], "verdict"] = "unclear"
    res = summarize(df).set_index("sample")
    assert res.loc["phishing", "wrong"] == 10 and res.loc["phishing", "unclear"] == 1
    assert res.loc["phishing", "noise_rate"] == pytest.approx(10 / 199)
    lo, hi = wilson(10, 199)
    assert lo < 10 / 199 < hi
    df.loc[df.index[0], "verdict"] = ""
    with pytest.raises(ValueError):
        summarize(df)


def test_cli_does_not_overwrite(tmp_path: Path) -> None:
    corpus = tmp_path / "c.parquet"
    _corpus().to_parquet(corpus)
    out = tmp_path / "review.csv"
    assert manual_review.main(["sample", "--corpus", str(corpus), "--out", str(out)]) == 0
    assert manual_review.main(["sample", "--corpus", str(corpus), "--out", str(out)]) == 1


def _manifest(shortfall: int = 0, hp_bn: float = 0.46, alarms: list[str] | None = None) -> dict:
    return {"name": "corpus_v2", "rows": 30, "artifact_alarms": alarms or [], "monthly": [
        {"month": "2026-01", "n_phishing": 10, "n_benign": 20 - shortfall, "shortfall": shortfall, "n_borrowed": 1,
         "homepage_share_phishing": 0.45, "homepage_share_benign": hp_bn, "platform_share_benign": 0.15}]}


def test_report_checks(tmp_path: Path) -> None:
    ok = corpus_report.run_checks(_manifest(), {"alarms": []})
    assert {c.code: c.level for c in ok} == {"C1": "PASS", "C2": "PASS", "C3": "PASS", "C3o": "INFO", "C4": "PASS",
                                             "C5": "PASS"}
    bad = {c.code: c.level for c in corpus_report.run_checks(_manifest(2, 0.60), {"alarms": ["is_homepage"]})}
    assert bad["C1"] == bad["C3"] == bad["C5"] == "FAIL"
    (tmp_path / "manifest.json").write_text(json.dumps(_manifest(alarms=["url_length"])))
    (tmp_path / "artifact_report.json").write_text(json.dumps(
        {"alarm_threshold": 0.75, "alarms": ["url_length"],
         "features": {"url_length": {"auc": 0.8, "separability": 0.8}, "is_https": {"auc": 0.5, "separability": 0.5}}}))
    assert corpus_report.main(["--dir", str(tmp_path)]) == 2
    md = (tmp_path / "corpus_report.md").read_text(encoding="utf-8")
    assert "C5 FAIL" in md and "| url_length | 0.8 | 0.8 | ⚠ |" in md


def test_homepage_check_is_stratified() -> None:
    base = {"month": "2025-10", "homepage_share_phishing": 0.57, "homepage_share_benign": 0.47,
            "homepage_share_phishing_nonplatform": 0.49, "homepage_share_benign_nonplatform": 0.50}
    ok = {c.code: c for c in corpus_report.homepage_checks([{**base, "homepage_share_phishing_platform": 0.68,
                                                               "homepage_share_benign_platform": 0.66}])}
    assert ok["C3"].level == "PASS" and ok["C3o"].level == "INFO" and "2025-10" in ok["C3o"].text
    bad = {c.code: c for c in corpus_report.homepage_checks([{**base, "homepage_share_phishing_platform": 0.68,
                                                                "homepage_share_benign_platform": 0.20}])}
    assert bad["C3"].level == "FAIL" and "2025-10 платф." in bad["C3"].text and "вне платф." not in bad["C3"].text
    legacy = {c.code: c for c in corpus_report.homepage_checks([{"month": "2025-10", "homepage_share_phishing": 0.57,
                                                                   "homepage_share_benign": 0.47}])}
    assert legacy["C3"].level == "FAIL" and "общая доля" in legacy["C3"].text
    m = {**base, "homepage_share_phishing_platform": 0.68, "homepage_share_benign_platform": 0.2,
         "n_phishing": 1, "n_benign": 2, "shortfall": 0, "n_borrowed": 0}
    md = corpus_report.render({"monthly": [m]}, {}, list(bad.values()))
    assert "Главные страницы по стратам" in md and "| 2025-10 | 0.68 | 0.2 | 0.49 | 0.5 |" in md


def _plat(ph: float, bn: float, cov: float = 1.2, n_bn: int = 500, mm: float | None = 0.01) -> dict:
    return {"n_phishing": 400, "n_benign": n_bn, "homepage_share_phishing": ph, "homepage_share_benign": bn,
            "coverage": cov, "max_monthly_diff": mm}


def test_homepage_check_per_platform() -> None:
    m = {"month": "2025-10", "homepage_share_phishing": 0.57, "homepage_share_benign": 0.47,
         "homepage_share_phishing_nonplatform": 0.49, "homepage_share_benign_nonplatform": 0.50,
         "homepage_share_phishing_platform": 0.68, "homepage_share_benign_platform": 0.55}
    ok = {c.code: c for c in corpus_report.homepage_checks(
        [m], {"github.io": _plat(0.014, 0.014), "pages.dev": _plat(0.74, None, cov=0.0, n_bn=0, mm=None),
              "zeabur.app": _plat(0.98, 0.70, cov=0.36, n_bn=38)})}
    assert ok["C3"].level == "PASS"
    assert ok["C3s"].level == "INFO" and "2025-10 платф." in ok["C3s"].text
    assert "pages.dev" in ok["C3p"].text and "zeabur.app" in ok["C3p"].text and "github.io" not in ok["C3p"].text
    bad = {c.code: c for c in corpus_report.homepage_checks([m], {"github.io": _plat(0.014, 0.59)})}
    assert bad["C3"].level == "FAIL" and "github.io за окно" in bad["C3"].text
    monthly = {c.code: c for c in corpus_report.homepage_checks([m], {"vercel.app": _plat(0.77, 0.78, mm=0.09)})}
    assert monthly["C3"].level == "FAIL" and "vercel.app по месяцам" in monthly["C3"].text
    off_non = {c.code: c for c in corpus_report.homepage_checks(
        [{**m, "homepage_share_benign_nonplatform": 0.30}], {"github.io": _plat(0.014, 0.014)})}
    assert off_non["C3"].level == "FAIL" and "вне платф." in off_non["C3"].text


def test_report_renders_platform_tables() -> None:
    man = {"monthly": [], "platform_homepage": {"github.io": _plat(0.014, 0.0143)}}
    art = {"homepage_within_platform": {"github.io": {"n": 900, "auc": 0.49, "separability": 0.51}}}
    md = corpus_report.render(man, art, [])
    assert "| github.io | 400 | 500 | 1.2 | 0.014 | 0.0143 | 0.01 |" in md
    assert "| github.io | 900 | 0.49 | 0.51 |" in md
