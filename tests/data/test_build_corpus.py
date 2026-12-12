from __future__ import annotations

import io
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.data.build_corpus import CORPUS_SCHEMA, build, largest_remainder, month_to_int
from src.data.canonicalize import canonicalize
from src.data.config import BenignCCConfig, BenignConfig, CorpusConfig, PhishingConfig

UTC = timezone.utc
OCT, NOV = "2025-10-15 12:00:00", "2025-11-15 12:00:00"


def make_cfg(**benign_overrides: object) -> CorpusConfig:
    benign = BenignConfig(ratio=2, platform_share=0.25, nonplatform_weights={"popular": 1.0, "longtail": 1.0},
                          popular_top_n=5, max_per_group=50, month_borrow_window=1)
    return CorpusConfig(
        name="corpus_test", seed=7,
        window_start=datetime(2025, 10, 1, tzinfo=UTC), window_end=datetime(2025, 12, 1, tzinfo=UTC),
        feed_observations=Path("unused"), tranco_path=Path("unused"), tranco_list_id="TEST",
        out_dir=Path("unused"), platform_suffixes=("pages.dev",), extra_platform_domains=(),
        phishing=PhishingConfig(source="openphish", tranco_bare_host_top_n=2, max_per_group_per_month=3),
        benign=replace(benign, **benign_overrides),
        benign_cc=BenignCCConfig(tranco_top_n=1000),
    )


TRANCO = {"google.com": 1, **{f"p{j}.com": j + 2 for j in range(4)}, **{f"l{j}.com": 10 + j for j in range(10)}}


def obs_row(url: str, ts: str, source: str = "openphish") -> dict[str, object]:
    return {"source": source, "url_raw": url, "first_seen_ts": pd.Timestamp(ts, tz="UTC"),
            "last_seen_ts": pd.Timestamp(ts, tz="UTC"), "n_snapshots": 1,
            "first_seen_method": "git_history", "source_ts": pd.NaT, "source_id": None,
            "target": None, "html_status": "skipped_historical"}


def make_obs() -> pd.DataFrame:
    rows = []
    rows += [obs_row(f"http://evil{i}.com/login", OCT) for i in range(6)]
    rows += [obs_row(f"http://bad{i}.com/", OCT) for i in range(2)]
    rows += [obs_row(f"https://t{i}.pages.dev/", OCT) for i in range(2)]
    rows += [obs_row(f"https://t{i}.pages.dev/verify", OCT) for i in range(2, 4)]
    rows += [obs_row("HTTP://EVIL0.COM/login", "2025-10-20 00:00:00")]
    rows += [obs_row("http://localhost/phish", OCT)]
    rows += [obs_row("https://google.com/", OCT)]
    rows += [obs_row(f"http://camp.com/c{i}", OCT) for i in range(5)]
    rows += [obs_row("http://old.com/x", "2025-09-20 00:00:00")]
    rows += [obs_row(f"http://nov{i}.com/a", NOV) for i in range(3)]
    rows += [obs_row("http://pt-only.com/x", OCT, source="phishtank")]
    return pd.DataFrame(rows)


def cand_row(url: str, ts: str) -> dict[str, object]:
    host = canonicalize(url).host
    return {"url": url, "url_host_name": host, "url_host_registered_domain": host.split(".", 1)[-1],
            "fetch_time": pd.Timestamp(ts), "crawl": "CC-TEST", "warc_filename": "w.warc.gz",
            "warc_record_offset": 1, "warc_record_length": 2}


def make_candidates(months: tuple[str, ...] = (OCT, NOV)) -> pd.DataFrame:
    rows = []
    for ts in months:
        tag = ts[:7]
        for j in range(4):
            rows += [cand_row(f"https://www.p{j}.com/", ts) if tag == OCT[:7] else cand_row(f"http://p{j}.com/", ts)]
            rows += [cand_row(f"https://www.p{j}.com/{tag}/a{k}", ts) for k in range(8)]
        for j in range(10):
            rows += [cand_row(f"https://l{j}.com/" if tag == OCT[:7] else f"https://www.l{j}.com/", ts)]
            rows += [cand_row(f"https://l{j}.com/{tag}/b{k}", ts) for k in range(4)]
        for j in range(15):
            rows += [cand_row(f"https://b{j}{tag}.pages.dev/", ts), cand_row(f"https://b{j}{tag}.pages.dev/about", ts)]
    rows += [cand_row("http://evil1.com/login", OCT)]
    rows += [cand_row("https://t0.pages.dev/blog", OCT)]
    rows += [cand_row("https://x.github.io/", OCT)]
    rows += [cand_row("https://notintranco.org/a", OCT)]
    rows += [cand_row("https://www.p0.com/late", "2025-12-05 00:00:00")]
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return build(make_cfg(), obs=make_obs(), candidates=make_candidates(), tranco=TRANCO, version="test")


def frame(res: dict[str, object]) -> pd.DataFrame:
    return res["table"].to_pandas()  # type: ignore[union-attr]


def test_schema(result: dict[str, object]) -> None:
    assert result["table"].schema == CORPUS_SCHEMA  # type: ignore[union-attr]


def test_ratio_per_month(result: dict[str, object]) -> None:
    df = frame(result)
    counts = df.groupby(["month", "label"]).size().unstack()
    assert (counts[0] == 2 * counts[1]).all()
    assert all(r["shortfall"] == 0 for r in result["monthly"])  # type: ignore[union-attr]


def test_phishing_cleaning(result: dict[str, object]) -> None:
    ph = frame(result).query("label == 1")
    assert ph["url_canonical"].is_unique
    assert "http://evil0.com/login" in set(ph["url_canonical"])
    assert ph.loc[ph["url_canonical"] == "http://evil0.com/login", "url_raw"].item() == "http://evil0.com/login"
    for bad in ["http://localhost/phish", "https://google.com/", "http://old.com/x", "http://pt-only.com/x"]:
        assert bad not in set(ph["url_raw"])
    assert (ph["etld1_private"] == "camp.com").sum() == 3
    reasons = result["counts"]  # type: ignore[index]
    assert reasons["phishing/clean/non_public_host"] == 1
    assert reasons["phishing/clean/popular_bare_homepage"] == 1
    assert reasons["phishing/dedup/duplicate_canonical"] == 1
    assert reasons["phishing/cap/max_per_group_per_month"] == 2


def test_no_contamination(result: dict[str, object]) -> None:
    df = frame(result)
    bn = df.query("label == 0")
    all_phish = {canonicalize(u).url for u in make_obs()["url_raw"] if "localhost" not in u}
    assert not set(bn["url_canonical"]) & all_phish
    assert not bn["etld1_private"].eq("t0.pages.dev").any()
    c = result["counts"]  # type: ignore[index]
    assert c["label_conflicts"] == 1
    assert c["benign/contamination/platform_tenant_seen_in_phishing"] == 1
    assert c["benign/stratum/unlisted_platform"] == 1
    assert c["benign/stratum/not_in_tranco"] == 1


def test_strata_and_homepage_matching(result: dict[str, object]) -> None:
    df = frame(result)
    oct_ = df[df["month"] == "2025-10"]
    ph, bn = oct_[oct_.label == 1], oct_[oct_.label == 0]
    n_b = len(bn)
    assert abs((bn["benign_stratum"] == "platform").sum() - 0.25 * n_b) <= 1
    for plat in (True, False):
        p_share = ph.loc[ph.is_platform_hosted == plat, "is_homepage"].mean()
        b_part = bn[(bn["benign_stratum"] == "platform") == plat]
        assert abs(b_part["is_homepage"].mean() - p_share) <= 1.0 / len(b_part) + 1e-9
    assert set(bn["benign_stratum"]) <= {"platform", "popular", "longtail"}
    assert bn["source"].str.startswith("cc:").all()
    assert bn["provenance"].str.match(r"^.+#\d+:\d+$").all()


def test_deterministic_under_shuffle(result: dict[str, object]) -> None:
    obs = make_obs().sample(frac=1.0, random_state=1).reset_index(drop=True)
    cands = make_candidates().sample(frac=1.0, random_state=2).reset_index(drop=True)
    again = build(make_cfg(), obs=obs, candidates=cands, tranco=TRANCO, version="test")
    assert again["table"].equals(result["table"])  # type: ignore[union-attr]

    def to_bytes(t: object) -> bytes:
        buf = io.BytesIO()
        pq.write_table(t, buf, compression="zstd")
        return buf.getvalue()

    assert to_bytes(again["table"]) == to_bytes(result["table"])


def test_seed_changes_benign_sample() -> None:
    a = build(make_cfg(), obs=make_obs(), candidates=make_candidates(), tranco=TRANCO, version="t")
    b = build(replace(make_cfg(), seed=8), obs=make_obs(), candidates=make_candidates(), tranco=TRANCO, version="t")
    sa = set(frame(a).query("label == 0")["url_canonical"])
    sb = set(frame(b).query("label == 0")["url_canonical"])
    assert sa != sb


def test_borrowing_from_adjacent_month() -> None:
    res = build(make_cfg(), obs=make_obs(), candidates=make_candidates(months=(OCT,)), tranco=TRANCO, version="t")
    nov = frame(res).query("month == '2025-11' and label == 0")
    assert len(nov) == 6 and nov["month_borrowed"].all()
    assert (nov["first_seen_ts"].dt.month == 10).all()
    oct_b = frame(res).query("month == '2025-10' and label == 0")
    assert not oct_b["month_borrowed"].any()


def test_shortfall_recorded_without_borrowing() -> None:
    res = build(make_cfg(month_borrow_window=0), obs=make_obs(), candidates=make_candidates(months=(OCT,)),
                tranco=TRANCO, version="t")
    nov = next(r for r in res["monthly"] if r["month"] == "2025-11")  # type: ignore[union-attr]
    assert (nov["n_benign"], nov["shortfall"]) == (0, 6)
    assert res["counts"]["benign_shortfall_total"] == 6  # type: ignore[index]


def test_artifact_report_present(result: dict[str, object]) -> None:
    rep = result["artifacts"]  # type: ignore[index]
    assert rep["features"]["month_index"]["separability"] == pytest.approx(0.5, abs=0.01)
    assert "is_homepage" not in rep["alarms"]


@pytest.mark.parametrize(
    ("total", "weights", "expected"),
    [(10, {"a": 1, "b": 1}, {"a": 5, "b": 5}), (7, {"a": 1, "b": 1}, {"a": 4, "b": 3}),
     (3, {"a": 0.2, "b": 0.8}, {"a": 1, "b": 2}), (0, {"a": 1}, {"a": 0}), (5, {"a": 0, "b": 0}, {"a": 0, "b": 0})],
)
def test_largest_remainder(total: int, weights: dict[str, float], expected: dict[str, int]) -> None:
    out = largest_remainder(total, weights)
    assert out == expected
    if sum(weights.values()) > 0:
        assert sum(out.values()) == total


def test_month_to_int_order() -> None:
    assert month_to_int("2025-12") + 1 == month_to_int("2026-01")


def test_benign_rows_are_unique_even_with_shortfall() -> None:
    for bw in (0, 1):
        res = build(make_cfg(month_borrow_window=bw), obs=make_obs(),
                    candidates=make_candidates(months=(OCT,)), tranco=TRANCO, version="t")
        assert frame(res)["url_canonical"].is_unique
