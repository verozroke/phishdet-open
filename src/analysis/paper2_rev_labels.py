from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.config import load_config as load_corpus_config
from src.data.external_sets import phishtank_frame, read_table
from src.experiments import paper2

logger = logging.getLogger(__name__)


def cross_check(corpus: pd.DataFrame, pt: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    urls, doms = set(pt["url_canonical"]), set(pt["etld1_private"])
    df = corpus.assign(url_match=corpus["url_canonical"].isin(urls), domain_match=corpus["etld1_private"].isin(doms))
    ph, be = df[df["label"] == 1], df[df["label"] == 0]
    be_dom = be.drop_duplicates("etld1_private")
    summary = {
        "phishtank_urls": int(len(urls)), "phishtank_domains": int(len(doms)),
        "phishing_urls": int(len(ph)), "phishing_url_match": int(ph["url_match"].sum()),
        "phishing_url_match_share": float(ph["url_match"].mean()),
        "phishing_domain_match": int(ph["domain_match"].sum()),
        "phishing_domain_match_share": float(ph["domain_match"].mean()),
        "phishing_domain_match_share_nonplatform": float(ph.loc[~ph["is_platform_hosted"], "domain_match"].mean()),
        "benign_urls": int(len(be)), "benign_url_match": int(be["url_match"].sum()),
        "benign_url_match_share": float(be["url_match"].mean()),
        "benign_domains": int(len(be_dom)), "benign_domain_match": int(be_dom["domain_match"].sum()),
        "benign_domain_match_share": float(be_dom["domain_match"].mean()),
        "benign_urls_on_matched_domains": int(be["domain_match"].sum()),
    }
    rows = []
    groups = [("phishing", "month", ph), ("benign", "benign_stratum", be), ("benign", "month", be)]
    for cls, col, part in groups:
        for key, g in part.groupby(col, sort=True):
            rows.append({"class": cls, "by": col, "group": key, "n": int(len(g)),
                         "url_match": int(g["url_match"].sum()), "url_match_share": float(g["url_match"].mean()),
                         "domain_match": int(g["domain_match"].sum()),
                         "domain_match_share": float(g["domain_match"].mean())})
    return summary, pd.DataFrame(rows)


def run(cfg: dict[str, Any], phishtank: Path, out: Path) -> dict[str, Any]:
    corpus = paper2.load_corpus(Path(cfg["corpus"]))
    ccfg = load_corpus_config(cfg["sensitivity"]["corpus_config"])
    pt = phishtank_frame(read_table(phishtank), ccfg)
    summary, by_group = cross_check(corpus, pt)
    summary.update({"phishtank_file": str(phishtank), "phishtank_sha256": paper2.sha256_file(phishtank),
                    "submission_min": str(pt["submission_time"].min()), "submission_max": str(pt["submission_time"].max()),
                    "corpus_sha256": paper2.sha256_file(Path(cfg["corpus"]))})
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    by_group.to_csv(out / "by_group.csv", index=False)
    matched = corpus[(corpus["label"] == 0) & corpus["etld1_private"].isin(set(pt["etld1_private"]))]
    matched[["url_canonical", "month", "benign_stratum", "etld1_private"]].to_csv(out / "benign_on_phishtank_domains.csv",
                                                                                  index=False)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=None)
    ap.add_argument("--config", type=Path, default=Path("configs/paper2.yaml"))
    ap.add_argument("--phishtank", type=Path, default=Path("data/external/phishtank/phishtank_2026-10-02.parquet"))
    ap.add_argument("--out", type=Path, default=Path("results/paper2_revision/labels"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(run(paper2.load_config(args.config), args.phishtank, args.out), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
