from __future__ import annotations

from pathlib import Path

from src.analysis import paper2_repro as rp
from src.analysis.paper2_ablation import FEATURE_GROUPS
from src.features.mode_a import BRAND_TOKENS, EXTENDED_FEATURES, SUSPICIOUS_TOKENS


def test_every_feature_has_definition_and_group() -> None:
    assert set(rp.FEATURE_DEFS) == set(EXTENDED_FEATURES) and len(EXTENDED_FEATURES) == 31
    assert sorted(f for fs in FEATURE_GROUPS.values() for f in fs) == sorted(EXTENDED_FEATURES)
    assert {t for t, _ in rp.FEATURE_DEFS.values()} <= {"int", "float", "binary"}


def test_features_md_lists_all_features_and_dictionaries() -> None:
    md = rp.features_md()
    assert all(f"`{f}`" in md for f in EXTENDED_FEATURES)
    assert f"Suspicious tokens ({len(SUSPICIOUS_TOKENS)})" in md and f"Brand names ({len(BRAND_TOKENS)})" in md
    assert len(SUSPICIOUS_TOKENS) == 50 and len(BRAND_TOKENS) == 48
    assert "ngram_range=(3, 5)" in md and "max_features=300000" in md


def test_published_dictionaries_match_code() -> None:
    d = Path("docs/reproducibility")
    if not (d / "suspicious_tokens.txt").exists():
        return
    assert set((d / "suspicious_tokens.txt").read_text().split()) == set(SUSPICIOUS_TOKENS)
    assert set((d / "brand_tokens.txt").read_text().split()) == set(BRAND_TOKENS)


def test_sources_md_from_collected_dict() -> None:
    c = {"corpus": {"rows": 10, "file_sha256": "a" * 64, "content_sha256": "b" * 64, "built_at": "t", "code_version": "v",
                    "seed": 1, "window": ["2025-10-01", "2026-10-01"], "manifest_sha256": "c"},
         "inputs_sha256": {"x.parquet": "d" * 64}, "tranco": {"list_id": "N2PGW", "permalink": "u", "sha256_top1m": "e",
                                                              "top_n": 1000000},
         "common_crawl": {"crawls": ["CC-MAIN-2025-43"], "index": "i", "sampler_version": 2, "platform_sampler_version": 3},
         "openphish": {}, "psl_snapshot": "tldextract-5.3.2-bundled", "versions_corpus_build": {"python": "3.14"},
         "versions_experiments": {"sklearn": "1.8.0"},
         "experiments": {"seed": 42, "group_col": "etld1_private", "groups": 5, "fold_fingerprints_gkf": {"r0": "f" * 64},
                         "repeat_seeds": {"r0": 42}, "stacking_inner_splits": 3}}
    md = rp.sources_md(c)
    assert "N2PGW" in md and "CC-MAIN-2025-43" in md and "f" * 64 in md and "tldextract-5.3.2-bundled" in md
