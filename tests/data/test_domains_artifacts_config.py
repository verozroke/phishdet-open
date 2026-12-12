from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.artifacts import artifact_report, roc_auc, separability
from src.data.config import load_config
from src.data.domains import domain_info, is_non_public_host, platform_key

EXTRA = frozenset({"weebly.com"})


class TestDomainInfo:
    def test_psl_private_platform(self) -> None:
        i = domain_info("a.b.pages.dev")
        assert (i.etld1_icann, i.etld1_private, i.private_suffix) == ("pages.dev", "b.pages.dev", "pages.dev")
        assert i.is_platform_hosted and platform_key(i) == "pages.dev"

    def test_regular_domain(self) -> None:
        i = domain_info("www.bbc.co.uk")
        assert i.etld1_icann == i.etld1_private == "bbc.co.uk"
        assert not i.is_platform_hosted and platform_key(i) is None

    def test_legit_subdomain_of_big_site_is_not_platform(self) -> None:
        assert not domain_info("docs.google.com").is_platform_hosted

    def test_extra_icann_platform(self) -> None:
        i = domain_info("shop.foo.weebly.com", EXTRA)
        assert i.etld1_private == "foo.weebly.com" and i.is_platform_hosted
        assert platform_key(i) == "weebly.com"
        assert not domain_info("www.weebly.com", EXTRA).is_platform_hosted
        assert not domain_info("weebly.com", EXTRA).is_platform_hosted

    def test_ip_host(self) -> None:
        i = domain_info("8.8.8.8")
        assert i.is_ip and i.etld1_icann == "8.8.8.8" and not i.is_platform_hosted

    @pytest.mark.parametrize("host", ["localhost", "a.localhost", "127.0.0.1", "10.1.2.3", "192.168.0.1", "[::1]"])
    def test_non_public(self, host: str) -> None:
        assert is_non_public_host(host)

    @pytest.mark.parametrize("host", ["8.8.8.8", "example.com"])
    def test_public(self, host: str) -> None:
        assert not is_non_public_host(host)


class TestAuc:
    def test_perfect_and_inverse(self) -> None:
        y = np.array([0, 0, 1, 1])
        assert roc_auc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
        assert roc_auc(y, [0.9, 0.8, 0.2, 0.1]) == 0.0
        assert separability(0.0) == 1.0

    def test_ties_give_half(self) -> None:
        assert roc_auc([0, 1, 0, 1], [1, 1, 1, 1]) == 0.5

    def test_matches_sklearn_definition(self) -> None:
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 500)
        s = rng.normal(size=500) + y
        pos, neg = s[y == 1], s[y == 0]
        direct = ((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
        assert roc_auc(y, s) == pytest.approx(direct)

    def test_single_class_nan(self) -> None:
        assert np.isnan(roc_auc([1, 1], [0.1, 0.2]))


def test_artifact_report_flags_homepage_artifact() -> None:
    df = pd.DataFrame(
        {
            "url_canonical": ["http://a.com/"] * 50 + ["http://b.com/x/y?q=1"] * 50,
            "host": ["a.com"] * 50 + ["b.com"] * 50,
            "etld1_icann": ["a.com"] * 50 + ["b.com"] * 50,
            "is_homepage": [True] * 50 + [False] * 50,
            "is_platform_hosted": [False] * 100,
            "month": ["2025-10"] * 100,
            "label": [0] * 50 + [1] * 50,
        }
    )
    rep = artifact_report(df)
    assert "is_homepage" in rep["alarms"] and "has_query" in rep["alarms"]
    assert rep["features"]["month_index"]["separability"] == 0.5


def test_repo_configs_load() -> None:
    root = Path(__file__).resolve().parents[2]
    main = load_config(root / "configs/corpus_v2.yaml")
    pre = load_config(root / "configs/corpus_v2_pre.yaml")
    assert main.window_start == pre.window_end
    assert main.benign.ratio == 2 and main.benign.platform_share == 0.15
    assert "pages.dev" in main.platform_icann_domains()
    assert "amazonaws.com" not in main.platform_icann_domains()
    for cfg in (main, pre):
        assert cfg.benign.match_homepage_per_platform and cfg.benign.platform_home_shrinkage == 20


def test_config_validation(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    text = (root / "configs/corpus_v2.yaml").read_text(encoding="utf-8").replace("end: 2026-10-01", "end: 2025-01-01")
    bad = tmp_path / "bad.yaml"
    bad.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="window"):
        load_config(bad)


def test_config_rejects_negative_shrinkage(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    text = (root / "configs/corpus_v2.yaml").read_text(encoding="utf-8").replace(
        "platform_home_shrinkage: 20", "platform_home_shrinkage: -1")
    bad = tmp_path / "bad.yaml"
    bad.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="shrinkage"):
        load_config(bad)
