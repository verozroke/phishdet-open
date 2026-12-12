from __future__ import annotations

import hashlib
from importlib import resources

import pytest

from src.features.mode_a import (
    EXTENDED_FEATURES,
    LEGACY_FEATURES,
    extended_features,
    extended_matrix,
    legacy_features,
    legacy_keywords,
    legacy_matrix,
    legacy_shorteners,
    shannon_entropy,
)


def _sha16(name: str) -> str:
    data = resources.files("src.features.resources").joinpath(name).read_bytes()
    return hashlib.sha256(data).hexdigest()[:16]


class TestLegacy:
    def test_resources_frozen(self) -> None:
        assert len(legacy_keywords()) == 2425 and len(legacy_shorteners()) == 1420
        assert _sha16("legacy_suspicious_keywords.txt") == "a93e69a73e522b2c"
        assert _sha16("legacy_shorteners.txt") == "18476be6aa376f72"

    def test_known_values(self) -> None:
        f = legacy_features("http://login.paypal.com.evil-site.xyz/secure/verify.php")
        assert f["url_length"] == 55
        assert f["host_length"] == len("login.paypal.com.evil-site.xyz")
        assert f["num_dots"] == 5 and f["num_hyphens"] == 1 and f["num_slashes"] == 4
        assert f["num_subdomains"] == 3
        assert f["path_depth"] == 2 and f["has_ip"] == 0
        assert f["suspicious_keyword_count"] > 0

    def test_ip_and_port(self) -> None:
        f = legacy_features("http://192.168.1.10:8080/a")
        assert f["has_ip"] == 1 and f["has_port"] == 1

    def test_known_legacy_defect_is_preserved(self) -> None:
        assert legacy_features("http://github.com/")["uses_shortener"] == 1

    def test_query_dead_after_legacy_cleaning(self) -> None:
        assert legacy_features("http://a.com/x")["query_length"] == 0
        assert legacy_features("http://a.com/x?a=1&b=2")["num_query_params"] == 2

    def test_matrix_columns(self) -> None:
        m = legacy_matrix(["http://a.com/", "http://b.org/x"])
        assert list(m.columns) == list(LEGACY_FEATURES) and m.shape == (2, 23)


def test_entropy() -> None:
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert shannon_entropy("ab") == pytest.approx(1.0)


class TestExtended:
    def feats(self, url: str, etld1: str, platform: bool = False) -> dict[str, float]:
        return extended_features(url, etld1_icann=etld1, is_platform_hosted=platform)

    def test_token_boundaries_not_substrings(self) -> None:
        assert self.feats("https://github.com/org/payload-tools", "github.com")["n_suspicious_tokens"] == 0
        assert self.feats("https://x.com/pay/login?next=verify", "x.com")["n_suspicious_tokens"] == 3

    def test_brand_positions(self) -> None:
        f = self.feats("https://paypal.secure-check.com/apple/id", "secure-check.com")
        assert (f["brand_in_subdomain"], f["brand_in_path"], f["brand_in_registered"]) == (1, 1, 0)
        g = self.feats("https://www.paypal.com/", "paypal.com")
        assert (g["brand_in_subdomain"], g["brand_in_registered"], g["is_homepage"]) == (0, 1, 1)

    def test_structure(self) -> None:
        f = self.feats("https://a.b.my-shop-24.co.uk:8443/x//y?q=1&r=2", "my-shop-24.co.uk")
        assert f["n_subdomain_levels"] == 2 and f["n_hyphens_registered"] == 2
        assert f["has_port"] == 1 and f["has_double_slash_path"] == 1
        assert f["n_query_params"] == 2 and f["tld_length"] == 2
        assert f["digit_letter_ratio_host"] == pytest.approx(2 / sum(c.isalpha() for c in "a.b.my-shop-24.co.uk"))

    def test_userinfo_trick_and_platform(self) -> None:
        f = self.feats("http://paypal.com@evil.pages.dev/", "pages.dev", platform=True)
        assert f["has_at_symbol"] == 1 and f["is_platform_hosted"] == 1

    def test_matrix(self) -> None:
        m = extended_matrix(["https://a.com/", "https://b.pages.dev/x"], ["a.com", "pages.dev"], [False, True])
        assert list(m.columns) == list(EXTENDED_FEATURES) and m.shape == (2, len(EXTENDED_FEATURES))
        assert not m.isna().any().any()
