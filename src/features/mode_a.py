from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from functools import lru_cache
from importlib import resources
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import tldextract

LEGACY_FEATURES: tuple[str, ...] = (
    "url_length", "host_length", "path_length", "num_dots", "num_hyphens",
    "num_underscores", "num_slashes", "num_digits", "num_subdomains", "has_ip",
    "has_at_symbol", "has_double_slash_redirect", "suspicious_keyword_count",
    "uses_shortener", "https_in_domain", "host_entropy", "path_entropy",
    "query_length", "num_query_params", "has_punycode", "has_port", "path_depth",
    "percent_encoding_count",
)

_LEGACY_TLD = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
_IPV4_RE = re.compile(r"^\d+\.\d+\.\d+\.\d+$")


def _read_list(name: str) -> tuple[str, ...]:
    text = resources.files("src.features.resources").joinpath(name).read_text(encoding="utf-8")
    return tuple(ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#"))


@lru_cache(maxsize=1)
def legacy_keywords() -> tuple[str, ...]:
    return _read_list("legacy_suspicious_keywords.txt")


@lru_cache(maxsize=1)
def legacy_shorteners() -> tuple[str, ...]:
    return _read_list("legacy_shorteners.txt")


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def legacy_features(url: str) -> dict[str, float]:
    parsed = urlparse(url)
    host = parsed.netloc or ""
    path = parsed.path or ""
    subdomain = _LEGACY_TLD(url).subdomain or ""
    url_lower = url.lower()
    host_lower = host.lower()
    return {
        "url_length": len(url),
        "host_length": len(host),
        "path_length": len(path),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_slashes": url.count("/"),
        "num_digits": sum(c.isdigit() for c in url),
        "num_subdomains": subdomain.count(".") + 1 if subdomain else 0,
        "has_ip": int(bool(_IPV4_RE.match(host_lower.split(":")[0]))),
        "has_at_symbol": int("@" in url),
        "has_double_slash_redirect": int("//" in url[8:]),
        "suspicious_keyword_count": sum(kw in url_lower for kw in legacy_keywords()),
        "uses_shortener": int(any(s in host_lower for s in legacy_shorteners())),
        "https_in_domain": int("https" in host_lower),
        "host_entropy": shannon_entropy(host_lower),
        "path_entropy": shannon_entropy(path),
        "query_length": len(parsed.query or ""),
        "num_query_params": (parsed.query.count("&") + 1) if parsed.query else 0,
        "has_punycode": int("xn--" in host_lower),
        "has_port": int(":" in host_lower),
        "path_depth": path.count("/"),
        "percent_encoding_count": url.count("%"),
    }


SUSPICIOUS_TOKENS: frozenset[str] = frozenset(
    {
        "login", "logon", "signin", "sign", "verify", "verification", "validate", "account",
        "accounts", "update", "secure", "security", "confirm", "password", "passwd", "auth",
        "authenticate", "session", "billing", "invoice", "payment", "pay", "wallet", "recover",
        "recovery", "unlock", "suspend", "suspended", "locked", "restore", "webscr", "cmd",
        "credential", "credentials", "support", "helpdesk", "claim", "refund", "bonus", "gift",
        "airdrop", "seed", "kyc", "otp", "2fa", "mfa", "sso", "banking", "ebanking", "online",
    }
)
BRAND_TOKENS: frozenset[str] = frozenset(
    {
        "paypal", "apple", "icloud", "microsoft", "office", "office365", "outlook", "hotmail",
        "live", "onedrive", "sharepoint", "google", "gmail", "facebook", "meta", "instagram",
        "whatsapp", "amazon", "netflix", "dhl", "fedex", "usps", "ups", "chase", "wellsfargo",
        "citi", "hsbc", "santander", "coinbase", "binance", "metamask", "trustwallet", "adobe",
        "dropbox", "docusign", "linkedin", "yahoo", "aol", "att", "verizon", "roblox", "steam",
        "telegram", "twitter", "discord", "ledger", "kaspi", "halyk",
    }
)
_TOKEN_SPLIT = re.compile(r"[^0-9a-z]+")

EXTENDED_FEATURES: tuple[str, ...] = (
    "url_length", "host_length", "path_length", "query_length", "n_query_params",
    "n_dots_host", "n_hyphens_host", "n_hyphens_registered", "n_digits_host",
    "digit_letter_ratio_host", "n_subdomain_levels", "path_depth", "n_pct_encoded",
    "has_ip", "has_port", "has_punycode", "has_at_symbol", "has_double_slash_path",
    "host_entropy", "path_entropy", "url_entropy",
    "host_token_max_len", "path_token_max_len", "path_token_mean_len",
    "n_suspicious_tokens", "brand_in_subdomain", "brand_in_path", "brand_in_registered",
    "is_homepage", "tld_length", "is_platform_hosted",
)


def _tokens(s: str) -> list[str]:
    return [t for t in _TOKEN_SPLIT.split(s.lower()) if t]


def extended_features(url: str, *, etld1_icann: str, is_platform_hosted: bool) -> dict[str, float]:
    p = urlparse(url)
    host = (p.hostname or "").lower()
    path = p.path or ""
    query = p.query or ""
    registered_label = etld1_icann.split(".", 1)[0] if etld1_icann else ""
    sub = host[: -len(etld1_icann)].rstrip(".") if etld1_icann and host.endswith(etld1_icann) else ""
    letters = sum(c.isalpha() for c in host)
    digits = sum(c.isdigit() for c in host)
    host_tokens = _tokens(host)
    path_tokens = _tokens(path + " " + query)
    sub_tokens = set(_tokens(sub))
    path_set = set(path_tokens)
    all_tokens = host_tokens + path_tokens
    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    return {
        "url_length": len(url),
        "host_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "n_query_params": query.count("&") + 1 if query else 0,
        "n_dots_host": host.count("."),
        "n_hyphens_host": host.count("-"),
        "n_hyphens_registered": registered_label.count("-"),
        "n_digits_host": digits,
        "digit_letter_ratio_host": digits / letters if letters else float(digits > 0),
        "n_subdomain_levels": sub.count(".") + 1 if sub else 0,
        "path_depth": path.count("/"),
        "n_pct_encoded": url.count("%"),
        "has_ip": int(bool(_IPV4_RE.match(host)) or host.startswith("[")),
        "has_port": int(p.port is not None),
        "has_punycode": int("xn--" in host),
        "has_at_symbol": int("@" in p.netloc),
        "has_double_slash_path": int("//" in path),
        "host_entropy": shannon_entropy(host),
        "path_entropy": shannon_entropy(path),
        "url_entropy": shannon_entropy(url),
        "host_token_max_len": max((len(t) for t in host_tokens), default=0),
        "path_token_max_len": max((len(t) for t in path_tokens), default=0),
        "path_token_mean_len": float(np.mean([len(t) for t in path_tokens])) if path_tokens else 0.0,
        "n_suspicious_tokens": sum(t in SUSPICIOUS_TOKENS for t in all_tokens),
        "brand_in_subdomain": int(bool(sub_tokens & BRAND_TOKENS)),
        "brand_in_path": int(bool(path_set & BRAND_TOKENS)),
        "brand_in_registered": int(registered_label in BRAND_TOKENS),
        "is_homepage": int(path in ("", "/") and not query),
        "tld_length": len(tld),
        "is_platform_hosted": int(is_platform_hosted),
    }


def legacy_matrix(urls: Iterable[str]) -> pd.DataFrame:
    return pd.DataFrame([legacy_features(u) for u in urls], columns=list(LEGACY_FEATURES)).astype("float64")


def extended_matrix(urls: Sequence[str], etld1_icann: Sequence[str],
                    is_platform_hosted: Sequence[bool]) -> pd.DataFrame:
    rows = [
        extended_features(u, etld1_icann=d, is_platform_hosted=bool(p))
        for u, d, p in zip(urls, etld1_icann, is_platform_hosted, strict=True)
    ]
    return pd.DataFrame(rows, columns=list(EXTENDED_FEATURES)).astype("float64")
