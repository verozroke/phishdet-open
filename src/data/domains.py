from __future__ import annotations

import ipaddress
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

import tldextract

_ICANN = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=False, cache_dir=None)
_PRIVATE = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True, cache_dir=None)

PSL_SNAPSHOT_ID = f"tldextract-{tldextract.__version__}-bundled"


@dataclass(frozen=True, slots=True)
class DomainInfo:

    etld1_icann: str
    etld1_private: str
    private_suffix: str | None
    is_ip: bool
    is_platform_hosted: bool


def _as_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return None


def is_non_public_host(host: str) -> bool:
    if host in {"localhost"} or host.endswith(".localhost"):
        return True
    ip = _as_ip(host)
    return ip is not None and (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved)


@lru_cache(maxsize=1_000_000)
def domain_info(host: str, extra_platform_domains: frozenset[str] = frozenset()) -> DomainInfo:
    if _as_ip(host) is not None:
        return DomainInfo(host, host, None, True, False)
    icann = _ICANN(host)
    priv = _PRIVATE(host)
    etld1_icann = icann.top_domain_under_public_suffix or host
    etld1_private = priv.top_domain_under_public_suffix or host
    private_suffix = priv.suffix if priv.is_private else None
    in_extra = etld1_icann in extra_platform_domains and host != etld1_icann and host != f"www.{etld1_icann}"
    if in_extra:
        label = host[: -len(etld1_icann) - 1].rsplit(".", 1)[-1]
        etld1_private = f"{label}.{etld1_icann}"
    is_platform = (private_suffix is not None and etld1_private != etld1_icann) or in_extra
    return DomainInfo(etld1_icann, etld1_private, private_suffix, False, is_platform)


def platform_key(info: DomainInfo) -> str | None:
    if not info.is_platform_hosted:
        return None
    return info.private_suffix or info.etld1_icann


def as_frozenset(domains: Iterable[str]) -> frozenset[str]:
    return frozenset(d.strip().lower() for d in domains if d and d.strip())
