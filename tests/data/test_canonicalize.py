from __future__ import annotations

import pytest

from src.data.canonicalize import CanonicalizationError, RejectReason, canonicalize


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("HTTP://Ex.COM", "http://ex.com/"),
        ("http://ex.com:80/a", "http://ex.com/a"),
        ("https://ex.com:443/a", "https://ex.com/a"),
        ("https://ex.com:8443/a", "https://ex.com:8443/a"),
        ("http://ex.com/PayPal/SignIn?Token=AbC", "http://ex.com/PayPal/SignIn?Token=AbC"),
        ("http://ex.com/a#frag", "http://ex.com/a"),
        ("http://ex.com/?b=2&a=1", "http://ex.com/?b=2&a=1"),
        ("http://ex.com/%7euser/%2f", "http://ex.com/~user/%2F"),
        ("http://ex.com/a b", "http://ex.com/a%20b"),
        ("https://пример.рф/путь", "https://xn--e1afmkfd.xn--p1ai/%D0%BF%D1%83%D1%82%D1%8C"),
        ("http://ex.com./", "http://ex.com/"),
        ("  http://ex.com/x  ", "http://ex.com/x"),
        ("http://1.2.3.4/login", "http://1.2.3.4/login"),
        ("http://[2001:db8::1]:8080/", "http://[2001:db8::1]:8080/"),
    ],
)
def test_canonical_form(raw: str, expected: str) -> None:
    assert canonicalize(raw).url == expected


def test_userinfo_is_preserved() -> None:
    c = canonicalize("http://paypal.com@Evil.Example/login")
    assert c.url == "http://paypal.com@evil.example/login"
    assert c.host == "evil.example"


def test_idempotent() -> None:
    for raw in ["HTTPS://Пример.РФ:443/Путь a?Q=Ы#x", "http://a.com/%7e%41?x=%zz"]:
        once = canonicalize(raw).url
        assert canonicalize(once).url == once


def test_homepage_flag() -> None:
    assert canonicalize("http://a.com").is_homepage
    assert canonicalize("http://a.com/").is_homepage
    assert not canonicalize("http://a.com/?q=1").is_homepage
    assert not canonicalize("http://a.com/index.html").is_homepage


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("", RejectReason.EMPTY),
        ("   ", RejectReason.EMPTY),
        ("ftp://a.com/x", RejectReason.BAD_SCHEME),
        ("a.com/no-scheme", RejectReason.BAD_SCHEME),
        ("http:///path", RejectReason.EMPTY_HOST),
        ("http://a.com:99999/", RejectReason.BAD_PORT),
        ("http://a.com:abc/", RejectReason.BAD_PORT),
    ],
)
def test_rejections(raw: str, reason: RejectReason) -> None:
    with pytest.raises(CanonicalizationError) as exc:
        canonicalize(raw)
    assert exc.value.reason is reason
