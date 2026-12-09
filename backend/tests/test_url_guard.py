"""
Unit tests for URL validation and SSRF protection.

DNS lookups are replaced with a fake resolver (monkeypatch) so the tests run
offline and can simulate hostile DNS answers.
"""

import socket

import pytest

from scraper import url_guard
from scraper.url_guard import UrlRejected, check_url, ensure_public_host


def fake_dns(mapping):
    """Return a getaddrinfo replacement that answers from `mapping` {host: [ips]}."""

    def _getaddrinfo(host, port, *args, **kwargs):
        if host not in mapping:
            raise socket.gaierror("not found")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in mapping[host]]

    return _getaddrinfo


# --- Steam detection ---------------------------------------------------------

@pytest.mark.parametrize(
    "url, app_id",
    [
        ("https://store.steampowered.com/app/1245620/ELDEN_RING/", 1245620),
        ("store.steampowered.com/app/730", 730),
        ("https://steamcommunity.com/app/570/reviews/?browsefilter=toprated", 570),
        ("HTTPS://Store.SteamPowered.com/app/292030/#reviews", 292030),
    ],
)
def test_steam_urls_are_detected(url, app_id):
    result = check_url(url, resolve_dns=False)
    assert result.source == "steam"
    assert result.app_id == app_id
    assert "#" not in result.normalized_url


def test_steam_url_without_app_is_rejected():
    with pytest.raises(UrlRejected) as exc:
        check_url("https://store.steampowered.com/search/?term=rpg", resolve_dns=False)
    assert exc.value.code == "steam_no_app"


# --- Basic URL rules ---------------------------------------------------------

@pytest.mark.parametrize(
    "url, code",
    [
        ("", "empty"),
        ("ftp://example.com/reviews", "bad_scheme"),
        ("file:///etc/passwd", "bad_scheme"),
        ("javascript:alert(1)", "bad_scheme"),
        ("https://user:pass@example.com/", "credentials"),
        ("https://example.com:8080/", "bad_port"),
        ("http://localhost/admin", "private_address"),
        ("http://printer.local/", "private_address"),
        ("http://intranet/", "no_host"),
        ("https://www.amazon.in/product-reviews/B0ABC", "unsupported_site"),
        ("https://www.imdb.com/title/tt0111161/reviews", "unsupported_site"),
        ("https://x.com/someone", "unsupported_site"),
        ("https://" + "a" * 2100 + ".com", "too_long"),
    ],
)
def test_rejected_urls(url, code):
    with pytest.raises(UrlRejected) as exc:
        check_url(url, resolve_dns=False)
    assert exc.value.code == code


# --- SSRF: IP literals and DNS answers --------------------------------------

@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",          # loopback
        "10.0.0.5",           # private
        "192.168.1.1",        # private
        "169.254.169.254",    # cloud metadata (link-local)
        "0.0.0.0",            # unspecified
        "::1",                # IPv6 loopback
        "::ffff:127.0.0.1",   # IPv4-mapped loopback
        "fd00::1",            # IPv6 unique local
        "224.0.0.1",          # multicast
    ],
)
def test_private_ip_literals_are_blocked(host):
    with pytest.raises(UrlRejected) as exc:
        ensure_public_host(host)
    assert exc.value.code == "private_address"


def test_domain_resolving_to_private_ip_is_blocked(monkeypatch):
    monkeypatch.setattr(url_guard.socket, "getaddrinfo", fake_dns({"evil.example.org": ["10.1.2.3"]}))
    with pytest.raises(UrlRejected) as exc:
        check_url("https://evil.example.org/reviews")
    assert exc.value.code == "private_address"


def test_mixed_public_and_private_answers_are_blocked(monkeypatch):
    monkeypatch.setattr(url_guard.socket, "getaddrinfo", fake_dns({"sneaky.example.org": ["93.184.216.34", "127.0.0.1"]}))
    with pytest.raises(UrlRejected):
        check_url("https://sneaky.example.org/")


def test_unknown_domain_reports_dns_failure(monkeypatch):
    monkeypatch.setattr(url_guard.socket, "getaddrinfo", fake_dns({}))
    with pytest.raises(UrlRejected) as exc:
        check_url("https://no-such-site.example/")
    assert exc.value.code == "dns_failed"


def test_public_generic_page_is_accepted(monkeypatch):
    monkeypatch.setattr(url_guard.socket, "getaddrinfo", fake_dns({"reviews.example.com": ["93.184.216.34"]}))
    result = check_url("http://reviews.example.com/product/42#top")
    assert result.source == "generic"
    assert result.normalized_url == "http://reviews.example.com/product/42"
    assert any("http" in n for n in result.notes)  # warns about unencrypted http
