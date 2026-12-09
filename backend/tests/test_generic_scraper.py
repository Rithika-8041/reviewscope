"""
Generic scraper tests against a real local HTTP server serving fixture pages.

The SSRF guard would (correctly) refuse 127.0.0.1, so for these tests it is
relaxed to allow exactly 127.0.0.1 and the test server's port. Everything else,
including 10.x / 169.254.x / other private ranges, stays blocked, which lets us
test redirect and DNS-rebinding protection for real.
"""

import ipaddress
import socket
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from config import get_settings
from scraper import safe_http, url_guard
from scraper.errors import ScrapeError
from scraper.generic_scraper import scrape_generic
from scraper.safe_http import make_guarded_session, safe_get

SITE = Path(__file__).parent / "fixtures" / "site"


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/redirect-private":
            self.send_response(302)
            self.send_header("Location", "http://10.0.0.7/admin")
            self.end_headers()
            return
        if self.path == "/redirect-ok":
            self.send_response(301)
            self.send_header("Location", "/micro.html")
            self.end_headers()
            return
        super().do_GET()

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(SITE)))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


@pytest.fixture(autouse=True)
def allow_only_loopback_test_server(monkeypatch, server):
    port = int(server.rsplit(":", 1)[1])
    real = url_guard._is_public_ip

    def is_public(ip):
        return str(ip) == "127.0.0.1" or real(ip)

    monkeypatch.setattr(url_guard, "_is_public_ip", is_public)
    monkeypatch.setattr(safe_http, "ALLOWED_PORTS", {None, 80, 443, port})


def test_jsonld_with_pagination_dedup_and_robots(server):
    reviews, summary = scrape_generic(f"{server}/jsonld.html", 100, page_delay=0)
    texts = [r.text for r in reviews]
    assert len(reviews) == 4                       # 3 + 2 on page two, minus 1 duplicate
    assert summary["duplicates_removed"] == 1
    assert summary["pages"] == 2
    assert summary["extraction"] == ["json-ld"]
    # page two links to /private/, which robots.txt disallows
    assert summary["stop_reason"] == "next page disallowed by robots.txt"
    by_text = dict(zip(texts, reviews))
    assert by_text[texts[0]].source_label == "positive"       # 5/5
    assert by_text[texts[1]].source_label == "negative"       # 1/5
    assert by_text[texts[2]].source_label is None             # 3/5 is mixed
    assert reviews[3].rating == 1.0 and reviews[3].date.startswith("2025-04-01T10:30")


def test_microdata(server):
    reviews, summary = scrape_generic(f"{server}/micro.html", 100, page_delay=0)
    assert summary["extraction"] == ["microdata"]
    assert len(reviews) == 2
    assert reviews[0].source_label == "negative" and reviews[0].date.startswith("2025-01-10")
    assert reviews[1].source_label is None


def test_heuristic_skips_nav_summary_and_short_text(server):
    reviews, summary = scrape_generic(f"{server}/heuristic.html", 100, page_delay=0)
    assert summary["extraction"] == ["heuristic"]
    assert len(reviews) == 2
    assert all("average" not in r.text and "Write a review" not in r.text for r in reviews)
    assert reviews[0].date.startswith("2025-02-01")


def test_max_reviews_is_respected(server):
    reviews, summary = scrape_generic(f"{server}/jsonld.html", 2, page_delay=0)
    assert len(reviews) == 2 and summary["pages"] == 1


def test_javascript_only_page_reports_no_reviews(server):
    with pytest.raises(ScrapeError) as exc:
        scrape_generic(f"{server}/js-only.html", 100, page_delay=0)
    assert exc.value.code == "no_reviews_found"


def test_robots_disallowed_start_page(server):
    with pytest.raises(ScrapeError) as exc:
        scrape_generic(f"{server}/private/page.html", 100, page_delay=0)
    assert exc.value.code == "robots_disallowed"


def test_missing_page(server):
    with pytest.raises(ScrapeError) as exc:
        scrape_generic(f"{server}/nope.html", 100, page_delay=0)
    assert exc.value.code == "not_found"


def test_non_html_is_refused(server):
    with pytest.raises(ScrapeError) as exc:
        safe_get(make_guarded_session(), f"{server}/data.json")
    assert exc.value.code == "not_html"


def test_safe_redirect_is_followed(server):
    resp = safe_get(make_guarded_session(), f"{server}/redirect-ok")
    assert resp.url.endswith("/micro.html")


def test_redirect_into_private_network_is_blocked(server):
    with pytest.raises(ScrapeError) as exc:
        safe_get(make_guarded_session(), f"{server}/redirect-private")
    assert exc.value.code == "blocked_url"


def test_dns_rebinding_is_blocked_at_connect_time(monkeypatch):
    """The hostname passes syntax checks but resolves to a private IP when connecting."""
    real_getaddrinfo = socket.getaddrinfo

    def fake(host, port, *a, **k):
        if host == "rebind.example.org":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.0.10", port))]
        return real_getaddrinfo(host, port, *a, **k)

    monkeypatch.setattr(url_guard.socket, "getaddrinfo", fake)
    with pytest.raises(ScrapeError) as exc:
        safe_get(make_guarded_session(), "http://rebind.example.org/reviews")
    assert exc.value.code == "blocked_url"


def test_oversized_page_is_refused(server, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_html_bytes", 200)
    with pytest.raises(ScrapeError) as exc:
        safe_get(make_guarded_session(), f"{server}/jsonld.html")
    assert exc.value.code == "too_large"


def test_loopback_other_than_test_server_still_blocked():
    assert url_guard._is_public_ip(ipaddress.ip_address("127.0.0.2")) is False
