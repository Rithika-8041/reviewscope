"""
URL validation and source detection — the first gate every scraping job passes.

Two jobs:

1. **Classify the source.** Steam store/community URLs are routed to the Steam
   adapter (which talks to Steam's public review API). Everything else is a
   candidate for the best-effort generic HTML scraper, unless it belongs to a
   site we know we must not or cannot scrape.

2. **Prevent SSRF (Server-Side Request Forgery).** Our server fetches whatever
   URL a user submits. Without checks, someone could submit
   `http://169.254.169.254/` (cloud metadata) or `http://localhost:8000/admin`
   and make *our* server read internal resources. So we only allow http/https on
   standard ports, refuse credentials in URLs, and require every IP address the
   hostname resolves to be a public (globally routable) address.

   DNS can change between this check and the actual request ("DNS rebinding"),
   so the scraper re-checks the resolved IP at connection time as well. This
   module provides `ensure_public_host()` for exactly that reuse.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

SourceType = Literal["steam", "generic"]

MAX_URL_LENGTH = 2048
# "scheme:" at the start, but not "host:443" (a colon followed by a port number).
HAS_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:(?!\d)")
ALLOWED_PORTS = {None, 80, 443}

# Steam: the review data comes from a fixed public API host, so these URLs never
# cause us to fetch the user-supplied host directly.
STEAM_HOSTS = {"store.steampowered.com", "steamcommunity.com", "www.steamcommunity.com"}
STEAM_APP_PATH = re.compile(r"^/app/(\d{1,10})(?:/|$)")

# Hostname suffixes that only make sense on private networks.
PRIVATE_SUFFIXES = (".local", ".localhost", ".internal", ".lan", ".home.arpa", ".corp", ".intranet")

# Sites we deliberately refuse. Each one either forbids automated collection in
# its terms, sits behind logins, or renders reviews with JavaScript that a plain
# HTTP + BeautifulSoup scraper cannot see. Refusing up front is more honest than
# returning an empty or partial dataset.
UNSUPPORTED_SITES: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"(^|\.)amazon\.[a-z.]+$"), "Amazon", "blocks automated access and its terms prohibit scraping"),
    (re.compile(r"(^|\.)flipkart\.com$"), "Flipkart", "blocks automated access and its terms prohibit scraping"),
    (re.compile(r"(^|\.)google\.[a-z.]+$"), "Google", "reviews load through JavaScript and its terms prohibit scraping"),
    (re.compile(r"(^|\.)yelp\.[a-z.]+$"), "Yelp", "its terms prohibit scraping and pages are protected by bot detection"),
    (re.compile(r"(^|\.)tripadvisor\.[a-z.]+$"), "Tripadvisor", "pages are protected by bot detection"),
    (re.compile(r"(^|\.)imdb\.com$"), "IMDb", "reviews load through JavaScript and its terms prohibit scraping"),
    (re.compile(r"(^|\.)(facebook|instagram|linkedin)\.com$"), "Social networks", "content sits behind a login"),
    (re.compile(r"(^|\.)(x|twitter)\.com$"), "X / Twitter", "content sits behind a login"),
]


class UrlRejected(Exception):
    """Raised when a URL cannot be accepted. `code` is machine-readable for the UI."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class UrlCheck:
    source: SourceType
    normalized_url: str
    host: str
    label: str
    app_id: int | None = None
    notes: list[str] = field(default_factory=list)


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True only for globally routable unicast addresses."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped  # ::ffff:127.0.0.1 must be judged as 127.0.0.1
    return ip.is_global and not ip.is_multicast


def ensure_public_host(host: str, port: int = 443) -> list[str]:
    """
    Resolve `host` and confirm every address is public. Returns the addresses.

    Checking *every* resolved address matters: an attacker-controlled domain can
    return one public and one private IP, hoping the client picks the private one.
    """
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None

    if literal is not None:
        if not _is_public_ip(literal):
            raise UrlRejected("private_address", "That address points to a private or local network, which ReviewScope does not access.")
        return [str(literal)]

    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise UrlRejected("dns_failed", f"Couldn't find a website at {host}. Check the address for typos.")

    addresses = sorted({info[4][0] for info in infos})
    if not addresses:
        raise UrlRejected("dns_failed", f"Couldn't find a website at {host}. Check the address for typos.")
    for addr in addresses:
        # Strip an IPv6 zone id such as fe80::1%eth0 before parsing.
        if not _is_public_ip(ipaddress.ip_address(addr.split("%")[0])):
            raise UrlRejected("private_address", f"{host} resolves to a private or local network address, which ReviewScope does not access.")
    return addresses


def check_url(raw: str, *, resolve_dns: bool = True) -> UrlCheck:
    """
    Validate a user-submitted URL and decide which scraper handles it.

    `resolve_dns=False` skips the network lookup (used in unit tests that check
    pure parsing rules).
    """
    url = (raw or "").strip()
    if not url:
        raise UrlRejected("empty", "Paste the address of a page with reviews.")
    if len(url) > MAX_URL_LENGTH:
        raise UrlRejected("too_long", "That address is longer than 2,048 characters.")
    if "://" not in url and not HAS_SCHEME.match(url):
        # People often paste "store.steampowered.com/app/..." without a scheme.
        # (But "javascript:..." or "mailto:..." keep theirs, so they get rejected below.)
        url = "https://" + url

    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"}:
        raise UrlRejected("bad_scheme", "Only web addresses starting with http:// or https:// can be analysed.")
    if parts.username or parts.password:
        raise UrlRejected("credentials", "Remove the username or password from the address. ReviewScope only reads public pages.")

    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        raise UrlRejected("no_host", "That doesn't look like a complete web address.")
    try:
        port = parts.port
    except ValueError:
        raise UrlRejected("bad_port", "That address has an invalid port number.")
    if port not in ALLOWED_PORTS:
        raise UrlRejected("bad_port", "Only the standard web ports (80 and 443) are allowed.")

    if host == "localhost" or host.endswith(PRIVATE_SUFFIXES):
        raise UrlRejected("private_address", "Local and private network addresses can't be analysed.")

    is_ip_literal = True
    try:
        ipaddress.ip_address(host)
    except ValueError:
        is_ip_literal = False
    if not is_ip_literal and "." not in host:
        raise UrlRejected("no_host", "Use a full domain name, such as store.steampowered.com.")

    # Rebuild a clean URL: lowercase scheme/host, drop the #fragment (never sent to servers).
    netloc = host if port is None else f"{host}:{port}"
    normalized = urlunsplit((scheme, netloc, parts.path or "/", parts.query, ""))

    # --- Steam -----------------------------------------------------------------
    if host in STEAM_HOSTS:
        match = STEAM_APP_PATH.match(parts.path)
        if not match:
            raise UrlRejected(
                "steam_no_app",
                "Open a specific game on Steam and paste its page address, e.g. store.steampowered.com/app/1245620/.",
            )
        app_id = int(match.group(1))
        return UrlCheck(
            source="steam",
            normalized_url=normalized,
            host=host,
            app_id=app_id,
            label=f"Steam game, app {app_id}",
            notes=["Reviews come from Steam's public review API, page by page using its pagination cursor."],
        )

    # --- Known unsupported sites -------------------------------------------------
    for pattern, name, reason in UNSUPPORTED_SITES:
        if pattern.search(host):
            raise UrlRejected("unsupported_site", f"{name} isn't supported: {reason}.")

    # --- Generic HTML (best effort) --------------------------------------------
    if resolve_dns:
        ensure_public_host(host, port or (443 if scheme == "https" else 80))

    notes = [
        "Generic pages are read as static HTML. Reviews that load with JavaScript, or sit behind a login, won't be found.",
        "robots.txt is checked before any page is fetched.",
    ]
    if scheme == "http":
        notes.append("This page uses plain http, so the connection isn't encrypted.")
    return UrlCheck(source="generic", normalized_url=normalized, host=host, label=f"Web page on {host}", notes=notes)
