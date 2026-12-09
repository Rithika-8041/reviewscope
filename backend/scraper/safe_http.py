"""
SSRF-safe HTTP fetching for the generic scraper.

`url_guard.check_url` validates the address the user typed. That isn't enough on
its own, for two reasons:

1. **Redirects.** A public page can answer `302 Location: http://127.0.0.1/`.
   So redirects are followed manually here, and every hop is re-validated.

2. **DNS rebinding.** A hostile domain can resolve to a public IP when we
   validate it, then to 127.0.0.1 a moment later when `requests` connects.
   So the check also happens *inside* the connection: `GuardedHTTPConnection`
   resolves the host, rejects non-public addresses, and opens the socket to
   the exact IP it just approved. TLS still verifies the certificate against the
   real hostname, because urllib3 uses `self.host` for SNI and verification.

Other limits: html only, a response-size cap, a timeout, and no environment
proxies (a proxy would make the IP check meaningless).
"""

from __future__ import annotations

import socket
from urllib.parse import urljoin, urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import NewConnectionError
from urllib3.util import connection as u3_connection

from config import get_settings
from scraper.errors import ScrapeError
from scraper.url_guard import ALLOWED_PORTS, UrlRejected, ensure_public_host

MAX_REDIRECTS = 5


# --- Connection-level guard ---------------------------------------------------

class _GuardMixin:
    """Overrides urllib3's socket creation to connect only to vetted public IPs."""

    def _new_conn(self) -> socket.socket:  # type: ignore[override]
        try:
            addresses = ensure_public_host(self._dns_host, self.port)  # type: ignore[attr-defined]
        except UrlRejected as exc:
            raise NewConnectionError(self, exc.message) from exc  # type: ignore[arg-type]
        last_error: OSError | None = None
        for addr in addresses:
            try:
                return u3_connection.create_connection(
                    (addr, self.port),  # type: ignore[attr-defined]
                    self.timeout,  # type: ignore[attr-defined]
                    source_address=self.source_address,  # type: ignore[attr-defined]
                    socket_options=self.socket_options,  # type: ignore[attr-defined]
                )
            except OSError as exc:
                last_error = exc
        raise NewConnectionError(self, f"Failed to connect: {last_error}")  # type: ignore[arg-type]


class GuardedHTTPConnection(_GuardMixin, HTTPConnection):
    pass


class GuardedHTTPSConnection(_GuardMixin, HTTPSConnection):
    pass


class GuardedHTTPPool(HTTPConnectionPool):
    ConnectionCls = GuardedHTTPConnection


class GuardedHTTPSPool(HTTPSConnectionPool):
    ConnectionCls = GuardedHTTPSConnection


class GuardedAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {"http": GuardedHTTPPool, "https": GuardedHTTPSPool}


def make_guarded_session() -> requests.Session:
    settings = get_settings()
    session = requests.Session()
    session.trust_env = False  # ignore HTTP(S)_PROXY: the IP check must see the real destination
    session.headers.update({"User-Agent": settings.user_agent, "Accept": "text/html,application/xhtml+xml"})
    adapter = GuardedAdapter(max_retries=0)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


# --- Request helpers ----------------------------------------------------------

def check_fetch_url(url: str) -> str:
    """Cheap syntactic checks before any request (scheme, port, credentials)."""
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"}:
        raise ScrapeError("blocked_url", f"Refused to follow a non-web link: {url[:80]}")
    if parts.username or parts.password:
        raise ScrapeError("blocked_url", "Refused to follow a link containing credentials.")
    try:
        port = parts.port
    except ValueError:
        raise ScrapeError("blocked_url", "Refused to follow a link with an invalid port.")
    if port not in ALLOWED_PORTS:
        raise ScrapeError("blocked_url", "Refused to follow a link to a non-standard port.")
    if not parts.hostname:
        raise ScrapeError("blocked_url", "Refused to follow a link without a host.")
    return url


def safe_get(
    session: requests.Session,
    url: str,
    *,
    accept_html_only: bool = True,
    allow_status: tuple[int, ...] = (),
) -> requests.Response:
    """
    GET `url`, following up to MAX_REDIRECTS redirects, each one re-validated.
    Body is read in chunks and capped at settings.max_html_bytes.
    Returns the final response with `.content` already loaded.
    """
    settings = get_settings()
    current = check_fetch_url(url)

    for _ in range(MAX_REDIRECTS + 1):
        try:
            resp = session.get(current, timeout=settings.request_timeout_seconds, allow_redirects=False, stream=True)
        except requests.exceptions.ConnectionError as exc:
            reason = str(exc)
            if "private or local network" in reason:
                raise ScrapeError("blocked_url", "The site redirected or resolved to a private network address, so the request was stopped.")
            raise ScrapeError("connection_failed", f"Couldn't connect to {urlsplit(current).hostname}.")
        except requests.exceptions.Timeout:
            raise ScrapeError("timeout", f"{urlsplit(current).hostname} took too long to respond.")

        if resp.is_redirect:
            location = resp.headers.get("Location", "")
            resp.close()
            current = check_fetch_url(urljoin(current, location))
            continue

        if resp.status_code >= 400 and resp.status_code not in allow_status:
            resp.close()
            code = resp.status_code
            if code in (401, 403):
                raise ScrapeError("blocked", f"The site refused access (HTTP {code}). It may block automated requests or need a login.")
            if code == 404:
                raise ScrapeError("not_found", "That page doesn't exist (HTTP 404).")
            if code == 429:
                raise ScrapeError("rate_limited", "The site is rate-limiting requests (HTTP 429). Try again later.")
            raise ScrapeError("http_error", f"The site returned HTTP {code}.")

        if accept_html_only and resp.status_code < 400:
            ctype = resp.headers.get("Content-Type", "").lower()
            if ctype and "html" not in ctype:
                resp.close()
                raise ScrapeError("not_html", f"That address returns {ctype.split(';')[0]}, not a web page.")

        body = bytearray()
        for chunk in resp.iter_content(64 * 1024):
            body.extend(chunk)
            if len(body) > settings.max_html_bytes:
                resp.close()
                raise ScrapeError("too_large", "The page is larger than the size limit for scraping.")
        resp._content = bytes(body)  # make .text / .content work after streaming
        resp.url = current
        return resp

    raise ScrapeError("too_many_redirects", "The page redirected too many times.")
