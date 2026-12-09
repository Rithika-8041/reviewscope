"""
Generic HTML review scraper (best effort) using Requests + BeautifulSoup.

There's no universal format for reviews on the web, so this scraper tries three
extraction strategies, from most to least reliable, and uses the first that
finds anything on the page:

1. JSON-LD structured data: <script type="application/ld+json"> containing
   schema.org "Review" objects. Many shops publish these for search engines.
2. Microdata: elements marked itemprop="reviewBody", optionally inside an
   itemtype=".../Review" container with a rating and date.
3. Heuristics: elements whose class or id mentions review/comment/testimonial
   and that contain a paragraph-sized amount of text.

Pagination follows <link rel="next"> / <a rel="next">, or a link whose text is
clearly "next", on the same host only.

Rules this scraper always follows:
- robots.txt is fetched first; if crawling the page is disallowed, we stop.
- A delay separates requests (at least the robots.txt Crawl-delay, if set).
- Every request goes through safe_http (SSRF guard, size cap, html only).
- No logins, cookies, CAPTCHA solving or JavaScript execution. If reviews only
  appear after JavaScript runs, we report that we found none.

Site-specific adapters: add a function to ADAPTERS keyed by hostname that takes
(soup, page_url) and returns a list of Review. It runs before the generic rules.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Callable, Iterable
from urllib import robotparser
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup, Tag

from config import get_settings
from scraper.errors import ScrapeError
from scraper.models import Review, label_from_rating, text_fingerprint
from scraper.safe_http import make_guarded_session, safe_get

ProgressFn = Callable[[int, int, str], None]
StopFn = Callable[[], bool]
Adapter = Callable[[BeautifulSoup, str], list[Review]]

# hostname -> adapter. Empty by default; see module docstring.
ADAPTERS: dict[str, Adapter] = {}

MIN_REVIEW_CHARS = 40
MAX_REVIEW_CHARS = 8000
REVIEWISH = re.compile(r"review|comment|testimonial|feedback|opinion", re.I)
NOT_CONTENT = re.compile(r"(^|[-_ ])(form|nav|menu|header|footer|sidebar|pagination|pager|btn|button|count|summary|filter|sort)([-_ ]|$)", re.I)
NEXT_TEXT = re.compile(r"^\s*(next|next page|older|more reviews|›|»|>)\s*$", re.I)


# --- robots.txt ---------------------------------------------------------------

class Robots:
    """Parsed robots.txt for one site, with the rules for our user agent."""

    def __init__(self, session, base_url: str, user_agent: str):
        self.user_agent = user_agent
        self.parser = robotparser.RobotFileParser()
        robots_url = urljoin(base_url, "/robots.txt")
        try:
            resp = safe_get(session, robots_url, accept_html_only=False, allow_status=(401, 403, 404, 410))
        except ScrapeError:
            # Unreachable robots.txt: treat as "no rules", like most crawlers.
            self.parser.parse([])
            return
        if resp.status_code in (401, 403):
            self.parser.disallow_all = True  # access-controlled robots.txt means "keep out"
        elif resp.status_code >= 400:
            self.parser.parse([])           # missing robots.txt: everything allowed
        else:
            self.parser.parse(resp.text.splitlines())

    def allowed(self, url: str) -> bool:
        return self.parser.can_fetch(self.user_agent, url)

    def crawl_delay(self) -> float | None:
        d = self.parser.crawl_delay(self.user_agent)
        return float(d) if d is not None else None


# --- Extraction strategies ----------------------------------------------------

def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _parse_date(value) -> str | None:
    if not value or not isinstance(value, str):
        return None
    value = value.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d", "%d %B %Y", "%B %d, %Y"):
        try:
            dt = datetime.strptime(value.replace("Z", "+0000") if fmt.endswith("%z") else value, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.isoformat()
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(value)
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).isoformat()
    except ValueError:
        return None


def _normalise_rating(value, best=None, worst=None) -> float | None:
    try:
        v = float(value)
        hi = float(best) if best not in (None, "") else (5.0 if v <= 5 else 10.0 if v <= 10 else 100.0)
        lo = float(worst) if worst not in (None, "") else (1.0 if hi in (5.0, 10.0) else 0.0)
    except (TypeError, ValueError):
        return None
    if hi <= lo:
        return None
    return max(0.0, min(1.0, (v - lo) / (hi - lo)))


def _walk_jsonld(node) -> Iterable[dict]:
    """Yield every dict in a JSON-LD tree (handles @graph, lists and nesting)."""
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk_jsonld(v)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_jsonld(item)


def extract_jsonld(soup: BeautifulSoup, page_url: str) -> list[Review]:
    out: list[Review] = []
    for script in soup.find_all("script", type=lambda t: t and "ld+json" in t.lower()):
        try:
            data = json.loads(script.string or script.get_text() or "")
        except (json.JSONDecodeError, TypeError):
            continue
        for obj in _walk_jsonld(data):
            types = obj.get("@type")
            types = types if isinstance(types, list) else [types]
            if "Review" not in types:
                continue
            body = obj.get("reviewBody") or obj.get("description") or ""
            if not isinstance(body, str) or len(body.strip()) < MIN_REVIEW_CHARS // 2:
                continue
            rr = obj.get("reviewRating") if isinstance(obj.get("reviewRating"), dict) else {}
            rating = _normalise_rating(rr.get("ratingValue"), rr.get("bestRating"), rr.get("worstRating"))
            text = _clean_ws(body)[:MAX_REVIEW_CHARS]
            out.append(
                Review(
                    id=f"web-{text_fingerprint(text)}",
                    text=text,
                    source="generic",
                    date=_parse_date(obj.get("datePublished")),
                    language=obj.get("inLanguage") if isinstance(obj.get("inLanguage"), str) else None,
                    rating=rating,
                    source_label=label_from_rating(rating),
                    url=page_url,
                    extra={"method": "json-ld"},
                )
            )
    return out


def extract_microdata(soup: BeautifulSoup, page_url: str) -> list[Review]:
    out: list[Review] = []
    for body_el in soup.select('[itemprop="reviewBody"]'):
        text = _clean_ws(body_el.get_text(" "))[:MAX_REVIEW_CHARS]
        if len(text) < MIN_REVIEW_CHARS // 2:
            continue
        scope = body_el.find_parent(attrs={"itemtype": re.compile("Review", re.I)})
        rating = date = None
        if scope:
            r = scope.select_one('[itemprop="ratingValue"]')
            best = scope.select_one('[itemprop="bestRating"]')
            if r:
                rating = _normalise_rating(r.get("content") or r.get_text(), best and (best.get("content") or best.get_text()))
            d = scope.select_one('[itemprop="datePublished"]')
            if d:
                date = _parse_date(d.get("content") or d.get("datetime") or d.get_text())
        out.append(
            Review(
                id=f"web-{text_fingerprint(text)}",
                text=text,
                source="generic",
                date=date,
                rating=rating,
                source_label=label_from_rating(rating),
                url=page_url,
                extra={"method": "microdata"},
            )
        )
    return out


def _attr_text(el: Tag) -> str:
    classes = el.get("class") or []
    return " ".join([*classes, el.get("id") or ""])


def extract_heuristic(soup: BeautifulSoup, page_url: str) -> list[Review]:
    """
    Find review-like blocks by their class/id names. To avoid counting a review
    twice (a wrapper div and its inner paragraph), only the innermost matching
    elements are kept.
    """
    for junk in soup(["script", "style", "noscript", "nav", "header", "footer", "form", "svg", "button"]):
        junk.decompose()

    candidates = [
        el for el in soup.find_all(True)
        if REVIEWISH.search(_attr_text(el)) and not NOT_CONTENT.search(_attr_text(el))
    ]
    cand_ids = {id(c) for c in candidates}
    innermost = [c for c in candidates if not any(id(d) in cand_ids for d in c.find_all(True))]

    out: list[Review] = []
    for el in innermost:
        text = _clean_ws(el.get_text(" "))
        if not (MIN_REVIEW_CHARS <= len(text) <= MAX_REVIEW_CHARS):
            continue
        if len(text.split()) < 8:   # labels and button text, not reviews
            continue
        time_el = el.find("time") or (el.parent.find("time") if el.parent else None)
        date = _parse_date(time_el.get("datetime")) if time_el else None
        out.append(
            Review(
                id=f"web-{text_fingerprint(text)}",
                text=text,
                source="generic",
                date=date,
                url=page_url,
                extra={"method": "heuristic"},
            )
        )
    return out


def extract_reviews(soup: BeautifulSoup, page_url: str) -> tuple[list[Review], str | None]:
    host = (urlsplit(page_url).hostname or "").lower()
    if host in ADAPTERS:
        found = ADAPTERS[host](soup, page_url)
        if found:
            return found, f"adapter:{host}"
    for name, fn in (("json-ld", extract_jsonld), ("microdata", extract_microdata)):
        found = fn(soup, page_url)
        if found:
            return found, name
    # Heuristics mutate the soup (remove nav/scripts), so they run last on a copy.
    found = extract_heuristic(BeautifulSoup(str(soup), "html.parser"), page_url)
    return found, ("heuristic" if found else None)


# --- Pagination ------------------------------------------------------------------

def find_next_page(soup: BeautifulSoup, page_url: str) -> str | None:
    host = urlsplit(page_url).hostname
    candidates: list[str] = []
    for el in soup.select('link[rel~="next"], a[rel~="next"]'):
        if el.get("href"):
            candidates.append(el["href"])
    for a in soup.find_all("a", href=True):
        label = a.get("aria-label") or ""
        if NEXT_TEXT.match(a.get_text()) or re.search(r"\bnext\b", label, re.I):
            candidates.append(a["href"])
    for href in candidates:
        nxt = urljoin(page_url, href).split("#")[0]
        if urlsplit(nxt).hostname == host and nxt != page_url.split("#")[0]:
            return nxt
    return None


# --- Main entry point ---------------------------------------------------------------

def scrape_generic(
    url: str,
    max_reviews: int,
    *,
    progress: ProgressFn | None = None,
    should_stop: StopFn | None = None,
    session=None,
    page_delay: float | None = None,
) -> tuple[list[Review], dict]:
    settings = get_settings()
    session = session or make_guarded_session()
    progress = progress or (lambda *_: None)
    should_stop = should_stop or (lambda: False)

    progress(0, 0, "Reading robots.txt")
    robots = Robots(session, url, settings.user_agent)
    if not robots.allowed(url):
        raise ScrapeError("robots_disallowed", "This site's robots.txt asks crawlers not to fetch this page, so ReviewScope won't scrape it.")
    delay = max(settings.page_delay_seconds if page_delay is None else page_delay, robots.crawl_delay() or 0)
    delay = min(delay, 10.0)

    reviews: list[Review] = []
    seen: set[str] = set()
    duplicates = 0
    visited: set[str] = set()
    methods: set[str] = set()
    pages = 0
    current: str | None = url
    stop_reason = "no further pages"

    while current and len(reviews) < max_reviews and pages < settings.max_pages_generic:
        if should_stop():
            stop_reason = "stopped by user"
            break
        if current in visited:
            break
        if pages > 0 and not robots.allowed(current):
            stop_reason = "next page disallowed by robots.txt"
            break
        visited.add(current)
        progress(len(reviews), pages, f"Fetching page {pages + 1}")

        resp = safe_get(session, current)
        soup = BeautifulSoup(resp.text, "html.parser")
        found, method = extract_reviews(soup, resp.url)
        pages += 1

        if not found:
            if pages == 1:
                raise ScrapeError(
                    "no_reviews_found",
                    "No reviews were found in this page's HTML. The site may load reviews with JavaScript, "
                    "or keep them on a different page. Try the page that lists the reviews themselves.",
                )
            stop_reason = "a page had no reviews"
            break
        methods.add(method or "")

        for review in found:
            if review.id in seen:
                duplicates += 1
                continue
            seen.add(review.id)
            reviews.append(review)
            if len(reviews) >= max_reviews:
                stop_reason = "reached the requested number"
                break
        progress(len(reviews), pages, f"Fetched page {pages} ({len(found)} reviews found)")

        current = find_next_page(soup, resp.url)
        if current and len(reviews) < max_reviews and delay:
            time.sleep(delay)
    else:
        if pages >= settings.max_pages_generic:
            stop_reason = f"page limit ({settings.max_pages_generic}) reached"
        elif len(reviews) >= max_reviews:
            stop_reason = "reached the requested number"

    summary = {
        "host": urlsplit(url).hostname,
        "pages": pages,
        "duplicates_removed": duplicates,
        "extraction": sorted(m for m in methods if m),
        "stop_reason": stop_reason,
        "crawl_delay_seconds": delay,
    }
    return reviews, summary
