"""
Steam review scraper, using Steam's public review API.

Endpoint:  https://store.steampowered.com/appreviews/<app_id>?json=1&...

How pagination works
--------------------
Steam doesn't use page numbers. Each response includes a `cursor` string: an
opaque bookmark for "where the next batch starts". The first request sends
cursor=*; each following request sends back the cursor from the previous
response. We stop when we have enough reviews, when a batch comes back empty,
or when Steam repeats a cursor (meaning there is nothing further).

Only the fixed Steam API host is contacted, never a user-supplied host, so this
scraper doesn't need the SSRF guard that the generic scraper uses.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Callable

import requests

from config import get_settings
from scraper.errors import ScrapeError
from scraper.models import Review

API = "https://store.steampowered.com/appreviews/{app_id}"
DETAILS_API = "https://store.steampowered.com/api/appdetails"
PAGE_SIZE = 100          # Steam's maximum per request
MAX_RETRIES = 3

log = logging.getLogger(__name__)

ProgressFn = Callable[[int, int, str], None]   # (collected, pages, message)
StopFn = Callable[[], bool]


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": get_settings().user_agent, "Accept": "application/json"})
    return s


def _describe_body(resp: requests.Response) -> str:
    """What came back instead of JSON, in plain words, for the error message."""
    body = resp.text.lstrip()[:500].lower()
    ctype = resp.headers.get("Content-Type", "").lower()
    if not body:
        return "an empty reply"
    if "html" in ctype or body.startswith("<!doctype") or "<html" in body:
        return "a web page"
    return "data it couldn't read"


def _get_json(session: requests.Session, url: str, params: dict) -> dict:
    """
    GET with retries and exponential backoff for rate limits (429), server
    errors (5xx) and replies that aren't JSON (Steam occasionally answers with
    an empty or HTML page; a network filter does so every time).
    """
    timeout = get_settings().request_timeout_seconds
    delay = 2.0
    for attempt in range(1, MAX_RETRIES + 1):
        last = attempt == MAX_RETRIES
        try:
            resp = session.get(url, params=params, timeout=timeout)
        except requests.exceptions.Timeout:
            if last:
                raise ScrapeError("timeout", "Steam took too long to respond.")
        except requests.exceptions.RequestException:
            if last:
                raise ScrapeError("connection_failed", "Couldn't connect to Steam.")
        else:
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError:
                    got = _describe_body(resp)
                    log.warning(
                        "Steam sent %s (attempt %d/%d) for %s; Content-Type %r; starts %r",
                        got, attempt, MAX_RETRIES, resp.url,
                        resp.headers.get("Content-Type"), resp.text[:200],
                    )
                    if last:
                        raise ScrapeError(
                            "bad_response",
                            f"Steam sent back {got} instead of review data, {MAX_RETRIES} times in a row. "
                            "This usually means the network is filtering Steam (common on college or office "
                            "Wi-Fi) or Steam is briefly refusing requests. Try again in a few minutes or on "
                            "another network.",
                        )
            elif resp.status_code not in (429, 500, 502, 503, 504) or last:
                if resp.status_code == 429:
                    raise ScrapeError("rate_limited", "Steam is rate-limiting requests. Wait a minute and try again.")
                raise ScrapeError("http_error", f"Steam returned HTTP {resp.status_code}.")
        time.sleep(delay)
        delay *= 2
    raise ScrapeError("connection_failed", "Couldn't reach Steam.")  # pragma: no cover


def fetch_game_name(app_id: int, session: requests.Session | None = None) -> str | None:
    """Look up the game's display name. Purely cosmetic, so failures return None."""
    try:
        data = _get_json(session or _session(), DETAILS_API, {"appids": app_id, "filters": "basic"})
        entry = data.get(str(app_id)) or {}
        return (entry.get("data") or {}).get("name") if entry.get("success") else None
    except ScrapeError:
        return None


def _to_review(raw: dict, app_id: int) -> Review | None:
    text = (raw.get("review") or "").strip()
    if not text:
        return None
    ts = raw.get("timestamp_created")
    date = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() if isinstance(ts, (int, float)) else None
    voted_up = raw.get("voted_up")
    author = raw.get("author") or {}
    try:
        weighted = float(raw.get("weighted_vote_score") or 0)  # Steam sends a float or a string
    except (TypeError, ValueError):
        weighted = None
    return Review(
        id=f"steam-{raw.get('recommendationid')}",
        text=text,
        source="steam",
        date=date,
        language=raw.get("language"),
        helpful_votes=int(raw.get("votes_up") or 0),
        source_label=("positive" if voted_up else "negative") if isinstance(voted_up, bool) else None,
        url=f"https://steamcommunity.com/app/{app_id}/reviews/",
        extra={
            "votes_funny": int(raw.get("votes_funny") or 0),
            "weighted_vote_score": weighted,
            # Minutes played when the review was written; author identity is not kept.
            "playtime_at_review_min": author.get("playtime_at_review"),
            "early_access": bool(raw.get("written_during_early_access")),
        },
    )


def scrape_steam(
    app_id: int,
    max_reviews: int,
    *,
    language: str = "english",
    progress: ProgressFn | None = None,
    should_stop: StopFn | None = None,
    session: requests.Session | None = None,
    page_delay: float | None = None,
    on_summary: Callable[[dict], None] | None = None,
) -> tuple[list[Review], dict]:
    """
    Collect up to `max_reviews` reviews for a Steam app.

    `on_summary` (optional) receives the summary as soon as parts of it are
    known (game name, Steam's totals), so the UI can show them while collecting.

    Returns (reviews, summary). `summary` holds Steam's own totals from the first
    page, the game name, pages fetched and duplicates removed.
    """
    session = session or _session()
    delay = get_settings().page_delay_seconds if page_delay is None else page_delay
    progress = progress or (lambda *_: None)
    should_stop = should_stop or (lambda: False)

    reviews: list[Review] = []
    seen: set[str] = set()
    duplicates = 0
    cursor = "*"
    used_cursors: set[str] = set()
    pages = 0
    summary: dict = {"app_id": app_id, "language": language}

    on_summary = on_summary or (lambda _s: None)
    name = fetch_game_name(app_id, session)
    if name:
        summary["name"] = name
        on_summary(dict(summary))
    progress(0, 0, f"Requesting reviews for {name or f'app {app_id}'} from Steam")

    while len(reviews) < max_reviews:
        if should_stop():
            summary["stopped_early"] = True
            break
        params = {
            "json": 1,
            "filter": "recent",        # newest first; the filter that paginates most reliably
            "language": language,
            "review_type": "all",
            "purchase_type": "all",
            "num_per_page": PAGE_SIZE,
            "cursor": cursor,          # requests URL-encodes it (cursors contain + / =)
        }
        data = _get_json(session, API.format(app_id=app_id), params)
        if data.get("success") != 1:
            raise ScrapeError("steam_error", "Steam didn't return reviews for this game. Check that the app ID is a real game.")

        if pages == 0:
            qs = data.get("query_summary") or {}
            summary.update(
                total_reviews=qs.get("total_reviews"),
                total_positive=qs.get("total_positive"),
                total_negative=qs.get("total_negative"),
                review_score_desc=qs.get("review_score_desc"),
            )
            if not qs.get("total_reviews") and not data.get("reviews"):
                raise ScrapeError("no_reviews", "Steam has no reviews for this game in the selected language.")
            on_summary(dict(summary))

        pages += 1
        batch = data.get("reviews") or []
        for raw in batch:
            review = _to_review(raw, app_id)
            if review is None:
                continue
            if review.id in seen:
                duplicates += 1
                continue
            seen.add(review.id)
            reviews.append(review)
            if len(reviews) >= max_reviews:
                break

        progress(len(reviews), pages, f"Fetched page {pages} ({len(batch)} reviews)")

        next_cursor = data.get("cursor")
        used_cursors.add(cursor)
        if not batch or not next_cursor or next_cursor in used_cursors:
            break  # Steam has no more reviews (empty batch or a cursor we've already used)
        cursor = next_cursor
        if len(reviews) < max_reviews and delay:
            time.sleep(delay)  # be polite between pages

    summary.update(pages=pages, duplicates_removed=duplicates)
    return reviews, summary
