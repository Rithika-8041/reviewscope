"""
Steam scraper tests with a fake HTTP session (no network).

The fake responses copy the structure of Steam's real appreviews JSON
(success, query_summary, reviews[], cursor). Their review text is synthetic test
data, not real reviews.
"""

import pytest

from scraper import steam_scraper
from scraper.errors import ScrapeError
from scraper.steam_scraper import scrape_steam


def make_review(n, voted_up=True, ts=1_700_000_000):
    return {
        "recommendationid": str(n),
        "author": {"steamid": "765", "personaname": "someone", "playtime_at_review": 600},
        "language": "english",
        "review": f"Synthetic test review number {n}.",
        "timestamp_created": ts + n,
        "voted_up": voted_up,
        "votes_up": n % 7,
        "votes_funny": 0,
        "weighted_vote_score": "0.5" if n % 2 else 0.25,
        "written_during_early_access": False,
    }


def page(reviews, cursor, total=None):
    body = {"success": 1, "reviews": reviews, "cursor": cursor, "query_summary": {"num_reviews": len(reviews)}}
    if total is not None:
        body["query_summary"].update(total_reviews=total, total_positive=total - 1, total_negative=1, review_score_desc="Very Positive")
    return body


class FakeResponse:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body

    def json(self):
        return self._body


class FakeSession:
    """Serves review pages keyed by cursor, and records each request's params."""

    def __init__(self, pages_by_cursor, details=None, statuses=None):
        self.pages = pages_by_cursor
        self.details = details or {}
        self.statuses = list(statuses or [])
        self.calls = []

    def get(self, url, params=None, timeout=None):
        if "appdetails" in url:
            return FakeResponse(200, self.details)
        self.calls.append(dict(params))
        if self.statuses:
            status = self.statuses.pop(0)
            if status != 200:
                return FakeResponse(status, {})
        return FakeResponse(200, self.pages[params["cursor"]])


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(steam_scraper.time, "sleep", lambda *_: None)


def test_follows_cursors_until_target():
    s = FakeSession(
        {
            "*": page([make_review(i) for i in range(100)], "AoJ4+abc/1=", total=5000),
            "AoJ4+abc/1=": page([make_review(i) for i in range(100, 200)], "AoJ4+abc/2="),
            "AoJ4+abc/2=": page([make_review(i) for i in range(200, 300)], "AoJ4+abc/3="),
        },
        details={"1245620": {"success": True, "data": {"name": "Test Game"}}},
    )
    seen_summaries = []
    reviews, summary = scrape_steam(1245620, 250, session=s, page_delay=0, on_summary=seen_summaries.append)
    assert len(reviews) == 250
    assert seen_summaries[0]["name"] == "Test Game"               # reported before any reviews arrive
    assert seen_summaries[-1]["total_reviews"] == 5000
    assert [c["cursor"] for c in s.calls] == ["*", "AoJ4+abc/1=", "AoJ4+abc/2="]
    assert all(c["num_per_page"] == 100 and c["filter"] == "recent" for c in s.calls)
    assert summary["pages"] == 3 and summary["name"] == "Test Game"
    assert summary["total_reviews"] == 5000 and summary["review_score_desc"] == "Very Positive"


def test_stops_when_cursor_repeats():
    s = FakeSession({"*": page([make_review(1)], "X"), "X": page([make_review(2)], "X")})
    reviews, summary = scrape_steam(10, 500, session=s, page_delay=0)
    assert len(reviews) == 2 and summary["pages"] == 2


def test_stops_on_empty_batch():
    s = FakeSession({"*": page([make_review(1), make_review(2)], "A", total=2), "A": page([], "B")})
    reviews, _ = scrape_steam(10, 500, session=s, page_delay=0)
    assert len(reviews) == 2


def test_duplicates_across_pages_are_removed():
    s = FakeSession({"*": page([make_review(1), make_review(2)], "A", total=3), "A": page([make_review(2), make_review(3)], "B"), "B": page([], "C")})
    reviews, summary = scrape_steam(10, 500, session=s, page_delay=0)
    assert [r.id for r in reviews] == ["steam-1", "steam-2", "steam-3"]
    assert summary["duplicates_removed"] == 1


def test_review_fields_are_mapped_and_identity_dropped():
    s = FakeSession({"*": page([make_review(1, voted_up=False), make_review(2, voted_up=True)], "A", total=2), "A": page([], "B")})
    reviews, _ = scrape_steam(10, 10, session=s, page_delay=0)
    neg, pos = reviews
    assert neg.source_label == "negative" and pos.source_label == "positive"
    assert neg.date.startswith("2023-11-14") and neg.date.endswith("+00:00")
    assert neg.extra["weighted_vote_score"] == 0.5          # string "0.5" parsed
    assert neg.extra["playtime_at_review_min"] == 600
    dumped = str(neg.to_dict())
    assert "someone" not in dumped and "765" not in dumped    # no author identity kept


def test_unsuccessful_response_raises():
    s = FakeSession({"*": {"success": 2}})
    with pytest.raises(ScrapeError) as exc:
        scrape_steam(10, 10, session=s, page_delay=0)
    assert exc.value.code == "steam_error"


def test_game_without_reviews_raises():
    s = FakeSession({"*": page([], "*", total=0)})
    with pytest.raises(ScrapeError) as exc:
        scrape_steam(10, 10, session=s, page_delay=0)
    assert exc.value.code == "no_reviews"


def test_rate_limit_is_retried():
    s = FakeSession({"*": page([make_review(1)], "A", total=1), "A": page([], "B")}, statuses=[429, 200, 200])
    reviews, _ = scrape_steam(10, 10, session=s, page_delay=0)
    assert len(reviews) == 1


def test_persistent_rate_limit_fails_cleanly():
    s = FakeSession({}, statuses=[429, 429, 429])
    with pytest.raises(ScrapeError) as exc:
        scrape_steam(10, 10, session=s, page_delay=0)
    assert exc.value.code == "rate_limited"


def test_stop_request_ends_collection():
    s = FakeSession({"*": page([make_review(i) for i in range(100)], "A", total=500), "A": page([make_review(i) for i in range(100, 200)], "B")})
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 1   # allow the first page, then stop

    reviews, summary = scrape_steam(10, 500, session=s, page_delay=0, should_stop=stop)
    assert len(reviews) == 100 and summary.get("stopped_early")


class HtmlResponse:
    """A 200 reply whose body is a web page, like a Wi-Fi block page."""

    status_code = 200
    headers = {"Content-Type": "text/html; charset=utf-8"}
    url = "https://store.steampowered.com/appreviews/1"
    text = "<!DOCTYPE html><html><body>Access to this site is blocked</body></html>"

    def json(self):
        raise ValueError("Expecting value")


class HtmlFirstSession(FakeSession):
    def __init__(self, pages_by_cursor, html_replies):
        super().__init__(pages_by_cursor)
        self.html_replies = html_replies

    def get(self, url, params=None, timeout=None):
        if "appreviews" in url and self.html_replies:
            self.html_replies -= 1
            return HtmlResponse()
        return super().get(url, params, timeout)


def test_non_json_reply_is_retried():
    s = HtmlFirstSession({"*": page([make_review(1)], "A", total=1), "A": page([], "B")}, html_replies=1)
    reviews, _ = scrape_steam(1, 10, session=s, page_delay=0)
    assert len(reviews) == 1


def test_persistent_non_json_reply_explains_itself():
    s = HtmlFirstSession({}, html_replies=99)
    with pytest.raises(ScrapeError) as e:
        scrape_steam(1, 10, session=s, page_delay=0)
    assert e.value.code == "bad_response"
    assert "a web page" in e.value.message and "Wi-Fi" in e.value.message
