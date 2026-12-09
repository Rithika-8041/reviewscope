"""
The common review record every scraper produces.

Whatever the source, the rest of the pipeline sees the same fields, so the NLP
code never needs to know whether a review came from Steam or an HTML page.
Reviewer names and profile links are deliberately not collected: the analysis
doesn't need them, and leaving them out avoids storing personal data.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Literal

SourceLabel = Literal["positive", "negative"] | None


@dataclass
class Review:
    id: str                         # site's id, or a hash of the text when there is none
    text: str                       # review body exactly as scraped (may contain HTML/BBCode)
    source: str                     # "steam" | "generic"
    date: str | None = None         # ISO 8601 (UTC) when known
    language: str | None = None
    helpful_votes: int | None = None
    # The site's own verdict (Steam's thumbs up/down, or a star rating mapped to
    # positive/negative). Used ONLY to evaluate the classifier later, never as its output.
    source_label: SourceLabel = None
    rating: float | None = None     # original rating normalised to 0..1, when the site has one
    url: str | None = None          # page the review came from
    extra: dict = field(default_factory=dict)  # source-specific extras (e.g. playtime)

    def to_dict(self) -> dict:
        return asdict(self)


_ws = re.compile(r"\s+")


def text_fingerprint(text: str) -> str:
    """Stable id for de-duplicating reviews that have no site id."""
    normalised = _ws.sub(" ", text.lower()).strip()
    return hashlib.sha1(normalised.encode("utf-8")).hexdigest()[:16]


def label_from_rating(rating: float | None) -> SourceLabel:
    """
    Map a 0..1 rating to a coarse label: 4-5 stars positive, 1-2 stars negative.
    The middle (3 of 5) is left unlabelled because it's genuinely mixed.
    """
    if rating is None:
        return None
    if rating >= 0.7:
        return "positive"
    if rating <= 0.45:
        return "negative"
    return None
