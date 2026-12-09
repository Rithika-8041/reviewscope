"""
Dashboard analytics, computed on demand for the active filters.

Everything here is derived from the stage results already on the job
(preprocessing rows, sentiment predictions, topic assignments), so filters
can be changed freely without re-running any model.

Filters
-------
* sentiment: "positive" | "negative" | None  (the MODEL's predicted label)
* date_from / date_to: inclusive ISO dates (YYYY-MM-DD); reviews without a
  date are excluded whenever a date filter is set.

Distinctive words: the log-odds ratio with an informative Dirichlet prior
------------------------------------------------------------------------
"Top positive words" should be words that SEPARATE positive from negative
reviews, not just frequent words ("game" is frequent in both). For a word w,
with counts y_w^P and y_w^N in predicted-positive and predicted-negative
reviews (totals n^P, n^N), and a prior α_w proportional to w's overall
frequency (α0 = total prior mass):

    δ_w = log((y_w^P + α_w) / (n^P + α0 − y_w^P − α_w))
        − log((y_w^N + α_w) / (n^N + α0 − y_w^N − α_w))
    σ²(δ_w) ≈ 1/(y_w^P + α_w) + 1/(y_w^N + α_w)
    z_w = δ_w / σ(δ_w)

A large positive z means w is reliably more typical of positive reviews,
which accounts for both the size of the difference and how much evidence there
is (a word seen twice can't outrank one seen 200 times on a fluke).
Reference: Monroe, Colaresi & Quinn (2008), "Fightin' Words".

The words are computed over the reviews in the date filter only, ignoring the
sentiment filter: they compare the two sides, so they need both.
"""

from __future__ import annotations

import math
from collections import Counter
from datetime import date, datetime, timedelta

import numpy as np

from nlp.language_model import top_ngrams

TOP = 15
MIN_COUNT = 3       # a distinctive word must appear at least this often overall
PRIOR_MASS = 500.0  # α0


# --- Rows joined across stages ----------------------------------------------------

def joined_rows(job) -> list[dict]:
    """One record per analysed review: cleaned tokens + prediction + topics."""
    preds = {p["id"]: p for p in job.sentiment["predictions"]} if job.sentiment else {}
    topics = (job.topics or {}).get("_docs")
    lda_by_id, lsa_by_id = {}, {}
    if topics:
        lda_by_id = dict(zip(topics["ids"], topics["lda_dominant"]))
        lsa_by_id = dict(zip(topics["ids"], topics["lsa_dominant"]))
    out = []
    for row in job.preprocessing["rows"]:
        if row["status"] != "kept":
            continue
        p = preds.get(row["id"])
        out.append(
            {
                "id": row["id"],
                "date": row.get("date"),
                "tokens": row["tokens"],
                "label": p["label"] if p else None,
                "prob_positive": p["prob_positive"] if p else None,
                "source_label": row.get("source_label"),
                "lda_topic": lda_by_id.get(row["id"]),
                "lsa_topic": lsa_by_id.get(row["id"]),
            }
        )
    return out


def _day(iso: str | None) -> date | None:
    if not iso:
        return None
    try:
        return datetime.fromisoformat(iso).date()
    except ValueError:
        return None


def apply_filters(rows: list[dict], sentiment: str | None, date_from: date | None, date_to: date | None) -> list[dict]:
    out = rows
    if date_from or date_to:
        def in_range(r):
            d = _day(r["date"])
            return d is not None and (not date_from or d >= date_from) and (not date_to or d <= date_to)

        out = [r for r in out if in_range(r)]
    if sentiment:
        out = [r for r in out if r["label"] == sentiment]
    return out


# --- Pieces ------------------------------------------------------------------------

def time_series(rows: list[dict]) -> dict:
    """
    Predicted sentiment per time bucket. Bucket size adapts to the span:
    days for up to ~2 months, ISO weeks (Monday start) up to ~2 years, else months.
    """
    dated = [(d, r["label"]) for r in rows if (d := _day(r["date"])) and r["label"]]
    if not dated:
        return {"granularity": None, "buckets": [], "undated": len(rows)}
    first, last = min(d for d, _ in dated), max(d for d, _ in dated)
    span = (last - first).days
    if span <= 62:
        gran, key = "day", (lambda d: d)
    elif span <= 730:
        gran, key = "week", (lambda d: d - timedelta(days=d.weekday()))
    else:
        gran, key = "month", (lambda d: d.replace(day=1))

    counts: dict[date, Counter] = {}
    for d, label in dated:
        counts.setdefault(key(d), Counter())[label] += 1
    # include empty buckets so gaps show as gaps, not as joined bars
    buckets, cur = [], key(first)
    end = key(last)
    while cur <= end:
        c = counts.get(cur, Counter())
        buckets.append({"start": cur.isoformat(), "positive": c["positive"], "negative": c["negative"]})
        if gran == "day":
            cur += timedelta(days=1)
        elif gran == "week":
            cur += timedelta(weeks=1)
        else:
            cur = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
        if len(buckets) > 400:   # safety valve for extreme date ranges
            break
    return {"granularity": gran, "buckets": buckets, "undated": len(rows) - len(dated)}


def distinctive_words(rows: list[dict], top: int = TOP) -> dict:
    """Log-odds ratio z-scores (informative Dirichlet prior) for positive vs negative."""
    pos, neg = Counter(), Counter()
    for r in rows:
        if r["label"] == "positive":
            pos.update(r["tokens"])
        elif r["label"] == "negative":
            neg.update(r["tokens"])
    total = pos + neg
    n_all = sum(total.values())
    if not pos or not neg or n_all == 0:
        return {"positive": [], "negative": [], "available": False}
    n_p, n_n = sum(pos.values()), sum(neg.values())
    scored = []
    for w, c in total.items():
        if c < MIN_COUNT:
            continue
        a_w = PRIOR_MASS * c / n_all
        yp, yn = pos[w], neg[w]
        delta = math.log((yp + a_w) / (n_p + PRIOR_MASS - yp - a_w)) - math.log((yn + a_w) / (n_n + PRIOR_MASS - yn - a_w))
        var = 1 / (yp + a_w) + 1 / (yn + a_w)
        scored.append({"term": w, "z": round(delta / math.sqrt(var), 3), "positive_count": yp, "negative_count": yn})
    scored.sort(key=lambda x: x["z"])
    return {
        "positive": [s for s in reversed(scored) if s["z"] > 0][:top],
        "negative": [s for s in scored if s["z"] < 0][:top],
        "available": True,
    }


def topic_coverage(job, rows: list[dict]) -> dict | None:
    """LDA prevalence and LSA/LDA dominant counts within the filtered reviews."""
    if not job.topics:
        return None
    docs = job.topics["_docs"]
    index = {doc_id: i for i, doc_id in enumerate(docs["ids"])}
    idx = [index[r["id"]] for r in rows if r["id"] in index]
    lda_topics, lsa_topics = job.topics["lda"]["topics"], job.topics["lsa"]["topics"]

    def label(t):
        return ", ".join(w["term"] for w in t["words"][:3])

    if idx:
        theta = docs["lda_doc_topic"][idx]
        prevalence = theta.mean(axis=0)
        lda_dom = np.bincount(np.asarray(docs["lda_dominant"])[idx], minlength=len(lda_topics))
        lsa_dom = np.bincount(np.asarray(docs["lsa_dominant"])[idx], minlength=len(lsa_topics))
    else:
        prevalence = np.zeros(len(lda_topics))
        lda_dom = np.zeros(len(lda_topics), dtype=int)
        lsa_dom = np.zeros(len(lsa_topics), dtype=int)
    return {
        "reviews": len(idx),
        "lda": [
            {"topic": t["id"], "label": label(t), "prevalence": round(float(prevalence[i]), 5), "dominant_reviews": int(lda_dom[i])}
            for i, t in enumerate(lda_topics)
        ],
        "lsa": [
            {"topic": t["id"], "label": label(t), "dominant_reviews": int(lsa_dom[i])}
            for i, t in enumerate(lsa_topics)
        ],
    }


# --- Whole dashboard ------------------------------------------------------------------

def build_dashboard(job, sentiment: str | None = None, date_from: date | None = None, date_to: date | None = None) -> dict:
    rows = joined_rows(job)
    dates = sorted(d for r in rows if (d := _day(r["date"])))
    in_dates = apply_filters(rows, None, date_from, date_to)      # both sides, for comparisons
    filtered = apply_filters(in_dates, sentiment, None, None)

    pos = sum(1 for r in filtered if r["label"] == "positive")
    neg = sum(1 for r in filtered if r["label"] == "negative")
    freq = Counter(t for r in filtered for t in r["tokens"])
    token_lists = [r["tokens"] for r in filtered]
    pre = job.preprocessing["stats"]

    return {
        "filters": {
            "sentiment": sentiment,
            "date_from": date_from.isoformat() if date_from else None,
            "date_to": date_to.isoformat() if date_to else None,
        },
        "date_bounds": [dates[0].isoformat(), dates[-1].isoformat()] if dates else None,
        "totals": {
            "scraped": job.collected,
            "analysed": len(rows),
            "removed_in_preprocessing": pre["total_reviews"] - pre["kept"],
            "in_filter": len(filtered),
            "positive": pos,
            "negative": neg,
        },
        "time_series": time_series(filtered),
        "top_words": [{"term": w, "count": c} for w, c in freq.most_common(TOP)],
        "distinctive": distinctive_words(in_dates),
        "bigrams": top_ngrams(token_lists, 2, TOP),
        "trigrams": top_ngrams(token_lists, 3, TOP),
        "topics": topic_coverage(job, filtered),
        "topics_status": job.stages["topics"].status,
    }
