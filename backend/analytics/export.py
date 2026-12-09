"""
Downloads: CSV files for each stage's results and a Markdown summary report.

CSV formula injection
---------------------
Scraped text is untrusted. A review that starts with "=", "+", "-", "@", a tab
or a carriage return can be interpreted as a FORMULA when the CSV is opened in
Excel or Google Sheets (e.g. =HYPERLINK(...) or worse). Following OWASP's
guidance, any text cell starting with one of those characters is prefixed
with a single quote, which spreadsheets display as plain text.

Files are written as UTF-8 with a byte-order mark so Excel detects the encoding
and non-English characters display correctly.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone

import pandas as pd

FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
KINDS = ("raw", "cleaned", "sentiment", "topics", "report")


def safe_cell(value):
    if isinstance(value, str) and value.startswith(FORMULA_PREFIXES):
        return "'" + value
    return value


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    df = df.map(safe_cell) if not df.empty else df
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8-sig")


# --- CSV builders ----------------------------------------------------------------

def raw_csv(job) -> bytes:
    records = []
    for r in job.reviews:
        d = r.to_dict()
        extra = d.pop("extra") or {}
        records.append({**d, **{f"extra_{k}": v for k, v in extra.items()}})
    cols = ["id", "date", "language", "helpful_votes", "source_label", "rating", "source", "url", "text"]
    df = pd.DataFrame(records)
    ordered = [c for c in cols if c in df.columns] + [c for c in df.columns if c not in cols]
    return to_csv_bytes(df[ordered] if not df.empty else df)


def cleaned_csv(job) -> bytes:
    rows = [
        {
            "id": r["id"],
            "status": r["status"],
            "duplicate_of": r["duplicate_of"],
            "words_before": r["words_before"],
            "words_after": r["words_after"],
            "cleaned": r["cleaned"],
            "original": r["original"],
        }
        for r in job.preprocessing["rows"]
    ]
    return to_csv_bytes(pd.DataFrame(rows))


def sentiment_csv(job) -> bytes:
    originals = {r.id: r.text for r in job.reviews}
    docs = (job.topics or {}).get("_docs")
    lda = dict(zip(docs["ids"], docs["lda_dominant"])) if docs else {}
    lsa = dict(zip(docs["ids"], docs["lsa_dominant"])) if docs else {}
    rows = []
    for p in job.sentiment["predictions"]:
        rows.append(
            {
                "id": p["id"],
                "date": p["date"],
                "predicted_label": p["label"],
                "prob_positive": p["prob_positive"],
                "confidence": p["confidence"],
                "site_label": p["source_label"],
                "agrees_with_site": (p["source_label"] == p["label"]) if p["source_label"] else None,
                "lda_topic": (lda[p["id"]] + 1) if p["id"] in lda else None,   # 1-based, as in the UI
                "lsa_topic": (lsa[p["id"]] + 1) if p["id"] in lsa else None,
                "text_seen_by_model": p["model_text"],
                "original": originals.get(p["id"], ""),
            }
        )
    return to_csv_bytes(pd.DataFrame(rows))


def topics_csv(job) -> bytes:
    """Long format: one row per (method, topic, word)."""
    rows = []
    for method in ("lda", "lsa"):
        for n, t in enumerate(job.topics[method]["topics"], 1):
            base = {
                "method": method.upper(),
                "topic": n,
                "topic_label": ", ".join(w["term"] for w in t["words"][:3]),
                "importance": t.get("prevalence", t.get("importance")),
                "coherence_umass": t.get("coherence"),
                "main_topic_of_reviews": t["dominant_reviews"],
            }
            for rank, w in enumerate(t["words"], 1):
                rows.append({**base, "rank": rank, "term": w["term"], "weight": w["weight"]})
    return to_csv_bytes(pd.DataFrame(rows))


# --- Markdown report ------------------------------------------------------------------

def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def report_md(job, card: dict | None) -> bytes:
    pre = job.preprocessing["stats"]
    rep = job.representation
    sen = job.sentiment
    top = job.topics
    s = job.summary
    lines = [
        f"# ReviewScope analysis report",
        "",
        f"- **Source:** {s.get('name') or job.label}",
        f"- **URL:** {job.url}",
        f"- **Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- **Analysis id:** {job.id}",
        "",
        "## 1. Data collection",
        "",
        f"- Reviews collected: **{job.collected:,}** from {s.get('pages', job.pages)} page(s)"
        + (f"; Steam lists {s['total_reviews']:,} in total ({s.get('review_score_desc')})" if s.get("total_reviews") else ""),
        f"- Duplicates removed while scraping: {s.get('duplicates_removed', 0)}",
    ]
    if s.get("date_range"):
        lines.append(f"- Written between {s['date_range'][0][:10]} and {s['date_range'][1][:10]}")
    lines += [
        "",
        "## 2. Preprocessing",
        "",
        f"- Options: {', '.join(f'{k}={v}' for k, v in job.preprocessing['options'].items())}",
        f"- Reviews kept: **{pre['kept']:,} of {pre['total_reviews']:,}** ({pre['removed_duplicate']} duplicate, {pre['removed_empty']} empty)",
        f"- Words: {pre['words_before']:,} → {pre['words_after']:,}; vocabulary {pre['vocab_before']:,} → {pre['vocab_after']:,}",
        f"- Negation words kept: {pre['negations_kept']:,}",
    ]
    if rep:
        lines += [
            "",
            "## 3. Text representation",
            "",
            f"- Document-term matrix: {rep['shape'][0]:,} × {rep['shape'][1]:,}, {_pct(rep['sparsity'])} zeros",
            f"- Most frequent words: {', '.join(t['term'] for t in rep['bow_top'][:10])}",
            f"- Highest mean TF-IDF: {', '.join(t['term'] for t in rep['tfidf_top'][:10])}",
            f"- Top bigrams: {', '.join(b['ngram'] for b in rep['bigrams'][:8])}",
        ]
    if sen:
        sm = sen["summary"]
        lines += ["", "## 4. Sentiment classification", ""]
        if card:
            tm = card["test_metrics"]
            lines += [
                f"**Model test performance** ({card['model']}, trained on {card['dataset']['name']}; "
                f"{card['split']['test']} held-out test reviews):",
                "",
                "| Metric | Score |",
                "|---|---|",
                f"| Accuracy | {_pct(tm['accuracy'])} (baseline {_pct(tm['majority_baseline'])}) |",
                f"| Precision (macro) | {_pct(tm['macro']['precision'])} |",
                f"| Recall (macro) | {_pct(tm['macro']['recall'])} |",
                f"| F1 (macro) | {_pct(tm['macro']['f1'])} |",
                "",
                f"Confusion matrix (rows actual, columns predicted; positive, negative): {tm['confusion_matrix']['matrix']}",
                "",
            ]
        lines += [
            f"**Predictions on the collected reviews** (no ground truth): "
            f"{sm['positive']:,} positive ({sm['positive_pct']}%), {sm['negative']:,} negative ({sm['negative_pct']}%).",
            "",
        ]
        ag = sen.get("agreement")
        if ag:
            lines += [
                f"**Agreement with reviewers' own verdicts** ({sen['labelled_reviews']:,} labelled reviews, a separate evaluation): "
                f"accuracy {_pct(ag['accuracy'])} vs baseline {_pct(ag['majority_baseline'])}, macro F1 {_pct(ag['macro']['f1'])}.",
                "",
            ]
    if top:
        lines += ["## 5. Topic modelling (unsupervised)", ""]
        lines += [f"Settings: {top['n_topics_used']} topics, ignored words: {', '.join(top['options']['ignore_words']) or 'none'}.", ""]
        lines += ["**LDA** (prevalence = average share of review content; UMass coherence closer to 0 is better):", ""]
        for n, t in enumerate(top["lda"]["topics"], 1):
            lines.append(f"{n}. {', '.join(w['term'] for w in t['words'][:8])}: {_pct(t['prevalence'])}, coherence {t['coherence']}")
        lines += ["", "**LSA** (importance = share of σ²):", ""]
        for n, t in enumerate(top["lsa"]["topics"], 1):
            lines.append(f"{n}. {', '.join(w['term'] for w in t['words'][:8])}: {_pct(t['importance'])}")
        lines.append("")
    lines += [
        "## Notes",
        "",
        "- Sentiment labels are predictions by a model trained on film reviews; expect domain shift on other review types.",
        "- LSA and LDA are unsupervised and do not measure sentiment.",
        "- Site labels (e.g. Steam's thumbs up/down) were used only for the separate agreement check, never as predictions.",
        "",
    ]
    return "\n".join(lines).encode("utf-8")
