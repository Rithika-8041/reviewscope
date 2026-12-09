"""
ReviewScope API — FastAPI entry point.

Run locally:
    uvicorn main:app --reload --port 8000
Interactive API docs are then at http://localhost:8000/docs

Endpoints so far:
    GET  /health                     liveness check (Render pings this)
    GET  /api/capabilities           which stages/sources this server supports
    POST /api/validate-url           validate + classify a URL (SSRF-safe)
    POST /api/jobs                   start a scraping job (Phase 2)
    GET  /api/jobs/{id}              job status and progress (Phase 2)
    POST /api/jobs/{id}/cancel       stop a running job (Phase 2)
    GET  /api/jobs/{id}/reviews      collected reviews, paginated (Phase 2)
    GET  /api/jobs/{id}/preprocessing           stats + corpus step counts (Phase 3)
    GET  /api/jobs/{id}/preprocessing/rows      original vs cleaned, paginated (Phase 3)
    GET  /api/jobs/{id}/preprocessing/trace/{review_id}   one review, step by step (Phase 3)
    POST /api/jobs/{id}/preprocess              re-run with different options (Phase 3)
    GET  /api/jobs/{id}/representation          BoW, TF-IDF, matrix sample, n-grams (Phase 4)
    GET  /api/jobs/{id}/representation/vocabulary   searchable vocabulary (Phase 4)
    GET  /api/jobs/{id}/representation/doc/{review_id}   one review's TF-IDF vector (Phase 4)
    GET  /api/jobs/{id}/representation/next?word=not     bigram language model (Phase 4)
    GET  /api/model                             the classifier's model card and TEST metrics (Phase 5)
    GET  /api/jobs/{id}/sentiment               predictions summary + agreement with site labels (Phase 5)
    GET  /api/jobs/{id}/sentiment/reviews       per-review predictions (Phase 5)
    GET  /api/jobs/{id}/sentiment/explain/{review_id}   why the model chose that label (Phase 5)
    POST /api/jobs/{id}/sentiment               re-run classification (Phase 5)
    GET  /api/jobs/{id}/topics                  LSA and LDA topics (Phase 6)
    POST /api/jobs/{id}/topics                  re-run with another k / ignored words (Phase 6)
    GET  /api/jobs/{id}/dashboard               filtered analytics for the dashboard (Phase 7)
    GET  /api/jobs/{id}/export/{kind}           CSV / Markdown downloads (Phase 7)

Later phases add the NLP endpoints (see docs/ARCHITECTURE.md, "API contract").
"""

from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware

from analytics import export as exporter
from analytics.dashboard import build_dashboard
from config import get_settings
from jobs import JobBusy, TooManyJobs, store
from models.predict import explain, load_model
from nlp.language_model import next_word_distribution
from nlp.text_representation import doc_vector
from preprocessing.text_cleaner import CleanOptions, trace_review
from topic_modeling import TopicOptions
from schemas import (
    Capabilities,
    CleanedPage,
    Dashboard,
    TopicOptionsBody,
    TopicsResult,
    Explanation,
    ModelCard,
    PredictionPage,
    SentimentSummary,
    DocVector,
    NextWordDistribution,
    RepresentationSummary,
    VocabularyPage,
    PreprocessOptions,
    PreprocessSummary,
    ReviewTrace,
    CreateJobRequest,
    JobStatus,
    ReviewsPage,
    HealthResponse,
    Limits,
    SourceInfo,
    UnsupportedSite,
    ValidateUrlRequest,
    ValidateUrlResponse,
)
from scraper.url_guard import UNSUPPORTED_SITES, UrlRejected, check_url

VERSION = "0.7.0"

# Which pipeline stages are implemented on this server. Each phase flips its
# stage to True once it is built and tested, and the frontend reads this.
STAGES = {
    "url_validation": True,
    "scraping": True,
    "preprocessing": True,
    "representation": True,
    "sentiment": True,
    "topics": True,
    "export": True,
}

settings = get_settings()

app = FastAPI(
    title="ReviewScope API",
    version=VERSION,
    description="Web scraping, sentiment analysis and topic modelling for online reviews.",
)

# CORS: the browser only lets the Vercel frontend call this API if the API says
# that origin is allowed. Origins come from the ALLOWED_ORIGINS env variable.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins,
    allow_origin_regex=settings.allowed_origin_regex,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=VERSION)


@app.get("/api/capabilities", response_model=Capabilities, tags=["system"])
def capabilities() -> Capabilities:
    # Deduplicate site names (several patterns can share one display name).
    seen: dict[str, str] = {}
    for _pattern, name, reason in UNSUPPORTED_SITES:
        seen.setdefault(name, reason)

    return Capabilities(
        version=VERSION,
        stages=STAGES,
        sources=[
            SourceInfo(
                id="steam",
                name="Steam games",
                status="supported",
                description="Any game's store or community page. Reviews are collected through Steam's public review API, with cursor-based pagination.",
                example="https://store.steampowered.com/app/1245620/ELDEN_RING/",
            ),
            SourceInfo(
                id="generic",
                name="Static review pages",
                status="best_effort",
                description="Public pages whose reviews are in the HTML itself. Pages that load reviews with JavaScript, or need a login, won't work.",
            ),
        ],
        unsupported=[UnsupportedSite(name=n, reason=r) for n, r in seen.items()],
        limits=Limits(
            max_reviews=settings.max_reviews_limit,
            default_reviews=settings.default_reviews,
            min_topics=2,
            max_topics=10,
        ),
    )


@app.post("/api/validate-url", response_model=ValidateUrlResponse, tags=["scraping"])
def validate_url(body: ValidateUrlRequest) -> ValidateUrlResponse:
    """
    Check a URL before any scraping happens. Always returns 200: whether the URL
    is acceptable is the *answer*, not a server error.
    """
    try:
        result = check_url(body.url)
    except UrlRejected as exc:
        return ValidateUrlResponse(ok=False, error_code=exc.code, message=exc.message)
    return ValidateUrlResponse(
        ok=True,
        source=result.source,
        normalized_url=result.normalized_url,
        host=result.host,
        label=result.label,
        app_id=result.app_id,
        notes=result.notes,
    )


# --- Phase 2: scraping jobs ---------------------------------------------------------

def _get_job_or_404(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "job_not_found", "message": "That analysis no longer exists. Jobs are kept in memory and expire, or the server restarted."},
        )
    return job


@app.post("/api/jobs", response_model=JobStatus, status_code=202, tags=["scraping"])
def create_job(body: CreateJobRequest) -> dict:
    """
    Validate the URL and start collecting reviews in the background.
    Returns at once with the job's id; poll GET /api/jobs/{id} for progress.
    """
    try:
        check = check_url(body.url)
    except UrlRejected as exc:
        raise HTTPException(status_code=422, detail={"code": exc.code, "message": exc.message})

    max_reviews = min(body.max_reviews, settings.max_reviews_limit)
    try:
        job = store.create(check, max_reviews, body.language)
    except TooManyJobs:
        raise HTTPException(
            status_code=429,
            detail={"code": "busy", "message": "The server is already running the maximum number of analyses. Try again in a minute."},
        )
    return job.public()


@app.get("/api/jobs/{job_id}", response_model=JobStatus, tags=["scraping"])
def get_job(job_id: str) -> dict:
    return _get_job_or_404(job_id).public()


@app.post("/api/jobs/{job_id}/cancel", response_model=JobStatus, tags=["scraping"])
def cancel_job(job_id: str) -> dict:
    """Stop collecting reviews. The remaining stages still run on what was collected."""
    _get_job_or_404(job_id)
    return store.cancel(job_id).public()


@app.get("/api/jobs/{job_id}/reviews", response_model=ReviewsPage, tags=["scraping"])
def get_reviews(
    job_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(25, ge=1, le=200),
    q: str | None = Query(None, max_length=200, description="Case-insensitive text search"),
    label: Literal["positive", "negative", "none"] | None = Query(None, description="Filter by the site's own label"),
    sort: Literal["newest", "oldest", "helpful"] = "newest",
) -> dict:
    job = _get_job_or_404(job_id)
    items = list(job.reviews)
    if q:
        needle = q.lower()
        items = [r for r in items if needle in r.text.lower()]
    if label:
        want = None if label == "none" else label
        items = [r for r in items if r.source_label == want]
    if sort == "helpful":
        items.sort(key=lambda r: r.helpful_votes or 0, reverse=True)
    else:
        items.sort(key=lambda r: r.date or "", reverse=(sort == "newest"))
    page = items[offset : offset + limit]
    return {
        "total": len(items),
        "collected": len(job.reviews),
        "offset": offset,
        "limit": limit,
        "items": [r.to_dict() for r in page],
    }


# --- Phase 3: preprocessing -----------------------------------------------------------

def _preprocessing_or_409(job_id: str) -> dict:
    job = _get_job_or_404(job_id)
    if job.preprocessing is None:
        raise HTTPException(
            status_code=409,
            detail={"code": "not_ready", "message": "Preprocessing hasn't finished for this analysis yet."},
        )
    return job.preprocessing


@app.get("/api/jobs/{job_id}/preprocessing", response_model=PreprocessSummary, tags=["preprocessing"])
def get_preprocessing(job_id: str) -> dict:
    result = _preprocessing_or_409(job_id)
    return {"options": result["options"], "stats": result["stats"], "steps": result["steps"]}


@app.get("/api/jobs/{job_id}/preprocessing/rows", response_model=CleanedPage, tags=["preprocessing"])
def get_cleaned_rows(
    job_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=200),
    status: Literal["all", "kept", "removed"] = "all",
    q: str | None = Query(None, max_length=200, description="Search original or cleaned text"),
) -> dict:
    rows = _preprocessing_or_409(job_id)["rows"]
    if status == "kept":
        rows = [r for r in rows if r["status"] == "kept"]
    elif status == "removed":
        rows = [r for r in rows if r["status"] != "kept"]
    if q:
        needle = q.lower()
        rows = [r for r in rows if needle in r["original"].lower() or needle in r["cleaned"]]
    return {"total": len(rows), "offset": offset, "limit": limit, "items": rows[offset : offset + limit]}


@app.get("/api/jobs/{job_id}/preprocessing/trace/{review_id}", response_model=ReviewTrace, tags=["preprocessing"])
def get_trace(job_id: str, review_id: str) -> dict:
    """Re-run the cleaning steps on one review and return every intermediate result."""
    job = _get_job_or_404(job_id)
    result = _preprocessing_or_409(job_id)
    review = next((r for r in job.reviews if r.id == review_id), None)
    if review is None:
        raise HTTPException(status_code=404, detail={"code": "review_not_found", "message": "No review with that id in this analysis."})
    opts = CleanOptions(**result["options"])
    return {"id": review_id, "options": result["options"], "steps": trace_review(review.text, opts)}


@app.post("/api/jobs/{job_id}/preprocess", response_model=JobStatus, status_code=202, tags=["preprocessing"])
def rerun_preprocessing(job_id: str, body: PreprocessOptions) -> dict:
    """Re-run preprocessing with different options (runs in the background; poll the job)."""
    job = _get_job_or_404(job_id)
    if not job.reviews:
        raise HTTPException(status_code=409, detail={"code": "no_reviews", "message": "This analysis has no reviews to preprocess."})
    try:
        return store.rerun_preprocessing(job_id, CleanOptions(**body.model_dump())).public()
    except JobBusy:
        raise HTTPException(
            status_code=409,
            detail={"code": "busy", "message": "This analysis is still running. Wait for it to finish, then re-run preprocessing."},
        )


# --- Phase 4: text representation -----------------------------------------------------

def _representation_or_409(job_id: str) -> dict:
    job = _get_job_or_404(job_id)
    if job.representation is None:
        raise HTTPException(
            status_code=409,
            detail={"code": "not_ready", "message": "The document-term matrices haven't been built for this analysis yet."},
        )
    return job.representation


@app.get("/api/jobs/{job_id}/representation", response_model=RepresentationSummary, tags=["text mining"])
def get_representation(job_id: str) -> dict:
    rep = _representation_or_409(job_id)
    return {k: v for k, v in rep.items() if k not in ("_fitted", "vocabulary")}


@app.get("/api/jobs/{job_id}/representation/vocabulary", response_model=VocabularyPage, tags=["text mining"])
def get_vocabulary(
    job_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
    q: str | None = Query(None, max_length=100),
    sort: Literal["count", "alpha", "idf_high", "idf_low"] = "count",
) -> dict:
    items = _representation_or_409(job_id)["vocabulary"]
    if q:
        needle = q.lower().strip()
        items = [t for t in items if needle in t["term"]]
    if sort == "alpha":
        items = sorted(items, key=lambda t: t["term"])
    elif sort == "idf_high":
        items = sorted(items, key=lambda t: (-t["idf"], t["term"]))
    elif sort == "idf_low":
        items = sorted(items, key=lambda t: (t["idf"], t["term"]))
    return {"total": len(items), "offset": offset, "limit": limit, "items": items[offset : offset + limit]}


@app.get("/api/jobs/{job_id}/representation/doc/{review_id}", response_model=DocVector, tags=["text mining"])
def get_doc_vector(job_id: str, review_id: str) -> dict:
    vec = doc_vector(_representation_or_409(job_id)["_fitted"], review_id)
    if vec is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "review_not_found", "message": "That review isn't in the matrix (it may have been removed in preprocessing)."},
        )
    return vec


@app.get("/api/jobs/{job_id}/representation/next", response_model=NextWordDistribution, tags=["text mining"])
def get_next_words(job_id: str, word: str = Query(..., min_length=1, max_length=60)) -> dict:
    fitted = _representation_or_409(job_id)["_fitted"]
    return next_word_distribution(fitted["unigrams"], fitted["bigrams"], word.strip().lower())


# --- Phase 5: sentiment classification ---------------------------------------------

@app.get("/api/model", response_model=ModelCard, tags=["sentiment"])
def get_model_card() -> dict:
    """
    The classifier's MODEL TEST performance (on held-out movie reviews), its
    training setup and the words it learned. Independent of any scraped data.
    """
    _, card = load_model()
    return card


def _sentiment_or_409(job_id: str) -> dict:
    job = _get_job_or_404(job_id)
    if job.sentiment is None:
        raise HTTPException(status_code=409, detail={"code": "not_ready", "message": "Sentiment hasn't been classified for this analysis yet."})
    return job.sentiment


@app.get("/api/jobs/{job_id}/sentiment", response_model=SentimentSummary, tags=["sentiment"])
def get_sentiment(job_id: str) -> dict:
    """Predictions on the SCRAPED reviews, plus (separately) agreement with the site's own labels."""
    result = _sentiment_or_409(job_id)
    return {k: v for k, v in result.items() if k != "predictions"}


@app.get("/api/jobs/{job_id}/sentiment/reviews", response_model=PredictionPage, tags=["sentiment"])
def get_predictions(
    job_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=200),
    label: Literal["positive", "negative"] | None = None,
    agreement: Literal["agree", "disagree", "unlabelled"] | None = None,
    q: str | None = Query(None, max_length=200),
    sort: Literal["confident", "uncertain", "newest", "oldest"] = "confident",
    date_from: date | None = None,
    date_to: date | None = None,
    lda_topic: int | None = Query(None, ge=0, description="0-based dominant LDA topic"),
) -> dict:
    job = _get_job_or_404(job_id)
    preds = _sentiment_or_409(job_id)["predictions"]
    originals = {r.id: r.text for r in job.reviews}
    docs = (job.topics or {}).get("_docs")
    topic_of = dict(zip(docs["ids"], docs["lda_dominant"])) if docs else {}
    items = [{**p, "lda_topic": topic_of.get(p["id"])} for p in preds]
    if date_from or date_to:
        def in_range(p):
            d = p["date"][:10] if p["date"] else None
            return d is not None and (not date_from or d >= date_from.isoformat()) and (not date_to or d <= date_to.isoformat())

        items = [p for p in items if in_range(p)]
    if lda_topic is not None:
        items = [p for p in items if p["lda_topic"] == lda_topic]
    if label:
        items = [p for p in items if p["label"] == label]
    if agreement == "agree":
        items = [p for p in items if p["source_label"] and p["source_label"] == p["label"]]
    elif agreement == "disagree":
        items = [p for p in items if p["source_label"] and p["source_label"] != p["label"]]
    elif agreement == "unlabelled":
        items = [p for p in items if not p["source_label"]]
    if q:
        needle = q.lower()
        items = [p for p in items if needle in originals.get(p["id"], "").lower()]
    if sort == "confident":
        items = sorted(items, key=lambda p: -p["confidence"])
    elif sort == "uncertain":
        items = sorted(items, key=lambda p: p["confidence"])
    else:
        items = sorted(items, key=lambda p: p["date"] or "", reverse=(sort == "newest"))
    page = [{**p, "original": originals.get(p["id"], "")} for p in items[offset : offset + limit]]
    return {"total": len(items), "offset": offset, "limit": limit, "items": page}


@app.get("/api/jobs/{job_id}/sentiment/explain/{review_id}", response_model=Explanation, tags=["sentiment"])
def explain_prediction(job_id: str, review_id: str) -> dict:
    preds = _sentiment_or_409(job_id)["predictions"]
    pred = next((p for p in preds if p["id"] == review_id), None)
    if pred is None:
        raise HTTPException(status_code=404, detail={"code": "review_not_found", "message": "No prediction for that review."})
    return {"id": review_id, **explain(pred["model_text"])}


@app.post("/api/jobs/{job_id}/sentiment", response_model=JobStatus, status_code=202, tags=["sentiment"])
def rerun_sentiment(job_id: str) -> dict:
    """Re-run classification (e.g. after retraining the model). Runs in the background."""
    job = _get_job_or_404(job_id)
    if job.preprocessing is None:
        raise HTTPException(status_code=409, detail={"code": "not_ready", "message": "Preprocessing must finish first."})
    try:
        return store.rerun(job_id, "sentiment").public()
    except JobBusy:
        raise HTTPException(status_code=409, detail={"code": "busy", "message": "This analysis is still running."})


# --- Phase 6: topic modelling ------------------------------------------------------------

@app.get("/api/jobs/{job_id}/topics", response_model=TopicsResult, tags=["topics"])
def get_topics(job_id: str) -> dict:
    """LSA and LDA topics. Unsupervised: these describe themes, not sentiment."""
    job = _get_job_or_404(job_id)
    if job.topics is None:
        stage = job.stages["topics"]
        if stage.status == "skipped":
            raise HTTPException(status_code=409, detail={"code": "skipped", "message": stage.note})
        raise HTTPException(status_code=409, detail={"code": "not_ready", "message": "Topics haven't been modelled for this analysis yet."})
    return job.topics


@app.post("/api/jobs/{job_id}/topics", response_model=JobStatus, status_code=202, tags=["topics"])
def rerun_topics(job_id: str, body: TopicOptionsBody) -> dict:
    """Re-run LSA and LDA with a different number of topics and/or extra words to ignore."""
    job = _get_job_or_404(job_id)
    if job.preprocessing is None:
        raise HTTPException(status_code=409, detail={"code": "not_ready", "message": "Preprocessing must finish first."})
    ignore = tuple(sorted({w.strip().lower() for w in body.ignore_words if w.strip()}))
    try:
        return store.rerun(job_id, "topics", topic_options=TopicOptions(n_topics=body.n_topics, ignore_words=ignore)).public()
    except JobBusy:
        raise HTTPException(status_code=409, detail={"code": "busy", "message": "This analysis is still running."})


# --- Phase 7: dashboard and exports --------------------------------------------------

@app.get("/api/jobs/{job_id}/dashboard", response_model=Dashboard, tags=["dashboard"])
def get_dashboard(
    job_id: str,
    sentiment: Literal["positive", "negative"] | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
) -> dict:
    """
    Everything the dashboard charts, for the given filters. `sentiment` filters by
    the model's PREDICTED label; dates are inclusive (YYYY-MM-DD).
    """
    job = _get_job_or_404(job_id)
    if job.sentiment is None or job.busy:
        raise HTTPException(status_code=409, detail={"code": "not_ready", "message": "The dashboard is available once the analysis has finished."})
    if date_from and date_to and date_from > date_to:
        raise HTTPException(status_code=422, detail={"code": "bad_dates", "message": "The start date is after the end date."})
    return build_dashboard(job, sentiment, date_from, date_to)


EXPORTS = {
    # kind: (stage needed, filename suffix, media type, builder)
    "raw": ("scraping", "reviews-raw.csv", "text/csv", lambda job: exporter.raw_csv(job)),
    "cleaned": ("preprocessing", "reviews-cleaned.csv", "text/csv", lambda job: exporter.cleaned_csv(job)),
    "sentiment": ("sentiment", "sentiment-predictions.csv", "text/csv", lambda job: exporter.sentiment_csv(job)),
    "topics": ("topics", "topics.csv", "text/csv", lambda job: exporter.topics_csv(job)),
    "report": ("sentiment", "report.md", "text/markdown", None),
}


@app.get("/api/jobs/{job_id}/export/{kind}", tags=["dashboard"], responses={200: {"content": {"text/csv": {}, "text/markdown": {}}}})
def export(job_id: str, kind: Literal["raw", "cleaned", "sentiment", "topics", "report"]) -> Response:
    """Download results as CSV (UTF-8 with BOM, formula-injection safe) or a Markdown report."""
    job = _get_job_or_404(job_id)
    stage, suffix, media, builder = EXPORTS[kind]
    available = {
        "scraping": bool(job.reviews),
        "preprocessing": job.preprocessing is not None,
        "sentiment": job.sentiment is not None,
        "topics": job.topics is not None,
    }[stage]
    if not available or (job.busy and kind != "raw"):
        raise HTTPException(status_code=409, detail={"code": "not_ready", "message": f"The {stage} step hasn't finished for this analysis."})
    if kind == "report":
        card = load_model()[1] if job.sentiment else None
        body = exporter.report_md(job, card)
    else:
        body = builder(job)
    filename = f"reviewscope-{job.id}-{suffix}"
    return Response(
        content=body,
        media_type=f"{media}; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
