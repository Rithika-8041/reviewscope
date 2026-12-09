"""
Background jobs: run the analysis pipeline without blocking an HTTP request.

Why jobs?
---------
Collecting 1,000 Steam reviews means 10+ requests with polite pauses between
them, then the NLP stages; together that takes tens of seconds. Holding one HTTP
request open that long is fragile (proxies and browsers time out) and gives no
progress. Instead:

    POST /api/jobs           -> creates a job, starts it on a worker thread,
                                returns the job id immediately (202 Accepted)
    GET  /api/jobs/{id}      -> the browser polls this for status and progress
    GET  /api/jobs/{id}/...  -> each stage's results, once available

Pipeline
--------
A job runs its stages in order (PIPELINE). Each stage records its own status
and timings, so the UI can show which steps are done. Re-running a stage
(e.g. preprocessing with new options) re-runs every stage after it, so later
results never describe stale data.

If the user stops collecting early, the pipeline still runs on the reviews
gathered so far: a partial dataset is still worth analysing.

Storage is an in-memory dict guarded by a lock. That suits a single-instance
deployment such as Render's free tier; the trade-off is that a restart clears
all jobs (documented as a limitation).
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Literal

from config import get_settings
from evaluation.metrics import classification_metrics
from models.predict import load_model, predict_rows, summarise
from nlp.text_representation import build_representation
from topic_modeling import TopicError, TopicOptions, run_topic_models
from preprocessing.text_cleaner import CleanOptions, preprocess_corpus
from scraper.errors import ScrapeError
from scraper.generic_scraper import scrape_generic
from scraper.models import Review
from scraper.steam_scraper import scrape_steam
from scraper.url_guard import UrlCheck

Status = Literal["queued", "running", "completed", "failed"]
StageStatus = Literal["pending", "running", "completed", "stopped", "failed", "skipped"]

PIPELINE = ["scraping", "preprocessing", "representation", "sentiment", "topics"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StageError(Exception):
    """A stage failed in an expected way; `message` is shown to the user."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class StageSkipped(StageError):
    """
    The stage can't run on this data (e.g. too few reviews for topic modelling),
    but that doesn't invalidate the rest of the analysis: it is marked skipped,
    with the reason, and the job still completes.
    """


@dataclass
class Stage:
    name: str
    status: StageStatus = "pending"
    started_at: str | None = None
    finished_at: str | None = None
    duration_ms: int | None = None
    note: str | None = None          # e.g. why a stage was skipped

    def public(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": self.duration_ms,
            "note": self.note,
        }


@dataclass
class Job:
    id: str
    url: str
    source: str
    label: str
    target: int
    language: str
    status: Status = "queued"
    stage: str = "scraping"
    collected: int = 0
    pages: int = 0
    message: str = "Waiting to start"
    error: dict | None = None
    summary: dict = field(default_factory=dict)
    log: list[dict] = field(default_factory=list)
    stages: dict[str, Stage] = field(default_factory=lambda: {name: Stage(name) for name in PIPELINE})
    created_at: str = field(default_factory=_now)
    started_at: str | None = None
    finished_at: str | None = None
    reviews: list[Review] = field(default_factory=list)
    # Stage results
    preprocessing: dict | None = None
    representation: dict | None = None
    sentiment: dict | None = None
    topics: dict | None = None
    topic_options: TopicOptions = field(default_factory=TopicOptions)
    cancel_requested: bool = False
    _created_ts: float = field(default_factory=time.time)

    @property
    def busy(self) -> bool:
        return self.status in ("queued", "running")

    def public(self) -> dict:
        """Everything the status endpoint returns (stage results are served separately)."""
        return {
            "id": self.id,
            "url": self.url,
            "source": self.source,
            "label": self.label,
            "target": self.target,
            "language": self.language,
            "status": self.status,
            "stage": self.stage,
            "stages": [self.stages[name].public() for name in PIPELINE],
            "collected": self.collected,
            "pages": self.pages,
            "message": self.message,
            "error": self.error,
            "summary": self.summary,
            "log": self.log[-40:],
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


def _describe(reviews: list[Review]) -> dict:
    """Quick facts about the collected set, shown on the Collect page."""
    labels = {"positive": 0, "negative": 0, "none": 0}
    for r in reviews:
        labels[r.source_label or "none"] += 1
    dates = sorted(r.date for r in reviews if r.date)
    words = [len(r.text.split()) for r in reviews]
    return {
        "source_label_counts": labels,
        "date_range": [dates[0], dates[-1]] if dates else None,
        "avg_words": round(sum(words) / len(words), 1) if words else 0,
    }


class TooManyJobs(Exception):
    pass


class JobBusy(Exception):
    """Raised when re-running a stage while the job is still working."""


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=get_settings().max_running_jobs, thread_name_prefix="job")

    # -- creation & lookup -------------------------------------------------------

    def create(self, check: UrlCheck, max_reviews: int, language: str) -> Job:
        settings = get_settings()
        with self._lock:
            self._evict_locked()
            active = sum(1 for j in self._jobs.values() if j.busy)
            if active >= settings.max_running_jobs:
                raise TooManyJobs()
            job = Job(
                id=uuid.uuid4().hex[:12],
                url=check.normalized_url,
                source=check.source,
                label=check.label,
                target=max_reviews,
                language=language,
            )
            job.summary["app_id"] = check.app_id
            self._jobs[job.id] = job
        self._executor.submit(self._run_pipeline, job.id, check)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> Job | None:
        """Stop collecting. Later stages still run on what was collected."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job and job.busy and job.stage == "scraping":
                job.cancel_requested = True
                self._log_locked(job, "Stop requested; analysing the reviews collected so far")
            return job

    def rerun(
        self,
        job_id: str,
        first_stage: str,
        opts: CleanOptions | None = None,
        topic_options: TopicOptions | None = None,
    ) -> Job:
        """
        Re-run `first_stage` and every stage after it. `opts` is only used when
        re-running preprocessing; otherwise the job's current options are kept.
        `topic_options` replaces the topic-modelling settings (k, ignored words).
        """
        with self._lock:
            job = self._jobs[job_id]
            if job.busy:
                raise JobBusy()
            if topic_options is not None:
                job.topic_options = topic_options
            idx = PIPELINE.index(first_stage)
            for name in PIPELINE[idx:]:
                job.stages[name] = Stage(name)
                # Clear results so nothing stale is served mid-run.
                if name != "scraping":
                    setattr(job, name, None)
            job.status = "queued"
            job.error = None
            job.finished_at = None
            self._log_locked(job, f"Re-running from {first_stage}")
        if opts is None and first_stage != "preprocessing":
            opts = CleanOptions(**job.preprocessing["options"]) if job.preprocessing else CleanOptions()
        self._executor.submit(self._run_from, job_id, first_stage, opts or CleanOptions())
        return job

    def rerun_preprocessing(self, job_id: str, opts: CleanOptions) -> Job:
        return self.rerun(job_id, "preprocessing", opts)

    # -- internals -----------------------------------------------------------------

    def _log_locked(self, job: Job, message: str) -> None:
        job.message = message
        job.log.append({"at": _now(), "message": message})

    def _update(self, job_id: str, **changes) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            message = changes.pop("message", None)
            for k, v in changes.items():
                setattr(job, k, v)
            if message:
                self._log_locked(job, message)

    def _evict_locked(self) -> None:
        """Drop expired finished jobs, then the oldest finished ones beyond the cap."""
        settings = get_settings()
        cutoff = time.time() - settings.job_ttl_minutes * 60
        for j in [j for j in self._jobs.values() if not j.busy and j._created_ts < cutoff]:
            self._jobs.pop(j.id, None)
        finished = sorted((j for j in self._jobs.values() if not j.busy), key=lambda j: j._created_ts)
        while len(self._jobs) > settings.max_stored_jobs and finished:
            self._jobs.pop(finished.pop(0).id, None)

    def _run_stage(self, job: Job, name: str, fn: Callable[[], str | None]) -> bool:
        """
        Run one stage, recording status and timing. `fn` returns an optional
        completion message, or raises StageError / ScrapeError.
        Returns True if the pipeline may continue.
        """
        stage = job.stages[name]
        t0 = time.perf_counter()
        with self._lock:
            job.status = "running"
            job.stage = name
            stage.status = "running"
            stage.started_at = _now()
        try:
            done_message = fn()
        except StageSkipped as exc:
            with self._lock:
                stage.status = "skipped"
                stage.note = exc.message
                stage.finished_at = _now()
                stage.duration_ms = int((time.perf_counter() - t0) * 1000)
                self._log_locked(job, f"Skipped {name}: {exc.message}")
            return True
        except (StageError, ScrapeError) as exc:
            code, message = exc.code, exc.message
        except Exception as exc:  # never leave a job stuck in "running"
            code, message = "internal_error", f"An unexpected error stopped the {name} step ({type(exc).__name__})."
        else:
            with self._lock:
                stage.status = "stopped" if (name == "scraping" and job.cancel_requested) else "completed"
                stage.finished_at = _now()
                stage.duration_ms = int((time.perf_counter() - t0) * 1000)
                if done_message:
                    self._log_locked(job, done_message)
            return True

        with self._lock:
            stage.status = "failed"
            stage.finished_at = _now()
            stage.duration_ms = int((time.perf_counter() - t0) * 1000)
            job.status = "failed"
            job.error = {"code": code, "message": message, "stage": name}
            job.finished_at = _now()
            self._log_locked(job, f"Failed: {message}")
        return False

    def _finish(self, job: Job) -> None:
        with self._lock:
            job.status = "completed"
            job.finished_at = _now()
            self._log_locked(job, "Analysis complete")

    # -- stages ---------------------------------------------------------------------

    def _scrape(self, job: Job, check: UrlCheck) -> str:
        job_id = job.id

        def progress(collected: int, pages: int, message: str) -> None:
            self._update(job_id, collected=collected, pages=pages, message=message)

        def should_stop() -> bool:
            return job.cancel_requested

        def on_summary(partial: dict) -> None:
            with self._lock:
                job.summary.update(partial)

        if check.source == "steam":
            reviews, summary = scrape_steam(
                check.app_id,
                job.target,
                language=job.language,
                progress=progress,
                should_stop=should_stop,
                on_summary=on_summary,
            )
        else:
            reviews, summary = scrape_generic(job.url, job.target, progress=progress, should_stop=should_stop)

        if not reviews:
            raise StageError("no_reviews", "No reviews were collected from this page.")
        with self._lock:
            job.reviews = reviews
            job.collected = len(reviews)
            job.summary.update(summary)
            job.summary.update(_describe(reviews))
        if job.cancel_requested:
            return f"Stopped early with {len(reviews)} reviews"
        note = "" if len(reviews) >= job.target else f" (the source had fewer than {job.target})"
        return f"Collected {len(reviews)} reviews{note}"

    def _preprocess(self, job: Job, opts: CleanOptions) -> str:
        self._update(job.id, message="Cleaning and tokenizing reviews")
        result = preprocess_corpus(job.reviews, opts)
        stats = result["stats"]
        if stats["kept"] == 0:
            raise StageError(
                "nothing_left",
                "Every review was empty after cleaning (for example emoji-only or non-English text), so there is nothing to analyse.",
            )
        with self._lock:
            job.preprocessing = result
        return (
            f"Preprocessed: {stats['kept']} of {stats['total_reviews']} reviews kept, "
            f"{stats['words_before']:,} words reduced to {stats['words_after']:,}"
        )

    def _represent(self, job: Job) -> str:
        self._update(job.id, message="Building Bag of Words and TF-IDF matrices")
        kept = [row for row in job.preprocessing["rows"] if row["status"] == "kept"]
        result = build_representation(kept)
        with self._lock:
            job.representation = result
        rows, cols = result["shape"]
        return f"Built a {rows:,} x {cols:,} document-term matrix ({result['sparsity']:.1%} zeros)"

    def _classify(self, job: Job) -> str:
        """
        Predict with the saved model (trained on NLTK Movie Reviews). The site's
        own labels are NEVER used as predictions; they are compared afterwards,
        in a separate "agreement" block.
        """
        self._update(job.id, message="Classifying sentiment with Naive Bayes")
        kept = [row for row in job.preprocessing["rows"] if row["status"] == "kept"]

        def progress(msg: str) -> None:
            self._update(job.id, message=f"Training the sentiment model (first run only): {msg}")

        _, card = load_model(progress)
        predictions = predict_rows(kept, job.preprocessing["options"], progress)
        labelled = [p for p in predictions if p["source_label"] in ("positive", "negative")]
        agreement = (
            classification_metrics([p["source_label"] for p in labelled], [p["label"] for p in labelled])
            if labelled
            else None
        )
        result = {
            "model": {
                "name": card["model"],
                "dataset": card["dataset"]["name"],
                "trained_at": card["trained_at"],
                "test_accuracy": card["test_metrics"]["accuracy"],
                "test_macro_f1": card["test_metrics"]["macro"]["f1"],
            },
            "recleaned_with_defaults": job.preprocessing["options"] != {
                "remove_stopwords": True, "keep_negations": True, "lemmatize": True
            },
            "summary": summarise(predictions),
            "agreement": agreement,
            "labelled_reviews": len(labelled),
            "predictions": predictions,
        }
        with self._lock:
            job.sentiment = result
        s = result["summary"]
        return f"Classified {s['n']:,} reviews: {s['positive_pct']}% positive, {s['negative_pct']}% negative"

    def _model_topics(self, job: Job) -> str:
        """LSA and LDA on the kept reviews. Unsupervised: no labels involved."""
        opts = job.topic_options
        self._update(job.id, message=f"Fitting LSA and LDA with {opts.n_topics} topics")
        kept = [row for row in job.preprocessing["rows"] if row["status"] == "kept"]
        sentiment_by_id = {p["id"]: p["label"] for p in (job.sentiment or {}).get("predictions", [])}
        try:
            result = run_topic_models(kept, opts, sentiment_by_id)
        except TopicError as exc:
            raise StageSkipped(exc.code, exc.message)
        with self._lock:
            job.topics = result
        return (
            f"Found {result['lda']['n_topics']} LDA and {result['lsa']['n_topics']} LSA topics "
            f"over {result['vocab_size']:,} words"
        )

    # -- runners --------------------------------------------------------------------

    def _run_pipeline(self, job_id: str, check: UrlCheck) -> None:
        job = self.get(job_id)
        if job is None:
            return
        self._update(job_id, status="running", started_at=_now(), message=f"Started collecting from {check.label}")
        if not self._run_stage(job, "scraping", lambda: self._scrape(job, check)):
            return
        self._run_from(job_id, "preprocessing", CleanOptions())

    def _run_from(self, job_id: str, first_stage: str, opts: CleanOptions) -> None:
        job = self.get(job_id)
        if job is None:
            return
        runners: dict[str, Callable[[], str | None]] = {
            "preprocessing": lambda: self._preprocess(job, opts),
            "representation": lambda: self._represent(job),
            "sentiment": lambda: self._classify(job),
            "topics": lambda: self._model_topics(job),
        }
        for name in PIPELINE[PIPELINE.index(first_stage):]:
            if not self._run_stage(job, name, runners[name]):
                return
        self._finish(job)


store = JobStore()
