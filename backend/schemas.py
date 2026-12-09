"""
Pydantic models describing the API's request and response bodies.

FastAPI uses these to validate input, serialise output and generate the
interactive docs at /docs. The frontend mirrors them in src/lib/types.ts.
"""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str


class ValidateUrlRequest(BaseModel):
    url: str = Field(..., max_length=4096, examples=["https://store.steampowered.com/app/1245620/ELDEN_RING/"])


class ValidateUrlResponse(BaseModel):
    ok: bool
    # Present when ok is true
    source: Literal["steam", "generic"] | None = None
    normalized_url: str | None = None
    host: str | None = None
    label: str | None = None
    app_id: int | None = None
    notes: list[str] = []
    # Present when ok is false
    error_code: str | None = None
    message: str | None = None


class SourceInfo(BaseModel):
    id: str
    name: str
    status: Literal["supported", "best_effort"]
    description: str
    example: str | None = None


class UnsupportedSite(BaseModel):
    name: str
    reason: str


class Limits(BaseModel):
    max_reviews: int
    default_reviews: int
    min_topics: int
    max_topics: int


class Capabilities(BaseModel):
    """
    Tells the frontend which pipeline stages this server can actually run.
    The UI uses it to enable features honestly instead of assuming they exist.
    """

    version: str
    stages: dict[str, bool]
    sources: list[SourceInfo]
    unsupported: list[UnsupportedSite]
    limits: Limits


# --- Phase 2: jobs and reviews -------------------------------------------------

class CreateJobRequest(BaseModel):
    url: str = Field(..., max_length=4096)
    max_reviews: int = Field(300, ge=10, description="Capped by the server's MAX_REVIEWS_LIMIT")
    # The classifier and stopword list are English, so English-only is the default.
    language: Literal["english", "all"] = "english"


class ApiErrorDetail(BaseModel):
    code: str
    message: str
    stage: str | None = None


class StageInfo(BaseModel):
    name: str
    status: Literal["pending", "running", "completed", "stopped", "failed", "skipped"]
    started_at: str | None = None
    finished_at: str | None = None
    duration_ms: int | None = None
    note: str | None = None


class JobLogEntry(BaseModel):
    at: str
    message: str


class JobStatus(BaseModel):
    id: str
    url: str
    source: Literal["steam", "generic"]
    label: str
    target: int
    language: str
    status: Literal["queued", "running", "completed", "failed"]
    stage: str
    stages: list[StageInfo]
    collected: int
    pages: int
    message: str
    error: ApiErrorDetail | None = None
    summary: dict
    log: list[JobLogEntry]
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None


class ReviewOut(BaseModel):
    id: str
    text: str
    source: str
    date: str | None = None
    language: str | None = None
    helpful_votes: int | None = None
    source_label: Literal["positive", "negative"] | None = None
    rating: float | None = None
    url: str | None = None
    extra: dict = {}


class ReviewsPage(BaseModel):
    total: int          # reviews matching the filter
    collected: int      # all reviews in the job
    offset: int
    limit: int
    items: list[ReviewOut]


# --- Phase 3: preprocessing ------------------------------------------------------

class PreprocessOptions(BaseModel):
    remove_stopwords: bool = True
    keep_negations: bool = True
    lemmatize: bool = True


class PreprocessStats(BaseModel):
    total_reviews: int
    kept: int
    removed_empty: int
    removed_duplicate: int
    words_before: int
    words_after: int
    vocab_before: int
    vocab_after: int
    avg_words_before: float
    avg_words_after: float
    avg_words_before_kept: float
    negations_kept: int


class PipelineStepCount(BaseModel):
    step: str
    words: int
    vocabulary: int


class PreprocessSummary(BaseModel):
    options: PreprocessOptions
    stats: PreprocessStats
    steps: list[PipelineStepCount]


class CleanedRow(BaseModel):
    id: str
    original: str
    cleaned: str
    tokens: list[str]
    words_before: int
    words_after: int
    status: Literal["kept", "removed_empty", "removed_duplicate"]
    duplicate_of: str | None = None
    date: str | None = None
    source_label: Literal["positive", "negative"] | None = None


class CleanedPage(BaseModel):
    total: int
    offset: int
    limit: int
    items: list[CleanedRow]


class TraceStep(BaseModel):
    step: str
    output: str | list[str]
    note: str | None = None


class ReviewTrace(BaseModel):
    id: str
    options: PreprocessOptions
    steps: list[TraceStep]


# --- Phase 4: text representation ---------------------------------------------------

class CountTerm(BaseModel):
    term: str
    count: int
    doc_freq: int
    idf: float


class TfidfTerm(CountTerm):
    mean_tfidf: float


class MatrixSampleRow(BaseModel):
    id: str
    cleaned: str
    counts: list[int]
    tfidf: list[float]


class MatrixSample(BaseModel):
    columns: list[str]
    rows: list[MatrixSampleRow]


class NgramCount(BaseModel):
    ngram: str
    count: int
    doc_freq: int


class RepresentationSummary(BaseModel):
    n_docs: int
    vocab_size: int
    shape: list[int]
    nonzero: int
    sparsity: float
    bow_top: list[CountTerm]
    tfidf_top: list[TfidfTerm]
    sample: MatrixSample
    bigrams: list[NgramCount]
    trigrams: list[NgramCount]


class VocabularyPage(BaseModel):
    total: int
    offset: int
    limit: int
    items: list[CountTerm]


class DocVectorTerm(BaseModel):
    term: str
    tf: int
    idf: float
    tf_x_idf: float
    weight: float


class DocVector(BaseModel):
    id: str
    nonzero: int
    l2_norm_before: float
    terms: list[DocVectorTerm]


class NextWord(BaseModel):
    word: str
    count: int
    probability: float


class NextWordDistribution(BaseModel):
    word: str
    total: int
    next: list[NextWord]


# --- Phase 5: sentiment ---------------------------------------------------------------

class ClassMetrics(BaseModel):
    precision: float
    recall: float
    f1: float
    support: int


class ConfusionMatrix(BaseModel):
    labels: list[str]
    matrix: list[list[int]]   # rows = actual, columns = predicted


class Metrics(BaseModel):
    n: int
    accuracy: float
    per_class: dict[str, ClassMetrics]
    macro: dict[str, float]
    confusion_matrix: ConfusionMatrix
    majority_baseline: float


class InformativeWord(BaseModel):
    term: str
    log_ratio: float


class ModelCard(BaseModel):
    model: str
    trained_at: str
    preprocessing_fingerprint: str | None = None
    sklearn_version: str
    dataset: dict
    split: dict
    hyperparameters: dict
    cross_validation: dict
    vocabulary_size: int
    test_metrics: Metrics
    informative_words: dict[str, list[InformativeWord]]
    training_seconds: float


class ConfidenceBin(BaseModel):
    range: list[float]
    positive: int
    negative: int


class SentimentSummary(BaseModel):
    model: dict
    recleaned_with_defaults: bool
    summary: dict
    agreement: Metrics | None = None
    labelled_reviews: int


class Prediction(BaseModel):
    id: str
    label: Literal["positive", "negative"]
    prob_positive: float
    confidence: float
    source_label: Literal["positive", "negative"] | None = None
    date: str | None = None
    original: str
    model_text: str
    lda_topic: int | None = None   # 0-based dominant LDA topic, when topics exist


class PredictionPage(BaseModel):
    total: int
    offset: int
    limit: int
    items: list[Prediction]


class Contribution(BaseModel):
    term: str
    weight: float
    contribution: float


class Explanation(BaseModel):
    id: str
    prior_log_odds: float
    log_odds: float
    prob_positive: float
    label: Literal["positive", "negative"]
    towards_positive: list[Contribution]
    towards_negative: list[Contribution]
    features_used: int
    unknown_words: list[str]
    unknown_count: int


# --- Phase 6: topic modelling --------------------------------------------------------

class TopicWord(BaseModel):
    term: str
    weight: float


class TopicExample(BaseModel):
    id: str
    score: float
    excerpt: str


class SentimentCounts(BaseModel):
    positive: int
    negative: int


class LsaTopic(BaseModel):
    id: int
    words: list[TopicWord]
    contrasts: list[TopicWord]
    importance: float
    explained_variance: float
    singular_value: float
    dominant_reviews: int
    sentiment: SentimentCounts | None = None
    examples: list[TopicExample]


class LdaTopic(BaseModel):
    id: int
    words: list[TopicWord]
    prevalence: float
    dominant_reviews: int
    coherence: float
    sentiment: SentimentCounts | None = None
    examples: list[TopicExample]


class LsaResult(BaseModel):
    n_topics: int
    total_explained_variance: float
    topics: list[LsaTopic]


class LdaResult(BaseModel):
    n_topics: int
    perplexity: float
    restarts: dict
    mean_coherence: float
    doc_topic_prior: float
    topic_word_prior: float
    topics: list[LdaTopic]


class TopicOptionsBody(BaseModel):
    n_topics: int = Field(5, ge=2, le=10)
    ignore_words: list[str] = Field(default_factory=list, max_length=40)


class TopicSettings(BaseModel):
    n_topics: int
    ignore_words: list[str]
    max_df: float


class TopicsResult(BaseModel):
    options: TopicSettings
    n_docs: int
    vocab_size: int
    filters: dict
    n_topics_used: int
    lsa: LsaResult
    lda: LdaResult


# --- Phase 7: dashboard ----------------------------------------------------------------

class TimeBucket(BaseModel):
    start: str
    positive: int
    negative: int


class TimeSeries(BaseModel):
    granularity: Literal["day", "week", "month"] | None
    buckets: list[TimeBucket]
    undated: int


class WordCount(BaseModel):
    term: str
    count: int


class DistinctiveWord(BaseModel):
    term: str
    z: float
    positive_count: int
    negative_count: int


class Distinctive(BaseModel):
    positive: list[DistinctiveWord]
    negative: list[DistinctiveWord]
    available: bool


class TopicCoverageItem(BaseModel):
    topic: int
    label: str
    dominant_reviews: int
    prevalence: float | None = None


class TopicCoverage(BaseModel):
    reviews: int
    lda: list[TopicCoverageItem]
    lsa: list[TopicCoverageItem]


class DashboardTotals(BaseModel):
    scraped: int
    analysed: int
    removed_in_preprocessing: int
    in_filter: int
    positive: int
    negative: int


class Dashboard(BaseModel):
    filters: dict
    date_bounds: list[str] | None
    totals: DashboardTotals
    time_series: TimeSeries
    top_words: list[WordCount]
    distinctive: Distinctive
    bigrams: list[NgramCount]
    trigrams: list[NgramCount]
    topics: TopicCoverage | None
    topics_status: str
