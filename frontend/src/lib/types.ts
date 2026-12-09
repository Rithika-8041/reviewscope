/**
 * TypeScript mirrors of the backend's Pydantic schemas (backend/schemas.py).
 * Keep the two in sync when an endpoint changes.
 */

export type SourceType = "steam" | "generic";

export interface ValidateUrlResponse {
  ok: boolean;
  source?: SourceType | null;
  normalized_url?: string | null;
  host?: string | null;
  label?: string | null;
  app_id?: number | null;
  notes: string[];
  error_code?: string | null;
  message?: string | null;
}

export interface SourceInfo {
  id: string;
  name: string;
  status: "supported" | "best_effort";
  description: string;
  example?: string | null;
}

export interface Capabilities {
  version: string;
  stages: Record<
    | "url_validation"
    | "scraping"
    | "preprocessing"
    | "representation"
    | "sentiment"
    | "topics"
    | "export",
    boolean
  >;
  sources: SourceInfo[];
  unsupported: { name: string; reason: string }[];
  limits: {
    max_reviews: number;
    default_reviews: number;
    min_topics: number;
    max_topics: number;
  };
}

// --- Phase 2: jobs and reviews ---------------------------------------------------

export type JobState = "queued" | "running" | "completed" | "failed";

export type StageName = "scraping" | "preprocessing" | "representation" | "sentiment" | "topics";
export type StageState = "pending" | "running" | "completed" | "stopped" | "failed" | "skipped";

export interface StageInfo {
  name: StageName;
  status: StageState;
  started_at: string | null;
  finished_at: string | null;
  duration_ms: number | null;
  note?: string | null;
}

export interface JobSummary {
  app_id?: number | null;
  name?: string;
  pages?: number;
  duplicates_removed?: number;
  // Steam's own totals (first page of the API)
  total_reviews?: number | null;
  total_positive?: number | null;
  total_negative?: number | null;
  review_score_desc?: string | null;
  // Generic scraper
  host?: string;
  extraction?: string[];
  stop_reason?: string;
  // Computed when the job finishes
  source_label_counts?: { positive: number; negative: number; none: number };
  date_range?: [string, string] | null;
  avg_words?: number;
  stopped_early?: boolean;
}

export interface JobStatus {
  id: string;
  url: string;
  source: SourceType;
  label: string;
  target: number;
  language: string;
  status: JobState;
  stage: StageName;
  stages: StageInfo[];
  collected: number;
  pages: number;
  message: string;
  error: { code: string; message: string; stage?: StageName | null } | null;
  summary: JobSummary;
  log: { at: string; message: string }[];
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export interface Review {
  id: string;
  text: string;
  source: string;
  date: string | null;
  language: string | null;
  helpful_votes: number | null;
  source_label: "positive" | "negative" | null;
  rating: number | null;
  url: string | null;
  extra: Record<string, unknown>;
}

export interface ReviewsPage {
  total: number;
  collected: number;
  offset: number;
  limit: number;
  items: Review[];
}

export interface ReviewQuery {
  offset?: number;
  limit?: number;
  q?: string;
  label?: "positive" | "negative" | "none";
  sort?: "newest" | "oldest" | "helpful";
}

// --- Phase 3: preprocessing ----------------------------------------------------------

export interface PreprocessOptions {
  remove_stopwords: boolean;
  keep_negations: boolean;
  lemmatize: boolean;
}

export interface PreprocessSummary {
  options: PreprocessOptions;
  stats: {
    total_reviews: number;
    kept: number;
    removed_empty: number;
    removed_duplicate: number;
    words_before: number;
    words_after: number;
    vocab_before: number;
    vocab_after: number;
    avg_words_before: number;
    avg_words_after: number;
    avg_words_before_kept: number;
    negations_kept: number;
  };
  steps: { step: string; words: number; vocabulary: number }[];
}

export interface CleanedRow {
  id: string;
  original: string;
  cleaned: string;
  tokens: string[];
  words_before: number;
  words_after: number;
  status: "kept" | "removed_empty" | "removed_duplicate";
  duplicate_of: string | null;
  date: string | null;
  source_label: "positive" | "negative" | null;
}

export interface CleanedPage {
  total: number;
  offset: number;
  limit: number;
  items: CleanedRow[];
}

export interface ReviewTrace {
  id: string;
  options: PreprocessOptions;
  steps: { step: string; output: string | string[]; note: string | null }[];
}

// --- Phase 4: text representation ---------------------------------------------------

export interface CountTerm {
  term: string;
  count: number;
  doc_freq: number;
  idf: number;
}

export interface TfidfTerm extends CountTerm {
  mean_tfidf: number;
}

export interface NgramCount {
  ngram: string;
  count: number;
  doc_freq: number;
}

export interface RepresentationSummary {
  n_docs: number;
  vocab_size: number;
  shape: [number, number];
  nonzero: number;
  sparsity: number;
  bow_top: CountTerm[];
  tfidf_top: TfidfTerm[];
  sample: {
    columns: string[];
    rows: { id: string; cleaned: string; counts: number[]; tfidf: number[] }[];
  };
  bigrams: NgramCount[];
  trigrams: NgramCount[];
}

export interface VocabularyPage {
  total: number;
  offset: number;
  limit: number;
  items: CountTerm[];
}

export interface DocVector {
  id: string;
  nonzero: number;
  l2_norm_before: number;
  terms: { term: string; tf: number; idf: number; tf_x_idf: number; weight: number }[];
}

export interface NextWordDistribution {
  word: string;
  total: number;
  next: { word: string; count: number; probability: number }[];
}

// --- Phase 5: sentiment ------------------------------------------------------------------

export type Sentiment = "positive" | "negative";

export interface Metrics {
  n: number;
  accuracy: number;
  per_class: Record<Sentiment, { precision: number; recall: number; f1: number; support: number }>;
  macro: { precision: number; recall: number; f1: number };
  /** rows = actual, columns = predicted, in `labels` order */
  confusion_matrix: { labels: Sentiment[]; matrix: number[][] };
  majority_baseline: number;
}

export interface ModelCard {
  model: string;
  trained_at: string;
  dataset: { name: string; size: number; class_counts: Record<string, number>; domain: string };
  split: { train: number; test: number; test_size: number; stratified: boolean; random_state: number };
  hyperparameters: { alpha: number; ngram_range: number[]; min_df: number; searched: Record<string, unknown[]> };
  cross_validation: { folds: number; scoring: string; best_score: number };
  vocabulary_size: number;
  test_metrics: Metrics;
  informative_words: Record<Sentiment, { term: string; log_ratio: number }[]>;
  training_seconds: number;
}

export interface SentimentSummary {
  model: { name: string; dataset: string; trained_at: string; test_accuracy: number; test_macro_f1: number };
  recleaned_with_defaults: boolean;
  summary: {
    n: number;
    positive: number;
    negative: number;
    positive_pct: number;
    negative_pct: number;
    mean_confidence: number;
    max_confidence: number;
    confidence_histogram: { range: [number, number]; positive: number; negative: number }[];
  };
  agreement: Metrics | null;
  labelled_reviews: number;
}

export interface Prediction {
  id: string;
  label: Sentiment;
  prob_positive: number;
  confidence: number;
  source_label: Sentiment | null;
  date: string | null;
  original: string;
  model_text: string;
  lda_topic?: number | null;
}

export interface PredictionPage {
  total: number;
  offset: number;
  limit: number;
  items: Prediction[];
}

export interface Explanation {
  id: string;
  prior_log_odds: number;
  log_odds: number;
  prob_positive: number;
  label: Sentiment;
  towards_positive: { term: string; weight: number; contribution: number }[];
  towards_negative: { term: string; weight: number; contribution: number }[];
  features_used: number;
  unknown_words: string[];
  unknown_count: number;
}

// --- Phase 6: topic modelling -----------------------------------------------------------

export interface TopicWord {
  term: string;
  weight: number;
}

export interface TopicExample {
  id: string;
  score: number;
  excerpt: string;
}

interface TopicBase {
  id: number;
  words: TopicWord[];
  dominant_reviews: number;
  sentiment: { positive: number; negative: number } | null;
  examples: TopicExample[];
}

export interface LsaTopic extends TopicBase {
  contrasts: TopicWord[];
  importance: number;
  explained_variance: number;
  singular_value: number;
}

export interface LdaTopic extends TopicBase {
  prevalence: number;
  coherence: number;
}

export interface TopicsResult {
  options: { n_topics: number; ignore_words: string[]; max_df: number };
  n_docs: number;
  vocab_size: number;
  filters: { min_df: number; max_df: number };
  n_topics_used: number;
  lsa: { n_topics: number; total_explained_variance: number; topics: LsaTopic[] };
  lda: {
    n_topics: number;
    perplexity: number;
    restarts: { count: number; perplexities: number[]; chosen: number };
    mean_coherence: number;
    doc_topic_prior: number;
    topic_word_prior: number;
    topics: LdaTopic[];
  };
}

// --- Phase 7: dashboard -------------------------------------------------------------------

export interface DashboardFilters {
  sentiment?: Sentiment;
  date_from?: string;
  date_to?: string;
}

export interface DashboardData {
  filters: { sentiment: Sentiment | null; date_from: string | null; date_to: string | null };
  date_bounds: [string, string] | null;
  totals: {
    scraped: number;
    analysed: number;
    removed_in_preprocessing: number;
    in_filter: number;
    positive: number;
    negative: number;
  };
  time_series: {
    granularity: "day" | "week" | "month" | null;
    buckets: { start: string; positive: number; negative: number }[];
    undated: number;
  };
  top_words: { term: string; count: number }[];
  distinctive: {
    positive: { term: string; z: number; positive_count: number; negative_count: number }[];
    negative: { term: string; z: number; positive_count: number; negative_count: number }[];
    available: boolean;
  };
  bigrams: NgramCount[];
  trigrams: NgramCount[];
  topics: {
    reviews: number;
    lda: { topic: number; label: string; dominant_reviews: number; prevalence: number | null }[];
    lsa: { topic: number; label: string; dominant_reviews: number }[];
  } | null;
  topics_status: StageState;
}

export type ExportKind = "raw" | "cleaned" | "sentiment" | "topics" | "report";
