/**
 * Thin client for the ReviewScope FastAPI backend.
 *
 * The backend URL comes from NEXT_PUBLIC_API_URL (set in .env.local locally and
 * in Vercel's project settings in production). It is "public" because the
 * browser calls the API directly; it is an address, not a secret.
 */

import type {
  Capabilities,
  CleanedPage,
  DashboardData,
  DashboardFilters,
  ExportKind,
  Explanation,
  ModelCard,
  PredictionPage,
  SentimentSummary,
  DocVector,
  NextWordDistribution,
  RepresentationSummary,
  VocabularyPage,
  JobStatus,
  PreprocessOptions,
  PreprocessSummary,
  ReviewQuery,
  ReviewsPage,
  ReviewTrace,
  TopicsResult,
  ValidateUrlResponse,
} from "./types";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

/** Raised when the backend can't be reached or answers with an error. */
export class ApiError extends Error {
  constructor(
    message: string,
    public readonly kind: "unreachable" | "http",
    public readonly status?: number,
    /** Machine-readable code from the backend, e.g. "private_address", "busy", "job_not_found". */
    public readonly code?: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit & { timeoutMs?: number }): Promise<T> {
  const controller = new AbortController();
  // Render's free tier sleeps when idle; the first request can take ~50 s to wake it.
  const timer = setTimeout(() => controller.abort(), init?.timeoutMs ?? 60_000);
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      ...init,
      signal: controller.signal,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch {
    throw new ApiError(
      `Can't reach the ReviewScope server at ${API_URL}. Check that the backend is running.`,
      "unreachable",
    );
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    let message = `The server returned an error (${res.status} ${res.statusText}).`;
    let code: string | undefined;
    try {
      const body = await res.json();
      const detail = body?.detail;
      if (typeof detail === "string") message = detail;
      else if (detail && typeof detail.message === "string") {
        // Our own errors: { detail: { code, message } }
        message = detail.message;
        code = detail.code;
      } else if (Array.isArray(detail) && detail[0]?.msg) {
        // FastAPI request validation errors
        message = `Invalid request: ${detail[0].msg}`;
        code = "validation";
      }
    } catch {
      /* non-JSON error body; keep the status text */
    }
    throw new ApiError(message, "http", res.status, code);
  }
  return (await res.json()) as T;
}

function qs(params: Record<string, string | number | undefined>): string {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== "") p.set(k, String(v));
  const s = p.toString();
  return s ? `?${s}` : "";
}

export const api = {
  health: () => request<{ status: "ok"; version: string }>("/health", { timeoutMs: 8_000 }),
  capabilities: () => request<Capabilities>("/api/capabilities"),
  validateUrl: (url: string) =>
    request<ValidateUrlResponse>("/api/validate-url", { method: "POST", body: JSON.stringify({ url }) }),

  // Phase 2: scraping jobs
  createJob: (body: { url: string; max_reviews: number; language: "english" | "all" }) =>
    request<JobStatus>("/api/jobs", { method: "POST", body: JSON.stringify(body) }),
  getJob: (id: string) => request<JobStatus>(`/api/jobs/${encodeURIComponent(id)}`, { timeoutMs: 20_000 }),
  cancelJob: (id: string) => request<JobStatus>(`/api/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" }),
  getReviews: (id: string, query: ReviewQuery = {}) =>
    request<ReviewsPage>(`/api/jobs/${encodeURIComponent(id)}/reviews${qs({ ...query })}`, { timeoutMs: 20_000 }),

  // Phase 3: preprocessing
  getPreprocessing: (id: string) => request<PreprocessSummary>(`/api/jobs/${encodeURIComponent(id)}/preprocessing`),
  getCleanedRows: (
    id: string,
    query: { offset?: number; limit?: number; status?: "all" | "kept" | "removed"; q?: string } = {},
  ) => request<CleanedPage>(`/api/jobs/${encodeURIComponent(id)}/preprocessing/rows${qs({ ...query })}`),
  getTrace: (id: string, reviewId: string) =>
    request<ReviewTrace>(`/api/jobs/${encodeURIComponent(id)}/preprocessing/trace/${encodeURIComponent(reviewId)}`),
  rerunPreprocessing: (id: string, options: PreprocessOptions) =>
    request<JobStatus>(`/api/jobs/${encodeURIComponent(id)}/preprocess`, { method: "POST", body: JSON.stringify(options) }),

  // Phase 4: text representation
  getRepresentation: (id: string) =>
    request<RepresentationSummary>(`/api/jobs/${encodeURIComponent(id)}/representation`),
  getVocabulary: (
    id: string,
    query: { offset?: number; limit?: number; q?: string; sort?: "count" | "alpha" | "idf_high" | "idf_low" } = {},
  ) => request<VocabularyPage>(`/api/jobs/${encodeURIComponent(id)}/representation/vocabulary${qs({ ...query })}`),
  getDocVector: (id: string, reviewId: string) =>
    request<DocVector>(`/api/jobs/${encodeURIComponent(id)}/representation/doc/${encodeURIComponent(reviewId)}`),
  getNextWords: (id: string, word: string) =>
    request<NextWordDistribution>(`/api/jobs/${encodeURIComponent(id)}/representation/next${qs({ word })}`),

  // Phase 5: sentiment
  getModelCard: () => request<ModelCard>("/api/model", { timeoutMs: 180_000 }), // may train on first call
  getSentiment: (id: string) => request<SentimentSummary>(`/api/jobs/${encodeURIComponent(id)}/sentiment`),
  getPredictions: (
    id: string,
    query: {
      offset?: number;
      limit?: number;
      label?: "positive" | "negative";
      agreement?: "agree" | "disagree" | "unlabelled";
      q?: string;
      sort?: "confident" | "uncertain" | "newest" | "oldest";
      date_from?: string;
      date_to?: string;
      lda_topic?: number;
    } = {},
  ) => request<PredictionPage>(`/api/jobs/${encodeURIComponent(id)}/sentiment/reviews${qs({ ...query })}`),
  explain: (id: string, reviewId: string) =>
    request<Explanation>(`/api/jobs/${encodeURIComponent(id)}/sentiment/explain/${encodeURIComponent(reviewId)}`),

  // Phase 6: topic modelling
  getTopics: (id: string) => request<TopicsResult>(`/api/jobs/${encodeURIComponent(id)}/topics`),
  rerunTopics: (id: string, body: { n_topics: number; ignore_words: string[] }) =>
    request<JobStatus>(`/api/jobs/${encodeURIComponent(id)}/topics`, { method: "POST", body: JSON.stringify(body) }),

  // Phase 7: dashboard and downloads
  getDashboard: (id: string, f: DashboardFilters = {}) =>
    request<DashboardData>(`/api/jobs/${encodeURIComponent(id)}/dashboard${qs({ ...f })}`),
  /** Direct link (not fetched): the browser downloads it via Content-Disposition. */
  exportUrl: (id: string, kind: ExportKind) => `${API_URL}/api/jobs/${encodeURIComponent(id)}/export/${kind}`,
};
