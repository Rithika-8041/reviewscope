"use client";

/**
 * Every prediction, filterable, with "Why?" showing the exact word-by-word
 * contributions to the Naive Bayes decision.
 */

import { useEffect, useState } from "react";
import clsx from "clsx";
import { Check, ChevronLeft, ChevronRight, HelpCircle, Loader2, Minus, X } from "lucide-react";
import { api } from "@/lib/api";
import type { Explanation, Prediction, PredictionPage } from "@/lib/types";
import { displayText } from "@/lib/verdict";

const PAGE = 8;
type Label = "" | "positive" | "negative";
type Agree = "" | "agree" | "disagree" | "unlabelled";
type Sort = "confident" | "uncertain" | "newest" | "oldest";

export function PredictionTable({
  jobId,
  version,
  hasSiteLabels,
  external,
  topics,
}: {
  jobId: string;
  version: string;
  hasSiteLabels: boolean;
  /** Filters set elsewhere (the dashboard's filter bar). A set label hides the table's own label filter. */
  external?: { label?: "positive" | "negative"; date_from?: string; date_to?: string };
  /** LDA topics to offer as a filter. */
  topics?: { topic: number; label: string }[];
}) {
  const [ownLabel, setLabel] = useState<Label>("");
  const label: Label = external?.label ?? ownLabel;
  const [topic, setTopic] = useState<string>("");
  const [agree, setAgree] = useState<Agree>("");
  const [sort, setSort] = useState<Sort>("confident");
  const [offset, setOffset] = useState(0);
  const [result, setResult] = useState<{ key: string; data: PredictionPage | null; error: string | null } | null>(null);
  const dateFrom = external?.date_from;
  const dateTo = external?.date_to;
  const key = JSON.stringify([jobId, version, label, agree, sort, offset, dateFrom, dateTo, topic]);

  // New filters from outside start from the first page.
  const outerKey = JSON.stringify([external?.label, dateFrom, dateTo]);
  const [seenOuter, setSeenOuter] = useState(outerKey);
  if (seenOuter !== outerKey) {
    setSeenOuter(outerKey);
    setOffset(0);
  }

  useEffect(() => {
    let cancelled = false;
    api
      .getPredictions(jobId, {
        offset,
        limit: PAGE,
        label: label || undefined,
        agreement: agree || undefined,
        sort,
        date_from: dateFrom,
        date_to: dateTo,
        lda_topic: topic === "" ? undefined : Number(topic),
      })
      .then((data) => !cancelled && setResult({ key, data, error: null }))
      .catch((e) => !cancelled && setResult((p) => ({ key, data: p?.data ?? null, error: e instanceof Error ? e.message : "Couldn't load." })));
    return () => {
      cancelled = true;
    };
  }, [key, jobId, offset, label, agree, sort, dateFrom, dateTo, topic]);

  const data = result?.data ?? null;
  const loading = result?.key !== key;
  const to = data ? Math.min(offset + PAGE, data.total) : 0;
  const select = "rounded-md border border-line bg-ink-deep px-3 py-2 text-sm text-paper focus:border-signal focus:outline-none";

  return (
    <div className="rounded-[var(--radius-panel)] border border-line-soft">
      <div className="flex flex-wrap items-center gap-2 border-b border-line-soft p-4 sm:px-5">
          {!external?.label && (
            <select aria-label="Predicted label" value={label} onChange={(e) => { setLabel(e.target.value as Label); setOffset(0); }} className={select}>
              <option value="">All reviews</option>
              <option value="positive">Positive</option>
              <option value="negative">Negative</option>
            </select>
          )}
          {topics && topics.length > 0 && (
            <select aria-label="Main LDA topic" value={topic} onChange={(e) => { setTopic(e.target.value); setOffset(0); }} className={select}>
              <option value="">Any topic</option>
              {topics.map((t) => (
                <option key={t.topic} value={t.topic}>
                  {t.label}
                </option>
              ))}
            </select>
          )}
          {hasSiteLabels && (
            <select aria-label="Agreement with the reviewer" value={agree} onChange={(e) => { setAgree(e.target.value as Agree); setOffset(0); }} className={select}>
              <option value="">Any agreement</option>
              <option value="agree">Agrees with reviewer</option>
              <option value="disagree">Disagrees with reviewer</option>
              <option value="unlabelled">Reviewer gave no verdict</option>
            </select>
          )}
          <select aria-label="Sort" value={sort} onChange={(e) => { setSort(e.target.value as Sort); setOffset(0); }} className={select}>
            <option value="confident">Most confident first</option>
            <option value="uncertain">Closest calls first</option>
            <option value="newest">Newest first</option>
            <option value="oldest">Oldest first</option>
          </select>
      </div>

      {result?.error && <p className="p-6 text-sm text-neg">{result.error}</p>}
      <ul className={clsx("divide-y divide-line-soft transition-opacity", loading && "opacity-60")} aria-busy={loading}>
        {data?.items.map((p) => <Row key={p.id} p={p} jobId={jobId} hasSiteLabels={hasSiteLabels} />)}
        {data && data.items.length === 0 && <li className="p-6 text-sm text-muted">No predictions match these filters.</li>}
      </ul>

      {data && data.total > 0 && (
        <div className="flex items-center justify-between border-t border-line-soft px-4 py-3 text-sm text-muted sm:px-5">
          <span className="tabular-nums">
            {(offset + 1).toLocaleString()} to {to.toLocaleString()} of {data.total.toLocaleString()}
          </span>
          <div className="flex gap-1">
            <button type="button" onClick={() => setOffset(Math.max(0, offset - PAGE))} disabled={offset === 0} aria-label="Previous page" className="rounded-lg border border-line p-1.5 text-paper disabled:opacity-30">
              <ChevronLeft className="size-4" />
            </button>
            <button type="button" onClick={() => setOffset(offset + PAGE)} disabled={to >= data.total} aria-label="Next page" className="rounded-lg border border-line p-1.5 text-paper disabled:opacity-30">
              <ChevronRight className="size-4" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

function LabelChip({ label }: { label: "positive" | "negative" }) {
  return (
    <span
      className={clsx(
        "inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-xs font-medium",
        label === "positive" ? "bg-pos/15 text-pos" : "bg-neg/15 text-neg",
      )}
    >
      <span className={clsx("size-1.5 rounded-full", label === "positive" ? "bg-pos" : "bg-neg")} aria-hidden />
      {label === "positive" ? "Positive" : "Negative"}
    </span>
  );
}

function Row({ p, jobId, hasSiteLabels }: { p: Prediction; jobId: string; hasSiteLabels: boolean }) {
  const [open, setOpen] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const text = displayText(p.original);
  const long = text.length > 300;
  const agrees = p.source_label ? p.source_label === p.label : null;

  return (
    <li className="px-4 py-4 sm:px-5">
      <div className="grid gap-3 md:grid-cols-[1fr_15rem] md:gap-6">
        <div className="min-w-0">
          <p className={clsx("text-sm leading-relaxed break-words whitespace-pre-line text-paper/90", !expanded && long && "line-clamp-3")}>
            {text}
          </p>
          {long && (
            <button type="button" onClick={() => setExpanded(!expanded)} className="mt-1 text-xs text-signal hover:underline">
              {expanded ? "Show less" : "Show full review"}
            </button>
          )}
        </div>
        <div className="space-y-2 text-xs text-muted">
          <div className="flex items-center justify-between gap-2">
            <LabelChip label={p.label} />
            <span className="tabular-nums text-paper">{(p.confidence * 100).toFixed(1)}% sure</span>
          </div>
          {/* P(positive) on a 0–1 track; the tick marks 0.5 */}
          <div className="relative h-1.5 rounded-full bg-line-soft" aria-label={`Probability positive ${(p.prob_positive * 100).toFixed(1)}%`} role="img">
            <span className="absolute inset-y-0 left-0 rounded-full bg-pos/70" style={{ width: `${p.prob_positive * 100}%` }} />
            <span className="absolute -top-0.5 left-1/2 h-2.5 w-px bg-paper/60" />
          </div>
          {hasSiteLabels && (
            <p className="flex items-center gap-1.5">
              {agrees === null ? (
                <Minus className="size-3.5 text-faint" aria-hidden />
              ) : agrees ? (
                <Check className="size-3.5 text-pos" aria-hidden />
              ) : (
                <X className="size-3.5 text-neg" aria-hidden />
              )}
              {agrees === null
                ? "Reviewer gave no verdict"
                : `Reviewer: ${p.source_label === "positive" ? "recommended" : "not recommended"}${agrees ? "" : " (disagrees)"}`}
            </p>
          )}
          <button type="button" onClick={() => setOpen(!open)} aria-expanded={open} className="inline-flex items-center gap-1 text-signal hover:underline">
            <HelpCircle className="size-3.5" aria-hidden />
            {open ? "Hide explanation" : "Why?"}
          </button>
        </div>
      </div>
      {open && <Why jobId={jobId} reviewId={p.id} modelText={p.model_text} />}
    </li>
  );
}

function Why({ jobId, reviewId, modelText }: { jobId: string; reviewId: string; modelText: string }) {
  const [state, setState] = useState<{ e: Explanation | null; error: string | null } | null>(null);
  useEffect(() => {
    let cancelled = false;
    api
      .explain(jobId, reviewId)
      .then((e) => !cancelled && setState({ e, error: null }))
      .catch((err) => !cancelled && setState({ e: null, error: err instanceof Error ? err.message : "Couldn't explain." }));
    return () => {
      cancelled = true;
    };
  }, [jobId, reviewId]);

  if (!state) {
    return (
      <p className="mt-3 flex items-center gap-2 text-sm text-muted">
        <Loader2 className="size-4 animate-spin" aria-hidden /> Working out the contributions
      </p>
    );
  }
  if (!state.e) return <p className="mt-3 text-sm text-neg">{state.error}</p>;
  const e = state.e;
  const max = Math.max(...[...e.towards_positive, ...e.towards_negative].map((c) => Math.abs(c.contribution)), 0.0001);

  return (
    <div className="mt-4 rounded-[var(--radius-tile)] border border-line-soft bg-ink-deep/60 p-4">
      <p className="text-xs leading-relaxed text-muted">
        Text the model saw: <span className="text-paper/85">{modelText || "(empty)"}</span>
      </p>
      <div className="mt-4 grid gap-5 md:grid-cols-2">
        {(
          [
            ["Pushed towards positive", e.towards_positive, "bg-pos"],
            ["Pushed towards negative", e.towards_negative, "bg-neg"],
          ] as const
        ).map(([title, items, bar]) => (
          <div key={title}>
            <p className="mb-2 text-xs font-medium text-paper">{title}</p>
            {items.length === 0 && <p className="text-xs text-faint">No words.</p>}
            <ul className="space-y-1">
              {items.map((c) => (
                <li key={c.term} className="grid grid-cols-[7.5rem_1fr_3.5rem] items-center gap-2 text-xs">
                  <span className="truncate text-paper/90">{c.term}</span>
                  <span className="h-1.5 rounded-full bg-line-soft">
                    <span className={clsx("block h-full rounded-full", bar)} style={{ width: `${(Math.abs(c.contribution) / max) * 100}%` }} />
                  </span>
                  <span className="text-right tabular-nums text-muted">{c.contribution > 0 ? "+" : ""}{c.contribution.toFixed(3)}</span>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
      <p className="mt-4 text-xs leading-relaxed text-muted">
        Prior {e.prior_log_odds.toFixed(3)} + word contributions = log-odds {e.log_odds.toFixed(3)}, so P(positive) ={" "}
        {(e.prob_positive * 100).toFixed(1)}%. Each contribution is the word&apos;s TF-IDF weight × [log P(word | positive) −
        log P(word | negative)].
        {e.unknown_count > 0 &&
          ` ${e.unknown_count} word${e.unknown_count === 1 ? "" : "s"} never appeared in training and count for nothing${
            e.unknown_words.length ? `: ${e.unknown_words.slice(0, 8).join(", ")}${e.unknown_count > 8 ? "…" : ""}` : ""
          }.`}
      </p>
    </div>
  );
}
