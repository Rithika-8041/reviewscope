"use client";

/**
 * A finished analysis. The verdict and topics cover every review; the filter
 * bar narrows the three sections under it (over time, words, every review).
 * Model details and downloads close the page.
 */

import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import { api } from "@/lib/api";
import type { DashboardData, DashboardFilters, JobStatus, SentimentSummary, TopicsResult } from "@/lib/types";
import { jobName, topicLabel } from "@/lib/verdict";
import { PredictionTable } from "@/components/sentiment/PredictionTable";
import { Downloads } from "./Downloads";
import { FilterBar } from "./FilterBar";
import { ModelDetails } from "./ModelDetails";
import { OverTime } from "./OverTime";
import { Notice, Section } from "./Section";
import { Topics } from "./Topics";
import { Verdict } from "./Verdict";
import { WordLists } from "./WordLists";

type Base = { sentiment: SentimentSummary; topics: TopicsResult | null };

export function Results({ job }: { job: JobStatus }) {
  const version = `${job.id}:${job.finished_at}`;
  const stage = (name: string) => job.stages.find((s) => s.name === name);
  const sentimentStage = stage("sentiment");
  const topicsStage = stage("topics");
  const topicsDone = topicsStage?.status === "completed";

  const [base, setBase] = useState<{ key: string; data: Base | null; error: string | null } | null>(null);
  const [filters, setFilters] = useState<DashboardFilters>({});
  const [dash, setDash] = useState<{ key: string; data: DashboardData | null; error: string | null } | null>(null);
  const dashKey = JSON.stringify([version, filters]);

  useEffect(() => {
    if (sentimentStage?.status !== "completed") return;
    let cancelled = false;
    Promise.all([api.getSentiment(job.id), topicsDone ? api.getTopics(job.id) : Promise.resolve(null)])
      .then(([sentiment, topics]) => !cancelled && setBase({ key: version, data: { sentiment, topics }, error: null }))
      .catch((e) => !cancelled && setBase({ key: version, data: null, error: e instanceof Error ? e.message : "Couldn't load the results." }));
    return () => {
      cancelled = true;
    };
  }, [job.id, version, topicsDone, sentimentStage?.status]);

  useEffect(() => {
    if (sentimentStage?.status !== "completed") return;
    let cancelled = false;
    api
      .getDashboard(job.id, filters)
      .then((data) => !cancelled && setDash({ key: dashKey, data, error: null }))
      .catch((e) => !cancelled && setDash((p) => ({ key: dashKey, data: p?.data ?? null, error: e instanceof Error ? e.message : "Couldn't load." })));
    return () => {
      cancelled = true;
    };
  }, [job.id, dashKey, filters, sentimentStage?.status]);

  if (sentimentStage?.status !== "completed") {
    return (
      <div className="max-w-3xl space-y-6">
        <h2 className="font-display text-4xl font-semibold text-paper">{jobName(job)}</h2>
        <Notice tone="error">
          The reviews were collected, but their sentiment couldn&apos;t be worked out.{" "}
          {sentimentStage?.note ?? job.error?.message ?? ""}
        </Notice>
      </div>
    );
  }

  const b = base?.data;
  const d = dash?.data;
  if (!b || !d) {
    const err = base?.error ?? (!d ? dash?.error : null);
    return err ? (
      <Notice tone="error">{err}</Notice>
    ) : (
      <p className="flex items-center gap-2 text-muted">
        <Loader2 className="size-4 animate-spin" aria-hidden /> Putting the results together
      </p>
    );
  }

  const refreshing = dash?.key !== dashKey;
  const lda = b.topics?.lda.topics ?? null;

  return (
    <div className="space-y-16">
      <Verdict job={job} sentiment={b.sentiment} totals={d.totals} />

      <Section id="topics-heading" title="Topics">
        {lda ? (
          <Topics topics={lda} />
        ) : (
          <Notice>
            Topics weren&apos;t found for this analysis{topicsStage?.note ? `: ${topicsStage.note}` : "."}
          </Notice>
        )}
      </Section>

      <div className="space-y-12">
        <FilterBar value={filters} onChange={setFilters} bounds={d.date_bounds} />
        {dash?.error && <p className="text-sm text-neg">{dash.error}</p>}
        {(filters.sentiment || filters.date_from || filters.date_to) && (
          <p className="-mt-6 text-sm text-muted" aria-live="polite">
            Showing {d.totals.in_filter.toLocaleString()} of {d.totals.analysed.toLocaleString()} reviews.
          </p>
        )}

        <div className={refreshing ? "space-y-12 opacity-60 transition-opacity" : "space-y-12 transition-opacity"} aria-busy={refreshing}>
          <Section id="time-heading" title="Over time">
            <OverTime series={d.time_series} />
          </Section>

          <Section
            id="words-heading"
            title="Key words"
          >
            <WordLists distinctive={d.distinctive} />
          </Section>
        </div>

        <Section id="reviews-heading" title="Every review">
          <PredictionTable
            jobId={job.id}
            version={version}
            hasSiteLabels={b.sentiment.labelled_reviews > 0}
            external={{ label: filters.sentiment, date_from: filters.date_from, date_to: filters.date_to }}
            topics={lda?.map((t) => ({ topic: t.id, label: topicLabel(t) }))}
          />
        </Section>
      </div>

      <ModelDetails jobId={job.id} sentiment={b.sentiment} lsa={b.topics?.lsa.topics ?? null} />

      <Section id="downloads-heading" title="Downloads">
        <Downloads jobId={job.id} topicsAvailable={topicsDone} />
      </Section>
    </div>
  );
}
