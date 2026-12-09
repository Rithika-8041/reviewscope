/**
 * The headline: the model's overall reading in words, the counts behind it and
 * a split bar. Always over all analysed reviews (the filters further down don't
 * change it). Reviewers' own verdicts are shown beside it for comparison only.
 */

import type { DashboardData, JobStatus, SentimentSummary } from "@/lib/types";
import { jobName, verdict } from "@/lib/verdict";

export function Verdict({
  job,
  sentiment,
  totals,
}: {
  job: JobStatus;
  sentiment: SentimentSummary;
  totals: DashboardData["totals"];
}) {
  const s = sentiment.summary;
  const site = job.summary.source_label_counts;
  const siteLabelled = site ? site.positive + site.negative : 0;
  const steamScore = job.summary.review_score_desc;

  return (
    <section aria-labelledby="verdict-heading">
      <p className="text-muted">
        {jobName(job)}
        <span className="sr-only">: overall verdict</span>
      </p>
      <h2
        id="verdict-heading"
        className="mt-4 font-display text-[clamp(3rem,9vw,6.5rem)] font-semibold leading-[0.95] tracking-[-0.035em] text-paper"
      >
        {verdict(s.positive_pct)}
      </h2>
      <p className="mt-5 max-w-[60ch] text-lg leading-relaxed text-muted">
        Of the {s.n.toLocaleString()} reviews analysed, the model read{" "}
        <span className="text-paper">{s.positive.toLocaleString()} as positive</span> and{" "}
        <span className="text-paper">{s.negative.toLocaleString()} as negative</span>.
      </p>

      <div className="mt-8" role="img" aria-label={`${s.positive_pct}% positive, ${s.negative_pct}% negative`}>
        <div className="verdict-bar flex h-5 gap-[3px]">
          {s.positive > 0 && <div className="rounded-l-[4px] bg-pos" style={{ flexGrow: s.positive }} />}
          {s.negative > 0 && <div className="rounded-r-[4px] bg-neg" style={{ flexGrow: s.negative }} />}
        </div>
        <div className="mt-3 flex justify-between gap-6 text-sm">
          <span className="flex items-center gap-2 text-muted">
            <span className="size-2.5 rounded-full bg-pos" aria-hidden />
            Positive <span className="font-semibold tabular-nums text-paper">{s.positive_pct}%</span>
          </span>
          <span className="flex items-center gap-2 text-muted">
            Negative <span className="font-semibold tabular-nums text-paper">{s.negative_pct}%</span>
            <span className="size-2.5 rounded-full bg-neg" aria-hidden />
          </span>
        </div>
      </div>

      <dl className="mt-10 grid gap-x-10 gap-y-5 text-sm sm:grid-cols-2">
        <div>
          <dt className="text-faint">Collected</dt>
          <dd className="mt-1 text-paper">
            {totals.scraped.toLocaleString()} reviews
            {totals.removed_in_preprocessing > 0 && (
              <span className="text-muted">
                , of which {totals.removed_in_preprocessing.toLocaleString()} were empty or repeats and set aside
              </span>
            )}
            {job.summary.stopped_early && <span className="text-muted"> (stopped early)</span>}
          </dd>
        </div>
        {siteLabelled > 0 && site && (
          <div>
            <dt className="text-faint">The reviewers themselves</dt>
            <dd className="mt-1 text-paper">
              Recommended it in {Math.round((site.positive / siteLabelled) * 100)}% of these reviews
              {steamScore && <span className="text-muted">. Steam&apos;s overall rating: {steamScore}</span>}
            </dd>
          </div>
        )}
      </dl>
    </section>
  );
}
