"use client";

/**
 * Everything behind the headline numbers, closed by default and loaded only
 * when opened: the model's test results, the check against reviewers' own
 * verdicts, what cleaning did, the strongest TF-IDF terms and phrases, and the
 * LSA topics.
 */

import { useEffect, useState } from "react";
import { ChevronDown, Loader2 } from "lucide-react";
import { api } from "@/lib/api";
import type { LsaTopic, ModelCard, PreprocessSummary, RepresentationSummary, SentimentSummary } from "@/lib/types";
import { topicLabel, VERDICT_BANDS } from "@/lib/verdict";
import { ConfusionMatrix, ScoreTiles } from "@/components/sentiment/MetricsBlocks";

type Loaded = { card: ModelCard; rep: RepresentationSummary | null; prep: PreprocessSummary | null };

function Block({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="border-t border-line-soft pt-8 first:border-t-0 first:pt-0">
      <h3 className="font-display text-lg font-semibold text-paper">{title}</h3>
      <div className="mt-3">{children}</div>
    </div>
  );
}

const p = "max-w-[68ch] text-sm leading-relaxed text-muted";

export function ModelDetails({
  jobId,
  sentiment,
  lsa,
}: {
  jobId: string;
  sentiment: SentimentSummary;
  lsa: LsaTopic[] | null;
}) {
  const [open, setOpen] = useState(false);
  const [data, setData] = useState<Loaded | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open || data) return;
    let cancelled = false;
    Promise.all([
      api.getModelCard(),
      api.getRepresentation(jobId).catch(() => null),
      api.getPreprocessing(jobId).catch(() => null),
    ])
      .then(([card, rep, prep]) => !cancelled && setData({ card, rep, prep }))
      .catch((e) => !cancelled && setError(e instanceof Error ? e.message : "Couldn't load the model details."));
    return () => {
      cancelled = true;
    };
  }, [open, data, jobId]);

  return (
    <details
      className="group rounded-[var(--radius-panel)] border border-line-soft"
      onToggle={(e) => setOpen((e.currentTarget as HTMLDetailsElement).open)}
    >
      <summary className="flex cursor-pointer list-none items-center justify-between gap-4 px-5 py-4 sm:px-6 [&::-webkit-details-marker]:hidden">
        <span className="font-display text-xl font-semibold text-paper">Model details</span>
        <ChevronDown className="size-5 shrink-0 text-muted transition-transform group-open:rotate-180" aria-hidden />
      </summary>

      <div className="space-y-8 border-t border-line-soft px-5 py-8 sm:px-6">
        {error && <p className="text-sm text-neg">{error}</p>}
        {!data && !error && (
          <p className="flex items-center gap-2 text-sm text-muted">
            <Loader2 className="size-4 animate-spin" aria-hidden /> Loading
          </p>
        )}
        {data && <Details d={data} sentiment={sentiment} lsa={lsa} />}
      </div>
    </details>
  );
}

function Details({ d, sentiment, lsa }: { d: Loaded; sentiment: SentimentSummary; lsa: LsaTopic[] | null }) {
  const { card, rep, prep } = d;
  const m = card.test_metrics;
  const hp = card.hyperparameters;
  const agree = sentiment.agreement;

  return (
    <>
      <Block title="The sentiment model">
        <p className={p}>
          A Multinomial Naive Bayes classifier trained on {card.dataset.size.toLocaleString()} {card.dataset.domain} from {card.dataset.name},
          using TF-IDF weights of single words{hp.ngram_range[1] > 1 ? " and word pairs" : ""} (smoothing α ={" "}
          {hp.alpha}, chosen by {card.cross_validation.folds}-fold cross-validation). These are its results on{" "}
          {card.split.test.toLocaleString()} reviews it never saw in training:
        </p>
        <div className="mt-5 grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_18rem]">
          <ScoreTiles m={m} />
          <ConfusionMatrix m={m} caption="Rows are the true labels of the test reviews, columns what the model said." />
        </div>
        <p className={`${p} mt-4`}>
          The model learned from movie reviews, so words that matter only for games or products can be unknown to it, and
          it reads such reviews less reliably than its test score suggests.
        </p>
      </Block>

      {agree && (
        <Block title="Compared with the reviewers' own verdicts">
          <p className={p}>
            {sentiment.labelled_reviews.toLocaleString()} of these reviews carry the reviewer&apos;s own recommendation. The
            model never sees it; it is used only for this check.
          </p>
          <div className="mt-5 grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_18rem]">
            <ScoreTiles m={agree} />
            <ConfusionMatrix m={agree} actualLabel="Reviewer" caption="Rows are what the reviewer said, columns what the model said." />
          </div>
        </Block>
      )}

      {prep && (
        <Block title="Text processing">
          <p className={p}>
            Each review was lower-cased, stripped of HTML, links and markup, its contractions expanded, split into words,
            cleared of common stopwords (keeping not, no, nor and never), and reduced to dictionary forms by WordNet
            lemmatisation. Empty reviews and repeats were set aside.
          </p>
          <dl className="mt-5 grid grid-cols-2 gap-x-8 gap-y-4 text-sm sm:grid-cols-4">
            <Stat label="Reviews kept" value={prep.stats.kept} of={prep.stats.total_reviews} />
            <Stat label="Empty after cleaning" value={prep.stats.removed_empty} />
            <Stat label="Repeats" value={prep.stats.removed_duplicate} />
            <Stat label="Negations kept" value={prep.stats.negations_kept} />
            <Stat label="Words before" value={prep.stats.words_before} />
            <Stat label="Words after" value={prep.stats.words_after} />
            <Stat label="Vocabulary before" value={prep.stats.vocab_before} />
            <Stat label="Vocabulary after" value={prep.stats.vocab_after} />
          </dl>
        </Block>
      )}

      {rep && (
        <Block title="Strongest terms and phrases">
          <p className={p}>
            {rep.n_docs.toLocaleString()} reviews × {rep.vocab_size.toLocaleString()} distinct words, a matrix that is{" "}
            {(rep.sparsity * 100).toFixed(1)}% zeros. Terms ranked by mean TF-IDF weight; phrases by how often they occur.
          </p>
          <div className="mt-5 grid gap-8 sm:grid-cols-3">
            <Terms title="TF-IDF terms" items={rep.tfidf_top.slice(0, 12).map((t) => [t.term, t.mean_tfidf.toFixed(3)])} />
            <Terms title="Word pairs" items={rep.bigrams.slice(0, 12).map((b) => [b.ngram, b.count.toLocaleString()])} />
            <Terms title="Word triples" items={rep.trigrams.slice(0, 12).map((b) => [b.ngram, b.count.toLocaleString()])} />
          </div>
        </Block>
      )}

      {lsa && lsa.length > 0 && (
        <Block title="Topics by LSA">
          <p className={p}>
            Latent Semantic Analysis (truncated SVD of the TF-IDF matrix) as a second view of the topics. Importance is each
            component&apos;s share of the squared singular values.
          </p>
          <ol className="mt-5 divide-y divide-line-soft text-sm">
            {lsa.map((t) => (
              <li key={t.id} className="flex items-baseline justify-between gap-4 py-2.5">
                <span className="min-w-0">
                  <span className="text-paper">{topicLabel(t)}</span>
                  <span className="text-muted">, {t.words.slice(3, 7).map((w) => w.term).join(", ")}</span>
                </span>
                <span className="shrink-0 tabular-nums text-muted">{(t.importance * 100).toFixed(1)}%</span>
              </li>
            ))}
          </ol>
        </Block>
      )}

      <Block title="How the verdict is worded">
        <p className={p}>
          From the share the model read as positive:{" "}
          {VERDICT_BANDS.map((b, i) => {
            const upper = i === 0 ? null : VERDICT_BANDS[i - 1].min;
            const range = upper === null ? `${b.min}% or more` : b.min === 0 ? `under ${upper}%` : `${b.min} to ${upper - 1}%`;
            return `${b.label.toLowerCase()} for ${range}`;
          }).join("; ")}
          .
        </p>
      </Block>
    </>
  );
}

function Stat({ label, value, of }: { label: string; value: number; of?: number }) {
  return (
    <div>
      <dt className="text-faint">{label}</dt>
      <dd className="mt-0.5 tabular-nums text-paper">
        {value.toLocaleString()}
        {of !== undefined && <span className="text-muted"> of {of.toLocaleString()}</span>}
      </dd>
    </div>
  );
}

function Terms({ title, items }: { title: string; items: [string, string][] }) {
  return (
    <div>
      <h4 className="mb-2 text-sm text-muted">{title}</h4>
      <ol className="space-y-1.5 text-sm">
        {items.map(([term, v]) => (
          <li key={term} className="flex justify-between gap-3">
            <span className="truncate text-paper">{term}</span>
            <span className="tabular-nums text-faint">{v}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}
