/**
 * LDA topics as a ranked list: name (strongest words), how much of the
 * reviews it covers, how the reviews mainly about it lean, and an example.
 */

import type { LdaTopic } from "@/lib/types";
import { displayText, topicLabel } from "@/lib/verdict";

export function Topics({ topics }: { topics: LdaTopic[] }) {
  const sorted = [...topics].sort((a, b) => b.prevalence - a.prevalence);
  const top = Math.max(...sorted.map((t) => t.prevalence), 0.0001);

  return (
    <ol className="divide-y divide-line-soft">
      {sorted.map((t) => {
        const s = t.sentiment;
        const n = s ? s.positive + s.negative : 0;
        const raw = t.examples[0]?.excerpt;
        const example = raw ? displayText(raw) : null;
        return (
          <li key={t.id} className="grid gap-x-8 gap-y-3 py-6 first:pt-0 lg:grid-cols-[minmax(0,1fr)_15rem]">
            <div className="min-w-0">
              <h3 className="font-display text-xl font-semibold text-paper">{topicLabel(t)}</h3>
              <p className="mt-1 text-sm text-muted">{t.words.slice(3, 10).map((w) => w.term).join(", ")}</p>
              {example && (
                <blockquote className="mt-4 border-l-2 border-line pl-4 font-display text-[0.95rem] italic leading-relaxed text-paper/80">
                  {example}
                </blockquote>
              )}
            </div>
            <div className="space-y-4 text-sm lg:pt-1.5">
              <div>
                <div className="flex justify-between text-muted">
                  <span>Share of what is said</span>
                  <span className="tabular-nums text-paper">{(t.prevalence * 100).toFixed(0)}%</span>
                </div>
                <div className="mt-1.5 h-1.5 rounded-full bg-line-soft">
                  <div className="h-full rounded-full bg-signal" style={{ width: `${(t.prevalence / top) * 100}%` }} />
                </div>
              </div>
              {s && n > 0 && (
                <div>
                  <div className="flex justify-between text-muted">
                    <span>Reviews mainly about it</span>
                    <span className="tabular-nums text-paper">{n.toLocaleString()}</span>
                  </div>
                  <div className="mt-1.5 flex h-1.5 gap-[2px]" role="img" aria-label={`${s.positive} positive, ${s.negative} negative`}>
                    {s.positive > 0 && <div className="rounded-l-full bg-pos" style={{ flexGrow: s.positive }} />}
                    {s.negative > 0 && <div className="rounded-r-full bg-neg" style={{ flexGrow: s.negative }} />}
                  </div>
                  <p className="mt-1.5 text-xs text-faint">
                    {s.positive.toLocaleString()} positive, {s.negative.toLocaleString()} negative
                  </p>
                </div>
              )}
            </div>
          </li>
        );
      })}
    </ol>
  );
}
