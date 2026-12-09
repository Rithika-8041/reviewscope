/**
 * The words most typical of positive reviews against negative ones, and the
 * reverse (log-odds ratio with an informative Dirichlet prior, ranked by z).
 */

import type { DashboardData } from "@/lib/types";

type Word = DashboardData["distinctive"]["positive"][number];

function List({ title, words, side }: { title: string; words: Word[]; side: "positive" | "negative" }) {
  const max = Math.max(...words.map((w) => Math.abs(w.z)), 0.0001);
  const bar = side === "positive" ? "bg-pos" : "bg-neg";
  return (
    <div>
      <h3 className="mb-3 flex items-center gap-2 text-sm text-muted">
        <span className={`size-2.5 rounded-full ${bar}`} aria-hidden />
        {title}
      </h3>
      {words.length === 0 ? (
        <p className="text-sm text-faint">No word stands out.</p>
      ) : (
        <ol className="space-y-2">
          {words.map((w) => {
            const own = side === "positive" ? w.positive_count : w.negative_count;
            const other = side === "positive" ? w.negative_count : w.positive_count;
            return (
              <li
                key={w.term}
                className="grid grid-cols-[minmax(0,8rem)_1fr] items-center gap-3"
                title={`${own} times in ${side} reviews, ${other} in ${side === "positive" ? "negative" : "positive"} ones`}
              >
                <span className="truncate text-paper">{w.term}</span>
                <span className={`h-1.5 rounded-full ${bar}`} style={{ width: `${(Math.abs(w.z) / max) * 100}%` }} />
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}

export function WordLists({ distinctive }: { distinctive: DashboardData["distinctive"] }) {
  if (!distinctive.available) {
    return <p className="text-sm text-muted">This needs both positive and negative reviews in the selected dates.</p>;
  }
  return (
    <div className="grid gap-10 sm:grid-cols-2">
      <List title="Positive reviews" words={distinctive.positive.slice(0, 10)} side="positive" />
      <List title="Negative reviews" words={distinctive.negative.slice(0, 10)} side="negative" />
    </div>
  );
}
