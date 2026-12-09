/**
 * Shared metric displays: headline scores, a 2×2 confusion matrix and a
 * per-class table. Used for both the model's test results and the separate
 * comparison with reviewers' own verdicts.
 */

import clsx from "clsx";
import type { Metrics, Sentiment } from "@/lib/types";

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const NAME: Record<Sentiment, string> = { positive: "Positive", negative: "Negative" };

export function ScoreTiles({ m }: { m: Metrics }) {
  const tiles: [string, number, string][] = [
    ["Accuracy", m.accuracy, `vs ${pct(m.majority_baseline)} by always guessing the commoner label`],
    ["Precision", m.macro.precision, "macro average of both classes"],
    ["Recall", m.macro.recall, "macro average of both classes"],
    ["F1 score", m.macro.f1, "macro average of both classes"],
  ];
  return (
    <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-[var(--radius-tile)] border border-line-soft bg-line-soft lg:grid-cols-4">
      {tiles.map(([label, v, note]) => (
        <div key={label} className="bg-ink p-4">
          <dt className="text-xs text-faint">{label}</dt>
          <dd className="mt-1 font-display text-2xl font-semibold tabular-nums text-paper">{pct(v)}</dd>
          <dd className="mt-0.5 text-xs leading-snug text-muted">{note}</dd>
        </div>
      ))}
    </dl>
  );
}

export function ConfusionMatrix({ m, actualLabel = "Actual", caption }: { m: Metrics; actualLabel?: string; caption?: string }) {
  const { labels, matrix } = m.confusion_matrix;
  const max = Math.max(...matrix.flat(), 1);
  const total = matrix.flat().reduce((a, b) => a + b, 0) || 1;
  return (
    <figure>
      <table className="w-full border-collapse text-sm">
        <caption className="sr-only">{caption ?? "Confusion matrix"}</caption>
        <thead>
          <tr>
            <th />
            <th colSpan={2} scope="colgroup" className="pb-2 text-center text-xs font-medium text-faint">
              Predicted
            </th>
          </tr>
          <tr>
            <th className="w-28" />
            {labels.map((l) => (
              <th key={l} scope="col" className="pb-2 text-center text-xs font-medium text-muted">
                {NAME[l]}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {labels.map((actual, i) => (
            <tr key={actual}>
              <th scope="row" className="pr-3 text-right text-xs font-medium text-muted">
                <span className="block text-[0.65rem] text-faint">{actualLabel}</span>
                {NAME[actual]}
              </th>
              {labels.map((pred, j) => {
                const v = matrix[i][j];
                const correct = i === j;
                return (
                  <td key={pred} className="p-1">
                    <div
                      className={clsx(
                        "flex h-20 flex-col items-center justify-center rounded-lg border",
                        correct ? "border-signal/40" : "border-line-soft",
                      )}
                      style={{ background: `rgb(140 194 255 / ${0.04 + (v / max) * 0.3})` }}
                    >
                      <span className="font-display text-2xl font-semibold tabular-nums text-paper">{v}</span>
                      <span className="text-[0.68rem] text-muted">
                        {correct ? "correct" : "wrong"}, {Math.round((v / total) * 100)}%
                      </span>
                    </div>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      {caption && <figcaption className="mt-2 text-xs text-faint">{caption}</figcaption>}
    </figure>
  );
}

export function PerClassTable({ m }: { m: Metrics }) {
  return (
    <table className="w-full border-collapse text-sm">
      <thead>
        <tr className="text-xs text-faint">
          <th className="py-1.5 pr-3 text-left font-medium">Class</th>
          <th className="py-1.5 pr-3 text-right font-medium">Precision</th>
          <th className="py-1.5 pr-3 text-right font-medium">Recall</th>
          <th className="py-1.5 pr-3 text-right font-medium">F1</th>
          <th className="py-1.5 text-right font-medium">Reviews</th>
        </tr>
      </thead>
      <tbody>
        {(["positive", "negative"] as Sentiment[]).map((l) => {
          const c = m.per_class[l];
          return (
            <tr key={l} className="border-t border-line-soft">
              <td className="py-1.5 pr-3">
                <span className={clsx("mr-2 inline-block size-2 rounded-full", l === "positive" ? "bg-pos" : "bg-neg")} />
                <span className="text-paper">{NAME[l]}</span>
              </td>
              <td className="py-1.5 pr-3 text-right tabular-nums text-muted">{pct(c.precision)}</td>
              <td className="py-1.5 pr-3 text-right tabular-nums text-muted">{pct(c.recall)}</td>
              <td className="py-1.5 pr-3 text-right tabular-nums text-muted">{pct(c.f1)}</td>
              <td className="py-1.5 text-right tabular-nums text-muted">{c.support.toLocaleString()}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
