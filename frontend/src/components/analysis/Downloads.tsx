/** Download links: plain links to the API, which sends each file as an attachment. */

import { api } from "@/lib/api";
import type { ExportKind } from "@/lib/types";

const FILES: { kind: ExportKind; name: string; detail: string; ext: string }[] = [
  { kind: "sentiment", name: "Sentiment of every review", detail: "Label, probability and main topic per review", ext: "CSV" },
  { kind: "topics", name: "Topics", detail: "LDA and LSA topics with their words and weights", ext: "CSV" },
  { kind: "report", name: "Summary report", detail: "The key numbers, model scores and topics", ext: "Markdown" },
  { kind: "raw", name: "Original reviews", detail: "Everything collected, with dates and votes", ext: "CSV" },
  { kind: "cleaned", name: "Cleaned reviews", detail: "Original and cleaned text side by side", ext: "CSV" },
];

export function Downloads({ jobId, topicsAvailable }: { jobId: string; topicsAvailable: boolean }) {
  return (
    <ul className="divide-y divide-line-soft border-y border-line-soft">
      {FILES.map((f) => {
        const disabled = f.kind === "topics" && !topicsAvailable;
        return (
          <li key={f.kind} className="flex flex-wrap items-center justify-between gap-x-6 gap-y-1 py-3.5">
            <span className="min-w-0">
              <span className="text-paper">{f.name}</span>
              <span className="block text-sm text-muted sm:inline sm:pl-3">
                {disabled ? "Topic modelling was skipped for this analysis" : f.detail}
              </span>
            </span>
            {disabled ? (
              <span className="text-sm text-faint">Unavailable</span>
            ) : (
              <a
                href={api.exportUrl(jobId, f.kind)}
                download
                className="text-sm font-medium text-signal underline decoration-signal/40 underline-offset-4 hover:decoration-signal"
              >
                Download {f.ext}
              </a>
            )}
          </li>
        );
      })}
    </ul>
  );
}
