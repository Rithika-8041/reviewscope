"use client";

/** One row of filters for the sections below it: predicted sentiment and a date range. */

import clsx from "clsx";
import { RotateCcw } from "lucide-react";
import type { DashboardFilters, Sentiment } from "@/lib/types";

export function FilterBar({
  value,
  onChange,
  bounds,
}: {
  value: DashboardFilters;
  onChange: (f: DashboardFilters) => void;
  bounds: [string, string] | null;
}) {
  const options: [Sentiment | undefined, string][] = [
    [undefined, "All reviews"],
    ["positive", "Positive"],
    ["negative", "Negative"],
  ];
  const active = Boolean(value.sentiment || value.date_from || value.date_to);
  const min = bounds?.[0]?.slice(0, 10);
  const max = bounds?.[1]?.slice(0, 10);
  const input =
    "rounded-md border border-line bg-ink-deep px-3 py-1.5 text-sm text-paper [color-scheme:dark] focus:border-signal focus:outline-none";

  return (
    <div
      role="group"
      aria-label="Dashboard filters"
      className="z-10 flex flex-wrap items-end gap-x-6 gap-y-3 rounded-[var(--radius-panel)] border border-line bg-[#081429]/95 px-4 py-3.5 backdrop-blur lg:sticky lg:top-3"
    >
      <div>
        <p className="mb-1.5 text-xs text-faint">Show</p>
        <div className="flex rounded-md border border-line bg-ink-deep p-0.5 text-sm">
          {options.map(([s, label]) => (
            <button
              key={label}
              type="button"
              aria-pressed={value.sentiment === s}
              onClick={() => onChange({ ...value, sentiment: s })}
              className={clsx(
                "rounded px-3 py-1.5",
                value.sentiment === s ? "bg-panel-2 text-paper" : "text-muted hover:text-paper",
              )}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {bounds ? (
        <div className="flex flex-wrap items-end gap-3">
          <label className="text-xs text-faint">
            <span className="mb-1.5 block">From</span>
            <input
              type="date"
              min={min}
              max={value.date_to ?? max}
              value={value.date_from ?? ""}
              onChange={(e) => onChange({ ...value, date_from: e.target.value || undefined })}
              className={input}
            />
          </label>
          <label className="text-xs text-faint">
            <span className="mb-1.5 block">To</span>
            <input
              type="date"
              min={value.date_from ?? min}
              max={max}
              value={value.date_to ?? ""}
              onChange={(e) => onChange({ ...value, date_to: e.target.value || undefined })}
              className={input}
            />
          </label>
        </div>
      ) : (
        <p className="pb-2 text-xs text-faint">These reviews have no dates, so there is no date filter.</p>
      )}

      {active && (
        <button
          type="button"
          onClick={() => onChange({})}
          className="ml-auto inline-flex items-center gap-1.5 pb-1.5 text-sm text-muted hover:text-paper"
        >
          <RotateCcw className="size-3.5" aria-hidden /> Clear filters
        </button>
      )}
    </div>
  );
}
