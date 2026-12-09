"use client";

/**
 * While an analysis runs: one bar and one line of plain status. Collecting is
 * by far the slowest part, so it carries most of the bar's length.
 */

import { useState } from "react";
import { api } from "@/lib/api";
import type { JobStatus, StageName } from "@/lib/types";
import { jobName } from "@/lib/verdict";

const WEIGHT: Record<StageName, number> = {
  scraping: 0.62,
  preprocessing: 0.08,
  representation: 0.06,
  sentiment: 0.1,
  topics: 0.14,
};

const DOING: Record<StageName, string> = {
  scraping: "Collecting reviews",
  preprocessing: "Cleaning up the text",
  representation: "Counting words and phrases",
  sentiment: "Reading the sentiment of each review",
  topics: "Finding the topics people raise",
};

function progress(job: JobStatus) {
  let done = 0;
  for (const s of job.stages) {
    const w = WEIGHT[s.name];
    if (s.status === "completed" || s.status === "skipped" || s.status === "stopped") done += w;
    else if (s.status === "running")
      done += s.name === "scraping" ? w * Math.min(1, job.collected / Math.max(1, job.target)) : w * 0.5;
  }
  return Math.min(0.99, done);
}

export function Progress({ job }: { job: JobStatus }) {
  const [stopping, setStopping] = useState(false);
  const current = job.stages.find((s) => s.status === "running")?.name ?? job.stage;
  const p = progress(job);
  const line =
    current === "scraping"
      ? `${DOING.scraping}: ${job.collected.toLocaleString()} of up to ${job.target.toLocaleString()}`
      : DOING[current];

  return (
    <div className="max-w-3xl">
      <p className="text-sm text-muted">Reading reviews of</p>
      <h2 className="mt-1 font-display text-[clamp(2rem,5vw,3.25rem)] font-semibold leading-tight tracking-[-0.02em] text-paper">
        {jobName(job)}
      </h2>
      <p className="mt-2 truncate text-sm text-faint">{job.url}</p>

      <div
        className="relative mt-10 h-2 overflow-hidden rounded-full bg-line-soft"
        role="progressbar"
        aria-label="Analysis progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(p * 100)}
      >
        <div className="h-full rounded-full bg-signal transition-[width] duration-700 ease-out" style={{ width: `${p * 100}%` }} />
        <div className="progress-sweep absolute inset-y-0 left-0 w-1/3 bg-gradient-to-r from-transparent via-white/15 to-transparent" />
      </div>
      <div className="mt-4 flex flex-wrap items-baseline justify-between gap-4">
        <p className="text-paper" aria-live="polite">
          {line}
        </p>
        <span className="text-sm tabular-nums text-muted">{Math.round(p * 100)}%</span>
      </div>

      {current === "scraping" && job.status === "running" && (
        <button
          type="button"
          disabled={stopping || job.collected === 0}
          onClick={() => {
            setStopping(true);
            api.cancelJob(job.id).catch(() => setStopping(false));
          }}
          className="mt-8 rounded-[var(--radius-tile)] border border-line px-4 py-2 text-sm text-paper transition-colors hover:border-signal disabled:opacity-50"
        >
          {stopping ? "Stopping" : "Stop collecting and analyse what's here"}
        </button>
      )}
    </div>
  );
}
