"use client";

/**
 * The whole app on one page: the name, the link box, and below it the
 * analysis named by ?job= (progress while it runs, then the results).
 */

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Loader2 } from "lucide-react";
import { useJobStatus } from "@/lib/useJobStatus";
import { jobName } from "@/lib/verdict";
import { AnalyzeForm } from "./AnalyzeForm";
import { Progress } from "./Progress";
import { Results } from "./Results";

export function Home() {
  const jobId = useSearchParams().get("job");
  return (
    <Shell compact={Boolean(jobId)}>
      {jobId && <Analysis key={jobId} jobId={jobId} />}
    </Shell>
  );
}

export function Shell({ compact = false, children }: { compact?: boolean; children?: React.ReactNode }) {
  return (
    <>
      <h1 className={compact ? "mb-8" : "mb-10 pt-[8vh]"}>
        <Link
          href="/"
          className={
            compact
              ? "font-display text-3xl font-semibold tracking-[-0.02em] text-paper"
              : "font-display text-[clamp(3.25rem,10vw,6.5rem)] font-semibold leading-none tracking-[-0.04em] text-paper"
          }
        >
          ReviewScope
        </Link>
      </h1>
      <AnalyzeForm />
      {children && <div className="mt-16">{children}</div>}
    </>
  );
}

function Message({ tone, children }: { tone: "warn" | "error"; children: React.ReactNode }) {
  return (
    <div className={`border-l-2 pl-4 text-paper ${tone === "warn" ? "border-warn" : "border-neg"}`} role="alert">
      {children}
    </div>
  );
}

function Analysis({ jobId }: { jobId: string }) {
  const { job, error } = useJobStatus(jobId);

  if (error?.code === "job_not_found") {
    return <Message tone="warn">That analysis has expired. Paste the link again.</Message>;
  }
  if (!job) {
    return error ? (
      <Message tone="error">{error.message}</Message>
    ) : (
      <p className="flex items-center gap-2 text-muted">
        <Loader2 className="size-4 animate-spin" aria-hidden /> Loading
      </p>
    );
  }
  if (job.status === "queued" || job.status === "running") return <Progress job={job} />;
  if (job.status === "failed") {
    return (
      <Message tone="error">
        <p>{jobName(job)} couldn&apos;t be analysed.</p>
        <p className="mt-1 text-sm leading-relaxed text-muted">{job.error?.message ?? job.message}</p>
      </Message>
    );
  }
  return <Results job={job} />;
}
