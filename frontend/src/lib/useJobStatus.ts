"use client";

/**
 * Fetch a job's status and keep polling while it is queued or running.
 * Shared by every stage page so they all agree on what the job is doing.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError } from "./api";
import type { JobStatus, StageName, StageState } from "./types";

const POLL_MS = 1200;

export function useJobStatus(jobId: string | null) {
  const [job, setJob] = useState<JobStatus | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [nonce, setNonce] = useState(0); // bump to restart polling (e.g. after a re-run)
  const failures = useRef(0);

  useEffect(() => {
    if (!jobId) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      try {
        const j = await api.getJob(jobId);
        if (cancelled) return;
        failures.current = 0;
        setError(null);
        setJob(j);
        if (j.status === "queued" || j.status === "running") timer = setTimeout(tick, POLL_MS);
      } catch (e) {
        if (cancelled) return;
        const err = e instanceof ApiError ? e : new ApiError("Couldn't load the analysis.", "http");
        setError(err);
        if (err.code === "job_not_found") return; // final: nothing to poll
        failures.current += 1;
        timer = setTimeout(tick, Math.min(POLL_MS * 2 ** failures.current, 15_000)); // back off
      }
    };
    tick();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [jobId, nonce]);

  /** Apply a fresh job object (e.g. from a POST) and resume polling. */
  const restart = useCallback((next?: JobStatus) => {
    if (next) setJob(next);
    setNonce((n) => n + 1);
  }, []);

  return { job, error, restart };
}

export function stageStatus(job: JobStatus | null, name: StageName): StageState | null {
  return job?.stages.find((s) => s.name === name)?.status ?? null;
}

export const isBusy = (job: JobStatus | null) => job?.status === "queued" || job?.status === "running";
