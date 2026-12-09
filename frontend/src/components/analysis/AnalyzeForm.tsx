"use client";

/**
 * The link box. Submitting starts an analysis on the server (POST /api/jobs),
 * which validates the address first, then shows it below (?job=…).
 */

import { useState } from "react";
import { useRouter } from "next/navigation";
import { Loader2 } from "lucide-react";
import { api, ApiError } from "@/lib/api";

const MAX_REVIEWS = 300;

export function AnalyzeForm() {
  const router = useRouter();
  const [url, setUrl] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!url.trim()) {
      setError("Paste a link first.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const job = await api.createJob({ url, max_reviews: MAX_REVIEWS, language: "english" });
      setBusy(false);
      setUrl("");
      router.push(`/?job=${encodeURIComponent(job.id)}`);
    } catch (err) {
      setBusy(false);
      setError(
        err instanceof ApiError
          ? err.kind === "unreachable"
            ? "Can't reach the server. Is the backend running?"
            : err.message
          : "Something went wrong.",
      );
    }
  }

  return (
    <form onSubmit={onSubmit} noValidate>
      <div className="flex flex-col gap-3 sm:flex-row">
        <label htmlFor="review-url" className="sr-only">
          Link to a page of reviews
        </label>
        <input
          id="review-url"
          type="url"
          inputMode="url"
          autoComplete="url"
          spellCheck={false}
          placeholder="Paste a link, e.g. https://store.steampowered.com/app/413150/"
          value={url}
          onChange={(e) => {
            setUrl(e.target.value);
            setError(null);
          }}
          aria-invalid={Boolean(error)}
          aria-describedby={error ? "url-error" : undefined}
          className="h-14 min-w-0 flex-1 rounded-[var(--radius-tile)] border border-white/12 bg-white/[0.04] px-4 text-base text-paper backdrop-blur placeholder:text-faint focus:border-signal focus:outline-none"
        />
        <button
          type="submit"
          disabled={busy}
          className="inline-flex h-14 items-center justify-center gap-2 rounded-[var(--radius-tile)] bg-signal px-8 font-semibold text-ink transition-colors hover:bg-[#a9d1ff] disabled:cursor-wait disabled:opacity-75"
        >
          {busy && <Loader2 className="size-4 animate-spin" aria-hidden />}
          Analyse
        </button>
      </div>
      {error && (
        <p id="url-error" role="alert" className="mt-3 text-sm text-neg">
          {error}
        </p>
      )}
    </form>
  );
}
