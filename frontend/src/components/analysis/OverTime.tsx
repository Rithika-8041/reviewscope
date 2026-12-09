"use client";

/** Reviews per day, week or month, stacked by predicted sentiment. */

import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { DashboardData } from "@/lib/types";

const axisTick = { fill: "var(--color-muted)", fontSize: 12 };

function bucketLabel(iso: string, gran: string | null) {
  const d = new Date(iso + "T00:00:00");
  if (gran === "month") return d.toLocaleDateString(undefined, { month: "short", year: "2-digit" });
  return d.toLocaleDateString(undefined, { day: "numeric", month: "short" });
}

function TipBox({
  active,
  payload,
  label,
  gran,
}: {
  active?: boolean;
  payload?: { name: string; value: number }[];
  label?: string;
  gran: string;
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-md border border-line bg-ink-deep px-3 py-2 text-xs shadow-lg">
      <p className="mb-1 text-paper">
        {gran === "week" ? "Week of " : ""}
        {label}
      </p>
      {payload.map((p) => (
        <p key={p.name} className="tabular-nums text-muted">
          {p.name}: <span className="text-paper">{p.value.toLocaleString()}</span>
        </p>
      ))}
    </div>
  );
}

export function OverTime({ series }: { series: DashboardData["time_series"] }) {
  if (!series.granularity || series.buckets.length === 0) {
    return (
      <p className="text-sm text-muted">
        {series.undated
          ? "These reviews have no dates, so they can't be shown over time."
          : "No dated reviews match these filters."}
      </p>
    );
  }
  const data = series.buckets.map((b) => ({ label: bucketLabel(b.start, series.granularity), Positive: b.positive, Negative: b.negative }));
  const thin = data.length > 60;

  return (
    <figure>
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3 text-sm text-muted">
        <figcaption>Reviews per {series.granularity}, by predicted sentiment</figcaption>
        <ul className="flex gap-4" aria-label="Legend">
          <li className="flex items-center gap-1.5">
            <span className="size-2.5 rounded-full bg-pos" aria-hidden />
            Positive
          </li>
          <li className="flex items-center gap-1.5">
            <span className="size-2.5 rounded-full bg-neg" aria-hidden />
            Negative
          </li>
        </ul>
      </div>
      <div className="h-64" role="img" aria-label={`Sentiment per ${series.granularity} over ${data.length} periods`}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} maxBarSize={36} margin={{ top: 4, right: 4, bottom: 0, left: -16 }}>
            <CartesianGrid vertical={false} stroke="var(--color-line-soft)" />
            <XAxis dataKey="label" tickLine={false} axisLine={false} tick={axisTick} minTickGap={20} />
            <YAxis allowDecimals={false} tickLine={false} axisLine={false} tick={axisTick} />
            <Tooltip cursor={{ fill: "rgb(140 194 255 / 0.06)" }} content={<TipBox gran={series.granularity} />} />
            <Bar dataKey="Positive" stackId="s" fill="var(--color-pos)" stroke="var(--color-ink)" strokeWidth={thin ? 0 : 2} isAnimationActive={false} />
            <Bar
              dataKey="Negative"
              stackId="s"
              fill="var(--color-neg)"
              stroke="var(--color-ink)"
              strokeWidth={thin ? 0 : 2}
              radius={[3, 3, 0, 0]}
              isAnimationActive={false}
            />
          </BarChart>
        </ResponsiveContainer>
      </div>
      {series.undated > 0 && (
        <p className="mt-3 text-xs text-faint">{series.undated.toLocaleString()} reviews without a date aren&apos;t shown.</p>
      )}
    </figure>
  );
}
