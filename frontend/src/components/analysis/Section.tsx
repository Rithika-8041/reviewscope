/**
 * The page reads like a report: each section's heading sits in a narrow left
 * column on wide screens, its content on the right.
 */

export function Section({
  id,
  title,
  note,
  children,
}: {
  id: string;
  title: string;
  note?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section aria-labelledby={id} className="grid gap-6 border-t border-line-soft pt-10 md:grid-cols-[14rem_minmax(0,1fr)] md:gap-12">
      <div>
        <h2 id={id} className="font-display text-2xl font-semibold tracking-[-0.01em] text-paper">
          {title}
        </h2>
        {note && <div className="mt-2 text-sm leading-relaxed text-muted">{note}</div>}
      </div>
      <div className="min-w-0">{children}</div>
    </section>
  );
}

export function Notice({ children, tone = "plain" }: { children: React.ReactNode; tone?: "plain" | "error" }) {
  return (
    <div
      role={tone === "error" ? "alert" : undefined}
      className={
        tone === "error"
          ? "rounded-[var(--radius-tile)] border border-neg/40 bg-neg/10 p-4 text-sm text-paper"
          : "rounded-[var(--radius-tile)] border border-line-soft p-4 text-sm text-muted"
      }
    >
      {children}
    </div>
  );
}
