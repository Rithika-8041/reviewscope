import Link from "next/link";

export default function NotFound() {
  return (
    <div className="py-16">
      <h1 className="font-display text-4xl font-semibold text-paper">This page doesn&apos;t exist</h1>
      <p className="mt-3 text-muted">Check the address, or start a new analysis from the home page.</p>
      <Link href="/" className="mt-6 inline-block rounded-[var(--radius-tile)] bg-signal px-5 py-2.5 text-sm font-semibold text-ink">
        Start an analysis
      </Link>
    </div>
  );
}
