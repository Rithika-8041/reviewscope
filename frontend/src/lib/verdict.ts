/**
 * Turns the model's positive share into words. The bands are ReviewScope's own,
 * stated on the page, and are applied to the model's predictions only (never to
 * the site's own ratings).
 */

export const VERDICT_BANDS: { min: number; label: string }[] = [
  { min: 80, label: "Very positive" },
  { min: 65, label: "Mostly positive" },
  { min: 35, label: "Mixed" },
  { min: 20, label: "Mostly negative" },
  { min: 0, label: "Very negative" },
];

export function verdict(positivePct: number): string {
  return VERDICT_BANDS.find((b) => positivePct >= b.min)!.label;
}

/** A topic's name: its strongest few words. */
export function topicLabel(t: { words: { term: string }[] }, n = 3) {
  return t.words
    .slice(0, n)
    .map((w) => w.term)
    .join(", ");
}

export const pct = (v: number, digits = 0) => `${v.toFixed(digits)}%`;

/** A job's display name: the game or page title once known, else the label from URL checking. */
export const jobName = (job: { label: string; summary: { name?: string } }) => job.summary.name || job.label;

// Steam formats reviews with BBCode, and some pages leave HTML entities in text.
// For reading only; downloads keep the original text.
const BBCODE = /\[\/?(?:h[1-6]|b|i|u|s|strike|spoiler|noparse|code|list|olist|table|tr|th|td|hr|\*|url(?:=[^\]]*)?|quote(?:=[^\]]*)?|img)\]/gi;
const ENTITIES: Record<string, string> = { "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'", "&apos;": "'", "&nbsp;": " " };

export function displayText(s: string) {
  return s
    .replace(BBCODE, " ")
    .replace(/&(?:amp|lt|gt|quot|apos|nbsp|#39);/g, (m) => ENTITIES[m])
    .replace(/[ \t]{2,}/g, " ")
    .trim();
}
