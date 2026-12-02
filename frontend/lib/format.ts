// Small display helpers: citations in reply text, and numbers for the drawer.

// The agent cites [billing#double-charges], and often groups them: [a#b, c#d].
const CITATION = /\[([a-z0-9-]+#[a-z0-9-]+(?:,\s*[a-z0-9-]+#[a-z0-9-]+)*)\]/g;

// The reply text split into plain strings and cited passage ids, so ids can render as chips.
export function splitCitations(text: string): Array<string | { cite: string }> {
  const parts: Array<string | { cite: string }> = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    if (match.index > last) parts.push(text.slice(last, match.index));
    match[1].split(",").forEach((id) => parts.push({ cite: id.trim() }));
    last = match.index + match[0].length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

export function formatMs(ms: number): string {
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(2)} s`;
}

export function formatCost(usd: number): string {
  return `$${usd.toFixed(4)}`;
}

export function formatTokens(count: number): string {
  return count.toLocaleString("en-US");
}

// "pro" -> "Pro", for plan names in the header.
export function titleCase(word: string): string {
  return word.charAt(0).toUpperCase() + word.slice(1);
}
