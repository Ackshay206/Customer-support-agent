// Talking to the backend: one streaming POST per turn, and one GET to restore a session.

import { API_URL } from "./config";
import type { ChatRequest, SessionData, TurnEvent } from "./types";

// Splits the SSE text received so far into whole events, keeping any half-received event in rest.
export function parseSse(buffer: string): { events: TurnEvent[]; rest: string } {
  const blocks = buffer.split("\n\n");
  const rest = blocks.pop() ?? "";
  const events = blocks.flatMap((block) =>
    block
      .split("\n")
      .filter((line) => line.startsWith("data: "))
      .map((line) => JSON.parse(line.slice("data: ".length)) as TurnEvent),
  );
  return { events, rest };
}

// Sends one message and calls onEvent for every event until the stream ends or is aborted.
export async function streamTurn(
  request: ChatRequest,
  onEvent: (event: TurnEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
    signal,
  });
  if (!response.ok || !response.body) {
    // 422 (bad input) and 429 (turn cap) come back as JSON with a detail message.
    const body = await response.json().catch(() => ({}));
    const detail = typeof body.detail === "string" ? body.detail : "The server couldn't take that message.";
    onEvent({ type: "error", kind: "http", message: detail, recoverable: true });
    return;
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    const parsed = parseSse(buffer + decoder.decode(value, { stream: true }));
    buffer = parsed.rest;
    parsed.events.forEach(onEvent);
  }
}

// The saved conversation for a session, or null when the server can't be reached.
export async function loadSession(sessionId: string): Promise<SessionData | null> {
  try {
    const response = await fetch(`${API_URL}/sessions/${sessionId}`);
    return response.ok ? ((await response.json()) as SessionData) : null;
  } catch {
    return null;
  }
}
