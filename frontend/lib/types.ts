// The shapes the backend sends (SPEC §6.2) and the state the page keeps.

export type Mode = "chat" | "voice";
export type StepStatus = "running" | "done" | "failed" | "refused" | "not_run";

export type Step = { id: string; kind?: string; label: string; status: StepStatus; ms?: number; detail?: string };
export type Source = { id: string; doc: string; section: string; score: number };
export type Facts = { customer_id: string | null; tier: string | null; contract_status: string | null };
export type Totals = {
  ms?: number;
  input_tokens: number;
  output_tokens: number;
  cost: number;
  turns?: number;
  avg_ms?: number;
};
export type Check = { cited: number; valid: number; verified: boolean };

export type LlmTrace = {
  type: "trace";
  kind: "llm";
  label: string;
  model: string;
  status: "ok" | "failed";
  attempt: number;
  ms: number;
  prompt: { role: string; content: string; tool_calls?: string[] }[];
  output: string;
  tool_calls: string[];
  input_tokens: number;
  output_tokens: number;
  cost: number;
  error: string | null;
};

export type ToolTrace = {
  type: "trace";
  kind: "tool";
  name: string;
  args: Record<string, unknown>;
  result: string;
  artifact: Record<string, unknown> & { sources?: Source[]; verdict?: string; best?: number; reason?: string };
  ms: number;
  status: StepStatus;
};

export type Trace = LlmTrace | ToolTrace;

export type TurnEvent =
  | ({ type: "step" } & Step)
  | { type: "token"; text: string }
  | { type: "replace"; text: string }
  | { type: "sources"; items: Source[] }
  | Trace
  | ({ type: "facts" } & Facts)
  | ({ type: "check" } & Check)
  | { type: "done"; turn: Totals; session?: Totals }
  | { type: "error"; kind: string; message: string; recoverable: boolean };

export type Turn = {
  id: string;
  user: { text: string; mode: Mode };
  reply: string;
  steps: Step[];
  sources: Source[];
  traces: Trace[];
  check?: Check;
  totals?: Totals;
  error?: string;
  failed: boolean;
  // Voice turns only: ms from the end of speech to the first token and first audio.
  voice?: { toFirstToken?: number; toFirstAudio?: number };
};

export type Debug = { fail_tool: string | null; fail_model: "primary" | "all" | null };

export type ChatState = {
  sessionId: string;
  turns: Turn[];
  facts: Facts;
  session: Totals;
  busy: boolean;
  debug: Debug;
};

// GET /sessions/{id}
export type HistoryMessage =
  | { role: "user"; text: string; mode: Mode }
  | { role: "assistant"; text: string; steps: Step[]; sources: Source[] };
export type SavedTrace = { turn: number; mode: Mode; events: TurnEvent[]; totals: Totals };
export type SessionData = { messages: HistoryMessage[]; facts: Facts; traces: SavedTrace[]; totals: Totals };

export type ChatRequest = { session_id: string; text: string; mode: Mode; debug: Partial<Debug> };
