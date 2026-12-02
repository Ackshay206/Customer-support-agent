import { TOOL_NAMES } from "@/lib/config";
import { formatCost, formatMs, formatTokens } from "@/lib/format";
import type { ChatState, Debug, LlmTrace, ToolTrace, Trace, Turn } from "@/lib/types";

type Props = { state: ChatState; onDebug: (debug: Debug) => void };

const STATUS_STYLE: Record<string, string> = {
  ok: "text-ok", done: "text-ok", failed: "text-bad", refused: "text-warn", not_run: "text-muted",
};

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg bg-canvas px-3 py-2">
      <div className="text-xs text-muted">{label}</div>
      <div className="font-mono text-sm">{value}</div>
    </div>
  );
}

function LlmRow({ trace }: { trace: LlmTrace }) {
  const next = trace.tool_calls.length ? trace.tool_calls.join(", ") : "answer";
  return (
    <li className="rounded-lg border border-line px-3 py-2">
      <div className="flex items-center gap-2 text-[13px]">
        <span className="flex-1">LLM · {trace.label} → {next}</span>
        <span className={`font-mono text-xs ${STATUS_STYLE[trace.status]}`}>{formatMs(trace.ms)}</span>
      </div>
      <div className="font-mono text-xs text-muted">
        {trace.model} · {formatTokens(trace.input_tokens + trace.output_tokens)} tok · {formatCost(trace.cost)}
        {trace.attempt > 1 && ` · attempt ${trace.attempt}`}
      </div>
      {trace.error && <div className="mt-1 text-xs text-bad">{trace.error}</div>}
      <details className="mt-1">
        <summary className="cursor-pointer text-xs text-accent">show prompt</summary>
        <pre className="mt-1 max-h-72 overflow-auto whitespace-pre-wrap rounded bg-canvas p-2 font-mono text-[11px] leading-4">
          {trace.prompt.map((message) => `${message.role.toUpperCase()}  ${message.content}${message.tool_calls ? `  → ${message.tool_calls.join(", ")}` : ""}`).join("\n\n")}
          {`\n\nOUTPUT  ${trace.output || "(tool calls only)"}`}
        </pre>
      </details>
    </li>
  );
}

function ToolRow({ trace }: { trace: ToolTrace }) {
  const sources = trace.artifact.sources ?? [];
  return (
    <li className="rounded-lg border border-line px-3 py-2">
      <div className="flex items-center gap-2 text-[13px]">
        <span className="flex-1">{trace.status === "refused" || trace.status === "not_run" ? "Guard" : "Tool"} · {trace.name}</span>
        <span className={`font-mono text-xs ${STATUS_STYLE[trace.status] ?? "text-muted"}`}>
          {trace.status === "done" ? formatMs(trace.ms) : trace.status}
        </span>
      </div>
      <div className="break-all font-mono text-xs text-muted">{JSON.stringify(trace.args)}</div>
      <div className="mt-1 line-clamp-3 text-xs text-body">→ {trace.result}</div>
      {trace.artifact.verdict && (
        <div className="mt-1 text-xs text-body">
          Grader: <span className="font-medium">{trace.artifact.verdict}</span>
          {trace.artifact.best != null && ` · best score ${trace.artifact.best.toFixed(2)}`}
          {trace.artifact.reason && ` · ${trace.artifact.reason}`}
        </div>
      )}
      {sources.length > 0 && (
        <ul className="mt-1 font-mono text-[11px] text-muted">
          {sources.map((source) => <li key={source.id}>{source.score.toFixed(2)}  {source.id}</li>)}
        </ul>
      )}
    </li>
  );
}

function TraceRow({ trace }: { trace: Trace }) {
  return trace.kind === "llm" ? <LlmRow trace={trace} /> : <ToolRow trace={trace} />;
}

function TurnTrace({ turn, index, open }: { turn: Turn; index: number; open: boolean }) {
  const totals = turn.totals;
  return (
    <details open={open} className="rounded-xl border border-line bg-surface">
      <summary className="cursor-pointer px-3 py-2 text-[13px]">
        <span className="font-semibold">Turn {index + 1}</span> · {turn.user.mode}
        {totals && (
          <span className="font-mono text-xs text-muted">
            {" "}· {formatMs(totals.ms ?? 0)} · {formatTokens(totals.input_tokens + totals.output_tokens)} tok · {formatCost(totals.cost)}
          </span>
        )}
      </summary>
      <ul className="flex flex-col gap-2 px-3 pb-3">
        {turn.traces.map((trace, traceIndex) => <TraceRow key={traceIndex} trace={trace} />)}
        {turn.check && (
          <li className="rounded-lg border border-line px-3 py-2 text-[13px]">
            Check · {turn.check.cited} cited · {turn.check.valid} valid
            <span className={`ml-2 text-xs ${turn.check.verified ? "text-ok" : "text-warn"}`}>
              {turn.check.verified ? "verified" : "unverified"}
            </span>
          </li>
        )}
      </ul>
    </details>
  );
}

// The drawer's switches: force a tool or the models to fail, to watch the fallbacks work.
function DebugSwitches({ debug, onDebug }: { debug: Debug; onDebug: (debug: Debug) => void }) {
  const select = "mt-1 w-full rounded-lg border border-line-strong bg-surface px-2 py-1.5 text-sm";
  return (
    <div className="grid grid-cols-2 gap-3">
      <label className="text-xs text-muted">
        Fail tool
        <select className={select} value={debug.fail_tool ?? ""}
          onChange={(event) => onDebug({ ...debug, fail_tool: event.target.value || null })}>
          <option value="">none</option>
          {TOOL_NAMES.map((name) => <option key={name} value={name}>{name}</option>)}
          <option value="all">all</option>
        </select>
      </label>
      <label className="text-xs text-muted">
        Fail model
        <select className={select} value={debug.fail_model ?? ""}
          onChange={(event) => onDebug({ ...debug, fail_model: (event.target.value || null) as Debug["fail_model"] })}>
          <option value="">none</option>
          <option value="primary">primary (use fallback)</option>
          <option value="all">all (fallback message)</option>
        </select>
      </label>
    </div>
  );
}

export function Drawer({ state, onDebug }: Props) {
  const { session, facts } = state;
  return (
    <aside className="flex w-full flex-col gap-5 border-l border-line bg-surface px-5 py-6 lg:w-[420px]" aria-label="Trace">
      <div>
        <h2 className="m-0 text-base font-semibold">Trace</h2>
        <p className="m-0 text-xs text-muted">What the agent did, step by step</p>
      </div>
      <section className="grid grid-cols-2 gap-2">
        <Stat label="Tokens" value={formatTokens(session.input_tokens + session.output_tokens)} />
        <Stat label="Cost" value={formatCost(session.cost)} />
        <Stat label="Turns" value={String(session.turns ?? 0)} />
        <Stat label="Avg latency" value={formatMs(session.avg_ms ?? 0)} />
      </section>
      <section>
        <h3 className="m-0 text-[13px] font-semibold">Verified facts</h3>
        <p className="m-0 mb-1 text-xs text-muted">copied from tool results, never by the model</p>
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 font-mono text-xs">
          {Object.entries(facts).map(([key, value]) => (
            <div key={key} className="contents">
              <dt className="text-muted">{key}</dt>
              <dd className="m-0">{value ?? "—"}</dd>
            </div>
          ))}
        </dl>
      </section>
      <section>
        <h3 className="m-0 mb-1 text-[13px] font-semibold">Debug switches</h3>
        <DebugSwitches debug={state.debug} onDebug={onDebug} />
      </section>
      <section className="flex flex-col gap-2">
        {state.turns.map((turn, index) => (
          <TurnTrace key={turn.id} turn={turn} index={index} open={index === state.turns.length - 1} />
        ))}
      </section>
    </aside>
  );
}
