import { TALK_TO_PERSON, TRY_AGAIN } from "@/lib/config";
import { splitCitations } from "@/lib/format";
import type { Check, Source, ToolTrace, Turn } from "@/lib/types";

import { CheckIcon, DocIcon, KeyboardIcon, MicIcon } from "./Icons";
import { StepList } from "./StepList";

type Props = { turns: Turn[]; busy: boolean; onQuickReply: (text: string) => void };

function Avatar() {
  return (
    <span className="flex h-8 w-8 flex-none items-center justify-center rounded-full bg-ink text-xs font-semibold text-white">
      L
    </span>
  );
}

function UserBubble({ turn }: { turn: Turn }) {
  const spoken = turn.user.mode === "voice";
  return (
    <div className="flex flex-col items-end gap-1.5">
      <div className="max-w-[560px] whitespace-pre-wrap rounded-[16px_16px_4px_16px] bg-bubble px-4 py-3 text-[15px] leading-relaxed text-white">
        {turn.user.text}
      </div>
      <span className="inline-flex items-center gap-1.5 text-xs text-muted">
        {spoken ? <MicIcon className="h-3.5 w-3.5" /> : <KeyboardIcon className="h-3.5 w-3.5" />}
        {spoken ? "Spoken" : "Typed"}
      </span>
    </div>
  );
}

// The reply as paragraphs, with each cited passage id shown as a small chip. Bold markers are dropped.
function ReplyText({ text }: { text: string }) {
  return (
    <>
      {text.split(/\n{2,}/).filter((paragraph) => paragraph.trim()).map((paragraph, index) => (
        <p key={index} className="m-0 whitespace-pre-line text-[15px] leading-relaxed">
          {splitCitations(paragraph.replaceAll("**", "")).map((part, partIndex) =>
            typeof part === "string" ? part : (
              <span key={partIndex} className="mx-0.5 inline-block rounded-md bg-accent-soft px-1.5 font-mono text-xs leading-5 text-accent">
                {part.cite}
              </span>
            ),
          )}
        </p>
      ))}
    </>
  );
}

// A card for each thing the agent actually did: a credit, a plan change or a ticket.
function ActionCards({ traces }: { traces: ToolTrace[] }) {
  const done = traces.filter((trace) => trace.status === "done" && (trace.artifact.action || trace.artifact.ticket));
  return done.map((trace, index) => {
    const action = trace.artifact.action as { kind: string; reference: string; amount?: number; new_plan?: string } | undefined;
    const ticket = trace.artifact.ticket as { reference: string; sla_hours: number } | undefined;
    const title = ticket ? "Ticket opened"
      : action?.kind === "credit" ? `Credit of $${action.amount?.toFixed(2)} applied` : `Plan change to ${action?.new_plan} scheduled`;
    const note = ticket ? `A person will reply within ${ticket.sla_hours} hours` : "Appears on the next invoice";
    return (
      <div key={index} className="flex items-center gap-3 rounded-xl border border-ok-soft bg-ok-soft px-4 py-3 text-sm text-ok">
        <CheckIcon className="h-5 w-5" />
        <div className="flex-1">
          <div className="font-semibold">{title}</div>
          <div className="text-xs">{note}</div>
        </div>
        <span className="font-mono text-xs">{ticket?.reference ?? action?.reference}</span>
      </div>
    );
  });
}

function Sources({ sources }: { sources: Source[] }) {
  if (sources.length === 0) return null;
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="mr-0.5 text-xs text-muted">Sources</span>
      {sources.map((source) => (
        <span key={source.id} title={source.id}
          className="inline-flex min-h-8 items-center gap-2 rounded-lg border border-line-strong bg-surface px-2.5 text-[13px]">
          <DocIcon className="h-3.5 w-3.5 text-muted" />
          {source.doc} › {source.section}
          <span className="font-mono text-xs text-muted">{source.score.toFixed(2)}</span>
        </span>
      ))}
    </div>
  );
}

// Whether every cited passage was really returned by the policy search.
function CheckBadge({ check }: { check: Check }) {
  return check.verified ? (
    <span className="inline-flex items-center gap-1.5 self-start rounded-full bg-ok-soft px-2.5 py-1 text-xs font-medium text-ok">
      <CheckIcon className="h-3.5 w-3.5" /> Citations checked
    </span>
  ) : (
    <span title="This answer doesn't cite a policy passage found in this conversation."
      className="self-start rounded-full bg-warn-soft px-2.5 py-1 text-xs font-medium text-warn">
      Unverified
    </span>
  );
}

function AgentReply({ turn, live, onQuickReply }: { turn: Turn; live: boolean; onQuickReply: (text: string) => void }) {
  const toolTraces = turn.traces.filter((trace): trace is ToolTrace => trace.kind === "tool");
  const thinking = live && !turn.reply && !turn.steps.some((step) => step.status === "running");
  return (
    <div className="flex items-start gap-3">
      <Avatar />
      <div className="flex min-w-0 flex-1 flex-col gap-3">
        <div className="text-[13px] font-semibold">Lumen Assistant</div>
        <StepList steps={turn.steps} />
        {thinking && <p className="m-0 text-sm text-muted">Thinking…</p>}
        <ReplyText text={turn.reply} />
        <ActionCards traces={toolTraces} />
        <Sources sources={turn.sources} />
        {turn.check && <CheckBadge check={turn.check} />}
        {turn.error && !turn.reply.includes(turn.error) && (
          <p className="m-0 rounded-lg bg-bad-soft px-3 py-2 text-sm text-bad">{turn.error}</p>
        )}
        {turn.failed && !live && (
          <div className="flex flex-wrap gap-2">
            {[TRY_AGAIN, TALK_TO_PERSON].map((text) => (
              <button key={text} type="button" onClick={() => onQuickReply(text)}
                className="min-h-9 rounded-lg border border-line-strong bg-surface px-3 text-sm hover:border-accent">
                {text === TRY_AGAIN ? "Try again" : "Talk to a person"}
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

export function Conversation({ turns, busy, onQuickReply }: Props) {
  return (
    <div className="mx-auto flex max-w-[760px] flex-col gap-7">
      <div className="flex items-start gap-3">
        <Avatar />
        <div className="flex flex-col gap-2">
          <div className="text-[13px] font-semibold">Lumen Assistant</div>
          <p className="m-0 text-[15px] leading-relaxed">
            Hi, I’m Lumen’s support assistant. I can answer questions about plans, billing and policies, and once
            you’ve verified I can look into your account.
          </p>
        </div>
      </div>
      {turns.map((turn, index) => {
        const live = busy && index === turns.length - 1;
        return (
          <div key={turn.id} className="flex flex-col gap-7">
            <UserBubble turn={turn} />
            <AgentReply turn={turn} live={live} onQuickReply={onQuickReply} />
          </div>
        );
      })}
    </div>
  );
}
