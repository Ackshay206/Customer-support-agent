import { formatMs } from "@/lib/format";
import type { Step, StepStatus } from "@/lib/types";

import { BanIcon, CheckIcon, CrossIcon, DotIcon, SpinnerIcon } from "./Icons";

const STATUS_STYLE: Record<StepStatus, string> = {
  running: "text-accent",
  done: "text-ok",
  failed: "text-bad",
  refused: "text-warn",
  not_run: "text-muted",
};

function StatusIcon({ status }: { status: StepStatus }) {
  const className = `h-4 w-4 flex-none ${STATUS_STYLE[status]}`;
  if (status === "running") return <SpinnerIcon className={className} />;
  if (status === "done") return <CheckIcon className={className} />;
  if (status === "failed") return <CrossIcon className={className} />;
  if (status === "refused") return <BanIcon className={className} />;
  return <DotIcon className={className} />;
}

function statusText(step: Step): string {
  if (step.status === "done") return step.ms !== undefined ? formatMs(step.ms) : "done";
  if (step.status === "not_run") return "not run";
  return step.status === "running" ? "running…" : step.status;
}

// The grader's check inside search_policy, shown indented under its search, with the verdict.
function CheckRow({ step }: { step: Step }) {
  const verdictStyle = step.detail === "answers" ? "bg-ok-soft text-ok" : "bg-warn-soft text-warn";
  return (
    <li className="flex min-h-[22px] items-center gap-2.5 pl-[26px] text-xs text-body">
      <span className="flex-1">{step.label}</span>
      {step.status === "running" ? <SpinnerIcon className="h-3.5 w-3.5 text-accent" />
        : <span className={`rounded-full px-2 py-px font-medium ${verdictStyle}`}>{step.detail}</span>}
    </li>
  );
}

// The live list of what the agent is doing in this turn.
export function StepList({ steps }: { steps: Step[] }) {
  if (steps.length === 0) return null;
  return (
    <ul className="flex flex-col gap-0.5 rounded-xl border border-line bg-surface px-3 py-2.5" aria-live="polite">
      {steps.map((step) =>
        step.kind === "check" ? <CheckRow key={step.id} step={step} /> : (
          <li key={step.id} className="flex flex-col">
            <div className="flex min-h-[26px] items-center gap-2.5 text-[13px]">
              <StatusIcon status={step.status} />
              <span className="flex-1">{step.label}</span>
              <span className={`text-xs ${step.status === "done" ? "text-muted" : STATUS_STYLE[step.status]}`}>
                {statusText(step)}
              </span>
            </div>
            {(step.status === "failed" || step.status === "refused") && step.detail && (
              <p className="pb-1 pl-[26px] text-xs text-muted">{step.detail}</p>
            )}
          </li>
        ),
      )}
    </ul>
  );
}
