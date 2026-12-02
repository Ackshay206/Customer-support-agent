import { titleCase } from "@/lib/format";
import type { Facts } from "@/lib/types";

import { CheckIcon, PanelIcon, PlusIcon } from "./Icons";

type Props = { facts: Facts; drawerOpen: boolean; onNew: () => void; onToggleDrawer: () => void };

// What the tools have confirmed about the customer: copied from tool results, never typed by the model.
function FactsPill({ facts }: { facts: Facts }) {
  if (!facts.customer_id) {
    return <span className="rounded-full bg-canvas px-3 py-1.5 text-[13px] text-muted">Not verified yet</span>;
  }
  const active = facts.contract_status === "active";
  return (
    <span className="inline-flex items-center gap-2 rounded-full bg-ok-soft py-1.5 pl-2 pr-3 text-[13px] font-medium text-ok">
      <CheckIcon className="h-4 w-4" />
      <span>Verified · <span className="font-mono text-xs">{facts.customer_id}</span></span>
      {facts.tier && <span>· {titleCase(facts.tier)}</span>}
      {facts.contract_status && (
        <span className={active ? "" : "text-warn"}>· Contract {facts.contract_status}</span>
      )}
    </span>
  );
}

export function Header({ facts, drawerOpen, onNew, onToggleDrawer }: Props) {
  const button = "inline-flex min-h-10 items-center gap-2 rounded-[10px] border border-line-strong px-3.5 text-sm";
  return (
    <header className="flex flex-wrap items-center gap-4 border-b border-line bg-surface px-6 py-3">
      <div className="flex items-center gap-2.5">
        <span className="flex h-8 w-8 items-center justify-center rounded-[9px] bg-ink text-sm font-semibold text-white">
          L
        </span>
        <div className="leading-tight">
          <div className="text-[15px] font-semibold">Lumen Support</div>
          <div className="text-xs text-muted">AI assistant · chat or voice</div>
        </div>
      </div>
      <div className="flex-1" />
      <FactsPill facts={facts} />
      <button type="button" onClick={onNew} className={`${button} bg-canvas`}>
        <PlusIcon /> New conversation
      </button>
      <button type="button" onClick={onToggleDrawer} aria-pressed={drawerOpen}
        className={`${button} ${drawerOpen ? "border-ink bg-ink text-white" : "bg-surface"}`}>
        <PanelIcon /> Trace
      </button>
    </header>
  );
}
