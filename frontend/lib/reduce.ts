// The only place the page's state changes: every user action and every server event comes through here.

import type { ChatState, Debug, Facts, HistoryMessage, Mode, SessionData, Totals, Turn, TurnEvent } from "./types";

export type Action =
  | { type: "send"; text: string; mode: Mode }
  | { type: "end"; turn: number }
  | { type: "voiceTiming"; timing: { toFirstToken?: number; toFirstAudio?: number } }
  | { type: "reset"; sessionId: string }
  | { type: "restore"; data: SessionData }
  | { type: "debug"; debug: Debug }
  | TurnEvent;

const NO_FACTS: Facts = { customer_id: null, tier: null, contract_status: null };
const NO_TOTALS: Totals = { input_tokens: 0, output_tokens: 0, cost: 0, turns: 0, avg_ms: 0 };

export function initialState(sessionId = ""): ChatState {
  return {
    sessionId,
    turns: [],
    facts: NO_FACTS,
    session: NO_TOTALS,
    busy: false,
    debug: { fail_tool: null, fail_model: null },
  };
}

function newTurn(index: number, text: string, mode: Mode): Turn {
  return { id: `t${index}`, user: { text, mode }, reply: "", steps: [], sources: [], traces: [], failed: false };
}

// One event applied to the turn it belongs to.
export function applyEvent(turn: Turn, event: TurnEvent): Turn {
  switch (event.type) {
    case "token":
      return { ...turn, reply: turn.reply + event.text };
    case "replace":
      return { ...turn, reply: event.text };
    case "step": {
      const { type, ...step } = event;
      const known = turn.steps.some((s) => s.id === step.id);
      const steps = known ? turn.steps.map((s) => (s.id === step.id ? { ...s, ...step } : s)) : [...turn.steps, step];
      return { ...turn, steps, failed: turn.failed || step.status === "failed" };
    }
    case "sources":
      return { ...turn, sources: event.items };
    case "trace":
      return { ...turn, traces: [...turn.traces, event] };
    case "check":
      return { ...turn, check: { cited: event.cited, valid: event.valid, verified: event.verified } };
    case "error":
      return { ...turn, error: event.message, failed: true };
    case "done":
      return { ...turn, totals: event.turn };
    default:
      return turn;
  }
}

// Turns rebuilt from the saved history, with each turn's saved trace replayed on top.
function restoredTurns(data: SessionData): Turn[] {
  const turns: Turn[] = [];
  data.messages.forEach((message: HistoryMessage) => {
    if (message.role === "user") {
      turns.push(newTurn(turns.length + 1, message.text, message.mode));
      return;
    }
    const last = turns[turns.length - 1];
    if (!last) return;
    turns[turns.length - 1] = { ...last, reply: message.text, steps: message.steps, sources: message.sources };
  });
  data.traces.forEach((trace) => {
    const index = trace.turn - 1;
    if (!turns[index]) return;
    const replayed = trace.events.reduce(applyEvent, turns[index]);
    turns[index] = { ...replayed, totals: trace.totals };
  });
  return turns;
}

function updateLast(state: ChatState, update: (turn: Turn) => Turn): ChatState {
  if (state.turns.length === 0) return state;
  const turns = [...state.turns];
  turns[turns.length - 1] = update(turns[turns.length - 1]);
  return { ...state, turns };
}

export function reduceEvent(state: ChatState, action: Action): ChatState {
  switch (action.type) {
    case "send":
      return { ...state, busy: true, turns: [...state.turns, newTurn(state.turns.length + 1, action.text, action.mode)] };
    case "end":
      // After a barge-in the interrupted turn ends last; only the newest turn clears busy.
      return action.turn === state.turns.length ? { ...state, busy: false } : state;
    case "voiceTiming":
      return updateLast(state, (turn) => ({ ...turn, voice: { ...turn.voice, ...action.timing } }));
    case "reset":
      return { ...initialState(action.sessionId), debug: state.debug };
    case "restore":
      return { ...state, turns: restoredTurns(action.data), facts: action.data.facts, session: action.data.totals };
    case "debug":
      return { ...state, debug: action.debug };
    case "facts":
      return { ...state, facts: { customer_id: action.customer_id, tier: action.tier, contract_status: action.contract_status } };
    case "done":
      return { ...updateLast(state, (turn) => applyEvent(turn, action)), session: action.session ?? state.session, busy: false };
    case "error":
      return { ...updateLast(state, (turn) => applyEvent(turn, action)), busy: false };
    default:
      return updateLast(state, (turn) => applyEvent(turn, action));
  }
}
