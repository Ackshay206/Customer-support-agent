import { describe, expect, it } from "vitest";

import { parseSse } from "./chat";
import { formatCost, formatMs, splitCitations } from "./format";
import { initialState, reduceEvent } from "./reduce";

describe("parseSse", () => {
  it("returns whole events and keeps a half-received one for later", () => {
    const { events, rest } = parseSse('data: {"type":"token","text":"Hi"}\n\ndata: {"type":"to');
    expect(events).toEqual([{ type: "token", text: "Hi" }]);
    expect(rest).toBe('data: {"type":"to');
  });
});

describe("reduceEvent", () => {
  it("replaces a withheld reply", () => {
    let state = reduceEvent(initialState("s1"), { type: "send", text: "hi", mode: "chat" });
    state = reduceEvent(state, { type: "token", text: "Your reference is CR-9999." });
    state = reduceEvent(state, { type: "replace", text: "I stopped that reply." });
    expect(state.turns[0].reply).toBe("I stopped that reply.");
  });

  it("builds a turn from send, steps, tokens and done", () => {
    let state = reduceEvent(initialState("s1"), { type: "send", text: "hi", mode: "chat" });
    state = reduceEvent(state, { type: "step", id: "c1", label: "Verifying identity", status: "running" });
    state = reduceEvent(state, { type: "step", id: "c1", label: "Verifying identity", status: "done", ms: 5 });
    state = reduceEvent(state, { type: "token", text: "Thanks, " });
    state = reduceEvent(state, { type: "token", text: "Ava." });
    state = reduceEvent(state, {
      type: "done",
      turn: { ms: 900, input_tokens: 10, output_tokens: 5, cost: 0.001 },
      session: { turns: 1, input_tokens: 10, output_tokens: 5, cost: 0.001 },
    });
    const [turn] = state.turns;
    expect(turn.steps).toEqual([{ id: "c1", label: "Verifying identity", status: "done", ms: 5 }]);
    expect(turn.reply).toBe("Thanks, Ava.");
    expect(state.busy).toBe(false);
    expect(state.session.turns).toBe(1);
  });

  it("marks a turn failed on a failed step but not on a refused one", () => {
    let state = reduceEvent(initialState("s1"), { type: "send", text: "credit please", mode: "chat" });
    state = reduceEvent(state, { type: "step", id: "c1", label: "Applying credit", status: "refused" });
    expect(state.turns[0].failed).toBe(false);
    state = reduceEvent(state, { type: "step", id: "c2", label: "Checking your plan", status: "failed" });
    expect(state.turns[0].failed).toBe(true);
  });

  it("restores turns from history and pairs saved traces by turn number", () => {
    const state = reduceEvent(initialState("s1"), {
      type: "restore",
      data: {
        messages: [
          { role: "user", text: "first", mode: "chat" },
          { role: "assistant", text: "one", steps: [], sources: [] },
          { role: "user", text: "second", mode: "voice" },
          { role: "assistant", text: "two", steps: [], sources: [] },
        ],
        facts: { customer_id: "C-1001", tier: "pro", contract_status: "active" },
        traces: [{ turn: 2, mode: "voice", events: [{ type: "check", cited: 1, valid: 1, verified: true }], totals: { ms: 700, input_tokens: 1, output_tokens: 1, cost: 0 } }],
        totals: { turns: 1, input_tokens: 1, output_tokens: 1, cost: 0 },
      },
    });
    expect(state.turns.map((turn) => turn.reply)).toEqual(["one", "two"]);
    expect(state.turns[1].user.mode).toBe("voice");
    expect(state.turns[1].check?.verified).toBe(true);
    expect(state.turns[0].check).toBeUndefined();
  });
});

describe("format", () => {
  it("splits single and grouped citations into chips", () => {
    expect(splitCitations("a [billing#double-charges, pro-plan#billing].")).toEqual([
      "a ",
      { cite: "billing#double-charges" },
      { cite: "pro-plan#billing" },
      ".",
    ]);
  });

  it("formats times and costs for the drawer", () => {
    expect(formatMs(612)).toBe("612 ms");
    expect(formatMs(1360)).toBe("1.36 s");
    expect(formatCost(0.0016)).toBe("$0.0016");
  });
});
