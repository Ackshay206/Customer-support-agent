import { describe, expect, it } from "vitest";

import { forSpeech, shouldBargeIn, splitSentences, voiceReduce } from "./voice-logic";

describe("voice logic", () => {
  it("splits finished sentences and keeps the rest, without breaking $49.00", () => {
    expect(splitSentences("A $49.00 credit is applied. It shows on the next inv")).toEqual({
      sentences: ["A $49.00 credit is applied."],
      rest: " It shows on the next inv",
    });
  });

  it("drops citations and markdown before speaking", () => {
    expect(forSpeech("**Yes**, it is credited [billing#double-charges, refunds-and-credits#how-credits-work].")).toBe(
      "Yes, it is credited.",
    );
  });

  it("barges in only on words, and only while the agent has the floor", () => {
    expect(shouldBargeIn("speaking", "wait")).toBe(true);
    expect(shouldBargeIn("speaking", "  ")).toBe(false);
    expect(shouldBargeIn("listening", "hello")).toBe(false);
  });

  it("moves listening → thinking → speaking → listening, and back to listening on barge-in", () => {
    let state = voiceReduce("idle", "start");
    state = voiceReduce(state, "utterance");
    expect(state).toBe("thinking");
    state = voiceReduce(state, "firstAudio");
    expect(state).toBe("speaking");
    expect(voiceReduce(state, "bargeIn")).toBe("listening");
    expect(voiceReduce(state, "queueEmpty")).toBe("listening");
  });
});
