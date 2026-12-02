"use client";

import type { VoiceState } from "@/lib/voice-logic";

import { KeyboardIcon } from "./Icons";
import { Waveform } from "./Waveform";

type Props = {
  state: VoiceState;
  heard: string;
  interim: string;
  mic: AnalyserNode | null;
  speaker: AnalyserNode | null;
  onTypeInstead: () => void;
};

const STATES: VoiceState[] = ["listening", "thinking", "speaking"];

// Voice mode's controls: which state it is in, a waveform, and the live transcript of the customer.
export function VoicePanel({ state, heard, interim, mic, speaker, onTypeInstead }: Props) {
  const speaking = state === "speaking";
  return (
    <div className="border-t border-line bg-surface px-6 py-4">
      <div className="mx-auto flex max-w-[760px] flex-col gap-3">
        <div className="flex flex-wrap items-center gap-4">
          <ol className="flex gap-1.5" aria-label="Voice state">
            {STATES.map((name) => (
              <li key={name} aria-current={name === state ? "step" : undefined}
                className={`rounded-full px-2.5 py-1 text-xs capitalize ${name === state ? "bg-ink text-white" : "bg-canvas text-muted"}`}>
                {name}
              </li>
            ))}
          </ol>
          <Waveform analyser={speaking ? speaker : mic} color={speaking ? "#2F55D4" : "#17603D"}
            label={speaking ? "Lumen is speaking" : "Your microphone"} />
          <div className="flex-1" />
          <button type="button" onClick={onTypeInstead}
            className="inline-flex min-h-10 items-center gap-2 rounded-[10px] border border-line-strong px-3.5 text-sm">
            <KeyboardIcon /> Type instead
          </button>
        </div>
        <p className="m-0 min-h-6 text-[15px]" aria-live="polite">
          {heard} <span className="text-muted">{interim}</span>
          {!heard && !interim && <span className="text-muted">{state === "listening" ? "Listening… say something." : ""}</span>}
        </p>
        <p className="m-0 text-xs text-muted">
          Grey words are still being heard; they’re sent when you pause. Start talking any time to interrupt.
          Headphones keep the agent from hearing itself.
        </p>
      </div>
    </div>
  );
}
