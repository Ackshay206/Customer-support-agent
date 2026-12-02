// Voice mode as one hook: mic → Deepgram transcripts → a voice turn, then the reply spoken back.
//
//   listening ─(customer pauses)─► thinking ─(first clip plays)─► speaking ─(reply spoken)─► listening
//        ▲                                                            │
//        └──────────── barge-in: the customer starts talking ◄────────┘
//
// The page owns the chat turn; this hook tells it when an utterance is ready (onUtterance), when the
// customer talks over the agent (onBargeIn), and how long the reply took to start (onTiming).

import { useEffect, useReducer, useRef, useState } from "react";

import { API_URL } from "./config";
import { connectStt, createSpeaker, startMic, type Mic, type Speaker, type Stt } from "./voice";
import { forSpeech, shouldBargeIn, splitSentences, voiceReduce } from "./voice-logic";

export type VoiceTiming = { toFirstToken?: number; toFirstAudio?: number };
export type VoiceUsage = { sttSeconds: number; ttsChars: number };

type Callbacks = {
  onUtterance: (text: string) => void;
  onBargeIn: () => void;
  onTiming: (timing: VoiceTiming) => void;
};

export function useVoice(callbacks: Callbacks) {
  const [state, dispatch] = useReducer(voiceReduce, "idle");
  const [heard, setHeard] = useState("");
  const [interim, setInterim] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [usage, setUsage] = useState<VoiceUsage>({ sttSeconds: 0, ttsChars: 0 });
  const [analysers, setAnalysers] = useState<{ mic: AnalyserNode | null; speaker: AnalyserNode | null }>({
    mic: null,
    speaker: null,
  });
  // Audio callbacks fire outside React, so they read the latest values from refs.
  const live = useRef({
    state: "idle" as typeof state,
    callbacks,
    mic: null as Mic | null,
    stt: null as Stt | null,
    speaker: null as Speaker | null,
    finals: "",
    pending: "",
    replyDone: true,
    speechEnd: 0,
    timing: {} as VoiceTiming,
    startedAt: 0,
  });
  useEffect(() => {
    live.current.state = state;
    live.current.callbacks = callbacks;
  });

  function bargeIn() {
    live.current.speaker?.stop();
    live.current.pending = "";
    live.current.replyDone = true;
    live.current.callbacks.onBargeIn();
    dispatch("bargeIn");
  }

  function utteranceEnd() {
    const text = live.current.finals.trim();
    if (!text || live.current.state !== "listening") return;
    live.current.finals = "";
    live.current.speechEnd = performance.now();
    live.current.timing = {};
    live.current.replyDone = false;
    setUsage((before) => ({ ...before, sttSeconds: (performance.now() - live.current.startedAt) / 1000 }));
    setHeard("");
    setInterim("");
    dispatch("utterance");
    live.current.callbacks.onUtterance(text);
  }

  function reportTiming(key: keyof VoiceTiming) {
    if (live.current.timing[key] !== undefined || !live.current.speechEnd) return;
    live.current.timing[key] = Math.round(performance.now() - live.current.speechEnd);
    live.current.callbacks.onTiming({ ...live.current.timing });
  }

  async function start() {
    setError(null);
    const response = await fetch(`${API_URL}/voice/token`).catch(() => null);
    if (!response?.ok) {
      const body = await response?.json().catch(() => ({}));
      setError(body?.detail ?? "Voice is unavailable right now. You can keep typing.");
      return false;
    }
    const { key } = await response.json();
    const speaker = createSpeaker({
      onFirstAudio: () => {
        reportTiming("toFirstAudio");
        dispatch("firstAudio");
      },
      onIdle: () => {
        if (live.current.replyDone) dispatch("queueEmpty");
      },
      onChars: (count) => setUsage((before) => ({ ...before, ttsChars: before.ttsChars + count })),
    });
    const stt = connectStt(key, {
      onInterim: (text) => {
        setInterim(text);
        if (shouldBargeIn(live.current.state, text)) bargeIn();
      },
      onFinal: (text) => {
        if (shouldBargeIn(live.current.state, text)) bargeIn();
        live.current.finals = `${live.current.finals} ${text}`.trim();
        setHeard(live.current.finals);
        setInterim("");
      },
      onUtteranceEnd: utteranceEnd,
      onClose: () => {
        if (live.current.state !== "idle") stop();
      },
    });
    try {
      const mic = await startMic((chunk) => stt.send(chunk));
      Object.assign(live.current, { mic, stt, speaker, startedAt: performance.now() });
      setAnalysers({ mic: mic.analyser, speaker: speaker.analyser });
      dispatch("start");
      return true;
    } catch {
      stt.close();
      setError("The microphone is blocked. Allow it in the browser, or keep typing.");
      return false;
    }
  }

  function stop() {
    live.current.mic?.stop();
    live.current.stt?.close();
    live.current.speaker?.stop();
    Object.assign(live.current, { mic: null, stt: null, speaker: null, finals: "", pending: "" });
    setAnalysers({ mic: null, speaker: null });
    setHeard("");
    setInterim("");
    dispatch("stop");
  }

  // The reply streams in as tokens; each finished sentence goes to the speaker straight away.
  function feed(text: string) {
    reportTiming("toFirstToken");
    const { sentences, rest } = splitSentences(live.current.pending + text);
    live.current.pending = rest;
    sentences.forEach((sentence) => live.current.speaker?.say(forSpeech(sentence)));
  }

  // The reply is complete: speak what's left, and go back to listening once the speaker is quiet.
  function finish() {
    live.current.speaker?.say(forSpeech(live.current.pending));
    live.current.pending = "";
    live.current.replyDone = true;
    if (live.current.speaker?.idle() ?? true) dispatch("queueEmpty");
  }

  return { state, heard, interim, error, usage, analysers, start, stop, feed, finish };
}
