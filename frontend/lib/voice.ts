// The browser side of voice: the microphone, Deepgram's speech-to-text socket, and a speaker that
// plays the reply one sentence at a time. Closures, not classes; each returns what its caller needs.

import { API_URL, DEEPGRAM_LISTEN, MIC_CHUNK_MS, STT_OPTIONS } from "./config";

export type Mic = { analyser: AnalyserNode; stop: () => void };
export type Stt = { send: (chunk: Blob) => void; close: () => void };
export type Speaker = { analyser: AnalyserNode; say: (sentence: string) => void; stop: () => void; idle: () => boolean };

// The microphone, with the browser's echo cancellation on so the agent doesn't hear itself.
export async function startMic(onChunk: (chunk: Blob) => void): Promise<Mic> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
  const recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (event) => {
    if (event.data.size > 0) onChunk(event.data);
  };
  recorder.start(MIC_CHUNK_MS);
  const context = new AudioContext();
  const analyser = context.createAnalyser();
  context.createMediaStreamSource(stream).connect(analyser);
  return {
    analyser,
    stop: () => {
      recorder.stop();
      stream.getTracks().forEach((track) => track.stop());
      void context.close();
    },
  };
}

type SttHandlers = {
  onInterim: (text: string) => void;
  onFinal: (text: string) => void;
  onUtteranceEnd: () => void;
  onClose: () => void;
};

// Deepgram's live transcription. Chunks sent before the socket opens are held, because the first
// one carries the audio header Deepgram needs to decode the rest.
export function connectStt(key: string, handlers: SttHandlers): Stt {
  const socket = new WebSocket(`${DEEPGRAM_LISTEN}?${new URLSearchParams(STT_OPTIONS)}`, ["bearer", key]);
  const waiting: Blob[] = [];
  socket.onopen = () => waiting.splice(0).forEach((chunk) => socket.send(chunk));
  socket.onclose = handlers.onClose;
  socket.onmessage = (message) => {
    const data = JSON.parse(message.data);
    if (data.type === "UtteranceEnd") return handlers.onUtteranceEnd();
    if (data.type !== "Results") return;
    const text: string = data.channel?.alternatives?.[0]?.transcript ?? "";
    if (!data.is_final) {
      if (text) handlers.onInterim(text);
      return;
    }
    if (text) handlers.onFinal(text);
    if (data.speech_final) handlers.onUtteranceEnd();
  };
  return {
    send: (chunk) => (socket.readyState === WebSocket.OPEN ? socket.send(chunk) : waiting.push(chunk)),
    close: () => {
      if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "CloseStream" }));
      socket.close();
    },
  };
}

type SpeakerEvents = { onFirstAudio: () => void; onIdle: () => void; onChars: (count: number) => void };

// Plays sentences in order. Each clip is fetched as soon as its sentence is ready, so the next one
// is usually decoded before the current one ends. stop() drops everything, for barge-in.
export function createSpeaker(events: SpeakerEvents): Speaker {
  const context = new AudioContext();
  const analyser = context.createAnalyser();
  analyser.connect(context.destination);
  let queue: Promise<AudioBuffer | null>[] = [];
  let current: AudioBufferSourceNode | null = null;
  let generation = 0;
  let playing = false;

  async function clip(text: string): Promise<AudioBuffer | null> {
    try {
      const response = await fetch(`${API_URL}/voice/tts`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      return response.ok ? await context.decodeAudioData(await response.arrayBuffer()) : null;
    } catch {
      return null; // a missing clip is skipped; the text is still on screen
    }
  }

  function play(buffer: AudioBuffer): Promise<void> {
    return new Promise((resolve) => {
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.connect(analyser);
      source.onended = () => resolve();
      current = source;
      events.onFirstAudio();
      source.start();
    });
  }

  async function drain() {
    if (playing) return;
    playing = true;
    const mine = generation;
    while (queue.length > 0 && mine === generation) {
      const buffer = await queue.shift();
      if (buffer && mine === generation) await play(buffer);
    }
    current = null;
    playing = false;
    if (mine === generation) events.onIdle();
  }

  return {
    analyser,
    say: (sentence) => {
      const text = sentence.trim();
      if (!text) return;
      events.onChars(text.length);
      queue.push(clip(text));
      void context.resume();
      void drain();
    },
    stop: () => {
      generation += 1;
      queue = [];
      current?.stop();
      current = null;
      playing = false;
    },
    idle: () => !playing && queue.length === 0,
  };
}
