// The parts of voice that are plain logic, kept apart from the browser audio code so they can be tested.

export type VoiceState = "idle" | "listening" | "thinking" | "speaking";
export type VoiceEvent = "start" | "stop" | "utterance" | "firstAudio" | "queueEmpty" | "bargeIn";

// A sentence ends at . ! or ? followed by whitespace, so "$49.00" and "CR-1042." mid-text stay whole.
const SENTENCE_END = /[.!?]+(?=\s)/g;
const CITATION = /\s*\[[a-z0-9-]+#[a-z0-9-]+(?:,\s*[a-z0-9-]+#[a-z0-9-]+)*\]/g;

// The finished sentences in the reply so far, and the unfinished rest to wait on.
export function splitSentences(buffer: string): { sentences: string[]; rest: string } {
  const sentences: string[] = [];
  let start = 0;
  for (const match of buffer.matchAll(SENTENCE_END)) {
    const end = match.index + match[0].length;
    const sentence = buffer.slice(start, end).trim();
    if (sentence) sentences.push(sentence);
    start = end;
  }
  return { sentences, rest: buffer.slice(start) };
}

// The text as it should be read aloud: no passage ids, no markdown symbols.
export function forSpeech(text: string): string {
  return text
    .replace(CITATION, "")
    .replace(/\*\*|__|`/g, "")
    .replace(/^\s*[-*#]+\s+/gm, "")
    .replace(/\s+([.,!?])/g, "$1")
    .replace(/\s{2,}/g, " ")
    .trim();
}

// Whether the customer has started talking over the agent. A transcribed word, not just a noise,
// so a cough or the agent's own echo doesn't cut it off.
export function shouldBargeIn(state: VoiceState, interim: string): boolean {
  return (state === "thinking" || state === "speaking") && interim.trim().length > 0;
}

// listening ─utterance─► thinking ─firstAudio─► speaking ─queueEmpty─► listening; bargeIn ─► listening
export function voiceReduce(state: VoiceState, event: VoiceEvent): VoiceState {
  if (event === "stop") return "idle";
  if (event === "start") return "listening";
  if (state === "idle") return "idle";
  if (event === "utterance") return "thinking";
  if (event === "firstAudio") return state === "thinking" ? "speaking" : state;
  if (event === "queueEmpty") return "listening";
  return "listening"; // bargeIn
}
