// Settings the browser needs. NEXT_PUBLIC_ values are inlined at build time.

// The backend. Blank in .env means the local dev server.
export const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

// The tools the "Fail tool" debug switch can break, as the backend names them.
export const TOOL_NAMES = [
  "verify_identity",
  "get_subscription",
  "get_contract_status",
  "search_policy",
  "apply_action",
  "escalate_to_human",
];

// What the quick replies under a failed turn send (SPEC §10).
export const TRY_AGAIN = "Please try that again.";
export const TALK_TO_PERSON = "I'd like to talk to a person.";

// Deepgram's streaming speech-to-text, opened straight from the browser with a 60-second key.
export const DEEPGRAM_LISTEN = "wss://api.deepgram.com/v1/listen";
export const STT_OPTIONS = {
  model: "nova-3",
  interim_results: "true", // grey words while the customer is still talking
  smart_format: "true",
  endpointing: "300", // 300 ms of silence ends a phrase
  utterance_end_ms: "1000", // backup end-of-turn signal when endpointing misses
  vad_events: "true",
};
// How often the mic hands Deepgram a chunk of audio.
export const MIC_CHUNK_MS = 250;
// The target the drawer compares each voice turn against (SPEC §8.6).
export const FIRST_AUDIO_TARGET_MS = 2000;
// Deepgram pay-as-you-go prices for the drawer's voice estimate, from deepgram.com/pricing (2026-12-02):
// Nova-3 monolingual streaming $0.0048/min (promo; was $0.0077), Aura-2 $0.030 per 1,000 characters.
export const VOICE_PRICES = { sttPerMinute: 0.0048, ttsPer1kChars: 0.03 };
