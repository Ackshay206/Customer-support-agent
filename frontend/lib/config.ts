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
