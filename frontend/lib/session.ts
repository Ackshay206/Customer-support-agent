// The session id lives in localStorage, so a refresh keeps the conversation (the server holds it).

const KEY = "lumen-session";

// A fresh session id, remembered for next time.
export function newSessionId(): string {
  const id = crypto.randomUUID();
  try {
    localStorage.setItem(KEY, id);
  } catch {
    // Private windows can refuse storage; the conversation still works, it just won't survive a refresh.
  }
  return id;
}

// The remembered session id, or a new one.
export function getSessionId(): string {
  try {
    return localStorage.getItem(KEY) || newSessionId();
  } catch {
    return newSessionId();
  }
}
