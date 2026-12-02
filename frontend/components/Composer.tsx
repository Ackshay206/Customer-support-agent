"use client";

import { useState } from "react";

import { MicIcon } from "./Icons";

type Props = { busy: boolean; onSend: (text: string) => void; onVoice: () => void; voiceError: string | null };

// The message box: Enter sends, Shift+Enter starts a new line. Voice switches to the voice panel.
export function Composer({ busy, onSend, onVoice, voiceError }: Props) {
  const [text, setText] = useState("");

  function send() {
    if (!text.trim() || busy) return;
    onSend(text.trim());
    setText("");
  }

  return (
    <div className="border-t border-line bg-surface px-6 py-4">
      <div className="mx-auto flex max-w-[760px] flex-col gap-1.5">
        <label htmlFor="message" className="sr-only">Message</label>
        <div className="flex items-end gap-2 rounded-xl border border-line-strong bg-surface p-2 focus-within:border-accent">
          <textarea
            id="message"
            rows={1}
            value={text}
            placeholder="Message"
            onChange={(event) => setText(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                send();
              }
            }}
            className="max-h-40 min-h-10 flex-1 resize-none bg-transparent px-2 py-2 text-[15px] outline-none"
          />
          <button type="button" onClick={onVoice} aria-label="Switch to voice"
            className="inline-flex min-h-10 items-center gap-1.5 rounded-lg border border-line-strong px-3 text-sm">
            <MicIcon /> Voice
          </button>
          <button type="button" onClick={send} disabled={busy || !text.trim()}
            className="min-h-10 rounded-lg bg-accent px-4 text-sm font-medium text-white disabled:opacity-40">
            Send
          </button>
        </div>
        {voiceError && <p className="m-0 text-xs text-bad">{voiceError}</p>}
        <p className="m-0 text-xs text-muted">
          Enter to send · Shift + Enter for a new line · Switch to voice any time; it’s the same conversation.
        </p>
      </div>
    </div>
  );
}
