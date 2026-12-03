"use client";

// The one page: header, conversation, composer (or the voice panel), and the trace drawer.

import { useEffect, useReducer, useRef, useState } from "react";

import { Composer } from "@/components/Composer";
import { Conversation } from "@/components/Conversation";
import { Drawer } from "@/components/Drawer";
import { Header } from "@/components/Header";
import { VoicePanel } from "@/components/VoicePanel";
import { loadSession, streamTurn } from "@/lib/chat";
import { initialState, reduceEvent } from "@/lib/reduce";
import { getSessionId, newSessionId } from "@/lib/session";
import type { Debug, Mode } from "@/lib/types";
import { useVoice } from "@/lib/useVoice";

const OFFLINE = "Can't reach the server. Check your connection and try again.";

// Only the switches that are on, so the request stays small.
function activeDebug(debug: Debug): Partial<Debug> {
  return Object.fromEntries(Object.entries(debug).filter(([, value]) => value)) as Partial<Debug>;
}

export default function Home() {
  const [state, dispatch] = useReducer(reduceEvent, undefined, () => initialState());
  const [drawerOpen, setDrawerOpen] = useState(true);
  const [voiceOn, setVoiceOn] = useState(false);
  // The running turn's fetch, so a barge-in can cut it off.
  const running = useRef<AbortController | null>(null);

  const voice = useVoice({
    onUtterance: (text) => send(text, "voice"),
    onBargeIn: () => running.current?.abort(),
    onTiming: (timing) => dispatch({ type: "voiceTiming", timing }),
  });

  // The session id lives in localStorage, which only exists in the browser.
  useEffect(() => {
    const sessionId = getSessionId();
    dispatch({ type: "reset", sessionId });
    loadSession(sessionId).then((data) => data && dispatch({ type: "restore", data }));
  }, []);

  async function send(text: string, mode: Mode = "chat") {
    // A spoken message may follow a barge-in, which already stopped the running turn.
    if (!state.sessionId || (mode === "chat" && state.busy)) return;
    const controller = new AbortController();
    running.current = controller;
    const turn = state.turns.length + 1;
    dispatch({ type: "send", text, mode });
    try {
      const request = { session_id: state.sessionId, text, mode, debug: activeDebug(state.debug) };
      await streamTurn(request, (event) => {
        dispatch(event);
        if (mode === "voice" && event.type === "token") voice.feed(event.text);
        if (mode === "voice" && event.type === "replace") voice.replace(event.text);
      }, controller.signal);
    } catch {
      if (!controller.signal.aborted) dispatch({ type: "error", kind: "network", message: OFFLINE, recoverable: true });
    } finally {
      if (mode === "voice" && running.current === controller) voice.finish();
      dispatch({ type: "end", turn });
    }
  }

  async function startVoice() {
    if (await voice.start()) setVoiceOn(true);
  }

  function stopVoice() {
    voice.stop();
    setVoiceOn(false);
  }

  return (
    <div className="flex min-h-screen flex-col">
      <Header
        facts={state.facts}
        drawerOpen={drawerOpen}
        onNew={() => dispatch({ type: "reset", sessionId: newSessionId() })}
        onToggleDrawer={() => setDrawerOpen(!drawerOpen)}
      />
      <div className="flex flex-1 flex-col lg:flex-row">
        <main className="flex min-w-0 flex-1 flex-col">
          <div className="flex-1 px-6 pb-6 pt-8">
            <Conversation turns={state.turns} busy={state.busy} onQuickReply={(text) => send(text)} />
          </div>
          <div className="sticky bottom-0">
            {voiceOn ? (
              <VoicePanel state={voice.state} heard={voice.heard} interim={voice.interim}
                mic={voice.analysers.mic} speaker={voice.analysers.speaker} onTypeInstead={stopVoice} />
            ) : (
              <Composer busy={state.busy} onSend={(text) => send(text)} onVoice={startVoice} voiceError={voice.error} />
            )}
          </div>
        </main>
        {drawerOpen && (
          <Drawer state={state} voiceUsage={voice.usage} onDebug={(debug) => dispatch({ type: "debug", debug })} />
        )}
      </div>
    </div>
  );
}
