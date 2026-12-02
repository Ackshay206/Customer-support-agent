"use client";

// The one page: header, conversation, composer, and the trace drawer beside them.

import { useEffect, useReducer, useState } from "react";

import { Composer } from "@/components/Composer";
import { Conversation } from "@/components/Conversation";
import { Drawer } from "@/components/Drawer";
import { Header } from "@/components/Header";
import { loadSession, streamTurn } from "@/lib/chat";
import { initialState, reduceEvent } from "@/lib/reduce";
import { getSessionId, newSessionId } from "@/lib/session";
import type { Debug, Mode } from "@/lib/types";

const OFFLINE = "Can't reach the server. Check your connection and try again.";

// Only the switches that are on, so the request stays small.
function activeDebug(debug: Debug): Partial<Debug> {
  return Object.fromEntries(Object.entries(debug).filter(([, value]) => value)) as Partial<Debug>;
}

export default function Home() {
  const [state, dispatch] = useReducer(reduceEvent, undefined, () => initialState());
  const [drawerOpen, setDrawerOpen] = useState(true);

  // The session id lives in localStorage, which only exists in the browser.
  useEffect(() => {
    const sessionId = getSessionId();
    dispatch({ type: "reset", sessionId });
    loadSession(sessionId).then((data) => data && dispatch({ type: "restore", data }));
  }, []);

  async function send(text: string, mode: Mode = "chat") {
    if (state.busy || !state.sessionId) return;
    dispatch({ type: "send", text, mode });
    try {
      const request = { session_id: state.sessionId, text, mode, debug: activeDebug(state.debug) };
      await streamTurn(request, dispatch);
    } catch {
      dispatch({ type: "error", kind: "network", message: OFFLINE, recoverable: true });
    } finally {
      dispatch({ type: "end" });
    }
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
            <Composer busy={state.busy} onSend={(text) => send(text)} />
          </div>
        </main>
        {drawerOpen && <Drawer state={state} onDebug={(debug) => dispatch({ type: "debug", debug })} />}
      </div>
    </div>
  );
}
