# Lumen Support: frontend

The Next.js page for the support agent: chat, voice, and the trace drawer. See the
[root README](../README.md) for what it does and how the pieces fit.

```bash
npm install
cp .env.example .env.local   # NEXT_PUBLIC_API_URL; blank means http://localhost:8000
npm run dev                  # http://localhost:3000
npm test && npm run lint && npm run build
```

- `lib/`: types, the SSE client (`chat.ts`), the reducer (`reduce.ts`), voice (`voice.ts`, `useVoice.ts`, `voice-logic.ts`)
- `components/`: Header, Conversation, StepList, Composer, VoicePanel, Waveform, Drawer
