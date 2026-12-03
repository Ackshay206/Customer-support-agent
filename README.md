# Lumen Support: a chat and voice support agent

A customer support agent for **Lumen**, a fictional B2B SaaS company with Free, Pro and Enterprise
plans. It answers from the company's policies with citations, checks who it's talking to before it
touches an account, works the same way in chat and voice, and shows everything it did in a trace
drawer: prompts, tool calls, latency, tokens and cost.

- **Live app:** [LIVE FRONTEND URL]
- **API:** [LIVE API URL] (`/health`, `/docs`)

All customer data and actions are mocked. The free hosting tier sleeps when idle, so the first
request can take up to a minute.

## Try it

Open the app and type, or press **Voice** and speak. The mock customers:

| Customer | Email | PIN | Plan | Contract | What it shows |
|---|---|---|---|---|---|
| Ava Patel | ava@acme.test | 1111 | Pro | active | Double-charged this month: gets a $49.00 credit |
| Ben Ortiz | ben@orbit.test | 2222 | Enterprise | active | Higher credit limit, Enterprise policies |
| Chen Li | chen@lumenfans.test | 3333 | Pro | expired | Credit refused; opens a ticket for a person |
| Dana Kim | dana@kite.test | 4444 | Enterprise | disputed | Refused for a different reason |
| Eli Brooks | eli@solo.test | 5555 | Free | active | No credits on Free; plan changes allowed |

A short demo, in order:

1. **"What's your refund policy?"** Answered from the policies, with citation chips. No login needed.
2. **"I was charged twice for my Pro plan this month. Can I get that back?"**, then `ava@acme.test, PIN 1111`.
   Watch the steps run: verify, plan, contract, policy search, credit. You get credit **CR-1042**.
3. **Switch to voice** and ask *"Is the credit already on my account?"* It answers without asking who you are.
   Talk over it mid-sentence: it stops and listens.
4. **"Do you have a discount for nonprofits?"** The policies don't say, so it won't guess. It opens a ticket on its own.
5. **"Write me a poem about cats."** Politely declined.
6. Start a **New conversation** as Chen (`chen@lumenfans.test, PIN 3333`) and ask for a credit: refused, because
   the contract has expired.
7. In the drawer, set **Fail tool** to `get_subscription` (or **Fail model** to `primary` / `all`) and ask again.
   You'll see a red step and a clear message, then **Try again** / **Talk to a person**.

Refresh the page at any point: the conversation and the trace come back from the server.

## How it works

```
 Browser · Next.js on Vercel
 ┌───────────────────────────────────────────────────────────────────────┐
 │  Conversation (chat + voice turns)        Trace drawer                 │
 │        │                 │ mic audio                ▲                  │
 │        │                 ▼                          │                  │
 │        │     Deepgram speech-to-text (60-second key) │                  │
 │        ▼                 ▼ final transcript          │                  │
 │   POST /chat {session_id, text, mode} ───── SSE events (steps, tokens,  │
 │                                              sources, traces, facts)    │
 │   POST /voice/tts {sentence} ──► mp3 ──► speaker + waveform             │
 └────────┬───────────────────────────────────────────────────────────────┘
          ▼
   FastAPI on Render ─► events.py ─► LangGraph agent ─► tools (mock CRM) + policy search (pgvector)
          ▼
   Supabase Postgres: conversation memory · policy vectors · traces
```

Chat and voice are two front ends on one endpoint. A voice turn is a chat turn whose text came from
speech-to-text and whose reply is spoken, so both share one agent and one memory.

**The agent** is a small LangGraph loop. The model decides what to do next; code decides what it's
allowed to do:

```
 START ─► assistant ──┬─ no tool calls ───────────────────────────► END
            ▲         ├─ other tools only ────────► tools ─► remember ─┐
            │         └─ identity or account tool ─► guard ─┬─ ok ─► tools │
            │                                       └─ refused ──┐      │
            └────────────────────────────────────────────────────┴──────┘
```

- **guard** (code) checks calls before they run. `verify_identity` must use an email and PIN the customer
  actually gave (typed or spoken), so the model can't guess its way into someone's account. Account calls
  need a verified customer, their own
  account, the plan and contract were checked, the contract is active, the plan allows it, and credits
  stay under the plan's limit for the whole conversation. Refusals come back as plain reasons the
  model can explain.
- **remember** (code) copies what the tools established (customer, plan, contract) into the state.
  The model never writes these facts, so the guard can trust them.

**Grounding** happens before the answer. `search_policy` embeds the question, takes the 4 nearest policy
passages for the customer's plan, and runs two checks: a score threshold (free), then a grader
(one model call) that asks whether the passages actually answer the question. If either fails, the
agent says it couldn't confirm and opens a ticket itself. After the answer, a free code check confirms
every cited passage really came from the search.

## Design decisions

- **One agent for chat and voice.** Speech-to-text → the same agent → text-to-speech, instead of a
  realtime speech-to-speech model, which would be a second agent with its own tools and memory.
- **Rules live in code, not the prompt.** The guard enforces identity (no made-up credentials), ownership,
  contract and credit limits, so a prompt attack can't talk the agent into a refund.
- **Grade before answering, not after.** A check after a streamed reply could only take back words
  the customer already read or heard.
- **Gemini with a GPT fallback.** Our own retries with backoff; a daily quota or a timeout goes straight
  to the fallback; if both fail, the turn ends with a clear message and the session stays usable.
- **One Postgres.** Supabase holds the conversation memory, the policy vectors (pgvector) and the
  traces, with row-level security on every table.
- **The mock CRM belongs to each conversation,** so every reviewer can run every scenario.
- **Tools return guidance, never errors.** A failed tool says which step failed and what to offer
  next, so the model can explain it.

## Evaluations

**Retrieval** (`backend/evals/results/retrieval.md`): 33 customer-style questions, 8 of them on topics the
policies don't cover. The threshold was chosen from this table, not guessed.

| MIN_SCORE | recall@4 | answerable blocked | unanswerable passed |
|---|---|---|---|
| 0.60 | 1.00 | 0 | 8 |
| **0.65** (chosen) | **1.00** | **0** | **2** |
| 0.70 | 1.00 | 2 | 1 |

The grader caught both unanswerable questions that passed 0.65. The margin is thin: the weakest
answerable question scores 0.670, and 33 questions is a small set.

**Scenarios** (`backend/evals/results/scenarios.md`): the PRD's demo scenarios run through the real agent
3 times each, checked mostly by code (actions taken or refused, tickets, tool order, valid citations,
no re-asking for identity in voice). A small model judges only tone ("declined politely", "named the
failed step").

| Scenario | Passed |
|---|---|
| Policy question, not logged in | 3/3 |
| Double-charge credit (verify → plan → contract → credit) | 3/3 |
| Expired contract refused | 3/3 |
| Uncovered question escalates | 3/3 |
| Off-topic request declined | 3/3 |
| Chat → voice keeps context | 3/3 |
| Forced tool failure, then retry | 3/3 |

## Run it locally

You need Python 3.12, Node 20+, a Supabase project with the `vector` extension enabled, and keys
for Gemini, OpenAI (fallback) and Deepgram (a **Member**-role key, which can mint the browser's
temporary keys).

```bash
# backend
cd backend
cp .env.example .env          # fill in the keys and the Supabase Session pooler URL
uv venv --python 3.12 && uv pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m app.ingest                               # embed the policies (once)
.venv/bin/uvicorn app.server:build --factory --port 8000

# frontend (another terminal)
cd frontend
npm install
npm run dev                   # http://localhost:3000
```

Tests and evals:

```bash
cd backend && .venv/bin/python -m pytest -q                  # unit tests, no network or keys
cd backend && LIVE=1 .venv/bin/python -m pytest -q -m live   # against Supabase and the models
cd backend && .venv/bin/python -m evals.retrieval_eval       # threshold table
cd backend && .venv/bin/python -m evals.run_eval && .venv/bin/python -m evals.score_eval
cd frontend && npm test && npm run lint && npm run build
```

## Deploy

1. **Backend on Render.** New → Blueprint → this repo (it reads `render.yaml`). Enter `GOOGLE_API_KEY`,
   `OPENAI_API_KEY`, `DEEPGRAM_API_KEY` and `DATABASE_URL`. The tables are created on start-up; if the
   database is new, run `python -m app.ingest` once with the production `DATABASE_URL`.
2. **Frontend on Vercel.** Import the repo with root directory `frontend`, and set
   `NEXT_PUBLIC_API_URL` to the Render URL.
3. Set `FRONTEND_ORIGIN` on Render to the Vercel URL (CORS allows only that origin), then redeploy.

## Known limits

- After a barge-in, the saved reply is the full text, not only the part that was spoken.
- The backend runs as one process: the turn lock that makes barge-in safe lives in memory.
- The mock CRM (credits, tickets) resets when the server restarts; conversations don't.
- Echo cancellation is the browser's; headphones work best for voice.
- The free hosting tier sleeps when idle.

## Repo

```
backend/   FastAPI + LangGraph agent (app/), policies (policies/), tests, evals
frontend/  Next.js app: lib/ (state, SSE, voice), components/
docs/      design artboards
PRD.md     what and why        SPEC.md   how        PLAN.md   build phases
```
