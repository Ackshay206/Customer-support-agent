# PRD: Customer Support AI Agent (chat + voice)

Status: draft · Owner: Ackshay · Purpose: take-home assessment, AI Engineer role

---

## 1. The problem

A support agent that answers from memory makes things up, and one that acts without checking who it's
talking to is a liability. Customers also switch between typing and talking, and they expect the
agent to remember what they said in the other mode.

We'll build a support agent that:
- answers only from the company's written policies
- checks who the customer is before it acts
- says when it doesn't know, and hands off to a person
- works the same way in chat and voice
- shows exactly what it did and what it cost

The company is fictional: **Lumen**, a B2B SaaS with three plans (Free, Pro, Enterprise). All
customer data and tools are mocked.

## 2. Goals

| Goal | How a reviewer can tell |
|---|---|
| Grounded answers | Every policy answer cites the passage it came from. Out-of-scope questions are declined or escalated, not answered. |
| Safe actions | No action runs before identity, plan and contract checks pass. |
| Live feedback | The user sees each step ("Verifying identity…") as it happens, in chat and in voice. |
| Visible internals | Every turn shows its prompts, tool calls, latency, tokens and estimated cost. |
| Graceful failure | A timed-out model, a rate limit or a failed tool gives a clear message and a way forward, not a crash. |
| One conversation | A user can start in chat, switch to voice, and the agent remembers everything. |

## 3. Users and the main scenario

- **Customer:** a Lumen user with a billing, plan or how-to question, or a request (refund, credit,
  plan change).
- **Reviewer:** the hiring team. They run the demo, read the code, and open the observability drawer.

**Main scenario.** A customer types: "I was double-charged this month, can I get a credit?"
1. The agent verifies their identity.
2. It looks up their plan and checks their contract.
3. It retrieves the billing policy for their plan.
4. It applies a simulated credit and explains why it qualified, citing the policy.

The customer then switches to voice and asks "and when will I see it?". The agent answers without
asking who they are again.

## 4. Requirements

### R1. Chat interface
- Built in React/Next.js. Responses stream token by token over SSE or WebSockets.
- Step status appears live while the agent works: which tool is running, then whether it succeeded or failed.
- Answers show their policy citations.

### R2. Voice mode
- A toggle switches between chat and voice in the same conversation.
- An audio waveform shows that the agent is listening and speaking.
- Live transcripts of both sides appear as they are spoken.
- Interruption: if the user starts talking, the agent stops speaking and listens.

### R3. Observability drawer
- A collapsible panel shows a trace for each turn:
  - the prompts sent
  - the tool calls with their arguments and results
  - latency per step and in total
  - input and output tokens
  - estimated cost
- It also shows session totals.

### R4. RAG and grounding
- Support policies are indexed in a vector database (Pinecone, Qdrant or pgvector).
- Policy answers come only from retrieved passages, with citations.
- Low confidence leads to escalation, not a guess. Low confidence means either of:
  - the retrieval score falls below a threshold
  - a second check finds the retrieved passages don't answer the question
- Out-of-scope questions are declined politely (e.g. "write me a poem", or questions about other companies).

### R5. Multi-step tool orchestration
- The agent runs an autonomous reasoning loop (LangGraph or similar) over at least these mock tools:

| Tool | Does |
|---|---|
| `verify_identity` | confirms the customer (e.g. email + account ID or PIN) |
| `get_subscription` | returns plan tier and billing status |
| `get_contract_status` | returns active / expired / in dispute, and its terms |
| `search_policy` | retrieves policies and guides, filtered to the customer's tier when known |
| `apply_action` | executes a simulated action: a credit or a plan change |
| `escalate_to_human` | opens a mock ticket; always allowed, so a person is always reachable |

- Actions are refused if any check above them failed.
- Every tool's progress streams to the UI.

### R6. Resilience and memory
- **LLM timeout or rate limit:** retry with backoff. If retries run out, show a clear fallback
  message and keep the session alive.
- **Tool failure:** the agent retries the step once; if it fails again, it says what failed and opens a ticket itself.
  A debug switch can force failures so the reviewer can see this.
- **Session memory:** one session ID shared by chat and voice, persisted on the server, so the
  conversation survives a mode switch and a page refresh.

### R7. Deployment
- Both frontend and backend are deployed at public URLs.
- The README gives the live link, how to run locally, the architecture, and the design decisions.

## 5. Demo scenarios (acceptance tests)

| # | User says | Expected |
|---|---|---|
| 1 | "What's your refund policy?" (not logged in) | Policy answer with citation. No identity needed for general info. |
| 2 | "Give me a credit for last month." | Verifies identity → plan → contract, then applies the credit or explains why not. |
| 3 | Same request, but the contract is expired | Action refused. The agent explains why and escalates to a person on its own. |
| 4 | A question the policies don't cover | Escalates. It does not invent an answer. |
| 5 | "Write me a poem about cats." | Declined as out of scope. |
| 6 | Chat request, then a follow-up in voice | Voice turn remembers identity and context. |
| 7 | User interrupts the agent mid-sentence in voice | Agent stops and responds to the new input. |
| 8 | Forced tool failure / LLM timeout | Fallback message, then the session continues. |

## 6. Out of scope

- Real authentication, payments or CRM integrations. Everything is mocked.
- Multi-language support.
- An admin or human-agent console. Escalation creates a mock ticket.
- Production-scale load, multi-tenancy, analytics dashboards.

## 7. Assumptions

- Mock data: about 5 customers across the three tiers and contract states, including one expired
  and one in dispute.
- Policies: about 10–15 short markdown documents (refunds, billing, SLAs per tier, cancellation,
  security, getting started).
- The cost estimate uses the model provider's published per-token prices, kept in config.

## 8. Open questions

Defaults chosen while we wait for answers (see SPEC §1): Gemini as the agent model with GPT as the
fallback, Supabase Postgres for both vectors (pgvector) and memory, Deepgram for voice, and Render +
Vercel for hosting.


1. What is the deadline, and what should be submitted (repo, live URL, demo video, write-up)?
2. Is there a preferred stack: Next.js + FastAPI, or Node throughout?
3. Which LLM and voice providers should be used, and is there a budget? A realtime voice API
   (e.g. OpenAI Realtime) or a speech-to-text → LLM → text-to-speech pipeline?
4. Where should it be deployed? Do they need a link that stays live?
5. Are they evaluating code quality, product polish, or both? This decides where to spend time.
