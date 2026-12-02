# Lumen Support Agent: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement
> this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. **No step ever commits:**
> the owner commits, reviews and merges every phase (see "How each phase runs").

**Goal:** Build the chat and voice customer support agent described in SPEC.md, with its observability
drawer, guarded tools and grounded answers, in six phases. Each phase is tested before the next starts.

**Architecture:** A LangGraph loop (`assistant → guard → tools → remember`) runs behind a FastAPI
server that streams UI events over SSE. Policies sit in pgvector and conversations in a Postgres
checkpointer, both on Supabase. A Next.js page draws chat, voice (Deepgram STT and TTS) and the drawer
from those events.

**Tech Stack:** Python 3.12, LangChain v1, LangGraph, langchain-google-genai, langchain-openai,
FastAPI, psycopg + Supabase Postgres (pgvector), pytest. On the frontend: Next.js (App Router),
TypeScript, Tailwind, Vitest.

**Spec:** `SPEC.md` (how), with `PRD.md` (what and why) and `CLAUDE.md` (code style, git rules). Read
all three before any task. The visual reference for the frontend is in `docs/design/`, copied there
before phase 4.

## Global Constraints

- **Git:** never run `git add`, `commit`, `push`, `merge`, `rebase`, `reset` or `stash`. Leave every change uncommitted.
- **Python:** `>=3.12`, with `langchain>=1.3`, `langchain-core>=1.6`, `langgraph>=1.2` and `langchain-google-genai>=4.3`, the course's versions.
- **Agent model:** `MODEL` defaults to `google_genai:gemini-3.5-flash-lite`, and `FALLBACK_MODEL` to `openai:gpt-4.1-mini`.
- **Embeddings:** `gemini-embedding-001`, 3072 dims, in `policy_chunks.embedding VECTOR(3072)`.
- **Env vars:** `GOOGLE_API_KEY`, `OPENAI_API_KEY`, `DEEPGRAM_API_KEY`, `DATABASE_URL`, `MODEL`, `FALLBACK_MODEL`, `FRONTEND_ORIGIN`; `NEXT_PUBLIC_API_URL` on the frontend.
- **Mock data:** fixed date `DEMO_TODAY = date(2026, 12, 1)`, with the reserved `.test` email domain.
- **Backend code:** no `async def`. No classes except Pydantic models, state classes and test fakes.
- **Style:** everything in CLAUDE.md's "Code style" section applies to every file.
- **UI events:** exactly SPEC §6.2. Tool traces also carry `artifact`.
- **Step labels:** `TOOL_LABELS` = `verify_identity` "Verifying identity", `get_subscription` "Checking your plan", `get_contract_status` "Checking contract status", `search_policy` "Searching policies", `apply_action` "Applying {action}", `escalate_to_human` "Opening a ticket".
- **Fixed copy:**
  - `FALLBACK_MESSAGE` = "I'm having trouble reaching my systems right now. Your conversation is saved; try again in a moment, or I can open a ticket."
  - `STUCK_MESSAGE` = "I'm having trouble finishing this, so I've opened a ticket ({ref}). Someone from the team will follow up."
  - `NOT_RUN_NOTE` = "Not run because another call in this step was refused. Call it again if you still need it."
  - `CANCELLED_NOTE` = "Cancelled before it ran."
- **Limits:** `MAX_INPUT_CHARS = 2000`, `MAX_TURNS_PER_SESSION = 40`, `RECURSION_LIMIT = 24`, `LLM_TIMEOUT = 20`, `LLM_TRIES = 3`, `RETRY_BASE = 1`, `TOP_K = 4`, `TURN_WAIT_SECONDS = 10`, `TTS_MAX_CHARS = 500`, `TOKEN_TTL_SECONDS = 60`.
- **Plan rules** (`data.py`):
  - `ACTION_RULES = {"credit": {"pro", "enterprise"}, "plan_change": {"free", "pro", "enterprise"}}`
  - `CREDIT_LIMITS = {"free": 0, "pro": 200, "enterprise": 2000}`
  - `SLA_HOURS = {"free": 72, "pro": 24, "enterprise": 4}`

## Review Focus

Five inputs the spec implies but doesn't spell out, and that a real user will hit. Each has a test in
the task that owns the code.

1. **Identity typed loosely:** an email in odd case with spaces, a PIN with spaces, a lowercase customer ID (`c-1001`). These should be accepted as the same customer. Tests in Task 1.2 and Task 1.4.
2. **Bad action arguments:** a credit of 0, a negative credit, a missing amount, or an unknown or unchanged plan. These are refused with guidance and nothing is logged. Tests in Task 1.2.
3. **Bad requests:** a blank message, one longer than 2000 characters, or a malformed session ID. These get a 422, never a crash or a model call. Tests in Task 3.3.
4. **A brand-new browser:** `GET /sessions/{id}` for a session that doesn't exist returns an empty history, not a 404 or 500. Test in Task 3.3.
5. **Gemini content blocks:** replies whose `content` is a list containing thinking and tool blocks. Tokens and history show only the text. Tests in Task 1.1 and Task 3.1.

---

## How each phase runs

| Step | Who | What |
|---|---|---|
| 1 | Owner | Commits the previous work on its branch and merges it into `main`. Before phase 1, commits the docs on `main`. |
| 2 | Claude | `git switch main && git switch -c phase-N-<name>`, then checks `git status` is clean. |
| 3 | Claude | **Phases 1–2:** each task went to a fresh implementer subagent, then a reviewer. **From phase 3 on (owner's call, 2026-12-02):** Claude writes the code directly in the session, with no subagents. The code stays simple and in the course style, and tests are **minimal**: a few focused tests per module for the core behavior and the Review Focus items, not exhaustive tables. Changes stay uncommitted. |
| 4 | Claude | After each task, runs the full test suite. The next task starts only when it's green. |
| 5 | Claude | After the last task, Claude reads the phase's diff once against SPEC, CLAUDE.md style and the Review Focus, and fixes what it finds. Phases 1–2 used a reviewer subagent for this step. |
| 6 | Claude | Runs the **phase gate** (below), then reports the results, the changed files, and **ready-to-run commands to commit the branch and push it to GitHub**. **Then stops.** |
| 7 | Owner | Commits on the branch, reviews, merges into `main`, and pushes if they want to. |

Branches: `phase-1-agent-core`, `phase-2-rag`, `phase-3-server`, `phase-4-chat-ui`, `phase-5-voice`,
`phase-6-deploy`. Each one is created from `main` only when its phase starts, so it always includes
the previous phase.

**What the owner provides, and when:**

| Before phase | Needed |
|---|---|
| 1 | Nothing. All unit tests run without keys. `GOOGLE_API_KEY` and `OPENAI_API_KEY` in `backend/.env` are needed only for the optional terminal smoke test. |
| 2 | `backend/.env` with `GOOGLE_API_KEY`, `OPENAI_API_KEY`, `DATABASE_URL`. `DATABASE_URL` is Supabase's pooled connection string. |
| 5 | `DEEPGRAM_API_KEY` in `backend/.env`, from a key with the **Member** role (needed to mint the browser's temporary keys), and Chrome with a microphone for the manual voice check |
| 6 | A GitHub push of `main` by the owner, plus Render and Vercel accounts |

---

## Phase 1: Agent core (`phase-1-agent-core`)

The graph, the mock CRM, the guard and the fallback path, all tested with fake models and no network.

### Task 1.1: Backend scaffold, config, util

**Files:**
- Create: `backend/requirements.txt`, `backend/requirements-dev.txt`, `backend/pytest.ini`, `backend/.env.example`
- Create: `backend/app/__init__.py`, `backend/app/config.py`, `backend/app/util.py`
- Test: `backend/tests/test_util.py`

**Interfaces:**
- Produces:
  - `config.py`: `MODEL`, `FALLBACK_MODEL`, `LLM_TIMEOUT`, `LLM_TRIES`, `RETRY_BASE`, `RECURSION_LIMIT`, `DEMO_TODAY`, `PRICES: dict[str, tuple[float, float]]` (USD per million input/output tokens), `TOOL_LABELS: dict[str, str]`, `SYSTEM_NAMES: dict[str, str]` (tool → "billing system" and so on, for failure notes), `ACCOUNT_TOOLS = {"get_subscription", "get_contract_status", "apply_action"}`. `load_dotenv()` runs at the top.
  - `util.text_of(message) -> str`
  - `util.cost_of(model_name: str, usage: dict | None) -> float`
  - `util.emit(event: dict) -> None`
  - `util.messages_for_trace(messages: list) -> list[dict]`

- [ ] **Step 1: Write the scaffold files.**
  - `requirements.txt`: `langchain>=1.3`, `langchain-core>=1.6`, `langgraph>=1.2`, `langchain-google-genai>=4.3`, `langchain-openai`, `pydantic>=2.12`, `python-dotenv>=1.2`
  - `requirements-dev.txt`: `pytest`
  - `pytest.ini`: `pythonpath = .`, `testpaths = tests`, a `live` marker, and `addopts = -m "not live"`
  - `.env.example`: every variable from Global Constraints, values blank

  Then run `cd backend && uv venv --python 3.12 && uv pip install -r requirements.txt -r requirements-dev.txt`. Expected: it installs without errors.
- [ ] **Step 2: Write the failing tests** in `tests/test_util.py`:

```python
def test_text_of_keeps_text_blocks_and_skips_thinking_and_tool_blocks():
    msg = AIMessage(content=[{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "Hi "},
                             {"type": "tool_use", "id": "1", "name": "x", "input": {}}, {"type": "text", "text": "there"}])
    assert text_of(msg) == "Hi there"

def test_text_of_returns_plain_strings():
    assert text_of(AIMessage(content="hello")) == "hello"

def test_cost_of_prices_per_million_tokens_and_ignores_the_provider_prefix(monkeypatch):
    monkeypatch.setattr(config, "PRICES", {"m": (1.0, 2.0)})
    usage = {"input_tokens": 1_000_000, "output_tokens": 500_000}
    assert cost_of("google_genai:m", usage) == 2.0

def test_cost_of_an_unknown_model_or_missing_usage_is_zero():
    assert cost_of("nope", {"input_tokens": 5, "output_tokens": 5}) == 0.0
    assert cost_of("m", None) == 0.0

def test_emit_outside_a_graph_does_nothing():
    emit({"type": "step"})   # must not raise

def test_messages_for_trace_lists_role_text_and_tool_calls():
    msgs = [HumanMessage("hi"), AIMessage(content="", tool_calls=[{"name": "verify_identity", "args": {}, "id": "c1"}])]
    assert messages_for_trace(msgs) == [{"role": "human", "content": "hi"},
                                        {"role": "ai", "content": "", "tool_calls": ["verify_identity"]}]
```

- [ ] **Step 3: Run** `cd backend && .venv/bin/python -m pytest tests/test_util.py -q`. Expected: FAIL (`app.util` doesn't exist).
- [ ] **Step 4: Implement `config.py` and `util.py`.**
  - **`text_of`:** copy it from the course (`agentic-ai-course/DADA2/rag/util.py`), with its docstring.
  - **`emit`:** wraps `langgraph.config.get_stream_writer()` and does nothing when there's no graph context. Catch only `RuntimeError`.
  - **`PRICES`:** real numbers for `gemini-3.5-flash-lite`, `gpt-4.1-mini` and `gemini-embedding-001`, from each provider's pricing page. The comment names the page and today's date.
- [ ] **Step 5: Run** `.venv/bin/python -m pytest -q`. Expected: PASS.
- [ ] **Step 6: Checkpoint.** Run `git status --short` and list the new files. Don't commit.

### Task 1.2: Mock CRM and the five account tools

**Files:**
- Create: `backend/app/data.py`, `backend/app/prompts.py` (tool notes only for now), `backend/app/tools.py`
- Test: `backend/tests/test_tools.py`

**Interfaces:**
- Consumes: `config.SYSTEM_NAMES`, `config.DEMO_TODAY`
- Produces:
  - `data.py`:
    - `CUSTOMERS`, `CONTRACTS` (the five customers from SPEC §5). C-1001 has `$49.00` Pro charges on 2026-10-01, 2026-11-01, 2026-12-01 and 2026-12-01 again.
    - `ACTION_RULES`, `CREDIT_LIMITS`, `SLA_HOURS`, `PLANS = {"free", "pro", "enterprise"}`, `DEFAULT_SLA_HOURS = 72`
    - `LOG: dict[str, list[dict]]`
    - `normalize_id(customer_id: str) -> str`
    - `find_customer(email: str, pin: str) -> dict | None`
    - `record(session_id: str, kind: str, details: dict) -> str` returns a reference. The number is the base plus the count of earlier entries of that kind in the session. Bases: credit `CR-1042`, plan_change `PC-3001`, ticket `T-2051`.
    - `session_log(session_id: str) -> list[dict]`, `reset() -> None`
  - `prompts.py`: `SERVICE_DOWN_NOTE` = "The {system} didn't respond. Tell the customer which step failed and offer to try again or escalate."
  - `tools.py`:
    - `session_of(config) -> str` (the `thread_id`, default `"local"`)
    - `failing(config, name: str) -> bool` (`fail_tool` equals `name` or `"all"`)
    - the tools, each `@tool(response_format="content_and_artifact")` with an injected `config: RunnableConfig`:
      - `verify_identity(email, pin)`
      - `get_subscription(customer_id)`
      - `get_contract_status(customer_id)`
      - `apply_action(customer_id, action: Literal["credit", "plan_change"], reason: str, amount: float | None = None, new_plan: str | None = None)`
      - `escalate_to_human(reason: str, customer_id: str | None = None)`
    - `TOOLS` (these five; phase 2 adds `search_policy`)
  - Artifacts:
    - `verify_identity` returns `{"customer_id", "tier": None, "contract_status": None}`
    - `get_subscription` returns `{"tier"}`
    - `get_contract_status` returns `{"contract_status"}`
    - `apply_action` returns `{"action": {...}}`
    - `escalate_to_human` returns `{"ticket": {...}}`
    - a forced failure returns `{"failed": True}`

- [ ] **Step 1: Write the failing tests.** Use an autouse fixture that calls `data.reset()`. Run every tool through the helper `run(tool, args, **configurable)`, which calls `tool.invoke({"type": "tool_call", "id": "c1", "name": tool.name, "args": args}, config={"configurable": {"thread_id": "s1", **configurable}})` and returns the `ToolMessage`.
  - `test_verify_identity_accepts_email_case_and_spaces`: args `" AVA@acme.test "` and `" 1111 "` give `artifact["customer_id"] == "C-1001"`.
  - `test_verify_identity_rejects_a_wrong_pin`: the artifact is `{}` and the content has "No customer matches".
  - `test_get_subscription_shows_the_duplicate_charge`: the content has `"$49.00"` at least twice and the artifact is `{"tier": "pro"}`.
  - `test_get_subscription_accepts_a_lowercase_id`: `"c-1001"` gives `artifact == {"tier": "pro"}`.
  - `test_get_contract_status_for_each_customer`: parametrized over C-1001 active, C-1003 expired and C-1004 disputed.
  - `test_apply_action_credit_returns_a_reference_and_logs_it`: the content has "CR-1042", and `session_log("s1")[0]["kind"] == "credit"`.
  - `test_credits_show_up_in_the_next_subscription_lookup`: after the credit, the `get_subscription` content has "CR-1042".
  - `test_each_session_has_its_own_log`: a credit in `s1` and one in `s2` are both "CR-1042".
  - `test_apply_action_rejects_a_non_positive_or_missing_amount`: parametrized over `0`, `-5` and `None`. The content has "amount" and the log is empty.
  - `test_apply_action_rejects_an_unknown_or_unchanged_plan`: `"gold"` and `"pro"` for a Pro customer. The content has "plan" and the log is empty.
  - `test_escalate_uses_the_plan_sla`: C-1002 gives "4 hours", no customer gives "72 hours", and the content has "T-2051".
  - `test_forced_failure_returns_guidance_and_failed`: parametrized over the five tool names plus `fail_tool="all"`. The content has "didn't respond" and `artifact["failed"] is True`.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_tools.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement `data.py`, `prompts.py` and `tools.py`.** Each tool:
  - checks `failing` first
  - normalizes its IDs
  - returns `(content, artifact)` and never raises

  Content wording follows SPEC §5, e.g. "Verified: Ava Patel, customer C-1001." and "Credit of $49.00 applied, reference CR-1042. It will appear on the next invoice."
- [ ] **Step 4: Run** `.venv/bin/python -m pytest -q`. Expected: PASS.
- [ ] **Step 5: Checkpoint.** `git status --short`. Don't commit.

### Task 1.3: Models: retries, fallback and the debug switch

**Files:**
- Create: `backend/app/models.py`, `backend/tests/fakes.py`
- Test: `backend/tests/test_models.py`

**Interfaces:**
- Consumes: `util.emit`, `util.text_of`, `util.cost_of`, `util.messages_for_trace`, `config.LLM_*`, `config.RETRY_BASE`
- Produces:
  - `load_models() -> list[tuple[str, BaseChatModel]]`: `[(MODEL, init_chat_model(MODEL, timeout=LLM_TIMEOUT, max_retries=0)), (FALLBACK_MODEL, …)]`, wrapped in `functools.cache`.
  - `is_daily_quota(error: Exception) -> bool`: true when the message has `"RESOURCE_EXHAUSTED"` or `"429"`, and also `"PerDay"`.
  - `call_model(models: list[tuple[str, Runnable]], messages: list, label: str, config: RunnableConfig | None = None) -> Any | None`. It returns the first successful result, or `None` when every model failed or was switched off.
  - Per attempt it emits `{"type": "trace", "kind": "llm", "label", "model", "status": "ok"|"failed", "attempt", "ms", "prompt", "output", "tool_calls", "input_tokens", "output_tokens", "cost", "error"}`. Usage is read from `result.usage_metadata`, or from `result["raw"]` when the result is a dict (structured output with `include_raw=True`).
  - `tests/fakes.py`:
    - `FakeModel(FakeMessagesListChatModel)`, whose `bind_tools` returns `self`. Subclass `FakeMessagesListChatModel`, not `GenericFakeChatModel`: the generic one streams, and streaming drops `tool_calls`.
    - `BrokenModel(FakeModel)`, which raises `RuntimeError(error)` on every call and counts the calls.
    - `ai(text: str = "", calls: list[tuple[str, dict]] = ()) -> AIMessage`, which builds tool calls with ids `c1, c2, …` and sets `usage_metadata` to 10 in / 5 out.

- [ ] **Step 1: Write the failing tests.** Monkeypatch `models.time.sleep` to record the delays, and `models.emit` to collect events.
  - `test_call_model_returns_the_primary_reply`
  - `test_call_model_retries_with_backoff_then_falls_back`: the primary is `BrokenModel("503 unavailable")`. The sleeps are `[1, 2]`, the primary is called 3 times, and the fallback's reply comes back.
  - `test_a_daily_quota_error_skips_retries`: `"429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel"` gives no sleeps, 1 primary call, and the fallback's reply.
  - `test_both_models_failing_returns_none`
  - `test_fail_model_primary_uses_the_fallback`: with `{"configurable": {"fail_model": "primary"}}` and a working primary, the fallback's reply comes back and the primary is never called.
  - `test_fail_model_all_returns_none`
  - `test_each_attempt_emits_a_trace`: after one failure and then success, the statuses are `["failed", "ok"]` and the ok trace has `input_tokens == 10`.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_models.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement `models.py`.** The module docstring explains the retry policy: per-minute limits clear by themselves, per-day ones don't, so the daily quota goes straight to the fallback. Catching `Exception` inside `call_model` is right here, because it's the boundary.
- [ ] **Step 4: Run** `.venv/bin/python -m pytest -q`. Expected: PASS.
- [ ] **Step 5: Checkpoint.** `git status --short`. Don't commit.

### Task 1.4: The agent graph

**Files:**
- Modify: `backend/app/prompts.py` (add `SUPPORT_PROMPT`, `MODE_RULES`, `FALLBACK_MESSAGE`, `STUCK_MESSAGE`, `NOT_RUN_NOTE`, `CANCELLED_NOTE`)
- Create: `backend/app/agent.py`
- Test: `backend/tests/test_agent.py`

**Interfaces:**
- Consumes: `tools.TOOLS`, `config.ACCOUNT_TOOLS`, `models.call_model`, `models.load_models`, `data.*`
- Produces:
  - `SupportState(MessagesState)` with `customer_id`, `tier`, `contract_status`, each `str | None`
  - `facts_note(state) -> str`. Exact copy: "Verified customer C-1001, Pro plan, contract active." or "No customer verified yet."
  - `system_prompt(state, config) -> str`, which fills `SUPPORT_PROMPT` with `today`, `MODE_RULES[mode]` and `facts_note`
  - `account_problem(state, call: dict) -> str | None`: SPEC §3.3, with IDs normalized before comparing
  - `guard(state) -> dict`, `remember(state) -> dict`, `after_assistant(state) -> str`, `after_guard(state) -> str`
  - `build_agent(models: list[tuple[str, BaseChatModel]], checkpointer=None)`: SPEC §3.2. On `None` from `call_model` the assistant node returns `AIMessage(FALLBACK_MESSAGE)`.
  - `human(text: str, mode: str) -> HumanMessage`, with `additional_kwargs={"mode": mode}`
  - `turn_config(session_id: str, mode: str = "chat", debug: dict | None = None) -> dict`, which gives `{"configurable": {"thread_id", "mode", **debug}, "recursion_limit": RECURSION_LIMIT}`
  - `repair_dangling_calls(agent, config) -> None`. For each unanswered tool call on the last `AIMessage`, it runs `update_state(config, {"messages": [ToolMessage(CANCELLED_NOTE, tool_call_id=…)]}, as_node="guard")`.
  - `finish_stuck_turn(agent, config) -> str`. It repairs, records a ticket ("agent could not finish"), appends `AIMessage(STUCK_MESSAGE.format(ref=…))` with `as_node="assistant"`, and returns that text.
  - `ask(agent, session_id: str, text: str, mode: str = "chat", debug: dict | None = None) -> str`. It repairs, invokes, catches `GraphRecursionError` and calls `finish_stuck_turn`, and returns `text_of` of the last message.
  - `python -m app.agent`: a terminal chat using `build_agent(load_models(), InMemorySaver())` and the session `"terminal"`.

- [ ] **Step 1: Write the failing tests.** Use an autouse `data.reset()` and the agents from `build_agent([("fake", FakeModel(responses=[...])), ("backup", FakeModel(responses=[...]))], InMemorySaver())`.
  - `test_account_problem_cases`, a parametrized table of state + call → the expected substring, or `None`:
    - not verified → "not verified"
    - another customer's ID → "verified customer's"
    - `"c-1001"` for get_subscription while verified as C-1001 → `None`
    - apply_action before plan and contract are checked → "check the plan"
    - expired → "expired"
    - disputed → "disputed"
    - credit on Free → "not available on the free plan"
    - credit of 250 on Pro → "$200"
    - credit of 49 on active Pro → `None`
    - plan_change on active Free → `None`
  - `test_guard_answers_every_call_when_one_is_refused`: verify_identity + apply_action while unverified gives 2 ToolMessages, and the verify one is `NOT_RUN_NOTE`.
  - `test_guard_lets_allowed_calls_through`: `guard(state) == {}`.
  - `test_remember_copies_facts_and_ignores_other_keys`: the artifact `{"tier": "pro", "sources": [...]}` gives `{"tier": "pro"}`.
  - `test_verifying_another_account_clears_old_facts`
  - `test_credit_flow_reaches_apply_action`. The script is: verify → subscription + contract → apply_action(credit, 49.0) → "Done." The reply is "Done.", the log has one credit, and the state facts are C-1001 / pro / active.
  - `test_parallel_verify_and_act_is_refused_then_retried`: after the first step the log is empty, and the apply_action ToolMessage contains "not verified".
  - `test_expired_contract_never_reaches_the_tool`: Chen's flow ends with an empty log.
  - `test_both_models_failing_ends_with_the_fallback_message`: two `BrokenModel`s. `ask` returns `FALLBACK_MESSAGE`, and the last message has no tool calls.
  - `test_recursion_limit_opens_a_ticket`: a model that always calls `get_subscription` while unverified. The reply has "T-2051", and the next `ask` works.
  - `test_repair_answers_dangling_calls`: append an AIMessage with tool calls via `update_state`, repair it, and check the next `ask` returns the scripted reply.
  - `test_voice_mode_rules_and_facts_reach_the_prompt`
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_agent.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement `prompts.py` additions and `agent.py`** as in SPEC §3.
  - The module docstring has the §3.2 diagram.
  - `SUPPORT_PROMPT` holds the rules from SPEC §3.5, each once. Its first lines say what the agent is; `{mode_rules}` and `{facts}` go last.
- [ ] **Step 4: Run** `.venv/bin/python -m pytest -q`. Expected: PASS, all tests in the suite.
- [ ] **Step 5: Checkpoint.** `git status --short`. Don't commit.

### Phase 1 gate

- [ ] `cd backend && .venv/bin/python -m pytest -q`: all pass, no network.
- [ ] If `backend/.env` has the model keys: run `printf "I was charged twice, can I get a credit?\nava@acme.test, PIN 1111\nquit\n" | .venv/bin/python -m app.agent`. The agent should verify Ava and check her plan and contract. CR-1042 appears only from phase 2 on, because the prompt requires `search_policy` before acting and that tool arrives in phase 2. Then repeat with `chen@lumenfans.test, PIN 3333`; the reply should refuse because the contract has expired.
- [ ] Reviewer subagent: style and spec pass. Report to the owner and stop.

---

## Phase 2: Policies, RAG and behavior evals (`phase-2-rag`)

### Task 2.1: The policy corpus and chunker

**Files:**
- Create: `backend/policies/*.md`, 12 files: `refunds-and-credits`, `billing-and-invoices`, `plans-and-pricing`, `free-plan`, `pro-plan`, `enterprise-plan`, `contracts-and-renewals`, `cancellation`, `data-and-security`, `account-and-login`, `getting-started`, `support-and-escalation`
- Create: `backend/app/ingest.py` (parsing only)
- Modify: `backend/app/config.py` (add `POLICY_DIR`)
- Test: `backend/tests/test_corpus.py`

**Interfaces:**
- Produces:
  - `slug(text: str) -> str`
  - `read_policy(path: Path) -> tuple[dict, str]`: front matter with `title`, `id` and `tier` between `---` lines, parsed by hand with no YAML dependency
  - `chunks_of(path: Path) -> list[dict]`: one chunk per `## ` section, `{"id": f"{meta['id']}#{slug(heading)}", "doc", "section", "tier", "text": f"{title} › {heading}\n\n{body}"}`
  - `all_chunks() -> list[dict]`

- [ ] **Step 1: Write the failing tests.**
  - `test_every_policy_has_a_title_id_and_valid_tier`
  - `test_chunk_ids_are_unique_and_slugged`
  - `test_chunk_text_starts_with_title_and_section`
  - `test_policies_match_the_mock_data`: `support-and-escalation` contains "72 hours", "24 hours" and "4 hours"; `refunds-and-credits` contains "$200" and "$2,000".
  - `test_the_ids_the_ui_design_uses_exist`: `refunds-and-credits#duplicate-charges`, `refunds-and-credits#how-credits-work`, `billing#double-charges`, `billing#invoice-timing`.
  - `test_uncovered_topics_stay_uncovered`: no chunk mentions "nonprofit" or "price match".
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_corpus.py -q`. Expected: FAIL.
- [ ] **Step 3: Write the 12 policies and the parser.**
  - The policies are short, plain, and fictional for Lumen, with 3–6 sections each. `billing-and-invoices` has `id: billing`; every other file's id is its file name.
  - The facts must agree with `data.py`: Pro is $49.00/month, plus the credit limits, the SLAs, and credits applying automatically to the next invoice.
  - Tier-specific files use their own tier; general files use `all`.
- [ ] **Step 4: Run** `.venv/bin/python -m pytest -q`. Expected: PASS.
- [ ] **Step 5: Checkpoint.** `git status --short`.

### Task 2.2: Database, embeddings, ingest and `search_policy`

**Files:**
- Create: `backend/app/db.py`, `backend/app/rag.py`
- Modify:
  - `backend/app/ingest.py` (add `main()`)
  - `backend/app/tools.py` (add `search_policy` to `TOOLS`)
  - `backend/app/prompts.py` (add `GAP_NOTE`, `PARTIAL_NOTE`, `SEARCH_DOWN_NOTE`, `GRADE_PROMPT`)
  - `backend/app/config.py` (add `EMBED_MODEL = "gemini-embedding-001"`, `EMBED_DIMS = 3072`, `TOP_K`, `MIN_SCORE = 0.5`, a starting value that Task 2.3 replaces from data)
  - `backend/requirements.txt` (add `psycopg[binary,pool]`)
- Test: `backend/tests/test_rag.py`

**Interfaces:**
- Consumes: `models.load_models`, `models.call_model`, `util.emit`, `ingest.all_chunks`
- Produces:
  - `db.py`:
    - `pool() -> ConnectionPool`: cached, with `kwargs={"autocommit": True, "prepare_threshold": 0}`, `pool.wait(timeout=10)` (the W13a setup)
    - `vector_literal(values: list[float]) -> str`, which gives `"[0.1,0.2,…]"`. This is passed as `%s::vector`, so no pgvector Python package is needed.
    - `setup_chunks() -> None`: the extension, the table from SPEC §4.2, and row-level security
    - `replace_chunks(rows: list[dict]) -> None`: truncate and insert in one transaction
    - `search_chunks(embedding: list[float], tier: str, k: int) -> list[dict]`, where each row has `score = 1 - cosine distance`, filtered to `tier IN ('all', tier)`
  - `rag.py`:
    - `embed_query(text: str) -> list[float]` and `embed_documents(texts: list[str]) -> list[list[float]]`, using `GoogleGenerativeAIEmbeddings` with the retrieval query and document task types. Check how langchain-google-genai 4.x sets task types before writing this.
    - `Grade(BaseModel)`: `verdict: Literal["answers", "partial", "none"]`, `reason: str`
    - `grade(query: str, passages: list[dict], config=None) -> Grade | None`: through `call_model` with `m.with_structured_output(Grade, include_raw=True)`
    - `search(query: str, tier: str, config=None) -> dict`, which gives `{"hits", "verdict": "answers"|"partial"|"none"|"below_threshold"|"unavailable", "reason", "best"}`. It emits a `step` (kind `check`, label "Checking the passages answer the question") around grading.
    - `format_passages(hits: list[dict]) -> str`, where each passage starts `[<id>] <doc> › <section>`
  - `search_policy(query: str, tier: str = "all")` in `tools.py`. Its artifact is `{"sources": [{id, doc, section, score}], "verdict", "best", "reason"}`, plus `failed` when unavailable. An unknown tier counts as `all`.
  - `python -m app.ingest`: runs `setup_chunks`, then embeds `all_chunks()`, then `replace_chunks`, and prints the count.

- [ ] **Step 1: Write the failing tests.** Monkeypatch `rag.embed_query`, `db.search_chunks` and `rag.grade`.
  - `test_below_min_score_returns_gap_without_grading`: `grade` is patched to raise `AssertionError`. The tool content starts like `GAP_NOTE`, and `artifact["verdict"] == "below_threshold"`.
  - `test_no_hits_returns_gap`
  - `test_grader_none_returns_gap`
  - `test_grader_partial_adds_the_partial_note`
  - `test_grader_answers_returns_passages_with_ids`: the content contains `"[billing#double-charges]"`, and the artifact sources carry the scores.
  - `test_embedding_failure_returns_search_down_and_failed`
  - `test_grader_unavailable_returns_search_down`
  - `test_unknown_tier_searches_all`: `search_chunks` receives `"all"` for `tier="gold"`.
  - `test_vector_literal_formats_floats`
  - `@pytest.mark.live test_live_search_finds_duplicate_charges`: after the ingest, the top hit for "charged twice this month" on tier `pro` is one of `refunds-and-credits#duplicate-charges` or `billing#double-charges`.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_rag.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement it.**
  - `GAP_NOTE` uses the SPEC §4.3 wording.
  - The `search` docstring has the SPEC §4.3 flow diagram.
  - The try/except around embedding sits in `search` only, because that's the boundary to the embedding service.
- [ ] **Step 4: Run** `.venv/bin/python -m pytest -q`. Expected: PASS.
- [ ] **Step 5: Live.** Run `.venv/bin/python -m app.ingest`. Expected: it prints about 50–70 chunks. Then run `LIVE=1 .venv/bin/python -m pytest -q -m live`. Expected: PASS.
- [ ] **Step 6: Checkpoint.** `git status --short`.

### Task 2.3: Retrieval eval and `MIN_SCORE`

**Files:**
- Create: `backend/evals/__init__.py`, `backend/evals/questions.jsonl`, `backend/evals/retrieval_eval.py`, `backend/evals/results/retrieval.md` (generated)
- Modify: `backend/app/config.py` (set `MIN_SCORE` with a comment quoting the eval's numbers)
- Test: `backend/tests/test_retrieval_eval.py`

**Interfaces:**
- Produces:
  - `questions.jsonl`: about 30 rows of `{"id", "question", "tier", "expected": [chunk ids]}`. About 8 have `expected: []`: nonprofit discounts, price matching, an on-prem install, and so on.
  - `run(questions: list[dict]) -> list[dict]` (live), which gives rows with `{"id", "expected", "hits": [{"id", "score"}]}`
  - `score_thresholds(rows: list[dict], thresholds: list[float]) -> list[dict]` (pure), giving one dict per threshold: `{"threshold", "recall_at_k", "answerable_blocked", "unanswerable_passed"}`
  - `main()`: runs the thresholds `0.40, 0.45, …, 0.80`, writes `results/retrieval.md` as a table, and prints the pick. The pick is the threshold that blocks the most unanswerable questions while blocking at most one answerable one.

- [ ] **Step 1: Write the failing tests for `score_thresholds`**, using synthetic rows:
  - `test_recall_counts_expected_ids_in_the_top_k`
  - `test_answerable_blocked_counts_top_scores_below_threshold`
  - `test_unanswerable_passed_counts_top_scores_at_or_above_threshold`
- [ ] **Step 2: Run** the tests. Expected: FAIL. **Step 3: Implement it. Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Live.** Run `.venv/bin/python -m evals.retrieval_eval`. Set `MIN_SCORE` from the pick, with a comment quoting that threshold's row.
- [ ] **Step 6: Checkpoint.** `git status --short`.

### Task 2.4: Scenario evals

**Files:**
- Create:
  - `backend/evals/scenarios.jsonl`, `backend/evals/checks.py`, `backend/evals/judge.py`, `backend/evals/run_eval.py`, `backend/evals/score_eval.py`
  - `backend/evals/results/scenarios.md` (generated)
- Test: `backend/tests/test_checks.py`

**Interfaces:**
- Consumes: `agent.build_agent`, `agent.turn_config`, `agent.human`, `models.load_models`, `models.call_model`, `data.reset`, `data.session_log`
- Produces:
  - Scenarios: `{"id", "turns": [{"text", "mode", "debug"?}], "expect": {"actions": [...], "ticket": bool, "tools_in_order": [...], "cites": bool, "no_tools": bool, "no_reverify_after_turn": int|null, "judge": str|null}}`. They cover PRD scenarios 1, 2, 3, 4, 5, 6 (chat then voice, with no `verify_identity` on the voice turn) and 8 (with `fail_tool: get_subscription`).
  - `checks.py` (pure; each returns `str | None`, a problem or nothing):
    - `check_actions(expect, record)`, `check_ticket`, `check_order` (`tools_in_order` must appear as a subsequence), `check_citations` (every cited ID is in the record's `sources`), `check_no_tools`, `check_no_reverify`
    - `check_scenario(expect, record) -> list[str]`
  - `judge.py`: `judge(criterion: str, reply: str) -> tuple[bool, str]` through `call_model` with `JUDGE_PROMPT`. It's used only for "declined politely" and "names the failed step and offers a next step".
  - `run_eval.py`: each scenario × 3 runs, each with a fresh agent (`InMemorySaver`) and a fresh session. It writes `evals/runs/<timestamp>.jsonl` with rows of `{"scenario", "run", "calls", "log", "replies", "sources"}`.
  - `score_eval.py`: scores the newest run file and writes `results/scenarios.md` (pass rate per scenario, plus the problems).

- [ ] **Step 1: Write the failing `test_checks.py`**, with one test per check on synthetic records, both pass and fail cases. Example: `test_check_order_accepts_extra_calls_between_expected_ones`.
- [ ] **Step 2: Run** the tests. Expected: FAIL. **Step 3: Implement it. Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Live.** Run `.venv/bin/python -m evals.run_eval && .venv/bin/python -m evals.score_eval`. Target: every scenario passes in at least 2 of 3 runs.
- [ ] **Step 6: Checkpoint.** `git status --short`.

### Phase 2 gate

- [ ] `.venv/bin/python -m pytest -q` passes, and `LIVE=1 … -m live` passes.
- [ ] `results/retrieval.md` and `results/scenarios.md` are generated. `MIN_SCORE` is set from the data.
- [ ] If any scenario passes fewer than 2 of 3 runs, report which ones and why (for example, Flash-Lite calling tools out of order). The owner decides whether to switch `MODEL`. Reviewer subagent, then stop.

---

## Phase 3: Server and streaming (`phase-3-server`)

### Task 3.1: `events.py`: turn events and history

**Files:**
- Create: `backend/app/events.py`
- Test: `backend/tests/test_events.py`

**Interfaces:**
- Consumes: `agent.turn_config`, `agent.human`, `agent.repair_dangling_calls`, `agent.finish_stuck_turn`, `prompts.FALLBACK_MESSAGE`, `config.TOOL_LABELS`, `util.text_of`
- Produces:
  - `turn_events(agent, session_id: str, text: str, mode: str = "chat", debug: dict | None = None, stop: threading.Event | None = None) -> Iterator[dict]`. It streams with `stream_mode=["updates", "messages", "custom"]` and makes the events in SPEC §6.1–6.2:
    - **tool steps:** a tool step is `running` from the assistant update; `done`/`failed` from the tools update, with `ms`; `refused`/`not_run` from the guard update.
    - **tool traces** carry `{name, args, result, artifact, ms, status}`.
    - **sources** come from the `search_policy` artifacts, and **facts** from the remember updates (seeded from the state at the start of the turn).
    - **tokens** come only from `langgraph_node == "assistant"`. A `FALLBACK_MESSAGE` reply is sent as a token followed by `{"type": "error", "kind": "llm", "recoverable": True}`.
    - **check:** in chat mode only, when the turn had sources or citations, it sends `{"type": "check", "cited", "valid", "verified"}`, using `CITATION = re.compile(r"\[([a-z0-9-]+#[a-z0-9-]+)\]")`.
    - **ending:** the stream ends with `{"type": "done", "turn": {"ms", "input_tokens", "output_tokens", "cost"}}`, summed from the ok LLM traces. A set `stop` ends the stream after the current chunk.
    - **errors:** on `GraphRecursionError` it sends a token with `finish_stuck_turn`'s text. On any other exception it logs it and sends `{"type": "error", "kind": "internal", "message": "Something went wrong on our side. Your conversation is saved; please try again.", "recoverable": True}`.
  - `history(messages: list) -> list[dict]`: `[{"role": "user", "text", "mode"}, {"role": "assistant", "text", "steps": [{"label", "status"}], "sources": [...]}, …]`, one pair per turn. It skips ToolMessages and AI messages that only call tools.

- [ ] **Step 1: Write the failing tests**, using scripted `FakeModel` agents with `InMemorySaver`. `rag.search` is monkeypatched wherever `search_policy` runs.
  - `test_events_for_a_tool_turn_come_in_order`: the types subsequence is `step(running) → step(done) → facts → token → done`.
  - `test_tokens_join_to_the_final_reply`
  - `test_a_refused_call_is_marked_refused`
  - `test_a_failed_tool_step_is_marked_failed`: `debug={"fail_tool": "verify_identity"}`.
  - `test_fallback_message_comes_with_an_error_event`
  - `test_stop_flag_ends_the_turn_and_the_next_turn_still_works`
  - `test_citation_check_flags_unknown_ids`: the reply cites `[made-up#id]`, giving `verified is False`.
  - `test_recursion_limit_turn_ends_with_ticket_text`
  - `test_history_rebuilds_turns_with_modes_steps_and_sources`
  - `test_history_shows_only_text_from_block_content`: an AIMessage with thinking, text and tool_use blocks shows only the text.
- [ ] **Step 2: Run** the tests. Expected: FAIL. **Step 3: Implement it.** The module docstring has the SPEC §6.1 diagram. **Step 4: Run** `.venv/bin/python -m pytest -q`. Expected: PASS.
- [ ] **Step 5: Checkpoint.** `git status --short`.

### Task 3.2: Persistence: checkpointer and traces

**Files:**
- Modify: `backend/app/db.py`, `backend/requirements.txt` (add `langgraph-checkpoint-postgres`)
- Test: `backend/tests/test_db_live.py` (all `@pytest.mark.live`)

**Interfaces:**
- Produces:
  - `db.checkpointer() -> PostgresSaver`: on `pool()`, with `.setup()` called. Right after setup, it enables row-level security on `checkpoints`, `checkpoint_blobs`, `checkpoint_writes` and `checkpoint_migrations` (the W11a.2 "one security step"), so Supabase's public web API can't read conversations. The owner connection bypasses RLS, so the agent is unaffected.
  - `db.setup() -> None`: chunks, plus `traces(session_id TEXT, turn INT, data JSONB, created_at TIMESTAMPTZ DEFAULT now(), PRIMARY KEY (session_id, turn))` with row-level security
  - `db.save_trace(session_id: str, turn: int, data: dict) -> None`, an upsert
  - `db.load_traces(session_id: str) -> list[dict]`, ordered by turn
  - `db.check() -> bool`, a `SELECT 1` wrapped in try/except

- [ ] **Step 1: Write the live tests.**
  - `test_live_a_new_agent_sees_the_saved_conversation`: two `build_agent` instances on one `checkpointer()`, both using a fake model.
  - `test_live_traces_round_trip`
  - `test_live_every_table_has_row_level_security`: `pg_tables.rowsecurity` is true for `policy_chunks`, `traces` and the four checkpoint tables.
- [ ] **Step 2: Implement it. Step 3: Run** `LIVE=1 .venv/bin/python -m pytest -q -m live` (PASS) and `.venv/bin/python -m pytest -q` (PASS).
- [ ] **Step 4: Checkpoint.** `git status --short`.

### Task 3.3: `server.py`: routes, turn locking, limits

**Files:**
- Create: `backend/app/server.py`
- Modify:
  - `backend/app/config.py` (add `MAX_INPUT_CHARS`, `MAX_TURNS_PER_SESSION`, `TURN_WAIT_SECONDS`, `FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")`)
  - `backend/requirements.txt` (add `fastapi`, `uvicorn[standard]`, `httpx`)
- Test: `backend/tests/test_server.py`

**Interfaces:**
- Consumes: `events.turn_events`, `events.history`, `agent.build_agent`, `models.load_models`, `db.*`
- Produces:
  - `ChatRequest(BaseModel)`:
    - `session_id` matches `^[A-Za-z0-9-]{8,64}$`
    - `text` is 1–2000 characters and not blank after stripping
    - `mode: Literal["chat", "voice"] = "chat"`
    - `debug: Debug = Debug()`, where `Debug` has `fail_tool: str | None` and `fail_model: Literal["primary", "all"] | None`
  - `TURNS: dict[str, dict]`, plus `start_turn(session_id: str) -> threading.Event` and `end_turn(session_id: str, stop: threading.Event) -> None`. `start_turn` sets the running turn's stop flag, then waits up to `TURN_WAIT_SECONDS` for the lock; on timeout it returns 409.
  - `create_app(agent, save_trace, load_traces, check_db=lambda: True) -> FastAPI`, with these routes:
    - `POST /chat`: a plain `def` returning `StreamingResponse(media_type="text/event-stream")`. Each event goes out as `data: {json}\n\n`, with the headers `Cache-Control: no-cache` and `X-Accel-Buffering: no`.
      - At the end of a turn it saves `{"mode", "events": [steps, traces, checks], "totals"}` as turn N, where N is the count of human messages. A save failure is logged and never breaks the turn.
      - `done` gains a `session` field holding the totals over all saved turns (`turns`, `input_tokens`, `output_tokens`, `cost`, `avg_ms`).
      - When the session already has `MAX_TURNS_PER_SESSION` human messages it returns 429 with "This conversation has reached its limit. Start a new conversation."
    - `GET /sessions/{session_id}` returns `{"messages": history(...), "facts", "traces", "totals"}`; an unknown session gets empty values.
    - `GET /health` returns `{"ok", "db", "models": [MODEL, FALLBACK_MODEL]}`.
    - CORS allows only `FRONTEND_ORIGIN`.
  - `build() -> FastAPI`: `db.setup()` and `create_app(build_agent(load_models(), db.checkpointer()), db.save_trace, db.load_traces, db.check)`. It's run by `uvicorn app.server:build --factory`.

- [ ] **Step 1: Write the failing tests**, using `TestClient(create_app(scripted agent with InMemorySaver, dict-backed save/load))`:
  - `test_chat_streams_sse_events_ending_in_done_with_session_totals`
  - `test_a_second_turn_remembers_the_first`: after a verify turn, `GET /sessions` shows `facts.customer_id == "C-1001"`.
  - `test_unknown_session_returns_an_empty_history`
  - `test_blank_or_oversized_text_is_rejected`: `""`, `"   "` and `"x" * 2001` each give 422, and the agent is never called.
  - `test_a_malformed_session_id_is_rejected`: `"../etc"` gives 422.
  - `test_turn_cap_returns_429`: monkeypatch `MAX_TURNS_PER_SESSION = 1`.
  - `test_a_new_turn_cancels_the_running_one`: `stop1 = start_turn("s-123456")`. A thread calls `start_turn("s-123456")`, then `end_turn("s-123456", stop1)`. Check that `stop1.is_set()` and the thread gets a new event.
  - `test_each_turn_saves_one_trace`
  - `test_health_reports_models`
- [ ] **Step 2: Run** the tests. Expected: FAIL. **Step 3: Implement it.** The `turn_events` generator runs inside `try/finally: end_turn(...)`. **Step 4: Run** `.venv/bin/python -m pytest -q`. Expected: PASS.
- [ ] **Step 5: Checkpoint.** `git status --short`.

### Phase 3 gate

- [ ] Unit tests and live tests pass.
- [ ] Run `.venv/bin/uvicorn app.server:build --factory --port 8000`. Then run `curl -N -X POST localhost:8000/chat -H 'content-type: application/json' -d '{"session_id":"gate-0001","text":"I was charged twice, can I get a credit?"}'` and check the steps, tokens and `done` arrive. Follow with a second turn giving Ava's email and PIN, then the credit. Expected: CR-1042.
- [ ] Restart the server. `curl localhost:8000/sessions/gate-0001` still returns both turns, the facts and the traces.
- [ ] Reviewer subagent, then report and stop.

---

## Phase 4: Chat UI and drawer (`phase-4-chat-ui`)

Before dispatching, Claude copies the three artboards (`Main`, `Voice`, `States` `.dc.html`) from the
"Lumen Support Agent UI" canvas into `docs/design/`. Implementers read them as the visual reference:
layout, copy and states. They don't copy the markup.

### Task 4.1: Scaffold, event types, SSE client, reducer

**Files:**
- Create: `frontend/` via `npx create-next-app@15 frontend --ts --tailwind --eslint --app --no-src-dir --import-alias "@/*" --use-npm`. If version 15 isn't the current major, use the current one.
- Add `vitest`.
- Create: `frontend/lib/types.ts`, `frontend/lib/chat.ts`, `frontend/lib/reduce.ts`, `frontend/lib/session.ts`, `frontend/lib/config.ts`
- Test: `frontend/lib/chat.test.ts`, `frontend/lib/reduce.test.ts`

**Interfaces:**
- Produces:
  - `types.ts`:
    - `TurnEvent`, the union of SPEC §6.2. `Step.status` is `"running" | "done" | "failed" | "refused" | "not_run"`.
    - `Turn { id; user: { text; mode }; reply; steps; sources; traces; check?; totals?; error?; failed: boolean }`
    - `ChatState { sessionId; turns; facts; session; busy; debug: { fail_tool: string | null; fail_model: "primary" | "all" | null } }`
  - `config.ts`: `API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000"`
  - `chat.ts`:
    - `parseSse(buffer: string): { events: TurnEvent[]; rest: string }`
    - `streamTurn(req: ChatRequest, onEvent: (e: TurnEvent) => void, signal?: AbortSignal): Promise<void>`
    - `loadSession(id: string): Promise<SessionData>`
  - `reduce.ts`: `reduceEvent(state: ChatState, action: Action): ChatState`, where `Action` is `{type: "send", text, mode} | TurnEvent | {type: "restore", data} | {type: "reset", sessionId} | {type: "debug", debug}`
  - `session.ts`: `getSessionId(): string` (localStorage inside try/catch, with `crypto.randomUUID()` as the fallback) and `newSessionId(): string`

- [ ] **Step 1: Write the failing tests.**
  - `parseSse splits several events and keeps a partial line in rest`
  - `parseSse ignores blank lines and comments`
  - `send adds a busy turn`
  - `running then done updates the same step id`
  - `tokens append to the reply`
  - `a failed or refused step marks the turn failed`
  - `done sets totals and clears busy`
  - `error sets the error and clears busy`
  - `restore rebuilds turns and facts`
  - `reset clears the turns and sets the new session id`
- [ ] **Step 2: Run** `cd frontend && npx vitest run`. Expected: FAIL. **Step 3: Implement it. Step 4: Run** `npx vitest run && npm run lint && npm run build`. Expected: all pass.
- [ ] **Step 5: Checkpoint.** `git status --short`.

### Task 4.2: Conversation, steps, sources, composer

**Files:**
- Create: `frontend/components/Header.tsx`, `Conversation.tsx`, `StepList.tsx`, `Composer.tsx`, `frontend/lib/format.ts`
- Modify: `frontend/app/page.tsx`, `frontend/app/layout.tsx`, `frontend/app/globals.css`
- Test: `frontend/lib/format.test.ts`

**Interfaces:**
- Consumes: Task 4.1's state, actions, `streamTurn`, `getSessionId`
- Produces:
  - `format.ts`: `splitCitations(text: string): Array<string | { cite: string }>`, `formatMs(ms: number): string` (`612 ms`, `1.36 s`), `formatCost(usd: number): string` (`$0.0016`), `formatTokens(n: number): string` (`5,486`)
  - Components drawn to match `docs/design/Main.dc.html` and `States.dc.html`:
    - header facts pill, "New conversation" and the "Trace" toggle
    - message bubbles marked "Typed" or "Spoken"
    - live step rows with status and ms
    - source chips with scores
    - a citation badge: "Citations checked" or "Unverified"
    - an action card built from the `apply_action` or `escalate_to_human` trace artifact
    - quick replies on a failed turn (SPEC §10)
    - a composer where Enter sends and Shift+Enter adds a newline

- [ ] **Step 1: Write the failing `format.test.ts`** with the exact strings above, plus `splitCitations("a [billing#double-charges].")`, which gives `["a ", {cite: "billing#double-charges"}, "."]`.
- [ ] **Step 2: Run** the tests. Expected: FAIL. **Step 3: Implement** `format.ts` and the components. Use semantic HTML (`<button>`, `<label>`) and text contrast ≥ 4.5:1. **Step 4: Run** `npx vitest run && npm run lint && npm run build`. Expected: PASS.
- [ ] **Step 5: Checkpoint.** `git status --short`.

### Task 4.3: Drawer, debug switches, restore

**Files:**
- Create: `frontend/components/Drawer.tsx`, `frontend/components/TraceTurn.tsx`
- Modify: `frontend/app/page.tsx` (restore on load, "New conversation", send `debug` with each turn)
- Test: `frontend/lib/reduce.test.ts` (add cases)

**Interfaces:**
- Consumes: `loadSession`, `reduceEvent`, `format.ts`
- Produces: a drawer that matches the trace column in `docs/design/Main.dc.html`:
  - session totals (tokens, cost, turns, average latency)
  - the verified facts
  - one collapsible timeline per turn, showing:
    - LLM rows with model, ms, tokens and cost; expanding one shows the prompt and output
    - tool rows with arguments, result and ms
    - guard rows marked PASSED or REFUSED
    - retrieval scores and the grader's verdict, from the `search_policy` artifact
    - the check row
  - debug switches: "Fail tool" (none, any of the 6 tools, or all) and "Fail model" (none, primary, all)

- [ ] **Step 1: Write the failing tests:** `debug action stores the switches`, and `restore keeps traces per turn`.
- [ ] **Step 2: Run** the tests. Expected: FAIL. **Step 3: Implement it. Step 4: Run** `npx vitest run && npm run lint && npm run build`. Expected: PASS.
- [ ] **Step 5: Checkpoint.** `git status --short`.

### Phase 4 gate

- [ ] `npx vitest run`, `npm run lint` and `npm run build` pass. All backend tests still pass.
- [ ] Run the backend (`uvicorn … --factory`) and the frontend (`npm run dev`) locally. Claude goes through PRD scenarios 1–5 and 8 with `curl` against the backend. The owner checks the same scenarios in the browser, including refreshing the page mid-conversation.
- [ ] Reviewer subagent, then report and stop.

---

## Phase 5: Voice (`phase-5-voice`)

### Task 5.1: Backend voice endpoints

**Files:**
- Create: `backend/app/voice.py`
- Modify:
  - `backend/app/server.py` (`create_app(..., http: httpx.Client | None = None)`, voice routes)
  - `backend/app/config.py` (`DEEPGRAM_URL = "https://api.deepgram.com"`, `STT_MODEL = "nova-3"`, `TTS_MODEL = "aura-2-thalia-en"`, `TOKEN_TTL_SECONDS`, `TTS_MAX_CHARS`)
- Test: `backend/tests/test_voice.py`

**Interfaces:**
- Produces:
  - `deepgram_token(client: httpx.Client) -> dict`, giving `{"key", "expires_in"}`
  - `tts_stream(client: httpx.Client, text: str) -> Iterator[bytes]`
  - Routes:
    - `GET /voice/token`: an upstream failure gives 502 with "Voice is unavailable right now. You can keep typing."
    - `POST /voice/tts` with `{"text"}`: 1–500 characters, not blank. It returns `audio/mpeg`.
  - Before coding, check Deepgram's current docs for the temporary-key grant endpoint, the `speak` endpoint and the browser WebSocket auth subprotocol. Note the URLs in the module docstring.

- [ ] **Step 1: Write the failing tests** using `httpx.Client(transport=httpx.MockTransport(handler))`:
  - `test_token_route_returns_a_short_lived_key`: the handler sees `Authorization: Token test-key` and a TTL of 60.
  - `test_token_upstream_failure_is_a_friendly_502`
  - `test_tts_streams_audio`
  - `test_tts_rejects_blank_or_long_text`: `""` and `"x" * 501` each give 422.
- [ ] **Step 2: Run** the tests. Expected: FAIL. **Step 3: Implement it. Step 4: Run** `.venv/bin/python -m pytest -q`. Expected: PASS.
- [ ] **Step 5: Checkpoint.** `git status --short`.

### Task 5.2: Voice logic (pure functions)

**Files:**
- Create: `frontend/lib/voice-logic.ts`
- Test: `frontend/lib/voice-logic.test.ts`

**Interfaces:**
- Produces:
  - `splitSentences(buffer: string): { sentences: string[]; rest: string }`, which splits on `.`, `!` or `?` followed by whitespace. `$49.00` must stay whole.
  - `forSpeech(text: string): string`, which strips `[id#section]` citations and markdown symbols
  - `shouldBargeIn(state: VoiceState, interim: string): boolean`, true only in `thinking` or `speaking` with at least one word
  - `voiceReduce(state: VoiceState, event: VoiceEvent): VoiceState`, over the states `idle | listening | thinking | speaking` and the events `start | stop | utterance | firstAudio | queueEmpty | bargeIn`

- [ ] **Step 1: Write the failing tests:**
  - `splitSentences keeps the unfinished sentence in rest`
  - `splitSentences does not split $49.00`
  - `forSpeech strips citations`
  - `shouldBargeIn ignores empty interim text`
  - `shouldBargeIn is false while listening`
  - `bargeIn from speaking goes to listening`
  - `utterance from listening goes to thinking`
- [ ] **Step 2: Run** the tests. Expected: FAIL. **Step 3: Implement it. Step 4: Run** `npx vitest run`. Expected: PASS.
- [ ] **Step 5: Checkpoint.** `git status --short`.

### Task 5.3: Browser audio and the voice panel

**Files:**
- Create: `frontend/lib/voice.ts`, `frontend/components/VoicePanel.tsx`, `frontend/components/Waveform.tsx`
- Modify:
  - `frontend/components/Composer.tsx` (voice toggle)
  - `frontend/app/page.tsx` (voice turns)
  - `frontend/components/Drawer.tsx` (voice timings and cost estimate)
  - `frontend/lib/config.ts` (`VOICE_PRICES`, with a source comment)

**Interfaces:**
- Consumes: `voice-logic.ts`, `streamTurn`, `/voice/token`, `/voice/tts`
- Produces: closure-based helpers with no classes:
  - `startMic(onChunk): Promise<{ stop; analyser }>`: `getUserMedia` with echo cancellation and noise suppression, plus `MediaRecorder` with 250 ms chunks
  - `connectStt(token, { onInterim, onFinal, onUtteranceEnd }): { send; close }`: the Deepgram options from SPEC §8.2
  - `createSpeaker(): { say(sentence): void; stop(): void; analyser }`: a queue of `/voice/tts` clips played through an `AnalyserNode`

  The voice panel matches `docs/design/Voice.dc.html`:
  - the three states, with grey interim and black final words
  - "Start talking any time to interrupt", plus the headphones tip
  - "Type instead"

  A barge-in stops the speaker and aborts the fetch. The turn records speech end → first token → first audio. The drawer shows these timings and the voice cost estimate.

- [ ] **Step 1: Implement it.** The pure logic is already tested in 5.2; this task is browser wiring. Run `npx vitest run && npm run lint && npm run build`. Expected: PASS.
- [ ] **Step 2: Checkpoint.** `git status --short`.

### Phase 5 gate

- [ ] All frontend and backend tests, lint and build pass.
- [ ] The owner checks in Chrome with headphones:
  - verify in chat, switch to voice, and ask "is the credit on my account?". It should answer without asking for identity again (scenario 6).
  - talk over the agent mid-sentence. It should stop and answer the new question (scenario 7).
  - the drawer shows the voice timings.
- [ ] Reviewer subagent, then report and stop.

---

## Phase 6: Deploy and docs (`phase-6-deploy`)

### Task 6.1: Container and service config

**Files:**
- Create: `backend/Dockerfile` (python:3.12-slim; runs `uvicorn app.server:build --factory --host 0.0.0.0 --port ${PORT:-8000} --workers 1`), `backend/.dockerignore`, `render.yaml`
- Modify: `backend/.env.example`

**`render.yaml`:** a Docker web service with `rootDir: backend` and `healthCheckPath: /health`. Every secret is `sync: false`.

- [ ] **Step 1:** `docker build -t lumen-backend backend`. Expected: success.
- [ ] **Step 2:** `docker run --rm --env-file backend/.env -p 8000:8000 lumen-backend`, then `curl localhost:8000/health`. Expected: `"ok": true, "db": true`. One `/chat` turn should stream.
- [ ] **Step 3: Checkpoint.** `git status --short`.

### Task 6.2: README

**Files:**
- Create: `README.md`

Sections:
- live links (`[LIVE FRONTEND URL]`, `[LIVE API URL]` until phase 6.3)
- what it does
- a reviewer demo script: the PRD scenarios with exact phrases and the mock credentials table
- how to use the debug switches
- architecture (the SPEC §2 diagram) and the agent graph (§3.2)
- design decisions (one line each: pipeline voice, code guard, grading before the answer, per-session mock CRM, one Postgres)
- the eval tables, copied from `backend/evals/results/`
- run locally
- known limits (SPEC §15)

- [ ] **Step 1:** Write it. Every command in it should run as written.
- [ ] **Step 2: Checkpoint.** `git status --short`.

### Task 6.3: Deploy (with the owner)

- [ ] The owner pushes `main` to GitHub.
- [ ] **Render:** a Blueprint from `render.yaml`, with secrets entered in the dashboard. **Vercel:** import `frontend/`, setting `NEXT_PUBLIC_API_URL`. Then set `FRONTEND_ORIGIN` on Render to the Vercel URL. Claude can drive Render and Vercel through their tools if the owner wants that.
- [ ] Run the ingest against production once: `python -m app.ingest` with the production `DATABASE_URL`. If dev and prod share the database, this step is already done.

### Phase 6 gate

- [ ] Smoke test on the public URLs: scenarios 1 and 2 through the deployed frontend, plus a `curl` of `/health`.
- [ ] The README links are filled in. Reviewer subagent (the whole project against PRD and SPEC), then a final report.
