# Lumen Support Agent: instructions for coding sessions

A take-home project: a customer support agent with chat and voice, an observability drawer, RAG over
policies, and guarded tool calls. Read these before writing code:

- `PRD.md`: what and why
- `SPEC.md`: how (the source of truth for names, values and behavior)
- `PLAN.md`: the phases and tasks, and which one is in progress

## Git rules (the owner reviews and commits everything)

- **Never run `git commit`, `git push`, `git merge`, `git rebase`, `git reset` or `git stash`.**
  Never stage files with `git add`. Leave every change uncommitted in the working tree.
- Each phase is built on its own local branch (`phase-N-name`), created from `main` after the owner
  has merged the previous phase.
- Never commit or print secrets. `.env` is gitignored; `.env.example` lists the variable names only.

## Commands

```bash
# backend
cd backend && uv venv --python 3.12 && uv pip install -r requirements.txt -r requirements-dev.txt
cd backend && .venv/bin/ruff check app tests evals          # lint (CI runs this and the tests)
cd backend && .venv/bin/python -m pytest -q                 # unit tests: no network, no keys
cd backend && LIVE=1 .venv/bin/python -m pytest -q -m live  # live tests: need backend/.env
cd backend && .venv/bin/python -m app.agent                 # terminal chat with the agent
cd backend && .venv/bin/python -m app.ingest                # re-index policies/policy_document.md
cd backend && .venv/bin/python -m app.diagram               # agent graph as Mermaid (paste into README)
# dependencies: edit requirements.in, then lock it:
cd backend && uv pip compile requirements.in -o requirements.txt --python-version 3.12 --no-annotate

# frontend
cd frontend && npm install && npm test && npm run build
```

## Code style (the agentic-ai-course style)

The aim: code an interviewer can read top to bottom, and the author can explain line by line.

**Shape**
- Functions over classes. Classes only where a framework needs one: Pydantic models, `TypedDict` /
  `MessagesState` state, a FastAPI request body.
- Short, flat functions with early returns. No nesting deeper than two levels if it can be avoided.
- Name things in plain English: `build_agent`, `after_guard`, `turn_events`, `account_problem`.
  Routers are `after_<node>`. Factories are `build_<thing>`.
- Dependencies point one way: `server → events → agent → guardrails, tools → rag, data`. Tests and
  evals import `app/`; `app/` never imports them.
- No `async def` in our backend code. FastAPI runs plain `def` endpoints and generators in threads.

**Constants and prompts**
- Constants are CAPS. Tunable ones (model names, limits, thresholds, labels, prices) live in
  `config.py`, each with a comment saying why it has that value. Mock data and the plan rules that
  go with it (`CUSTOMERS`, `ACTION_RULES`, `CREDIT_LIMITS`) live in `data.py`.
- Prompts and notes the model reads are CAPS `XXX_PROMPT` / `XXX_NOTE` templates in `prompts.py`,
  filled with `.format()`. Never repeat a rule in two prompts.

**Docstrings and comments (keep them minimal)**
- Every module opens with a short docstring saying why it exists; a few-line diagram only where a
  flow needs one.
- Every function has a one-line docstring saying what it returns, e.g.
  `"""Why this account call can't run yet, or None when every check it needs has passed."""`
- Comments are rare and one line: only a why the code can't say. Never what. No TODOs, no
  commented-out code.

**Behavior**
- Tools return guidance strings the model can act on, and never raise. Failures come back as text
  plus `artifact["failed"] = True`.
- Code does the bookkeeping (which facts are verified, what's allowed, retries, costs). The model
  makes the judgements (what to say, which tool next).
- Error handling only at boundaries: `call_model`, the tools, `turn_events`, the routes. No
  try/except deep inside helpers.
- Plain dicts and lists for data. JSONL for eval data and results. Running evals is separate from
  scoring them.

**For reviewers**
- Type hints on every public function.
- Tests sit next to the behavior they pin: one test file per module, table-driven where it helps.
  Test names say what should happen: `test_guard_refuses_an_expired_contract`.
- Keep spacing consistent (`x = y`, never `x =y`). No unused imports or dead code.

**Frontend (TypeScript)**
- The same rules: small function components, plain `fetch`, one `useReducer`, no state library.
  Pure logic (`reduceEvent`, `splitSentences`, `shouldBargeIn`) lives in `lib/` with Vitest tests.
