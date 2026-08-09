# Building a Production-Grade Coding Agent CLI
**A phased plan — CLI tool, Python, hybrid API + self-hosted models**

---

## 1. Define "Level 4 / Production-Ready" concretely

Before architecture, pin down what "done" means, or scope will creep forever.

A useful maturity ladder for coding agents:

| Level | Capability |
|---|---|
| 1 | Autocomplete / single-file suggestion |
| 2 | Chat that can read/write one file at a time, human applies changes |
| 3 | Agent that edits multiple files, runs commands, but needs approval every step |
| 4 | Agent that plans a multi-step task, edits across a repo, runs tests, self-corrects on failure, asks for approval only at meaningful checkpoints, and does this reliably enough to trust on real work |
| 5 | Fully autonomous, long-horizon, multi-agent, works unsupervised across sessions |

**Target Level 4.** That means your MVP must include, non-negotiably:
- Multi-file editing with a real plan → execute → verify loop
- Sandboxed command execution (tests, builds, linters)
- Self-correction when a step fails (not just "here's an error, bye")
- Diff review / approval gate before writing to disk (or auto-apply with rollback)
- Cost and latency that make it usable daily, not a demo

Everything below is designed around that bar.

---

## 2. High-Level Architecture

```
┌─────────────────────────────────────────────────────────┐
│                        CLI Shell                          │
│              (Typer/Click — commands, REPL, TUI)          │
└───────────────────────┬─────────────────────────────────┘
                         │
┌───────────────────────▼─────────────────────────────────┐
│                    Orchestrator                           │
│   (agent loop, planning, state machine, checkpoints)      │
└───┬──────────┬──────────┬──────────┬──────────┬─────────┘
    │          │          │          │          │
┌───▼───┐ ┌────▼────┐ ┌───▼────┐ ┌───▼────┐ ┌───▼────────┐
│ Model  │ │ Context  │ │ Tool   │ │Sandbox │ │ Telemetry  │
│ Router │ │ / Memory │ │ Layer  │ │Executor│ │ & Eval     │
└────────┘ └──────────┘ └────────┘ └────────┘ └────────────┘
```

**Six components, each independently buildable and testable:**

1. **CLI Shell** — entry point, session management, streaming output, approval prompts
2. **Orchestrator** — the actual agent loop (plan → act → observe → verify → repeat)
3. **Model Router** — decides which model handles which step (this is your cost/latency lever)
4. **Context/Memory** — repo indexing, retrieval, conversation state, compaction
5. **Tool Layer** — file I/O, shell exec, git, search, test runners, linters
6. **Sandbox Executor** — isolates command execution from the host
7. **Telemetry & Eval** — tracing, cost tracking, regression suite (treat as first-class, not an afterthought)

Build these as separate Python packages/modules from day one — you'll swap the model router and sandbox implementations multiple times, and if they're tangled into the orchestrator that becomes painful.

---

## 3. The Agent Loop (Orchestrator) — the actual hard part

Don't build a single giant "agent" prompt. Use an explicit state machine with distinct phases, each of which can use a **different model tier**:

```
INTAKE → PLAN → (per step: ACT → OBSERVE → VERIFY) → SUMMARIZE
              ↑___________________retry/replan____________|
```

- **INTAKE**: parse the user's request, gather minimal relevant context (don't dump the whole repo)
- **PLAN**: produce an explicit, numbered step list (this should be a *visible artifact* the user can see/edit — critical for trust and for debugging failures)
- **ACT**: execute one step — this is where tool calls happen (edit file, run command, search)
- **OBSERVE**: capture tool output (diffs, test results, stderr)
- **VERIFY**: did this step actually succeed? (run tests/lint/typecheck — don't just trust the model's own claim that it worked)
- **REPLAN**: on failure, decide: retry same step, revise plan, or escalate to a stronger model
- **SUMMARIZE**: final diff review + human-readable summary of what changed and why

Key design decisions to make early:
- **Explicit plan artifact** (not implicit in model's head) — lets you show the user, let them edit it, and lets you route different steps to different models
- **Verification is code, not the LLM grading itself.** Test pass/fail, lint exit codes, type-checker output — deterministic signals wherever possible
- **Bounded retries** with a hard step/token/cost budget per task, so a bad loop can't burn $50 silently
- **Checkpointing** — persist state after every step so a crashed/interrupted session can resume, and so you can build "undo"

---

## 4. Model Router — your main cost/latency lever

This is the single highest-leverage design decision for your stated goals (cost + latency). Don't use one model for everything.

**Tiered routing by task type:**

| Task | Model tier | Why |
|---|---|---|
| Intent classification, trivial edits, simple lint-fix loops | Small self-hosted model (Qwen2.5-Coder-7B/14B, or similar) | Near-zero marginal cost, low latency, "good enough" for mechanical tasks |
| Retrieval reranking, commit message generation, summarization | Small/cheap API model (Haiku-class) | Cheap, fast, no need for frontier reasoning |
| Multi-file planning, complex refactors, ambiguous requirements | Frontier API model (Sonnet/Opus-class) | Needs real reasoning; this is the expensive path — use it sparingly and only when needed |
| Final verification / "did this actually solve the task" | Mid-tier model, deterministic tools first | Prefer tests/linters over LLM judgment when possible |

**Concrete cost/latency tactics:**
- **Cascading**: try cheap model first; escalate to expensive model only if the cheap model's confidence/output fails a sanity check (this alone can cut cost 40–70% on typical workloads)
- **Prompt caching**: system prompt, tool schemas, and repo context that don't change turn-to-turn should be cached (Anthropic and OpenAI both support this) — huge latency and cost win on multi-turn sessions
- **Context pruning/compaction**: summarize old turns instead of replaying full history; don't re-send full file contents you already sent unless they changed
- **Parallel tool calls** where steps are independent (e.g., reading multiple files) instead of serial round-trips
- **Streaming** everywhere for perceived latency, even when total time is unchanged
- **Batch non-urgent work**: e.g., background indexing, embedding generation — use batch APIs (50% cheaper) since these aren't latency-sensitive
- **Local model for the "boring 80%"**: simple mechanical edits, formatting fixes, boilerplate — route these to your self-hosted model entirely, reserve API spend for genuinely hard steps

**Self-hosted piece (Python stack):**
- Serve via **vLLM** (best throughput/latency for concurrent requests) or **Ollama** (simpler, fine for solo/low-concurrency use during development)
- Good candidate models: Qwen2.5-Coder (7B–32B), DeepSeek-Coder-V2-Lite — strong code performance per parameter, quantizable
- Use **LiteLLM** as a unified gateway so your orchestrator code doesn't care whether a call goes to Anthropic, OpenAI, or your local vLLM server — same interface, just swap the router's model string. This also gives you built-in fallback/retry logic for free.

---

## 5. Context & Repo Understanding

Naively stuffing files into context kills both cost and quality (lost-in-the-middle effects). You need real retrieval:

- **Repo indexing**: AST-aware chunking (function/class-level, not arbitrary line splits) using `tree-sitter` — language-agnostic and fast
- **Embedding index**: local vector store (LanceDB or Chroma — both embed-in-process, no extra infra) for semantic search over the codebase
- **Symbol-aware retrieval**: combine embedding search with actual code intelligence — grep/ripgrep for exact symbol references, `tree-sitter` for "find all callers of this function" — don't rely on embeddings alone, they miss exact-match cases badly
- **Git-awareness**: diff-based context (what changed recently, what's staged) is often more relevant than semantic similarity
- **Incremental indexing**: re-index only changed files on each run, not the whole repo — watch mtimes/hashes

---

## 6. Tool Layer

Keep tools small, composable, and with structured (not free-text) outputs:

- `read_file`, `write_file`, `edit_file` (prefer diff/patch-based edits over full-file rewrites — cheaper and safer)
- `search_code` (ripgrep + semantic)
- `run_command` (routed through sandbox)
- `run_tests`, `run_lint`, `run_typecheck` (language-specific adapters)
- `git_diff`, `git_commit`, `git_status`
- Each tool should return structured results (success/failure, stdout/stderr, exit code) — not just a blob of text the model has to re-interpret

---

## 7. Sandbox & Safety — non-negotiable for production

An agent that runs arbitrary shell commands on a user's machine is a liability if unsandboxed.

- **Isolation**: run commands in Docker containers or a lightweight VM sandbox (gVisor, Firecracker if you want to go deep) — not directly on the host, especially once this becomes a service
- **Filesystem scoping**: agent only sees the target repo directory, nothing else
- **Network policy**: default-deny network access inside the sandbox unless a task explicitly needs it (e.g., `pip install`)
- **Approval gates**: destructive operations (`rm`, force-push, `DROP TABLE`, editing files outside the repo) require explicit human confirmation regardless of autonomy settings
- **Diff-before-apply mode**: default to showing a diff and requiring approval; offer "auto-apply with rollback via git stash/branch" as an opt-in for trusted workflows
- **Full audit log**: every command run, every file touched, timestamped — this is also your debugging tool when the agent misbehaves

---

## 8. Evaluation — build this *before* you think you need it

You cannot improve cost/latency/quality without a way to measure regressions. Most people skip this and pay for it later.

- **Internal benchmark suite**: 30–50 real tasks against real repos (bug fixes, feature adds, refactors) with pass/fail criteria (usually: does the test suite pass afterward). Start small — even 15 good tasks beats zero.
- **Public reference**: structure some tasks similarly to SWE-bench (real GitHub issue → patch → test) so you can sanity-check against a known methodology
- **Track per task**: success rate, total tokens, total cost, wall-clock latency, number of steps/retries
- **Regression gate**: run the suite before/after any change to prompts, routing logic, or models — treat prompt changes like code changes, they need tests
- **Dashboard**: even a simple local Streamlit/Textual dashboard showing cost-per-task and success-rate trends over time will save you from silently regressing

---

## 9. Observability

- **Structured tracing** of every agent step (OpenTelemetry, or even just structured JSON logs to start) — you need to see the full plan→act→observe→verify trace to debug failures
- **Cost accounting** per session, per task, broken down by model tier — this is how you actually validate your cost-optimization work is working
- **Latency breakdown**: time in model calls vs. tool execution vs. sandbox startup — sandbox cold-start is often a bigger latency cost than people expect, worth measuring early

---

## 10. Tech Stack Summary (Python)

| Layer | Tool |
|---|---|
| CLI framework | Typer or Click; Textual if you want a rich TUI |
| Orchestration | Custom state machine (recommend this over LangGraph initially — more control, easier to optimize cost/latency, less abstraction overhead) |
| Model gateway | LiteLLM (unified interface across Anthropic/OpenAI/local vLLM) |
| Self-hosted serving | vLLM (production) / Ollama (dev) |
| Self-hosted models | Qwen2.5-Coder or DeepSeek-Coder-V2-Lite, quantized (AWQ/GPTQ) |
| Retrieval | tree-sitter (parsing) + LanceDB or Chroma (vector store) + ripgrep (exact search) |
| Sandbox | Docker (start) → gVisor/Firecracker (harden later) |
| Tracing | OpenTelemetry, or structured logging to start |
| Eval | Custom harness + pytest for the suite itself |
| Packaging | `pipx`-installable package via PyPI when ready to ship |

---

## 11. Phased Roadmap

**Phase 0 — Foundations (1–2 weeks)**
Single-file editing loop only. One model (frontier API, no routing yet). No sandbox — just approve/apply diffs manually. Goal: prove the plan→act→verify loop works at all.

**Phase 1 — Multi-file + tools (2–3 weeks)**
Add file search, multi-file edits, test execution as verification. Add basic Docker sandboxing. Build your first 15-task eval suite now — don't wait.

**Phase 2 — Cost/latency optimization (2–3 weeks)**
Add model router with cascading (cheap→expensive escalation). Stand up self-hosted model via vLLM/Ollama, route mechanical tasks to it. Add prompt caching and context pruning. Measure against your eval suite before/after — this phase should show a clear cost graph going down.

**Phase 3 — Hardening for daily use (2–3 weeks)**
Checkpointing/resume, retries with budgets, better sandbox isolation, audit logging, undo/rollback via git. Expand eval suite to 40–50 tasks. This is roughly your "Level 4" bar.

**Phase 4 — Productize as a service (ongoing)**
Wrap the same core in a hosted API (FastAPI), add auth/multi-tenancy, per-user cost limits, usage-based billing hooks, and a hosted sandbox pool instead of local Docker. The CLI becomes a thin client to the service, or stays standalone — your call, but keep the orchestrator core decoupled from "runs locally" vs "runs as a service" so you don't rebuild it.

---

## 12. What Makes This Actually "Level 4" vs. a Demo

If you only remember five things:
1. **Verification must be deterministic where possible** (tests/linters), not the LLM grading itself
2. **Model routing/cascading is your cost lever** — don't use one model for everything
3. **Sandbox before you trust it with real repos**, even your own
4. **Build the eval suite early** — you cannot optimize cost/latency safely without a regression check
5. **Explicit, visible plans** beat implicit reasoning — for trust, debuggability, and routing flexibility

Want me to go deeper on any single piece next — e.g., design the actual orchestrator state machine, the model router's cascading logic, or the eval harness — since each of those is really its own sub-project?
