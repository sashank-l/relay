# Architecture

## Component map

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

## Agent loop state machine

```
INTAKE → PLAN → (ACT → OBSERVE → VERIFY) → SUMMARIZE
              ↑__________replan____________|
```

## Model routing tiers

| Task | Tier | Model example |
|------|------|---------------|
| Trivial edits, lint-fix | Local (self-hosted) | Qwen2.5-Coder-7B |
| Summarisation, commit msgs | Cheap API | Claude Haiku |
| Multi-file planning, complex refactors | Frontier API | Claude Sonnet/Opus |
| Final verification | Deterministic tools first | tests / linters |

## Key design decisions

1. **Verification is code, not LLM self-grading** — test/lint exit codes.
2. **Explicit, visible plan artifact** — user can inspect and edit.
3. **Bounded cost budgets** — hard token/step/$ limits per task.
4. **Checkpointing after every step** — resume on crash, enable undo.
5. **Sandbox-first** — no command reaches the host filesystem directly.
