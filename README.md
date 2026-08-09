# relay

A production-grade coding agent CLI targeting **Level 4** autonomy:
multi-file editing, sandboxed execution, self-correction, and
model-routing for cost/latency control.

## Quick start

```bash
pipx install relay          # once published
relay run "add pagination to the users API"
```

## Architecture

```
CLI Shell → Orchestrator → Model Router
                        → Context/Memory
                        → Tool Layer → Sandbox Executor
                        → Telemetry & Eval
```

See `docs/architecture.md` for the full design.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Phases

| Phase | Milestone |
|-------|-----------|
| 0 | Single-file plan→act→verify loop |
| 1 | Multi-file edits + Docker sandbox + 15-task eval |
| 2 | Model router + self-hosted model (vLLM/Ollama) |
| 3 | Checkpointing, retries, audit log — daily-use bar |
| 4 | Hosted service (FastAPI), multi-tenancy, billing |
