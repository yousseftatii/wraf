# WRAF Architecture (in brief)

WRAF coordinates three agents around a shared **experiment ledger** and **git isolation**.
Everything a hypothesis touches happens on its own branch; nothing is merged unless it beats
the baseline.

## The three agents

1. **Reasoning agent** (`orchestrator_agent.py` + `hypothesis_engine.py`)
   The brain. It reads the task, the repo profile, and the ledger of past results, then proposes
   the next experiment as a structured *hypothesis* — stating whether it is a **hyperparameter**
   change (a value from the task's search space) or a **code** change (a new loss, head, or
   architecture component), and predicting the outcome. It scores candidates for novelty,
   expected gain, and risk, and returns the best one.

2. **Search agent** (`web_search.py`)
   Grounds every hypothesis in evidence. Before proposing, it runs a short literature search
   (Perplexity or DuckDuckGo) so proposals cite real findings rather than guesses. It is cost-
   capped and skipped when the ledger already provides enough grounding.

3. **Coding agent** (`coding_agent.py`)
   Turns a *code* hypothesis into a real source edit on the WavesFM repo. It locates the right
   file, asks the code model for a minimal unified diff, applies it, and **validates** it
   (syntax check + argparse smoke + a 1-batch dry-run) before committing. Any new CLI flag it
   introduces is captured and wired onto the training command so the change actually runs.

## How a hypothesis flows

```
                 ┌─────────────── ledger (past results) ───────────────┐
                 ▼                                                      │
  Reasoning agent ──proposes──▶ Hypothesis ──approved (auto or human)──▶ new git branch
        ▲                          │ code?                                   │
        │                    ┌─────┴─────┐                                   │
   Search agent          hyperparameter  code ──▶ Coding agent edits &       │
   (grounding)               │           │        commits on the branch      │
        │                    ▼           ▼                                    ▼
        │             Experiment runner builds the training command  ◀───────┘
        │                    │  (task fixed flags + hypothesis params + any new flag)
        │                    ▼
        │             Train on the branch → parse the primary metric
        │                    ▼
        └──── Ledger append + verdict ──▶ beats baseline? merge : discard branch
                             │
                             └──▶ every N cycles: distill cross-run insights (meta-memory)
```

- **Autopilot** runs this loop continuously until a stop condition (max cycles / target metric /
  time budget).
- **Chat mode** exposes the same machinery interactively: you ask questions (answered from a RAG
  index of repo code + literature) or request a code change, which the coding agent executes on a
  branch immediately — no approval queue.

## Key design choices

- **Git isolation** — one branch per hypothesis; the base branch is never touched until a winner
  is merged. Failed or losing branches are cleaned up.
- **The data outranks the LLM** — structural facts (task type, dimensions, metric) come from the
  dataset and repo, not from generation. The LLM proposes; deterministic code ranks, validates,
  and wires.
- **Everything is logged** — an append-only JSONL ledger (`wraf_workspace/wraf.log`) records every
  event, so any run is auditable and reproducible.
