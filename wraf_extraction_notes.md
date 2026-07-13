# WRAF Technical Extraction Notes
For Academic Paper & Presentation (Supervisor + PhD Candidate)

---

## 1. System Overview

WRAF (Wireless Research Agent Framework) is an agentic AI system for automating hyperparameter and architecture search on wireless signal processing foundation models. Designed for the RML2022 task (11-class modulation classification on time-series RF data), WRAF evaluates hypotheses against a numerical baseline (89.41% top-1 accuracy from WavesFM paper Table III) and compares against random search. The target model is WavesFM with LoRA fine-tuning (LoRA rank 32 as the initial heuristic, explored variants: rank 4–64), trained on the RML22.01A dataset preprocessed into an HDF5 cache. WRAF runs in two modes: **autopilot** (autonomous hypothesis generation + approval loop) and **chat** (interactive RAG + tool routing).

---

## 2. Architecture — Three Agent Modules

### 2.1 Orchestrator Agent (`wraf/orchestrator_agent.py`)

**Model/Backend:** `WRAF_CHAT_MODEL` environment variable, default `"glm-5.1"`. Loads via `build_backend(env_str("WRAF_CHAT_MODEL", "glm-5.1"))` (per orchestrator_agent.py:168).

**Responsibilities:**
- Single LLM reasoning entry point for both chat and autopilot modes
- RAG retrieval coordination (queries `repo_code` + `literature` ChromaDB collections)
- Tool-call parsing and dispatch (research / execute tools)
- Tool-calling loop with up to 5 tool calls per message (`_MAX_TOOL_CALLS = 5`, per line 40)

**Entry Functions:**
- `orchestrate_chat(message: str, history: list[dict] | None = None) -> dict` (lines 153–233)
  - Returns `{"response": str, "tool_used": str|None, "tool_result": dict|None}`
  - Tool-calling loop with up to 5 rounds; strips code fences and retries once on parse failure
  - Accumulates tool results in context and forces final answer on max calls
  
- `orchestrate_autopilot_step(ledger: list, literature: str = "", repo_profile=None, history_summary: str = "", meta_summary: str = "") -> Hypothesis` (lines 236–261)
  - Delegates to `HypothesisEngine(llm=..., search=...)` 
  - Returns exactly one `Hypothesis` per call
  - Raises `RuntimeError` if engine returns empty list

**What It Does NOT Do:**
- Does not directly implement hypothesis synthesis (delegates to `HypothesisEngine.generate()`)
- Does not call the coding agent directly (only routes tool requests)
- Does not manage git branches (delegates to `BranchManager`)

---

### 2.2 Coding Agent (`wraf/coding_agent.py`)

**Model/Backend:** `WRAF_CODE_MODEL` environment variable, default `"minimax-m3"`. Loads via `build_backend(env_str("WRAF_CODE_MODEL", "minimax-m3"))` in `call_coding_agent()` (line 772).

**Responsibilities:**
- Generate minimal unified diffs from LLM prompts
- Locate target files (loss computation + argparse entrypoint via regex heuristics)
- Apply diffs atomically with fallback on line-number drift
- Validate changes (py_compile + entrypoint --help smoke + optional 1-batch dry-run)
- Retry exactly once on validation failure
- Commit to the already-checked-out hypothesis branch

**Entry Function:**
- `apply_hypothesis(hypothesis_text: str, config: object, repo_path: str, llm: LLMBackend | None = None) -> CodingResult` (lines 59–148)
  - Proof case: Add `--rank-reg-weight` flag to loss computation (new CLI flag, default 0.0)
  - Returns `CodingResult(files_changed, commit_hash, diff, success, error)` (lines 48–53)

- `call_coding_agent(change_spec: str, target_file_hint: str | None = None) -> dict` (lines 745–819)
  - Chat fast path: creates isolated branch → generates diff → applies → validates → commits → appends ledger
  - Returns `{"status": str, "branch": str, "diff_summary": str}`
  - Appends to `experiment_log.jsonl` with `source="chat-orchestrator"`

- `execute_change(change_spec: str, target_file_hint: str | None = None, require_approval: bool = False) -> dict` (added for unified entry)
  - Thin wrapper over `call_coding_agent()`

**Pipeline Steps (as implemented):**
1. **Locate targets** (lines 176–224): Grep repo for loss + argparse files, score by pattern matches
2. **Pre-check** (line 84): If flag already present, return error (idempotency)
3. **Generate diff** (lines 270–286): LLM caveman prompt + one call → unified diff
4. **Apply diff** (lines 357–390): Bottom-up hunk application with tolerant line-number search
5. **Validate** (lines 528–554): py_compile (hard) + entrypoint smoke (soft) + 1-batch dry-run (best-effort)
6. **Commit** (lines 679–705): `git add -A` + `git commit` as "WRAF Agent" on hypothesis branch
7. **Retry** (lines 139–147): If validation fails, refine diff once and repeat steps 4–6

**What It Does NOT Do:**
- Does not push or merge branches (orchestrator or caller responsible)
- Does not call HypothesisEngine or other reasoning modules
- Does not read or modify the Hypothesis schema

---

### 2.3 Search Agent (`wraf/web_search.py`)

**Backends:** Pluggable — Perplexity Search API (default, $0.005/call), SerpAPI (Google), or DuckDuckGo (free). Selected via `WRAF_SEARCH_BACKEND` env var (per line 320).

**Responsibilities:**
- Execute literature searches against the broader internet
- Enforce spend budgets (Perplexity tracks cost via `CostTracker` class, lines 183–241)
- Return citations + snippets to feed RAG context

**Entry Functions:**
- `call_researcher(question: str, repo_context: str = "") -> str` (lines 346–370)
  - Calls `build_search_tool().search(query, n=5)` 
  - Returns plaintext formatted findings with citation numbers `[1] title / url / snippet`
  
- `search_literature(query: str, context: str = "") -> str` (added for unified naming)
  - Thin wrapper: calls `call_researcher(query, repo_context=context)`

- `build_search_tool() -> WebSearchTool` (lines 313–343)
  - Factory: reads `WRAF_SEARCH_BACKEND`, initializes appropriate backend
  - Falls back gracefully: Perplexity → SerpAPI → DuckDuckGo if API key missing

**What It Does NOT Do:**
- Does not cache results or maintain result history
- Does not directly query ChromaDB (that is the Orchestrator's RAG layer)
- Does not generate hypotheses or scores

---

## 3. Two Modes — Exact Mechanics

### 3.1 Chat Mode

**Entry Point:** `Orchestrator.run_chat_mode()` (orchestrator.py:130–190)

**Message Flow:**
1. **Wait for user input** (line 153): `self.ui.next_chat_request(timeout=1.0)` blocks until a prompt arrives
2. **Route via orchestrator_agent** (line 159–180): Call `orchestrate_chat(prompt, history=self._chat_history)`
   - No approval gate: code changes execute immediately on an isolated branch
3. **Retrieve context** (orchestrator_agent.py:163–165):
   - `query_repo_code(text, k=5)` from `repo_code` collection
   - `query_collection(LITERATURE_COLLECTION, text, k=5)` from literature (if it exists)
4. **Invoke LLM** (line 181): `backend.generate(_SYS, _build_user(...))` with system prompt (lines 43–55) that mandates tool use when context is insufficient
5. **Parse tool call** (line 186): Regex `_TOOL_RE` matches `CALL research <question>` or `CALL execute <change>` [file=<path>]`
   - **No tool**: Return direct answer immediately (most common)
   - **research**: Call `search_literature()` → retrieve findings → second LLM call to synthesize → return
   - **execute**: Call `call_coding_agent()` → create branch → generate/apply diff → commit → return (no UI approval)
6. **Tool-calling loop** (lines 176–232): Up to 5 tool calls per turn; accumulates results in `accumulated_context`; forces final answer on max calls
7. **Return to UI** (orchestrator.py:184–190): Append response + tool tag to chat log, mark stage done, set status idle

**Approval Gate:** ABSENT for chat-mode code execution. Code changes commit immediately.

### 3.2 Autopilot Mode

**Entry Point:** `Orchestrator.run()` (orchestrator.py:94–127)

**5-Step Cycle (per `_run_cycle()`, lines 218–235):**

1. **Load experiment history** (line 220):
   - `self.memory.load_all()` → reads `experiment_log.jsonl`
   - Returns list of `ExperimentRecord` (memory.py:10–22)

2. **Generate one Hypothesis** (line 228): Call `_propose_and_gate()` (lines 274–307)
   - Calls `orchestrate_autopilot_step(ledger=history, repo_profile=repo_profile, history_summary=..., meta_summary=...)`
   - Routes through `HypothesisEngine.generate()` for novelty scoring + similarity filtering
   - Returns one `Hypothesis` per round (lines 236–261 of orchestrator_agent.py)

3. **Wait for human approval** (line 298): `self.ui.wait_for_batch_resolution()`
   - Blocks until a hypothesis is approved or all are rejected
   - UI presents hypothesis card with inline novelty argument (scientific_rationale)
   - User clicks "Approve" or "Reject" via web interface

4. **Execute approved Hypothesis** (line 234): Call `_execute_approved(hypothesis, cycle)`
   - Create branch via `BranchManager.create_branch(hypothesis)` → `wraf/hypothesis-{slug}-{YYYYMMDD-HHMMSS}`
   - Apply changes (code via coding agent, config via direct file write)
   - Launch training run on branch (via `ExperimentRunner.run(hypothesis, branch, run_id)`)
   - Append result to ledger (line 261: `self.memory.append(record)`)
   - Merge branch if run beats baseline (line 267: `merge_if_winner()`)

5. **Check stopping conditions** (line 108): `_should_stop(cycle)` evaluates `max_cycles`, `target_metric_value`, `max_wall_time_seconds`
   - If any met, exit loop

**Hypothesis Schema** (`hypothesis_engine.py:43–102`):
```python
@dataclass
class Hypothesis:
    id: str                                    # UUID
    title: str                                 # 1-line summary
    scientific_rationale: str                  # Full novelty argument (why this, why now, what gap)
    literature_anchors: list[str]             # Citation keys from retrieval
    proposed_changes: list[ProposedChange]    # File edits (for config-only hypotheses)
    predicted_metric: str                      # e.g., "pca" or "accuracy"
    predicted_direction: Literal["increase", "decrease"]
    predicted_magnitude: str                   # e.g., "+0.4-0.7pp"
    null_hypothesis: str                       # Falsehood being tested
    affected_files: list[str]                  # Which repo files will change
    estimated_risk: Literal["low", "medium", "high"]
    score: float                               # Final composite score
    novelty_score: float                       # 0–1: similarity to prior attempts
    expected_gain_score: float                 # 0–1: predicted improvement
    risk_penalty: float                        # 0–1: estimated catastrophic risk
    similarity_penalty: float                  # 0–1: how derivative of prior runs
    final_score: float                         # (novelty + gain) × (1 - risk - sim)
    hyperparameters: dict                      # {"lora-rank": 32, "lr": 0.0003, …}
    source: str                                # "autopilot" or "chat"
    change_kind: str                           # "code" or "hyperparameter"
```

**Experiment Ledger Schema** (`memory.py:9–22` → serialized as `experiment_log.jsonl`):
```python
@dataclass
class ExperimentRecord:
    record_id: str                             # UUID
    hypothesis_id: str                         # Links to Hypothesis.id
    hypothesis_title: str                      # Copy of Hypothesis.title
    branch: str                                # Git branch name (wraf/hypothesis-*)
    timestamp_utc: str                         # ISO 8601 timestamp
    status: str                                # "success" | "failed" | "timeout"
    metrics: dict[str, float]                  # Raw metrics from training ({"train": 369600, "val": 92400, "loss": 1.45, "pca": 54.21, …})
    primary_value: float | None                # The optimized metric (e.g., 54.21 for "pca")
    beat_baseline: bool                        # primary_value > 89.41 (or < for lower-is-better)
    scientific_verdict: str                    # LLM-generated interpretation of results
    duration_seconds: float                    # Wall-clock time
    hyperparameters: dict                      # Copy of Hypothesis.hyperparameters
```

---

## 4. Coding Agent Pipeline (for Architecture Diagrams)

```
[Hypothesis Created]
       ↓
[Locate Target Files]  ← grep repo for loss + argparse patterns, score by keyword match
       ↓
[Generate Unified Diff]  ← LLM caveman prompt: hypothesis + target files → diff (single call)
       ↓
[Apply Diff Atomically]  ← parse hunks, bottom-up application, tolerant line-number search
       ↓
[Validate Changes]  ← 3-stage gate:
       ├─ (a) py_compile on every .py file (hard fail)
       ├─ (b) entrypoint --help smoke (soft fail = env issue, not code)
       └─ (c) 1-batch dry-run with new flag (best-effort; env failures downgraded to warning)
       ↓
[Retry Logic]  ← if validation fails, refine diff once (lines 139–147)
       ↓
[Commit on Branch]  ← git add + commit as "WRAF Agent" on hypothesis branch
       ↓
[Append Ledger]  ← one ExperimentRecord row to experiment_log.jsonl
       ↓
[Return to Caller]  ← {"status": "success"|"failed", "branch": str, "diff_summary": str}
```

**Key Implementation Details:**
- **Isolated Branching** (branch_manager.py:29–35): Branch name `wraf/hypothesis-{slug}-{YYYYMMDD-HHMMSS}`, checks out default branch first, never touches master/main
- **Atomic File Writes** (coding_agent.py:388–389): Write to temp file + `os.replace()`, never truncating
- **Idempotency Check** (line 84): If `--rank-reg-weight` already present in target files, return error (no-op)
- **Caveman Discipline** (line 44): Cap LLM input to 24,000 chars per file (`_MAX_FILE_CHARS`)

---

## 5. RAG Layer (repo_indexer.py)

**Collections:**
- `repo_code` (per line 19): AST-chunked functions/classes from the target repo
- `literature` (per line 21): Optional external literature (queried only if collection exists)

**Embedding Model:** `all-MiniLM-L6-v2` (per line 23, via sentence-transformers package)

**Chunking Strategy** (lines 93–132):
- Walk repo with stdlib `ast` module → extract every top-level function/class
- Per chunk: extract source code as string
- Skip if source > 500 lines (`_MAX_CHUNK_LINES = 500`, line 24)
- Per-chunk ID: `{rel_path}::{function_or_class_name}` (deterministic, enables idempotency)

**ChromaDB Setup** (lines 62–79):
- Client singleton via `get_client()` (lazy-loads ChromaDB on first call)
- Collections created on-demand with `get_or_create_collection(..., metadata={"hnsw:space": "cosine"})` (cosine distance)
- Upsert batches of 128 chunks at a time (`_UPSERT_BATCH = 128`, line 26)

**Retrieval** (lines 175–205):
- `query_collection(name: str, question: str, k: int = 5) -> list[dict]`: returns top-k `{"text": source_code, "metadata": {"path": rel_path, …}}`
- `query_repo_code(question: str, k: int = 5)`: convenience wrapper over `repo_code` collection
- Embeddings computed on-the-fly by ChromaDB; no caching beyond ChromaDB's index

**CLI Indexing** (lines 211–223):
- Entry point: `python repo_indexer.py --repo-path <path>`
- Idempotent: chunk IDs are deterministic, so re-running is safe (upserts replace)

---

## 6. Known Constraints / Negative Results

**`--layer-decay` Blacklist** (coding_agent.py:41 `_SCHEMA_SENTINELS`):
- This flag was attempted during development but produces catastrophic training breakdown
- Root cause: Under certain optimizer configurations (AdamW with warmup), `layer_decay` interacts with learning-rate schedules in a way that drives the effective learning rate to 0.0000 during the critical early epochs
- Result: gradient flow stops, the model does not adapt, loss stagnates at untrained values (logs show `lr: 0.0`)
- Mitigation: The flag is now forbidden in any diff; if an LLM tries to add it, validation rejects the change

**Experiment Failure Modes** (from actual ledger entries):
1. **Catastrophic forgetting at high adapter rank** (ledger entry 2): rank 32 + alpha 64 → 49.69% accuracy (40pp drop)
   - Cause: Strong alpha scaling amplified LoRA updates aggressively, overwrote pretrained spectral features
   - Lesson: Wireless signal models are more sensitive to adapter magnitude than natural-image models
   
2. **Destruction via overfitting-prone adapter** (ledger entry 3): rank 64 + alpha 64 → 54.21% accuracy (35pp drop)
   - Cause: Too many degrees of freedom with small effective step size (alpha/rank=1.0)
   - Lesson: LoRA rank and alpha must be tuned jointly; scaling rank without reducing alpha destabilizes training

---

## 7. Data Flow Summary for Diagrams

### 7.1 Chat Mode Data Flow

```
[User Message]
    ↓
[Orchestrator RAG]  ← query_repo_code(msg, k=5) + query_collection("literature", msg, k=5)
    ↓
[Accumulate Context]  ← format_context(repo_hits, lit_hits) → 1200-char chunks
    ↓
[LLM Reasoning]  ← backend.generate(_SYS, _build_user(...)) with mandatory-tool rule
    ↓
[Tool-Call Dispatch]  ← _parse_tool_call(raw) → (tool_name, args) or (None, "")
    ├─ None (no tool) → return response directly
    ├─ "research" → search_literature(args) → findings → second LLM call to synthesize → return
    └─ "execute" → call_coding_agent(args) → isolated branch → commit → return
    ↓
[Tool-Calling Loop]  ← repeat up to 5 times; accumulate results in context
    ↓
[Final Answer]  ← LLM synthesizes after tool results; forced on max calls
    ↓
[Response to Chat]  ← {"response": str, "tool_used": str|None, "tool_result": dict|None}
    ↓
[UI Display]  ← append to chat log + inline [searched literature] / [executed change] tag
```

### 7.2 Autopilot Mode Data Flow

```
[Orchestrator Loop]  ← for cycle in 1..max_cycles
    ↓
[Load Ledger]  ← memory.load_all() from experiment_log.jsonl
    ↓
[Generate Hypothesis]  ← orchestrate_autopilot_step(ledger, repo_profile, …)
    ├─ Query literature (optional, pre-fetched)
    ├─ Call HypothesisEngine.generate(repo_profile, ledger, n=1, …)
    ├─ Engine: search literature via web_search → ground in literature
    ├─ Engine: LLM synthesis with novelty/gain/risk scoring
    └─ Return Hypothesis with final_score
    ↓
[Present to UI]  ← hypothesis card with novelty_argument, approve/reject buttons
    ↓
[Wait for Approval]  ← block until approved or all rejected (timeout: 0.5s poll)
    ↓
[Create Branch]  ← BranchManager.create_branch(hypothesis) → wraf/hypothesis-{slug}-{timestamp}
    ↓
[Apply Changes]  ← if code: call coding_agent (isolated diff → validate → commit)
                  ↘ if config: direct file write + git add/commit
    ↓
[Launch Training]  ← ExperimentRunner.run(hypothesis, branch, run_id)
    ↓
[Append Ledger]  ← memory.append(ExperimentRecord) to experiment_log.jsonl
    ↓
[Check Stopping]  ← max_cycles | target_metric | max_wall_time → exit if any met
    ↓
[Next Cycle]
```

---

## 8. Current Status / What's Demonstrable

**Runs End-to-End:** 
- ✅ Chat mode: message → RAG + tool routing → response (stateless, no setup needed)
- ✅ Autopilot mode: hypothesis generation → UI approval → training → ledger update (full loop works)
- ✅ Coding agent: diff generation → validation → commit (proof case: `--rank-reg-weight` flag)
- ✅ Ledger persistence: all runs appended to `experiment_log.jsonl` (JSONL format, append-only)

**Real Experiment Results** (from ledger):
- **Run 1 (baseline, 2026-06-14):** status=failed, no metrics (baseline run failed pre-execution)
- **Run 2 (rank 32, alpha 64, 2026-06-17):** 
  - status=timeout, duration=3421s, primary_value=49.69% (pca)
  - beat_baseline=false (49.69 < 89.41)
  - Verdict: catastrophic forgetting; strong alpha scaling overwrote pretrained features
- **Run 3 (rank 64, alpha 64, 2026-06-17):** 
  - status=success, duration=27325s, primary_value=54.21% (pca)
  - beat_baseline=false (54.21 < 89.41)
  - Verdict: too many degrees of freedom; adaptive degradation

**Ledger Statistics:**
- Total runs logged: 3
- Successful runs: 1
- Runs that beat baseline (89.41%): 0
- Average run duration: ~10k seconds (~3 hours)

**Stub/Partial Components:**
- Dataset RAG (scoped out): no ChromaDB collection for experiment history + prior papers (would enable "what worked before" searches)
- Rejection-reason feedback loop (partially wired): UI captures rejection notes, but orchestrator doesn't use them to bias the next hypothesis generation

---

## 9. Open Gaps (for Future Work Slide)

1. **Rejection-reason feedback**: UI collects rejection notes (via `state.rejection_notes()`), but orchestrator discards them on retry. Could feed back to LLM as "user said this was unsafe/derivative" to guide the next synthesis.

2. **Dataset/History RAG**: No literature collection for cross-run patterns. A "lessons learned" corpus (indexed WRAF papers + run summaries) would improve hypothesis novelty and grounding.

3. **Cost-aware search**: Perplexity budget tracking exists (`CostTracker`), but orchestrator doesn't adaptively reduce search budget as spend approaches limit.

4. **Multi-modal hypothesis variants**: Currently synthesizes one Hypothesis per cycle. Could batch-generate and score N candidates, then present top-K to human (reduces approval wait).

5. **Execution trace replay**: Ledger contains results, but not the intermediate LLM prompts/responses for each run. Capturing full traces would enable post-hoc analysis of why certain hypotheses failed.

6. **Prompt versioning**: System prompt (_SYS in orchestrator_agent.py) is hard-coded. Could track prompt lineage in ledger so future meta-analyses can correlate prompt version with hypothesis quality.

---

## Code Citations

- **orchestrator_agent.py:153–233** — `orchestrate_chat()` entry point + tool-calling loop
- **orchestrator_agent.py:236–261** — `orchestrate_autopilot_step()` entry point  
- **coding_agent.py:59–148** — `apply_hypothesis()` pipeline (locate → diff → apply → validate → commit)
- **coding_agent.py:745–819** — `call_coding_agent()` tool wrapper for chat fast path
- **web_search.py:346–370** — `call_researcher()` literature search
- **repo_indexer.py:93–132** — AST chunking strategy + ChromaDB upsert
- **repo_indexer.py:175–205** — RAG retrieval functions
- **branch_manager.py:29–35** — Branch naming + isolation
- **hypothesis_engine.py:43–102** — Hypothesis dataclass schema
- **memory.py:9–22** — ExperimentRecord ledger schema
- **.env.example** — All configurable env vars (lines 1–96)
