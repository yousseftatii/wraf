# Known confounds: random-search control (2026-07-15) vs WRAF autopilot run

Written 2026-07-16, before the WRAF autopilot sweep, so the eventual report
does not overstate how apples-to-apples the comparison is.

**What IS comparable** (verified 2026-07-16): both sides run the byte-identical
trainer — the live WRAF trainer (`_external/wavesfm/wavesfm-main`) passes the
benchmark's frozen-snapshot sha256 manifest (`benchmarking/trainer_snapshot.sha256`)
— against the same datasets and the same pretrained checkpoint, and both build
the `main_finetune.py` command with identical flag semantics
(`ExperimentRunner._build_task_command` vs `benchmarking/random_search.py`,
compared flag-for-flag; only mount-path prefixes and the seed differ). Metric
values on both sides are the trainer-native percent scale (0–100), and both
ledgers record per-run training duration, so GPU-hours are computed the same way.

## 1. Seed policy differs — metric variance measures different randomness

The random-search control varied the seed per run (`seed = base_seed +
run_index`), and the trainer's seed controls BOTH weight init AND the random
train/val split. WRAF pins `--seed 42` (`WRAF_SEED` default) on every run.
Consequences:

- Control-group metric variance includes split + init variance on top of
  config variance; WRAF's runs isolate config effects at one fixed split/init.
- The two sides' best-value numbers are not on identical validation sets
  (each control run has its own random 80/20 split; WRAF always uses the
  seed-42 split).

Do not interpret run-to-run spread on the two sides as the same quantity.

## 2. WRAF pays orchestration overhead the control did not — report two clocks

WRAF spends wall-clock time on LLM reasoning, literature search, git
branch/merge/cleanup, and RAG indexing between training runs; blind random
search paid none of that. The comparison must therefore report **two separate
numbers per side**:

- **training GPU-hours** — sum of training-subprocess durations only
  (control: `duration_seconds` in `benchmarking/results/<task>/runs.jsonl`;
  WRAF: the orchestrator's training-GPU-hours counter / `duration_seconds`
  in `wraf_workspace/experiment_log.jsonl`). This is the cost-of-compute axis,
  and the `--max-training-gpu-hours` stop condition budgets exactly this.
- **wall-clock hours** — end-to-end elapsed time. For WRAF this is strictly
  larger than training time; for the control they are nearly identical.

Folding these into one number would hide WRAF's overhead (or, conversely,
penalize WRAF's search efficiency); keep them separate in every table.

## 3. Code-change hypotheses: capability proven on exactly one case

WRAF's coding agent is implemented generically (it locates loss/argparse
sites, generates a unified diff via the LLM, and gates on py-compile +
help-smoke + one-batch dry-run before committing), but it has been validated
end-to-end on exactly **one** kind of change: introducing the
`--rank-reg-weight` LoRA rank-regularizer flag (now present in the live
trainer at `main_finetune.py:74`). No other code-change category has ever
been executed successfully by the agent in this repo.

If tomorrow's run proposes and lands a code-change hypothesis of a different
kind, treat the outcome as a first — and if it fails, treat that as a known
**capability limit, not a bug**: random search explores a pure
hyperparameter space, while WRAF's action space is nominally larger but only
thinly validated outside hyperparameters. State this asymmetry explicitly
when comparing "what each method could reach."
