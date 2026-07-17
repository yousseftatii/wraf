# WRAF Task YAML Schema

Every task WRAF can optimize is defined by one YAML file in this directory.
`wraf_run.py --task <task_id>` selects a task; `wraf.task_loader.load_task`
parses the file into a `TaskSpec`. No agent code may hardcode task
assumptions — everything task-specific lives here.

## Top-level fields

| Field | Type | Description |
|---|---|---|
| `task_id` | str | Unique short id used with `--task`. Should match the filename or be resolvable from it. |
| `trainer_task` | str | The `--task` value passed to the vendored trainer, when it differs from WRAF's own `task_id` (e.g. WRAF calls it `pos5g` for clarity, but the trainer's registry name is `pos`). Omit to pass `task_id` as-is. |
| `display_name` | str | Human-readable task name shown in banners/reports. |
| `modality` | str | Input modality of the model stem, e.g. `iq` or `vision`. |
| `data` | mapping | Dataset preprocessing spec (see **data**). |
| `model` | mapping | Model / training-CLI spec (see **model**). |
| `metric` | mapping | Primary metric spec (see **metric**). |
| `search_space` | mapping | `flag -> list of candidate values` the hypothesis engine may tune. Rendered verbatim into the synthesis prompt. |
| `blacklisted_flags` | mapping | `flag -> reason string`. Flags the agents must never propose or add; the reason is surfaced in prompts. |
| `orchestrator_context` | str (block) | Task description injected into the hypothesis-synthesis prompt: classes, input, regime, valid hypothesis axes. |
| `search_context` | str (block) | Domain/venue/keyword context injected into literature-search query generation. |
| `coding_context` | str (block) | Architecture context injected into the coding agent's prompt: stem, pooling, LoRA targets, safe/forbidden modules. |

## `data`

Relative paths resolve against the WRAF project root (the parent of the
`wraf/` package), never the process CWD — see `task_loader.resolve_path`.

| Field | Type | Description |
|---|---|---|
| `h5_path` | str | Path of the preprocessed dataset the trainer consumes. |
| `raw_path` | str | Directory of the raw dataset the preprocessing script reads. `WRAF_RAW_DATA_PATH` (if set) overrides it. |
| `sample_key` | str | h5 dataset key holding the samples (e.g. `sample`, `image`). Used by standalone experiments that read the h5 directly. |
| `label_key` | str | h5 dataset key holding the integer class labels (e.g. `label`). |
| `preprocess_script` | str | Path (relative to the target repo) of the preprocessing script to shell out to. |
| `preprocess_args` | mapping | Extra `--key value` args passed to the preprocessing script (e.g. `{version: "2022"}`). May be empty. |
| `preprocess_check` | str | File whose existence (non-empty) means preprocessing has already run. |

## `model`

| Field | Type | Description |
|---|---|---|
| `architecture` | str | Model architecture name (informational; the CLI value lives in `fixed_cli`). |
| `fixed_cli` | mapping | `flag -> value` CLI flags WRAF always passes and hypotheses may never change. Boolean `true` renders as a bare flag. |
| `tunable_defaults` | mapping | `flag -> value` defaults for tunable flags; hypothesis hyperparameters overlay these. The runner's tunable allowlist is the static base set ∪ `search_space` keys ∪ these keys, so a task can introduce a new tunable flag with no code edit. |
| `safe_to_modify` | list[str] | Model components the coding agent may edit. |
| `do_not_touch` | list[str] | Model components the coding agent must never edit. |
| `loss_site_hints` | list[str] | Optional regexes marking where the training loss is computed; used by the coding agent to locate its edit target. Empty means the built-in heuristics apply. |
| `num_classes` | int | Number of output classes for classification tasks (used by standalone experiments such as the block probe). Classification only; regression tasks use `output_dim`. |
| `task_type` | str | `classification` (default) or `regression`. Standalone experiments branch on this to pick the head output dim, loss, and metric. |
| `output_dim` | int | Continuous outputs per sample for regression tasks (e.g. `2` for an (x, y) position). Omit for classification tasks. |

## `metric`

| Field | Type | Description |
|---|---|---|
| `name` | str | Human-readable metric name. |
| `stdout_key` | str | The `key=value` key the trainer prints for this metric; the results parser scans for it. |
| `higher_is_better` | bool | Direction of improvement. `false` for error metrics such as localization error. |
| `baseline_lp` | float | Linear-probe baseline (reference). |
| `baseline_ft` | float | Full fine-tune baseline (reference). |
| `baseline_lora` | float | LoRA fine-tune baseline — the value hypotheses must beat. |
| `unit` | str or null | Metric unit (e.g. `"m"`), or `null` for unitless fractions. |

Baseline scale: when `unit` is `null` the metric is a fraction/percent metric —
YAML baselines are written as fractions of 1 (e.g. `0.565`) and
`task_loader._normalize_baseline` converts them to the trainer's 0-100 percent
scale at load time, so every TaskSpec consumer sees e.g. `56.5`. When `unit`
is set (physical units, e.g. meters), baselines are written directly on the
trainer's reported scale and pass through unchanged — a `0.9` m baseline stays
`0.9`.
