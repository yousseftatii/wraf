# Adding a new dataset to WRAF with `auto_config`

`auto_config` turns a dataset file + a one-line description into a ready-to-use
WRAF task config, which you approve in a browser. It inspects the data itself
(shapes, dtypes, attrs) to fill in the structural fields, and copies conventions
from the nearest existing task. Nothing is written until you click Approve.

## 1. What you need before you start
- A preprocessed `.h5` dataset file (or a download URL / Google Drive link).
- One sentence describing the task, e.g. *"estimate user position from 5G channel state information"*.
- The `wraf:latest` Docker image and a `.env` file (LLM + search credentials) — already in the repo.
- Prerequisite: a same-shape template task must already exist in `wraf/tasks/`. The repo ships three,
  which cover the common cases: `rml` (IQ classification), `rfs` (vision classification),
  `pos5g` (vision regression). A brand-new *shape* would need a matching template added first.

## 2. Commands to run (copy-paste, in order)
Run from the repo root. Substitute your own `--description` and `--dataset`.

```bash
# (1) Infer the draft config and open it for approval (serves a UI on :7861)
docker run --rm --network host --entrypoint python \
  -v "$PWD":/wraf -w /wraf --env-file .env -e WRAF_UI_PORT=7861 \
  wraf:latest -m wraf.auto_config \
  --description "estimate user position from 5G channel state information" \
  --dataset "_external/datasets/pos5g.h5"
```

The command prints structural facts, runs a short web search for the metric, then blocks with:
`review the proposed config at http://localhost:7861/`.

## 3. What you'll see, and what to do
Open **http://localhost:7861/** in a browser. The **"Inferred Task Config — Awaiting Approval"**
card lists every field with a one-line justification, e.g.:

- `modality: vision` — h5 attr img_size=224 matches the 224x224 sample grid (NCHW, C=4)
- `model.task_type: regression` — float target array (11628, 3), not integer class indices
- `model.output_dim: 3` — from label shape (11628, 3)
- `metric: Mean Localization Error / mean_distance_error (lower is better, m)` — from coord_nominal_min/max attrs
- `baseline_*: 0.0` — no published number found; unset until you measure one (never fabricated)

Review it, then click **"Approve & write YAML"** (or Reject to write nothing). The CLI then exits.

## 4. What you get, and how to use it
On approve, the tool writes **`wraf/tasks/<task_id>.yaml`** (task_id = slug of the dataset
filename, de-conflicted). Run the block-probe study on it to see which encoder depth carries
the most usable signal:

```bash
# (2) Probe frozen encoder blocks (inside Docker; needs the GPU + weights)
docker run --rm --gpus all --network host --entrypoint python \
  -v "$PWD":/wraf -w /wraf --env-file .env \
  -e WRAF_REPO_PATH=/repo -e WRAF_WEIGHTS_PATH=/weights/wavesfm-v1p0.pth -e WRAF_DEVICE=cuda \
  -v "$PWD/_external/wavesfm/wavesfm-main":/repo \
  -v "$PWD/_external/weights":/weights:ro \
  wraf:latest -m wraf.experiments.block_probe \
  --task pos5g --blocks 0,2,4,6,7 --norm both --epochs 10 \
  --output-dir wraf_workspace/block_probe_pos5g_v2/

# (3) Render the report + chart
docker run --rm --network host --entrypoint python \
  -v "$PWD":/wraf -w /wraf --env-file .env \
  wraf:latest -m wraf.experiments.block_probe_report \
  --input wraf_workspace/block_probe_pos5g_v2/
```

Outputs land in `wraf_workspace/block_probe_pos5g_v2/`: `block_probe_results.jsonl`,
`block_probe_report.md`, `block_probe_chart.png`.

## 5. Totals
**3 commands, 1 human action (the Approve click).** Config inference is ~1 min;
the block-probe study is a few minutes on a GPU.
