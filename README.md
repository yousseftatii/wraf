# WRAF — Wireless Research Agent Framework

WRAF is an agentic framework that automates the design and execution of machine-learning
experiments on **wireless foundation models** (built around WavesFM).
It reads a repository and a task, proposes scientifically-grounded hypotheses (new
hyperparameters, loss functions, or architecture changes), grounds them in live literature
search, runs each on an isolated git branch, measures the result against a baseline, and
distills what it learns back into the next round — all visible on a live web dashboard.
It runs autonomously (**autopilot**) or as an interactive assistant (**chat**).

---

## Prerequisites

| You need | Why | Where it goes |
|----------|-----|---------------|
| **Docker** (with NVIDIA GPU support) | WRAF and all training run inside the `wraf:latest` image | — |
| **Ollama API key** (or a local Ollama daemon) | LLM reasoning + coding agent | `.env` → `WRAF_OLLAMA_API_KEY` |
| **Perplexity API key** | Literature search grounding (or use the key-free DuckDuckGo backend) | `.env` → `WRAF_PERPLEXITY_API_KEY` |
| **The WavesFM repo** | The model code WRAF experiments against | `_external/wavesfm/wavesfm-main/` — see [placeholder](_external/wavesfm/wavesfm-main/PLACE_WAVESFM_HERE.md) |
| **Pretrained checkpoint** (`wavesfm-v1p0.pth`) | Fine-tuning starts from it | `_external/weights/` — see [placeholder](_external/weights/PLACE_WEIGHTS_HERE.md) |
| **Dataset `.h5` files** | Per-task training data | see [datasets placeholder](_external/datasets/PLACE_DATASETS_HERE.md) |

> Datasets, weights, and the WavesFM repo are **not** bundled (they are gitignored). Drop your
> own copies into the paths above — the `PLACE_*.md` placeholders mark exactly where. Once they
> are in place, `docker-compose.yml` and `.env` work unmodified.

---

## Quickstart

```bash
# 1. Configure
cp .env.example .env
#    → edit .env: set WRAF_OLLAMA_API_KEY and WRAF_PERPLEXITY_API_KEY
#      (WRAF_MODE=chat is the default in the example)

# 2. Put your files in place (see the placeholders):
#    _external/wavesfm/wavesfm-main/   (the WavesFM repo contents)
#    _external/weights/wavesfm-v1p0.pth
#    data/rml2022.h5                   (or _external/datasets/<task>.h5)

# 3. Start it — builds the image (first time ~5 min) and serves the dashboard
docker compose up -d --build

# 4. Watch it come up, then open the dashboard
docker compose logs -f wraf        # look for "Uvicorn running on 0.0.0.0:7860"
#    → http://localhost:7860
```

Pick the **task** and **mode** without editing files:

```bash
WRAF_TASK_ARG=rfs WRAF_MODE=autopilot docker compose up -d --build
```

- **Tasks** (`--task`): `rml` (modulation classification), `rfs` (RF-spectrogram classification),
  `pos5g` (5G positioning regression). Each is defined by a YAML in [`wraf/tasks/`](wraf/tasks/).
- **Modes** (`--mode`): `chat` (ask questions, request code changes on a branch) or
  `autopilot` (autonomous propose → run → learn loop).

**Stop / restart:**

```bash
docker compose down          # stop cleanly (keeps wraf_workspace/ output)
docker compose up -d         # restart
```

---

## Adding a new task / dataset

You don't hand-write task YAMLs. The **`auto_config`** tool inspects your `.h5` file, infers the
structural fields (modality, task type, output dim, metric), and opens a one-click approval card.
See **[REPLICATION_STEPS.md](REPLICATION_STEPS.md)** for the exact 3-command walkthrough.

---

## Repo structure

```
wraf/                    Core package
├── orchestrator.py        Autopilot loop: propose → branch → train → learn
├── orchestrator_agent.py  Shared reasoning brain (chat + autopilot)
├── hypothesis_engine.py   Generates & scores hypotheses (code vs hyperparameter)
├── coding_agent.py        Turns a hypothesis into a real, validated source edit
├── experiment_runner.py   Builds & runs the training command, parses metrics
├── branch_manager.py      Git isolation (one branch per hypothesis)
├── web_search.py          Literature grounding (Perplexity / DuckDuckGo)
├── repo_indexer.py        RAG index (repo code + literature) for chat mode
├── memory.py / meta_memory.py   Experiment ledger + cross-run insight distillation
├── auto_config.py         Infer a task YAML from a dataset + one-liner
├── web_ui.py              Live dashboard (FastAPI)
├── tasks/                 Per-task configs (rml22.yaml, rfs.yaml, pos5g.yaml) + SCHEMA.md
└── experiments/           Standalone studies (block_probe, block_probe_report)

_external/               You provide these (gitignored; see PLACE_*.md placeholders)
├── wavesfm/wavesfm-main/  The WavesFM model repo
├── datasets/              rfs.h5, pos5g.h5 (+ raw dataset trees)
└── weights/               wavesfm-v1p0.pth
data/                    rml2022.h5 (the rml task's preprocessed dataset)

wraf_run.py              CLI entry point (Docker ENTRYPOINT)
Dockerfile               CUDA 12.1 image recipe
docker-compose.yml       Orchestration: ports, volumes, GPU
.env.example             Every configurable variable, documented
docs/ARCHITECTURE.md     How the agents fit together (short read)
REPLICATION_STEPS.md     Adding a new dataset, end to end
```

---

## How it works

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for a short explainer of the three agents
(reasoning / coding / search) and how a hypothesis flows through them.

## Troubleshooting

- **No GPU detected / using CPU** — ensure NVIDIA Container Toolkit is installed and the GPU is
  visible to Docker, or set `WRAF_DEVICE=cpu` in `.env` (slower).
- **Can't reach Ollama** — check `WRAF_OLLAMA_HOST` / `WRAF_OLLAMA_API_KEY`, or point at a local
  daemon (`http://host.docker.internal:11434`).
- **Port 7860 already in use** — change `WRAF_UI_PORT` in `.env`.
- **Everything is logged** — the dashboard's *Live Logs* tab, and the full JSONL event log at
  `wraf_workspace/wraf.log`.
