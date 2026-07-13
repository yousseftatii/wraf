# WRAF Quickstart — Start & Stop
Updating 11/07/2026
## Before You Start (One-Time Setup)

✅ You need these installed on your laptop:
- **Docker Desktop** (with WSL2 GPU support enabled for Nvidia Container Toolkit)
- **Git** (for branch isolation)
- **Python 3.10+** (local Python, for editing/debugging)

✅ You need these files/folders:
- `.env` file in the project root (copy from `.env.example` if missing)
- `_external/wavesfm/wavesfm-main/` (the WavesFM model repo)
- `_external/datasets/rml22/` (optional; auto-downloads on first run if missing)
- `_external/weights/wavesfm-v1p0.pth` (optional; download if you have it)

---

## START THE PROJECT

### Step 1: Open PowerShell
```
Open PowerShell as Administrator (right-click → Run as Administrator)
Navigate to the project folder:
  cd C:\Users\youss\Desktop\Agentic_AI_6G\Projects\wraf
```

### Step 2: Build & Start the Container
```powershell
docker compose up -d --build
```

**What this does:**
- Builds the Docker image (first time takes ~5 min; cached after that)
- Starts the `wraf` container in the background
- Exposes the dashboard at `http://localhost:7860`

### Step 3: Check It's Running
```powershell
docker compose logs -f wraf
```

**Look for:**
- `[wraf] loaded configuration from .env` — your .env was read ✓
- `[iso] PASS — ...` lines — environment checks passed ✓
- `Uvicorn running on 0.0.0.0:7860` — web server started ✓
- `WRAF — Wireless Research Agent Framework` banner — main loop running ✓

Press `Ctrl+C` to stop watching logs (container keeps running).

### Step 4: Open the Dashboard
```
Browser: http://localhost:7860
```

**You should see:**
- WRAF Dashboard with a sidebar (Cycle, Status, Elapsed, Best Metric, Baseline)
- Pipeline row showing module states
- Metric chart (starts empty, fills in after first cycle)
- Live Logs link at top

---

## MONITOR THE PROJECT

### Watch the Logs in Real-Time
```powershell
docker compose logs -f wraf
```

**Green checkmarks = things working:**
- `[repo] PASS —` = repository verified
- `[llm] PROMPT ▶` = LLM sending a question
- `[runner] [train:out]` = training output streaming
- `[parser] ✓ pca = 91.23%` = metric extracted

**Orange/red = warnings/errors:**
- `[iso] WARN —` = soft problem (e.g., no CUDA, using CPU instead)
- `[ERROR]` = something broke; check the traceback

### Dashboard Live Monitor
```
Browser: http://localhost:7860/logs
```
Filters by module (`[ALL]` `[LLM]` `[RUNNER]` etc.) and level (`[DEBUG]` `[INFO]` `[WARN]` `[ERROR]`).
Download logs as `.txt`, pause/resume auto-scroll.

### Check Container Status
```powershell
docker compose ps
```

**Expected:**
- `wraf` container = `Up` (running) or `Exited` (finished a run)
- Status shows port `7860→7860` ✓

---

## STOP THE PROJECT

### Graceful Stop (Finish Current Work)
```powershell
docker compose down
```

**What this does:**
- Stops the container cleanly
- Does NOT delete your workspace data (`wraf_workspace/`, preprocessed data, etc.)
- Ready to restart anytime

### Hard Stop (Kill Everything)
```powershell
docker compose down -v
```

⚠️ This also deletes Docker volumes (cached datasets). Usually you don't want this.

---

## RESTART AFTER RESTART / REBOOT

### After Laptop Restart:

```powershell
# Navigate to project
cd C:\Users\youss\Desktop\Agentic_AI_6G\Projects\wraf

# Start fresh (if you did a full reboot)
docker compose up -d

# Watch logs
docker compose logs -f wraf

# Open dashboard
# Browser: http://localhost:7860
```

That's it. The container picks up where it left off (thanks to `restart: unless-stopped` in docker-compose).

---

## Common Troubleshooting

### "Docker daemon is not running"
→ Open **Docker Desktop** app (start menu, search "Docker")

### "Port 7860 already in use"
→ Another container or app is using it:
```powershell
# Kill the other container
docker kill <container-id>
# Or change WRAF_UI_PORT in .env
```

### "No GPU detected / using CPU"
→ Check Docker Desktop > Settings > Resources > GPU is toggled ON
→ Or set `WRAF_DEVICE=cpu` in `.env` and run on CPU (slower)

### "Can't reach Ollama Cloud API"
→ Check `.env`: `WRAF_OLLAMA_HOST=https://ollama.com` and `WRAF_OLLAMA_API_KEY=...` is set
→ Or switch to local Ollama: `WRAF_OLLAMA_HOST=http://localhost:11434`

### "Training never starts / stuck on proposal"
→ Watch logs: `docker compose logs -f wraf | grep ERROR`
→ Check `wraf_workspace/wraf.log` (JSONL file with all events)

---

## Files to Know

| Path | What |
|------|------|
| `.env` | All config (paths, LLM host/key, GPU, timeouts) |
| `Dockerfile` | Container recipe (multi-stage, CUDA 12.1) |
| `docker-compose.yml` | Container orchestration (ports, volumes, GPU) |
| `wraf_workspace/` | All output: logs, profile cache, runs, report |
| `_external/` | Foundation model + data (mounted read-only) |

---

## That's It

```
START: docker compose up -d --build
MONITOR: docker compose logs -f wraf
STOP: docker compose down
RESTART: docker compose up -d
```

🚀 Good luck!
