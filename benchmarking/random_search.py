#!/usr/bin/env python3
"""Blind random-search control group for the WRAF benchmark.

Samples hyperparameter configurations uniformly at random from the task
YAML's declared search_space and runs each one as an isolated training
subprocess. Zero LLM calls, zero reasoning, zero orchestration.

Reused WRAF code (loaded by file path, deliberately bypassing the wraf
package __init__, which imports the whole orchestration stack):
  - wraf/task_loader.py    (pure YAML -> TaskSpec parsing)
  - wraf/results_parser.py (pure stdout -> metric parsing)
Nothing else from wraf/ is imported. This script never touches git,
wraf_workspace/, or any Orchestrator/HypothesisEngine code path.

Execution environment: the host has no PyTorch; the only training
environment on this machine is the `wraf:latest` Docker image (torch
2.5.1+cu121). Each run therefore launches

    docker run --rm --gpus all ... wraf:latest python -u main_finetune.py ...

against a frozen snapshot of the trainer code (benchmarking/trainer_snapshot,
sha256 manifest alongside). Killing the container kills the entire process
tree (dataloader workers included), which makes timeout enforcement airtight.

The inner main_finetune.py command mirrors ExperimentRunner._build_task_command
(wraf/experiment_runner.py): fixed flags first (--task, --train-data,
--val-split, --output-dir, --finetune, --seed, the task YAML's model.fixed_cli,
--device), then tunables = model.tunable_defaults overlaid with the sampled
values, rendered with the same flag semantics (_render_flag).

Sampling protocol (documented in RUN_PLAN.md):
  seed = base_seed + run_index; random.seed(seed); then one random.choice per
  search_space key, iterating keys in sorted() order so the draw sequence is
  independent of YAML key order. numpy is not used anywhere in sampling.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

# --------------------------------------------------------------------------
# Paths and WRAF module loading (file-path import; no `import wraf`)
# --------------------------------------------------------------------------
BENCH_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BENCH_DIR.parent
TRAINER_SNAPSHOT = BENCH_DIR / "trainer_snapshot"
DOCKER_IMAGE = "wraf:latest"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses require the module to be registered
    spec.loader.exec_module(module)
    return module


task_loader = _load_module("wraf_task_loader", PROJECT_ROOT / "wraf" / "task_loader.py")
results_parser = _load_module("wraf_results_parser", PROJECT_ROOT / "wraf" / "results_parser.py")

# --------------------------------------------------------------------------
# Per-epoch duration model, MEASURED in the 2026-07-15 validation pass
# (RUN_PLAN.md §9). Anchors measured end-to-end on this machine: rml B512 =
# 34.7 s/ep, rml B64 = 68.3 s/ep, rfs B256 = 1.56 s/ep; the other cells are
# log-interpolated / conservatively extrapolated from those anchors.
# Used ONLY for planning output (--dry-run) and "expected duration" prints;
# never for enforcement. The enforced limit is --timeout-seconds.
# --------------------------------------------------------------------------
ASSUMED_SEC_PER_EPOCH = {
    # batch_size -> seconds per (train + val) epoch, RTX 4080 SUPER
    "rml": {64: 68.3, 128: 55.0, 256: 43.6, 512: 34.7},   # 369,600 train / 92,400 val samples
    "rfs": {32: 3.0, 64: 2.2, 128: 1.8, 256: 1.6},        # 2,899 train / 725 val samples
}
ASSUMED_STARTUP_SEC = 4.0  # measured ~3-3.5 s (warm image + page-cached h5); was assumed 35 s

MIN_FREE_DISK_GIB = 8.0  # abort the sweep if the filesystem drops below this

_CURRENT_CONTAINER: str | None = None  # for signal-handler cleanup


# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------
def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_jsonl(path: Path, payload: dict) -> None:
    """Append one JSON line: open in append mode, write, flush, fsync."""
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def render_flag(key: str, value) -> list[str]:
    """Identical semantics to ExperimentRunner._render_flag."""
    if isinstance(value, bool):
        return [f"--{key}"] if value else []
    text = str(value).strip()
    if text == "" or text.lower() == "true":
        return [f"--{key}"]
    if text.lower() == "false":
        return []
    return [f"--{key}", text]


def norm_flag(flag) -> str:
    return str(flag).strip().lstrip("-").replace("_", "-")


def _pct(value: float) -> float:
    """Baseline on the trainer's percent scale (defensive x100 for fractions)."""
    return value * 100.0 if 0.0 < value <= 1.0 else value


def free_disk_gib(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / 1024**3


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------
def sample_config(spec, seed: int) -> dict:
    """One uniform draw per search_space key, in sorted key order.

    Uses random.seed(seed) + random.choice over the YAML-declared candidate
    lists exactly as given (no invented distributions). numpy is not used.
    """
    random.seed(seed)
    sampled = {}
    for key in sorted(spec.search_space):
        candidates = spec.search_space[key]
        sampled[norm_flag(key)] = random.choice(list(candidates))
    return sampled


def effective_config(spec, sampled: dict, epoch_cap: int | None) -> tuple[dict, bool]:
    """tunable_defaults overlaid with sampled values; clamp epochs to the cap."""
    config = {norm_flag(k): v for k, v in spec.model.tunable_defaults.items()}
    config.update(sampled)
    capped = False
    if epoch_cap is not None and "epochs" in config and int(config["epochs"]) > epoch_cap:
        config["epochs"] = int(epoch_cap)
        capped = True
    # Enforce the task blacklist in code, mirroring ExperimentRunner.
    for bad in {norm_flag(k) for k in spec.blacklisted_flags}:
        if bad in config:
            print(f"[guard] WARNING: dropping blacklisted flag from config: --{bad}")
            config.pop(bad)
    return config, capped


# --------------------------------------------------------------------------
# Command construction
# --------------------------------------------------------------------------
def build_commands(
    spec,
    config: dict,
    seed: int,
    run_dir: Path,
    weights_host: Path,
    container_name: str,
) -> tuple[list[str], list[str]]:
    """Return (docker_argv, trainer_argv).

    trainer_argv is the scientifically meaningful training command (what runs
    inside the container); docker_argv is the operational wrapper. Flag order
    mirrors ExperimentRunner._build_task_command: fixed block, fixed_cli,
    --device, then tunables.
    """
    h5_host = spec.data.h5_abs()
    h5_container = f"/data/{h5_host.name}"
    weights_container = f"/weights/{weights_host.name}"
    out_container = "/out"

    trainer = [
        "python", "-u", "main_finetune.py",
        "--task", spec.task_id,
        "--train-data", h5_container,
        "--val-split", os.environ.get("WRAF_VAL_SPLIT", "") or "0.2",
        "--output-dir", out_container,
        "--finetune", weights_container,
        "--seed", str(seed),
    ]
    for key, value in spec.model.fixed_cli.items():
        trainer += render_flag(norm_flag(key), value)
    trainer += ["--device", "cuda"]
    for key in sorted(config):
        trainer += render_flag(key, config[key])

    train_out = run_dir / "train_out"
    train_out.mkdir(parents=True, exist_ok=True)

    docker = [
        "docker", "run", "--rm",
        "--name", container_name,
        "--gpus", "all",
        "--shm-size", "6g",          # default 64 MiB starves dataloader workers
        "--network", "none",         # hermetic: no downloads, no egress
        "-e", "PYTHONUNBUFFERED=1",
        "-e", "HOME=/tmp",
        "--user", f"{os.getuid()}:{os.getgid()}",  # artifacts owned by the host user
        "-v", f"{TRAINER_SNAPSHOT}:/repo:ro",
        "-v", f"{h5_host}:{h5_container}:ro",
        "-v", f"{weights_host}:{weights_container}:ro",
        "-v", f"{train_out}:{out_container}",
        "-w", "/repo",
        "--entrypoint", trainer[0],
        DOCKER_IMAGE,
    ] + trainer[1:]
    return docker, trainer


# --------------------------------------------------------------------------
# GPU memory sampling (host-side nvidia-smi; torch is not importable here)
# --------------------------------------------------------------------------
class GpuMemSampler:
    """Samples whole-GPU memory.used via nvidia-smi every few seconds.

    The mission schema's gpu_mem_peak_mb wants torch.cuda.max_memory_allocated()
    from this process; torch is not installed on the host (training runs in
    Docker), so that field is null and this sampler provides
    gpu_mem_used_peak_mb_smi as the best host-side observable instead.
    """

    def __init__(self, interval_s: float = 5.0):
        self.interval_s = interval_s
        self.peak_mb: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10,
                )
                value = int(out.stdout.strip().splitlines()[0])
                self.peak_mb = value if self.peak_mb is None else max(self.peak_mb, value)
            except Exception:
                pass  # sampling is best-effort; never disturb the run

    def __enter__(self):
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 11)


# --------------------------------------------------------------------------
# Subprocess execution with line streaming, timestamps, and docker-kill timeout
# --------------------------------------------------------------------------
def stream_execute(
    docker_argv: list[str],
    container_name: str,
    run_dir: Path,
    console_prefix: str,
    timeout_seconds: float,
) -> tuple[str, str, int, str]:
    """Run the container, streaming stdout/stderr line-by-line to console and
    to run_dir/stdout.txt / stderr.txt with [HH:MM:SS] local-time prefixes.

    Returns (stdout, stderr, exit_code, status) with status in
    {success, failed, timeout}.
    """
    global _CURRENT_CONTAINER
    out_lines: list[str] = []
    err_lines: list[str] = []

    try:
        process = subprocess.Popen(
            docker_argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            errors="replace",
        )
    except OSError as exc:
        return "", f"failed to launch docker: {exc}", -1, "failed"

    _CURRENT_CONTAINER = container_name

    def _drain(stream, sink: list[str], file_path: Path, tag: str) -> None:
        with file_path.open("w", encoding="utf-8") as f:
            try:
                for raw in iter(stream.readline, ""):
                    line = raw.rstrip("\n")
                    sink.append(line)
                    stamp = time.strftime("%H:%M:%S")
                    f.write(f"[{stamp}] {line}\n")
                    f.flush()
                    print(f"{console_prefix}{tag} {line}", flush=True)
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

    t_out = threading.Thread(
        target=_drain, args=(process.stdout, out_lines, run_dir / "stdout.txt", ""),
        daemon=True,
    )
    t_err = threading.Thread(
        target=_drain, args=(process.stderr, err_lines, run_dir / "stderr.txt", "[err]"),
        daemon=True,
    )
    t_out.start()
    t_err.start()

    try:
        exit_code = process.wait(timeout=timeout_seconds)
        status = "success" if exit_code == 0 else "failed"
    except subprocess.TimeoutExpired:
        print(f"{console_prefix}TIMEOUT after {timeout_seconds:.0f}s — killing container "
              f"{container_name} (kills the whole in-container process tree)", flush=True)
        subprocess.run(["docker", "kill", container_name],
                       capture_output=True, text=True, timeout=60)
        try:
            exit_code = process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            exit_code = -1
        status = "timeout"

    t_out.join(timeout=10)
    t_err.join(timeout=10)
    _CURRENT_CONTAINER = None
    stdout = "\n".join(out_lines)
    stderr = "\n".join(err_lines)
    if status == "timeout":
        stderr += f"\n[bench] run killed after exceeding the {timeout_seconds:.0f}s timeout."
    return stdout, stderr, exit_code, status


def cleanup_checkpoints(train_out: Path, console_prefix: str) -> None:
    """Delete .pth checkpoints after the metric is parsed (disk is 95% full).

    log.txt (per-epoch JSONL from the trainer) and all stdout/stderr are kept —
    the audit trail lives in text, the weights are not needed for the control
    group and would cost ~150-350 MB per run.
    """
    freed = 0
    for ckpt in sorted(train_out.glob("*.pth")):
        try:
            freed += ckpt.stat().st_size
            ckpt.unlink()
        except OSError as exc:
            print(f"{console_prefix}[cleanup] could not delete {ckpt.name}: {exc}", flush=True)
    if freed:
        print(f"{console_prefix}[cleanup] deleted checkpoints, freed {freed / 1024**2:.0f} MB",
              flush=True)


# --------------------------------------------------------------------------
# Planning / estimation helpers
# --------------------------------------------------------------------------
def estimate_run_seconds(task: str, config: dict) -> float:
    per_epoch = ASSUMED_SEC_PER_EPOCH[task]
    batch = int(config.get("batch-size", 0))
    epochs = int(config.get("epochs", 0))
    sec = per_epoch.get(batch)
    if sec is None:  # nearest declared batch size, defensive only
        sec = per_epoch[min(per_epoch, key=lambda b: abs(b - batch))]
    return ASSUMED_STARTUP_SEC + epochs * sec


def dry_run(spec, args) -> None:
    """Print the exact deterministic sampling plan and its estimated cost."""
    task = spec.task_id
    print(f"# Deterministic sampling plan — task={task}, base_seed={args.base_seed}, "
          f"n_runs={args.n_runs}, epoch_cap={args.epoch_cap}")
    print(f"# Assumed sec/epoch by batch size: {ASSUMED_SEC_PER_EPOCH[task]} "
          f"(+{ASSUMED_STARTUP_SEC:.0f}s startup per run)")
    header = ["run", "seed"] + sorted(norm_flag(k) for k in spec.search_space) + ["capped", "est_min"]
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" for _ in header) + "|")
    total_sec = 0.0
    total_epochs = 0
    for i in range(args.n_runs):
        seed = args.base_seed + i
        sampled = sample_config(spec, seed)
        config, capped = effective_config(spec, sampled, args.epoch_cap)
        est = estimate_run_seconds(task, config)
        total_sec += est
        total_epochs += int(config["epochs"])
        row = [f"{i:03d}", str(seed)] + [str(config[k]) for k in sorted(config)] + [
            "yes" if capped else "no", f"{est / 60:.1f}"]
        print("| " + " | ".join(row) + " |")
    print(f"# TOTAL: {total_epochs} epochs, estimated {total_sec / 3600:.2f} h "
          f"({total_sec / 60:.0f} min) for {args.n_runs} runs")


# --------------------------------------------------------------------------
# Preflight
# --------------------------------------------------------------------------
def preflight(spec, args, weights_host: Path | None) -> list[str]:
    """Return a list of fatal problems (empty = good to go)."""
    problems: list[str] = []
    if weights_host is None:
        problems.append(
            "WRAF_WEIGHTS_PATH is not set. Every run needs --finetune <weights>; "
            "refusing to burn the night on 20 guaranteed failures. "
            "Set it, e.g. export WRAF_WEIGHTS_PATH="
            f"{PROJECT_ROOT}/_external/weights/wavesfm-v1p0.pth"
        )
    elif not weights_host.is_file():
        problems.append(f"WRAF_WEIGHTS_PATH points to a missing file: {weights_host}")
    h5 = spec.data.h5_abs()
    if not h5.is_file():
        problems.append(f"task dataset missing: {h5}")
    if not (TRAINER_SNAPSHOT / "main_finetune.py").is_file():
        problems.append(f"trainer snapshot missing: {TRAINER_SNAPSHOT}/main_finetune.py")
    if shutil.which("docker") is None:
        problems.append("docker CLI not found on PATH")
    else:
        probe = subprocess.run(["docker", "image", "inspect", DOCKER_IMAGE],
                               capture_output=True, text=True)
        if probe.returncode != 0:
            problems.append(f"docker image {DOCKER_IMAGE} not found")
    free = free_disk_gib(BENCH_DIR)
    if free < MIN_FREE_DISK_GIB:
        problems.append(f"only {free:.1f} GiB free on disk (< {MIN_FREE_DISK_GIB} GiB)")
    return problems


# --------------------------------------------------------------------------
# Main sweep
# --------------------------------------------------------------------------
def run_sweep(spec, args) -> int:
    task = spec.task_id
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_jsonl = output_dir / "runs.jsonl"

    weights_env = os.environ.get("WRAF_WEIGHTS_PATH") or None
    weights_host = Path(weights_env).resolve() if weights_env else None

    problems = preflight(spec, args, weights_host)
    if problems:
        print("=" * 72)
        print(f"FATAL — preflight failed for task '{task}'; no runs will be launched:")
        for p in problems:
            print(f"  ✗ {p}")
        print("=" * 72)
        return 2

    higher_is_better = spec.metric.higher_is_better
    metric_key = spec.metric.stdout_key
    best_value: float | None = None
    best_run = -1
    counts = {"success": 0, "failed": 0, "timeout": 0}
    cum_gpu_seconds = 0.0
    sweep_start = time.monotonic()

    print("=" * 72)
    print(f"RANDOM SEARCH — task={task} ({spec.display_name})")
    print(f"  n_runs={args.n_runs}  base_seed={args.base_seed}  epoch_cap={args.epoch_cap}  "
          f"timeout={args.timeout_seconds:.0f}s/run")
    # The trainer reports pca in PERCENT (0-100). Baselines are shown on that
    # scale (RUN_PLAN.md §9). Conversion is defensive: as of 2026-07-16
    # wraf/task_loader.py already normalizes baselines to percent at load time,
    # so fraction-scale values only appear under an older loader.
    print(f"  metric={metric_key} ({'higher' if higher_is_better else 'lower'} is better), "
          f"trainer-native percent scale (0-100)")
    print(f"  baselines (% scale): lp={_pct(spec.metric.baseline_lp):.1f} "
          f"ft={_pct(spec.metric.baseline_ft):.1f} "
          f"lora={_pct(spec.metric.baseline_lora):.1f}")
    print(f"  dataset={spec.data.h5_abs()}")
    print(f"  weights={weights_host}")
    print(f"  output={output_dir}")
    print("=" * 72, flush=True)

    for run_index in range(args.n_runs):
        run_tag = f"[{task}][run {run_index:02d}/{args.n_runs}]"
        console_prefix = f"[{task} run {run_index:03d}/{args.n_runs}] "
        run_dir = output_dir / f"run_{run_index:03d}"
        run_dir.mkdir(parents=True, exist_ok=True)

        # ---- per-run crash isolation: nothing inside may kill the sweep ----
        started_at = utc_now_iso()
        start_mono = time.monotonic()
        seed = args.base_seed + run_index
        status = "failed"
        error: str | None = None
        primary_value: float | None = None
        exit_code: int | None = None
        stdout_text, stderr_text = "", ""
        sampled: dict = {}
        config: dict = {}
        capped = False
        docker_argv: list[str] = []
        trainer_argv: list[str] = []
        gpu_peak_smi: int | None = None
        try:
            free = free_disk_gib(output_dir)
            if free < MIN_FREE_DISK_GIB:
                print(f"{run_tag} ABORTING SWEEP: only {free:.1f} GiB disk left "
                      f"(< {MIN_FREE_DISK_GIB} GiB). Refusing to fill the disk.", flush=True)
                break

            sampled = sample_config(spec, seed)
            config, capped = effective_config(spec, sampled, args.epoch_cap)

            container_name = f"wraf-bench-{task}-run{run_index:03d}-{os.getpid()}"
            subprocess.run(["docker", "rm", "-f", container_name],
                           capture_output=True, text=True)  # idempotent restart safety

            docker_argv, trainer_argv = build_commands(
                spec, config, seed, run_dir, weights_host, container_name)

            est_min = estimate_run_seconds(task, config) / 60
            print(f"\n{run_tag} seed={seed} config={json.dumps(config)}", flush=True)
            print(f"{run_tag} expected ~{est_min:.0f} min (assumption-based; "
                  f"hard timeout {args.timeout_seconds / 60:.0f} min)", flush=True)
            print(f"{run_tag} trainer command: {' '.join(trainer_argv)}", flush=True)
            print(f"{run_tag} docker command : {' '.join(docker_argv)}", flush=True)

            with GpuMemSampler() as sampler:
                stdout_text, stderr_text, exit_code, status = stream_execute(
                    docker_argv, container_name, run_dir, console_prefix,
                    args.timeout_seconds)
            gpu_peak_smi = sampler.peak_mb

            if status == "success":
                primary_value = results_parser.parse_result(
                    stdout_text, stderr_text, stdout_key=metric_key)
                if primary_value is None:
                    status = "failed"
                    error = "no parseable metric despite clean exit"
            elif status == "failed":
                error = f"non-zero exit code {exit_code}"
            elif status == "timeout":
                error = f"exceeded {args.timeout_seconds:.0f}s timeout; container killed"

            cleanup_checkpoints(run_dir / "train_out", console_prefix)
        except Exception as exc:  # noqa: BLE001 — sweep must survive anything
            status = "failed"
            error = f"benchmark-side exception: {type(exc).__name__}: {exc}"
            print(f"{run_tag} BENCHMARK-SIDE EXCEPTION (run recorded as failed, "
                  f"sweep continues): {error}", flush=True)

        duration = time.monotonic() - start_mono
        cum_gpu_seconds += duration
        finished_at = utc_now_iso()

        if status == "success" and primary_value is not None:
            counts["success"] += 1
            if best_value is None or (
                    primary_value > best_value if higher_is_better
                    else primary_value < best_value):
                best_value = primary_value
                best_run = run_index
        else:
            counts[status] += 1

        record = {
            "run_index": run_index,
            "task": task,
            "seed": seed,
            "sampled_config": sampled,
            "epoch_capped": capped,
            "status": status,
            "primary_value": primary_value,
            "metric_name": metric_key,
            "metric_scale": "percent (0-100, trainer-native; YAML baselines are fractions)",
            "command": trainer_argv,
            "docker_command": docker_argv,
            "effective_config": config,
            "exit_code": exit_code,
            "duration_seconds": round(duration, 2),
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
            "gpu_mem_peak_mb": None,  # torch not importable on host; see warning at startup
            "gpu_mem_used_peak_mb_smi": gpu_peak_smi,
            "stdout_tail": stdout_text[-800:],
            "stderr_tail": stderr_text[-800:],
            "error": error,
        }
        append_jsonl(runs_jsonl, record)

        config_payload = dict(config)
        config_payload["_seed"] = seed
        config_payload["_epoch_capped"] = capped
        (run_dir / "config.json").write_text(
            json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")

        best_txt = ("none yet" if best_value is None
                    else f"run {best_run:02d}, {metric_key}={best_value:.4f}")
        if status == "success":
            value_txt = f"{metric_key}={primary_value:.4f}"
        else:
            value_txt = f"reason={error}"
        print(f"{run_tag} status={status:<8} {value_txt}  "
              f"(best so far: {best_txt})  dur={duration:.1f}s  "
              f"cum_gpu_hours={cum_gpu_seconds / 3600:.2f}", flush=True)

    wall = time.monotonic() - sweep_start
    print("\n" + "=" * 72)
    print(f"SWEEP COMPLETE — task={task}")
    print(f"  runs: {counts['success']} success / {counts['failed']} failed / "
          f"{counts['timeout']} timeout (of {args.n_runs} planned)")
    if best_value is not None:
        print(f"  best {metric_key} = {best_value:.4f} (run {best_run:03d})  "
              f"[LoRA baseline on the same % scale: {_pct(spec.metric.baseline_lora):.1f}]")
    else:
        print(f"  best {metric_key} = NONE — no successful runs")
    print(f"  total wall-clock: {wall / 3600:.2f} h  |  "
          f"cumulative GPU-hours: {cum_gpu_seconds / 3600:.2f}")
    print(f"  ledger: {runs_jsonl}")
    print("=" * 72, flush=True)
    return 0 if counts["success"] > 0 else 1


def _install_signal_handlers() -> None:
    def _handler(signum, frame):  # noqa: ARG001
        name = _CURRENT_CONTAINER
        if name:
            print(f"\n[bench] caught signal {signum}; killing container {name}", flush=True)
            subprocess.run(["docker", "kill", name], capture_output=True, text=True)
        sys.exit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True, help="task_id from wraf/tasks/*.yaml (rml | rfs)")
    parser.add_argument("--n-runs", type=int, default=20)
    parser.add_argument("--epoch-cap", type=int, default=None,
                        help="clamp sampled 'epochs' to this value (None = uncapped)")
    parser.add_argument("--timeout-seconds", type=float, required=True,
                        help="hard per-run timeout; on expiry the container is killed")
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the deterministic sampling plan and exit (no docker)")
    args = parser.parse_args()

    spec = task_loader.load_task(args.task)

    if args.dry_run:
        dry_run(spec, args)
        return 0

    print("[bench] note: torch is not importable in this host process, so "
          "gpu_mem_peak_mb is recorded as null; gpu_mem_used_peak_mb_smi "
          "(whole-GPU, via nvidia-smi sampling) is recorded instead.", flush=True)
    _install_signal_handlers()
    return run_sweep(spec, args)


if __name__ == "__main__":
    sys.exit(main())
