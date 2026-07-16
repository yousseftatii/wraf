from __future__ import annotations

import argparse
import os
import shutil
import threading
import time
import webbrowser
from pathlib import Path

from wraf.isolation_check import run_isolation_check
from wraf.log_bus import BUS, install_stdout_tee
from wraf.orchestrator import Orchestrator, WRAFConfig
from wraf.preprocessor import DatasetPreprocessor, PreprocessingError
from wraf.task_loader import TaskSpec, list_available_tasks, load_task
from wraf.utils import env_bool, env_optional, env_str
from wraf.web_ui import UIState, serve_in_thread


def _env_int(name: str) -> int | None:
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else None


def _env_float(name: str) -> float | None:
    value = os.environ.get(name)
    return float(value) if value not in (None, "") else None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WRAF — wireless research agent framework.")
    tasks = list_available_tasks()
    p.add_argument(
        "--task",
        default=None,
        choices=tasks or None,
        help="Task to optimize, one of the YAML-defined tasks in wraf/tasks/ "
        f"({', '.join(tasks) or 'none found'}). Omit for generic (task-free) mode.",
    )
    p.add_argument(
        "--mode",
        default=None,
        choices=["autopilot", "chat"],
        help="Run mode; overrides WRAF_MODE. Omit to choose in the web UI.",
    )
    p.add_argument("--repo-path", default=env_optional("WRAF_REPO_PATH"), help="Path to the foundation model repo (read-only source).")
    p.add_argument("--workspace", default=env_str("WRAF_WORKSPACE", "./wraf_workspace"), help="Root output directory.")
    p.add_argument("--max-cycles", type=int, default=_env_int("WRAF_MAX_CYCLES"), help="Stop after this many cycles.")
    p.add_argument("--target-metric", type=float, default=_env_float("WRAF_TARGET_METRIC"), help="Stop when best primary metric reaches this value.")
    p.add_argument("--max-hours", type=float, default=_env_float("WRAF_MAX_HOURS"), help="Stop after this many wall-clock hours.")
    p.add_argument(
        "--max-training-gpu-hours",
        type=float,
        default=_env_float("WRAF_MAX_TRAINING_GPU_HOURS"),
        help="Stop once cumulative training-subprocess time reaches this many "
        "hours (GPU time only — excludes LLM calls, search, git, idle). "
        "Comparable to the random-search benchmark's GPU-hours.",
    )
    p.add_argument("--n-hypotheses", type=int, default=_env_int("WRAF_N_HYPOTHESES") or 3, help="Hypotheses proposed per batch.")
    p.add_argument("--no-merge-winners", action="store_false", dest="merge_winners", help="Do not merge winning branches.")
    p.add_argument("--keep-losing-branches", action="store_true", help="Keep branches that do not beat baseline.")
    p.add_argument("--no-baseline", action="store_false", dest="measure_baseline", help="Skip baseline measurement step.")
    p.add_argument("--re-analyze", action="store_true", help="Force re-analysis of the repo (ignore cache).")
    p.add_argument(
        "--auto-approve",
        action="store_true",
        help="Headless autopilot: approve each generated hypothesis without the "
        "UI gate. Off by default; chat mode is unaffected.",
    )
    args = p.parse_args()
    if not args.repo_path:
        p.error("A repo path is required (pass --repo-path or set WRAF_REPO_PATH).")
    return args


def _ensure_dataset_ready(repo_path: str, spec: TaskSpec | None) -> None:
    """Preprocess the task's dataset once, if the task needs it and it's missing."""
    if spec is None:
        return
    check = spec.data.check_abs()
    if not spec.data.preprocess_script:
        # Dataset is pre-built (e.g. supplied directly by the target repo's
        # maintainer) — nothing to run, just confirm the file is really there.
        if not (check.is_file() and check.stat().st_size > 0):
            raise SystemExit(
                f"[wraf] FATAL: {spec.task_id} dataset is pre-built (no preprocess_script) "
                f"but {check} is missing or empty."
            )
        print(f"[wraf] {spec.display_name} dataset is pre-built; skipping preprocessing")
        return
    output = spec.data.h5_abs()
    # Raw data location: the task YAML is authoritative; the env var is an override.
    raw = env_str("WRAF_RAW_DATA_PATH", "") or str(spec.data.raw_abs() or "")

    # A preprocess_script may live in the WRAF project (a WRAF-side adapter for a
    # dataset the target repo's own scripts can't consume) or in the target repo.
    # Prefer a project-relative script when it resolves to a real file; otherwise
    # fall back to the repo-relative path DatasetPreprocessor joins to repo_path.
    from wraf.task_loader import resolve_path

    script_candidate = resolve_path(spec.data.preprocess_script)
    script_path = (
        str(script_candidate) if script_candidate.is_file() else spec.data.preprocess_script
    )

    prep = DatasetPreprocessor(
        repo_path=repo_path,
        script_path=script_path,
        data_path=raw,
        output_path=output,
        extra_args=spec.data.preprocess_args,
    )
    if (check.is_file() and check.stat().st_size > 0) or prep.is_ready():
        print(f"[wraf] {spec.display_name} dataset ready")
        return

    print(f"[wraf] {spec.display_name} dataset missing at {output}; preprocessing now (one-time)...")
    try:
        produced = prep.run()
    except PreprocessingError as exc:
        raise SystemExit(f"[wraf] FATAL: {spec.task_id} preprocessing failed: {exc}")
    if not prep.is_ready():
        raise SystemExit(
            f"[wraf] FATAL: preprocessing reported success but {produced} is missing/empty."
        )
    print(f"[wraf] {spec.display_name} dataset is ready at {produced}")


def _banner(repo_path: str, profile, ui_url: str, config: WRAFConfig, mode: str = "") -> None:
    model = env_str("WRAF_OLLAMA_MODEL", "gpt-oss:120b")
    baseline = "not yet measured" if profile.baseline_result is None else f"{profile.baseline_result:.4f}"
    direction = "higher is better" if profile.higher_is_better else "lower is better"
    if not mode:
        mode = env_str("WRAF_MODE", "autopilot")
    stops = []
    if config.max_cycles is not None:
        stops.append(f"max_cycles={config.max_cycles}")
    if config.target_metric_value is not None:
        stops.append(f"target={config.target_metric_value}")
    if config.max_wall_time_seconds is not None:
        stops.append(f"max_hours={config.max_wall_time_seconds / 3600:.2f}")
    if config.max_training_gpu_hours is not None:
        stops.append(f"max_training_gpu_hours={config.max_training_gpu_hours:g}")
    print("=" * 68)
    print("WRAF — Wireless Research Agent Framework")
    print("=" * 68)
    print(f"  repo path       : {repo_path}")
    print(f"  mode            : {mode}")
    print(f"  primary metric  : {profile.primary_metric} ({direction})")
    print(f"  baseline        : {baseline}")
    print(f"  stopping        : {', '.join(stops)}")
    print(f"  LLM model       : {model}")
    print(f"  web UI          : {ui_url}")
    print("=" * 68)


def main() -> None:
    try:
        from dotenv import load_dotenv

        if load_dotenv():
            print("[wraf] loaded configuration from .env")
    except ImportError:
        pass

    args = parse_args()
    os.environ["WRAF_REPO_PATH"] = str(Path(args.repo_path).resolve())
    os.environ["WRAF_WORKSPACE"] = str(Path(args.workspace).resolve())

    task_spec = load_task(args.task) if args.task else None
    if task_spec is not None:
        print(f"[wraf] task: {task_spec.task_id} — {task_spec.display_name}")

    # Mode: explicit non-empty invalid value → fail fast immediately.
    # Empty (unset) is fine — the UI selection screen handles it.
    mode = (args.mode or env_str("WRAF_MODE", "")).strip().lower()
    if mode and mode not in ("autopilot", "chat"):
        raise SystemExit(
            f"[wraf] FATAL: WRAF_MODE must be 'autopilot' or 'chat' (got {mode!r}). "
            "Fix it in your environment or .env."
        )

    # Structured logging: tee stdout/stderr into the LogBus and mirror to wraf.log (JSONL).
    workspace_dir = Path(os.environ["WRAF_WORKSPACE"])
    try:
        workspace_dir.mkdir(parents=True, exist_ok=True)
        BUS.set_logfile(workspace_dir / "wraf.log")
    except OSError as exc:
        print(f"[wraf] WARNING: could not open log file in workspace: {exc}")
    install_stdout_tee()

    if shutil.which("git") is None:
        print("[wraf] WARNING: git is not installed or not on PATH.")
        print("[wraf]   WRAF needs git to create isolated experiment branches and merge winners.")
        print("[wraf]   Install Git for Windows:  winget install --id Git.Git -e")
        print("[wraf]   Then open a new terminal and re-run. (Hypotheses are still proposed without it.)")

    # Portability/isolation gate — verifies the environment before doing any work.
    run_isolation_check()

    _ensure_dataset_ready(os.environ["WRAF_REPO_PATH"], task_spec)

    # Index the repo code into ChromaDB in a background thread so the UI can
    # start immediately while the (potentially slow) embedding runs silently.
    def _index_repo_background() -> None:
        try:
            from wraf.repo_indexer import index_repo
            index_repo(os.environ["WRAF_REPO_PATH"])
        except Exception as exc:
            print(f"[wraf] repo index failed (non-fatal, RAG will degrade gracefully): {exc}")

    threading.Thread(target=_index_repo_background, daemon=True, name="wraf-indexer").start()

    # Start the UI server before mode is known so the selection screen can appear.
    ui_state = UIState()
    if mode:
        ui_state.set_mode(mode)  # pre-configured; skip the splash screen
    host = env_str("WRAF_UI_HOST", "0.0.0.0")
    port = int(env_str("WRAF_UI_PORT", "7860"))
    serve_in_thread(ui_state, host, port, task_spec=task_spec)
    display_host = "localhost" if host in ("0.0.0.0", "127.0.0.1", "") else host
    ui_url = f"http://{display_host}:{port}"
    if env_bool("WRAF_OPEN_BROWSER", True):
        try:
            webbrowser.open(ui_url)
        except Exception:
            pass

    # If mode was not pre-configured, block until the user picks one in the UI.
    mode_cfg: dict = {}
    if not mode:
        print(f"[wraf] No mode set — open {ui_url} to choose autopilot or chat.")
        mode, mode_cfg = ui_state.wait_for_mode_selection()
        print(f"[wraf] Mode selected: {mode}")

    # Resolve stopping conditions (autopilot only).
    max_cycles = args.max_cycles
    if mode == "autopilot":
        if max_cycles is None and args.target_metric is None and args.max_hours is None:
            # Use value from the selection-screen form, defaulting to 5 cycles.
            max_cycles = int(mode_cfg.get("max_cycles") or 5)
            print(f"[wraf] Autopilot: max_cycles={max_cycles}")
    else:
        max_cycles = args.max_cycles  # chat mode: keep None (no loop limit)

    config = WRAFConfig(
        max_cycles=max_cycles,
        target_metric_value=args.target_metric,
        max_wall_time_seconds=(args.max_hours * 3600 if args.max_hours is not None else None),
        n_hypotheses_per_batch=args.n_hypotheses,
        merge_winners=args.merge_winners,
        keep_losing_branches=args.keep_losing_branches,
        measure_baseline=args.measure_baseline,
        re_analyze=args.re_analyze,
        auto_approve=args.auto_approve,
        max_training_gpu_hours=args.max_training_gpu_hours,
    )

    orchestrator = Orchestrator(
        repo_path=os.environ["WRAF_REPO_PATH"],
        workspace=os.environ["WRAF_WORKSPACE"],
        config=config,
        ui_state=ui_state,
        mode=mode,
        task_spec=task_spec,
    )
    profile = orchestrator.setup()
    _banner(os.environ["WRAF_REPO_PATH"], profile, ui_url, config, mode=mode)

    # ---- supervisor loop: run mode in a background thread, restart on toggle ----
    def _run_loop(current_mode: str) -> None:
        ui_state.clear_stop()
        ui_state.set_mode(current_mode)
        orchestrator.mode = current_mode
        if current_mode == "chat":
            orchestrator.run_chat_mode()
        else:
            orchestrator.run()

    worker: threading.Thread | None = None
    current_mode = mode

    while True:
        # Start or restart the orchestrator loop in a daemon thread.
        ui_state.clear_stop()
        ui_state.set_mode(current_mode)
        orchestrator.mode = current_mode
        print(f"[wraf] starting {current_mode} loop")
        worker = threading.Thread(
            target=_run_loop,
            args=(current_mode,),
            daemon=True,
            name=f"wraf-{current_mode}",
        )
        worker.start()

        # Main thread polls for a mode-switch request while the worker runs.
        while worker.is_alive():
            pending = ui_state.consume_pending_mode()
            if pending and pending != current_mode:
                print(f"[wraf] switching {current_mode} → {pending}")
                ui_state.request_mode_switch(pending)  # set stop flag
                worker.join(timeout=90)  # wait up to 90s for clean exit
                current_mode = pending
                break
            time.sleep(0.5)
        else:
            # Worker exited naturally (autopilot hit max_cycles, etc.).
            # Check if a toggle was requested right at exit.
            pending = ui_state.consume_pending_mode()
            if pending and pending != current_mode:
                current_mode = pending
                continue
            break  # nothing more to do


if __name__ == "__main__":
    main()
