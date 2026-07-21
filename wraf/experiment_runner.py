from __future__ import annotations

import json
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from .hypothesis_engine import Hypothesis
from .repo_analyst import RepoProfile
from .results_parser import collect_metrics, parse_result
from .task_loader import TaskSpec
from .utils import atomic_write_json, atomic_write_text, env_optional, env_str

# Trainer flags WRAF always controls — hypotheses may never change these.
# Task-specific fixed flags (model, adapter regime, ...) come from the task
# YAML's model.fixed_cli and are merged in at command-build time.
_FIXED_FLAGS = frozenset(
    {
        "task", "train-data", "val-data", "val-split", "output-dir",
        "finetune", "resume", "download-pretrained", "hf-repo", "hf-file",
        "seed", "device",
    }
)
# Base set of trainer flags the hypothesis engine may tune. At command-build
# time this is unioned with the task's search_space and tunable_defaults keys,
# so a task YAML can introduce a new tunable flag with no code edit.
_TUNABLE_FLAGS = frozenset(
    {
        "lora-rank", "lora-alpha", "lr", "blr", "epochs", "batch-size",
        "accum-steps", "weight-decay", "layer-decay", "min-lr", "warmup-epochs",
        "smoothing", "max-grad-norm", "class-weights", "frozen-blocks",
    }
)


def _norm_flag(flag: object) -> str:
    return str(flag).strip().lstrip("-").replace("_", "-")


@dataclass
class RunResult:
    run_id: str
    hypothesis_id: str
    branch: str
    status: Literal["success", "failed", "timeout"]
    stdout: str
    stderr: str
    exit_code: int
    duration_seconds: float
    metrics: dict[str, float]
    primary_value: float | None

    def to_dict(self) -> dict:
        return asdict(self)


class ExperimentRunner:
    """Runs training on an approved hypothesis branch and captures results."""

    def __init__(
        self, repo_profile: RepoProfile, workspace: str | Path, task_spec: TaskSpec | None = None
    ) -> None:
        self.repo_profile = repo_profile
        self.repo_path = Path(repo_profile.repo_path)
        self.workspace = Path(workspace)
        self.task_spec = task_spec
        self.timeout_seconds = float(env_str("WRAF_TRAIN_TIMEOUT", "3600"))

    def run(self, hypothesis: Hypothesis, branch: str, run_id: str) -> RunResult:
        run_dir = self.workspace / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        self._checkout(branch)
        command = self._build_command(run_dir, hypothesis)
        print(f"[run] launching: {' '.join(command)} (timeout={self.timeout_seconds:.0f}s)")

        start = time.time()
        stdout, stderr, exit_code, status = self._stream_execute(command)

        duration = time.time() - start
        metrics = self._parse_metrics(stdout, stderr, run_dir)
        primary_value = metrics.get(self.repo_profile.primary_metric)
        if primary_value is not None:
            print(f"[metric] \u2713 {self.repo_profile.primary_metric} = {primary_value}")
        if status == "success" and primary_value is None:
            status = "failed"
            print(
                "[run] run exited cleanly but no "
                f"'{self.repo_profile.primary_metric}' metric was parseable; "
                "downgrading status to failed."
            )
            print("[run] stdout tail for debugging:\n" + (stdout or "")[-2000:])

        result = RunResult(
            run_id=run_id,
            hypothesis_id=hypothesis.id,
            branch=branch,
            status=status,
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            duration_seconds=duration,
            metrics=metrics,
            primary_value=primary_value,
        )
        self._write_artifacts(run_dir, result)
        print(
            f"[run] {status} exit={exit_code} duration={duration:.1f}s "
            f"{self.repo_profile.primary_metric}={primary_value}"
        )
        return result

    # ------------------ internals ------------------
    def _stream_execute(
        self, command: list[str]
    ) -> tuple[str, str, int, Literal["success", "failed", "timeout"]]:
        """Run training, streaming stdout/stderr line-by-line for live logs.

        Every line is echoed with a ``[train:out]``/``[train:err]`` tag so the
        LogBus tee republishes it to the live monitor in real time, while the
        full stdout/stderr are still captured into strings for metric parsing
        and run artifacts (preserving the previous RunResult contract).
        """
        out_lines: list[str] = []
        err_lines: list[str] = []
        try:
            process = subprocess.Popen(
                command,
                cwd=self.repo_path,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            return "", f"failed to launch training: {exc}", -1, "failed"

        def _drain(stream, sink: list[str], tag: str) -> None:
            try:
                for raw in iter(stream.readline, ""):
                    line = raw.rstrip("\n")
                    sink.append(line)
                    print(f"{tag} {line}")
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        t_out = threading.Thread(
            target=_drain, args=(process.stdout, out_lines, "[train:out]"), daemon=True
        )
        t_err = threading.Thread(
            target=_drain, args=(process.stderr, err_lines, "[train:err]"), daemon=True
        )
        t_out.start()
        t_err.start()

        status: Literal["success", "failed", "timeout"]
        try:
            exit_code = process.wait(timeout=self.timeout_seconds)
            status = "success" if exit_code == 0 else "failed"
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=10)
            except Exception:
                pass
            exit_code = -1
            status = "timeout"
            print("[run] training timed out")

        t_out.join(timeout=5)
        t_err.join(timeout=5)
        stdout = "\n".join(out_lines)
        stderr = "\n".join(err_lines)
        if status == "timeout":
            stderr += "\n[run] training timed out."
        return stdout, stderr, exit_code, status

    def _checkout(self, branch: str) -> None:
        try:
            subprocess.run(
                ["git", "checkout", branch],
                cwd=self.repo_path,
                capture_output=True,
                text=True,
                check=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"[run] warning: could not checkout {branch}: {exc}")

    def _build_command(self, run_dir: Path, hypothesis: Hypothesis | None = None) -> list[str]:
        if self.task_spec is not None:
            return self._build_task_command(run_dir, hypothesis, self.task_spec)

        override = env_optional("WRAF_TRAIN_CMD")
        base = shlex.split(override) if override else list(self.repo_profile.train_command)
        if not base:
            base = [sys.executable, "main_finetune.py"]
        if base and base[0] in {"python", "python3"}:
            base[0] = sys.executable

        extra_raw = env_optional("WRAF_EXTRA_TRAIN_ARGS") or ""
        extra = shlex.split(extra_raw)

        command = base + extra
        output_arg = self.repo_profile.output_dir_arg
        if output_arg and output_arg not in command:
            command += [output_arg, str(run_dir)]
        return command

    def _build_task_command(
        self, run_dir: Path, hypothesis: Hypothesis | None, spec: TaskSpec
    ) -> list[str]:
        """Build the fine-tuning command for a YAML-defined task.

        Fixed flags (task, dataset, checkpoint, seed, plus the task YAML's
        model.fixed_cli) are never altered by hypotheses. Hypothesis-proposed
        hyperparameters overlay the task's tunable defaults and are whitelisted
        against _TUNABLE_FLAGS.
        """
        override = env_optional("WRAF_TRAIN_CMD")
        base = shlex.split(override) if override else ["python", "main_finetune.py"]
        if base and base[0] in {"python", "python3"}:
            base[0] = sys.executable

        fixed = [
            "--task", spec.trainer_task or spec.task_id,
            "--train-data", str(spec.data.h5_abs()),
            "--val-split", env_str("WRAF_VAL_SPLIT", "0.2"),
            "--output-dir", str(run_dir),
            "--finetune", env_str("WRAF_WEIGHTS_PATH", ""),
            "--seed", env_str("WRAF_SEED", "42"),
        ]
        for key, value in spec.model.fixed_cli.items():
            fixed += self._render_flag(str(key).strip().lstrip("-"), value)
        device = env_optional("WRAF_DEVICE")
        if device:
            fixed += ["--device", device]

        # The static allowlist is a safety gate, not a source of values; the
        # task's fixed CLI keys are merged in so it stays accurate per task.
        fixed_flags = _FIXED_FLAGS | {_norm_flag(k) for k in spec.model.fixed_cli}
        # Tunables: static base ∪ the task's own search space / defaults, so a
        # task YAML can introduce a new tunable flag with no code edit.
        tunable_flags = (
            _TUNABLE_FLAGS
            | {_norm_flag(k) for k in spec.search_space}
            | {_norm_flag(k) for k in spec.model.tunable_defaults}
        )
        # The blacklist is enforced in code, not just prompted.
        blacklisted = {_norm_flag(k) for k in spec.blacklisted_flags}

        # Flags the coding agent implemented on THIS branch this cycle. They are
        # legitimate by construction (just committed here), so they bypass the
        # static tunable whitelist below — otherwise a freshly-implemented code
        # change would be silently dropped and never reach the trainer.
        coding_flags = {
            _norm_flag(k): (v if isinstance(v, str) else "")
            for k, v in (getattr(hypothesis, "coding_agent_flags", None) or {}).items()
        }

        # Task-defined tunable defaults; hypothesis hyperparameters overlay these.
        tunables: dict[str, object] = {
            _norm_flag(k): v for k, v in spec.model.tunable_defaults.items()
        }
        proposed = dict(getattr(hypothesis, "hyperparameters", None) or {})
        for raw_key, value in proposed.items():
            key = _norm_flag(raw_key)
            if key in blacklisted:
                print(f"[run] WARNING: rejecting blacklisted flag proposed as hyperparameter: --{key}")
                continue
            if key in fixed_flags:
                print(f"[run] ignoring fixed flag proposed as hyperparameter: --{key}")
                continue
            if key not in tunable_flags and key not in coding_flags:
                print(f"[run] ignoring unknown hyperparameter: --{key}")
                continue
            tunables[key] = value

        flags: list[str] = list(fixed)
        for key, value in tunables.items():
            if key in blacklisted:
                print(f"[run] WARNING: dropping blacklisted flag from tunables: --{key}")
                continue
            flags += self._render_flag(key, value)

        # Enable any coding-agent flag the hypothesis did NOT already assign a
        # value to. The coding agent's convention is "default off, gate the flag",
        # so a bare flag turns on a store_true gate (e.g. --focal-loss, with its
        # own parameter defaults). A value-gated flag needs the hypothesis to
        # supply the value (handled in the tunables loop above); passed bare it
        # would fail loudly rather than silently no-op — a visible failure, not a
        # duplicate result.
        for key, desc in coding_flags.items():
            if key in blacklisted:
                print(f"[run] WARNING: coding-agent flag --{key} is blacklisted; not enabling")
                continue
            if key in tunables:
                print(
                    f"[run] enabling coding-agent flag --{key}={tunables[key]} "
                    "(implemented this run, not in search space)"
                )
                continue
            flags += [f"--{key}"]
            hint = f" — {desc}" if desc else ""
            print(
                f"[run] enabling coding-agent flag --{key} "
                f"(implemented this run, not in search space){hint}"
            )

        extra = shlex.split(env_optional("WRAF_EXTRA_TRAIN_ARGS") or "")
        return base + flags + extra

    @staticmethod
    def _render_flag(key: str, value: object) -> list[str]:
        if isinstance(value, bool):
            return [f"--{key}"] if value else []
        text = str(value).strip()
        if text == "" or text.lower() == "true":
            return [f"--{key}"]
        if text.lower() == "false":
            return []
        return [f"--{key}", text]

    def _parse_metrics(self, stdout: str, stderr: str, run_dir: Path) -> dict[str, float]:
        metrics = collect_metrics(stdout, stderr)
        metrics.update(self._parse_log_file(run_dir))
        name = self.repo_profile.primary_metric
        stdout_key = self.task_spec.metric.stdout_key if self.task_spec is not None else None
        primary = parse_result(stdout, stderr, stdout_key=stdout_key)
        if primary is not None:
            metrics[name] = primary
        elif name not in metrics:
            aliases = (stdout_key,) if stdout_key else ("accuracy",)
            for alias in aliases:
                if alias in metrics:
                    metrics[name] = metrics[alias]
                    break
        return metrics

    def _parse_log_file(self, run_dir: Path) -> dict[str, float]:
        log_rel = self.repo_profile.metric_log_relpath or "log.txt"
        candidates = [run_dir / log_rel, run_dir / "log.txt"]
        for candidate in candidates:
            if not candidate.exists():
                continue
            lines = [l for l in candidate.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
            if not lines:
                continue
            try:
                last = json.loads(lines[-1])
            except json.JSONDecodeError:
                continue
            extracted: dict[str, float] = {}
            val = last.get("val")
            if isinstance(val, dict):
                for key, value in val.items():
                    if isinstance(value, (int, float)):
                        extracted[key] = float(value)
            best_metric = last.get("best_metric")
            best_key = last.get("best_key")
            if isinstance(best_metric, (int, float)) and isinstance(best_key, str):
                extracted[best_key] = float(best_metric)
            return extracted
        return {}

    def _write_artifacts(self, run_dir: Path, result: RunResult) -> None:
        atomic_write_text(run_dir / "stdout.txt", result.stdout)
        atomic_write_text(run_dir / "stderr.txt", result.stderr)
        payload = result.to_dict()
        payload.pop("stdout", None)
        payload.pop("stderr", None)
        atomic_write_json(run_dir / "result.json", payload)
