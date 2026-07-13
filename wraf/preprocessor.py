"""One-shot dataset preprocessing wrapper.

Thin, read-only wrapper around a task's preprocessing script (declared in the
task YAML as ``data.preprocess_script``). WRAF never edits the target repo's
source; it only shells out to it. The dataset is materialized exactly once, at
startup, if the preprocessed output is missing.

The output is written atomically: the underlying script writes to a temporary
sibling path, and only on success is it ``os.replace``-d into the final path,
so a crashed or interrupted run can never leave a half-written dataset behind.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path


class PreprocessingError(RuntimeError):
    """Raised when dataset preprocessing fails or produces no output."""


class DatasetPreprocessor:
    """Generate ``output_path`` from ``data_path`` via a task's script, once, atomically."""

    def __init__(
        self,
        repo_path: str | Path,
        script_path: str | Path,
        data_path: str | Path,
        output_path: str | Path,
        extra_args: dict | None = None,
        heartbeat_seconds: float = 10.0,
    ) -> None:
        self.repo_path = Path(repo_path)
        self.script = self.repo_path / script_path
        self.data_path = Path(data_path)
        self.output_path = Path(output_path)
        self.extra_args = dict(extra_args or {})
        self.heartbeat_seconds = float(heartbeat_seconds)

    def is_ready(self) -> bool:
        """True if the preprocessed dataset already exists and is non-empty."""
        try:
            return self.output_path.is_file() and self.output_path.stat().st_size > 0
        except OSError:
            return False

    def run(self) -> Path:
        """Run preprocessing once and atomically publish the output."""
        if not self.output_path.name:
            raise PreprocessingError("output path is not set; cannot preprocess.")
        if not self.script.is_file():
            raise PreprocessingError(f"Preprocessing script not found: {self.script}")
        if not self.data_path.name or not self.data_path.exists():
            raise PreprocessingError(f"Raw data path does not exist: {self.data_path}")

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.output_path.with_name(f"{self.output_path.name}.tmp.{os.getpid()}")
        if tmp.exists():
            tmp.unlink()

        command = [
            sys.executable,
            str(self.script),
            "--data-path", str(self.data_path),
            "--output", str(tmp),
        ]
        for key, value in self.extra_args.items():
            flag = f"--{str(key).strip().lstrip('-')}"
            if isinstance(value, bool):
                if value:
                    command.append(flag)
            else:
                command += [flag, str(value)]
        print(f"[prep] preprocessing dataset from {self.data_path}")
        print(f"[prep] launching: {' '.join(command)}")

        stop = threading.Event()
        heartbeat = threading.Thread(target=self._heartbeat, args=(stop,), daemon=True)
        heartbeat.start()
        try:
            completed = subprocess.run(
                command,
                cwd=self.repo_path,
                capture_output=True,
                text=True,
            )
        finally:
            stop.set()
            heartbeat.join(timeout=1.0)

        if completed.returncode != 0:
            if tmp.exists():
                tmp.unlink()
            tail = (completed.stderr or completed.stdout or "")[-4000:]
            raise PreprocessingError(
                f"Preprocessing failed (exit {completed.returncode}).\n{tail}"
            )
        if not tmp.exists() or tmp.stat().st_size == 0:
            if tmp.exists():
                tmp.unlink()
            raise PreprocessingError("Preprocessing finished but produced no output file.")

        os.replace(tmp, self.output_path)  # atomic publish
        size_mb = self.output_path.stat().st_size / 1e6
        print(f"[prep] wrote {self.output_path} ({size_mb:.1f} MB)")
        return self.output_path

    # ------------------ internals ------------------
    def _heartbeat(self, stop: threading.Event) -> None:
        elapsed = 0.0
        while not stop.wait(self.heartbeat_seconds):
            elapsed += self.heartbeat_seconds
            print(f"[prep] still preprocessing... ({int(elapsed)}s elapsed)")
