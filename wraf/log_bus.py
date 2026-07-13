"""In-process structured log bus for real-time WRAF observability.

Design goals (surgical, additive — existing ``print('[tag] ...')`` calls stay):
  * A stdout/stderr **tee** captures every line any module already prints and
    republishes it as a structured event. No module needs to change to be seen.
  * Modules that have richer payloads (full LLM prompts/responses, training
    stdout) may also call :func:`emit` directly for structured, multi-line msgs.
  * Every event fans out to (a) live SSE subscribers and (b) a JSONL file under
    the workspace, written with line-atomic appends.

The bus is thread-safe: modules emit from worker threads while the FastAPI/SSE
endpoint drains a per-subscriber ``queue.Queue`` from the asyncio event loop.
"""

from __future__ import annotations

import datetime
import json
import queue
import re
import sys
import threading
from collections import deque
from pathlib import Path
from typing import Optional

# ---- tag -> canonical module name ------------------------------------------
_MODULE_BY_TAG = {
    "llm": "llm",
    "run": "runner",
    "train": "runner",
    "train:out": "runner",
    "train:err": "runner",
    "hypo": "hypothesis_engine",
    "chat": "chat",
    "orch": "orchestrator",
    "git": "branch",
    "branch": "branch",
    "code": "code",
    "memory": "memory",
    "repo": "repo_analyst",
    "parser": "parser",
    "metric": "parser",
    "search": "search",
    "ui": "ui",
    "prep": "preprocessor",
    "report": "report",
    "wraf": "system",
    "iso": "isolation",
}

# ---- coarse level inference from message text ------------------------------
_LEVEL_PATTERNS = (
    ("ERROR", re.compile(r"\b(error|errno|traceback|exception|fatal|failed|could not|cannot|crash|denied)\b", re.IGNORECASE)),
    ("WARN", re.compile(r"\b(warn|warning|timed out|timeout|skipp?ing|deprecat|missing|retry)\b", re.IGNORECASE)),
)

_TAG_RE = re.compile(r"^\s*\[([a-zA-Z0-9_:.\-]+)\]")

# Valid SSE/UI levels.
_LEVELS = {"DEBUG", "INFO", "WARN", "ERROR"}


def classify(line: str) -> tuple[str, str]:
    """Infer ``(module, level)`` from a raw printed log line."""
    module = "system"
    level = "INFO"
    match = _TAG_RE.match(line)
    if match:
        tag = match.group(1).lower()
        module = _MODULE_BY_TAG.get(tag) or _MODULE_BY_TAG.get(tag.split(":", 1)[0], tag)
    if "[train:err]" in line:
        return module, "WARN"
    for lvl, pattern in _LEVEL_PATTERNS:
        if pattern.search(line):
            level = lvl
            break
    return module, level


class LogBus:
    """Thread-safe fan-out of structured log events to subscribers + JSONL."""

    def __init__(self, buffer_size: int = 4000) -> None:
        self._buffer: deque[dict] = deque(maxlen=buffer_size)
        self._subscribers: list[queue.Queue] = []
        self._lock = threading.Lock()
        self._file_lock = threading.Lock()
        self._logfile: Optional[Path] = None
        self._seq = 0

    # ------------------ configuration ------------------
    def set_logfile(self, path: str | Path) -> None:
        with self._file_lock:
            self._logfile = Path(path)
            try:
                self._logfile.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:  # pragma: no cover - fs edge
                sys.__stderr__.write(f"[log_bus] cannot create log dir: {exc}\n")

    # ------------------ publishing ------------------
    def publish(self, level: str, module: str, msg: str) -> dict:
        level = level.upper()
        if level not in _LEVELS:
            level = "INFO"
        with self._lock:
            self._seq += 1
            event = {
                "seq": self._seq,
                "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "level": level,
                "module": module,
                "msg": msg,
            }
            self._buffer.append(event)
            subscribers = list(self._subscribers)
        for sub in subscribers:
            try:
                sub.put_nowait(event)
            except queue.Full:  # slow consumer: drop rather than block producers
                pass
        self._write(event)
        return event

    def _write(self, event: dict) -> None:
        if self._logfile is None:
            return
        try:
            line = json.dumps(event, ensure_ascii=False)
            with self._file_lock:
                with self._logfile.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        except Exception as exc:  # never let logging crash a producer
            sys.__stderr__.write(f"[log_bus] write failed: {exc}\n")

    # ------------------ subscription ------------------
    def subscribe(self, maxsize: int = 20000) -> queue.Queue:
        sub: queue.Queue = queue.Queue(maxsize=maxsize)
        with self._lock:
            self._subscribers.append(sub)
        return sub

    def unsubscribe(self, sub: queue.Queue) -> None:
        with self._lock:
            if sub in self._subscribers:
                self._subscribers.remove(sub)

    def recent(self, n: int = 800) -> list[dict]:
        with self._lock:
            items = list(self._buffer)
        return items[-n:] if n else items


# Module-level singleton shared across the whole process.
BUS = LogBus()


def emit(module: str, level: str, msg: str) -> None:
    """Publish a structured event directly (for multi-line / rich payloads)."""
    try:
        BUS.publish(level, module, msg)
    except Exception:  # pragma: no cover - logging must never raise
        pass


# ---------------------------------------------------------------------------
# stdout / stderr tee — captures every line existing modules already print.
# ---------------------------------------------------------------------------
class _Tee:
    """Write-through wrapper that republishes complete lines to the LogBus."""

    def __init__(self, original, *, is_err: bool) -> None:
        self._original = original
        self._is_err = is_err
        self._buf = ""
        self._lock = threading.Lock()

    def write(self, text: str) -> int:
        # Always preserve the original stream (terminal / docker logs).
        try:
            self._original.write(text)
        except Exception:
            pass
        try:
            with self._lock:
                self._buf += text
                while "\n" in self._buf:
                    line, self._buf = self._buf.split("\n", 1)
                    if line.strip() == "":
                        continue
                    module, level = classify(line)
                    if self._is_err and level == "INFO":
                        level = "WARN"
                    BUS.publish(level, module, line)
        except Exception:
            pass
        return len(text)

    def flush(self) -> None:
        try:
            self._original.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        getter = getattr(self._original, "isatty", None)
        return bool(getter()) if callable(getter) else False

    def fileno(self) -> int:
        return self._original.fileno()


_installed = False


def install_stdout_tee() -> None:
    """Idempotently route ``sys.stdout``/``sys.stderr`` through the LogBus tee."""
    global _installed
    if _installed:
        return
    sys.stdout = _Tee(sys.stdout, is_err=False)
    sys.stderr = _Tee(sys.stderr, is_err=True)
    _installed = True
