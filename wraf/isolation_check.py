"""Environment isolation / portability gate.

Runs once at startup, BEFORE the main research loop, to verify that the runtime
environment is wired correctly. The same image must run identically on a local
Docker host, a lab GPU node (Docker + NVIDIA), and UCalgary ARC (Singularity),
so every check reads its configuration from ``WRAF_*`` environment variables
and never hardcodes a path, hostname, or port.

Severity model
--------------
* ``FAIL`` — a hard problem that would prevent WRAF from running correctly.
  Any failure prints a clear message and calls ``sys.exit(1)``.
* ``WARN`` — a soft/degraded condition (e.g. no CUDA -> CPU fallback). Execution
  continues.
* ``PASS`` — the check succeeded.
"""

from __future__ import annotations

import os
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

# ANSI colours (degrade gracefully on terminals that ignore them).
_GREEN = "\033[92m"
_YELLOW = "\033[93m"
_RED = "\033[91m"
_BOLD = "\033[1m"
_RESET = "\033[0m"

_PASS = "PASS"
_WARN = "WARN"
_FAIL = "FAIL"


def _emit_iso(level: str, msg: str) -> None:
    """Best-effort push to the LogBus so checks show up in the live monitor."""
    try:
        from .log_bus import emit

        emit("isolation", level, msg)
    except Exception:
        pass


class _Results:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []
        self.failed = False

    def add(self, status: str, name: str, detail: str) -> None:
        self.rows.append((status, name, detail))
        if status == _FAIL:
            self.failed = True
        level = {"PASS": "INFO", "WARN": "WARN", "FAIL": "ERROR"}[status]
        _emit_iso(level, f"[iso] {status} — {name}: {detail}")

    def passed(self, name: str, detail: str) -> None:
        self.add(_PASS, name, detail)

    def warn(self, name: str, detail: str) -> None:
        self.add(_WARN, name, detail)

    def fail(self, name: str, detail: str) -> None:
        self.add(_FAIL, name, detail)


def _check_cuda(res: _Results) -> None:
    device = os.environ.get("WRAF_DEVICE", "").strip().lower()
    try:
        import torch  # type: ignore
    except Exception as exc:  # torch missing entirely
        res.warn("CUDA / torch", f"torch not importable ({exc}); CPU-only.")
        return
    if torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "GPU"
        res.passed("CUDA", f"available — {name}")
    else:
        if device == "cuda":
            res.warn(
                "CUDA",
                "WRAF_DEVICE=cuda but no GPU visible; falling back to CPU (slow).",
            )
        else:
            res.warn("CUDA", "no GPU detected; running on CPU.")


def _check_repo(res: _Results) -> None:
    repo = os.environ.get("WRAF_REPO_PATH", "").strip()
    if not repo:
        res.fail("Repo path", "WRAF_REPO_PATH is not set.")
        return
    path = Path(repo)
    if not path.exists():
        res.fail("Repo path", f"WRAF_REPO_PATH does not exist: {repo}")
        return
    if (path / ".git").exists():
        res.passed("Repo path", f"git repository at {repo}")
    else:
        res.warn(
            "Repo path",
            f"{repo} exists but is not a git repo; branch isolation disabled.",
        )


def _check_optional_path(res: _Results, env: str, label: str) -> None:
    value = os.environ.get(env, "").strip()
    if not value:
        res.warn(label, f"{env} not set; skipping.")
        return
    if Path(value).exists():
        res.passed(label, f"{value}")
    else:
        res.fail(label, f"{env} points to a missing path: {value}")


def _check_search(res: _Results) -> None:
    backend = os.environ.get("WRAF_SEARCH_BACKEND", "perplexity").strip().lower()
    if backend == "perplexity":
        api_key = os.environ.get("WRAF_PERPLEXITY_API_KEY", "").strip()
        if not api_key:
            res.fail(
                "Search backend",
                "WRAF_SEARCH_BACKEND=perplexity but WRAF_PERPLEXITY_API_KEY is unset/empty.",
            )
        else:
            res.passed("Search backend", "perplexity Search API configured")
    else:
        res.passed("Search backend", f"backend={backend or 'duckduckgo'}")


def _check_ollama(res: _Results) -> None:
    host = os.environ.get("WRAF_OLLAMA_HOST", "http://localhost:11434").strip()
    if not host:
        res.warn("Ollama", "WRAF_OLLAMA_HOST not set.")
        return
    parsed = urlparse(host if "://" in host else f"http://{host}")
    probe = f"{parsed.scheme}://{parsed.netloc}/"
    req = urllib.request.Request(probe, method="GET")
    api_key = os.environ.get("WRAF_OLLAMA_API_KEY", "").strip()
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=8):
            res.passed("Ollama", f"reachable at {parsed.netloc}")
    except urllib.error.HTTPError:
        # Any HTTP status means the host is up and answering.
        res.passed("Ollama", f"reachable at {parsed.netloc}")
    except (urllib.error.URLError, socket.timeout, OSError) as exc:
        res.fail("Ollama", f"unreachable at {parsed.netloc}: {exc}")


def _check_ui_port(res: _Results) -> None:
    try:
        port = int(os.environ.get("WRAF_UI_PORT", "7860"))
    except ValueError:
        res.fail("UI port", f"WRAF_UI_PORT is not an integer: {os.environ.get('WRAF_UI_PORT')}")
        return
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("0.0.0.0", port))
        res.passed("UI port", f"{port} is free")
    except OSError as exc:
        res.fail("UI port", f"port {port} unavailable: {exc}")
    finally:
        sock.close()


def _check_workspace(res: _Results) -> None:
    workspace = os.environ.get("WRAF_WORKSPACE", "").strip()
    if not workspace:
        res.fail("Workspace", "WRAF_WORKSPACE is not set.")
        return
    path = Path(workspace)
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".wraf_write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        res.passed("Workspace", f"writable at {workspace}")
    except OSError as exc:
        res.fail("Workspace", f"cannot write to {workspace}: {exc}")


def run_isolation_check() -> None:
    """Run all checks; print a banner; ``sys.exit(1)`` on any hard failure."""
    res = _Results()
    _check_cuda(res)
    _check_repo(res)
    _check_optional_path(res, "WRAF_WEIGHTS_PATH", "Weights path")
    _check_optional_path(res, "WRAF_RAW_DATA_PATH", "Raw data path")
    _check_ollama(res)
    _check_search(res)
    _check_ui_port(res)
    _check_workspace(res)

    print("=" * 68)
    print(f"{_BOLD}WRAF isolation / portability check{_RESET}")
    print("=" * 68)
    icon = {_PASS: f"{_GREEN}[\u2713]{_RESET}", _WARN: f"{_YELLOW}[!]{_RESET}", _FAIL: f"{_RED}[\u2717]{_RESET}"}
    for status, name, detail in res.rows:
        print(f"  {icon[status]} {name:<14} {detail}")
    print("=" * 68)

    if res.failed:
        print(
            f"{_RED}{_BOLD}Isolation check FAILED.{_RESET} "
            "Fix the items marked [\u2717] above and re-run. Exiting."
        )
        _emit_iso("ERROR", "[iso] isolation check failed; exiting.")
        sys.exit(1)

    print(f"{_GREEN}{_BOLD}Environment OK — all critical checks passed.{_RESET}")
    _emit_iso("INFO", "[iso] environment OK; all critical checks passed.")


if __name__ == "__main__":
    run_isolation_check()
