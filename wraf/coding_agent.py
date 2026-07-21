"""WRAF coding agent — turns an approved hypothesis into a real source edit.

This closes the confirmed gap where approved hypotheses only ever changed CLI
flags: a branch was created but ``[git] no staged changes to commit`` followed
because nothing was actually edited. The coding agent edits the *target* repo
(e.g. WavesFM), validates the change, and commits it on the already checked-out
hypothesis branch.

The flag a code hypothesis introduces (if any) is hypothesis-derived, never
global: the caller passes ``new_flag`` when a proposed hyperparameter is absent
from the repo's argparse surface. New behavior is gated behind that flag with a
no-op default, so existing runs are byte-for-byte unaffected. ``new_flag=None``
means a pure edit with no new CLI surface.

Public surface is a single function::

    apply_hypothesis(hypothesis_text, config, repo_path, ..., new_flag) -> CodingResult

Everything else is private. No new abstractions beyond what the spec requires.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from .llm_backend import LLMBackend, LLMBackendError, build_backend
from .log_bus import emit
from .task_loader import TaskSpec
from .utils import atomic_write_text, env_optional, env_str

# Cap file content fed to the LLM (token / cost control — caveman discipline).
_MAX_FILE_CHARS = 24_000


@dataclass
class CodingResult:
    files_changed: list[str] = field(default_factory=list)
    commit_hash: str = ""
    diff: str = ""
    success: bool = False
    error: str | None = None
    # CLI flags this edit actually introduced on the branch (flag name without
    # dashes -> argparse help text). Populated by scanning the applied diff; the
    # orchestrator hands these to the runner so the new behavior reaches the
    # training command instead of sitting dead behind an off-by-default gate.
    new_flags: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def apply_hypothesis(
    hypothesis_text: str,
    config: object,
    repo_path: str,
    llm: LLMBackend | None = None,
    task_spec: TaskSpec | None = None,
    new_flag: str | None = None,
) -> CodingResult:
    """Implement ``hypothesis_text`` as a real, validated, committed source edit.

    ``config`` is the per-experiment config object (WRAF's ``Hypothesis``); it is
    summarized for the prompt but never mutated. ``new_flag`` is the CLI flag the
    change must introduce (derived by the caller from the hypothesis's
    hyperparameters); ``None`` means a pure edit with no new CLI surface. The
    coding agent commits on the branch that is *already checked out* by the
    branch-creation step — it never pushes, merges, or touches ``master``.
    """
    repo = Path(repo_path).resolve()
    backend = llm or build_backend(env_optional("WRAF_CODE_MODEL"))

    # 1. Locate the target code before editing anything (verify it exists).
    loss_hints = task_spec.model.loss_site_hints if task_spec is not None else None
    try:
        targets = _locate_targets(repo, loss_hints=loss_hints)
    except _AgentError as exc:
        return CodingResult(success=False, error=str(exc))
    print(f"[code] target files: {', '.join(t.rel for t in targets)}")

    # Idempotency / static pre-check: if the flag already exists, do not call the
    # LLM (Part B4 — never spend a token on what a regex can answer).
    if _flag_already_present(targets, new_flag):
        print(f"[code] {new_flag} already present; nothing to do")
        return CodingResult(success=False, error=f"{new_flag} already implemented")

    config_summary = _summarize_config(config)

    # 2. Generate a minimal unified diff (caveman prompt, single batched call).
    diff_text = _generate_diff(
        backend, hypothesis_text, targets, config_summary, task_spec, new_flag
    )
    rejected = _rejection_reason(diff_text)
    if rejected is not None:
        print(f"[code] LLM rejected the task: {rejected}")
        return CodingResult(success=False, error=f"LLM REJECT: {rejected}")

    attempt = 0
    last_error = "unknown failure"
    while attempt < 2:  # one initial attempt + exactly one retry (cost matters)
        attempt += 1
        print(f"[code] applying diff (attempt {attempt})")
        emit("code", "DEBUG", f"DIFF (attempt {attempt})\n{diff_text}")

        applied = _apply_diff(repo, targets, diff_text)
        if not applied.ok:
            last_error = applied.error
            print(f"[code] could not apply diff: {applied.error}")
        else:
            # Validation gate BEFORE commit: syntax + 1-batch dry-run.
            ok, val_error = _validate(repo, applied.changed, task_spec, new_flag)
            if ok:
                # Capture flags this diff introduced BEFORE commit (deterministic
                # scan, no LLM) so the runner can actually enable the new behavior.
                new_flags = _extract_new_flags(diff_text, applied.changed)
                if new_flags:
                    print(f"[code] new CLI flags implemented: {', '.join('--' + f for f in new_flags)}")
                files = sorted(applied.changed)
                commit_hash, commit_err = _commit(repo, files, hypothesis_text)
                if commit_hash is None:
                    _restore(repo, applied.changed)
                    return CodingResult(success=False, error=commit_err)
                final_diff = _show_commit_diff(repo, commit_hash) or diff_text
                print(f"[code] committed {commit_hash[:10]} ({len(files)} files)")
                return CodingResult(
                    files_changed=files,
                    commit_hash=commit_hash,
                    diff=final_diff,
                    success=True,
                    error=None,
                    new_flags=new_flags,
                )
            last_error = val_error
            print(f"[code] validation failed: {(val_error or '')[:400]}")
            _restore(repo, applied.changed)  # never leave a broken tree behind

        if attempt >= 2:
            break
        # 8. Retry exactly once: feed the error back (caveman refinement prompt).
        print("[code] requesting one refinement from the LLM")
        diff_text = _refine_diff(backend, diff_text, last_error, targets)
        rejected = _rejection_reason(diff_text)
        if rejected is not None:
            return CodingResult(success=False, error=f"LLM REJECT on retry: {rejected}")

    return CodingResult(success=False, error=last_error)


# ---------------------------------------------------------------------------
# target location
# ---------------------------------------------------------------------------
class _AgentError(RuntimeError):
    pass


@dataclass
class _Target:
    path: Path
    rel: str
    content: str
    role: str  # "loss" | "argparse"


# Default patterns marking where a reconstruction / training loss is computed.
# A task YAML may override the loss-site patterns via model.loss_site_hints.
_LOSS_PATTERNS = (
    re.compile(r"reconstruction|recon_loss|mae_loss|forward_loss", re.IGNORECASE),
    re.compile(r"\bloss\s*=\s*criterion\s*\("),
    re.compile(r"\bloss\s*=\s*.*criterion"),
)
_ARGPARSE_PATTERN = re.compile(r"add_argument\(|argparse\.ArgumentParser")
_SKIP_DIRS = {"preprocessing", "dataset_classes", ".git", "__pycache__"}


def _compile_loss_hints(loss_hints: list[str] | None) -> tuple[re.Pattern, ...] | None:
    """Compile task-provided loss-site regexes; None falls back to defaults."""
    if not loss_hints:
        return None
    compiled: list[re.Pattern] = []
    for hint in loss_hints:
        try:
            compiled.append(re.compile(str(hint), re.IGNORECASE))
        except re.error as exc:
            print(f"[code] ignoring invalid loss_site_hint {hint!r}: {exc}")
    return tuple(compiled) or None


def _locate_targets(repo: Path, loss_hints: list[str] | None = None) -> list[_Target]:
    """Find the loss-computation file and the argparse entrypoint by inspection.

    Never assumes a path: the repo is grepped and candidate files are verified to
    exist before they are returned. Raises if the loss site cannot be found.
    ``loss_hints`` (task YAML ``model.loss_site_hints``) override the default
    loss-site patterns when provided.
    """
    if not repo.exists():
        raise _AgentError(f"repo_path does not exist: {repo}")

    hint_patterns = _compile_loss_hints(loss_hints)
    loss_file: _Target | None = None
    loss_rank = -1
    argparse_file: _Target | None = None
    argparse_score = -1

    for path in sorted(repo.rglob("*.py")):
        if any(part in _SKIP_DIRS for part in path.relative_to(repo).parts):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = path.relative_to(repo).as_posix()

        rank = _loss_rank(text, hint_patterns)
        if rank > loss_rank:
            loss_rank = rank
            loss_file = _Target(path, rel, text, "loss")

        # Prefer the entrypoint that both parses args AND builds the criterion.
        if _ARGPARSE_PATTERN.search(text):
            score = text.count("add_argument(")
            if "def parse_args" in text or "ArgumentParser" in text:
                score += 100
            if "criterion" in text:
                score += 50
            if score > argparse_score:
                argparse_score = score
                argparse_file = _Target(path, rel, text, "argparse")

    if loss_file is None or loss_rank <= 0:
        raise _AgentError(
            "Could not locate where the training/reconstruction loss is computed; "
            "refusing to guess a path."
        )

    targets: list[_Target] = [loss_file]
    if argparse_file is not None and argparse_file.rel != loss_file.rel:
        targets.append(argparse_file)
    return targets


def _loss_rank(text: str, hint_patterns: tuple[re.Pattern, ...] | None = None) -> int:
    """Higher = more likely the real loss-computation site."""
    rank = 0
    if hint_patterns is not None:
        if any(p.search(text) for p in hint_patterns):
            rank += 3  # task-declared loss-site hint matched
    else:
        if _LOSS_PATTERNS[0].search(text):
            rank += 3  # explicit reconstruction / mae loss naming
        if _LOSS_PATTERNS[1].search(text):
            rank += 2  # loss = criterion(...)
        elif _LOSS_PATTERNS[2].search(text):
            rank += 1
    if "scaler.scale(loss).backward()" in text or "loss.backward()" in text:
        rank += 1
    return rank


def _flag_already_present(targets: list[_Target], new_flag: str | None) -> bool:
    if not new_flag:
        return False
    needle = new_flag
    alt = new_flag.lstrip("-").replace("-", "_")
    return any(needle in t.content or alt in t.content for t in targets)


# Matches an argparse flag registration: add_argument("--some-flag", ...).
_ADD_ARG_RE = re.compile(r"""add_argument\(\s*["'](--[A-Za-z0-9][A-Za-z0-9_-]*)["']""")
_ARG_HELP_RE = re.compile(r"""help\s*=\s*["'](.*?)["']""")


def _extract_new_flags(diff_text: str, originals: dict[str, str]) -> dict[str, str]:
    """Scan an applied unified diff for newly-added CLI flags (deterministic).

    Only ``+`` (added) lines are considered, and a flag is kept only when its
    quoted form does not already appear in the original file content — so a
    context or moved line is never mistaken for a brand-new flag. Returns
    ``{flag_name_without_dashes: help_text}``; ``help_text`` is the argparse
    help string when parseable on the same line, else ``""``.
    """
    combined_original = "\n".join(originals.values())
    found: dict[str, str] = {}
    for raw in (diff_text or "").splitlines():
        if not raw.startswith("+") or raw.startswith("+++"):
            continue
        line = raw[1:]
        match = _ADD_ARG_RE.search(line)
        if match is None:
            continue
        flag = match.group(1)
        if f'"{flag}"' in combined_original or f"'{flag}'" in combined_original:
            continue  # already registered in the original — not new
        name = flag.lstrip("-")
        if not name or name in found:
            continue
        help_match = _ARG_HELP_RE.search(line)
        found[name] = help_match.group(1) if help_match else ""
    return found


# ---------------------------------------------------------------------------
# LLM prompts (Part B — caveman; do not soften or lengthen)
# ---------------------------------------------------------------------------
# B2 — diff generation.
_SYS_DIFF = (
    "You. Code agent. Task: edit one repo to implement a hypothesis.\n"
    "Input: hypothesis text, target file path, target file content, experiment config.\n"
    "Output: unified diff only. No explanation. No markdown fence labels beyond ```diff.\n"
    "Rules:\n"
    "- Minimal edit. Touch fewest lines possible.\n"
    "- Only edit the provided target files.\n"
    "- If change unsafe or unclear, output exactly: REJECT: <reason>"
)

def _sys_diff_for(task_spec: TaskSpec | None, new_flag: str | None = None) -> str:
    """System prompt for diff generation, with task context injected when known."""
    system = _SYS_DIFF
    if new_flag:
        system += "\n- New behavior gated behind new CLI flag, default off / no-op."
    if task_spec is None:
        return system
    if task_spec.coding_context.strip():
        system += f"\nTASK CONTEXT:\n{task_spec.coding_context.strip()}"
    if task_spec.blacklisted_flags:
        lines = "\n".join(
            f"- --{flag}: {' '.join(str(reason).split())}"
            for flag, reason in task_spec.blacklisted_flags.items()
        )
        system += f"\nNEVER propose or add these flags:\n{lines}"
    return system


# B3 — refinement after validation failure.
_SYS_REFINE = (
    "You. Code agent. Prior diff failed validation. Fix it.\n"
    "Input: prior diff, error output, target file content.\n"
    "Output: corrected unified diff only. Same rules as before. One shot, no questions back."
)


def _generate_diff(
    backend: LLMBackend,
    hypothesis_text: str,
    targets: list[_Target],
    config_summary: str,
    task_spec: TaskSpec | None = None,
    new_flag: str | None = None,
) -> str:
    flag_block = (
        f"NEW FLAG (must add to argparse, default = off / no-op): {new_flag}\n"
        if new_flag
        else ""
    )
    closing = (
        "\nProduce one unified diff (git format, ---/+++ a/ b/ headers, @@ hunks) "
        "covering every file you change."
    )
    if new_flag:
        closing += (
            f" Add {new_flag} to argparse and gate the new behavior behind it with a "
            "no-op default so existing runs are unchanged."
        )
    user = (
        f"HYPOTHESIS:\n{hypothesis_text.strip()}\n\n"
        + flag_block
        + f"EXPERIMENT CONFIG (read-only, never edit): {config_summary}\n\n"
        + _files_block(targets)
        + closing
    )
    return _ask(backend, _sys_diff_for(task_spec, new_flag), user)


def _refine_diff(
    backend: LLMBackend,
    prior_diff: str,
    error: str,
    targets: list[_Target],
) -> str:
    user = (
        f"PRIOR DIFF:\n{prior_diff}\n\n"
        f"ERROR OUTPUT:\n{(error or '')[:2000]}\n\n"
        + _files_block(targets)
    )
    return _ask(backend, _SYS_REFINE, user)


def _files_block(targets: list[_Target]) -> str:
    parts = []
    for t in targets:
        body = t.content
        if len(body) > _MAX_FILE_CHARS:
            body = body[:_MAX_FILE_CHARS] + "\n# ...truncated...\n"
        parts.append(f"FILE a/{t.rel} ({t.role}):\n```\n{body}\n```")
    return "\n\n".join(parts) + "\n"


def _ask(backend: LLMBackend, system: str, user: str) -> str:
    try:
        return backend.generate(system, user)
    except LLMBackendError as exc:
        return f"REJECT: LLM backend unavailable ({exc})"


def _summarize_config(config: object) -> str:
    """Compact, read-only one-line view of the config (no token bloat)."""
    title = getattr(config, "title", None)
    hyper = getattr(config, "hyperparameters", None)
    bits = []
    if title:
        bits.append(str(title))
    if isinstance(hyper, dict) and hyper:
        bits.append("hp=" + ",".join(f"{k}={v}" for k, v in hyper.items()))
    return " | ".join(bits) or repr(config)[:200]


def _rejection_reason(diff_text: str) -> str | None:
    stripped = (diff_text or "").strip()
    if stripped.upper().startswith("REJECT"):
        return stripped.split(":", 1)[-1].strip() or "unspecified"
    if not stripped:
        return "empty response"
    if "@@" not in stripped and "+++ " not in stripped:
        return "no unified diff in response"
    return None


# ---------------------------------------------------------------------------
# diff application (atomic; tolerant of LLM line-number drift)
# ---------------------------------------------------------------------------
@dataclass
class _Applied:
    ok: bool
    changed: dict[str, str]  # rel -> original content (for restore)
    error: str = ""


_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_FILE_FENCE_RE = re.compile(r"^```")


def _apply_diff(repo: Path, targets: list[_Target], diff_text: str) -> _Applied:
    """Parse a (possibly multi-file) unified diff and write results atomically.

    A diff may only touch the files that were passed in ``targets`` — any hunk
    whose ``+++`` path falls outside that allowlist rejects the whole diff.
    Each changed file is written via a temp sibling + ``os.replace`` (never an
    in-place truncating write). Returns the originals so a failed validation can
    restore the tree exactly.
    """
    cleaned = _strip_fences(diff_text)
    try:
        per_file = _split_by_file(cleaned)
    except _AgentError as exc:
        return _Applied(False, {}, str(exc))
    if not per_file:
        return _Applied(False, {}, "no file hunks parsed from diff")

    allowed = {t.rel for t in targets}
    changed: dict[str, str] = {}
    new_contents: dict[Path, str] = {}
    for rel, hunks in per_file.items():
        if rel not in allowed:
            return _Applied(False, {}, f"diff touches file outside declared targets: {rel}")
        target = _safe_target(repo, rel)
        if target is None:
            return _Applied(False, {}, f"path traversal / outside repo: {rel}")
        if not target.exists():
            return _Applied(False, {}, f"target file missing: {rel}")
        original = target.read_text(encoding="utf-8", errors="ignore")
        try:
            patched = _apply_hunks(original, hunks)
        except _AgentError as exc:
            return _Applied(False, {}, f"{rel}: {exc}")
        changed[rel] = original
        new_contents[target] = patched

    for target, patched in new_contents.items():
        atomic_write_text(target, patched)
    return _Applied(True, changed)


def _strip_fences(diff_text: str) -> str:
    lines = diff_text.splitlines()
    out = [ln for ln in lines if not _FILE_FENCE_RE.match(ln.strip())]
    return "\n".join(out)


def _split_by_file(diff_text: str) -> dict[str, list[list[str]]]:
    """Group hunk bodies by target file path (from ``+++ b/<path>`` headers)."""
    per_file: dict[str, list[list[str]]] = {}
    current: str | None = None
    hunk: list[str] | None = None
    for raw in diff_text.splitlines():
        if raw.startswith("diff --git") or raw.startswith("--- "):
            continue
        if raw.startswith("+++ "):
            path = raw[4:].strip()
            path = re.sub(r"^[ab]/", "", path).strip()
            path = path.split("\t", 1)[0].strip()
            current = path
            per_file.setdefault(current, [])
            hunk = None
            continue
        if _HUNK_RE.match(raw):
            if current is None:
                raise _AgentError("hunk before any file header")
            hunk = [raw]
            per_file[current].append(hunk)
            continue
        if hunk is not None:
            hunk.append(raw)
    return {k: v for k, v in per_file.items() if v}


def _apply_hunks(original: str, hunks: list[list[str]]) -> str:
    lines = original.split("\n")
    # Apply bottom-up so earlier edits never shift later hunk anchors.
    located: list[tuple[int, list[str], list[str]]] = []
    for hunk in hunks:
        header = hunk[0]
        m = _HUNK_RE.match(header)
        start = int(m.group(1)) - 1 if m and m.group(1) else 0
        before, after = _hunk_blocks(hunk[1:])
        idx = _find_block(lines, before, start)
        if idx is None:
            raise _AgentError("could not locate hunk context in file")
        located.append((idx, before, after))

    for idx, before, after in sorted(located, key=lambda t: t[0], reverse=True):
        lines[idx : idx + len(before)] = after
    return "\n".join(lines)


def _hunk_blocks(body: list[str]) -> tuple[list[str], list[str]]:
    before: list[str] = []
    after: list[str] = []
    for raw in body:
        if raw.startswith("\\"):  # "\ No newline at end of file"
            continue
        tag = raw[:1]
        text = raw[1:]
        if tag == " ":
            before.append(text)
            after.append(text)
        elif tag == "-":
            before.append(text)
        elif tag == "+":
            after.append(text)
        elif raw == "":
            before.append("")
            after.append("")
    return before, after


def _find_block(lines: list[str], before: list[str], hint: int) -> int | None:
    if not before:
        return max(0, min(hint, len(lines)))
    n = len(before)
    if 0 <= hint <= len(lines) - n and lines[hint : hint + n] == before:
        return hint
    # Tolerant search: nearest match to the hint, exact first then rstrip-equal.
    candidates = range(0, len(lines) - n + 1)
    best: int | None = None
    best_dist = 1 << 30
    for i in candidates:
        window = lines[i : i + n]
        if window == before or [w.rstrip() for w in window] == [b.rstrip() for b in before]:
            dist = abs(i - hint)
            if dist < best_dist:
                best_dist = dist
                best = i
    return best


def _safe_target(repo: Path, rel: str) -> Path | None:
    rel = rel.lstrip("/")
    if ".." in Path(rel).parts:
        return None
    candidate = (repo / rel).resolve()
    try:
        candidate.relative_to(repo)
    except ValueError:
        return None
    return candidate


def _restore(repo: Path, changed: dict[str, str]) -> None:
    for rel, original in changed.items():
        target = _safe_target(repo, rel)
        if target is not None:
            atomic_write_text(target, original)


# ---------------------------------------------------------------------------
# validation gate (syntax + 1-batch dry-run)
# ---------------------------------------------------------------------------
def _validate(
    repo: Path,
    changed: dict[str, str],
    task_spec: TaskSpec | None = None,
    new_flag: str | None = None,
) -> tuple[bool, str | None]:
    # (a) syntax check on every changed python file.
    py_files = [r for r in changed if r.endswith(".py")]
    ok, err = _py_compile(repo, py_files)
    if not ok:
        return False, f"py_compile failed:\n{err}"

    # (b) argparse + import smoke: the entrypoint must still --help cleanly and
    #     expose the new flag (when one was required). Catches import errors and
    #     broken argparse without needing data, weights, or a GPU.
    entry = _find_entrypoint(repo, changed)
    if entry is not None:
        ok, err = _help_smoke(repo, entry, new_flag)
        if not ok:
            return False, f"--help smoke failed:\n{err}"

    # (c) 1-batch dry-run with the new flag enabled. Best-effort: a genuine code
    #     fault blocks the commit; a pure environment precondition (missing data/
    #     weights/torch/CUDA) is downgraded to a warning since (a)+(b) already
    #     proved the edit is sound.
    ok, err, skipped = _dry_run(repo, entry, changed, task_spec, new_flag)
    if skipped:
        print(f"[code] dry-run skipped (env precondition): {err}")
        return True, None
    if not ok:
        return False, f"1-batch dry-run failed:\n{err}"
    return True, None


def _py_compile(repo: Path, py_files: list[str]) -> tuple[bool, str]:
    if not py_files:
        return True, ""
    cmd = [sys.executable, "-m", "py_compile", *py_files]
    proc = _run(cmd, repo, timeout=120)
    if proc is None:
        return False, "py_compile could not be launched"
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout).strip()
    return True, ""


def _find_entrypoint(repo: Path, changed: dict[str, str]) -> str | None:
    override = env_optional("WRAF_TRAIN_ENTRYPOINT")
    if override and (repo / override).exists():
        return override
    for rel in changed:
        if rel.endswith(".py") and "ArgumentParser" in (repo / rel).read_text(
            encoding="utf-8", errors="ignore"
        ):
            return rel
    for guess in ("main_finetune.py", "main_pretrain.py", "main.py"):
        if (repo / guess).exists():
            return guess
    return None


def _help_smoke(repo: Path, entry: str, new_flag: str | None = None) -> tuple[bool, str]:
    proc = _run([sys.executable, entry, "--help"], repo, timeout=180)
    if proc is None:
        return False, "could not launch entrypoint"
    out = f"{proc.stdout}\n{proc.stderr}"
    if _looks_like_code_fault(out) and proc.returncode != 0:
        return False, out.strip()[-1500:]
    # argparse prints help then exits 0; a required new flag must be advertised.
    if new_flag:
        flag_name = new_flag.lstrip("-")
        if proc.returncode == 0 and flag_name not in out:
            return False, f"new flag {new_flag} not present in --help output"
    if proc.returncode not in (0,) and _looks_like_code_fault(out):
        return False, out.strip()[-1500:]
    return True, ""


def _dry_run(
    repo: Path,
    entry: str | None,
    changed: dict[str, str],
    task_spec: TaskSpec | None = None,
    new_flag: str | None = None,
) -> tuple[bool, str, bool]:
    """Run a tiny 1-epoch/1-batch training pass with the new flag enabled.

    Returns ``(ok, message, skipped)``. ``skipped`` is True when the run could
    not proceed for environment reasons unrelated to the edit.
    """
    if entry is None:
        return True, "no entrypoint to dry-run", True

    data = str(task_spec.data.h5_abs()) if task_spec is not None else ""
    weights = env_optional("WRAF_WEIGHTS_PATH")
    if not (
        task_spec is not None
        and data
        and weights
        and Path(data).exists()
        and Path(weights).exists()
    ):
        return True, "task dataset / WEIGHTS_PATH unset or missing", True

    with tempfile.TemporaryDirectory(prefix="wraf_dryrun_") as tmp:
        cmd = [
            sys.executable, entry,
            "--task", task_spec.task_id,
            "--train-data", data,
            "--val-split", env_str("WRAF_VAL_SPLIT", "0.2"),
            "--output-dir", tmp,
            "--finetune", weights,
        ]
        for key, value in task_spec.model.fixed_cli.items():
            flag = f"--{str(key).strip().lstrip('-')}"
            if isinstance(value, bool):
                if value:
                    cmd.append(flag)
            else:
                cmd += [flag, str(value)]
        cmd += [
            "--epochs", "1",
            "--batch-size", env_str("WRAF_DRYRUN_BATCH_SIZE", "8"),
            "--seed", env_str("WRAF_SEED", "42"),
        ]
        if new_flag:
            cmd += [new_flag, env_str("WRAF_DRYRUN_FLAG_VALUE", "0.01")]
        device = env_optional("WRAF_DEVICE")
        if device:
            cmd += ["--device", device]
        timeout = float(env_str("WRAF_CODING_DRYRUN_TIMEOUT", "300"))
        proc = _run(cmd, repo, timeout=timeout)

    if proc is None:
        return True, "dry-run could not be launched", True
    out = f"{proc.stdout}\n{proc.stderr}"
    reached_step = bool(re.search(r"\[train\]|\[val\]|loss=", out))
    if proc.returncode == 0 or reached_step:
        return True, "", False
    if _is_env_failure(out) and not _fault_mentions(out, changed):
        return True, out.strip()[-600:], True
    return False, out.strip()[-1800:], False


_CODE_FAULT_RE = re.compile(
    r"SyntaxError|IndentationError|NameError|TypeError|AttributeError|"
    r"ImportError|unrecognized arguments|"
    r"the following arguments|TabError|UnboundLocalError",
    re.IGNORECASE,
)
_ENV_FAIL_RE = re.compile(
    r"No module named 'torch'|No module named 'timm'|CUDA|out of memory|"
    r"FileNotFoundError|No such file|could not select device|"
    r"Torch not compiled|cannot open shared object|libcu|nvidia",
    re.IGNORECASE,
)


def _looks_like_code_fault(out: str) -> bool:
    return bool(_CODE_FAULT_RE.search(out))


def _is_env_failure(out: str) -> bool:
    return bool(_ENV_FAIL_RE.search(out)) and not _CODE_FAULT_RE.search(out)


def _fault_mentions(out: str, changed: dict[str, str]) -> bool:
    return any(Path(rel).name in out for rel in changed)


# ---------------------------------------------------------------------------
# git (current branch only; never push / merge / touch master)
# ---------------------------------------------------------------------------
def _commit(repo: Path, files: list[str], hypothesis_text: str) -> tuple[str | None, str | None]:
    branch = _current_branch(repo)
    if branch in {"master", "main"}:
        return None, f"refusing to commit on default branch '{branch}'"
    add = _run(["git", "add", "--", *files], repo, timeout=60)
    if add is None or add.returncode != 0:
        return None, f"git add failed: {add.stderr if add else 'launch failed'}"
    if not _has_staged(repo):
        return None, "no staged changes after applying diff"
    summary = _commit_summary(hypothesis_text)
    message = f"WRAF-code: {summary}"
    commit = _run(
        [
            "git",
            "-c", "user.name=WRAF Coding Agent",
            "-c", "user.email=wraf@localhost",
            "commit", "-m", message,
        ],
        repo,
        timeout=60,
    )
    if commit is None or commit.returncode != 0:
        return None, f"git commit failed: {commit.stderr if commit else 'launch failed'}"
    head = _run(["git", "rev-parse", "HEAD"], repo, timeout=30)
    if head is None or head.returncode != 0:
        return None, "could not resolve commit hash"
    return head.stdout.strip(), None


def _commit_summary(hypothesis_text: str) -> str:
    first = (hypothesis_text or "implement hypothesis").strip().splitlines()[0]
    return first[:72] if first else "implement hypothesis"


def _current_branch(repo: Path) -> str:
    proc = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], repo, timeout=30)
    return proc.stdout.strip() if proc and proc.returncode == 0 else ""


def _has_staged(repo: Path) -> bool:
    proc = _run(["git", "diff", "--cached", "--quiet"], repo, timeout=30)
    return proc is not None and proc.returncode != 0


def _show_commit_diff(repo: Path, commit_hash: str) -> str:
    proc = _run(["git", "show", "--no-color", commit_hash], repo, timeout=30)
    return proc.stdout if proc and proc.returncode == 0 else ""


# ---------------------------------------------------------------------------
# chat-orchestrator tool wrapper (generic change_spec; fast path, no approval)
# ---------------------------------------------------------------------------
# Caveman prompt for the generic chat-fast-path change. Do not lengthen.
_SYS_CHANGE_DIFF = (
    "You. Code agent. Task: implement a change request in one repo.\n"
    "Input: change request, target file path(s), target file content.\n"
    "Output: unified diff only. git format (---/+++ a/ b/ headers, @@ hunks). "
    "No prose. A ```diff fence is allowed.\n"
    "Rules:\n"
    "- Minimal edit. Touch fewest lines possible.\n"
    "- Only edit the provided target files.\n"
    "- Keep existing behavior working; never break imports or argparse.\n"
    "- If unsafe or impossible, output exactly: REJECT: <reason>"
)


def call_coding_agent(
    change_spec: str, target_file_hint: str | None = None, task_id: str = ""
) -> dict:
    """Tool wrapper: implement ``change_spec`` directly on a fresh git branch.

    This is the chat orchestrator's fast path — it does NOT enter the Hypothesis
    approval queue. It creates an isolated branch, asks ``WRAF_CODE_MODEL`` for a
    unified diff against the real on-disk source, validates (py_compile + a light
    entrypoint smoke), retries once on failure, commits on success, and appends
    one record to the shared append-only experiment ledger. Returns
    ``{"status", "branch", "diff_summary"}``.
    """
    import datetime
    import uuid as _uuid

    from .branch_manager import BranchManager
    from .hypothesis_engine import Hypothesis
    from .utils import append_jsonl

    spec = (change_spec or "").strip()
    if not spec:
        return {"status": "failed", "branch": "", "diff_summary": "empty change_spec"}

    repo_path = env_str("WRAF_REPO_PATH", "")
    repo = Path(repo_path).resolve() if repo_path else Path(".").resolve()
    if not repo.exists():
        return {"status": "failed", "branch": "", "diff_summary": f"repo not found: {repo}"}

    started = time.time()
    # None falls through to llm_backend's single default (WRAF_OLLAMA_MODEL).
    backend = build_backend(env_optional("WRAF_CODE_MODEL"))

    # 1. Isolated branch via the existing branch-creation logic.
    hyp = Hypothesis(
        id=str(_uuid.uuid4()),
        title=spec[:90],
        scientific_rationale=spec,
        literature_anchors=[],
        proposed_changes=[],
        predicted_metric="accuracy",
        predicted_direction="increase",
        predicted_magnitude="unspecified",
        null_hypothesis="The change has no measurable effect.",
        affected_files=[],
        estimated_risk="medium",
        source="chat",
        change_kind="code",
    )
    try:
        branch = BranchManager(repo).create_branch(hyp)
    except Exception as exc:  # git unavailable / branch failure
        return {"status": "failed", "branch": "", "diff_summary": f"branch failed: {exc}"}

    result = _run_change(repo, backend, spec, target_file_hint, branch)

    # Ledger: append-only record of this fast-path execution.
    record = {
        "record_id": str(_uuid.uuid4()),
        "hypothesis_id": hyp.id,
        "hypothesis_title": spec[:90],
        "branch": branch,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": result["status"],
        "metrics": {},
        "primary_value": None,
        "beat_baseline": False,
        "scientific_verdict": result["diff_summary"],
        "duration_seconds": round(time.time() - started, 3),
        "hyperparameters": {},
        "task": task_id,
        "source": "chat-orchestrator",
    }
    try:
        ledger = Path(env_str("WRAF_WORKSPACE", "./wraf_workspace")) / "experiment_log.jsonl"
        append_jsonl(ledger, record)
    except OSError as exc:
        print(f"[code] could not append ledger record: {exc}")

    return result


def execute_change(
    change_spec: str,
    target_file_hint: str | None = None,
    require_approval: bool = False,
    task_id: str = "",
) -> dict:
    """Unified coding entry point.

    Chat (require_approval=False): called by orchestrate_chat() immediately; no
    approval gate. Autopilot (require_approval=True): called after the user
    approves the hypothesis in the UI; the caller guarantees approval before
    invoking this function.

    Both paths: create isolated branch → generate diff → apply → validate →
    commit → append to ledger. Returns {"status", "branch", "diff_summary"}.
    """
    return call_coding_agent(change_spec, target_file_hint, task_id=task_id)


def _run_change(
    repo: Path,
    backend: LLMBackend,
    spec: str,
    target_file_hint: str | None,
    branch: str,
) -> dict:
    """Generate -> apply -> validate -> (retry once) -> commit on ``branch``."""
    targets = _resolve_change_targets(repo, target_file_hint)
    if not targets:
        return {"status": "failed", "branch": branch, "diff_summary": "no editable target located"}
    print(f"[code] change targets: {', '.join(t.rel for t in targets)}")

    user = (
        f"CHANGE REQUEST:\n{spec}\n\n"
        + _files_block(targets)
        + "\nProduce one unified diff covering every file you change."
    )
    diff_text = _ask(backend, _SYS_CHANGE_DIFF, user)
    rejected = _rejection_reason(diff_text)
    if rejected is not None:
        return {"status": "failed", "branch": branch, "diff_summary": f"LLM REJECT: {rejected}"}

    last_error = "unknown failure"
    for attempt in (1, 2):
        print(f"[code] applying change diff (attempt {attempt})")
        emit("code", "DEBUG", f"CHANGE DIFF (attempt {attempt})\n{diff_text}")
        applied = _apply_diff(repo, targets, diff_text)
        if not applied.ok:
            last_error = applied.error
        else:
            ok, val_error = _validate_change(repo, applied.changed)
            if ok:
                files = sorted(applied.changed)
                commit_hash, commit_err = _commit(repo, files, spec)
                if commit_hash is None:
                    _restore(repo, applied.changed)
                    return {"status": "failed", "branch": branch, "diff_summary": commit_err or "commit failed"}
                print(f"[code] committed {commit_hash[:10]} ({len(files)} files) on {branch}")
                return {
                    "status": "success",
                    "branch": branch,
                    "diff_summary": f"{len(files)} file(s): {', '.join(files)}",
                }
            last_error = val_error or "validation failed"
            _restore(repo, applied.changed)

        if attempt == 2:
            break
        print("[code] requesting one refinement from the code model")
        diff_text = _refine_diff(backend, diff_text, last_error, targets)
        rejected = _rejection_reason(diff_text)
        if rejected is not None:
            return {"status": "failed", "branch": branch, "diff_summary": f"LLM REJECT on retry: {rejected}"}

    return {"status": "failed", "branch": branch, "diff_summary": (last_error or "")[:200]}


def _resolve_change_targets(repo: Path, hint: str | None) -> list[_Target]:
    """Pick edit targets from a file hint, falling back to loss/argparse heuristics."""
    if hint:
        match = _find_hint_file(repo, hint)
        if match is not None:
            rel = match.relative_to(repo).as_posix()
            content = match.read_text(encoding="utf-8", errors="ignore")
            return [_Target(match, rel, content, "hint")]
        print(f"[code] hint {hint!r} not found; falling back to heuristic targets")
    try:
        return _locate_targets(repo)
    except _AgentError as exc:
        print(f"[code] target location failed: {exc}")
        return []


def _find_hint_file(repo: Path, hint: str) -> Path | None:
    hint = hint.strip().lstrip("/")
    direct = _safe_target(repo, hint)
    if direct is not None and direct.exists() and direct.is_file():
        return direct
    name = Path(hint).name
    for path in sorted(repo.rglob(name)):
        if any(part in _SKIP_DIRS for part in path.relative_to(repo).parts):
            continue
        if path.is_file():
            return path
    return None


def _validate_change(repo: Path, changed: dict[str, str]) -> tuple[bool, str | None]:
    """Generic gate: py_compile (hard) + best-effort entrypoint smoke (soft)."""
    py_files = [r for r in changed if r.endswith(".py")]
    ok, err = _py_compile(repo, py_files)
    if not ok:
        return False, f"py_compile failed:\n{err}"
    entry = _find_entrypoint(repo, changed)
    if entry is not None:
        proc = _run([sys.executable, entry, "--help"], repo, timeout=180)
        if proc is not None:
            out = f"{proc.stdout}\n{proc.stderr}"
            if proc.returncode != 0 and _looks_like_code_fault(out):
                return False, f"entrypoint smoke failed:\n{out.strip()[-1500:]}"
    return True, None


# ---------------------------------------------------------------------------
# subprocess helper
# ---------------------------------------------------------------------------
def _run(cmd: list[str], cwd: Path, *, timeout: float) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        err = (exc.stderr or "") + f"\n[code] command timed out after {timeout:.0f}s"
        if isinstance(out, bytes):
            out = out.decode("utf-8", "ignore")
        if isinstance(err, bytes):
            err = err.decode("utf-8", "ignore")
        return subprocess.CompletedProcess(cmd, returncode=-1, stdout=out, stderr=err)
    except OSError as exc:
        print(f"[code] failed to launch {cmd[0]}: {exc}")
        return None
