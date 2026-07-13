from __future__ import annotations

import datetime
import os
import shutil
import subprocess
from pathlib import Path

from .hypothesis_engine import Hypothesis, ProposedChange
from .utils import atomic_write_text

_GIT_USER = "WRAF Agent"
_GIT_EMAIL = "wraf@localhost"


class BranchManagerError(RuntimeError):
    """Raised when a git operation fails or a safety guard trips."""


class BranchManager:
    """All git operations for WRAF, via stdlib subprocess only."""

    def __init__(self, repo_path: str | Path) -> None:
        self.repo_path = Path(repo_path).resolve()
        self._ensure_repo()
        self._default_branch = self._detect_default_branch()

    # ------------------ public API ------------------
    def create_branch(self, hypothesis: Hypothesis) -> str:
        timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
        branch = f"wraf/hypothesis-{hypothesis.slug()}-{timestamp}"
        self._git("checkout", self._default_branch)
        self._git("checkout", "-b", branch)
        print(f"[git] created branch {branch} from {self._default_branch}")
        return branch

    def apply_changes(self, branch: str, changes: list[ProposedChange], hypothesis: Hypothesis) -> None:
        self._git("checkout", branch)
        self._assert_not_default(branch)
        for change in changes:
            target = self._safe_target(change.file_path)
            if change.change_type == "delete":
                if target.exists():
                    target.unlink()
                    print(f"[git] deleted {change.file_path}")
                continue
            atomic_write_text(target, change.new_content or "")
            print(f"[git] wrote {change.file_path} ({change.change_type})")
        self._git("add", "-A")
        if not self._has_staged_changes():
            print("[git] no staged changes to commit")
            return
        message = f"WRAF: {hypothesis.title}\n\n{hypothesis.scientific_rationale}"
        self._git(
            "-c", f"user.name={_GIT_USER}",
            "-c", f"user.email={_GIT_EMAIL}",
            "commit", "-m", message,
        )
        print(f"[git] committed changes on {branch}")

    def get_diff(self, branch: str) -> str:
        return self._git("diff", f"{self._default_branch}..{branch}")

    def merge_if_winner(self, branch: str, hypothesis_id: str) -> None:
        self._git("checkout", self._default_branch)
        message = f"WRAF: merge winning hypothesis {hypothesis_id} from {branch}"
        self._git(
            "-c", f"user.name={_GIT_USER}",
            "-c", f"user.email={_GIT_EMAIL}",
            "merge", "--no-ff", branch, "-m", message,
        )
        tag = f"wraf-winner-{hypothesis_id}"
        self._git("tag", "-f", tag)
        print(f"[git] merged {branch} into {self._default_branch} and tagged {tag}")

    def delete_branch(self, branch: str) -> None:
        if branch == self._default_branch:
            raise BranchManagerError("Refusing to delete the default branch.")
        self._git("checkout", self._default_branch)
        self._git("branch", "-D", branch)
        print(f"[git] deleted branch {branch}")

    @property
    def default_branch(self) -> str:
        return self._default_branch

    # ------------------ internals ------------------
    def _ensure_repo(self) -> None:
        """Initialize a git repo (with a baseline commit) if one is absent.

        WRAF needs version control to create hypothesis branches; if the target
        repo is a plain source folder, snapshot it into a fresh local repo.
        """
        if (self.repo_path / ".git").exists():
            return
        if shutil.which("git") is None:
            print(
                "[git] WARNING: 'git' was not found on PATH. WRAF needs git to create "
                "isolated experiment branches. Install Git (e.g. `winget install --id Git.Git -e`), "
                "then re-run. Continuing in propose-only mode."
            )
            return
        print(f"[git] no repository found; initializing git at {self.repo_path}")
        try:
            self._git("init")
            self._git("add", "-A")
            extra = [] if self._has_staged_changes() else ["--allow-empty"]
            self._git(
                "-c", f"user.name={_GIT_USER}",
                "-c", f"user.email={_GIT_EMAIL}",
                "commit", *extra, "-m", "WRAF: baseline snapshot of repository",
            )
            print("[git] initialized repository with baseline commit")
        except BranchManagerError as exc:
            print(f"[git] WARNING: could not initialize repository: {exc}")

    def _detect_default_branch(self) -> str:
        try:
            current = self._git("rev-parse", "--abbrev-ref", "HEAD").strip()
        except BranchManagerError:
            return "main"
        if current and current != "HEAD" and not current.startswith("wraf/"):
            return current
        for candidate in ("main", "master"):
            try:
                self._git("rev-parse", "--verify", candidate)
                return candidate
            except BranchManagerError:
                continue
        return current or "main"

    def _assert_not_default(self, branch: str) -> None:
        if branch == self._default_branch:
            raise BranchManagerError(
                f"Refusing to modify the default branch '{self._default_branch}'. "
                "All WRAF changes must happen on hypothesis branches."
            )
        current = self._git("rev-parse", "--abbrev-ref", "HEAD").strip()
        if current == self._default_branch:
            raise BranchManagerError("HEAD is on the default branch; aborting write.")

    def _safe_target(self, file_path: str) -> Path:
        candidate = (self.repo_path / file_path).resolve()
        try:
            candidate.relative_to(self.repo_path)
        except ValueError as exc:
            raise BranchManagerError(f"Path traversal blocked: {file_path}") from exc
        candidate.parent.mkdir(parents=True, exist_ok=True)
        return candidate

    def _has_staged_changes(self) -> bool:
        result = subprocess.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=self.repo_path,
            capture_output=True,
        )
        return result.returncode != 0

    def _git(self, *args: str) -> str:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=self.repo_path,
                capture_output=True,
                text=True,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            )
        except OSError as exc:
            raise BranchManagerError(f"git not available: {exc}") from exc
        if result.returncode != 0:
            raise BranchManagerError(
                f"git {' '.join(args)} failed: {result.stderr.strip() or result.stdout.strip()}"
            )
        return result.stdout
