from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .llm_backend import LLMBackend, LLMBackendError
from .utils import (
    atomic_write_json,
    env_bool,
    env_optional,
    estimate_tokens,
    extract_json_block,
)

_TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".cfg", ".ini", ".toml", ".yaml", ".yml",
    ".json", ".sh", ".rst", ".cu", ".cpp", ".h", ".hpp",
}
_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".idea", ".mypy_cache"}
_MAX_FILE_BYTES = 200_000
_CONTEXT_BUDGET_CHARS = 48_000


@dataclass
class ConventionsProfile:
    logging: str = ""
    imports: str = ""
    type_hints: str = ""
    docstrings: str = ""
    naming: str = ""
    python_version: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "ConventionsProfile":
        keys = cls.__dataclass_fields__.keys()
        return cls(**{k: str(payload.get(k, "")) for k in keys})


@dataclass
class RepoProfile:
    architecture_summary: str
    training_cli: dict
    loss_functions: list[str]
    data_pipeline_summary: str
    primary_metric: str
    higher_is_better: bool
    baseline_result: float | None
    conventions: ConventionsProfile
    file_tree: list[str]
    raw_file_contents: dict[str, str]
    repo_path: str
    train_command: list[str] = field(default_factory=list)
    output_dir_arg: str | None = None
    metric_log_relpath: str | None = None

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["conventions"] = self.conventions.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: dict) -> "RepoProfile":
        return cls(
            architecture_summary=payload.get("architecture_summary", ""),
            training_cli=payload.get("training_cli", {}),
            loss_functions=payload.get("loss_functions", []),
            data_pipeline_summary=payload.get("data_pipeline_summary", ""),
            primary_metric=payload.get("primary_metric", "loss"),
            higher_is_better=bool(payload.get("higher_is_better", False)),
            baseline_result=payload.get("baseline_result"),
            conventions=ConventionsProfile.from_dict(payload.get("conventions", {})),
            file_tree=payload.get("file_tree", []),
            raw_file_contents=payload.get("raw_file_contents", {}),
            repo_path=payload.get("repo_path", ""),
            train_command=payload.get("train_command", []),
            output_dir_arg=payload.get("output_dir_arg"),
            metric_log_relpath=payload.get("metric_log_relpath"),
        )


class RepoAnalyst:
    """Deep static analysis of the foundation model repo -> RepoProfile."""

    def __init__(self, repo_path: str | Path, workspace: str | Path, llm: LLMBackend) -> None:
        self.repo_path = Path(repo_path).resolve()
        self.workspace = Path(workspace)
        self.llm = llm
        self.cache_path = self.workspace / "repo_profile.json"

    def analyze(self, re_analyze: bool = False) -> RepoProfile:
        if self.cache_path.exists() and not re_analyze:
            print(f"[repo] loading cached profile from {self.cache_path}")
            import json

            profile = RepoProfile.from_dict(json.loads(self.cache_path.read_text(encoding="utf-8")))
            return self._apply_runtime_overrides(profile)

        if not self.repo_path.exists():
            raise FileNotFoundError(f"Repo path does not exist: {self.repo_path}")

        print(f"[repo] analyzing repository at {self.repo_path}")
        file_tree, contents = self._walk_repo()
        train_command, training_cli, output_dir_arg = self._extract_training_cli(contents)
        loss_functions = self._detect_losses(contents)
        metric_log_relpath = self._detect_metric_log(contents)
        primary_metric, higher_is_better = self._resolve_primary_metric(contents)

        architecture_summary = self._llm_architecture(contents)
        data_pipeline_summary = self._llm_data_pipeline(contents)
        conventions = self._llm_conventions(contents)

        profile = RepoProfile(
            architecture_summary=architecture_summary,
            training_cli=training_cli,
            loss_functions=loss_functions,
            data_pipeline_summary=data_pipeline_summary,
            primary_metric=primary_metric,
            higher_is_better=higher_is_better,
            baseline_result=self._configured_baseline(),
            conventions=conventions,
            file_tree=file_tree,
            raw_file_contents=contents,
            repo_path=str(self.repo_path),
            train_command=train_command,
            output_dir_arg=output_dir_arg,
            metric_log_relpath=metric_log_relpath,
        )
        self.save(profile)
        print(
            f"[repo] profile ready: {len(file_tree)} files, primary_metric={primary_metric}, "
            f"entry={' '.join(train_command) or 'unknown'}"
        )
        return profile

    def save(self, profile: RepoProfile) -> None:
        atomic_write_json(self.cache_path, profile.to_dict())

    # ------------------ filesystem ------------------
    def _walk_repo(self) -> tuple[list[str], dict[str, str]]:
        file_tree: list[str] = []
        contents: dict[str, str] = {}
        for path in sorted(self.repo_path.rglob("*")):
            if not path.is_file():
                continue
            if any(part in _SKIP_DIRS for part in path.relative_to(self.repo_path).parts):
                continue
            rel = path.relative_to(self.repo_path).as_posix()
            file_tree.append(rel)
            if path.suffix.lower() not in _TEXT_SUFFIXES:
                continue
            try:
                if path.stat().st_size > _MAX_FILE_BYTES:
                    continue
                contents[rel] = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
        return file_tree, contents

    # ------------------ deterministic extraction ------------------
    def _extract_training_cli(self, contents: dict[str, str]) -> tuple[list[str], dict, str | None]:
        entry_rel = self._detect_entrypoint(contents)
        train_command = ["python", entry_rel] if entry_rel else []
        if entry_rel is None:
            return train_command, {}, None
        cli = _parse_add_argument_calls(contents.get(entry_rel, ""))
        output_dir_arg = _find_output_dir_arg(cli)
        return train_command, cli, output_dir_arg

    def _detect_entrypoint(self, contents: dict[str, str]) -> str | None:
        candidates = []
        for rel, source in contents.items():
            if not rel.endswith(".py"):
                continue
            if "__main__" in source and "add_argument" in source:
                score = source.count("add_argument")
                if "train" in rel.lower() or "finetune" in rel.lower() or "main" in rel.lower():
                    score += 50
                candidates.append((score, rel))
        if not candidates:
            return None
        candidates.sort(reverse=True)
        return candidates[0][1]

    def _detect_losses(self, contents: dict[str, str]) -> list[str]:
        found: dict[str, str] = {}
        pattern = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*Loss)\b")
        for rel, source in contents.items():
            for match in pattern.findall(source):
                found.setdefault(match, rel)
        return [f"{name} ({rel})" for name, rel in sorted(found.items())]

    def _detect_metric_log(self, contents: dict[str, str]) -> str | None:
        for source in contents.values():
            match = re.search(r"""["']([\w./-]+\.(?:txt|jsonl|json|log|csv))["']""", source)
            if match and "log" in match.group(1).lower():
                return match.group(1)
        return None

    def _resolve_primary_metric(self, contents: dict[str, str]) -> tuple[str, bool]:
        metric = env_optional("WRAF_PRIMARY_METRIC")
        if metric:
            return metric, env_bool("WRAF_HIGHER_IS_BETTER", True)
        joined = "\n".join(contents.values())
        if 'best_key = "pca"' in joined or "pca" in joined:
            return "pca", True
        if "mean_distance_error" in joined:
            return "mean_distance_error", False
        if "mae" in joined:
            return "mae", False
        return "loss", False

    def _configured_baseline(self) -> float | None:
        raw = env_optional("WRAF_BASELINE_VALUE") or env_optional("WRAF_BASELINE_METRIC")
        if raw is None:
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    def _apply_runtime_overrides(self, profile: RepoProfile) -> RepoProfile:
        """Reconcile a cached profile with the current runtime environment.

        The cache may have been built in a different location (e.g. on the host
        before mounting the repo at /repo in a container), so the stored
        repo_path can be wrong. Metric/baseline env vars may also have changed
        since the cache was written. Trust the live runtime values here.
        """
        runtime_repo = str(self.repo_path)
        if profile.repo_path != runtime_repo:
            print(f"[repo] correcting cached repo_path {profile.repo_path!r} -> {runtime_repo!r}")
            profile.repo_path = runtime_repo

        metric = env_optional("WRAF_PRIMARY_METRIC")
        if metric and metric != profile.primary_metric:
            print(f"[repo] applying WRAF_PRIMARY_METRIC: {profile.primary_metric!r} -> {metric!r}")
            profile.primary_metric = metric
            profile.higher_is_better = env_bool("WRAF_HIGHER_IS_BETTER", True)

        baseline = self._configured_baseline()
        if baseline is not None and baseline != profile.baseline_result:
            print(f"[repo] applying configured baseline: {profile.baseline_result} -> {baseline}")
            profile.baseline_result = baseline

        return profile

    # ------------------ LLM extraction ------------------
    def _llm_architecture(self, contents: dict[str, str]) -> str:
        context = self._build_context(contents, prefer=("model", "vit", "net", "arch", "readme"))
        system = "You are a wireless ML researcher analyzing a model codebase."
        user = (
            "Summarize the model ARCHITECTURE of this wireless foundation model in ~500 words. "
            "Cover: layer/block structure, attention mechanism, embedding dimensions, positional "
            "encodings, and any wireless-domain-specific modules (channel/CSI/OFDM/beamforming/IQ "
            "handling). Mention ablation flags or architecture switches present.\n\n"
            f"REPOSITORY EXCERPTS:\n{context}"
        )
        return self._safe_generate(system, user, fallback="Architecture summary unavailable (LLM offline).")

    def _llm_data_pipeline(self, contents: dict[str, str]) -> str:
        context = self._build_context(contents, prefer=("data", "dataset", "preprocess", "transform"))
        system = "You are a wireless ML researcher analyzing a data pipeline."
        user = (
            "Summarize the DATA PIPELINE: dataset classes, loading, augmentation, preprocessing, and "
            "any wireless-specific transforms (channel simulation, SNR augmentation, antenna array "
            "processing). Keep it concise and technical.\n\n"
            f"REPOSITORY EXCERPTS:\n{context}"
        )
        return self._safe_generate(system, user, fallback="Data pipeline summary unavailable (LLM offline).")

    def _llm_conventions(self, contents: dict[str, str]) -> ConventionsProfile:
        context = self._build_context(contents, prefer=("util", "main", "engine", "model"))
        system = "You extract coding conventions and reply with strict JSON only."
        user = (
            "Inspect the code and return a JSON object with keys: logging, imports, type_hints, "
            "docstrings, naming, python_version. Each value is a one-sentence description of the "
            "convention used in this repo.\n\n"
            f"REPOSITORY EXCERPTS:\n{context}"
        )
        raw = self._safe_generate(system, user, fallback="")
        parsed = extract_json_block(raw)
        if isinstance(parsed, dict):
            return ConventionsProfile.from_dict(parsed)
        return self._heuristic_conventions(contents)

    def _heuristic_conventions(self, contents: dict[str, str]) -> ConventionsProfile:
        joined = "\n".join(contents.values())
        return ConventionsProfile(
            logging="print() statements with bracketed [tag] prefixes" if "print(" in joined else "unknown",
            imports="stdlib, then third-party, then local groups separated by blank lines",
            type_hints="modern PEP 604 hints (str | None, list[...]) with typing helpers",
            docstrings="short triple-quoted docstrings" if '"""' in joined else "sparse",
            naming="snake_case functions, PascalCase classes, UPPER_CASE constants",
            python_version="3.10+",
        )

    def _safe_generate(self, system: str, user: str, fallback: str) -> str:
        try:
            return self.llm.generate(system, user).strip()
        except LLMBackendError as exc:
            print(f"[repo] LLM extraction failed, using fallback: {exc}")
            return fallback

    def _build_context(self, contents: dict[str, str], prefer: tuple[str, ...]) -> str:
        def rank(item: tuple[str, str]) -> int:
            rel = item[0].lower()
            return -sum(token in rel for token in prefer)

        ordered = sorted(contents.items(), key=rank)
        chunks: list[str] = []
        used = 0
        for rel, source in ordered:
            block = f"# FILE: {rel}\n{source}\n"
            if used + len(block) > _CONTEXT_BUDGET_CHARS:
                block = block[: max(0, _CONTEXT_BUDGET_CHARS - used)]
            chunks.append(block)
            used += len(block)
            if used >= _CONTEXT_BUDGET_CHARS:
                break
        context = "\n".join(chunks)
        print(f"[repo] context ~tokens={estimate_tokens(context)}")
        return context


def _parse_add_argument_calls(source: str) -> dict:
    cli: dict[str, dict] = {}
    for body in _iter_add_argument_bodies(source):
        flags = re.findall(r"""["'](--[A-Za-z0-9-]+)["']""", body)
        if not flags:
            continue
        name = flags[0]
        type_match = re.search(r"type\s*=\s*([A-Za-z_][A-Za-z0-9_.]*)", body)
        action_match = re.search(r"""action\s*=\s*["']([a-z_]+)["']""", body)
        default_match = re.search(r"default\s*=\s*([^,)]+)", body)
        help_match = re.search(r"""help\s*=\s*["'](.*?)["']""", body, re.DOTALL)
        if action_match and "store" in action_match.group(1):
            arg_type = "bool"
        elif type_match:
            arg_type = type_match.group(1)
        else:
            arg_type = "str"
        cli[name] = {
            "type": arg_type,
            "default": default_match.group(1).strip() if default_match else None,
            "required": "required=True" in body,
            "description": help_match.group(1).strip() if help_match else "",
        }
    return cli


def _iter_add_argument_bodies(source: str):
    idx = 0
    token = "add_argument("
    while True:
        start = source.find(token, idx)
        if start == -1:
            return
        open_paren = start + len(token) - 1
        depth = 0
        in_string = ""
        end = open_paren
        for pos in range(open_paren, len(source)):
            char = source[pos]
            if in_string:
                if char == in_string and source[pos - 1] != "\\":
                    in_string = ""
                continue
            if char in "\"'":
                in_string = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    end = pos
                    break
        yield source[open_paren + 1 : end]
        idx = end + 1


def _find_output_dir_arg(cli: dict) -> str | None:
    for name in cli:
        normalized = name.lower()
        if "output-dir" in normalized or "output_dir" in normalized or "out-dir" in normalized:
            return name
    for name in cli:
        if "output" in name.lower() or "save-dir" in name.lower():
            return name
    return None
