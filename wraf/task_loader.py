"""Task loader — parses per-task YAML files in ``wraf/tasks/`` into TaskSpecs.

Every task-specific fact WRAF needs (dataset, fixed CLI, metric, search space,
prompt contexts) lives in a YAML file; agent code consumes a ``TaskSpec`` and
never hardcodes task assumptions. See ``wraf/tasks/SCHEMA.md`` for the schema.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

_TASKS_DIR = Path(__file__).resolve().parent / "tasks"


@dataclass
class MetricSpec:
    name: str
    stdout_key: str
    higher_is_better: bool
    baseline_lp: float
    baseline_ft: float
    baseline_lora: float
    unit: str | None = None


@dataclass
class ModelSpec:
    architecture: str
    fixed_cli: dict
    tunable_defaults: dict
    safe_to_modify: list[str]
    do_not_touch: list[str]


@dataclass
class DataSpec:
    h5_path: str
    preprocess_script: str
    preprocess_args: dict
    preprocess_check: str


@dataclass
class TaskSpec:
    task_id: str
    display_name: str
    modality: str
    data: DataSpec
    model: ModelSpec
    metric: MetricSpec
    search_space: dict
    blacklisted_flags: dict  # flag -> reason string
    orchestrator_context: str
    search_context: str
    coding_context: str

    def beats_baseline(self, value: float) -> bool:
        """True if ``value`` improves on the LoRA baseline in the metric's direction."""
        if self.metric.higher_is_better:
            return value > self.metric.baseline_lora
        return value < self.metric.baseline_lora


def list_available_tasks() -> list[str]:
    """Sorted task_ids of every YAML task definition in ``wraf/tasks/``."""
    ids: set[str] = set()
    for path in _yaml_files():
        payload = _read_yaml(path)
        ids.add(str(payload.get("task_id") or path.stem))
    return sorted(ids)


def load_task(task_id: str) -> TaskSpec:
    """Load the task whose ``task_id`` (or filename) matches ``task_id``."""
    direct = _TASKS_DIR / f"{task_id}.yaml"
    candidates = [direct] if direct.is_file() else []
    candidates += [p for p in _yaml_files() if p not in candidates]
    for path in candidates:
        payload = _read_yaml(path)
        if str(payload.get("task_id") or path.stem) == task_id:
            return _build_spec(payload)
    available = ", ".join(list_available_tasks()) or "none"
    raise FileNotFoundError(
        f"No task definition for {task_id!r} in {_TASKS_DIR} (available: {available})"
    )


def _yaml_files() -> list[Path]:
    if not _TASKS_DIR.is_dir():
        return []
    return sorted(_TASKS_DIR.glob("*.yaml"))


def _read_yaml(path: Path) -> dict:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _build_spec(payload: dict) -> TaskSpec:
    data = payload.get("data") or {}
    model = payload.get("model") or {}
    metric = payload.get("metric") or {}
    return TaskSpec(
        task_id=str(payload.get("task_id", "")),
        display_name=str(payload.get("display_name", "")),
        modality=str(payload.get("modality", "")),
        data=DataSpec(
            h5_path=str(data.get("h5_path", "")),
            preprocess_script=str(data.get("preprocess_script", "")),
            preprocess_args=dict(data.get("preprocess_args") or {}),
            preprocess_check=str(data.get("preprocess_check", "")),
        ),
        model=ModelSpec(
            architecture=str(model.get("architecture", "")),
            fixed_cli=dict(model.get("fixed_cli") or {}),
            tunable_defaults=dict(model.get("tunable_defaults") or {}),
            safe_to_modify=[str(x) for x in (model.get("safe_to_modify") or [])],
            do_not_touch=[str(x) for x in (model.get("do_not_touch") or [])],
        ),
        metric=MetricSpec(
            name=str(metric.get("name", "")),
            stdout_key=str(metric.get("stdout_key", "")),
            higher_is_better=bool(metric.get("higher_is_better", True)),
            baseline_lp=float(metric.get("baseline_lp", 0.0)),
            baseline_ft=float(metric.get("baseline_ft", 0.0)),
            baseline_lora=float(metric.get("baseline_lora", 0.0)),
            unit=metric.get("unit"),
        ),
        search_space=dict(payload.get("search_space") or {}),
        blacklisted_flags=dict(payload.get("blacklisted_flags") or {}),
        orchestrator_context=str(payload.get("orchestrator_context", "")),
        search_context=str(payload.get("search_context", "")),
        coding_context=str(payload.get("coding_context", "")),
    )
