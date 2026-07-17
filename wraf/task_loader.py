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
# WRAF project root: the parent of the wraf/ package. All relative paths in a
# task YAML are anchored here, never at the process CWD.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _normalize_baseline(value: float, unit: str | None) -> float:
    """Normalize a YAML baseline to the trainer's 0-100 percent metric scale.

    The task YAMLs record baselines as fractions of 1 (e.g. 0.565), but the
    trainer (WavesFM engine.py) reports pca/acc on a 0-100 percent scale
    ("[done] ... best pca=56.5000") and parsed run values keep that scale.
    Comparing across scales made every beats-baseline check trivially true
    (56.5 > 0.565), so baselines are converted once, HERE at load time — call
    sites always see the trainer's scale. Values > 1.0 are assumed to already
    be percent and pass through unchanged; 0.0 means "unset" and stays 0.0.
    Rounded to keep float dust (0.565 * 100 -> 56.49999...) out of prompts,
    reports, and comparisons.

    Only unitless metrics (``unit: null``) are fraction/percent metrics; a
    physical-unit baseline (e.g. a 0.9 m localization error) is already on the
    trainer's scale and must pass through untouched.
    """
    if unit is not None:
        return value
    return round(value * 100.0, 6) if 0.0 < value <= 1.0 else value


def resolve_path(rel: str) -> Path:
    """Resolve a task-YAML path against the WRAF project root.

    Absolute inputs pass through unchanged; relative inputs are anchored at the
    parent of the ``wraf/`` package so they are independent of the CWD.
    """
    path = Path(rel)
    if path.is_absolute():
        return path
    return (_PROJECT_ROOT / path).resolve()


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
    # Optional regexes marking where the training loss is computed; empty means
    # the coding agent falls back to its built-in heuristics.
    loss_site_hints: list[str] = field(default_factory=list)
    # Output classes for classification tasks (standalone experiments need it).
    num_classes: int = 0
    # "classification" (default) or "regression"; standalone experiments branch
    # on this to pick head output dim, loss, and metric.
    task_type: str = "classification"
    # Continuous outputs per sample for regression tasks (e.g. 2 for (x, y));
    # None for classification tasks, which use num_classes instead.
    output_dim: int | None = None


@dataclass
class DataSpec:
    h5_path: str
    preprocess_script: str
    preprocess_args: dict
    preprocess_check: str
    raw_path: str = ""
    # Dataset keys inside the preprocessed h5 (e.g. sample/label, image/label).
    sample_key: str = ""
    label_key: str = ""

    def h5_abs(self) -> Path:
        """Absolute path of the preprocessed dataset, anchored at the project root."""
        return resolve_path(self.h5_path)

    def check_abs(self) -> Path:
        """Absolute path of the preprocess-check file, anchored at the project root."""
        return resolve_path(self.preprocess_check)

    def raw_abs(self) -> Path | None:
        """Absolute path of the raw dataset directory, or None if not declared."""
        return resolve_path(self.raw_path) if self.raw_path else None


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
    # The --task value passed to the vendored trainer when its registry name
    # differs from WRAF's task_id (e.g. WRAF's "pos5g" is the trainer's "pos").
    # None means the task_id is used as-is.
    trainer_task: str | None = None

    def beats_baseline(self, value: float) -> bool:
        """True if ``value`` improves on the LoRA baseline in the metric's direction."""
        if self.metric.higher_is_better:
            return value > self.metric.baseline_lora
        return value < self.metric.baseline_lora

    def domain_hint(self) -> str:
        """First line of search_context — used to ground literature queries."""
        lines = self.search_context.strip().splitlines()
        return lines[0].strip() if lines else ""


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
            raw_path=str(data.get("raw_path", "")),
            sample_key=str(data.get("sample_key", "")),
            label_key=str(data.get("label_key", "")),
        ),
        model=ModelSpec(
            architecture=str(model.get("architecture", "")),
            fixed_cli=dict(model.get("fixed_cli") or {}),
            tunable_defaults=dict(model.get("tunable_defaults") or {}),
            safe_to_modify=[str(x) for x in (model.get("safe_to_modify") or [])],
            do_not_touch=[str(x) for x in (model.get("do_not_touch") or [])],
            loss_site_hints=[str(x) for x in (model.get("loss_site_hints") or [])],
            num_classes=int(model.get("num_classes", 0) or 0),
            task_type=str(model.get("task_type") or "classification"),
            output_dim=(int(model["output_dim"])
                        if model.get("output_dim") is not None else None),
        ),
        metric=MetricSpec(
            name=str(metric.get("name", "")),
            stdout_key=str(metric.get("stdout_key", "")),
            higher_is_better=bool(metric.get("higher_is_better", True)),
            baseline_lp=_normalize_baseline(float(metric.get("baseline_lp", 0.0)), metric.get("unit")),
            baseline_ft=_normalize_baseline(float(metric.get("baseline_ft", 0.0)), metric.get("unit")),
            baseline_lora=_normalize_baseline(float(metric.get("baseline_lora", 0.0)), metric.get("unit")),
            unit=metric.get("unit"),
        ),
        search_space=dict(payload.get("search_space") or {}),
        blacklisted_flags=dict(payload.get("blacklisted_flags") or {}),
        orchestrator_context=str(payload.get("orchestrator_context", "")),
        search_context=str(payload.get("search_context", "")),
        coding_context=str(payload.get("coding_context", "")),
        trainer_task=(str(payload["trainer_task"])
                      if payload.get("trainer_task") else None),
    )


if __name__ == "__main__":
    # Unit-style scale check (python -m wraf.task_loader): every unitless task's
    # baselines must land on the trainer's 0-100 percent scale after
    # normalization; physical-unit baselines (e.g. meters) just need to be > 0.
    for _tid in list_available_tasks():
        _m = load_task(_tid).metric
        for _name, _v in (
            ("baseline_lp", _m.baseline_lp),
            ("baseline_ft", _m.baseline_ft),
            ("baseline_lora", _m.baseline_lora),
        ):
            if _m.unit is None:
                assert 1.0 < _v <= 100.0, (
                    f"{_tid}.{_name}={_v} is not on the 0-100 percent scale"
                )
            else:
                assert _v > 0.0, f"{_tid}.{_name}={_v} must be positive"
        scale = "percent scale" if _m.unit is None else f"unit={_m.unit}"
        print(f"[ok] {_tid}: lp={_m.baseline_lp} ft={_m.baseline_ft} "
              f"lora={_m.baseline_lora} ({scale})")
