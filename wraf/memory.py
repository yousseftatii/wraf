from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from .utils import append_jsonl, estimate_tokens, read_jsonl


@dataclass
class ExperimentRecord:
    record_id: str
    hypothesis_id: str
    hypothesis_title: str
    branch: str
    timestamp_utc: str
    status: str
    metrics: dict[str, float]
    primary_value: float | None
    beat_baseline: bool
    scientific_verdict: str
    duration_seconds: float
    hyperparameters: dict = field(default_factory=dict)
    # Task the run belongs to ("" = legacy/untagged record from before tasks
    # were stamped) and which entry point produced it (autopilot | chat | ...).
    task: str = ""
    source: str = "autopilot"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "ExperimentRecord":
        fields = {
            "record_id": "",
            "hypothesis_id": "",
            "hypothesis_title": "",
            "branch": "",
            "timestamp_utc": "",
            "status": "unknown",
            "metrics": {},
            "primary_value": None,
            "beat_baseline": False,
            "scientific_verdict": "",
            "duration_seconds": 0.0,
            "hyperparameters": {},
            "task": "",
            "source": "autopilot",
        }
        fields.update({k: payload.get(k, default) for k, default in fields.items()})
        return cls(**fields)


@dataclass
class ExperimentMemory:
    """Append-only JSONL history of every experiment WRAF runs.

    When ``task`` is set, every read is scoped to that task's records; legacy
    untagged records (``task == ""``) are excluded so one task's history can
    never contaminate another's reasoning. The ledger file itself is shared
    and never rewritten — scoping happens on read.
    """

    workspace: Path
    primary_metric: str
    higher_is_better: bool = True
    task: str = ""
    log_name: str = "experiment_log.jsonl"
    _records: list[ExperimentRecord] = field(default_factory=list)

    @property
    def log_path(self) -> Path:
        return Path(self.workspace) / self.log_name

    def append(self, record: ExperimentRecord) -> None:
        append_jsonl(self.log_path, record.to_dict())
        self._records.append(record)
        print(f"[memory] appended record {record.record_id} status={record.status}")

    def load_all(self) -> list[ExperimentRecord]:
        records = [ExperimentRecord.from_dict(r) for r in read_jsonl(self.log_path)]
        if self.task:
            records = [r for r in records if r.task == self.task]
        self._records = records
        return list(self._records)

    def best_runs(self, n: int = 5) -> list[ExperimentRecord]:
        scored = [r for r in self.load_all() if r.primary_value is not None and r.status == "success"]
        scored.sort(key=lambda r: r.primary_value, reverse=self.higher_is_better)
        return scored[:n]

    def best_value(self) -> float | None:
        best = self.best_runs(1)
        return best[0].primary_value if best else None

    def attempted_titles(self) -> list[str]:
        return [r.hypothesis_title for r in self.load_all()]

    def summarize_for_llm(self, max_tokens: int = 1500) -> str:
        """Compressed history for LLM context: best runs, failures, patterns."""
        records = self.load_all()
        if not records:
            return "No experiments have been run yet. This is the first cycle."

        direction = "higher is better" if self.higher_is_better else "lower is better"
        lines = [
            f"Primary metric: {self.primary_metric} ({direction}).",
            f"Total experiments: {len(records)}.",
            "",
            "Best runs:",
        ]
        for record in self.best_runs(5):
            value = "n/a" if record.primary_value is None else f"{record.primary_value:.4f}"
            config = self._format_hyperparameters(record.hyperparameters)
            suffix = f" | config: {config}" if config else ""
            lines.append(
                f"- {record.hypothesis_title} | {self.primary_metric}={value} "
                f"| branch={record.branch}{suffix}"
            )

        failed = [r for r in records if r.status != "success"]
        if failed:
            lines.append("")
            lines.append("Failed or inconclusive hypotheses (do not repeat):")
            for record in failed[-8:]:
                verdict = record.scientific_verdict.strip().splitlines()
                summary = verdict[0] if verdict else record.status
                lines.append(f"- {record.hypothesis_title} | {record.status} | {summary[:120]}")

        winners = [r for r in records if r.beat_baseline]
        lines.append("")
        lines.append(f"Hypotheses that beat baseline so far: {len(winners)}.")
        if winners:
            lines.append("Emerging direction: " + "; ".join(w.hypothesis_title for w in winners[-3:]))

        text = "\n".join(lines)
        if estimate_tokens(text) > max_tokens:
            budget_chars = max_tokens * 4
            text = text[:budget_chars].rsplit("\n", 1)[0] + "\n...(truncated for context budget)"
        return text

    @staticmethod
    def _format_hyperparameters(hyperparameters: dict | None) -> str:
        if not hyperparameters:
            return ""
        return ", ".join(f"{k}={v}" for k, v in hyperparameters.items())
