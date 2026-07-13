from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .llm_backend import LLMBackend, LLMBackendError
from .memory import ExperimentMemory, ExperimentRecord
from .utils import append_jsonl, extract_json_block, read_jsonl


@dataclass
class MetaInsight:
    """A reusable, evidence-backed pattern distilled from many experiments."""

    insight_id: str
    # Free-form axis label (e.g. "lora_rank", "learning_rate", "loss_fn");
    # "other" when the LLM omits or blanks it.
    category: str
    pattern: str
    confidence: float
    supporting_run_ids: list[str] = field(default_factory=list)
    contradicting_run_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "MetaInsight":
        category = str(payload.get("category") or "other").strip() or "other"
        return cls(
            insight_id=str(payload.get("insight_id") or uuid.uuid4()),
            category=category,
            pattern=str(payload.get("pattern", "")).strip(),
            confidence=_clamp01(payload.get("confidence", 0.0)),
            supporting_run_ids=[str(r) for r in payload.get("supporting_run_ids", []) if str(r).strip()],
            contradicting_run_ids=[
                str(r) for r in payload.get("contradicting_run_ids", []) if str(r).strip()
            ],
        )


@dataclass
class MetaMemory:
    """Distills and stores reusable patterns across experiments (GAP 3).

    Patterns live in ``meta_memory_{task}.jsonl`` when a task is set (falling
    back to ``meta_memory.jsonl`` for generic runs) — insights never cross
    tasks. Appends are atomic; last write per ``insight_id`` wins. Every
    failure mode (no records, LLM offline, malformed JSON) logs and degrades
    gracefully so the orchestrator loop never crashes.
    """

    workspace: Path
    llm: LLMBackend
    memory: ExperimentMemory
    task: str = ""
    log_name: str = "meta_memory.jsonl"

    @property
    def log_path(self) -> Path:
        name = f"meta_memory_{self.task}.jsonl" if self.task else self.log_name
        return Path(self.workspace) / name

    def load_all_insights(self) -> list[MetaInsight]:
        by_id: dict[str, MetaInsight] = {}
        for row in read_jsonl(self.log_path):
            insight = MetaInsight.from_dict(row)
            if insight.insight_id and insight.pattern:
                by_id[insight.insight_id] = insight
        return list(by_id.values())

    def extract_insights(self) -> list[MetaInsight]:
        """Ask the LLM to propose/update/confirm/contradict reusable patterns."""
        records = self.memory.load_all()
        existing = self.load_all_insights()
        if not records:
            return existing

        system = "You are a wireless ML research scientist. Reply with strict JSON only."
        user = (
            "Distill reusable, generalizable patterns from these experiments. Propose new "
            "insights, or update/confirm/contradict existing ones. Each insight must be backed "
            "by specific runs.\n\n"
            f"EXISTING INSIGHTS:\n{self._existing_digest(existing)}\n\n"
            f"EXPERIMENTS:\n{self._records_digest(records)}\n\n"
            'Reply as JSON: {"insights": [{'
            '"insight_id": str (reuse an existing id to update it, else omit for a new one), '
            '"category": str (short axis label, e.g. "lora_rank", "learning_rate", "loss_fn", "other"), '
            '"pattern": str (e.g. "lora_rank=32 outperforms 64 at lr=1e-4"), '
            '"confidence": float (0-1, higher when more runs agree), '
            '"supporting_run_ids": [str], "contradicting_run_ids": [str]}]}'
        )
        try:
            parsed = extract_json_block(self.llm.generate(system, user))
        except LLMBackendError as exc:
            print(f"[memory] meta-insight extraction failed (LLM offline?): {exc}")
            return existing

        items = self._extract_items(parsed)
        if not items:
            print("[memory] meta-insight extraction returned no usable insights")
            return existing

        existing_ids = {i.insight_id for i in existing}
        appended = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            insight = self._coerce(item, existing_ids)
            if insight is None:
                continue
            append_jsonl(self.log_path, insight.to_dict())
            existing_ids.add(insight.insight_id)
            appended += 1
            print(
                f"[memory] meta-insight {insight.insight_id} category={insight.category} "
                f"confidence={insight.confidence:.2f}"
            )
        print(f"[memory] extracted/updated {appended} meta-insight(s)")
        return self.load_all_insights()

    def summarize_meta_for_llm(self, max_insights: int = 5) -> str:
        """Compact block of the highest-confidence established patterns."""
        insights = self.load_all_insights()
        if not insights:
            return "No established patterns yet."
        insights.sort(key=lambda i: i.confidence, reverse=True)
        lines = ["Established patterns:"]
        for insight in insights[:max_insights]:
            runs = len(insight.supporting_run_ids)
            lines.append(
                f"- {insight.pattern} (confidence: {insight.confidence * 100:.0f}%, {runs} runs)"
            )
        return "\n".join(lines)

    # ------------------ internals ------------------
    @staticmethod
    def _extract_items(parsed) -> list:
        if isinstance(parsed, dict) and isinstance(parsed.get("insights"), list):
            return parsed["insights"]
        if isinstance(parsed, list):
            return parsed
        return []

    @staticmethod
    def _coerce(item: dict, existing_ids: set[str]) -> MetaInsight | None:
        pattern = str(item.get("pattern", "")).strip()
        if not pattern:
            return None
        insight = MetaInsight.from_dict(item)
        raw_id = str(item.get("insight_id") or "").strip()
        if not raw_id or raw_id not in existing_ids:
            # New insight (or unknown id): mint a fresh id unless it already exists.
            insight.insight_id = raw_id if raw_id and raw_id not in existing_ids else str(uuid.uuid4())
        return insight

    @staticmethod
    def _existing_digest(insights: list[MetaInsight]) -> str:
        if not insights:
            return "None yet."
        return "\n".join(
            f"- [{i.insight_id}] ({i.category}) {i.pattern} "
            f"(confidence {i.confidence:.2f}, {len(i.supporting_run_ids)} supporting)"
            for i in insights
        )

    @staticmethod
    def _records_digest(records: list[ExperimentRecord]) -> str:
        lines = []
        for record in records:
            value = "n/a" if record.primary_value is None else f"{record.primary_value:.4f}"
            config = ", ".join(f"{k}={v}" for k, v in (record.hyperparameters or {}).items())
            config_suffix = f" | {config}" if config else ""
            lines.append(
                f"- id={record.record_id} | {record.hypothesis_title} | status={record.status} "
                f"| value={value} | beat_baseline={record.beat_baseline}{config_suffix}"
            )
        return "\n".join(lines) or "None yet."


def _clamp01(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, number))
