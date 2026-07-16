from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .hypothesis_engine import Hypothesis
from .llm_backend import LLMBackend, LLMBackendError
from .memory import ExperimentMemory, ExperimentRecord
from .repo_analyst import RepoProfile
from .utils import atomic_write_json, atomic_write_text, extract_json_block

_REPORT_NAME = "WRAF_Scientific_Report.md"
_STATE_NAME = "report_state.json"


@dataclass
class ReportWriter:
    """Maintains a living Markdown scientific report (atomic, crash-safe)."""

    workspace: Path
    llm: LLMBackend
    memory: ExperimentMemory

    @property
    def report_path(self) -> Path:
        return Path(self.workspace) / _REPORT_NAME

    @property
    def state_path(self) -> Path:
        return Path(self.workspace) / _STATE_NAME

    # ------------------ public API ------------------
    def initialize(self, repo_profile: RepoProfile) -> None:
        state = self._load_state()
        if not state:
            state = {
                "model_name": Path(repo_profile.repo_path).name or "wireless-foundation-model",
                "primary_metric": repo_profile.primary_metric,
                "higher_is_better": repo_profile.higher_is_better,
                "baseline_value": repo_profile.baseline_result,
                "baseline_summary": repo_profile.architecture_summary[:600],
                "sections": [],
                "cumulative_findings": "No experiments completed yet.",
                "next_steps": "Awaiting the first approved hypothesis.",
            }
            self._save(state)
        elif (
            repo_profile.baseline_result is not None
            and state.get("baseline_value") != repo_profile.baseline_result
        ):
            # Re-anchor on startup: the profile (task YAML baseline, normalized
            # to the trainer's percent scale, or a measured value persisted by
            # the analyst) is authoritative. Pre-existing state files may hold
            # None or a stale pre-normalization fraction-scale value.
            state["baseline_value"] = repo_profile.baseline_result
            self._save(state)
        print(f"[report] initialized at {self.report_path}")

    def set_baseline(self, value: float | None, summary: str = "") -> None:
        state = self._load_state()
        if not state:
            return
        state["baseline_value"] = value
        if summary:
            state["baseline_summary"] = summary
        self._save(state)
        print(f"[report] baseline set to {value}")

    def append_hypothesis_result(self, record: ExperimentRecord, hypothesis: Hypothesis) -> None:
        state = self._load_state()
        if not state:
            return
        section = {
            "index": len(state["sections"]) + 1,
            "title": hypothesis.title,
            "rationale": hypothesis.scientific_rationale,
            "anchors": hypothesis.literature_anchors,
            "predicted": (
                f"{hypothesis.predicted_metric} {hypothesis.predicted_direction} "
                f"({hypothesis.predicted_magnitude}); risk={hypothesis.estimated_risk}"
            ),
            "null_hypothesis": hypothesis.null_hypothesis,
            "actual": self._format_actual(record, state),
            "verdict": record.scientific_verdict or "(verdict pending)",
            "branch": record.branch,
            "beat_baseline": record.beat_baseline,
        }
        state["sections"].append(section)
        self._save(state)
        print(f"[report] appended H{section['index']}: {hypothesis.title}")
        self.regenerate_cumulative_section()

    def regenerate_cumulative_section(self) -> None:
        state = self._load_state()
        if not state:
            return
        findings, next_steps = self._synthesize_cumulative(state)
        state["cumulative_findings"] = findings
        state["next_steps"] = next_steps
        self._save(state)

    def update_meta_insights(self, insights: list) -> None:
        """Persist the current established-pattern insights into the report (GAP 3)."""
        state = self._load_state()
        if not state:
            return
        rows = []
        for insight in insights:
            to_dict = getattr(insight, "to_dict", None)
            data = to_dict() if callable(to_dict) else dict(insight)
            rows.append(
                {
                    "category": data.get("category", "other"),
                    "pattern": data.get("pattern", ""),
                    "confidence": float(data.get("confidence", 0.0) or 0.0),
                    "supporting": len(data.get("supporting_run_ids", []) or []),
                    "contradicting": len(data.get("contradicting_run_ids", []) or []),
                }
            )
        rows.sort(key=lambda r: r["confidence"], reverse=True)
        state["meta_insights"] = rows
        self._save(state)
        print(f"[report] updated Established Patterns ({len(rows)} insights)")

    # ------------------ internals ------------------
    def _format_actual(self, record: ExperimentRecord, state: dict) -> str:
        metric = state["primary_metric"]
        value = "n/a" if record.primary_value is None else f"{record.primary_value:.4f}"
        baseline = state.get("baseline_value")
        baseline_str = "n/a" if baseline is None else f"{baseline:.4f}"
        verdict = "BEAT baseline" if record.beat_baseline else "did not beat baseline"
        return f"status={record.status}; {metric}={value} (baseline {baseline_str}); {verdict}"

    def _synthesize_cumulative(self, state: dict) -> tuple[str, str]:
        sections = state.get("sections", [])
        if not sections:
            return "No experiments completed yet.", "Awaiting the first approved hypothesis."

        history = self.memory.summarize_for_llm()
        section_digest = "\n".join(
            f"- H{s['index']} {s['title']}: predicted [{s['predicted']}] -> actual [{s['actual']}]"
            for s in sections
        )
        system = "You are a wireless ML researcher. Reply with strict JSON only."
        user = (
            "Synthesize a cumulative findings paragraph and recommended next steps from these "
            "experiments. Be scientific and specific about what was confirmed or rejected.\n\n"
            f"EXPERIMENTS:\n{section_digest}\n\nHISTORY:\n{history}\n\n"
            'Reply as JSON: {"cumulative_findings": str, "next_steps": str}.'
        )
        try:
            parsed = extract_json_block(self.llm.generate(system, user))
        except LLMBackendError as exc:
            print(f"[report] cumulative synthesis failed: {exc}")
            parsed = None
        if isinstance(parsed, dict) and parsed.get("cumulative_findings"):
            return str(parsed.get("cumulative_findings")), str(parsed.get("next_steps", ""))

        winners = [s for s in sections if s.get("beat_baseline")]
        findings = (
            f"{len(sections)} hypotheses tested; {len(winners)} beat baseline. "
            + ("Winners: " + "; ".join(s["title"] for s in winners) if winners else "No winners yet.")
        )
        return findings, "Generate the next hypothesis batch informed by the results above."

    def _load_state(self) -> dict:
        if not self.state_path.exists():
            return {}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def _save(self, state: dict) -> None:
        atomic_write_json(self.state_path, state)
        atomic_write_text(self.report_path, self._render(state))

    def _render(self, state: dict) -> str:
        metric = state.get("primary_metric", "metric")
        direction = "higher is better" if state.get("higher_is_better") else "lower is better"
        baseline = state.get("baseline_value")
        baseline_str = "not yet measured" if baseline is None else f"{baseline:.4f}"
        lines = [
            f"# WRAF Scientific Report — {state.get('model_name', 'model')}",
            "",
            "## Baseline",
            "",
            f"- Primary metric: `{metric}` ({direction})",
            f"- Baseline value: {baseline_str}",
            "",
            state.get("baseline_summary", "").strip(),
            "",
            "## Hypothesis Log",
            "",
        ]
        if not state.get("sections"):
            lines.append("_No hypotheses have been evaluated yet._")
            lines.append("")
        for section in state.get("sections", []):
            anchors = "\n".join(f"  - {a}" for a in section.get("anchors", [])) or "  - (none)"
            lines.extend(
                [
                    f"### H{section['index']}: {section['title']}",
                    "",
                    f"- **Rationale:** {section.get('rationale', '').strip()}",
                    "- **Literature anchors:**",
                    anchors,
                    f"- **Predicted outcome:** {section.get('predicted', '')}",
                    f"- **Null hypothesis:** {section.get('null_hypothesis', '')}",
                    f"- **Actual outcome:** {section.get('actual', '')}",
                    f"- **Scientific verdict:** {section.get('verdict', '').strip()}",
                    f"- **Branch:** `{section.get('branch', '')}`",
                    "",
                ]
            )
        lines.extend(self._render_meta_insights(state))
        lines.extend(
            [
                "## Cumulative Findings",
                "",
                state.get("cumulative_findings", "").strip(),
                "",
                "## Recommended Next Steps",
                "",
                state.get("next_steps", "").strip(),
                "",
            ]
        )
        return "\n".join(lines)

    def _render_meta_insights(self, state: dict) -> list[str]:
        rows = state.get("meta_insights", [])
        lines = ["## Established Patterns", ""]
        if not rows:
            lines.append("_No reusable patterns have been distilled yet._")
            lines.append("")
            return lines
        for row in rows:
            confidence = float(row.get("confidence", 0.0) or 0.0)
            support = row.get("supporting", 0)
            category = row.get("category", "other")
            lines.append(
                f"- **[{category}]** {str(row.get('pattern', '')).strip()} "
                f"(confidence: {confidence * 100:.0f}%, {support} runs)"
            )
        lines.append("")
        return lines
