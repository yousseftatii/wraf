from __future__ import annotations

import difflib
import re
import uuid
from dataclasses import asdict, dataclass, field
from typing import Literal

from .llm_backend import LLMBackend, LLMBackendError
from .memory import ExperimentRecord
from .repo_analyst import RepoProfile
from .task_loader import TaskSpec
from .utils import extract_json_block, slugify
from .web_search import SearchResult, WebSearchTool

_RISK_WEIGHT = {"low": 1.0, "medium": 2.0, "high": 3.0}
# Deterministic risk penalties used by the final scoring formula (GAP 2).
_RISK_PENALTY = {"low": 0.1, "medium": 0.4, "high": 0.8}
_MAX_NEW_CONTENT_CHARS = 200_000


@dataclass
class ProposedChange:
    file_path: str
    change_type: Literal["modify", "add", "delete"]
    description: str
    diff_preview: str
    new_content: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "ProposedChange":
        return cls(
            file_path=payload.get("file_path", ""),
            change_type=payload.get("change_type", "modify"),
            description=payload.get("description", ""),
            diff_preview=payload.get("diff_preview", ""),
            new_content=payload.get("new_content"),
        )


@dataclass
class Hypothesis:
    id: str
    title: str
    scientific_rationale: str
    literature_anchors: list[str]
    proposed_changes: list[ProposedChange]
    predicted_metric: str
    predicted_direction: Literal["increase", "decrease"]
    predicted_magnitude: str
    null_hypothesis: str
    affected_files: list[str]
    estimated_risk: Literal["low", "medium", "high"]
    score: float = 0.0
    novelty_score: float = 0.0
    expected_gain_score: float = 0.0
    risk_penalty: float = 0.0
    similarity_penalty: float = 0.0
    final_score: float = 0.0
    hyperparameters: dict = field(default_factory=dict)
    # Which entry point produced this hypothesis: "autopilot" (autonomous loop)
    # or "chat" (a human request via chat mode). Drives the source badge in the UI.
    source: str = "autopilot"
    # Optional explicit routing override ("code"|"hyperparameter"). Empty means the
    # classifier decides deterministically. Chat requests set this so a human-asked
    # architecture/loss change reaches the coding agent regardless of keyword match.
    change_kind: str = ""
    # Flags the coding agent actually implemented on this hypothesis's branch
    # THIS cycle (flag name without dashes -> short description). Populated by the
    # orchestrator after a successful code edit; consumed by ExperimentRunner to
    # enable the new behavior on the training command. Runtime-only (not persisted
    # meaningfully) — the wire that makes a code change reach the trainer.
    coding_agent_flags: dict = field(default_factory=dict)

    def slug(self) -> str:
        return slugify(self.title)

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["proposed_changes"] = [c.to_dict() for c in self.proposed_changes]
        return payload

    @classmethod
    def from_dict(cls, payload: dict) -> "Hypothesis":
        return cls(
            id=payload.get("id", str(uuid.uuid4())),
            title=payload.get("title", "Untitled hypothesis"),
            scientific_rationale=payload.get("scientific_rationale", ""),
            literature_anchors=list(payload.get("literature_anchors", [])),
            proposed_changes=[ProposedChange.from_dict(c) for c in payload.get("proposed_changes", [])],
            predicted_metric=payload.get("predicted_metric", ""),
            predicted_direction=payload.get("predicted_direction", "increase"),
            predicted_magnitude=payload.get("predicted_magnitude", ""),
            null_hypothesis=payload.get("null_hypothesis", ""),
            affected_files=list(payload.get("affected_files", [])),
            estimated_risk=payload.get("estimated_risk", "medium"),
            score=float(payload.get("score", 0.0)),
            novelty_score=float(payload.get("novelty_score", 0.0)),
            expected_gain_score=float(payload.get("expected_gain_score", 0.0)),
            risk_penalty=float(payload.get("risk_penalty", 0.0)),
            similarity_penalty=float(payload.get("similarity_penalty", 0.0)),
            final_score=float(payload.get("final_score", 0.0)),
            hyperparameters=dict(payload.get("hyperparameters", {}) or {}),
            source=str(payload.get("source", "autopilot") or "autopilot"),
            change_kind=str(payload.get("change_kind", "") or ""),
            coding_agent_flags=dict(payload.get("coding_agent_flags", {}) or {}),
        )


# Keywords that mark a hypothesis as a source-code change (loss / architecture)
# rather than a pure hyperparameter tweak.
_CODE_CHANGE_KEYWORDS = (
    "regulariz", "rank reg", "rank-reg", "loss term", "auxiliary loss", "aux loss",
    "reconstruction", "architecture", "activation function", "new layer",
    "embedding rank", "contrastive", "code change", "loss function",
)


def classify_change_kind(hypothesis: "Hypothesis") -> str:
    """Classify a hypothesis as a ``"code"`` or ``"hyperparameter"`` change.

    PRIMARY signal is the hypothesis's own explicit ``change_kind`` — the
    synthesis LLM now states its intent structurally (``_task_synthesis_prompt``
    requires the field), and chat mode sets it directly. When present it is
    trusted verbatim and nothing else is consulted.

    The keyword scan below is a LAST-RESORT SAFETY NET only, reached solely when
    ``change_kind`` is empty (malformed / legacy LLM output). It is deliberately
    demoted from its former role as the primary classifier — keyword sniffing is
    what previously misrouted genuine loss/head changes and false-positived pure
    hyperparameter ablations (e.g. a title containing "regularization").

    (Whether a proposed hyperparameter needs a NEW CLI flag is decided against
    the repo's real argparse surface by the orchestrator, not here.)
    """
    # 1. Trust the LLM's / chat's explicit structured intent — skip everything else.
    if hypothesis.change_kind in ("code", "hyperparameter"):
        return hypothesis.change_kind
    # 2. Explicit file edits are unambiguously a code change.
    if hypothesis.proposed_changes:
        return "code"
    # 3. Safety net: keyword scan, only when no structured signal exists at all.
    text = f"{hypothesis.title} {hypothesis.scientific_rationale}".lower()
    if any(kw in text for kw in _CODE_CHANGE_KEYWORDS):
        return "code"
    return "hyperparameter"


@dataclass
class HypothesisEngine:
    """Synthesizes ranked, literature-grounded hypotheses for the model."""

    llm: LLMBackend
    search: WebSearchTool
    queries_per_batch: int = 4
    task_spec: TaskSpec | None = None

    def generate(
        self,
        repo_profile: RepoProfile,
        experiment_history: list[ExperimentRecord],
        n_hypotheses: int = 3,
        history_summary: str = "",
        meta_summary: str = "",
        meta_insights: list | None = None,
    ) -> list[Hypothesis]:
        grounded_axis = self._grounded_untried_axis(meta_insights or [], experiment_history)
        if grounded_axis is not None:
            print("[hypo] skipping literature search, sufficient ledger/meta grounding "
                  f"(high-confidence pattern on untried axis: {grounded_axis})")
            findings: list[SearchResult] = []
        else:
            findings = self._gather_literature(repo_profile)
        attempted = [r.hypothesis_title for r in experiment_history]
        raw = self._synthesize(
            repo_profile, findings, attempted, n_hypotheses, history_summary, meta_summary
        )
        candidates = self._materialize(raw, repo_profile, findings)
        candidates = self._filter_attempted(candidates, attempted)
        self._score_candidates(candidates, experiment_history)
        candidates.sort(key=lambda h: h.final_score, reverse=True)
        top = candidates[:n_hypotheses]
        print(f"[hypo] generated {len(candidates)} candidates, returning top {len(top)}")
        return top

    def _grounded_untried_axis(
        self, insights: list, history: list[ExperimentRecord]
    ) -> str | None:
        """Search-space axis justifying a literature-free cycle, or None.

        Cost gate (selective agent invocation): the literature search step is
        skipped ONLY when an established meta-insight with confidence > 0.7
        targets a concrete search-space axis that still has untried candidate
        values, and there is real run history to synthesize from — i.e. the
        ledger + pattern already ground the next hypothesis. Conservative by
        construction: no task, no insights, no history, unknown axis, or a
        fully-explored axis all return None, and the engine searches exactly
        as before.
        """
        if self.task_spec is None or not insights or not history:
            return None
        space = {
            _norm_key(flag): {str(v) for v in values}
            for flag, values in self.task_spec.search_space.items()
        }
        tried: dict[str, set[str]] = {}
        for record in history:
            for key, value in (record.hyperparameters or {}).items():
                tried.setdefault(_norm_key(key), set()).add(str(value))
        for insight in insights:
            confidence = float(getattr(insight, "confidence", 0.0) or 0.0)
            axis = _norm_key(str(getattr(insight, "category", "")))
            if confidence <= 0.7 or axis not in space:
                continue
            if space[axis] - tried.get(axis, set()):
                return axis
        return None

    # ------------------ literature ------------------
    def _gather_literature(self, repo_profile: RepoProfile) -> list[SearchResult]:
        queries = self._build_queries(repo_profile)
        findings: list[SearchResult] = []
        for query in queries[: self.queries_per_batch]:
            findings.extend(self.search.search(query, n=4))
        # De-duplicate by URL while preserving order.
        seen: set[str] = set()
        unique: list[SearchResult] = []
        for result in findings:
            if result.url and result.url not in seen:
                seen.add(result.url)
                unique.append(result)
        return unique

    def _build_queries(self, repo_profile: RepoProfile) -> list[str]:
        system = "You craft concise web search queries and reply with strict JSON only."
        user = (
            "Propose 4 focused wireless-ML literature search queries that could reveal improvements "
            "to this model across architecture, training, data, and loss design. Reply as JSON: "
            '{"queries": ["...", "..."]}.\n\n'
            f"ARCHITECTURE:\n{repo_profile.architecture_summary[:1500]}\n\n"
            f"DATA PIPELINE:\n{repo_profile.data_pipeline_summary[:1000]}\n"
            f"LOSSES: {', '.join(repo_profile.loss_functions) or 'unknown'}"
        )
        try:
            parsed = extract_json_block(self.llm.generate(system, user))
            if isinstance(parsed, dict) and isinstance(parsed.get("queries"), list):
                queries = [str(q) for q in parsed["queries"] if str(q).strip()]
                if queries:
                    return queries
        except LLMBackendError as exc:
            print(f"[hypo] query generation failed, using defaults: {exc}")
        if self.task_spec is not None:
            return self._queries_from_search_context(self.task_spec.search_context)
        return [
            "transformer positional encoding channel estimation 2024",
            "self-supervised pretraining wireless signal classification",
            "data augmentation SNR robustness deep learning receiver",
            "loss function imbalanced modulation classification",
        ]

    @staticmethod
    def _queries_from_search_context(search_context: str) -> list[str]:
        """Fallback search queries derived from the task's search_context block.

        Each 'Keywords:' phrase becomes one query anchored on the task domain;
        with no keywords, the whole context collapses to a single query.
        """
        text = " ".join(search_context.split())
        domain = ""
        keywords: list[str] = []
        domain_match = re.search(r"Domain:\s*(.+?)(?:\s+(?:Venues|Keywords):|$)", text)
        if domain_match:
            domain = domain_match.group(1).strip().rstrip(".")
        kw_match = re.search(r"Keywords:\s*(.+?)$", text)
        if kw_match:
            keywords = [k.strip().rstrip(".") for k in kw_match.group(1).split(",") if k.strip()]
        if keywords:
            anchor = keywords[-1]
            return [f"{kw} {anchor}" if kw != anchor else kw for kw in keywords[:4]]
        return [domain or text[:120]]

    # ------------------ synthesis ------------------
    def _synthesize(
        self,
        repo_profile: RepoProfile,
        findings: list[SearchResult],
        attempted: list[str],
        n_hypotheses: int,
        history_summary: str = "",
        meta_summary: str = "",
    ) -> list[dict]:
        literature = "\n".join(
            f"- [{i}] {r.title} | {r.url} | {r.snippet[:200]}" for i, r in enumerate(findings)
        ) or "No external results retrieved; rely on repository observations."
        attempted_block = "\n".join(f"- {t}" for t in attempted) or "None yet."
        context_block = self._memory_context_block(history_summary, meta_summary)

        if self.task_spec is not None:
            system, user = self._task_synthesis_prompt(
                repo_profile, literature, attempted_block, n_hypotheses, self.task_spec, context_block
            )
        else:
            system, user = self._generic_synthesis_prompt(
                repo_profile, literature, attempted_block, n_hypotheses, context_block
            )
        try:
            parsed = extract_json_block(self.llm.generate(system, user))
        except LLMBackendError as exc:
            # Propagate instead of returning []: the orchestrator must be able
            # to tell a dead LLM backend (stop the unattended loop) apart from
            # a parseable-but-empty generation (retry within the cycle).
            print(f"[hypo] synthesis failed (LLM backend error): {exc}")
            raise
        if isinstance(parsed, dict) and isinstance(parsed.get("hypotheses"), list):
            return [h for h in parsed["hypotheses"] if isinstance(h, dict)]
        if isinstance(parsed, list):
            return [h for h in parsed if isinstance(h, dict)]
        return []

    def _generic_synthesis_prompt(
        self,
        repo_profile: RepoProfile,
        literature: str,
        attempted_block: str,
        n_hypotheses: int,
        context_block: str = "",
    ) -> tuple[str, str]:
        direction = "higher is better" if repo_profile.higher_is_better else "lower is better"
        system = (
            "You. Wireless ML research agent. Task: propose next experiment.\n"
            "Output: strict JSON only. No fluff. No restate input. No markdown.\n"
            "Prefer candidates that change config OR code. Do not default to "
            "hyperparameter-only changes -- favor architecture/loss changes when literature supports it."
        )
        user = (
            f"PRIMARY METRIC: {repo_profile.primary_metric} ({direction}).\n"
            f"ARCHITECTURE:\n{repo_profile.architecture_summary[:2500]}\n\n"
            f"DATA PIPELINE:\n{repo_profile.data_pipeline_summary[:1200]}\n\n"
            f"LOSS FUNCTIONS: {', '.join(repo_profile.loss_functions) or 'unknown'}\n"
            f"TRAINING CLI ARGS: {', '.join(sorted(repo_profile.training_cli)) or 'unknown'}\n"
            f"KEY FILES: {', '.join(repo_profile.file_tree[:40])}\n\n"
            f"LITERATURE FINDINGS:\n{literature}\n\n"
            f"{context_block}"
            f"ALREADY ATTEMPTED (never repeat):\n{attempted_block}\n\n"
            f"Propose {n_hypotheses + 2} distinct hypotheses spanning architecture, training loop, "
            "data pipeline, loss, and config. Each MUST be grounded in a literature finding or a "
            "specific repository observation. Reply as JSON:\n"
            '{"hypotheses": [{'
            '"title": str, "scientific_rationale": str, '
            '"literature_anchors": [str], "predicted_metric": str, '
            '"predicted_direction": "increase"|"decrease", "predicted_magnitude": str, '
            '"null_hypothesis": str, "estimated_risk": "low"|"medium"|"high", '
            '"predicted_impact": float, "feasibility": float, "expected_gain": float, '
            '"proposed_changes": [{"file_path": str, "change_type": "modify"|"add"|"delete", '
            '"description": str, "new_content": str}]'
            "}]}\n"
            "expected_gain is YOUR self-rated confidence from 0.0 to 1.0 that this change improves "
            "the primary metric by the predicted magnitude.\n"
            "For modify/add changes, new_content MUST be the COMPLETE file content after the change. "
            "estimated_risk: low=config only, high=architecture change."
        )
        return system, user

    def _task_synthesis_prompt(
        self,
        repo_profile: RepoProfile,
        literature: str,
        attempted_block: str,
        n_hypotheses: int,
        task_spec: TaskSpec,
        context_block: str = "",
    ) -> tuple[str, str]:
        baseline = repo_profile.baseline_result
        if not isinstance(baseline, (int, float)):
            baseline = task_spec.metric.baseline_lora
        baseline_str = f"{baseline:.4f}"
        direction = "higher is better" if task_spec.metric.higher_is_better else "lower is better"
        search_space_block = "\n".join(
            f"- {flag}: one of {', '.join(str(v) for v in values)}"
            for flag, values in task_spec.search_space.items()
        )
        blacklist_block = "\n".join(
            f"- {flag}: {' '.join(str(reason).split())}"
            for flag, reason in task_spec.blacklisted_flags.items()
        ) or "None."
        system = (
            "You. ML research agent. Task: propose next experiment.\n"
            f"Input: ledger (past results), lit search hits, task={task_spec.task_id} "
            f"baseline={baseline_str}.\n"
            "Output: strict JSON only. No fluff. No restate input. No markdown. JSON only. Max 5.\n"
            "Each candidate cites the ledger or a lit anchor.\n"
            "Prefer candidates that change config OR code. Do not always default to "
            "hyperparameter-only changes -- favor architecture/loss changes when literature supports it."
        )
        user = (
            f"TASK (FIXED): {task_spec.task_id} -- {task_spec.display_name}.\n"
            f"{task_spec.orchestrator_context.strip()}\n"
            f"PRIMARY METRIC: {task_spec.metric.name} ({direction}).\n"
            f"BASELINE TO BEAT: {baseline_str}.\n\n"
            "FIXED (never propose changing these): the task, the model architecture "
            f"({task_spec.model.architecture}), the fine-tuning regime, the preprocessed "
            "dataset, and the pretrained checkpoint.\n\n"
            "TWO change kinds are allowed:\n"
            "(A) HYPERPARAMETER: values from the search space below.\n"
            "(B) CODE: a loss/architecture edit a coding agent implements. Safe to modify: "
            f"{', '.join(task_spec.model.safe_to_modify)}. Never touch: "
            f"{', '.join(task_spec.model.do_not_touch)}. "
            "Favor (B) when literature supports it.\n\n"
            f"HYPERPARAMETER search space (kind A):\n{search_space_block}\n\n"
            f"BLACKLISTED FLAGS (never propose, with reasons):\n{blacklist_block}\n\n"
            f"EXPERIMENT HISTORY (ground every hypothesis in these results):\n{attempted_block}\n\n"
            f"LITERATURE FINDINGS:\n{literature}\n\n"
            f"{context_block}"
            "SCIENTIFIC GROUNDING IS REQUIRED: every hypothesis must cite either (a) a pattern in "
            "the experiment history above, or (b) a literature finding (reference its anchor). "
            "Pure random search is not acceptable.\n\n"
            f"Propose {n_hypotheses + 2} distinct configurations. Reply as JSON:\n"
            '{"hypotheses": [{'
            '"title": str, "scientific_rationale": str, '
            '"literature_anchors": [str], "predicted_metric": str, '
            '"predicted_direction": "increase"|"decrease", "predicted_magnitude": str, '
            '"null_hypothesis": str, "estimated_risk": "low"|"medium"|"high", '
            '"change_kind": "code"|"hyperparameter", '
            '"predicted_impact": float, "feasibility": float, "expected_gain": float, '
            '"hyperparameters": {<flag from the search space>: <value>}'
            "}]}\n"
            "change_kind is REQUIRED on every hypothesis and decides routing: "
            "'code' = the change needs a NEW mechanism NOT expressible via the listed "
            "search-space flags (a new loss like focal/LDAM, a new head like cosine/ArcFace, "
            "a new architecture component) — a coding agent implements it from your title + "
            "rationale, so describe the mechanism precisely there. 'hyperparameter' = the change "
            "uses ONLY flags already in the search space above. A code hypothesis may still list "
            "hyperparameters for its base config (e.g. lora-rank), but it MUST set change_kind='code'.\n"
            "expected_gain is YOUR self-rated confidence from 0.0 to 1.0 that this configuration "
            "beats the baseline by the predicted magnitude.\n"
            "Only include hyperparameter keys you intend to change; omit the rest. "
            "estimated_risk: low=small change from a known-good config, high=far from anything tried."
        )
        return system, user

    def _materialize(
        self,
        raw: list[dict],
        repo_profile: RepoProfile,
        findings: list[SearchResult],
    ) -> list[Hypothesis]:
        hypotheses: list[Hypothesis] = []
        for item in raw:
            changes = self._build_changes(item.get("proposed_changes", []), repo_profile)
            hyperparameters = self._sanitize_hyperparameters(item.get("hyperparameters", {}))
            if not changes and not hyperparameters:
                continue
            rationale = str(item.get("scientific_rationale", "")).strip()
            if not rationale:
                continue
            anchors = [str(a) for a in item.get("literature_anchors", []) if str(a).strip()]
            anchors = self._ensure_anchor(anchors, findings, changes)
            predicted_metric = str(item.get("predicted_metric") or repo_profile.primary_metric)
            direction = item.get("predicted_direction")
            if direction not in {"increase", "decrease"}:
                direction = "increase" if repo_profile.higher_is_better else "decrease"
            risk = item.get("estimated_risk", "medium")
            if risk not in _RISK_WEIGHT:
                risk = "medium"
            null_hypothesis = str(item.get("null_hypothesis", "")).strip() or (
                f"No statistically meaningful change in {predicted_metric} versus baseline; "
                "the proposed mechanism does not help this model."
            )
            hypothesis = Hypothesis(
                id=str(uuid.uuid4()),
                title=str(item.get("title", "Untitled hypothesis")).strip(),
                scientific_rationale=rationale,
                literature_anchors=anchors,
                proposed_changes=changes,
                predicted_metric=predicted_metric,
                predicted_direction=direction,
                predicted_magnitude=str(item.get("predicted_magnitude", "unspecified")),
                null_hypothesis=null_hypothesis,
                affected_files=[c.file_path for c in changes],
                estimated_risk=risk,
                score=self._score(item, risk),
                expected_gain_score=_clamp01(
                    item.get("expected_gain", item.get("predicted_impact", 0.5))
                ),
                hyperparameters=hyperparameters,
                change_kind=self._sanitize_change_kind(item.get("change_kind")),
            )
            hypotheses.append(hypothesis)
        return hypotheses

    @staticmethod
    def _sanitize_change_kind(raw) -> str:
        """Trust only the two valid structured values; anything else is empty.

        An empty result makes ``classify_change_kind`` fall back to its keyword
        safety net, so a malformed LLM field degrades gracefully instead of
        forcing a wrong route.
        """
        value = str(raw or "").strip().lower()
        return value if value in ("code", "hyperparameter") else ""

    def _build_changes(self, raw_changes: list, repo_profile: RepoProfile) -> list[ProposedChange]:
        changes: list[ProposedChange] = []
        for raw in raw_changes:
            if not isinstance(raw, dict):
                continue
            file_path = str(raw.get("file_path", "")).strip().lstrip("/")
            if not file_path or ".." in _path_parts(file_path):
                continue
            change_type = raw.get("change_type", "modify")
            if change_type not in {"modify", "add", "delete"}:
                change_type = "modify"
            new_content = raw.get("new_content")
            if isinstance(new_content, str) and len(new_content) > _MAX_NEW_CONTENT_CHARS:
                continue
            if change_type != "delete" and not new_content:
                continue
            original = repo_profile.raw_file_contents.get(file_path, "")
            diff_preview = _make_diff(file_path, original, new_content, change_type)
            changes.append(
                ProposedChange(
                    file_path=file_path,
                    change_type=change_type,
                    description=str(raw.get("description", "")).strip(),
                    diff_preview=diff_preview,
                    new_content=None if change_type == "delete" else str(new_content),
                )
            )
        return changes

    @staticmethod
    def _sanitize_hyperparameters(raw) -> dict:
        """Coerce an LLM-proposed hyperparameter mapping to clean scalar values."""
        if not isinstance(raw, dict):
            return {}
        clean: dict[str, object] = {}
        for key, value in raw.items():
            name = str(key).strip().lstrip("-").replace("_", "-")
            if not name:
                continue
            if isinstance(value, bool):
                clean[name] = value
            elif isinstance(value, (int, float)):
                clean[name] = value
            elif isinstance(value, str) and value.strip():
                clean[name] = value.strip()
        return clean

    def _ensure_anchor(
        self,
        anchors: list[str],
        findings: list[SearchResult],
        changes: list[ProposedChange],
    ) -> list[str]:
        if anchors:
            return anchors
        if findings:
            return [findings[0].url]
        return [f"repo:{changes[0].file_path}"]

    def _score(self, item: dict, risk: str) -> float:
        impact = _clamp01(item.get("predicted_impact", 0.5))
        feasibility = _clamp01(item.get("feasibility", 0.5))
        return (impact * feasibility) / _RISK_WEIGHT[risk]

    @staticmethod
    def _memory_context_block(history_summary: str, meta_summary: str) -> str:
        """Two clearly-separated context sections: raw history vs established patterns."""
        parts: list[str] = []
        if history_summary.strip():
            parts.append(f"RAW EXPERIMENT HISTORY (individual run outcomes):\n{history_summary.strip()}")
        if meta_summary.strip():
            parts.append(
                "ESTABLISHED PATTERNS (meta-insights distilled across runs):\n"
                f"{meta_summary.strip()}"
            )
        return ("\n\n".join(parts) + "\n\n") if parts else ""

    def _score_candidates(
        self, candidates: list[Hypothesis], experiment_history: list[ExperimentRecord]
    ) -> None:
        """Deterministically score each candidate; code ranks, LLM only proposes (GAP 2).

        final_score = (0.4*novelty + 0.4*expected_gain) * (1-risk_penalty) * (1-similarity_penalty)
        """
        past_tokens = [_tokenize(r.hypothesis_title) for r in experiment_history]
        failed_tokens = [
            _tokenize(r.hypothesis_title)
            for r in experiment_history
            if r.status != "success"
        ]
        for h in candidates:
            tokens = _tokenize(f"{h.title} {h.scientific_rationale}")
            novelty_sim = max((_jaccard(tokens, t) for t in past_tokens), default=0.0)
            similarity = max((_jaccard(tokens, t) for t in failed_tokens), default=0.0)
            h.novelty_score = round(1.0 - novelty_sim, 4)
            h.similarity_penalty = round(similarity, 4)
            h.risk_penalty = _RISK_PENALTY.get(h.estimated_risk, 0.4)
            gain = _clamp01(h.expected_gain_score)
            h.expected_gain_score = round(gain, 4)
            final = (
                (0.4 * h.novelty_score + 0.4 * gain)
                * (1.0 - h.risk_penalty)
                * (1.0 - h.similarity_penalty)
            )
            h.final_score = round(final, 4)
            h.score = h.final_score
            print(
                f"[hypo] candidate={h.title!r} novelty={h.novelty_score:.2f} "
                f"gain={gain:.2f} risk_pen={h.risk_penalty:.2f} "
                f"sim_pen={h.similarity_penalty:.2f} \u2192 score={h.final_score:.2f}"
            )

    def _filter_attempted(self, hypotheses: list[Hypothesis], attempted: list[str]) -> list[Hypothesis]:
        attempted_norm = {slugify(t) for t in attempted}
        kept: list[Hypothesis] = []
        for hypothesis in hypotheses:
            if slugify(hypothesis.title) in attempted_norm:
                print(f"[hypo] skipping already-attempted hypothesis: {hypothesis.title}")
                continue
            kept.append(hypothesis)
        return kept


def _path_parts(path: str) -> list[str]:
    return path.replace("\\", "/").split("/")


def _norm_key(flag: str) -> str:
    """Normalize a flag/axis label for comparison (lora_rank == lora-rank)."""
    return str(flag).strip().lower().lstrip("-").replace("_", "-")


_STOPWORDS = frozenset(
    {"the", "and", "for", "with", "from", "this", "that", "into", "via", "per", "using"}
)


def _tokenize(text: str) -> set[str]:
    """Lowercased alphanumeric tokens (len>2, stopwords dropped) for text overlap."""
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {t for t in tokens if len(t) > 2 and t not in _STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    """Token Jaccard similarity in [0, 1]; no embeddings required."""
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union else 0.0


def _clamp01(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.5
    return max(0.0, min(1.0, number))


def _make_diff(file_path: str, original: str, new_content, change_type: str) -> str:
    if change_type == "delete":
        new_text = ""
    else:
        new_text = str(new_content or "")
    diff = difflib.unified_diff(
        original.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{file_path}",
        tofile=f"b/{file_path}" if change_type != "delete" else "/dev/null",
        n=3,
    )
    text = "".join(diff)
    if not text.strip():
        return f"(no textual diff for {file_path})"
    return text
