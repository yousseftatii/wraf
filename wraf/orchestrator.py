from __future__ import annotations

import datetime
import time
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path

from .branch_manager import BranchManager, BranchManagerError
from .coding_agent import apply_hypothesis
from .orchestrator_agent import orchestrate_autopilot_step, orchestrate_chat
from .experiment_runner import ExperimentRunner, RunResult
from .hypothesis_engine import Hypothesis, classify_change_kind
from .llm_backend import LLMBackend, LLMBackendError, build_backend
from .memory import ExperimentMemory, ExperimentRecord
from .meta_memory import MetaMemory
from .repo_analyst import RepoAnalyst, RepoProfile
from .report_writer import ReportWriter
from .task_loader import TaskSpec
from .web_search import WebSearchTool, build_search_tool
from .web_ui import UIState
from .utils import env_str

_MAX_REJECTION_RETRIES = 2
# Fail-loud guard for unattended runs: after this many CONSECUTIVE cycles whose
# hypothesis generation died on LLMBackendError (rate limit / auth / outage),
# stop cleanly instead of hammering a dead API all night.
_MAX_CONSECUTIVE_LLM_FAILURES = 3
# Pause between LLM-failure cycles so a transient rate limit can clear without
# burning all _MAX_CONSECUTIVE_LLM_FAILURES strikes within seconds.
_LLM_FAILURE_BACKOFF_SECONDS = 60.0


@dataclass
class WRAFConfig:
    max_cycles: int | None = None
    target_metric_value: float | None = None
    max_wall_time_seconds: float | None = None
    n_hypotheses_per_batch: int = 3
    merge_winners: bool = True
    keep_losing_branches: bool = False
    measure_baseline: bool = True
    re_analyze: bool = False
    # Headless autopilot: approve each generated hypothesis without blocking on
    # the UI gate. Opt-in via --auto-approve only; never the default. Chat mode
    # and manually-gated autopilot are unaffected when False.
    auto_approve: bool = False
    # Stop once cumulative TRAINING-subprocess time (GPU time, excluding LLM
    # calls / search / git / idle) reaches this many hours. None = no limit.
    # This is the number comparable to the random-search benchmark's GPU-hours;
    # max_wall_time_seconds measures everything and is a different quantity.
    max_training_gpu_hours: float | None = None


class Orchestrator:
    """Wires all WRAF modules into the human-in-the-loop research loop."""

    def __init__(
        self,
        repo_path: str | Path,
        workspace: str | Path,
        config: WRAFConfig,
        ui_state: UIState,
        llm: LLMBackend | None = None,
        search: WebSearchTool | None = None,
        mode: str = "autopilot",
        task_spec: TaskSpec | None = None,
    ) -> None:
        self.repo_path = Path(repo_path).resolve()
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.ui = ui_state
        self.task_spec = task_spec
        self.mode = "chat" if str(mode).strip().lower() == "chat" else "autopilot"
        self.llm = llm or build_backend()
        self.search = search or build_search_tool(
            domain_hint=task_spec.domain_hint() if task_spec is not None else ""
        )

        self.analyst = RepoAnalyst(
            self.repo_path,
            self.workspace,
            self.llm,
            task_id=task_spec.task_id if task_spec is not None else None,
        )
        self.repo_profile: RepoProfile | None = None
        self.memory: ExperimentMemory | None = None
        self.meta_memory: MetaMemory | None = None
        self.branches = BranchManager(self.repo_path)
        self.report: ReportWriter | None = None
        self._start_time = 0.0
        # Cumulative duration of training subprocesses only (RunResult
        # .duration_seconds) — the GPU-hours figure the random-search
        # comparison uses. Wall-clock elapsed is tracked separately.
        self._training_gpu_seconds = 0.0
        self._baseline: float | None = None
        # Consecutive cycles whose proposal phase died on LLMBackendError, and
        # whether the most recent failed proposal was such a backend death.
        self._llm_failure_streak = 0
        self._proposal_llm_failure = False
        self._meta_interval = self._read_meta_interval()
        self._chat_runs = 0
        self._chat_history: list[dict] = []

    # ------------------ setup ------------------
    def setup(self) -> RepoProfile:
        self.ui.mark_stage("RepoAnalyst", "running")
        profile = self.analyst.analyze(re_analyze=self.config.re_analyze)
        self.ui.mark_stage("RepoAnalyst", "done")
        if self.task_spec is not None:
            # TaskSpec owns the metric contract: everything downstream (memory,
            # report writer, UI) must see the task's metric, direction, and
            # LoRA baseline, not whatever the repo heuristics guessed.
            profile.primary_metric = self.task_spec.metric.stdout_key
            profile.higher_is_better = self.task_spec.metric.higher_is_better
            profile.baseline_result = self.task_spec.metric.baseline_lora
            print(
                f"[orch] task {self.task_spec.task_id} overrides profile: "
                f"primary_metric={profile.primary_metric!r} "
                f"higher_is_better={profile.higher_is_better} "
                f"baseline={profile.baseline_result}"
            )
        self.repo_profile = profile
        self.memory = ExperimentMemory(
            self.workspace,
            profile.primary_metric,
            profile.higher_is_better,
            task=self.task_spec.task_id if self.task_spec is not None else "",
        )
        self.meta_memory = MetaMemory(
            self.workspace,
            self.llm,
            self.memory,
            task=self.task_spec.task_id if self.task_spec is not None else "",
        )
        self.report = ReportWriter(self.workspace, self.llm, self.memory)
        self.report.initialize(profile)
        self.ui.report_path = self.report.report_path
        self._baseline = profile.baseline_result
        if self._baseline is None:
            self._baseline = self.memory.best_value()
        self.ui.set_baseline(self._baseline)
        self._refresh_ui()
        return profile

    # ------------------ main loop ------------------
    def run(self) -> None:
        if self.repo_profile is None:
            self.setup()
        assert self.repo_profile is not None and self.memory is not None and self.report is not None

        self._start_time = time.time()
        self.ui.set_started(self._start_time)
        self._establish_baseline_if_needed()

        cycle = 0
        while True:
            if self.ui.is_stop_requested():
                print("[orch] stop requested (mode switch); exiting autopilot loop")
                break
            if self._should_stop(cycle):
                break
            cycle += 1
            print(f"[orch] === cycle {cycle} ===")
            self.ui.set_cycle(cycle)
            self.ui.reset_pipeline()
            try:
                proceeded = self._run_cycle(cycle)
                if proceeded:
                    self._llm_failure_streak = 0
                elif self._proposal_llm_failure:
                    self._llm_failure_streak += 1
                    print(
                        f"[orch] cycle {cycle}: hypothesis generation died on LLM backend "
                        f"errors ({self._llm_failure_streak}/{_MAX_CONSECUTIVE_LLM_FAILURES} "
                        "consecutive cycles)"
                    )
                    if self._llm_failure_streak >= _MAX_CONSECUTIVE_LLM_FAILURES:
                        print("[orch] stopping: 3 consecutive LLM backend failures, likely rate limited")
                        break
                    print(f"[orch] backing off {_LLM_FAILURE_BACKOFF_SECONDS:.0f}s before retrying")
                    time.sleep(_LLM_FAILURE_BACKOFF_SECONDS)
                else:
                    print("[orch] batch exhausted without approval; pausing loop")
                    break
            except Exception:  # noqa: BLE001 - loop must survive any cycle failure
                print("[orch] unhandled exception in cycle:")
                traceback.print_exc()
                self._record_failure(cycle)
            self._refresh_ui()

        if not self.ui.is_stop_requested():
            self.ui.set_status("complete")
        print("[orch] run complete")

    # ------------------ chat mode ------------------
    def run_chat_mode(self) -> None:
        """Human-driven entry point: idle until a chat request arrives.

        The autonomous proposal loop does NOT run here. Each submitted request is
        routed by ``orchestrate_chat`` (fast lane: direct answer / search / execute).
        Code changes run immediately on an isolated branch — no approval queue.
        Runs in the main thread; the UI server runs in its daemon thread, so only
        this one loop is ever active (no concurrent autopilot loop).
        """
        if self.repo_profile is None:
            self.setup()
        assert self.repo_profile is not None and self.memory is not None

        self._start_time = time.time()
        self.ui.set_started(self._start_time)
        self._establish_baseline_if_needed()
        self.ui.set_status("idle")
        print("[chat] chat mode ready; waiting for requests")
        self.ui.append_chat(
            "system", "Chat mode ready. Describe a change to explore."
        )

        while True:
            prompt = self.ui.next_chat_request(timeout=1.0)
            if self.ui.is_stop_requested():
                print("[chat] stop requested (mode switch); exiting chat loop")
                break
            if prompt is None:
                continue
            try:
                self._handle_chat_prompt(prompt)
            except Exception:  # noqa: BLE001 - a bad request must not kill the loop
                print("[chat] unhandled exception handling request:")
                traceback.print_exc()
                self.ui.append_chat("system", "That request failed — please try again.")
                self.ui.set_status("idle")
            self._refresh_ui()

    def _handle_chat_prompt(self, prompt: str) -> None:
        """Fast-lane chat: orchestrate_chat() routes to direct answer / search / execute.

        No approval queue: code changes execute immediately on an isolated branch and
        the result is reported back in the same chat turn.
        """
        print(f"[chat] request={prompt!r}")
        self.ui.reset_pipeline()
        self.ui.mark_stage("Reasoning", "running")
        self.ui.append_chat("user", prompt)
        result = orchestrate_chat(prompt, self._chat_history, task_spec=self.task_spec)
        self._chat_history.append({"role": "user", "content": prompt})
        # ``tool`` records which tool (if any) served this turn, so later turns
        # can tell whether a research call already happened in this session.
        self._chat_history.append(
            {"role": "assistant", "content": result["response"], "tool": result.get("tool_used")}
        )
        self.ui.mark_stage("Reasoning", "done")
        tool = result.get("tool_used")
        if tool == "research":
            self.ui.mark_stage("Search", "done")
        elif tool == "execute":
            self.ui.mark_stage("CodingAgent", "done")
        self.ui.append_chat("agent", result["response"])
        self.ui.set_status("idle")


    def _run_cycle(self, cycle: int) -> bool:
        assert self.repo_profile is not None and self.memory is not None and self.report is not None
        history = self.memory.load_all()
        history_summary = self.memory.summarize_for_llm()
        meta_summary = (
            self.meta_memory.summarize_meta_for_llm() if self.meta_memory is not None else ""
        )
        # Structured insights (with machine-readable confidence) let the
        # hypothesis engine decide whether this cycle needs a literature
        # search at all — the summary string above is prompt-only.
        meta_insights = (
            self.meta_memory.load_all_insights() if self.meta_memory is not None else []
        )
        print("[orch] history summary:\n" + history_summary)

        self.ui.mark_stage("Reasoning", "running")
        hypothesis = self._propose_and_gate(history, history_summary, meta_summary, meta_insights)
        if hypothesis is None:
            self.ui.mark_stage("Approval", "done")
            return False
        self.ui.mark_stage("Approval", "done")

        self._execute_approved(hypothesis, cycle)
        return True

    def _execute_approved(self, hypothesis: Hypothesis, cycle: int) -> None:
        """Run the full downstream pipeline for an approved hypothesis.

        Shared verbatim by autopilot (``_run_cycle``) and chat mode
        (``_handle_chat_prompt``): branch -> coding agent / config write ->
        train -> ledger -> merge-or-cleanup. Nothing here is mode-aware, so a
        chat-originated hypothesis flows through exactly as an autopilot one.
        """
        assert self.memory is not None and self.report is not None
        self.ui.set_status("running")
        self.ui.mark_stage("Branch", "running")
        branch = self.branches.create_branch(hypothesis)
        if not self._apply_hypothesis_to_branch(branch, hypothesis):
            self._cleanup_branch(branch, beat=False)
            return
        self.ui.mark_stage("Branch", "done")

        run_id = str(uuid.uuid4())
        self.ui.mark_stage("Training", "running")
        result = self.runner.run(hypothesis, branch, run_id)
        self._training_gpu_seconds += result.duration_seconds
        print(f"[orch] training GPU-hours so far: {self._training_gpu_seconds / 3600:.2f} "
              f"(this run: {result.duration_seconds:.1f}s)")
        self.ui.mark_stage("Training", "done" if result.status == "success" else "error")
        beat = self._beats_baseline(result.primary_value)
        record = self._build_record(hypothesis, result, beat)
        self.ui.mark_stage("Ledger", "running")
        self.memory.append(record)
        self.report.append_hypothesis_result(record, hypothesis)
        self.ui.mark_stage("Ledger", "done" if result.primary_value is not None else "error")
        self._maybe_extract_insights(cycle)

        if beat and self.config.merge_winners:
            try:
                self.branches.merge_if_winner(branch, hypothesis.id)
            except BranchManagerError as exc:
                print(f"[orch] merge failed: {exc}")
        else:
            self._cleanup_branch(branch, beat)

    def _propose_and_gate(
        self,
        history: list[ExperimentRecord],
        history_summary: str = "",
        meta_summary: str = "",
        meta_insights: list | None = None,
    ) -> Hypothesis | None:
        assert self.repo_profile is not None
        self._proposal_llm_failure = False
        for attempt in range(_MAX_REJECTION_RETRIES + 1):
            self.ui.mark_stage("Search", "running")
            try:
                hypothesis = orchestrate_autopilot_step(
                    ledger=history,
                    repo_profile=self.repo_profile,
                    history_summary=history_summary,
                    meta_summary=meta_summary,
                    task_spec=self.task_spec,
                    meta_insights=meta_insights,
                )
            except LLMBackendError as exc:
                # Must precede the RuntimeError handler (it is a subclass).
                print(f"[orch] LLM backend failure (attempt {attempt + 1}): {exc}")
                self._proposal_llm_failure = True
                continue
            except RuntimeError as exc:
                print(f"[orch] no hypothesis generated (attempt {attempt + 1}): {exc}")
                continue
            self._proposal_llm_failure = False
            self.ui.present([hypothesis])
            self.ui.mark_stage("Reasoning", "done")
            self.ui.mark_stage("Search", "done")
            self.ui.mark_stage("Scoring", "done")
            self.ui.mark_stage("Approval", "running")
            if self.config.auto_approve:
                # Headless mode (--auto-approve): approve the single generated
                # hypothesis instead of blocking on the UI. present() already
                # ran, and decide() records the approval exactly like a click
                # would, so the dashboard reflects the decision identically.
                self.ui.decide(hypothesis.id, True, note="auto-approved (headless)")
                print(f"[orch] auto-approved: {hypothesis.title}")
                return hypothesis
            approved = self.ui.wait_for_batch_resolution()
            if approved is not None:
                notes = self.ui.rejection_notes()
                for hid, note in notes.items():
                    print(f"[orch] rejected {hid}: {note}")
                return approved
            print(f"[orch] hypothesis rejected (attempt {attempt + 1})")
            for hid, note in self.ui.rejection_notes().items():
                print(f"[orch] rejection note {hid}: {note}")
        return None

    # ------------------ change application (config OR code) ------------------
    def _apply_hypothesis_to_branch(self, branch: str, hypothesis: Hypothesis) -> bool:
        """Apply an approved hypothesis to its branch.

        Code-change hypotheses are handed to the coding agent, which edits real
        source files, validates, and commits on the branch. A hypothesis whose
        hyperparameters include a flag absent from the repo's argparse surface
        is also a code change — that flag must be implemented first.
        Hyperparameter/config hypotheses use the existing direct file-write
        path. Returns False if the change could not be applied (caller cleans
        up the branch).
        """
        kind = classify_change_kind(hypothesis)
        new_flag = self._derive_new_flag(hypothesis)
        if (kind == "code" or new_flag is not None) and not hypothesis.proposed_changes:
            ok, error = self._run_coding_agent(branch, hypothesis, new_flag)
            if not ok:
                # Every attempted code change leaves a ledger trace, success or
                # not — a failed apply was previously invisible in the ledger.
                self._record_code_failure(hypothesis, error)
            return ok
        try:
            self.branches.apply_changes(branch, hypothesis.proposed_changes, hypothesis)
        except BranchManagerError as exc:
            print(f"[orch] failed to apply changes: {exc}")
            self.ui.mark_stage("Branch", "error")
            return False
        self.ui.mark_stage("CodingAgent", "done")
        self.ui.mark_stage("Validation", "done")
        return True

    def _derive_new_flag(self, hypothesis: Hypothesis) -> str | None:
        """The CLI flag a code hypothesis must introduce, or None for a pure edit.

        A proposed hyperparameter key absent from the repo's real argparse
        surface is, by definition, a flag the coding agent has to add.
        """
        assert self.repo_profile is not None
        known = {
            str(k).strip().lstrip("-").replace("_", "-")
            for k in (self.repo_profile.training_cli or {})
        }
        for key in (hypothesis.hyperparameters or {}):
            norm = str(key).strip().lstrip("-").replace("_", "-")
            if norm and norm not in known:
                return f"--{norm}"
        return None

    def _run_coding_agent(
        self, branch: str, hypothesis: Hypothesis, new_flag: str | None = None
    ) -> tuple[bool, str | None]:
        """Generate, validate, and commit a real source edit for a code hypothesis.

        Returns ``(ok, error)``: on success the flags the edit introduced are
        stashed on ``hypothesis.coding_agent_flags`` so the runner can enable the
        new behavior on the training command; on failure ``error`` carries the
        coding agent's reason for the ledger.
        """
        self.ui.mark_stage("CodingAgent", "running")
        if new_flag:
            print(f"[orch] hypothesis requires a new CLI flag: {new_flag}")
        hypothesis_text = f"{hypothesis.title}\n\n{hypothesis.scientific_rationale}"
        try:
            result = apply_hypothesis(
                hypothesis_text,
                hypothesis,
                str(self.repo_path),
                llm=self.llm,
                task_spec=self.task_spec,
                new_flag=new_flag,
            )
        except Exception as exc:  # noqa: BLE001 - coding agent must never abort the loop
            print("[orch] coding agent raised:")
            traceback.print_exc()
            self.ui.mark_stage("CodingAgent", "error")
            return False, f"coding agent raised: {exc}"
        if not result.success:
            print(f"[orch] coding agent failed: {result.error}")
            self.ui.mark_stage("CodingAgent", "error", result.error or "coding agent failed")
            self.ui.mark_stage("Validation", "error", result.error or "validation failed")
            return False, result.error or "coding agent failed"
        # The wire: carry the implemented flags to _build_task_command so a code
        # change actually appears on the launched command line this cycle.
        hypothesis.coding_agent_flags = dict(result.new_flags)
        self.ui.mark_stage("CodingAgent", "done")
        self.ui.mark_stage("Validation", "done")
        flags_note = (
            f"; flags: {', '.join('--' + f for f in result.new_flags)}"
            if result.new_flags else ""
        )
        print(
            f"[orch] coding agent committed {result.commit_hash[:10]} "
            f"({len(result.files_changed)} files){flags_note}"
        )
        return True, None

    # ------------------ baseline ------------------
    def _establish_baseline_if_needed(self) -> None:
        assert self.repo_profile is not None and self.memory is not None and self.report is not None
        if not self.config.measure_baseline or self._baseline is not None:
            print(f"[orch] baseline already known: {self._baseline}")
            return

        print("[orch] no baseline known; requesting approval to measure it")
        baseline_hypo = self._baseline_hypothesis()
        self.ui.present([baseline_hypo])
        if self.config.auto_approve:
            # Same headless gate as _propose_and_gate: without this, an
            # unattended run with no known baseline would block here forever.
            self.ui.decide(baseline_hypo.id, True, note="auto-approved (headless)")
            print(f"[orch] auto-approved: {baseline_hypo.title}")
        else:
            approved = self.ui.wait_for_batch_resolution()
            if approved is None:
                print("[orch] baseline measurement rejected; first successful run will define baseline")
                return

        self.ui.set_status("running")
        branch = self.branches.create_branch(baseline_hypo)
        self.branches.apply_changes(branch, [], baseline_hypo)
        run_id = str(uuid.uuid4())
        result = self.runner.run(baseline_hypo, branch, run_id)
        self._training_gpu_seconds += result.duration_seconds  # baseline runs cost GPU too
        if result.primary_value is not None:
            self._baseline = result.primary_value
            self.repo_profile.baseline_result = result.primary_value
            self.analyst.save(self.repo_profile)
            self.report.set_baseline(result.primary_value)
            self.ui.set_baseline(self._baseline)
        record = self._build_record(baseline_hypo, result, beat=False)
        record.scientific_verdict = "Baseline measurement on the unmodified repository."
        self.memory.append(record)
        self._cleanup_branch(branch, beat=False)
        self._refresh_ui()

    def _baseline_hypothesis(self) -> Hypothesis:
        assert self.repo_profile is not None
        return Hypothesis(
            id=str(uuid.uuid4()),
            title="Establish baseline (unmodified repo)",
            scientific_rationale=(
                "Measure the unmodified repository's primary metric so every subsequent "
                "hypothesis can be judged against a real, reproducible baseline."
            ),
            literature_anchors=[f"repo:{self.repo_profile.repo_path}"],
            proposed_changes=[],
            predicted_metric=self.repo_profile.primary_metric,
            predicted_direction="increase" if self.repo_profile.higher_is_better else "decrease",
            predicted_magnitude="reference point",
            null_hypothesis="The baseline run does not produce a usable primary metric.",
            affected_files=[],
            estimated_risk="low",
        )

    # ------------------ helpers ------------------
    @property
    def runner(self) -> ExperimentRunner:
        assert self.repo_profile is not None
        return ExperimentRunner(self.repo_profile, self.workspace, task_spec=self.task_spec)

    @staticmethod
    def _read_meta_interval() -> int:
        try:
            interval = int(env_str("WRAF_META_INSIGHT_INTERVAL", "3"))
        except ValueError:
            interval = 3
        return max(1, interval)

    def _maybe_extract_insights(self, cycle: int) -> None:
        """Distill reusable patterns every N cycles; never crash the loop (GAP 3)."""
        if self.meta_memory is None or self.report is None:
            return
        if cycle % self._meta_interval != 0:
            return
        try:
            insights = self.meta_memory.extract_insights()
            self.report.update_meta_insights(insights)
        except Exception:  # noqa: BLE001 - insight extraction must never abort a cycle
            print("[orch] meta-insight extraction failed:")
            traceback.print_exc()

    def _beats_baseline(self, primary_value: float | None) -> bool:
        assert self.repo_profile is not None
        if primary_value is None:
            return False
        if self.task_spec is not None:
            return self.task_spec.beats_baseline(primary_value)
        if self._baseline is None:
            # First measured value defines the baseline; it cannot beat itself.
            self._baseline = primary_value
            self.repo_profile.baseline_result = primary_value
            self.analyst.save(self.repo_profile)
            if self.report is not None:
                self.report.set_baseline(primary_value)
            return False
        if self.repo_profile.higher_is_better:
            return primary_value > self._baseline
        return primary_value < self._baseline

    def _build_record(self, hypothesis: Hypothesis, result: RunResult, beat: bool) -> ExperimentRecord:
        return ExperimentRecord(
            record_id=str(uuid.uuid4()),
            hypothesis_id=hypothesis.id,
            hypothesis_title=hypothesis.title,
            branch=result.branch,
            timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            status=result.status,
            metrics=result.metrics,
            primary_value=result.primary_value,
            beat_baseline=beat,
            scientific_verdict=self._verdict(hypothesis, result, beat),
            duration_seconds=result.duration_seconds,
            hyperparameters=dict(getattr(hypothesis, "hyperparameters", {}) or {}),
            task=self.task_spec.task_id if self.task_spec is not None else "",
            source=getattr(hypothesis, "source", "autopilot") or "autopilot",
        )

    def _verdict(self, hypothesis: Hypothesis, result: RunResult, beat: bool) -> str:
        assert self.repo_profile is not None
        baseline_str = "unknown" if self._baseline is None else f"{self._baseline:.4f}"
        value_str = "n/a" if result.primary_value is None else f"{result.primary_value:.4f}"
        system = (
            "You. Wireless ML researcher. Give verdict on one experiment result. "
            "3-5 sentences. No fluff. No restate input."
        )
        user = (
            f"Hypothesis: {hypothesis.title}\n"
            f"Rationale: {hypothesis.scientific_rationale}\n"
            f"Predicted: {hypothesis.predicted_metric} {hypothesis.predicted_direction} "
            f"({hypothesis.predicted_magnitude})\n"
            f"Null hypothesis: {hypothesis.null_hypothesis}\n"
            f"Result: status={result.status}, {self.repo_profile.primary_metric}={value_str}, "
            f"baseline={baseline_str}, beat_baseline={beat}\n"
            "Did we confirm or reject the hypothesis? What does this mean scientifically? "
            "Answer in 3-5 sentences."
        )
        try:
            return self.llm.generate(system, user).strip()
        except LLMBackendError as exc:
            verdict = "confirmed" if beat else "rejected"
            return (
                f"Hypothesis {verdict} ({self.repo_profile.primary_metric}={value_str} vs "
                f"baseline {baseline_str}). LLM verdict unavailable: {exc}"
            )

    def _cleanup_branch(self, branch: str, beat: bool) -> None:
        if beat or self.config.keep_losing_branches:
            return
        try:
            self.branches.delete_branch(branch)
        except BranchManagerError as exc:
            print(f"[orch] could not delete branch {branch}: {exc}")

    def _record_code_failure(self, hypothesis: Hypothesis, error: str | None) -> None:
        """Append a ledger record for a code change that could not be applied.

        Previously a failed coding-agent apply produced ZERO ledger entry — the
        attempt was invisible except in logs. Now every attempted code change is
        traceable regardless of outcome. The cycle still proceeds to the next
        hypothesis (the caller returns False, _execute_approved cleans up and
        returns, _run_cycle returns True), so this never crashes the loop.
        """
        if self.memory is None:
            return
        record = ExperimentRecord(
            record_id=str(uuid.uuid4()),
            hypothesis_id=hypothesis.id,
            hypothesis_title=hypothesis.title,
            branch="",
            timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            status="failed",
            metrics={},
            primary_value=None,
            beat_baseline=False,
            scientific_verdict=f"Code change could not be applied: {error or 'unknown error'}",
            duration_seconds=0.0,
            hyperparameters={},
            task=self.task_spec.task_id if self.task_spec is not None else "",
            source=getattr(hypothesis, "source", "autopilot") or "autopilot",
        )
        self.memory.append(record)

    def _record_failure(self, cycle: int) -> None:
        if self.memory is None:
            return
        record = ExperimentRecord(
            record_id=str(uuid.uuid4()),
            hypothesis_id="",
            hypothesis_title=f"cycle-{cycle}-exception",
            branch="",
            timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            status="failed",
            metrics={},
            primary_value=None,
            beat_baseline=False,
            scientific_verdict="Cycle aborted by unhandled exception; see logs.",
            duration_seconds=0.0,
            task=self.task_spec.task_id if self.task_spec is not None else "",
        )
        self.memory.append(record)

    def _should_stop(self, cycle: int) -> bool:
        if self.config.max_cycles is not None and cycle >= self.config.max_cycles:
            print(f"[orch] stopping: reached max_cycles={self.config.max_cycles}")
            return True
        if self.config.max_wall_time_seconds is not None:
            elapsed = time.time() - self._start_time
            if elapsed >= self.config.max_wall_time_seconds:
                print(f"[orch] stopping: elapsed {elapsed:.0f}s >= {self.config.max_wall_time_seconds:.0f}s")
                return True
        if self.config.max_training_gpu_hours is not None:
            training_h = self._training_gpu_seconds / 3600
            if training_h >= self.config.max_training_gpu_hours:
                wall_h = (time.time() - self._start_time) / 3600
                print(
                    "[orch] stopping: training GPU budget reached — "
                    f"training GPU-hours={training_h:.2f} >= {self.config.max_training_gpu_hours:g}. "
                    f"Total wall-clock elapsed={wall_h:.2f} h (a separate number: wall-clock also "
                    "counts LLM reasoning, literature search, git, and idle time)."
                )
                return True
        if self.config.target_metric_value is not None and self.memory is not None:
            best = self.memory.best_value()
            if best is not None and self._target_met(best):
                print(f"[orch] stopping: target {self.config.target_metric_value} met (best={best})")
                return True
        return False

    def _target_met(self, best: float) -> bool:
        assert self.repo_profile is not None
        target = self.config.target_metric_value
        if target is None:
            return False
        return best >= target if self.repo_profile.higher_is_better else best <= target

    def _refresh_ui(self) -> None:
        if self.memory is None or self.repo_profile is None:
            return
        self._push_perplexity_spend()
        records = self.memory.load_all()
        ranked = sorted(
            records,
            key=lambda r: (r.primary_value if r.primary_value is not None else float("-inf")),
            reverse=self.repo_profile.higher_is_better,
        )
        rows = []
        for idx, record in enumerate(ranked, start=1):
            value = "n/a" if record.primary_value is None else f"{record.primary_value:.4f}"
            rows.append(
                {
                    "index": idx,
                    "title": record.hypothesis_title,
                    "status": record.status,
                    "primary": value,
                    "beat_baseline": record.beat_baseline,
                    "duration": f"{record.duration_seconds:.0f}",
                    "branch": record.branch,
                }
            )
        self.ui.set_history(rows)
        series = []
        for idx, record in enumerate(records, start=1):
            if record.primary_value is None:
                continue
            series.append(
                {
                    "x": idx,
                    "y": record.primary_value,
                    "beat": record.beat_baseline,
                    "title": record.hypothesis_title,
                    "status": record.status,
                }
            )
        self.ui.set_metric_series(series)
        self.ui.set_baseline(self._baseline)
        best = self.memory.best_runs(1)
        if best:
            top = best[0]
            self.ui.set_best(
                {
                    "title": top.hypothesis_title,
                    "metric": self.repo_profile.primary_metric,
                    "value": "n/a" if top.primary_value is None else f"{top.primary_value:.4f}",
                    "branch": top.branch,
                }
            )

    def _push_perplexity_spend(self) -> None:
        tracker = getattr(self.search, "cost_tracker", None)
        if tracker is None:
            return
        try:
            snap = tracker.snapshot()
            self.ui.set_perplexity_spend(snap["calls"], snap["estimated_cost_usd"])
        except Exception:  # noqa: BLE001 - UI telemetry must never break the loop
            pass
