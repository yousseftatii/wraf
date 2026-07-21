from __future__ import annotations

import asyncio
import html
import json
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import Body, FastAPI, Form
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from .hypothesis_engine import Hypothesis, classify_change_kind
from .log_bus import BUS

_STATUS_IDLE = "idle"
_STATUS_AWAITING = "awaiting approval"
_STATUS_RUNNING = "running"
_STATUS_COMPLETE = "complete"

# Ordered pipeline shown as a horizontal stepper (Part C1). State per stage is
# one of: "idle" (gray), "running" (pulsing amber), "done" (teal check), or
# "error" (red, click to expand the captured error).
_PIPELINE_STAGES = (
    "Reasoning",
    "Search",
    "Scoring",
    "Approval",
    "Branch",
    "CodingAgent",
    "Validation",
    "Training",
    "Ledger",
)

_STAGE_LABELS = {
    "Reasoning": "Reasoning",
    "Search": "Search",
    "Scoring": "Scoring",
    "Approval": "Approval",
    "Branch": "Branch",
    "CodingAgent": "Coding Agent",
    "Validation": "Validation",
    "Training": "Training",
    "Ledger": "Ledger Update",
}


def _fresh_pipeline() -> dict[str, str]:
    return {stage: "idle" for stage in _PIPELINE_STAGES}


@dataclass
class _Decision:
    status: str = "pending"  # pending | approved | rejected
    note: str = ""


@dataclass
class UIState:
    """Thread-safe shared state and human-approval gate for the web UI."""

    status: str = _STATUS_IDLE
    hypotheses: dict[str, Hypothesis] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    decisions: dict[str, _Decision] = field(default_factory=dict)
    # Parallel approval structure for auto-config proposals (wraf.auto_config's
    # InferredConfig objects). Deliberately NOT merged into hypotheses/order/
    # decisions — different object type — but mirrors that trio exactly so
    # present_config()/wait_for_config_resolution()/decide_config() behave
    # identically in shape to present()/wait_for_batch_resolution()/decide().
    pending_configs: dict[str, object] = field(default_factory=dict)
    config_order: list[str] = field(default_factory=list)
    config_decisions: dict[str, _Decision] = field(default_factory=dict)
    history_rows: list[dict] = field(default_factory=list)
    best_run: dict | None = None
    report_path: Path | None = None
    cycle: int = 0
    started_at: float = 0.0
    baseline: float | None = None
    metric_series: list[dict] = field(default_factory=list)
    pipeline: dict[str, str] = field(default_factory=_fresh_pipeline)
    pipeline_errors: dict[str, str] = field(default_factory=dict)
    perplexity_calls: int = 0
    perplexity_spend_usd: float = 0.0
    # Mode toggle: "autopilot" | "chat" | "" (empty = not yet chosen; shows the
    # mode-selection splash screen). Set via select_mode() from the UI or
    # set_mode() when WRAF_MODE is pre-configured in the environment.
    mode: str = ""
    mode_config: dict = field(default_factory=dict)
    # Live mode-switch: pending_mode holds the mode requested by the toggle button.
    # _stop_loop is set to ask the running loop to exit at its next safe checkpoint.
    pending_mode: str = ""
    chat_log: list[dict] = field(default_factory=list)
    _chat_queue: "queue.Queue[str]" = field(default_factory=queue.Queue)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _decision_event: threading.Event = field(default_factory=threading.Event)
    _config_event: threading.Event = field(default_factory=threading.Event)
    _mode_event: threading.Event = field(default_factory=threading.Event)
    _stop_loop: threading.Event = field(default_factory=threading.Event)

    # ------------------ orchestrator-facing ------------------
    def present(self, hypotheses: list[Hypothesis]) -> None:
        with self._lock:
            self.hypotheses = {h.id: h for h in hypotheses}
            self.order = [h.id for h in hypotheses]
            self.decisions = {h.id: _Decision() for h in hypotheses}
            self.status = _STATUS_AWAITING
            self._decision_event.clear()
        print(f"[ui] presenting {len(hypotheses)} hypotheses for approval")

    def wait_for_batch_resolution(self) -> Hypothesis | None:
        """Block until a hypothesis is approved or all are rejected.

        Returns the first approved hypothesis (ranked order), or None if every
        hypothesis in the batch was rejected. Also returns None immediately when
        a mode-switch stop has been requested so the loop can exit gracefully.
        """
        while True:
            # Poll with a short timeout so a stop request interrupts the wait.
            self._decision_event.wait(timeout=0.5)
            if self._stop_loop.is_set():
                return None
            with self._lock:
                self._decision_event.clear()
                for hid in self.order:
                    if self.decisions[hid].status == "approved":
                        return self.hypotheses[hid]
                if self.order and all(self.decisions[h].status == "rejected" for h in self.order):
                    return None

    def decide(self, hypothesis_id: str, approved: bool, note: str = "") -> bool:
        with self._lock:
            if hypothesis_id not in self.decisions:
                return False
            self.decisions[hypothesis_id] = _Decision(
                status="approved" if approved else "rejected", note=note
            )
            self._decision_event.set()
        verdict = "approved" if approved else "rejected"
        print(f"[ui] hypothesis {hypothesis_id} {verdict}")
        return True

    def rejection_notes(self) -> dict[str, str]:
        with self._lock:
            return {
                hid: d.note
                for hid, d in self.decisions.items()
                if d.status == "rejected" and d.note
            }

    # ------------------ auto-config approval (parallel to hypotheses) ------------------
    def present_config(self, config) -> None:
        """Present one InferredConfig for approval (mirrors present())."""
        with self._lock:
            self.pending_configs = {config.config_id: config}
            self.config_order = [config.config_id]
            self.config_decisions = {config.config_id: _Decision()}
            self.status = _STATUS_AWAITING
            self._config_event.clear()
        print(f"[ui] presenting inferred config '{config.task_id}' for approval")

    def wait_for_config_resolution(self):
        """Block until the presented config is approved or rejected.

        Returns the approved InferredConfig, or None if it was rejected. Also
        returns None immediately when a stop has been requested, exactly like
        wait_for_batch_resolution().
        """
        while True:
            # Poll with a short timeout so a stop request interrupts the wait.
            self._config_event.wait(timeout=0.5)
            if self._stop_loop.is_set():
                return None
            with self._lock:
                self._config_event.clear()
                for cid in self.config_order:
                    if self.config_decisions[cid].status == "approved":
                        return self.pending_configs[cid]
                if self.config_order and all(
                    self.config_decisions[c].status == "rejected" for c in self.config_order
                ):
                    return None

    def decide_config(self, config_id: str, approved: bool, note: str = "") -> bool:
        """Record a config decision (mirrors decide()).

        Unlike decide(), the first decision wins: a timeout auto-reject firing
        after a human already approved must not overwrite that approval.
        """
        with self._lock:
            if config_id not in self.config_decisions:
                return False
            if self.config_decisions[config_id].status != "pending":
                return False
            self.config_decisions[config_id] = _Decision(
                status="approved" if approved else "rejected", note=note
            )
            self._config_event.set()
        verdict = "approved" if approved else "rejected"
        print(f"[ui] config {config_id} {verdict}")
        return True

    def config_rejection_note(self, config_id: str) -> str:
        with self._lock:
            decision = self.config_decisions.get(config_id)
            return decision.note if decision else ""

    def set_status(self, status: str) -> None:
        with self._lock:
            self.status = status

    def set_history(self, rows: list[dict]) -> None:
        with self._lock:
            self.history_rows = rows

    def set_best(self, best: dict | None) -> None:
        with self._lock:
            self.best_run = best

    def set_cycle(self, cycle: int) -> None:
        with self._lock:
            self.cycle = cycle

    def set_started(self, epoch_seconds: float) -> None:
        with self._lock:
            self.started_at = epoch_seconds

    def set_baseline(self, baseline: float | None) -> None:
        with self._lock:
            self.baseline = baseline

    def set_metric_series(self, series: list[dict]) -> None:
        with self._lock:
            self.metric_series = list(series)

    def set_perplexity_spend(self, calls: int, spend_usd: float) -> None:
        with self._lock:
            self.perplexity_calls = int(calls)
            self.perplexity_spend_usd = float(spend_usd)

    # ------------------ mode selection ------------------
    def set_mode(self, mode: str) -> None:
        """Set mode programmatically (WRAF_MODE pre-configured). Does not fire selection event."""
        with self._lock:
            self.mode = "chat" if str(mode).strip().lower() == "chat" else "autopilot"

    def select_mode(self, mode: str, max_cycles: int | None = None) -> None:
        """Called from /select-mode; sets mode and unblocks wait_for_mode_selection."""
        normalized = "chat" if str(mode).strip().lower() == "chat" else "autopilot"
        with self._lock:
            self.mode = normalized
            self.mode_config = {} if max_cycles is None else {"max_cycles": int(max_cycles)}
        self._mode_event.set()
        suffix = f" max_cycles={max_cycles}" if max_cycles is not None else ""
        print(f"[ui] mode selected: {normalized}{suffix}")

    def wait_for_mode_selection(self) -> tuple[str, dict]:
        """Block until the user picks a mode via the selection screen."""
        self._mode_event.wait()
        with self._lock:
            return self.mode, dict(self.mode_config)

    # ------------------ live mode toggle ------------------
    def request_mode_switch(self, new_mode: str) -> None:
        """Ask the running loop to stop and switch to new_mode.

        The running loop checks ``is_stop_requested()`` at safe checkpoints; when
        it exits the supervisor in wraf_run picks up ``consume_pending_mode()`` and
        launches the new loop.
        """
        normalized = "chat" if str(new_mode).strip().lower() == "chat" else "autopilot"
        with self._lock:
            self.pending_mode = normalized
        self._stop_loop.set()
        # Also wake up any approval-gate or decision wait so the loop can see the stop.
        self._decision_event.set()
        print(f"[ui] mode switch requested: {normalized}")

    def consume_pending_mode(self) -> str | None:
        """Return the pending mode and clear it (called by the supervisor)."""
        with self._lock:
            m = self.pending_mode or None
            self.pending_mode = ""
        return m

    def is_stop_requested(self) -> bool:
        return self._stop_loop.is_set()

    def clear_stop(self) -> None:
        """Reset stop signal before starting a new loop."""
        self._stop_loop.clear()

    # ------------------ chat mode ------------------
    def submit_chat(self, prompt: str) -> bool:
        """Queue a human chat request (called from the UI thread). No-op if blank."""
        text = (prompt or "").strip()
        if not text:
            return False
        self.append_chat("user", text)
        self._chat_queue.put(text)
        return True

    def next_chat_request(self, timeout: float | None = None) -> str | None:
        """Block until a chat request is available (orchestrator worker side)."""
        try:
            return self._chat_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def append_chat(self, role: str, text: str) -> None:
        with self._lock:
            self.chat_log.append({"role": role, "text": text, "ts": time.time()})
            if len(self.chat_log) > 200:
                self.chat_log = self.chat_log[-200:]

    def reset_pipeline(self) -> None:
        with self._lock:
            self.pipeline = _fresh_pipeline()
            self.pipeline_errors = {}

    def mark_stage(self, stage: str, status: str, error: str = "") -> None:
        """Set a pipeline stage to idle|running|done|error (no-op if unknown).

        When ``status == 'error'`` an optional ``error`` string is captured so the
        stepper can expand the failure inline (Part C1).
        """
        with self._lock:
            if stage in self.pipeline:
                self.pipeline[stage] = status
                if status == "error" and error:
                    self.pipeline_errors[stage] = error
                elif status != "error":
                    self.pipeline_errors.pop(stage, None)

    def snapshot(self) -> dict:
        with self._lock:
            elapsed = (time.time() - self.started_at) if self.started_at else 0.0
            return {
                "status": self.status,
                "order": list(self.order),
                "hypotheses": dict(self.hypotheses),
                "decisions": {k: v.status for k, v in self.decisions.items()},
                "config_order": list(self.config_order),
                "pending_configs": dict(self.pending_configs),
                "config_decisions": {k: v.status for k, v in self.config_decisions.items()},
                "history_rows": list(self.history_rows),
                "best_run": self.best_run,
                "cycle": self.cycle,
                "elapsed_seconds": elapsed,
                "baseline": self.baseline,
                "metric_series": list(self.metric_series),
                "pipeline": dict(self.pipeline),
                "pipeline_errors": dict(self.pipeline_errors),
                "perplexity_calls": self.perplexity_calls,
                "perplexity_spend_usd": self.perplexity_spend_usd,
                "mode": self.mode,
                "mode_config": dict(self.mode_config),
                "pending_mode": self.pending_mode,
                "chat_log": list(self.chat_log),
            }


# ------------------ rendering ------------------
def _page(title: str, body: str) -> str:
    style = (
        "*{box-sizing:border-box}"
        "body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#0A1628;"
        "color:#e6edf3;line-height:1.5}"
        "header{background:#0d1c30;padding:14px 28px;border-bottom:1px solid #1d3147;"
        "display:flex;align-items:center;gap:18px}"
        "header a{color:#8fb6d9;text-decoration:none;font-weight:600;font-size:14px}"
        "header a:hover{color:#00C9A7}"
        "header .brand{color:#00C9A7;font-weight:800;font-size:16px;margin-right:6px}"
        "main{max-width:1180px;margin:0 auto;padding:22px 28px}"
        "h1{font-size:22px}h2{font-size:17px;border-bottom:1px solid #1d3147;padding-bottom:6px}"
        "table{width:100%;border-collapse:collapse;margin:12px 0}"
        "th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #1d3147;font-size:14px}"
        "th{color:#7d93a8}"
        ".card{background:#0f1f33;border:1px solid #1d3147;border-radius:12px;padding:18px;margin:14px 0}"
        ".pill{display:inline-block;padding:2px 10px;border-radius:999px;font-size:12px;font-weight:700}"
        ".low{background:#0f3324;color:#3fe0a8}.medium{background:#3a3416;color:#e8d171}"
        ".high{background:#3a1a16;color:#f0907f}"
        ".btn{display:inline-block;padding:9px 16px;border-radius:8px;border:0;font-weight:700;"
        "cursor:pointer;font-size:14px}"
        ".approve{background:#00C9A7;color:#04221b}.reject{background:#7a2a1f;color:#fff;margin-left:8px}"
        "pre{background:#06101d;border:1px solid #1d3147;border-radius:8px;padding:12px;overflow:auto;"
        "font-size:13px}code{background:#06101d;padding:1px 5px;border-radius:4px}"
        "input[type=text]{width:100%;padding:8px;background:#06101d;border:1px solid #1d3147;"
        "border-radius:6px;color:#e6edf3;margin:6px 0}"
        ".muted{color:#7d93a8}.win{color:#3fe0a8;font-weight:700}.lose{color:#f0907f}"
        # dashboard layout
        ".dash{display:grid;grid-template-columns:240px 1fr;gap:18px}"
        "@media(max-width:820px){.dash{grid-template-columns:1fr}}"
        ".sidebar{background:#0f1f33;border:1px solid #1d3147;border-radius:12px;padding:16px;"
        "height:fit-content}"
        ".sidebar .k{color:#7d93a8;font-size:12px;text-transform:uppercase;letter-spacing:.04em;"
        "margin-top:14px}.sidebar .k:first-child{margin-top:0}"
        ".sidebar .v{font-size:20px;font-weight:800;color:#e6edf3}"
        ".sidebar .v.accent{color:#00C9A7}"
        ".badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:700;"
        "background:#13314a;color:#8fb6d9}"
        # pipeline
        ".pipe{display:flex;flex-wrap:wrap;align-items:center;gap:6px}"
        ".stage{padding:8px 12px;border-radius:8px;font-size:13px;font-weight:700;border:1px solid #1d3147;"
        "background:#13243a;color:#9fb3c8;transition:all .3s}"
        ".stage.running{background:#3a3416;color:#ffe08a;border-color:#6b5c1f;animation:pulse 1.2s infinite}"
        ".stage.done{background:#0f3324;color:#3fe0a8;border-color:#1c6346}"
        ".stage.error{background:#3a1a16;color:#f8a293;border-color:#7a2a1f}"
        ".arrow{color:#3a4f66;font-weight:700}"
        "@keyframes pulse{0%,100%{opacity:1}50%{opacity:.55}}"
        "canvas{width:100%;max-width:100%;background:#06101d;border:1px solid #1d3147;border-radius:8px}"
        "details{margin:6px 0}summary{cursor:pointer;color:#8fb6d9;font-weight:600}"
        ".tl{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0}"
        ".tl .node{padding:6px 12px;border-radius:999px;font-size:12px;font-weight:700;"
        "background:#13243a;color:#9fb3c8;border:1px solid #1d3147}"
        ".tl .node.on{background:#0f3324;color:#3fe0a8;border-color:#1c6346}"
        ".tl .node.bad{background:#3a1a16;color:#f8a293;border-color:#7a2a1f}"
        # hypothesis cards (Part C3)
        ".hgrid{display:grid;grid-template-columns:1fr;gap:14px}"
        ".hcard{background:#0f1f33;border:1px solid #1d3147;border-radius:12px;padding:16px;"
        "transition:border-color .2s}.hcard:hover{border-color:#27496b}"
        ".hcard h3{margin:0 0 6px;font-size:16px}.hcard h3 a{color:#e6edf3;text-decoration:none}"
        ".hcard h3 a:hover{color:#00C9A7}"
        ".kindbadge{display:inline-block;padding:2px 10px;border-radius:6px;font-size:11px;"
        "font-weight:800;text-transform:uppercase;letter-spacing:.04em;margin-left:8px}"
        ".kind-code{background:#0c2f3a;color:#34d6c2;border:1px solid #1c5c63}"
        ".kind-hp{background:#1a2740;color:#8fb6d9;border:1px solid #284066}"
        ".srcbadge{display:inline-block;padding:2px 10px;border-radius:6px;font-size:11px;"
        "font-weight:800;text-transform:uppercase;letter-spacing:.04em;margin-left:8px}"
        ".src-auto{background:#1d2b1a;color:#9ad67f;border:1px solid #34622a}"
        ".src-chat{background:#2f1a33;color:#e29bf0;border:1px solid #5c2c63}"
        ".just{color:#b9c6d4;font-size:13px;margin:8px 0}"
        ".novelty-arg{font-size:12px;color:#8aa;margin:4px 0 10px 0;"
        "border-left:3px solid #2a4a5e;padding-left:8px;white-space:pre-wrap}"
        ".bars{display:grid;grid-template-columns:96px 1fr 44px;gap:6px 10px;align-items:center;margin:10px 0}"
        ".bars .lbl{color:#7d93a8;font-size:12px;text-transform:uppercase;letter-spacing:.03em}"
        ".bars .num{font-size:12px;color:#cbd5e1;text-align:right;font-variant-numeric:tabular-nums}"
        ".track{height:8px;background:#0a1726;border:1px solid #1d3147;border-radius:999px;overflow:hidden}"
        ".fill{height:100%;background:#00C9A7}.fill.warn{background:#F2B705}.fill.bad{background:#f0907f}"
        ".hactions{display:flex;gap:8px;align-items:center;margin-top:10px;flex-wrap:wrap}"
        # mode toggle button in header
        ".mode-toggle-btn{background:#13243a;color:#e6edf3;border:1px solid #1d3147;"
        "border-radius:8px;padding:6px 14px;font-size:13px;font-weight:700;cursor:pointer;"
        "transition:background .2s,border-color .2s,color .2s;white-space:nowrap}"
        ".mode-toggle-btn:hover:not(:disabled){background:#1d3147;border-color:#3a5a78}"
        # chat box (Part C)
        ".chatlog{max-height:260px;overflow:auto;display:flex;flex-direction:column;gap:8px;"
        "margin-bottom:12px;padding-right:4px}"
        ".cmsg{padding:8px 12px;border-radius:10px;font-size:13px;max-width:88%;white-space:pre-wrap;"
        "word-break:break-word}"
        ".cmsg.user{align-self:flex-end;background:#13314a;color:#dbe9f6;border:1px solid #1d4f78}"
        ".cmsg.agent{align-self:flex-start;background:#10243a;color:#cfe0ee;border:1px solid #244a6e}"
        ".cmsg.system{align-self:center;background:#0f1f33;color:#8fb6d9;border:1px dashed #284066;"
        "font-size:12px}"
        ".cmsg .who{display:block;font-size:10px;text-transform:uppercase;letter-spacing:.05em;"
        "opacity:.7;margin-bottom:2px}"
        ".chatform{display:flex;gap:8px;align-items:center}"
        ".chatform input[type=text]{flex:1;margin:0}"
        ".cmsg.agent .msg-body{white-space:normal}"
        ".cmsg.agent .msg-body p{margin:3px 0}"
        ".cmsg.agent .msg-body code{background:#0a1726;padding:1px 4px;border-radius:3px;font-size:12px}"
        ".cmsg.agent .msg-body pre{background:#0a1726;padding:8px;border-radius:4px;"
        "overflow-x:auto;font-size:12px;white-space:pre}"
    )
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{html.escape(title)}</title><style>{style}</style>"
        "<script src='https://cdn.jsdelivr.net/npm/marked/marked.min.js'></script>"
        "</head><body>"
        "<header><span class='brand'>WRAF</span>"
        "<a href='/'>Dashboard</a><a href='/logs'>Live Logs</a>"
        "<a href='/report'>Scientific Report</a>"
        "<a href='/api/status'>Status JSON</a>"
        "<span style='flex:1'></span>"
        # Toggle button — hidden on the splash screen (mode == '').
        # JavaScript below fills the label and handles the switching state.
        "<form method='post' action='/toggle-mode' id='toggle-form' style='display:none'>"
        "<button type='submit' id='mode-toggle' class='mode-toggle-btn'>"
        "<span id='mode-label'>…</span>"
        "</button></form>"
        "</header>"
        f"<main>{body}</main>"
        # Per-page script: fetch /mode, render toggle label, poll every 2.5 s.
        "<script>(function(){"
        "var form=document.getElementById('toggle-form');"
        "var lbl=document.getElementById('mode-label');"
        "var btn=document.getElementById('mode-toggle');"
        "function applyMode(d){"
        "  var m=(d.mode||'');var p=(d.pending_mode||'');"
        "  if(!m||m==='selecting'){if(form)form.style.display='none';return;}"
        "  if(form)form.style.display='';"
        "  if(p){"
        "    var arrow=p==='autopilot'?'&#9881;&#65039; AUTOPILOT':'&#128172; CHAT';"
        "    lbl.innerHTML=(m==='autopilot'?'&#9881;&#65039; AUTOPILOT':'&#128172; CHAT')"
        "      +' &rarr; '+arrow+'&hellip;';"
        "    btn.disabled=true;btn.style.opacity='.55';"
        "  } else {"
        "    lbl.innerHTML=m==='autopilot'?'&#9881;&#65039; AUTOPILOT &nbsp;&#8596; switch to CHAT'"
        "      :'&#128172; CHAT &nbsp;&#8596; switch to AUTOPILOT';"
        "    btn.disabled=false;btn.style.opacity='';"
        "  }"
        "}"
        "function pollMode(){"
        "  fetch('/mode').then(function(r){return r.json();}).then(applyMode).catch(function(){});"
        "}"
        "pollMode();setInterval(pollMode,2500);"
        "})();</script>"
        "</body></html>"
    )


def _status_badge(status: str) -> str:
    return f"<span class='muted'>Status:</span> <strong>{html.escape(status)}</strong>"


def _pipeline_html(pipeline: dict[str, str], errors: dict[str, str]) -> str:
    boxes = []
    for i, stage in enumerate(_PIPELINE_STAGES):
        state = pipeline.get(stage, "idle")
        cls = "" if state == "idle" else state
        label = _STAGE_LABELS.get(stage, stage)
        err = errors.get(stage, "")
        boxes.append(
            f"<div class='stage {cls}' data-stage='{stage}' "
            f"data-err=\"{html.escape(err, quote=True)}\">{html.escape(label)}</div>"
        )
        if i < len(_PIPELINE_STAGES) - 1:
            boxes.append("<span class='arrow'>&rarr;</span>")
    return (
        "<div class='pipe' id='pipe'>" + "".join(boxes) + "</div>"
        "<pre id='pipe-err' style='display:none;margin-top:10px;color:#f8a293'></pre>"
    )


def _change_kind_badge(hypo: Hypothesis) -> str:
    """Distinguish a code (loss/architecture) change from a hyperparameter tweak."""
    if classify_change_kind(hypo) == "code":
        return "<span class='kindbadge kind-code'>Code change</span>"
    return "<span class='kindbadge kind-hp'>Hyperparameter change</span>"


def _source_badge(hypo: Hypothesis) -> str:
    """Show which entry point produced the hypothesis: autopilot or chat (Part C)."""
    source = getattr(hypo, "source", "autopilot") or "autopilot"
    if source == "chat":
        return "<span class='srcbadge src-chat'>chat</span>"
    return "<span class='srcbadge src-auto'>autopilot</span>"


def _score_bars(hypo: Hypothesis) -> str:
    """Render novelty / gain / risk_pen / sim_pen as scannable horizontal bars."""
    rows = (
        ("novelty", hypo.novelty_score, "fill"),
        ("gain", hypo.expected_gain_score, "fill"),
        ("risk pen", hypo.risk_penalty, "fill bad"),
        ("sim pen", hypo.similarity_penalty, "fill warn"),
    )
    cells = []
    for label, value, cls in rows:
        val = float(value or 0.0)
        pct = max(0.0, min(1.0, val)) * 100.0
        cells.append(
            f"<div class='lbl'>{label}</div>"
            f"<div class='track'><div class='{cls}' style='width:{pct:.0f}%'></div></div>"
            f"<div class='num'>{val:.2f}</div>"
        )
    return "<div class='bars'>" + "".join(cells) + "</div>"


def _first_sentence(text: str, limit: int = 240) -> str:
    text = (text or "").strip().replace("\n", " ")
    match = re.search(r"(.+?[.!?])(\s|$)", text)
    sentence = match.group(1) if match else text
    return sentence[:limit]


def _hypothesis_card(hid: str, hypo: Hypothesis, decision: str) -> str:
    anchor = ""
    if hypo.literature_anchors:
        anchor = f" <span class='muted'>[{_linkify(hypo.literature_anchors[0])}]</span>"
    if decision == "pending":
        actions = (
            f"<form method='post' action='/hypothesis/{html.escape(hid)}/approve' style='display:inline'>"
            "<button class='btn approve' type='submit'>Approve</button></form>"
            f"<form method='post' action='/hypothesis/{html.escape(hid)}/reject' style='display:inline'>"
            "<input type='text' name='note' placeholder='Optional rejection note' "
            "style='max-width:240px;display:inline-block;width:auto'>"
            "<button class='btn reject' type='submit'>Reject</button></form>"
        )
    else:
        actions = f"<span class='badge'>{html.escape(decision)}</span>"
    full_rationale = (hypo.scientific_rationale or "").strip()
    rationale_tail = full_rationale[len(_first_sentence(full_rationale)):].strip()
    novelty_block = (
        f"<div class='novelty-arg'>{html.escape(rationale_tail[:280])}</div>"
        if rationale_tail else ""
    )
    return (
        "<div class='hcard'>"
        f"<h3><a href='/hypothesis/{html.escape(hid)}'>{html.escape(hypo.title)}</a>"
        f"{_change_kind_badge(hypo)}"
        f"{_source_badge(hypo)}"
        f"<span class='pill {html.escape(hypo.estimated_risk)}' style='margin-left:8px'>"
        f"{html.escape(hypo.estimated_risk)}</span></h3>"
        f"<div class='just'>{html.escape(_first_sentence(full_rationale))}{anchor}</div>"
        + novelty_block
        + _score_bars(hypo)
        + f"<div class='hactions'>{actions}</div>"
        "</div>"
    )


def _config_field_card(field_name: str, value: str, note: str) -> str:
    """One card per inferred field: name, value, and its confidence justification.

    Structurally modeled on _hypothesis_card; reuses .hcard/.just/.badge — no
    new styling (explicitly not a UI redesign).
    """
    long_value = "\n" in value or len(value) > 88
    rendered = (
        f"<pre>{html.escape(value)}</pre>" if long_value
        else f"<code>{html.escape(value)}</code>"
    )
    return (
        "<div class='hcard'>"
        f"<h3>{html.escape(field_name)}</h3>"
        f"<div>{rendered}</div>"
        f"<div class='just'>{html.escape(note)}</div>"
        "</div>"
    )


def _config_section(snap: dict) -> str:
    """'Inferred Task Config' dashboard section: field cards + approve/reject.

    Approve/Reject act on the whole config (that is what
    wait_for_config_resolution resolves), with the same button forms as
    hypothesis approval.
    """
    parts: list[str] = []
    for cid in snap.get("config_order", []):
        config = snap.get("pending_configs", {}).get(cid)
        if config is None:
            continue
        decision = snap.get("config_decisions", {}).get(cid, "pending")
        cards = "".join(
            _config_field_card(name, value, config.note_for(name))
            for name, value in config.flat_fields()
        )
        if decision == "pending":
            actions = (
                f"<form method='post' action='/config/{html.escape(cid)}/approve' "
                "style='display:inline'>"
                "<button class='btn approve' type='submit'>Approve &amp; write YAML</button></form>"
                f"<form method='post' action='/config/{html.escape(cid)}/reject' "
                "style='display:inline'>"
                "<input type='text' name='note' placeholder='Optional rejection note' "
                "style='max-width:240px;display:inline-block;width:auto'>"
                "<button class='btn reject' type='submit'>Reject</button></form>"
            )
        else:
            actions = f"<span class='badge'>{html.escape(decision)}</span>"
        parts.append(
            "<div class='card'><h2>Inferred Task Config — Awaiting Approval</h2>"
            f"<p class='muted'>task_id <code>{html.escape(config.task_id)}</code> "
            f"&middot; dataset <code>{html.escape(config.dataset_path)}</code> "
            f"&middot; “{html.escape(config.source_description)}”</p>"
            "<div class='hgrid'>" + cards + "</div>"
            f"<div class='hactions'>{actions}</div></div>"
        )
    return "".join(parts)


def _chat_message_html(msg: dict) -> str:
    role = str(msg.get("role", "system"))
    if role not in ("user", "agent", "system"):
        role = "system"
    who = {"user": "You", "agent": "WRAF", "system": "System"}[role]
    text = html.escape(str(msg.get("text", "")))
    return f"<div class='cmsg {role}'><span class='who'>{who}</span>{text}</div>"




def _assistant_card() -> str:
    """Self-contained RAG + tool-router assistant panel (Part 2E).

    Independent of the approval-queue chat box: posts to /api/chat and keeps its
    own conversation history client-side (stateless server, in-memory by design).
    """
    return (
        "<div class='card'><h2>Assistant (RAG + Tools)</h2>"
        "<p class='muted' style='margin-top:-4px'>Ask about the repo, request "
        "research, or say <em>execute &lt;change&gt;</em> to edit code on a branch.</p>"
        "<div class='chatlog' id='oc-log'>"
        "<div class='cmsg system'><span class='who'>System</span>"
        "Direct answers come from repo + literature retrieval. Tool calls run "
        "research or the coding agent.</div></div>"
        "<form class='chatform' id='oc-form'>"
        "<input type='text' id='oc-input' autocomplete='off' "
        "placeholder='Ask anything, e.g. \"where is the loss computed?\"'>"
        "<button class='btn approve' type='submit'>Send</button></form>"
        "<script>"
        "(function(){"
        "var hist=[];"
        "function esc(s){return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}"
        "var who={user:'You',agent:'WRAF',system:'System'};"
        "function add(role,text){var box=document.getElementById('oc-log');"
        "var d=document.createElement('div');d.className='cmsg '+role;"
        "var lbl=\"<span class='who'>\"+who[role]+\"</span>\";"
        "if(role==='agent'&&typeof marked!=='undefined'){"
        "d.style.cssText='opacity:0;transform:translateY(5px)';"
        "d.innerHTML=lbl+\"<span class='msg-body'>\"+marked.parse(text)+\"</span>\";"
        "box.appendChild(d);box.scrollTop=box.scrollHeight;"
        "requestAnimationFrame(function(){"
        "d.style.transition='opacity 0.3s,transform 0.3s';"
        "d.style.opacity='1';d.style.transform='translateY(0)';});"
        "}else{"
        "d.innerHTML=lbl+esc(text);"
        "box.appendChild(d);box.scrollTop=box.scrollHeight;}}"
        "var form=document.getElementById('oc-form');"
        "var input=document.getElementById('oc-input');"
        "form.addEventListener('submit',function(e){e.preventDefault();"
        "var text=(input.value||'').trim();if(!text)return;"
        "add('user',text);hist.push({role:'user',content:text});"
        "input.value='';input.disabled=true;"
        "var tbox=document.getElementById('oc-log');"
        "var thinking=document.createElement('div');thinking.className='cmsg system';"
        "thinking.innerHTML=\"<span class='who'>System</span>thinking…\";"
        "tbox.appendChild(thinking);tbox.scrollTop=tbox.scrollHeight;"
        "fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},"
        "body:JSON.stringify({message:text,history:hist})})"
        ".then(function(r){return r.json();}).then(function(d){"
        "tbox.removeChild(thinking);"
        "var resp=d.response||'(no response)';"
        "if(d.tool_used){"
        "var lbl=d.tool_used==='research'?'searched literature':'executed change';"
        "resp='['+lbl+'] '+resp;}"
        "add('agent',resp);hist.push({role:'agent',content:resp});})"
        ".catch(function(){try{tbox.removeChild(thinking);}catch(e){}"
        "add('system','Request failed.');})"
        ".then(function(){input.disabled=false;input.focus();});});"
        "})();"
        "</script></div>"
    )


def _dashboard_html(state: UIState) -> str:
    snap = state.snapshot()

    # ---- sidebar ----
    best = snap["best_run"]
    best_metric = "—"
    if best:
        best_metric = f"{html.escape(str(best.get('metric','')))} = {html.escape(str(best.get('value','')))}"
    baseline = snap["baseline"]
    baseline_txt = "—" if baseline is None else f"{baseline:.4f}"
    sidebar = (
        "<aside class='sidebar'>"
        "<div class='k'>Cycle</div><div class='v accent' id='sb-cycle'>"
        f"{snap['cycle']}</div>"
        "<div class='k'>Status</div><div class='v'><span class='badge' id='sb-status'>"
        f"{html.escape(snap['status'])}</span></div>"
        "<div class='k'>Elapsed</div><div class='v' id='sb-elapsed'>0s</div>"
        "<div class='k'>Best metric</div><div class='v accent' id='sb-best'>"
        f"{best_metric}</div>"
        "<div class='k'>Baseline</div><div class='v' id='sb-baseline'>"
        f"{baseline_txt}</div>"
        "</aside>"
    )

    # ---- pipeline + chart ----
    pipeline_card = (
        "<div class='card'><h2>Pipeline</h2>"
        "<p class='muted' style='margin-top:-4px'>Click a red step to expand its error.</p>"
        + _pipeline_html(snap["pipeline"], snap["pipeline_errors"])
        + "</div>"
    )
    train_card = (
        "<div class='card'><h2>Live Training</h2>"
        "<div style='display:flex;gap:16px;font-size:12px;margin-bottom:6px'>"
        "<span style='color:#00C9A7'>&#9632; loss (left)</span>"
        "<span style='color:#F2B705'>&#9632; acc1 % (right)</span>"
        "<span class='muted' id='train-status'>waiting for a run…</span></div>"
        "<canvas id='trainchart' width='900' height='260'></canvas></div>"
    )
    chart_card = (
        "<div class='card'><h2>Primary Metric by Cycle</h2>"
        "<canvas id='chart' width='900' height='320'></canvas>"
        "<p class='muted' id='chart-empty'>No completed runs yet — the chart fills in "
        "after each cycle.</p></div>"
    )

    content_parts = [pipeline_card, train_card, chart_card]

    # RAG + tool-router assistant (fast path, parallel to autopilot/approval).
    content_parts.insert(0, _assistant_card())


    if best:
        content_parts.append(
            "<div class='card'><h2>Best Run So Far</h2>"
            f"<p><strong>{html.escape(str(best.get('title', '')))}</strong></p>"
            f"<p class='win'>{html.escape(str(best.get('metric', '')))} = "
            f"{html.escape(str(best.get('value', '')))}</p>"
            f"<p class='muted'>branch: {html.escape(str(best.get('branch', '')))}</p></div>"
        )

    pending = [hid for hid in snap["order"] if snap["decisions"].get(hid) == "pending"]
    if pending:
        cards = [
            _hypothesis_card(hid, snap["hypotheses"][hid], snap["decisions"].get(hid, "pending"))
            for hid in snap["order"]
        ]
        content_parts.append(
            "<div class='card'><h2>Awaiting Approval</h2>"
            "<div class='hgrid'>" + "".join(cards) + "</div></div>"
        )

    # Auto-config proposals (parallel approval flow; see wraf.auto_config).
    if snap.get("config_order"):
        content_parts.append(_config_section(snap))

    history = snap["history_rows"]
    table = [
        "<table><tr><th>#</th><th>Hypothesis</th><th>Status</th><th>Primary</th>"
        "<th>vs Baseline</th><th>Duration (s)</th><th>Branch</th></tr>"
    ]
    if not history:
        table.append("<tr><td colspan='7' class='muted'>No experiments recorded yet.</td></tr>")
    for row in history:
        win_cls = "win" if row.get("beat_baseline") else "lose"
        vs = "beat" if row.get("beat_baseline") else "no"
        table.append(
            "<tr>"
            f"<td>{html.escape(str(row.get('index', '')))}</td>"
            f"<td>{html.escape(str(row.get('title', '')))}</td>"
            f"<td>{html.escape(str(row.get('status', '')))}</td>"
            f"<td>{html.escape(str(row.get('primary', '')))}</td>"
            f"<td class='{win_cls}'>{vs}</td>"
            f"<td>{html.escape(str(row.get('duration', '')))}</td>"
            f"<td class='muted'>{html.escape(str(row.get('branch', '')))}</td></tr>"
        )
    table.append("</table>")
    content_parts.append("<div class='card'><h2>Experiment History</h2>" + "".join(table) + "</div>")

    body = (
        f"<h1>WRAF — Wireless Research Agent Framework</h1>"
        f"<p>{_status_badge(snap['status'])} "
        f"<span class='badge' id='sb-pplx'>Perplexity spend: "
        f"${snap['perplexity_spend_usd']:.2f} ({snap['perplexity_calls']} calls)</span></p>"
        "<div class='dash'>" + sidebar + "<section class='content'>"
        + "".join(content_parts)
        + "</section></div>"
        + _DASHBOARD_JS
    )
    return body


_DASHBOARD_JS = """
<script>
function fmtElapsed(s){s=Math.floor(s);var h=Math.floor(s/3600),m=Math.floor((s%3600)/60),x=s%60;
  if(h)return h+'h '+m+'m';if(m)return m+'m '+x+'s';return x+'s';}
function drawChart(series, baseline){
  var c=document.getElementById('chart');if(!c)return;var ctx=c.getContext('2d');
  var W=c.width,H=c.height,pad=44;ctx.clearRect(0,0,W,H);
  var empty=document.getElementById('chart-empty');
  if(empty)empty.style.display=series.length?'none':'block';
  var ys=series.map(p=>p.y);if(baseline!=null)ys.push(baseline);
  if(!ys.length){ys=[0,100];}
  var ymin=Math.min.apply(null,ys),ymax=Math.max.apply(null,ys);
  if(ymin===ymax){ymin-=1;ymax+=1;}var span=ymax-ymin;ymin-=span*0.1;ymax+=span*0.1;
  var xmax=Math.max(series.length,1);
  function X(i){return pad+(W-pad-12)*(series.length<=1?0.5:(i/(xmax-1)));}
  function Y(v){return H-pad-(H-pad-12)*((v-ymin)/(ymax-ymin));}
  // axes
  ctx.strokeStyle='#1d3147';ctx.lineWidth=1;ctx.beginPath();
  ctx.moveTo(pad,12);ctx.lineTo(pad,H-pad);ctx.lineTo(W-12,H-pad);ctx.stroke();
  ctx.fillStyle='#7d93a8';ctx.font='11px monospace';
  for(var g=0;g<=4;g++){var v=ymin+(ymax-ymin)*g/4;var yy=Y(v);
    ctx.fillText(v.toFixed(1),4,yy+3);ctx.strokeStyle='#10243a';ctx.beginPath();
    ctx.moveTo(pad,yy);ctx.lineTo(W-12,yy);ctx.stroke();}
  // baseline dashed
  if(baseline!=null){ctx.strokeStyle='#e8d171';ctx.setLineDash([6,5]);ctx.beginPath();
    ctx.moveTo(pad,Y(baseline));ctx.lineTo(W-12,Y(baseline));ctx.stroke();ctx.setLineDash([]);
    ctx.fillStyle='#e8d171';ctx.fillText('baseline '+baseline.toFixed(2),pad+6,Y(baseline)-5);}
  // series line
  if(series.length){ctx.strokeStyle='#00C9A7';ctx.lineWidth=2;ctx.beginPath();
    series.forEach(function(p,i){var xx=X(i),yy=Y(p.y);if(i===0)ctx.moveTo(xx,yy);else ctx.lineTo(xx,yy);});
    ctx.stroke();
    series.forEach(function(p,i){var xx=X(i),yy=Y(p.y);ctx.beginPath();
      ctx.fillStyle=p.beat?'#3fe0a8':'#8fb6d9';ctx.arc(xx,yy,4,0,6.283);ctx.fill();});}
}
function refresh(){
  fetch('/api/status').then(r=>r.json()).then(function(d){
    var sc=document.getElementById('sb-cycle');if(sc)sc.textContent=d.cycle;
    var ss=document.getElementById('sb-status');if(ss)ss.textContent=d.status;
    var se=document.getElementById('sb-elapsed');if(se)se.textContent=fmtElapsed(d.elapsed_seconds||0);
    var sbl=document.getElementById('sb-baseline');
    if(sbl)sbl.textContent=(d.baseline==null)?'—':Number(d.baseline).toFixed(4);
    var sb=document.getElementById('sb-best');
    if(sb&&d.best_run)sb.textContent=d.best_run.metric+' = '+d.best_run.value;
    var px=document.getElementById('sb-pplx');
    if(px)px.textContent='Perplexity spend: $'+Number(d.perplexity_spend_usd||0).toFixed(2)+
      ' ('+(d.perplexity_calls||0)+' calls)';
    var pipe=d.pipeline||{};var perr=d.pipeline_errors||{};
    document.querySelectorAll('#pipe .stage').forEach(function(el){
      var st=pipe[el.dataset.stage]||'idle';el.className='stage'+(st==='idle'?'':' '+st);
      el.dataset.err=perr[el.dataset.stage]||'';
      el.style.cursor=(st==='error'&&el.dataset.err)?'pointer':'default';});
    drawChart(d.metric_series||[], d.baseline);
    renderChat(d.chat_log||[]);
  }).catch(function(){});
}
// Stepper: click a failed step to expand its captured error (Part C1).
document.addEventListener('click',function(e){
  var s=e.target.closest&&e.target.closest('#pipe .stage');if(!s)return;
  var box=document.getElementById('pipe-err');if(!box)return;
  var err=s.dataset.err||'';
  if(err){box.textContent='['+s.dataset.stage+'] '+err;box.style.display='block';}
  else{box.style.display='none';}
});
// Chat box (Part C): render transcript + async send. Only present in chat mode.
var _chatLen=-1;
function escHtml(s){return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;')
  .replace(/>/g,'&gt;');}
function renderChat(log){
  var box=document.getElementById('chatlog');if(!box)return;
  if(log.length===_chatLen)return;
  var atBottom=(box.scrollTop+box.clientHeight>=box.scrollHeight-30);
  var who={user:'You',agent:'WRAF',system:'System'};
  box.innerHTML=log.map(function(m){
    var r=(m.role==='user'||m.role==='agent'||m.role==='system')?m.role:'system';
    return "<div class='cmsg "+r+"'><span class='who'>"+who[r]+"</span>"+escHtml(m.text)+"</div>";
  }).join('');
  _chatLen=log.length;
  if(atBottom)box.scrollTop=box.scrollHeight;
}
(function(){
  var form=document.getElementById('chatform');if(!form)return;
  var input=document.getElementById('chatinput');
  form.addEventListener('submit',function(e){
    e.preventDefault();var text=(input.value||'').trim();if(!text)return;
    input.value='';input.disabled=true;
    fetch('/chat',{method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded'},
      body:'prompt='+encodeURIComponent(text)})
      .then(function(){_chatLen=-1;refresh();})
      .catch(function(){})
      .then(function(){input.disabled=false;input.focus();});
  });
})();
// Live training chart (Part C2): parse [train:out] loss=/acc1= off the SSE feed.
(function(){
  var c=document.getElementById('trainchart');if(!c)return;var ctx=c.getContext('2d');
  var statusEl=document.getElementById('train-status');
  var loss=[],acc=[],step=0,MAXN=600,pad=42;
  function reset(){loss=[];acc=[];step=0;draw();}
  function ext(arr){if(!arr.length)return[0,1];var mn=arr[0].y,mx=arr[0].y;
    arr.forEach(function(p){if(p.y<mn)mn=p.y;if(p.y>mx)mx=p.y;});
    if(mn===mx){mn-=1;mx+=1;}return[mn,mx];}
  function draw(){
    var W=c.width,H=c.height;ctx.clearRect(0,0,W,H);
    ctx.strokeStyle='#1d3147';ctx.lineWidth=1;ctx.beginPath();
    ctx.moveTo(pad,10);ctx.lineTo(pad,H-26);ctx.lineTo(W-pad,H-26);ctx.stroke();
    var n=Math.max(loss.length,2);
    function X(i){return pad+(W-2*pad)*(n<=1?0:i/(n-1));}
    var le=ext(loss);function YL(v){return (H-26)-((H-36)*((v-le[0])/(le[1]-le[0])));}
    function YA(v){return (H-26)-((H-36)*(v/100));}
    ctx.fillStyle='#7d93a8';ctx.font='10px monospace';
    for(var g=0;g<=4;g++){var lv=le[0]+(le[1]-le[0])*g/4;ctx.fillText(lv.toFixed(2),2,YL(lv)+3);
      var av=100*g/4;ctx.fillText(av.toFixed(0),W-pad+4,YA(av)+3);}
    if(loss.length){ctx.strokeStyle='#00C9A7';ctx.lineWidth=2;ctx.beginPath();
      loss.forEach(function(p,i){var x=X(i),y=YL(p.y);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();}
    if(acc.length){ctx.strokeStyle='#F2B705';ctx.lineWidth=2;ctx.beginPath();
      acc.forEach(function(p,i){var x=X(i),y=YA(p.y);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();}
  }
  var es=new EventSource('/logs/stream');
  es.onmessage=function(e){var ev;try{ev=JSON.parse(e.data);}catch(_){return;}
    var m=ev.msg||'';
    if(m.indexOf('[run] launching')>=0){reset();if(statusEl)statusEl.textContent='running\u2026';return;}
    if(ev.module!=='runner')return;
    var lm=m.match(/loss=([0-9.eE+-]+)/);if(!lm)return;
    var am=m.match(/acc1=([0-9.eE+-]+)/);
    step++;loss.push({x:step,y:parseFloat(lm[1])});
    if(am)acc.push({x:step,y:parseFloat(am[1])});
    if(loss.length>MAXN)loss.shift();if(acc.length>MAXN)acc.shift();
    if(statusEl)statusEl.textContent='step '+step+'  loss='+parseFloat(lm[1]).toFixed(3)+
      (am?'  acc1='+parseFloat(am[1]).toFixed(1)+'%':'');
    draw();
  };
  draw();
})();
refresh();setInterval(refresh,3000);
</script>
"""


def _render_diff(diff: str) -> str:
    rendered = []
    for line in diff.splitlines():
        safe = html.escape(line)
        if line.startswith("+") and not line.startswith("+++"):
            rendered.append(f"<span style='color:#76d7a0'>{safe}</span>")
        elif line.startswith("-") and not line.startswith("---"):
            rendered.append(f"<span style='color:#f0907f'>{safe}</span>")
        elif line.startswith("@@"):
            rendered.append(f"<span style='color:#7fb2ff'>{safe}</span>")
        else:
            rendered.append(safe)
    return "<pre>" + "\n".join(rendered) + "</pre>"


def _timeline_html(decision: str, matched: dict | None, status: str) -> str:
    nodes: list[tuple[str, str]] = [("Proposed", "on")]
    if decision == "approved":
        nodes.append(("Approved", "on"))
    elif decision == "rejected":
        nodes.append(("Rejected", "bad"))
    else:
        nodes.append(("Pending decision", "off"))

    if decision == "approved":
        running_on = "on" if (matched is not None or status == "running") else "off"
        nodes.append(("Running", running_on))
        if matched is not None:
            ok = bool(matched.get("beat_baseline")) or matched.get("status") == "success"
            label = f"Result: {matched.get('primary', 'n/a')}"
            nodes.append((label, "on" if ok else "bad"))
        else:
            nodes.append(("Result", "off"))

    chips = []
    for i, (label, cls) in enumerate(nodes):
        chips.append(f"<span class='node {cls}'>{html.escape(label)}</span>")
        if i < len(nodes) - 1:
            chips.append("<span class='arrow'>&rarr;</span>")
    return "<div class='tl'>" + "".join(chips) + "</div>"


def _hypothesis_html(state: UIState, hypothesis_id: str) -> str:
    snap = state.snapshot()
    hypo = snap["hypotheses"].get(hypothesis_id)
    if hypo is None:
        return "<h1>Hypothesis not found</h1><p><a href='/'>Back to dashboard</a></p>"

    anchors = "".join(
        f"<li>{_linkify(a)}</li>" for a in hypo.literature_anchors
    ) or "<li class='muted'>(none)</li>"
    changes = []
    for change in hypo.proposed_changes:
        changes.append(
            f"<p><strong>{html.escape(change.file_path)}</strong> "
            f"<span class='muted'>({html.escape(change.change_type)})</span><br>"
            f"{html.escape(change.description)}</p>{_render_diff(change.diff_preview)}"
        )

    decision = snap["decisions"].get(hypothesis_id, "pending")
    matched = next((r for r in snap["history_rows"] if r.get("title") == hypo.title), None)
    timeline = _timeline_html(decision, matched, snap["status"])
    why = (
        "<details open><summary>Why this hypothesis</summary>"
        "<div style='margin-top:8px'>"
        f"<p><strong>Predicted magnitude:</strong> {html.escape(hypo.predicted_magnitude)}</p>"
        f"<p><strong>Null hypothesis:</strong> {html.escape(hypo.null_hypothesis)}</p>"
        f"<p><strong>Literature anchors:</strong></p><ul>{anchors}</ul>"
        "</div></details>"
    )

    actions = ""
    if decision == "pending":
        actions = (
            f"<form method='post' action='/hypothesis/{html.escape(hypothesis_id)}/approve' "
            "style='display:inline'><button class='btn approve' type='submit'>Approve</button></form>"
            f"<form method='post' action='/hypothesis/{html.escape(hypothesis_id)}/reject' "
            "style='display:inline'>"
            "<input type='text' name='note' placeholder='Optional rejection note'>"
            "<button class='btn reject' type='submit'>Reject</button></form>"
        )
    else:
        actions = f"<p>Decision recorded: <strong>{html.escape(decision)}</strong></p>"

    return (
        f"<h1>{html.escape(hypo.title)}</h1>"
        f"<p>{_change_kind_badge(hypo)} {_source_badge(hypo)} "
        f"<span class='pill {html.escape(hypo.estimated_risk)}'>risk: "
        f"{html.escape(hypo.estimated_risk)}</span></p>"
        "<div class='card'><h2>Status Timeline</h2>" + timeline + "</div>"
        "<div class='card'><h2>Score Breakdown</h2>" + _score_bars(hypo) + "</div>"
        "<div class='card'><h2>Scientific Rationale</h2>"
        f"<p>{html.escape(hypo.scientific_rationale)}</p>" + why + "</div>"
        "<div class='card'><h2>Prediction</h2>"
        f"<p>Metric <code>{html.escape(hypo.predicted_metric)}</code> expected to "
        f"<strong>{html.escape(hypo.predicted_direction)}</strong> "
        f"({html.escape(hypo.predicted_magnitude)}).</p>"
        f"<p><strong>Null hypothesis:</strong> {html.escape(hypo.null_hypothesis)}</p></div>"
        f"<div class='card'><h2>Literature Anchors</h2><ul>{anchors}</ul></div>"
        "<div class='card'><h2>Affected Files &amp; Diff Preview</h2>"
        + "".join(changes)
        + "</div>"
        f"<div class='card'><h2>Decision</h2>{actions}</div>"
        "<p><a href='/'>&larr; Back to dashboard</a></p>"
    )


def _linkify(anchor: str) -> str:
    safe = html.escape(anchor)
    if anchor.startswith("http://") or anchor.startswith("https://"):
        return f"<a href='{safe}' target='_blank' rel='noopener noreferrer'>{safe}</a>"
    return safe


def markdown_to_html(md: str) -> str:
    """Minimal, safe Markdown renderer (headings, lists, code, bold, inline code)."""
    out: list[str] = []
    in_code = False
    in_list = False
    for raw in md.splitlines():
        if raw.strip().startswith("```"):
            if in_code:
                out.append("</pre>")
                in_code = False
            else:
                out.append("<pre>")
                in_code = True
            continue
        if in_code:
            out.append(html.escape(raw))
            continue
        if raw.startswith("- ") or raw.startswith("  - "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline_md(raw.strip()[2:])}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if raw.startswith("### "):
            out.append(f"<h3>{_inline_md(raw[4:])}</h3>")
        elif raw.startswith("## "):
            out.append(f"<h2>{_inline_md(raw[3:])}</h2>")
        elif raw.startswith("# "):
            out.append(f"<h1>{_inline_md(raw[2:])}</h1>")
        elif raw.strip() == "":
            out.append("")
        else:
            out.append(f"<p>{_inline_md(raw)}</p>")
    if in_list:
        out.append("</ul>")
    if in_code:
        out.append("</pre>")
    return "\n".join(out)


def _inline_md(text: str) -> str:
    safe = html.escape(text)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
    safe = re.sub(r"`(.+?)`", r"<code>\1</code>", safe)
    return safe


# ------------------ live log monitor ------------------
def _logs_html() -> str:
    return _LOGS_BODY


_LOGS_BODY = """
<h1>Live Log Monitor</h1>
<div class='card' style='padding:0;overflow:hidden'>
  <div id='logbar' style='display:flex;flex-wrap:wrap;gap:6px;align-items:center;
       padding:10px 12px;border-bottom:1px solid #1d3147;background:#0d1c30'>
    <span class='muted' style='font-size:12px'>Module:</span>
    <button class='lf mod on' data-mod='all'>ALL</button>
    <button class='lf mod' data-mod='llm'>LLM</button>
    <button class='lf mod' data-mod='search'>SEARCH</button>
    <button class='lf mod' data-mod='hypothesis_engine'>HYPO</button>
    <button class='lf mod' data-mod='chat'>CHAT</button>
    <button class='lf mod' data-mod='code'>CODE</button>
    <button class='lf mod' data-mod='branch'>GIT</button>
    <button class='lf mod' data-mod='runner'>TRAIN</button>
    <button class='lf mod' data-mod='parser'>PARSER</button>
    <button class='lf mod' data-mod='memory'>MEMORY</button>
    <button class='lf mod' data-mod='report'>REPORT</button>
    <span style='width:14px'></span>
    <span class='muted' style='font-size:12px'>Level:</span>
    <button class='lf lvl on' data-lvl='DEBUG'>DEBUG</button>
    <button class='lf lvl on' data-lvl='INFO'>INFO</button>
    <button class='lf lvl on' data-lvl='WARN'>WARN</button>
    <button class='lf lvl on' data-lvl='ERROR'>ERROR</button>
    <span style='flex:1'></span>
    <button class='lf' id='btn-clear'>Clear</button>
    <button class='lf' id='btn-pause'>Pause</button>
    <button class='lf' id='btn-dl'>Download .txt</button>
    <span class='badge' id='conn'>connecting…</span>
  </div>
  <div id='log' style='height:70vh;overflow:auto;background:#000;color:#cbd5e1;
       font-family:ui-monospace,Consolas,monospace;font-size:12.5px;padding:10px 12px'></div>
</div>
<style>
.lf{background:#13243a;color:#9fb3c8;border:1px solid #1d3147;border-radius:6px;
    padding:4px 10px;font-size:12px;font-weight:700;cursor:pointer}
.lf.on{background:#0f3324;color:#3fe0a8;border-color:#1c6346}
#log .ln{white-space:pre-wrap;word-break:break-word;padding:1px 0;border-bottom:1px solid #0a0f17}
#log .ts{color:#475569}#log .mod{color:#64748b}
#log details{margin:2px 0}#log summary{cursor:pointer}
#log pre{margin:4px 0;background:#0a0f17;border-color:#1d2a3a;color:#cbd5e1}
</style>
<script>
(function(){
  var LEVEL_COLOR={DEBUG:'#64748B',INFO:'#00C9A7',WARN:'#F59E0B',ERROR:'#EF4444'};
  var MODULE_COLOR={llm:'#a78bfa',search:'#38bdf8',hypothesis_engine:'#fbbf24',
    chat:'#fb923c',code:'#2dd4bf',branch:'#94a3b8',git:'#94a3b8',runner:'#34d399',
    parser:'#22d3ee',memory:'#f0abfc',report:'#60a5fa',orchestrator:'#cbd5e1',
    repo_analyst:'#cbd5e1',ui:'#94a3b8',system:'#94a3b8',isolation:'#cbd5e1',
    preprocessor:'#cbd5e1'};
  function modColor(m){return MODULE_COLOR[m]||'#64748b';}
  document.querySelectorAll('.lf.mod').forEach(function(b){
    var m=b.dataset.mod;if(m&&m!=='all')b.style.color=modColor(m);});
  var logEl=document.getElementById('log');
  var conn=document.getElementById('conn');
  var paused=false, modFilter='all', levels={DEBUG:1,INFO:1,WARN:1,ERROR:1};
  function pad(n){return n<10?'0'+n:''+n;}
  function hhmmss(iso){var d=new Date(iso);if(isNaN(d))return '--:--:--';
    return pad(d.getHours())+':'+pad(d.getMinutes())+':'+pad(d.getSeconds());}
  function visible(ev){if(!levels[ev.level])return false;
    if(modFilter==='all')return true;return ev.module===modFilter;}
  function makeLine(ev){
    var wrap=document.createElement('div');wrap.className='ln';
    wrap.dataset.mod=ev.module;wrap.dataset.lvl=ev.level;
    var color=LEVEL_COLOR[ev.level]||'#cbd5e1';
    var head=document.createElement('span');
    head.innerHTML="<span class='ts'>["+hhmmss(ev.ts)+"]</span> <span class='mod' style='color:"+
       modColor(ev.module)+"'>["+ev.module.toUpperCase()+"]</span> ";
    var lvlSpan=document.createElement('span');lvlSpan.style.color=color;
    lvlSpan.style.fontWeight='700';lvlSpan.textContent='['+ev.level+'] ';
    wrap.appendChild(head);wrap.appendChild(lvlSpan);
    var msg=ev.msg||'';
    var isPrompt=msg.indexOf('PROMPT \\u25b6')===0||msg.indexOf('PROMPT ')===0&&ev.module==='llm';
    var isResp=msg.indexOf('RESPONSE \\u25c0')===0||msg.indexOf('RESPONSE ')===0&&ev.module==='llm';
    var multiline=msg.indexOf('\\n')>=0;
    if((isPrompt||isResp)||(ev.level==='ERROR'&&multiline)){
      var det=document.createElement('details');
      var sum=document.createElement('summary');
      sum.style.color=color;
      sum.textContent=isPrompt?'LLM prompt (click to expand)':
                      isResp?'LLM response (click to expand)':'Error / traceback (expand)';
      var pre=document.createElement('pre');pre.textContent=msg;
      if(ev.level==='ERROR'){pre.style.color='#EF4444';}
      det.appendChild(sum);det.appendChild(pre);wrap.appendChild(det);
    } else if(ev.module==='runner'&&msg.indexOf('[train:out]')===0){
      var s=document.createElement('span');s.style.color='#3fe0a8';
      s.textContent=msg.replace('[train:out] ','');wrap.appendChild(s);
    } else if(ev.module==='runner'&&msg.indexOf('[train:err]')===0){
      var s2=document.createElement('span');s2.style.color='#F59E0B';
      s2.textContent=msg.replace('[train:err] ','');wrap.appendChild(s2);
    } else if(ev.module==='parser'&&msg.indexOf('\\u2713')>=0){
      var s3=document.createElement('span');s3.style.color='#00C9A7';
      s3.style.fontWeight='800';s3.textContent=msg;wrap.appendChild(s3);
    } else if(ev.module==='branch'){
      var s4=document.createElement('span');s4.style.color=color;
      s4.textContent='\\u2387 '+msg;wrap.appendChild(s4);
    } else {
      var s5=document.createElement('span');s5.style.color=color;
      s5.textContent=msg;wrap.appendChild(s5);
    }
    return wrap;
  }
  function append(ev){
    var line=makeLine(ev);
    if(!visible(ev))line.style.display='none';
    logEl.appendChild(line);
    while(logEl.childNodes.length>5000)logEl.removeChild(logEl.firstChild);
    if(!paused)logEl.scrollTop=logEl.scrollHeight;
  }
  function reapply(){
    logEl.childNodes.forEach(function(n){
      if(!n.dataset)return;
      var ok=levels[n.dataset.lvl]&&(modFilter==='all'||n.dataset.mod===modFilter);
      n.style.display=ok?'':'none';
    });
  }
  document.querySelectorAll('.lf.mod').forEach(function(b){b.onclick=function(){
    document.querySelectorAll('.lf.mod').forEach(function(x){x.classList.remove('on');});
    b.classList.add('on');modFilter=b.dataset.mod;reapply();};});
  document.querySelectorAll('.lf.lvl').forEach(function(b){b.onclick=function(){
    b.classList.toggle('on');levels[b.dataset.lvl]=b.classList.contains('on')?1:0;reapply();};});
  document.getElementById('btn-clear').onclick=function(){logEl.innerHTML='';};
  document.getElementById('btn-pause').onclick=function(){paused=!paused;
    this.textContent=paused?'Resume':'Pause';this.classList.toggle('on',paused);
    if(!paused)logEl.scrollTop=logEl.scrollHeight;};
  document.getElementById('btn-dl').onclick=function(){
    var txt='';logEl.childNodes.forEach(function(n){if(n.style.display!=='none')txt+=n.textContent+'\\n';});
    var a=document.createElement('a');
    a.href=URL.createObjectURL(new Blob([txt],{type:'text/plain'}));
    a.download='wraf-logs.txt';a.click();};
  var es=new EventSource('/logs/stream');
  es.onopen=function(){conn.textContent='live';conn.style.background='#0f3324';conn.style.color='#3fe0a8';};
  es.onerror=function(){conn.textContent='reconnecting…';conn.style.background='#3a1a16';conn.style.color='#f8a293';};
  es.onmessage=function(e){try{append(JSON.parse(e.data));}catch(err){}};
})();
</script>
"""


# ------------------ mode selection splash ------------------
def _mode_select_html() -> str:
    """Full-page mode selection screen shown when WRAF_MODE is not pre-configured."""
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>WRAF — Choose Mode</title><style>"
        "*{box-sizing:border-box}"
        "body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#0A1628;"
        "color:#e6edf3;min-height:100vh;display:flex;flex-direction:column}"
        "header{background:#0d1c30;padding:14px 28px;border-bottom:1px solid #1d3147;"
        "display:flex;align-items:center;gap:14px}"
        ".brand{color:#00C9A7;font-weight:800;font-size:18px}"
        ".brand-sub{color:#4d6a80;font-size:13px}"
        ".wrap{flex:1;display:flex;flex-direction:column;align-items:center;"
        "justify-content:center;padding:52px 24px 72px}"
        "h1{font-size:30px;text-align:center;margin:0 0 10px;font-weight:800}"
        ".sub{color:#7d93a8;text-align:center;margin:0 0 52px;font-size:15px}"
        ".grid{display:grid;grid-template-columns:1fr 1fr;gap:28px;max-width:760px;width:100%}"
        "@media(max-width:620px){.grid{grid-template-columns:1fr}}"
        # card base
        ".mcard{background:#0f1f33;border:2px solid #1d3147;border-radius:18px;"
        "padding:38px 30px 30px;cursor:pointer;transition:border-color .22s,box-shadow .22s,transform .22s;"
        "text-align:center;display:flex;flex-direction:column}"
        ".mcard:hover{transform:translateY(-6px)}"
        ".mcard.auto:hover{border-color:#00C9A7;box-shadow:0 16px 52px rgba(0,201,167,.15)}"
        ".mcard.cht:hover{border-color:#d48ef5;box-shadow:0 16px 52px rgba(212,142,245,.15)}"
        # card contents
        ".mcard .ico{font-size:54px;margin-bottom:22px;line-height:1}"
        ".mcard h2{margin:0 0 14px;font-size:23px;font-weight:800;letter-spacing:.01em}"
        ".mcard.auto h2{color:#00C9A7}"
        ".mcard.cht h2{color:#d48ef5}"
        ".mcard p{color:#9fb3c8;font-size:14px;line-height:1.7;margin:0 0 24px;flex:1}"
        # option row (max cycles)
        ".opt{display:flex;align-items:center;justify-content:center;gap:10px;"
        "font-size:13px;color:#9fb3c8;margin-bottom:22px}"
        ".opt label{white-space:nowrap}"
        "input[type=number]{width:74px;padding:7px 8px;background:#06101d;border:1px solid #1d3147;"
        "border-radius:6px;color:#e6edf3;font-size:13px;text-align:center;"
        "transition:border-color .2s}"
        "input[type=number]:focus{outline:0;border-color:#00C9A7}"
        # start button
        ".mcard .sbtn{border:0;border-radius:10px;padding:14px 24px;font-size:15px;"
        "font-weight:800;cursor:pointer;width:100%;letter-spacing:.04em;"
        "transition:opacity .15s,transform .1s}"
        ".mcard .sbtn:hover{opacity:.88;transform:translateY(-1px)}"
        ".mcard.auto .sbtn{background:#00C9A7;color:#03201a}"
        ".mcard.cht .sbtn{background:#7c3fa0;color:#f2e3ff}"
        # entrance animation
        "@keyframes fadeUp{from{opacity:0;transform:translateY(26px)}to{opacity:1;transform:translateY(0)}}"
        ".mcard{animation:fadeUp .42s ease both}"
        ".mcard:nth-child(2){animation-delay:.13s}"
        # divider label
        ".vs{display:flex;align-items:center;justify-content:center;color:#3a4f66;"
        "font-weight:800;font-size:13px;padding:0 4px;align-self:center}"
        "@media(max-width:620px){.vs{display:none}}"
        "</style></head><body>"
        "<header>"
        "<span class='brand'>WRAF</span>"
        "<span class='brand-sub'>Wireless Research Agent Framework</span>"
        "</header>"
        "<div class='wrap'>"
        "<h1>Choose your research mode</h1>"
        "<p class='sub'>Select how WRAF should operate. Set <code>WRAF_MODE</code> in your "
        "<code>.env</code> to skip this screen on the next run.</p>"
        "<div class='grid'>"

        # ---- Autopilot card ----
        "<form method='post' action='/select-mode' id='form-auto'>"
        "<input type='hidden' name='mode' value='autopilot'>"
        "<div class='mcard auto' onclick=\"document.getElementById('form-auto').requestSubmit()\">"
        "<div class='ico'>&#9881;&#65039;</div>"
        "<h2>AUTOPILOT</h2>"
        "<p>WRAF autonomously proposes, scores, and runs experiments in a continuous loop. "
        "Each hypothesis is grounded in literature and queued for your approval before training.</p>"
        "<div class='opt'>"
        "<label for='mc'>Max cycles:</label>"
        "<input type='number' id='mc' name='max_cycles' value='5' min='1' max='999' "
        "onclick='event.stopPropagation()'>"
        "</div>"
        "<button class='sbtn' type='submit'>Start Autopilot &rarr;</button>"
        "</div></form>"

        "<div class='vs'>or</div>"

        # ---- Chat card ----
        "<form method='post' action='/select-mode' id='form-chat'>"
        "<input type='hidden' name='mode' value='chat'>"
        "<input type='hidden' name='max_cycles' value=''>"
        "<div class='mcard cht' onclick=\"document.getElementById('form-chat').requestSubmit()\">"
        "<div class='ico'>&#128172;</div>"
        "<h2>CHAT</h2>"
        "<p>You describe a change; WRAF grounds it in literature, proposes it for your approval, "
        "then runs it through the same pipeline — branch, validate, commit, train, ledger update.</p>"
        "<div style='margin-bottom:22px'></div>"
        "<button class='sbtn' type='submit'>Start Chat &rarr;</button>"
        "</div></form>"

        "</div></div></body></html>"
    )


# ------------------ app factory ------------------
def create_app(state: UIState, task_spec=None) -> FastAPI:
    """Build the FastAPI app. ``task_spec`` (a TaskSpec or None) makes the
    assistant panel task-aware: /api/chat grounds answers in the task's domain
    and stamps its ledger records with the task id."""
    app = FastAPI(title="WRAF", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        # Mode not yet chosen: show the selection splash screen.
        if state.mode == "":
            return HTMLResponse(_mode_select_html())
        return HTMLResponse(_page("WRAF Dashboard", _dashboard_html(state)))

    @app.get("/hypothesis/{hypothesis_id}", response_class=HTMLResponse)
    def hypothesis_detail(hypothesis_id: str) -> HTMLResponse:
        return HTMLResponse(_page("Hypothesis", _hypothesis_html(state, hypothesis_id)))

    @app.post("/hypothesis/{hypothesis_id}/approve")
    def approve(hypothesis_id: str) -> RedirectResponse:
        state.decide(hypothesis_id, approved=True)
        return RedirectResponse("/", status_code=303)

    @app.post("/hypothesis/{hypothesis_id}/reject")
    def reject(hypothesis_id: str, note: str = Form("")) -> RedirectResponse:
        state.decide(hypothesis_id, approved=False, note=note)
        return RedirectResponse("/", status_code=303)

    @app.post("/config/{config_id}/approve")
    def approve_config(config_id: str) -> RedirectResponse:
        state.decide_config(config_id, approved=True)
        return RedirectResponse("/", status_code=303)

    @app.post("/config/{config_id}/reject")
    def reject_config(config_id: str, note: str = Form("")) -> RedirectResponse:
        state.decide_config(config_id, approved=False, note=note)
        return RedirectResponse("/", status_code=303)

    @app.get("/api/config-proposals")
    def api_config_proposals() -> JSONResponse:
        """Machine-readable view of pending/decided config proposals."""
        snap = state.snapshot()
        proposals = []
        for cid in snap.get("config_order", []):
            config = snap.get("pending_configs", {}).get(cid)
            if config is None:
                continue
            proposals.append(
                {
                    "config_id": cid,
                    "task_id": config.task_id,
                    "decision": snap.get("config_decisions", {}).get(cid, "pending"),
                    "dataset": config.dataset_path,
                    "description": config.source_description,
                    "fields": [
                        {"field": name, "value": value, "note": config.note_for(name)}
                        for name, value in config.flat_fields()
                    ],
                }
            )
        return JSONResponse({"proposals": proposals})

    @app.get("/mode")
    def mode() -> JSONResponse:
        snap = state.snapshot()
        return JSONResponse({
            "mode": snap["mode"] or "selecting",
            "pending_mode": snap["pending_mode"],
        })

    @app.post("/toggle-mode")
    def toggle_mode() -> RedirectResponse:
        """Flip between autopilot and chat at runtime (no process restart)."""
        current = state.mode
        if current not in ("autopilot", "chat"):
            # Still on selection screen — ignore
            return RedirectResponse("/", status_code=303)
        new_mode = "chat" if current == "autopilot" else "autopilot"
        state.request_mode_switch(new_mode)
        return RedirectResponse("/", status_code=303)

    @app.post("/select-mode")
    def select_mode_route(
        mode_val: str = Form("autopilot", alias="mode"),
        max_cycles: str = Form(""),
    ) -> RedirectResponse:
        mc: int | None = None
        try:
            v = int(max_cycles)
            if v > 0:
                mc = v
        except (ValueError, TypeError):
            pass
        state.select_mode(mode_val, max_cycles=mc)
        return RedirectResponse("/", status_code=303)

    @app.post("/chat")
    def chat(prompt: str = Form("")) -> JSONResponse:
        # Chat input is only meaningful in chat mode; ignore otherwise so the
        # autopilot loop is never disturbed by a stray request.
        if state.mode != "chat":
            return JSONResponse({"ok": False, "reason": "not in chat mode"}, status_code=409)
        ok = state.submit_chat(prompt)
        return JSONResponse({"ok": ok})

    @app.post("/api/chat")
    def api_chat(payload: dict = Body(default={})) -> JSONResponse:
        """Chat-orchestrator fast path (RAG + tool-router).

        Independent of the approval-queue ``/chat`` flow: routes a message to a
        direct answer, a research call, or an immediate coding-agent execution.
        """
        message = str((payload or {}).get("message", ""))
        history = (payload or {}).get("history") or []
        if not isinstance(history, list):
            history = []
        try:
            from .orchestrator_agent import orchestrate_chat as orchestrator_chat

            result = orchestrator_chat(message, history, task_spec=task_spec)
        except Exception as exc:  # noqa: BLE001 - never 500 the UI
            print(f"[ui] /api/chat failed: {exc}")
            return JSONResponse(
                {"response": f"Assistant error: {exc}", "tool_used": None, "tool_result": None},
                status_code=200,
            )
        return JSONResponse(result)

    @app.get("/report", response_class=HTMLResponse)
    def report() -> HTMLResponse:
        if state.report_path and Path(state.report_path).exists():
            md = Path(state.report_path).read_text(encoding="utf-8")
            return HTMLResponse(_page("WRAF Report", markdown_to_html(md)))
        return HTMLResponse(_page("WRAF Report", "<h1>Report not generated yet</h1>"))

    @app.get("/logs", response_class=HTMLResponse)
    def logs_page() -> HTMLResponse:
        return HTMLResponse(_page("WRAF Live Logs", _logs_html()))

    @app.get("/logs/stream")
    async def logs_stream() -> StreamingResponse:
        async def event_gen():
            sub = BUS.subscribe()
            try:
                for ev in BUS.recent(800):
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                idle = 0
                while True:
                    drained = False
                    while True:
                        try:
                            ev = sub.get_nowait()
                        except queue.Empty:
                            break
                        drained = True
                        idle = 0
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    if not drained:
                        idle += 1
                        if idle >= 300:  # ~15s keepalive
                            idle = 0
                            yield ": keepalive\n\n"
                        await asyncio.sleep(0.05)
            finally:
                BUS.unsubscribe(sub)

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/status")
    def api_status() -> JSONResponse:
        snap = state.snapshot()
        return JSONResponse(
            {
                "status": snap["status"],
                "cycle": snap["cycle"],
                "elapsed_seconds": snap["elapsed_seconds"],
                "baseline": snap["baseline"],
                "pipeline": snap["pipeline"],
                "metric_series": snap["metric_series"],
                "pending": [h for h in snap["order"] if snap["decisions"].get(h) == "pending"],
                "best_run": snap["best_run"],
                "experiments": len(snap["history_rows"]),
                "perplexity_calls": snap["perplexity_calls"],
                "perplexity_spend_usd": snap["perplexity_spend_usd"],
                "pipeline_errors": snap["pipeline_errors"],
                "mode": snap["mode"],
                "chat_log": snap["chat_log"],
            }
        )

    return app


def serve_in_thread(state: UIState, host: str, port: int, task_spec=None):
    """Start the UI server in a daemon thread; returns (thread, server).

    Waits briefly for the server to confirm startup so that bind failures
    surface immediately instead of dying silently inside the daemon thread.
    """
    import time

    import uvicorn

    app = create_app(state, task_spec=task_spec)
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)

    def _run() -> None:
        try:
            server.run()
        except Exception as exc:  # surface bind/startup errors
            print(f"[ui] server crashed: {exc}")

    thread = threading.Thread(target=_run, daemon=True, name="wraf-ui")
    thread.start()

    for _ in range(100):  # up to ~5s for the socket to bind
        if getattr(server, "started", False) or not thread.is_alive():
            break
        time.sleep(0.05)

    shown = "localhost" if host in ("0.0.0.0", "127.0.0.1", "") else host
    if getattr(server, "started", False):
        print(f"[ui] serving on http://{shown}:{port}")
    else:
        print(f"[ui] WARNING: UI server did not confirm startup on {host}:{port}")
    return thread, server
