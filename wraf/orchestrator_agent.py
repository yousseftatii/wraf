"""orchestrator_agent.py — unified reasoning brain for chat and autopilot modes.

Single entry point for all LLM reasoning in WRAF. Tool schemas and the tool-call
parser are defined exactly once here and shared by both public entry functions:

  orchestrate_chat(message, history)      → chat response dict
  orchestrate_autopilot_step(ledger, …)  → one Hypothesis

Both functions use the same LLM client (WRAF_CHAT_MODEL), the same RAG retrieval
(repo_code + literature ChromaDB collections), and the same tool-dispatch logic.
"""

from __future__ import annotations

import re

from .coding_agent import call_coding_agent
from .llm_backend import LLMBackendError, build_backend
from .repo_indexer import (
    LITERATURE_COLLECTION,
    query_collection,
    query_repo_code,
)
from .utils import env_optional
from .web_search import call_researcher

# ── Tool schemas — defined once, shared by both entry functions ──────────────
TOOL_SCHEMAS = {
    "research": "Search scientific literature for evidence on a question.",
    "execute":  "Apply a code change on an isolated branch (chat fast lane; no approval gate).",
}

# Flexible regex: CALL anywhere in the text (mid-line prose, after fence removal).
_TOOL_RE = re.compile(r"\bCALL\s+(research|execute)\s+(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_FILE_HINT_RE = re.compile(r"\bfile=(\S+)\s*$")
# Detect rogue CALL text so we can retry before surfacing to the user.
_RAW_CALL_RE = re.compile(r"\bCALL\s+(research|execute)\b", re.IGNORECASE)

_CTX_CHUNK_CHARS = 1200
_MAX_TOOL_CALLS = 5

# ── System prompt — mandates tool use when context is insufficient ────────────
_SYS = (
    "You are a research repository assistant. Ground every answer in CONTEXT (repo code + literature).\n"
    "MANDATORY RULE: If the CONTEXT is empty, weak, or the question concerns specific files,\n"
    "classes, current code, or scientific claims you cannot verify from the retrieved context,\n"
    "you MUST call a tool. A direct answer without a tool call when context is insufficient\n"
    "is a wrong answer — not a partial answer, a wrong one.\n"
    "Tool call syntax — output ONE bare CALL line, nothing else on that line:\n"
    "  CALL research <question>\n"
    "  CALL execute <change request> [file=<path>]\n"
    "Do NOT wrap CALL lines in backticks, markdown, or prose.\n"
    "After tool results appear in CONTEXT, synthesize a direct answer.\n"
    "Never restate the question. Cite file/class names from context."
)


# ── Shared helpers ────────────────────────────────────────────────────────────

def _strip_fences(text: str) -> str:
    """Remove code fences and per-line backtick wrapping around CALL lines."""
    text = re.sub(r"```[a-zA-Z]*\n?", "", text or "").strip()
    cleaned: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        # Strip backtick wrapping only on lines that contain CALL.
        if re.match(r"`+CALL\s", stripped, re.IGNORECASE):
            stripped = stripped.strip("`").strip()
        cleaned.append(stripped)
    return "\n".join(cleaned)


def _parse_tool_call(raw: str) -> tuple[str | None, str]:
    """Parse tool call. Returns (tool_name, args) or (None, '')."""
    match = _TOOL_RE.search(raw or "")
    if not match:
        return None, ""
    return match.group(1).lower(), match.group(2).strip()


def _format_context(repo_hits: list[dict], lit_hits: list[dict]) -> str:
    parts: list[str] = []
    if repo_hits:
        parts.append("REPO CODE:")
        for h in repo_hits:
            meta = h.get("metadata", {})
            ref = meta.get("path", "?")
            parts.append(f"- {ref}\n{(h.get('text') or '')[:_CTX_CHUNK_CHARS]}")
    if lit_hits:
        parts.append("LITERATURE:")
        for h in lit_hits:
            parts.append(f"- {(h.get('text') or '')[:_CTX_CHUNK_CHARS]}")
    return "\n".join(parts) if parts else "No retrieved context."


def _build_user(
    message: str,
    context: str,
    history: list[dict],
    tool_log: list[dict] | None = None,
    force_answer: bool = False,
) -> str:
    convo = _format_history(history)
    convo_block = f"CONVERSATION SO FAR:\n{convo}\n\n" if convo else ""
    tools_block = ""
    if tool_log:
        lines = ["TOOL RESULTS (accumulated):"]
        for entry in tool_log:
            lines.append(f"[{entry['tool']}({entry['args'][:60]})] → {entry['result'][:400]}")
        tools_block = "\n".join(lines) + "\n\n"
    force_block = (
        "INSTRUCTION: You have gathered enough context. Provide your final synthesized answer. "
        "Do NOT call any more tools.\n\n"
        if force_answer else ""
    )
    return f"CONTEXT:\n{context}\n\n{tools_block}{convo_block}{force_block}USER:\n{message}"


def _format_history(history: list[dict], max_turns: int = 6) -> str:
    lines: list[str] = []
    for turn in history[-max_turns:]:
        role = str(turn.get("role", "user"))
        content = str(turn.get("content", turn.get("text", ""))).strip()
        if content:
            lines.append(f"{role}: {content[:400]}")
    return "\n".join(lines)


def _repo_context_hint(repo_hits: list[dict]) -> str:
    names = [str(h.get("metadata", {}).get("path", "")) for h in repo_hits]
    return ", ".join(n for n in names if n)[:160]


def _is_direct_execute_request(message: str, history: list[dict] | None) -> bool:
    """True only for messages that are unambiguous code-change requests.

    Gate for skipping the upfront RAG gather (a soft optimization — when in
    doubt, False and the gather runs exactly as before). Requires all of:
    - an explicit trailing ``file=<path>`` hint (the execute-args convention),
    - enough words to be a complete change spec, not a fragment,
    - no research tool call earlier in this session (research implies an
      investigate-then-act flow where retrieved context still grounds the
      next dispatch decision). History entries carry a ``tool`` field when
      the orchestrator recorded one; absent fields count as no research.
    """
    if not message or _FILE_HINT_RE.search(message.strip()) is None:
        return False
    if len(message.split()) < 6:
        return False
    for turn in history or []:
        if str(turn.get("tool") or "") == "research":
            return False
    return True


def _split_execute_args(args: str) -> tuple[str, str | None]:
    hint_match = _FILE_HINT_RE.search(args)
    if hint_match:
        spec = args[: hint_match.start()].strip()
        return spec or args.strip(), hint_match.group(1)
    return args.strip(), None


def _describe_code_result(result: dict) -> str:
    status = result.get("status", "failed")
    branch = result.get("branch", "")
    summary = result.get("diff_summary", "")
    if status == "success":
        return f"[executed change → {branch}] {summary}"
    return f"[executed change → {branch or 'n/a'}] Failed: {summary}"


# ── Entry functions ───────────────────────────────────────────────────────────

def orchestrate_chat(message: str, history: list[dict] | None = None, task_spec=None) -> dict:
    """Chat mode entry point. Tool-calling loop with up to 5 tool calls per turn.

    Raw CALL text never reaches the caller — parse failures retry once with a
    stricter prompt. Returns {"response", "tool_used", "tool_result"}.
    """
    text = (message or "").strip()
    if not text:
        return {"response": "Say something to get started.", "tool_used": None, "tool_result": None}

    if _is_direct_execute_request(text, history):
        # Soft cost optimization: an unambiguous, self-contained change request
        # gains nothing from the upfront RAG gather — the execute path feeds
        # only the change spec + file hint to the coding agent. The system
        # prompt's empty-context rule then forces a tool call, so correctness
        # of dispatch is preserved.
        print("[chat] skipping upfront RAG gather: direct execute request with file hint")
        repo_hits, lit_hits = [], []
        accumulated_context = "No retrieved context (direct execute request)."
    else:
        repo_hits = query_repo_code(text, k=5)
        lit_hits = query_collection(LITERATURE_COLLECTION, text, k=5)
        accumulated_context = _format_context(repo_hits, lit_hits)
    if task_spec is not None and task_spec.search_context.strip():
        accumulated_context = (
            f"TASK DOMAIN:\n{task_spec.search_context.strip()}\n\n" + accumulated_context
        )

    try:
        # None falls through to llm_backend's single default (WRAF_OLLAMA_MODEL).
        backend = build_backend(env_optional("WRAF_CHAT_MODEL"))
    except LLMBackendError as exc:
        return {"response": f"Reasoning backend unavailable: {exc}", "tool_used": None, "tool_result": None}

    tool_log: list[dict] = []
    last_tool: str | None = None
    last_tool_result: dict | None = None

    for _turn in range(_MAX_TOOL_CALLS):
        force = _turn == _MAX_TOOL_CALLS - 1
        user_prompt = _build_user(text, accumulated_context, history or [], tool_log, force_answer=force)

        try:
            raw = backend.generate(_SYS, user_prompt)
        except LLMBackendError as exc:
            return {"response": f"Reasoning backend unavailable: {exc}", "tool_used": last_tool, "tool_result": last_tool_result}

        clean = _strip_fences(raw)
        tool, args = _parse_tool_call(clean)

        # If no structured CALL found but raw CALL text present → retry once.
        if tool is None and _RAW_CALL_RE.search(clean) and not force:
            strict_sys = _SYS + (
                "\n\nCRITICAL: Your previous response had malformed CALL syntax. "
                "Output EXACTLY one bare CALL line with no surrounding text, OR a plain answer."
            )
            try:
                clean2 = _strip_fences(backend.generate(strict_sys, user_prompt))
                tool2, args2 = _parse_tool_call(clean2)
                if tool2:
                    clean, tool, args = clean2, tool2, args2
                else:
                    clean = clean2
            except LLMBackendError:
                pass

        if tool is None:
            # Direct answer — scrub any lingering CALL fragments before returning.
            answer = re.sub(_RAW_CALL_RE, "", clean).strip() or clean.strip()
            return {"response": answer, "tool_used": last_tool, "tool_result": last_tool_result}

        # Dispatch tool and inject result into accumulated context for next turn.
        if tool == "research":
            findings = call_researcher(
                args,
                repo_context=_repo_context_hint(repo_hits),
                domain_hint=task_spec.domain_hint() if task_spec is not None else "",
            )
            snippet = findings[:600]
            tool_log.append({"tool": "research", "args": args, "result": snippet})
            accumulated_context += f"\n\nRESEARCH RESULT ({args[:80]}):\n{findings[:2000]}"
            last_tool = "research"
            last_tool_result = {"findings": findings}
        else:  # execute
            change_spec, file_hint = _split_execute_args(args)
            result = call_coding_agent(
                change_spec,
                target_file_hint=file_hint,
                task_id=task_spec.task_id if task_spec is not None else "",
            )
            desc = _describe_code_result(result)
            tool_log.append({"tool": "execute", "args": args, "result": desc})
            accumulated_context += f"\n\nEXECUTION RESULT:\n{desc}"
            last_tool = "execute"
            last_tool_result = result

    # Forced final answer after hitting _MAX_TOOL_CALLS without a direct response.
    try:
        final_prompt = _build_user(text, accumulated_context, history or [], tool_log, force_answer=True)
        final = _strip_fences(backend.generate(_SYS, final_prompt)).strip()
    except LLMBackendError:
        final = "Tool results gathered: " + "; ".join(e["result"][:120] for e in tool_log)

    return {"response": final, "tool_used": last_tool, "tool_result": last_tool_result}


def orchestrate_autopilot_step(
    ledger: list,
    literature: str = "",
    repo_profile=None,
    history_summary: str = "",
    meta_summary: str = "",
    task_spec=None,
    meta_insights: list | None = None,
) -> "Hypothesis":  # type: ignore[name-defined]
    """Autopilot mode entry point: identify one novelty gap, return ONE Hypothesis.

    Uses the same LLM client (WRAF_CHAT_MODEL) as orchestrate_chat. Delegates
    synthesis to HypothesisEngine, which provides proven novelty scoring,
    similarity filtering, and LoRA-specific prompts.
    """
    from .hypothesis_engine import HypothesisEngine
    from .web_search import build_search_tool

    llm = build_backend(env_optional("WRAF_CHAT_MODEL"))
    engine = HypothesisEngine(
        llm=llm,
        search=build_search_tool(
            domain_hint=task_spec.domain_hint() if task_spec is not None else ""
        ),
        task_spec=task_spec,
    )

    combined_meta = "\n".join(filter(None, [literature, meta_summary]))

    results = engine.generate(
        repo_profile=repo_profile,
        experiment_history=ledger,
        n_hypotheses=1,
        history_summary=history_summary,
        meta_summary=combined_meta,
        meta_insights=meta_insights,
    )
    if not results:
        raise RuntimeError("orchestrate_autopilot_step: no hypothesis generated")
    return results[0]
