from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any


def atomic_write_text(path: str | Path, text: str, *, encoding: str = "utf-8") -> None:
    """Write text atomically: tmp.<pid> -> fsync -> os.replace(final).

    Never opens the final path with mode 'w'; the truncating write happens on a
    temporary sibling that is atomically renamed into place once durable.
    """
    final = Path(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(f"{final.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding=encoding) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final)


def atomic_write_json(path: str | Path, payload: Any, *, indent: int = 2) -> None:
    """Atomically serialize ``payload`` to JSON at ``path``."""
    atomic_write_text(path, json.dumps(payload, indent=indent, ensure_ascii=False) + "\n")


def append_jsonl(path: str | Path, payload: Any) -> None:
    """Crash-safe append of one JSON record to a JSONL file.

    Uses append mode (never truncates) and fsyncs so a crash cannot corrupt
    previously written lines. A single short line append is atomic on POSIX.
    """
    final = Path(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False)
    with final.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: str | Path) -> list[dict]:
    """Read a JSONL file into a list of dicts, skipping blank/corrupt lines."""
    final = Path(path)
    if not final.exists():
        return []
    records: list[dict] = []
    for line in final.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def estimate_tokens(text: str) -> int:
    """Rough token-count estimate used for context-budget awareness."""
    return len(text) // 4


def env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on", "y", "t"}


def env_optional(name: str) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else None


def slugify(text: str, *, max_len: int = 48) -> str:
    """Lowercase ASCII slug safe for git branch names (alphanumeric + dashes)."""
    norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    norm = norm.lower()
    norm = re.sub(r"[^a-z0-9]+", "-", norm).strip("-")
    if len(norm) > max_len:
        norm = norm[:max_len].rstrip("-")
    return norm or "hypothesis"


def extract_json_block(text: str) -> Any | None:
    """Best-effort extraction of the first balanced JSON object/array from text.

    LLMs frequently wrap JSON in prose or markdown fences; this recovers it.
    Returns the parsed object, or None if nothing parseable is found.
    """
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidates = []
    if fenced:
        candidates.append(fenced.group(1).strip())
    candidates.append(text.strip())

    for candidate in candidates:
        parsed = _try_load(candidate)
        if parsed is not None:
            return parsed
        for opener, closer in (("{", "}"), ("[", "]")):
            block = _balanced_slice(candidate, opener, closer)
            if block is not None:
                parsed = _try_load(block)
                if parsed is not None:
                    return parsed
    return None


def _try_load(text: str) -> Any | None:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


def _balanced_slice(text: str, opener: str, closer: str) -> str | None:
    start = text.find(opener)
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        char = text[idx]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None
