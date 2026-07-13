"""Parse WavesFM's training stdout for the primary classification metric.

WavesFM (main_finetune.py + engine.py) reports classification quality as
``pca`` — mean per-class top-1 accuracy. The correct RML2022 LoRA baseline is
0.565 (56.5%). The authoritative final line printed at the end of training is::

    [done] training time 0:05:23 | best pca=0.5650

Per-epoch validation lines look like::

    [val] loss=0.31 acc1=0.6012 acc3=0.9840 pca=0.5650

This module extracts the final accuracy robustly, preferring the ``best``
summary line, then the last per-epoch ``pca``/``acc1`` value, then a set of
generic fallback patterns for other repos. Values are returned as floats on
the same scale the trainer prints (no conversion applied).
"""
from __future__ import annotations

import re

# WavesFM's authoritative summary: "[done] ... | best pca=0.5650"
_BEST_SUMMARY = re.compile(r"\bbest\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(-?\d+(?:\.\d+)?)")

# Generic "key=value" capture (used for the full metrics dict; last write wins,
# so the final-epoch / summary value is what survives).
_KEY_VALUE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")

# Fallback stdout patterns from other classification trainers, tried in order.
_FALLBACK_PATTERNS = (
    re.compile(r"\*\s*Acc@1\s+(-?\d+(?:\.\d+)?)"),
    re.compile(r"Test\s+accuracy\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE),
    re.compile(r"Best\s+accuracy\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE),
    re.compile(r"\bAccuracy\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE),
)

# Preference order of WavesFM metric keys when resolving the primary value.
_PREFERRED_KEYS = ("pca", "acc1")


def _combined(stdout: str | None, stderr: str | None) -> str:
    return (stdout or "") + "\n" + (stderr or "")


def parse_result(
    stdout: str | None,
    stderr: str | None = "",
    *,
    stdout_key: str | None = None,
    preferred_keys: tuple[str, ...] = _PREFERRED_KEYS,
) -> float | None:
    """Return the final primary-metric value from training output.

    ``stdout_key`` is the task-defined metric key (TaskSpec.metric.stdout_key);
    when given it replaces the generic preferred-key scan entirely.

    Resolution order:
      1. The ``best <key>=<value>`` summary line (preferring ``stdout_key``).
      2. The LAST per-epoch ``<stdout_key>=<value>`` (final epoch, not warmup).
      3. Generic fallback patterns (last occurrence wins).
    Returns ``None`` if nothing parseable is found.
    """
    if stdout_key:
        preferred_keys = (stdout_key.lower(),)
    text = _combined(stdout, stderr)

    # 1. Authoritative summary line(s) — take the last, preferring known keys.
    summaries = _BEST_SUMMARY.findall(text)
    if summaries:
        for key, value in reversed(summaries):
            if key.lower() in preferred_keys:
                return _to_float(value)
        return _to_float(summaries[-1][1])

    # 2. Last per-epoch value for the first preferred key that appears.
    pairs = _KEY_VALUE.findall(text)
    if pairs:
        by_key: dict[str, str] = {}
        for key, value in pairs:  # last write wins -> final epoch value
            by_key[key.lower()] = value
        for key in preferred_keys:
            if key in by_key:
                return _to_float(by_key[key])

    # 3. Generic fallback patterns (e.g. timm-style "* Acc@1 56.50").
    for pattern in _FALLBACK_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            return _to_float(matches[-1])

    return None


def collect_metrics(stdout: str | None, stderr: str | None = "") -> dict[str, float]:
    """Collect every ``key=value`` numeric pair from the output (final-epoch).

    Last write wins, so for repeated keys (``loss``, ``pca`` per epoch) the
    surviving value is the final / summary one. Used to populate the run's
    metrics dict for the scientific report.
    """
    metrics: dict[str, float] = {}
    for key, value in _KEY_VALUE.findall(_combined(stdout, stderr)):
        number = _to_float(value)
        if number is not None:
            metrics[key.lower()] = number
    return metrics


def _to_float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
