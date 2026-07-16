#!/usr/bin/env python3
"""Post-hoc analysis of the random-search control group. Run MANUALLY after
the overnight sweep:

    python3 benchmarking/summarize.py --task rml
    python3 benchmarking/summarize.py --task rfs
    python3 benchmarking/summarize.py --all

Reads results/<task>/runs.jsonl, prints an aligned table + statistics,
writes results/<task>/summary.md and results/<task>/metric_vs_run.png.
Needs only stdlib + PyYAML (via wraf/task_loader.py); the PNG additionally
needs matplotlib. The host has no matplotlib (PEP 668 blocks pip), so the
plot step transparently re-runs itself inside the wraf:latest image
(matplotlib 3.10.9 verified there) via `--plot-only`; if docker is also
unavailable it is skipped with a clear message.

Key output: cumulative GPU-hours (in chronological run order, counting ALL
runs — failed and timed-out runs cost GPU time too, and blind search pays
for its failures) until the best-so-far metric first reaches 25/50/75/90/100%
of the way from baseline_lp to baseline_lora. This is the "cost to reach X%
of expert performance via blind search" number the WRAF comparison uses.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BENCH_DIR.parent
RESULTS_DIR = BENCH_DIR / "results"
THRESHOLD_FRACTIONS = (0.25, 0.50, 0.75, 0.90, 1.00)

# The trainer (trainer_snapshot/engine.py) reports pca/acc1 in PERCENT (0-100):
# it computes `per_class_correct / per_class_total * 100.0` and its final line
# is e.g. "[done] ... | best pca=56.5000". runs.jsonl stores the trainer-native
# percent value (same as WRAF's own ledger does), so baselines must be on that
# scale before any comparison, threshold, or plot line. Discovered during the
# 2026-07-15 validation pass (RUN_PLAN §9). As of 2026-07-16 wraf/task_loader.py
# normalizes baselines to percent at load time itself, so conversion here is
# DEFENSIVE (fraction-scale values from an older loader still get x100; values
# already in percent pass through) rather than unconditional x100 — which would
# double-convert against the fixed loader.
def _to_percent(value: float) -> float:
    return value * 100.0 if 0.0 < value <= 1.0 else value


def baselines_on_metric_scale(spec) -> tuple[float, float, float]:
    """(baseline_lp, baseline_ft, baseline_lora) on the trainer's percent scale."""
    m = spec.metric
    return (_to_percent(m.baseline_lp),
            _to_percent(m.baseline_ft),
            _to_percent(m.baseline_lora))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


task_loader = _load_module("wraf_task_loader", PROJECT_ROOT / "wraf" / "task_loader.py")


def read_runs(path: Path) -> list[dict]:
    records = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"  WARNING: skipping corrupt jsonl line {lineno} in {path}")
    records.sort(key=lambda r: r.get("run_index", 0))
    return records


def config_summary(record: dict) -> str:
    cfg = record.get("effective_config") or record.get("sampled_config") or {}
    parts = []
    for key, short in (("lora-rank", "r"), ("lora-alpha", "a"), ("lr", "lr"),
                       ("batch-size", "bs"), ("epochs", "ep"),
                       ("warmup-epochs", "wu"), ("smoothing", "sm"),
                       ("weight-decay", "wd")):
        if key in cfg:
            parts.append(f"{short}={cfg[key]}")
    return " ".join(parts)


def threshold_table(spec, records: list[dict]) -> list[dict]:
    """GPU-hours (cumulative, run order, ALL runs) to first reach each fraction
    of the baseline_lp -> baseline_lora gap. Baselines are converted to the
    trainer's percent scale to match primary_value."""
    lp, _, lora = baselines_on_metric_scale(spec)
    higher = spec.metric.higher_is_better
    rows = []
    for frac in THRESHOLD_FRACTIONS:
        target = lp + frac * (lora - lp)
        cum_h = 0.0
        hit = None
        for r in records:
            cum_h += (r.get("duration_seconds") or 0.0) / 3600
            v = r.get("primary_value")
            if v is None:
                continue
            reached = v >= target if higher else v <= target
            if reached:
                hit = {"run_index": r["run_index"], "gpu_hours": cum_h, "value": v}
                break
        rows.append({"fraction": frac, "target": target, "hit": hit})
    return rows


def docker_plot_fallback(task: str, out_png: Path) -> bool:
    """Render the plot inside wraf:latest (the only matplotlib on this machine).

    Mounts the project root read-only and results/ read-write, then re-invokes
    this same script with --plot-only. --plot-only never falls back again, so
    recursion is impossible.
    """
    if shutil.which("docker") is None:
        print(f"  matplotlib not on host and docker not found — skipping {out_png.name}.")
        return False
    cmd = [
        "docker", "run", "--rm", "--network", "none",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "-e", "HOME=/tmp", "-e", "MPLCONFIGDIR=/tmp",
        "-v", f"{PROJECT_ROOT}:/w:ro",
        "-v", f"{RESULTS_DIR}:/w/benchmarking/results",
        "-w", "/w",
        "--entrypoint", "python", "wraf:latest",
        "benchmarking/summarize.py", "--task", task, "--plot-only",
    ]
    print("  host has no matplotlib — rendering the plot inside wraf:latest ...")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"  docker plot fallback failed to run: {exc}")
        return False
    if proc.returncode == 0 and out_png.exists():
        print(f"  wrote {out_png} (rendered via wraf:latest)")
        return True
    print(f"  docker plot fallback failed (exit {proc.returncode}):\n"
          f"    {(proc.stderr or proc.stdout).strip()[-400:]}")
    return False


def make_plot(spec, records: list[dict], out_png: Path, *,
              allow_docker_fallback: bool = True) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        if allow_docker_fallback:
            return docker_plot_fallback(spec.task_id, out_png)
        print(f"  matplotlib not installed — skipping {out_png.name}. "
              "Install with: pip3 install --user matplotlib ; then re-run this script.")
        return False

    metric = spec.metric.stdout_key
    higher = spec.metric.higher_is_better
    ok = [(r["run_index"], r["primary_value"]) for r in records
          if r.get("primary_value") is not None]
    bad = [(r["run_index"],) for r in records if r.get("primary_value") is None]

    # Best-so-far step trace across the chronological run order.
    best_x, best_y, best = [], [], None
    for r in records:
        v = r.get("primary_value")
        if v is not None and (best is None or (v > best if higher else v < best)):
            best = v
        if best is not None:
            best_x.append(r["run_index"])
            best_y.append(best)

    # Colors: dataviz reference palette (light), slots 1-2; gray for reference
    # lines; status red + distinct marker for failures (never color-alone).
    c_runs, c_best = "#2a78d6", "#1baf7a"
    c_text, c_muted, c_fail = "#0b0b0b", "#52514e", "#e34948"

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")

    if ok:
        ax.scatter([x for x, _ in ok], [y for _, y in ok], s=42, zorder=3,
                   color=c_runs, label=f"per-run {metric}")
    if best_x:
        ax.step(best_x, best_y, where="post", linewidth=2, zorder=2,
                color=c_best, label="best so far")
    if bad:
        y_floor = min([y for _, y in ok], default=_to_percent(spec.metric.baseline_lp))
        ax.scatter([x for (x,) in bad], [y_floor] * len(bad), marker="x", s=60,
                   zorder=3, color=c_fail, label="failed / timeout (no metric)")

    lp_pct, _, lora_pct = baselines_on_metric_scale(spec)
    for value, name in ((lora_pct, "LoRA baseline"),
                        (lp_pct, "linear-probe baseline")):
        ax.axhline(value, linestyle="--", linewidth=1.2, color=c_muted, zorder=1)
        ax.annotate(f"{name} = {value}", xy=(1.0, value), xycoords=("axes fraction", "data"),
                    xytext=(-4, 4), textcoords="offset points", ha="right",
                    fontsize=8.5, color=c_muted)

    ax.set_xlabel("run index (chronological)", color=c_text)
    ax.set_ylabel(f"{metric} ({spec.metric.name})", color=c_text)
    ax.set_title(f"Random search — {spec.display_name}", color=c_text, fontsize=12)
    ax.tick_params(colors=c_muted)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(c_muted)
    ax.grid(axis="y", linewidth=0.5, alpha=0.35, color=c_muted)
    ax.set_axisbelow(True)
    if records:
        ax.set_xticks([r["run_index"] for r in records])
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print(f"  wrote {out_png}")
    return True


def summarize_task(task: str) -> int:
    spec = task_loader.load_task(task)
    task_dir = RESULTS_DIR / task
    runs_path = task_dir / "runs.jsonl"
    if not runs_path.exists():
        print(f"[{task}] no runs.jsonl at {runs_path} — nothing to summarize.")
        return 1
    records = read_runs(runs_path)
    if not records:
        print(f"[{task}] runs.jsonl is empty — nothing to summarize.")
        return 1

    metric = spec.metric.stdout_key
    higher = spec.metric.higher_is_better

    # ---------------- terminal table ----------------
    print(f"\n=== {task} — {spec.display_name} ===")
    print(f"{'run':>4} | {'config':<58} | {'status':<7} | {metric:>7} | "
          f"{'dur (s)':>8} | {'gpu-hrs':>7}")
    print("-" * 108)
    cum_h = 0.0
    for r in records:
        cum_h += (r.get("duration_seconds") or 0.0) / 3600
        v = r.get("primary_value")
        print(f"{r['run_index']:>4} | {config_summary(r):<58} | {r['status']:<7} | "
              f"{('%.4f' % v) if v is not None else '—':>7} | "
              f"{r.get('duration_seconds', 0):>8.1f} | {cum_h:>7.2f}")

    successes = [r for r in records if r.get("primary_value") is not None]
    values = [r["primary_value"] for r in successes]
    total_h = sum((r.get("duration_seconds") or 0.0) for r in records) / 3600
    counts = {s: sum(1 for r in records if r.get("status") == s)
              for s in ("success", "failed", "timeout")}

    best_rec = None
    if successes:
        best_rec = (max if higher else min)(successes, key=lambda r: r["primary_value"])

    print(f"\nruns: {len(records)} recorded — {counts['success']} success / "
          f"{counts['failed']} failed / {counts['timeout']} timeout")
    if best_rec is not None:
        print(f"best {metric}: {best_rec['primary_value']:.4f} (run {best_rec['run_index']:03d}, "
              f"config: {config_summary(best_rec)})")
        print(f"mean/std over successes: {statistics.mean(values):.4f} / "
              f"{(statistics.stdev(values) if len(values) > 1 else 0.0):.4f}")
    else:
        print(f"best {metric}: NONE — no successful runs")
    print(f"total GPU-hours: {total_h:.2f}")
    lp_pct, ft_pct, lora_pct = baselines_on_metric_scale(spec)
    print(f"baselines (trainer % scale): "
          f"lp={lp_pct:.1f}  ft={ft_pct:.1f}  lora={lora_pct:.1f}")

    # ---------------- thresholds ----------------
    thresholds = threshold_table(spec, records)
    print(f"\nGPU-hours to reach X% of the lp→lora gap "
          f"(cumulative, run order, failures included in cost):")
    for row in thresholds:
        pct = int(row["fraction"] * 100)
        if row["hit"]:
            h = row["hit"]
            print(f"  {pct:>3}% (target {row['target']:.4f}): {h['gpu_hours']:6.2f} GPU-h "
                  f"(first hit at run {h['run_index']:03d}, {metric}={h['value']:.4f})")
        else:
            print(f"  {pct:>3}% (target {row['target']:.4f}): not reached "
                  f"in {total_h:.2f} GPU-h")

    # ---------------- summary.md ----------------
    lines = [
        f"# Random-search control group — {spec.display_name}",
        "",
        f"Task `{task}`; metric `{metric}` ({spec.metric.name}), "
        f"{'higher' if higher else 'lower'} is better, reported on the "
        f"trainer's native percent scale (0-100). "
        f"Baselines (YAML fractions converted x100 to that scale): "
        f"linear-probe {lp_pct:.1f}, full fine-tune {ft_pct:.1f}, "
        f"LoRA {lora_pct:.1f}.",
        "",
        "## Runs",
        "",
        f"| run | config | status | {metric} | duration (s) | cum GPU-h |",
        "|---|---|---|---|---|---|",
    ]
    cum_h = 0.0
    for r in records:
        cum_h += (r.get("duration_seconds") or 0.0) / 3600
        v = r.get("primary_value")
        lines.append(
            f"| {r['run_index']:03d} | `{config_summary(r)}` | {r['status']} | "
            f"{('%.4f' % v) if v is not None else '—'} | "
            f"{r.get('duration_seconds', 0):.1f} | {cum_h:.2f} |")
    lines += ["", "## Cost to reach X% of the lp→lora gap", "",
              "Cumulative GPU-hours in chronological run order; failed and "
              "timed-out runs are included in the cost (blind search pays for "
              "its failures).", "",
              "| threshold | target value | first reached | GPU-hours |",
              "|---|---|---|---|"]
    for row in thresholds:
        pct = int(row["fraction"] * 100)
        if row["hit"]:
            h = row["hit"]
            lines.append(f"| {pct}% | {row['target']:.4f} | run {h['run_index']:03d} "
                         f"({metric}={h['value']:.4f}) | {h['gpu_hours']:.2f} |")
        else:
            lines.append(f"| {pct}% | {row['target']:.4f} | not reached | — |")

    # Deterministic templated narrative (no LLM).
    narrative = [f"Random search executed {len(records)} of 20 planned runs: "
                 f"{counts['success']} succeeded, {counts['failed']} failed, "
                 f"{counts['timeout']} timed out, for a total of {total_h:.2f} GPU-hours."]
    if best_rec is not None:
        # NOT spec.beats_baseline(): that compares the percent-scale trainer
        # value against the fraction-scale YAML baseline (a latent WRAF bug).
        best_v = best_rec["primary_value"]
        beats = best_v > lora_pct if higher else best_v < lora_pct
        narrative.append(
            f"The best configuration (run {best_rec['run_index']:03d}: "
            f"{config_summary(best_rec)}) reached {metric}="
            f"{best_v:.4f}, {'beating' if beats else 'not beating'} the LoRA "
            f"baseline of {lora_pct:.1f}.")
        full = next((r for r in thresholds if r["fraction"] == 1.0), None)
        if full and full["hit"]:
            narrative.append(
                f"Blind search needed {full['hit']['gpu_hours']:.2f} GPU-hours to "
                f"match 100% of the lp→lora gap.")
        elif full:
            narrative.append(
                f"Blind search never matched the LoRA baseline within "
                f"{total_h:.2f} GPU-hours.")
    else:
        narrative.append("No run produced a parseable metric; the control group "
                         "yields no best value, only cost.")
    lines += ["", "## Narrative", "", " ".join(narrative), ""]
    summary_path = task_dir / "summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  wrote {summary_path}")

    make_plot(spec, records, task_dir / "metric_vs_run.png")
    return 0


def plot_only(task: str) -> int:
    """Just render the PNG for one task (used by the docker fallback)."""
    spec = task_loader.load_task(task)
    runs_path = RESULTS_DIR / task / "runs.jsonl"
    if not runs_path.exists():
        print(f"[{task}] no runs.jsonl at {runs_path} — nothing to plot.")
        return 1
    records = read_runs(runs_path)
    if not records:
        print(f"[{task}] runs.jsonl is empty — nothing to plot.")
        return 1
    ok = make_plot(spec, records, RESULTS_DIR / task / "metric_vs_run.png",
                   allow_docker_fallback=False)
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--task", choices=["rml", "rfs"])
    group.add_argument("--all", action="store_true")
    parser.add_argument("--plot-only", action="store_true",
                        help="internal: render metric_vs_run.png only (docker fallback)")
    args = parser.parse_args()
    tasks = ["rml", "rfs"] if args.all else [args.task]
    rc = 0
    for task in tasks:
        rc = max(rc, plot_only(task) if args.plot_only else summarize_task(task))
    return rc


if __name__ == "__main__":
    sys.exit(main())
