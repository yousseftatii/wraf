"""Block-probe report — deterministic Markdown + chart from probe results.

Reads ``<input>/block_probe_results.jsonl`` (written by ``block_probe``) and
produces, in the same directory:

* ``block_probe_report.md`` — header (task, model, metric, LP/FT/LoRA
  baselines from the TaskSpec), a per-run table with deltas vs the LoRA and
  LP baselines, a deterministic findings paragraph (no LLM), and a
  Limitations section.
* ``block_probe_chart.png`` — metric vs block index, one line per norm
  setting, dashed horizontal lines for the LP and LoRA baselines.

Usage::

    python -m wraf.experiments.block_probe_report --input wraf_workspace/block_probe/
"""
from __future__ import annotations

import argparse
from pathlib import Path

from wraf.task_loader import TaskSpec, load_task
from wraf.utils import read_jsonl


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render the block-probe report and chart.")
    p.add_argument("--input", required=True,
                   help="Directory containing block_probe_results.jsonl.")
    return p.parse_args()


def _latest_per_pair(rows: list[dict]) -> dict[tuple[int, bool], dict]:
    """Last JSONL line per (block_idx, norm) wins — the file is append-only."""
    latest: dict[tuple[int, bool], dict] = {}
    for row in rows:
        try:
            key = (int(row["block_idx"]), bool(row["norm_before_head"]))
        except (KeyError, TypeError, ValueError):
            continue
        latest[key] = row
    return latest


def _fmt_delta(value: float | None, baseline: float) -> str:
    if value is None:
        return "—"
    return f"{value - baseline:+.4f}"


def _findings(spec: TaskSpec, latest: dict[tuple[int, bool], dict]) -> str:
    """Deterministic findings paragraph: winner, norm effect, intermediate vs final.

    Every ranking and comparison branches on ``metric.higher_is_better`` — for
    a lower-is-better metric (e.g. localization error) the winner is the
    MINIMUM and "beating" a value means coming in UNDER it.
    """
    ok = {k: r for k, r in latest.items() if r.get("status") == "success"
          and isinstance(r.get("metric_value"), (int, float))}
    if not ok:
        return "No successful probe runs were recorded, so no findings can be stated."

    higher = spec.metric.higher_is_better
    pick_best = max if higher else min

    def improves(a: float, b: float) -> bool:
        """True if value ``a`` beats value ``b`` in the metric's direction."""
        return a > b if higher else a < b

    (best_block, best_norm), best_row = pick_best(
        ok.items(), key=lambda kv: kv[1]["metric_value"]
    )
    best_value = float(best_row["metric_value"])
    lora = spec.metric.baseline_lora
    direction_note = "higher is better" if higher else "lower is better"
    sentences = [
        f"The best probe ({direction_note}) was block {best_block} with the "
        f"pre-head LayerNorm {'enabled' if best_norm else 'disabled'}, reaching "
        f"{spec.metric.stdout_key} = {best_value:.4f} "
        f"({best_value - lora:+.4f} vs the LoRA fine-tuning baseline of {lora:.4f})."
    ]

    # Norm effect, averaged over blocks where both settings succeeded.
    paired = [
        (float(ok[(b, True)]["metric_value"]), float(ok[(b, False)]["metric_value"]))
        for b in {blk for blk, _ in ok}
        if (b, True) in ok and (b, False) in ok
    ]
    if paired:
        mean_gain = sum(on - off for on, off in paired) / len(paired)
        if mean_gain == 0:
            effect = "made no difference"
        elif improves(mean_gain, 0.0):
            effect = "helped"
        else:
            effect = "hurt"
        sentences.append(
            f"Averaged over the {len(paired)} block(s) probed with both settings, the "
            f"LayerNorm before the head {effect} by {mean_gain:+.4f} on average."
        )

    # Intermediate vs the deepest probed block.
    deepest = max(blk for blk, _ in ok)
    final_vals = [float(r["metric_value"]) for (blk, _), r in ok.items() if blk == deepest]
    final_best = pick_best(final_vals)
    inter = {k: r for k, r in ok.items() if k[0] < deepest}
    if inter:
        (ib, _inorm), irow = pick_best(inter.items(), key=lambda kv: kv[1]["metric_value"])
        ival = float(irow["metric_value"])
        if improves(ival, final_best):
            sentences.append(
                f"An intermediate block beat the deepest probed block: block {ib} "
                f"({ival:.4f}) vs block {deepest} ({final_best:.4f})."
            )
        else:
            sentences.append(
                f"No intermediate block beat the deepest probed block "
                f"(block {deepest}, {final_best:.4f}); the best intermediate was "
                f"block {ib} at {ival:.4f}."
            )
    return " ".join(sentences)


def _render_markdown(spec: TaskSpec, latest: dict[tuple[int, bool], dict]) -> str:
    m = spec.metric
    scale = f"unit: {m.unit}" if m.unit else "0-100 percent scale"
    lines = [
        f"# Block Probe Report — {spec.display_name}",
        "",
        f"- **Task:** `{spec.task_id}`",
        f"- **Model:** `{spec.model.architecture}` (modality: {spec.modality})",
        f"- **Metric:** {m.name} (`{m.stdout_key}`, "
        f"{'higher' if m.higher_is_better else 'lower'} is better, {scale})",
        f"- **Baselines (from the task YAML):** LP = {m.baseline_lp:.4f}, "
        f"FT = {m.baseline_ft:.4f}, LoRA = {m.baseline_lora:.4f}"
        + ("" if m.higher_is_better else " — probe values must come in UNDER a baseline to beat it"),
        "",
        "## Results",
        "",
        "| Block | Norm | Metric | Δ vs LoRA baseline | Δ vs LP baseline |",
        "|---|---|---|---|---|",
    ]
    for (block, norm) in sorted(latest):
        row = latest[(block, norm)]
        value = row.get("metric_value")
        if row.get("status") == "success" and isinstance(value, (int, float)):
            value_txt = f"{float(value):.4f}"
            d_lora = _fmt_delta(float(value), m.baseline_lora)
            d_lp = _fmt_delta(float(value), m.baseline_lp)
        else:
            value_txt = f"failed ({str(row.get('error', ''))[:60] or 'see results jsonl'})"
            d_lora = d_lp = "—"
        lines.append(
            f"| {block} | {'on' if norm else 'off'} | {value_txt} | {d_lora} | {d_lp} |"
        )

    lines += [
        "",
        "## Findings",
        "",
        _findings(spec, latest),
        "",
        "## Limitations",
        "",
        "This is a frozen-backbone linear probe over a single seed, not a full "
        "fine-tune: only a freshly-initialized (optionally LayerNorm-preceded) "
        "linear head is trained on cached block features. It therefore measures "
        "the linear separability / representation quality available at each "
        "depth — not the end performance achievable by fine-tuning (LoRA or "
        "full) from that depth. Single-seed results carry run-to-run variance, "
        "and the deepest probed block need not be the model's final block.",
        "",
    ]
    return "\n".join(lines)


def _render_chart(spec: TaskSpec, latest: dict[tuple[int, bool], dict], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for norm_on, style, label in ((False, "o-", "norm off"), (True, "s--", "norm on")):
        points = sorted(
            (blk, float(r["metric_value"]))
            for (blk, n), r in latest.items()
            if n == norm_on and r.get("status") == "success"
            and isinstance(r.get("metric_value"), (int, float))
        )
        if points:
            ax.plot([p[0] for p in points], [p[1] for p in points], style, label=label)

    m = spec.metric
    goal = "" if m.higher_is_better else ", beat by going under"
    ax.axhline(m.baseline_lp, linestyle=":", color="gray",
               label=f"LP baseline ({m.baseline_lp:.3f}{goal})")
    ax.axhline(m.baseline_lora, linestyle="--", color="black",
               label=f"LoRA baseline ({m.baseline_lora:.3f}{goal})")
    ax.set_xlabel("Transformer block index")
    unit = f", {m.unit}" if m.unit else ""
    direction = "higher is better" if m.higher_is_better else "lower is better"
    ax.set_ylabel(f"{m.name} ({m.stdout_key}{unit}) — {direction}")
    ax.set_title(f"Block probe — {spec.display_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    args = parse_args()
    indir = Path(args.input)
    results_path = indir / "block_probe_results.jsonl"
    rows = read_jsonl(results_path)
    if not rows:
        raise SystemExit(f"[probe-report] FATAL: no results found at {results_path}")

    task_ids = {str(r.get("task", "")) for r in rows if r.get("task")}
    if len(task_ids) != 1:
        raise SystemExit(f"[probe-report] FATAL: expected one task in results, got {sorted(task_ids)}")
    spec = load_task(task_ids.pop())

    latest = _latest_per_pair(rows)
    report_path = indir / "block_probe_report.md"
    chart_path = indir / "block_probe_chart.png"

    report_path.write_text(_render_markdown(spec, latest), encoding="utf-8")
    print(f"[probe-report] wrote {report_path} ({len(latest)} probe rows)")
    _render_chart(spec, latest, chart_path)
    print(f"[probe-report] wrote {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
