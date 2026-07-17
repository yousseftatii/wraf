"""Intermediate block probing — frozen-backbone linear probes over ViT depth.

Standalone experiment: runs without the orchestrator, the UI, or an LLM. All
task facts (dataset path + h5 keys, architecture, modality, num_classes,
metric) come from the TaskSpec; the only environment inputs are
``WRAF_REPO_PATH`` (to import the target repo's model factory) and
``WRAF_WEIGHTS_PATH`` (the pretrained checkpoint).

For each requested ``(block_idx, norm_before_head)`` pair the probe:

1. loads the WavesFM model via the repo's own factory,
2. loads the pretrained checkpoint,
3. registers a forward hook on ``model.blocks[block_idx]`` (output B x L x D),
4. pools — CLS token (index 0) for vision, mean over tokens for IQ,
5. trains a freshly-initialized ``[LayerNorm ->] Linear`` head on the frozen
   features for ``--epochs`` epochs — ``Linear(D, num_classes)`` with
   cross-entropy for classification tasks, ``Linear(D, output_dim)`` with MSE
   (mirroring the WavesFM trainer's ``nn.MSELoss`` for position tasks) for
   ``task_type == "regression"``,
6. evaluates on the held-out split — mean per-class recall on the trainer's
   0-100 percent scale for classification; mean Euclidean localization error
   in the coordinate unit (meters) for regression, denormalizing predictions
   and targets exactly like ``engine.evaluate_positioning`` via the h5's
   ``coord_nominal_min``/``coord_nominal_max`` attrs,
7. appends one JSONL line to ``<output-dir>/block_probe_results.jsonl``
   (append-only, fsync — same discipline as the main ledger).

A failing (block, norm) run is logged and recorded with ``status="failed"``;
the sweep continues.

Usage::

    python -m wraf.experiments.block_probe \
      --task rfs --blocks 0,2,4,6,8,10,11 --norm both --epochs 10 \
      --output-dir wraf_workspace/block_probe/
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
import traceback
from pathlib import Path

import h5py
import torch
from torch import nn

from wraf.task_loader import TaskSpec, load_task
from wraf.utils import append_jsonl, env_optional


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Frozen-backbone linear probe over intermediate transformer blocks."
    )
    p.add_argument("--task", required=True, help="Task id (YAML in wraf/tasks/).")
    p.add_argument("--blocks", required=True, help="Comma-separated block indices, e.g. 0,2,4,6.")
    p.add_argument("--norm", default="both", choices=["off", "on", "both"],
                   help="LayerNorm before the linear head (both = run each block twice).")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available).")
    p.add_argument("--max-samples", type=int, default=0,
                   help="Optional cap on dataset size for smoke tests (0 = all).")
    return p.parse_args()


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
def _norm_key(flag: object) -> str:
    return str(flag).strip().lstrip("-").replace("_", "-")


def _remap_pretrained_stem_keys(state: dict, model: nn.Module) -> dict:
    """Remap the pretraining checkpoint's vision-stem keys onto this model.

    The WavesFM pretraining model holds per-modality patch embeds in a module
    container, so wavesfm-v1p0.pth stores the PRETRAINED vision stem as
    ``vis_patch_embed.0.proj.*`` — while ModalityAdapterViT holds a bare
    PatchEmbed at ``vis_patch_embed.proj.*``. A plain strict=False load
    silently drops the pretrained stem into unexpected_keys and leaves the
    model's stem at random init, which produced near-chance frozen-probe
    results (rfs ~9% pca, traced 2026-07-17). Remapping is guarded: only when
    the flat target exists in this model, the checkpoint does not already
    provide it directly, and shapes match exactly.
    """
    model_state = model.state_dict()
    remapped = dict(state)
    prefix, flat_prefix = "vis_patch_embed.0.", "vis_patch_embed."
    for key, tensor in state.items():
        if not key.startswith(prefix):
            continue
        flat = flat_prefix + key[len(prefix):]
        if flat in remapped or flat not in model_state:
            continue
        if tuple(model_state[flat].shape) != tuple(tensor.shape):
            print(f"[probe] NOT remapping {key} -> {flat}: shape mismatch "
                  f"{tuple(tensor.shape)} vs {tuple(model_state[flat].shape)}")
            continue
        remapped[flat] = tensor
        print(f"[probe] remapped pretrained stem key: {key} -> {flat}")
    return remapped


def load_backbone(spec: TaskSpec, repo: Path, device: torch.device) -> nn.Module:
    """Build the model via the target repo's own factory and load the checkpoint."""
    sys.path.insert(0, str(repo))
    import models_vit  # the target repo's model registry

    fixed = {_norm_key(k): v for k, v in spec.model.fixed_cli.items()}
    arch = spec.model.architecture or str(fixed.get("model", ""))
    factory = getattr(models_vit, arch, None)
    if factory is None:
        raise SystemExit(f"[probe] FATAL: architecture {arch!r} not found in models_vit")

    if spec.model.task_type == "regression":
        num_outputs = max(1, int(spec.model.output_dim or 0))
    else:
        num_outputs = max(1, int(spec.model.num_classes))

    # The trainer builds the model with vis_in_chans_actual = the dataset's
    # channel count, adding a 1x1 channel adapter when it differs from the
    # pretrained stem's single channel. Mirror that here so multi-channel
    # vision caches (e.g. CSI features) forward without a channel mismatch.
    vis_in_chans_actual = None
    if spec.modality == "vision" and spec.data.sample_key:
        with h5py.File(spec.data.h5_abs(), "r") as h5:
            sample_shape = h5[spec.data.sample_key].shape
        if len(sample_shape) == 4:
            vis_in_chans_actual = int(sample_shape[1])

    model = factory(
        modality=spec.modality,
        num_outputs=num_outputs,
        global_pool="token",
        vis_img_size=int(fixed.get("vis-img-size", 224)),
        vis_patch=int(fixed.get("vis-patch", 16)),
        vis_in_chans_actual=vis_in_chans_actual,
        iq_segment_len=int(fixed.get("iq-segment-len", 16)),
        iq_downsample=None,
        iq_target_len=256,
        use_conditional_ln=bool(fixed.get("use-conditional-ln", False)),
    )

    weights = env_optional("WRAF_WEIGHTS_PATH")
    if not weights or not Path(weights).exists():
        raise SystemExit(f"[probe] FATAL: WRAF_WEIGHTS_PATH is unset or missing: {weights!r}")
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    state = _remap_pretrained_stem_keys(state, model)
    msg = model.load_state_dict(state, strict=False)
    print(
        f"[probe] loaded checkpoint {weights} "
        f"(missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)})"
    )
    # A frozen-backbone probe is only meaningful if everything but the head
    # came from the checkpoint. Anything else missing stays frozen at RANDOM
    # init and silently poisons every block's features — say so loudly.
    non_head_missing = [k for k in msg.missing_keys if not k.startswith("head.")]
    if non_head_missing:
        print(
            "[probe] WARNING: non-head parameters NOT found in the checkpoint "
            f"(frozen at random init): {non_head_missing}"
        )

    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model.to(device)


# ---------------------------------------------------------------------------
# feature extraction (one pass, hooks on every requested block)
# ---------------------------------------------------------------------------
def _pool(z: torch.Tensor, modality: str) -> torch.Tensor:
    """Pool a block output (B, 1+L, D): CLS for vision, token mean for IQ.

    With ``global_pool='token'`` the sequence carries CLS at index 0. The IQ
    mean skips CLS; inputs here are fixed-length so every token is valid.
    """
    if modality == "vision":
        return z[:, 0]
    return z[:, 1:].mean(dim=1)


@torch.no_grad()
def extract_features(
    model: nn.Module,
    spec: TaskSpec,
    h5_path: Path,
    block_indices: list[int],
    batch_size: int,
    device: torch.device,
    max_samples: int = 0,
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Run the frozen backbone once, capturing pooled features per block.

    The backbone never trains, so caching features here is exactly equivalent
    to re-running it every head-training epoch — just cheaper.
    """
    sample_key = spec.data.sample_key
    label_key = spec.data.label_key
    if not sample_key or not label_key:
        raise RuntimeError(
            f"task {spec.task_id!r} does not declare data.sample_key/label_key in its YAML"
        )

    captured: dict[int, torch.Tensor] = {}
    hooks = []

    def _make_hook(idx: int):
        def _hook(_module, _inputs, output):
            captured[idx] = output
        return _hook

    for b in block_indices:
        hooks.append(model.blocks[b].register_forward_hook(_make_hook(b)))

    feats: dict[int, list[torch.Tensor]] = {b: [] for b in block_indices}
    labels: list[torch.Tensor] = []
    try:
        with h5py.File(h5_path, "r") as h5:
            n_total = h5[sample_key].shape[0]
            # A capped run takes an evenly-strided subsample across the whole
            # file — many preprocessed caches are class-sorted, so a head slice
            # would degenerate to one or two classes.
            indices = None
            n = n_total
            if max_samples and max_samples < n_total:
                import numpy as np

                indices = np.unique(
                    np.linspace(0, n_total - 1, num=max_samples, dtype=np.int64)
                )
                n = len(indices)
            print(f"[probe] extracting features for blocks {block_indices} over {n} samples")
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                if indices is None:
                    x_np = h5[sample_key][start:end]
                    y_np = h5[label_key][start:end]
                else:
                    sel = indices[start:end]
                    x_np = h5[sample_key][sel]
                    y_np = h5[label_key][sel]
                x = torch.as_tensor(x_np).float().to(device)
                if spec.model.task_type == "regression":
                    y = torch.as_tensor(y_np).float()
                else:
                    y = torch.as_tensor(y_np).long()
                model(x)  # full forward; hooks capture every requested block
                for b in block_indices:
                    feats[b].append(_pool(captured[b], spec.modality).cpu())
                labels.append(y)
                if (start // batch_size) % 100 == 0:
                    print(f"[probe] ... {end}/{n}")
    finally:
        for hook in hooks:
            hook.remove()

    return {b: torch.cat(chunks) for b, chunks in feats.items()}, torch.cat(labels)


# ---------------------------------------------------------------------------
# head training + metric
# ---------------------------------------------------------------------------
def train_and_eval_head(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    spec: TaskSpec,
    norm_before_head: bool,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    device: torch.device,
    coord_range: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> float:
    """Train a fresh [LayerNorm ->] Linear head on frozen features; return the metric.

    Classification: cross-entropy on ``Linear(D, num_classes)``, metric = mean
    per-class recall on the trainer's 0-100 percent scale. Regression: MSE on
    ``Linear(D, output_dim)`` (the WavesFM trainer's loss for position tasks),
    metric = mean localization error in the coordinate unit via ``coord_range``.
    """
    regression = spec.model.task_type == "regression"
    torch.manual_seed(seed)
    dim = train_x.shape[1]
    out_dim = int(spec.model.output_dim or 0) if regression else int(spec.model.num_classes)
    layers: list[nn.Module] = [nn.LayerNorm(dim)] if norm_before_head else []
    layers.append(nn.Linear(dim, out_dim))
    head = nn.Sequential(*layers).to(device)

    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.MSELoss() if regression else nn.CrossEntropyLoss()
    n = train_x.shape[0]
    gen = torch.Generator().manual_seed(seed)

    for epoch in range(epochs):
        head.train()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = train_x[idx].to(device)
            yb = train_y[idx].to(device)
            optimizer.zero_grad()
            loss = loss_fn(head(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        print(f"[probe] epoch {epoch + 1}/{epochs} loss={total / max(1, n):.4f}")

    head.eval()
    preds: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, val_x.shape[0], batch_size):
            xb = val_x[start : start + batch_size].to(device)
            out = head(xb)
            preds.append(out.cpu() if regression else out.argmax(dim=1).cpu())
    if regression:
        if coord_range is None:
            raise RuntimeError("regression eval needs coord_range to report real-unit errors")
        return mean_localization_error(torch.cat(preds), val_y, coord_range)
    # The trainer reports pca on a 0-100 percent scale; emit the same scale so
    # results compare directly against the TaskSpec baselines.
    return 100.0 * mean_per_class_recall(torch.cat(preds), val_y, spec.model.num_classes)


def mean_localization_error(
    preds: torch.Tensor,
    targets: torch.Tensor,
    coord_range: tuple[torch.Tensor, torch.Tensor],
) -> float:
    """Mean Euclidean localization error in the coordinate unit (meters).

    Mirrors WavesFM ``engine.evaluate_positioning``: predictions and targets
    are normalized to [-1, 1] per axis; both are denormalized with the h5's
    ``coord_nominal_min``/``coord_nominal_max`` before taking the distance.
    """
    coord_min, coord_max = coord_range

    def _denorm(x: torch.Tensor) -> torch.Tensor:
        return (x + 1) * 0.5 * (coord_max - coord_min) + coord_min

    dist = torch.linalg.norm(_denorm(preds.float()) - _denorm(targets.float()), dim=-1)
    return float(dist.mean().item())


def mean_per_class_recall(preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    """Mean per-class recall in [0, 1] — per-class accuracy averaged over the
    classes present in the split, NOT overall top-1."""
    correct = torch.zeros(num_classes)
    total = torch.zeros(num_classes)
    for c in range(num_classes):
        mask = targets == c
        total[c] = mask.sum()
        correct[c] = (preds[mask] == c).sum()
    present = total > 0
    if not present.any():
        return 0.0
    return float((correct[present] / total[present]).mean().item())


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def _record(
    results_path: Path,
    spec: TaskSpec,
    block_idx: int,
    norm_before_head: bool,
    args: argparse.Namespace,
    *,
    status: str,
    metric_value: float | None = None,
    duration_seconds: float = 0.0,
    error: str = "",
) -> None:
    row = {
        "task": spec.task_id,
        "block_idx": block_idx,
        "norm_before_head": norm_before_head,
        "metric_name": spec.metric.stdout_key,
        "metric_value": metric_value,
        "epochs": args.epochs,
        "seed": args.seed,
        "duration_seconds": round(duration_seconds, 3),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": status,
    }
    if error:
        row["error"] = error[:500]
    append_jsonl(results_path, row)


def main() -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    args = parse_args()
    spec = load_task(args.task)
    blocks = [int(b) for b in str(args.blocks).split(",") if str(b).strip() != ""]
    norm_settings = {"off": [False], "on": [True], "both": [False, True]}[args.norm]

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    results_path = outdir / "block_probe_results.jsonl"

    repo_env = env_optional("WRAF_REPO_PATH")
    if not repo_env or not Path(repo_env).exists():
        raise SystemExit(f"[probe] FATAL: WRAF_REPO_PATH is unset or missing: {repo_env!r}")
    repo = Path(repo_env).resolve()

    h5_path = spec.data.h5_abs()
    if not h5_path.is_file():
        raise SystemExit(f"[probe] FATAL: task dataset missing: {h5_path}")

    coord_range: tuple[torch.Tensor, torch.Tensor] | None = None
    if spec.model.task_type == "regression":
        if not spec.model.output_dim or spec.model.output_dim <= 0:
            raise SystemExit(
                f"[probe] FATAL: regression task {spec.task_id!r} has no model.output_dim in its YAML"
            )
        # Denormalization bounds: the WavesFM trainer reads these h5 attrs to
        # report localization errors in real units (see data._infer_task_info
        # and engine.evaluate_positioning). Without them the probe could only
        # report errors in normalized units, which would be misleading.
        with h5py.File(h5_path, "r") as h5:
            cmin = json.loads(str(h5.attrs.get("coord_nominal_min", "[]")))
            cmax = json.loads(str(h5.attrs.get("coord_nominal_max", "[]")))
        if not cmin or not cmax:
            raise SystemExit(
                f"[probe] FATAL: {h5_path} lacks coord_nominal_min/coord_nominal_max "
                "attrs; cannot report localization error in real units"
            )
        coord_range = (
            torch.tensor(cmin, dtype=torch.float32),
            torch.tensor(cmax, dtype=torch.float32),
        )
    elif spec.model.num_classes <= 0:
        raise SystemExit(f"[probe] FATAL: task {spec.task_id!r} has no model.num_classes in its YAML")

    print(
        f"[probe] task={spec.task_id} arch={spec.model.architecture} "
        f"modality={spec.modality} task_type={spec.model.task_type} "
        f"metric={spec.metric.stdout_key} device={device}"
    )
    model = load_backbone(spec, repo, device)
    depth = len(model.blocks)

    valid = [b for b in blocks if 0 <= b < depth]
    for b in blocks:
        if b not in valid:
            print(f"[probe] block {b} out of range (depth={depth}); recording as failed")
            for norm_on in norm_settings:
                _record(results_path, spec, b, norm_on, args,
                        status="failed", error=f"block index out of range (depth={depth})")
    if not valid:
        print("[probe] no valid block indices; nothing to do")
        return 1

    try:
        features, labels = extract_features(
            model, spec, h5_path, valid, args.batch_size, device, args.max_samples
        )
    except Exception as exc:  # noqa: BLE001 - record every pair as failed, then bail
        traceback.print_exc()
        for b in valid:
            for norm_on in norm_settings:
                _record(results_path, spec, b, norm_on, args,
                        status="failed", error=f"feature extraction failed: {exc}")
        return 1

    # Deterministic 80/20 (or --val-split) random split, seed-derived.
    n = labels.shape[0]
    gen = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n, generator=gen)
    n_val = max(1, int(n * args.val_split))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    print(f"[probe] split: train={len(train_idx)} val={len(val_idx)} (seed={args.seed})")

    successes = 0
    for b in valid:
        for norm_on in norm_settings:
            started = time.time()
            label = f"block={b} norm={'on' if norm_on else 'off'}"
            print(f"[probe] === {label} ===")
            try:
                value = train_and_eval_head(
                    features[b][train_idx], labels[train_idx],
                    features[b][val_idx], labels[val_idx],
                    spec, norm_on,
                    args.epochs, args.lr, args.batch_size, args.seed, device,
                    coord_range=coord_range,
                )
            except Exception as exc:  # noqa: BLE001 - one failure must not kill the sweep
                traceback.print_exc()
                _record(results_path, spec, b, norm_on, args,
                        status="failed", duration_seconds=time.time() - started,
                        error=str(exc))
                print(f"[probe] {label} FAILED: {exc}")
                continue
            _record(results_path, spec, b, norm_on, args,
                    status="success", metric_value=round(value, 6),
                    duration_seconds=time.time() - started)
            successes += 1
            print(f"[probe] {label} {spec.metric.stdout_key}={value:.4f}")

    total = len(valid) * len(norm_settings)
    print(f"[probe] done: {successes}/{total} runs succeeded -> {results_path}")
    return 0 if successes else 1


if __name__ == "__main__":
    raise SystemExit(main())
