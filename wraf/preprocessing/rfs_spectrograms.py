"""NOTE: built for an earlier, INCORRECT read of the RFS dataset (a stale
Zenodo download that turned out to be per-device RF fingerprinting data, not
the real 20-class CommRad signal set). Not currently used by rfs.yaml — the
authoritative rfs.h5 is supplied pre-built. Kept as reference in case a future
dataset needs similar subfolder-per-class -> h5 handling.

RFS device-fingerprinting preprocessor (subfolder-per-class spectrograms).

The raw RFS dataset is laid out as one subfolder per radio device, each holding
PNG spectrograms (``COBRAMR-678/COB-MR (100).png`` …). The vendored
``preprocessing/preprocess_rfs.py`` in WavesFM cannot consume this: it reads a
single flat directory and derives labels from ``filename.split("_")[0]`` against
a fixed 20-class *signal-type* list. Rather than edit the target repo (WRAF
never does), this WRAF-side adapter walks the subfolders — each folder with at
least one PNG is one class — and writes the **identical** h5 format WavesFM's
``ImageDataset`` (and the block probe) expect:

* dataset ``image``  : ``(N, 1, img_size, img_size)`` float32, grayscale, normalized
* dataset ``label``  : ``(N,)`` int64 class indices (0..num_classes-1)
* dataset ``source_file`` : ``(N,)`` vlen str, the original relative path
* attrs ``labels``       : JSON list of class names (sorted subfolder names)
* attrs ``class_weights``: inverse-frequency weights (float32, sums to 1)

The image transform mirrors the vendored script exactly (ROTATE_90 → RGB →
ToTensor → Grayscale → Resize(BICUBIC) → Normalize(0.5, 0.5)) so inputs match
the convention the model factory assumes.

CLI (matches WRAF's DatasetPreprocessor contract: --data-path / --output)::

    python -m wraf.preprocessing.rfs_spectrograms \
        --data-path _external/datasets/rfs --output _external/datasets/rfs.h5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import (
    Compose,
    Grayscale,
    InterpolationMode,
    Normalize,
    Resize,
    ToTensor,
)


def _discover_classes(root: Path) -> list[str]:
    """Sorted names of every subfolder that contains at least one PNG."""
    classes = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        if any(sub.glob("*.png")):
            classes.append(sub.name)
    return classes


def _gather_samples(root: Path, classes: list[str]) -> list[tuple[Path, int]]:
    """(png_path, class_index) for every PNG under a class subfolder, sorted."""
    samples: list[tuple[Path, int]] = []
    for idx, name in enumerate(classes):
        for png in sorted((root / name).glob("*.png")):
            samples.append((png, idx))
    return samples


def preprocess_rfs_devices(
    data_path: Path,
    output: Path,
    img_size: int = 224,
    overwrite: bool = False,
) -> Path:
    root = Path(data_path)
    output = Path(output)
    if not root.is_dir():
        raise RuntimeError(f"RFS raw data directory not found: {root}")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    classes = _discover_classes(root)
    if not classes:
        raise RuntimeError(f"No class subfolders with PNGs found under {root}")
    samples = _gather_samples(root, classes)
    n = len(samples)
    print(f"[prep-rfs] {n} spectrograms across {len(classes)} device classes")
    print(f"[prep-rfs] classes: {', '.join(classes)}")

    transform = Compose([
        ToTensor(),
        Grayscale(),
        Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC),
        Normalize(mean=[0.5], std=[0.5]),
    ])

    chunk = min(512, n)
    all_labels: list[int] = []
    with h5py.File(output, "w") as h5:
        images = h5.create_dataset(
            "image", shape=(n, 1, img_size, img_size), dtype="float32",
            chunks=(chunk, 1, img_size, img_size),
        )
        labels = h5.create_dataset("label", shape=(n,), dtype="int64", chunks=(chunk,))
        src = h5.create_dataset(
            "source_file", shape=(n,), dtype=h5py.special_dtype(vlen=str)
        )
        h5.attrs["img_size"] = img_size
        h5.attrs["labels"] = json.dumps(classes)
        h5.attrs["mean"] = json.dumps([0.5])
        h5.attrs["std"] = json.dumps([0.5])
        h5.attrs["root"] = str(root)
        h5.attrs["version"] = "rfs-devices-v1"

        for i, (png, label) in enumerate(samples):
            with Image.open(png) as img:
                img = img.transpose(Image.ROTATE_90)
                if img.mode != "RGB":
                    img = img.convert("RGB")
                tensor = transform(img).float()
            images[i] = tensor.numpy()
            labels[i] = label
            src[i] = png.relative_to(root).as_posix()
            all_labels.append(label)
            if i % 500 == 0:
                print(f"[prep-rfs] ... {i}/{n}")

        counts = np.bincount(all_labels, minlength=len(classes)).astype(np.float64)
        freq = counts / max(1.0, counts.sum())
        weights = np.where(freq > 0, 1.0 / freq, 0.0)
        weights = weights / max(1e-8, weights.sum())
        h5.attrs["class_weights"] = weights.astype(np.float32)

    size_mb = output.stat().st_size / 1e6
    print(f"[prep-rfs] wrote {output} ({size_mb:.1f} MB, {n} samples, {len(classes)} classes)")
    return output


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the RFS device-fingerprinting h5.")
    p.add_argument("--data-path", required=True, help="Raw RFS root (one subfolder per device).")
    p.add_argument("--output", required=True, help="Output h5 path.")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    preprocess_rfs_devices(
        data_path=Path(args.data_path),
        output=Path(args.output),
        img_size=args.img_size,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
