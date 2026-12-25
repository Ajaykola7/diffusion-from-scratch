"""Draw samples for chosen classes and save them as one picture.

    python3 sample.py --classes goldfish "school bus" --steps 32 --out docs/samples.png
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np
import torch
from PIL import Image

from common import DATA, ROOT, pick_device, to_uint8
from diffusion import data, methods
from train import load


def grid(rows, scale=3, gap=2):
    """rows: list of lists of uint8 (32, 32, 3) images."""
    height, width = len(rows), max(len(r) for r in rows)
    canvas = np.full((height * (32 + gap) - gap, width * (32 + gap) - gap, 3), 255, np.uint8)
    for i, row in enumerate(rows):
        for j, image in enumerate(row):
            canvas[i * (32 + gap):i * (32 + gap) + 32, j * (32 + gap):j * (32 + gap) + 32] = image
    return Image.fromarray(canvas).resize((canvas.shape[1] * scale, canvas.shape[0] * scale), Image.NEAREST)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classes", nargs="+", default=["goldfish", "school bus", "monarch", "lemon", "jellyfish", "sports car", "mushroom", "volleyball"])
    parser.add_argument("--method", choices=("ddpm", "flow"), default="flow")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--guidance", type=float, default=2.0)
    parser.add_argument("--per-class", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", type=pathlib.Path, default=DATA)
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "samples.png")
    arguments = parser.parse_args()
    names = data.class_names(arguments.data)
    unknown = [c for c in arguments.classes if c not in names]
    if unknown:
        parser.error(f"unknown classes {unknown}; some known ones: {names[:10]}")
    device = pick_device()
    model, _ = load(ROOT / f"weights/{arguments.method}.pt", device)
    labels = torch.tensor([names.index(c) for c in arguments.classes], device=device).repeat_interleave(arguments.per_class)
    generator = torch.Generator(device).manual_seed(arguments.seed)
    if arguments.method == "ddpm":
        x = methods.sample_ddpm(model, labels, arguments.steps, arguments.guidance, generator)
    else:
        x = methods.sample_flow(model, labels, arguments.steps, arguments.guidance, generator)
    images = to_uint8(x)
    rows = [list(images[i * arguments.per_class:(i + 1) * arguments.per_class]) for i in range(len(arguments.classes))]
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    grid(rows).save(arguments.out)
    print("wrote", arguments.out)


if __name__ == "__main__":
    main()
