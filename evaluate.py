"""Judge samples from both trained generators at several step counts and guidance scales.

    python3 evaluate.py

Every setting draws 2,000 samples, 10 per class, from the same starting noise. Writes results/evaluation.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from common import DATA, ROOT, pick_device, to_tensor
from diffusion import data, methods
from diffusion.judge import Judge, describe, frechet_distance
from train import load

PER_CLASS = 10
SAMPLERS = {                      # sampler: (trained model, how to draw, step counts to try)
    "DDIM": ("ddpm", lambda m, y, n, w, g: methods.sample_ddpm(m, y, n, w, g), (4, 8, 16, 32, 64)),
    "DDPM (random steps)": ("ddpm", lambda m, y, n, w, g: methods.sample_ddpm(m, y, n, w, g, random=True), (16, 32, 64)),
    "Flow, Euler": ("flow", lambda m, y, n, w, g: methods.sample_flow(m, y, n, w, g), (4, 8, 16, 32, 64)),
    "Flow, Heun": ("flow", lambda m, y, n, w, g: methods.sample_flow(m, y, n, w, g, heun=True), (2, 4, 8, 16)),
}
GUIDANCE = (1.0, 1.5, 2.0, 3.0, 4.0)


def draw(model, sampler, steps, scale, device, classes=200, batch=250):
    labels = torch.arange(classes, device=device).repeat_interleave(PER_CLASS)
    generator = torch.Generator(device).manual_seed(1)                 # the same noise for every setting
    out, begin = [], time.time()
    for start in range(0, len(labels), batch):
        out.append(sampler(model, labels[start:start + batch], steps, scale, generator))
    if device == "mps":
        torch.mps.synchronize()
    return torch.cat(out), labels.cpu().numpy(), (time.time() - begin) / len(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, default=DATA)
    arguments = parser.parse_args()
    device = pick_device()
    judge = Judge().to(device).eval()
    judge.load_state_dict(torch.load(ROOT / "weights/judge.pt", map_location=device, weights_only=True))
    val_images, val_labels = data.load(arguments.data, "val")
    reference, predicted = describe(judge, to_tensor(val_images, device))
    train_images, train_labels = data.load(arguments.data, "train")
    pick = np.concatenate([np.flatnonzero(train_labels == c)[:PER_CLASS] for c in range(200)])
    real, _ = describe(judge, to_tensor(train_images[pick], device))
    results = {"real": {"frechet": frechet_distance(real, reference), "accuracy": float(np.mean(predicted == val_labels)),
                        "note": "2,000 training images against the validation images; accuracy is the judge's on validation"},
               "guidance": {}, "steps": {}}
    print(f"real images: Fréchet {results['real']['frechet']:.2f}, judge accuracy {results['real']['accuracy']:.3f}", flush=True)
    models = {name: load(ROOT / f"weights/{name}.pt", device)[0] for name in ("ddpm", "flow")}

    def judge_samples(name, steps, scale):
        trained, sampler, _ = SAMPLERS[name]
        images, labels, seconds = draw(models[trained], sampler, steps, scale, device)
        features, guesses = describe(judge, images)
        row = {"sampler": name, "steps": steps, "network_calls": methods.network_calls("heun" if "Heun" in name else name, steps),
               "guidance": scale, "frechet": frechet_distance(features, reference), "accuracy": float(np.mean(guesses == labels)),
               "seconds_per_image": seconds}
        print(row, flush=True)
        return row

    chosen = {}
    for name, steps in (("DDIM", 16), ("Flow, Euler", 16)):
        rows = [judge_samples(name, steps, w) for w in GUIDANCE]
        results["guidance"][name] = rows
        chosen[SAMPLERS[name][0]] = min(rows, key=lambda r: r["frechet"])["guidance"]
    results["chosen_guidance"] = chosen
    for name, (trained, _, counts) in SAMPLERS.items():
        results["steps"][name] = [judge_samples(name, n, chosen[trained]) for n in counts]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/evaluation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
