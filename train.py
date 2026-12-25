"""Train one generator: DDPM or flow matching, same network, data, batch, steps and optimiser.

    python3 train.py --method ddpm
    python3 train.py --method flow
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import time

import numpy as np
import torch

from common import DATA, ROOT, pick_device
from diffusion import data, methods
from diffusion.unet import UNet

LOSSES = {"ddpm": methods.ddpm_loss, "flow": methods.flow_loss}


def save(model, path, **extra):
    torch.save({"state": {k: v.half() for k, v in model.state_dict().items()}, "width": model.width, **extra}, path)


def load(path, device):
    stored = torch.load(path, map_location="cpu", weights_only=True)
    model = UNet(width=stored["width"])
    model.load_state_dict({k: v.float() for k, v in stored["state"].items()})
    return model.to(device).eval(), stored


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=LOSSES, required=True)
    parser.add_argument("--data", type=pathlib.Path, default=DATA)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--width", type=int, default=64)
    arguments = parser.parse_args()
    device = pick_device()
    torch.manual_seed(0)
    generator = torch.Generator(device).manual_seed(0)
    images, labels = data.load(arguments.data, "train")
    images = torch.from_numpy(images).to(device)
    labels = torch.from_numpy(labels).to(device)
    model = UNet(width=arguments.width).to(device).train()
    average = copy.deepcopy(model).eval()                                  # exponential moving average of the weights
    optimiser = torch.optim.AdamW(model.parameters(), arguments.lr, weight_decay=0.0)
    warmup = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: min(1.0, (step + 1) / 500))
    order = np.random.default_rng(0)
    history, running, begin = [], None, time.time()
    for step in range(arguments.steps):
        pick = torch.from_numpy(order.integers(0, len(images), arguments.batch)).to(device)
        x = images[pick].permute(0, 3, 1, 2).float() / 127.5 - 1
        x = torch.where(torch.rand(len(x), 1, 1, 1, generator=generator, device=device) < 0.5, x.flip(3), x)
        loss = LOSSES[arguments.method](model, x, labels[pick], generator)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        warmup.step()
        decay = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for a, p in zip(average.parameters(), model.parameters()):
                a.lerp_(p, 1 - decay)
        running = loss.item() if running is None else 0.99 * running + 0.01 * loss.item()
        if (step + 1) % 500 == 0:
            if not np.isfinite(running):
                raise RuntimeError(f"the loss is not finite at step {step + 1}")
            history.append({"step": step + 1, "loss": running, "minutes": (time.time() - begin) / 60})
            print(f"{step + 1:6d}  loss {running:.4f}  {history[-1]['minutes']:.1f} min", flush=True)
    for folder in ("weights", "results"):
        (ROOT / folder).mkdir(exist_ok=True)
    save(average, ROOT / f"weights/{arguments.method}.pt", method=arguments.method, steps=arguments.steps)
    (ROOT / f"results/training_{arguments.method}.json").write_text(json.dumps(history, indent=1) + "\n")


if __name__ == "__main__":
    main()
