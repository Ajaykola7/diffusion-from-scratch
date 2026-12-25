"""Train the classifier that judges the samples.

    python3 train_judge.py
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch
from torch.nn import functional as F

from common import DATA, ROOT, pick_device, to_tensor
from diffusion import data
from diffusion.judge import Judge


def augment(x, generator):
    """Random flips and shifts of up to 4 pixels."""
    flip = torch.rand(len(x), generator=generator, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dx, dy = torch.randint(0, 9, (2,), generator=generator, device=x.device).tolist()
    return padded[:, :, dy:dy + 32, dx:dx + 32]


def accuracy(model, images, labels, device):
    model.eval()
    with torch.no_grad():
        right = sum((model(to_tensor(images[s:s + 500], device)).argmax(1).cpu() == torch.from_numpy(labels[s:s + 500])).sum().item()
                    for s in range(0, len(images), 500))
    model.train()
    return right / len(images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=pathlib.Path, default=DATA)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=256)
    arguments = parser.parse_args()
    device = pick_device()
    torch.manual_seed(0)
    generator = torch.Generator(device).manual_seed(0)
    images, labels = data.load(arguments.data, "train")
    val_images, val_labels = data.load(arguments.data, "val")
    model = Judge().to(device)
    steps = arguments.epochs * (len(images) // arguments.batch)
    optimiser = torch.optim.SGD(model.parameters(), 0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 0.1, total_steps=steps, pct_start=0.15)
    on_device = torch.from_numpy(images).to(device)
    targets = torch.from_numpy(labels).to(device)
    history, order = [], np.random.default_rng(0)
    for epoch in range(arguments.epochs):
        permutation = torch.from_numpy(order.permutation(len(images))).to(device)
        for start in range(0, len(images) - arguments.batch + 1, arguments.batch):
            pick = permutation[start:start + arguments.batch]
            x = augment(on_device[pick].permute(0, 3, 1, 2).float() / 127.5 - 1, generator)
            loss = F.cross_entropy(model(x), targets[pick], label_smoothing=0.1)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
        history.append({"epoch": epoch + 1, "loss": loss.item(), "val_accuracy": accuracy(model, val_images, val_labels, device)})
        print(history[-1], flush=True)
    (ROOT / "weights").mkdir(exist_ok=True)
    torch.save(model.state_dict(), ROOT / "weights/judge.pt")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/judge.json").write_text(json.dumps(history, indent=1) + "\n")


if __name__ == "__main__":
    main()
