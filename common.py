"""Paths and helpers shared by the scripts."""

from __future__ import annotations

import pathlib

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT.parent / "datasets/tiny-imagenet/tiny-imagenet-200"


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def to_tensor(images, device):
    """uint8 (n, 32, 32, 3) to float (n, 3, 32, 32) in [-1, 1]."""
    return torch.from_numpy(np.ascontiguousarray(images)).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
