"""A classifier trained on the real 32 x 32 images. It judges samples two ways:

- Fréchet distance between the features (last layer before the class scores) of samples and of real validation
  images: how far apart the two clouds of images are. The same formula as FID, but with this network's features,
  not Inception's, so the numbers are not comparable with published FID scores.
- Class accuracy: does a sample of class "goldfish" get classified as a goldfish?
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import linalg
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, inside, outside, stride):
        super().__init__()
        self.conv1, self.norm1 = nn.Conv2d(inside, outside, 3, stride, 1, bias=False), nn.BatchNorm2d(outside)
        self.conv2, self.norm2 = nn.Conv2d(outside, outside, 3, 1, 1, bias=False), nn.BatchNorm2d(outside)
        self.skip = nn.Identity() if stride == 1 and inside == outside else nn.Sequential(nn.Conv2d(inside, outside, 1, stride, bias=False), nn.BatchNorm2d(outside))

    def forward(self, x):
        return F.relu(self.skip(x) + self.norm2(self.conv2(F.relu(self.norm1(self.conv1(x))))))


class Judge(nn.Module):
    """A ResNet-18 shaped for 32 x 32 images (no early downsampling)."""

    def __init__(self, classes=200, width=64):
        super().__init__()
        layers, inside = [nn.Conv2d(3, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU()], width
        for k, multiple in enumerate((1, 2, 4, 8)):
            layers += [Block(inside, width * multiple, 1 if k == 0 else 2), Block(width * multiple, width * multiple, 1)]
            inside = width * multiple
        self.body, self.head = nn.Sequential(*layers), nn.Linear(inside, classes)

    def features(self, images):
        """images in [-1, 1]"""
        return self.body(images).mean((2, 3))

    def forward(self, images):
        return self.head(self.features(images))


@torch.no_grad()
def describe(judge, images, batch=500):
    """(features, predicted classes) for images in [-1, 1]."""
    features, predicted = [], []
    for start in range(0, len(images), batch):
        f = judge.features(images[start:start + batch])
        features.append(f.cpu().double())
        predicted.append(judge.head(f).argmax(1).cpu())
    return torch.cat(features).numpy(), torch.cat(predicted).numpy()


def frechet_distance(a, b):
    """Between two sets of feature vectors, each treated as a normal distribution."""
    mean_a, mean_b = a.mean(0), b.mean(0)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = linalg.sqrtm(cov_a @ cov_b)                                        # no `disp`: newer SciPy removed it
    return float(np.sum((mean_a - mean_b) ** 2) + np.trace(cov_a + cov_b - 2 * np.real(root)))
