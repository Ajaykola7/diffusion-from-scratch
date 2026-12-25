"""Tiny ImageNet at 32 x 32 pixels: 100,000 training images and 10,000 validation images in 200 classes."""

from __future__ import annotations

import pathlib

import numpy as np
from PIL import Image


def class_ids(root):
    return sorted(p.name for p in (pathlib.Path(root) / "train").iterdir() if p.is_dir())


def class_names(root):
    """A short readable name for each class: the first word list entry, e.g. 'goldfish'."""
    words = dict(line.split("\t", 1) for line in (pathlib.Path(root) / "words.txt").read_text().splitlines() if "\t" in line)
    return [words[w].split(",")[0].strip() for w in class_ids(root)]


def _files(root, split):
    root, ids = pathlib.Path(root), class_ids(root)
    if split == "train":
        return [(p, i) for i, w in enumerate(ids) for p in sorted((root / "train" / w / "images").glob("*.JPEG"))]
    rows = [line.split("\t")[:2] for line in (root / "val/val_annotations.txt").read_text().splitlines() if line.strip()]
    return [(root / "val/images" / name, ids.index(w)) for name, w in rows]


def shrink(image):
    """64 x 64 to 32 x 32 by averaging each 2 x 2 block."""
    image = np.asarray(image, dtype=np.float32)
    return np.round(image.reshape(32, 2, 32, 2, 3).mean((1, 3))).astype(np.uint8)


def load(root, split):
    """Returns (images uint8 (n, 32, 32, 3), labels (n,)). Cached next to the data after the first call."""
    cache = pathlib.Path(root) / f"{split}_32.npz"
    if cache.exists():
        stored = np.load(cache)
        return stored["images"], stored["labels"]
    files = _files(root, split)
    images = np.empty((len(files), 32, 32, 3), np.uint8)
    for k, (path, _) in enumerate(files):
        with Image.open(path) as image:
            images[k] = shrink(image.convert("RGB"))
    labels = np.array([label for _, label in files], np.int64)
    np.savez(cache, images=images, labels=labels)
    return images, labels
