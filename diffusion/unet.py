"""The network both methods share: a U-Net that takes a noisy image, a time and a class, and returns an image-sized
answer (the noise for DDPM, the velocity for flow matching)."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def timestep_embedding(t, dim):
    """Sines and cosines of t (B,) at many frequencies, as in the Transformer."""
    half = dim // 2
    frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    angles = t.float()[:, None] * frequencies[None]
    return torch.cat([angles.sin(), angles.cos()], 1)


def zero(module):
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class ResBlock(nn.Module):
    def __init__(self, inside, outside, embedding, dropout):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(32, inside), nn.Conv2d(inside, outside, 3, padding=1)
        self.film = nn.Linear(embedding, 2 * outside)                   # time and class set a scale and shift
        self.norm2, self.drop = nn.GroupNorm(32, outside), nn.Dropout(dropout)
        self.conv2 = zero(nn.Conv2d(outside, outside, 3, padding=1))    # each block starts as the identity
        self.skip = nn.Identity() if inside == outside else nn.Conv2d(inside, outside, 1)

    def forward(self, x, embedding):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(F.silu(embedding))[:, :, None, None].chunk(2, 1)
        h = self.norm2(h) * (1 + scale) + shift
        return self.skip(x) + self.conv2(self.drop(F.silu(h)))


class Attention(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        self.norm, self.heads = nn.GroupNorm(32, channels), heads
        self.qkv, self.out = nn.Conv2d(channels, 3 * channels, 1), zero(nn.Conv2d(channels, channels, 1))

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).transpose(-1, -2).unbind(1)
        mixed = F.scaled_dot_product_attention(q, k, v)                                           # (b, heads, hw, c / heads)
        return x + self.out(mixed.transpose(-1, -2).reshape(b, c, h, w))


class UNet(nn.Module):
    def __init__(self, classes=200, width=96, levels=(1, 2, 2), blocks=2, attention_at=(8,), dropout=0.1, size=32):
        super().__init__()
        self.classes, self.width = classes, width
        embedding = 4 * width
        self.time = nn.Sequential(nn.Linear(width, embedding), nn.SiLU(), nn.Linear(embedding, embedding))
        self.label = nn.Embedding(classes + 1, embedding)               # the last one means "no class", for guidance
        self.start = nn.Conv2d(3, width, 3, padding=1)
        self.down, skips, channels, resolution = nn.ModuleList(), [width], width, size
        for level, multiple in enumerate(levels):
            for _ in range(blocks):
                layer = nn.ModuleList([ResBlock(channels, width * multiple, embedding, dropout)])
                channels = width * multiple
                if resolution in attention_at:
                    layer.append(Attention(channels))
                self.down.append(layer)
                skips.append(channels)
            if level < len(levels) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(channels, channels, 3, stride=2, padding=1)]))
                skips.append(channels)
                resolution //= 2
        self.middle = nn.ModuleList([ResBlock(channels, channels, embedding, dropout), Attention(channels), ResBlock(channels, channels, embedding, dropout)])
        self.up = nn.ModuleList()
        for level, multiple in reversed(list(enumerate(levels))):
            for _ in range(blocks + 1):
                layer = nn.ModuleList([ResBlock(channels + skips.pop(), width * multiple, embedding, dropout)])
                channels = width * multiple
                if resolution in attention_at:
                    layer.append(Attention(channels))
                self.up.append(layer)
            if level > 0:
                self.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(channels, channels, 3, padding=1)]))
                resolution *= 2
        self.end = nn.Sequential(nn.GroupNorm(32, channels), nn.SiLU(), zero(nn.Conv2d(channels, 3, 3, padding=1)))

    def forward(self, x, t, label):
        """x (B, 3, 32, 32); t (B,) on a 0 to 1000 scale; label (B,), with `classes` meaning no class."""
        e = self.time(timestep_embedding(t, self.width)) + self.label(label)
        h = self.start(x)
        stack = [h]
        for layer in self.down:
            if isinstance(layer[0], ResBlock):
                h = layer[0](h, e)
                for extra in layer[1:]:
                    h = extra(h)
            else:
                h = layer[0](h)
            stack.append(h)
        h = self.middle[2](self.middle[1](self.middle[0](h, e)), e)
        for layer in self.up:
            if isinstance(layer[0], ResBlock):
                h = layer[0](torch.cat([h, stack.pop()], 1), e)
                for extra in layer[1:]:
                    h = extra(h)
            else:
                h = layer[1](layer[0](h))
        return self.end(h)
