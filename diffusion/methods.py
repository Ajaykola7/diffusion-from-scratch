"""Two ways to learn to turn noise into images with the same network.

DDPM (Ho et al., 2020): add noise in 1,000 small steps, learn to predict the noise that was added. Sampled here
with DDIM (Song et al., 2021), which can skip steps, or with the original random (ancestral) steps.

Flow matching (Lipman et al., 2023; Liu et al., 2023, "rectified flow"): blend image and noise along a straight
line, x_t = (1 - t) image + t noise, and learn the velocity noise - image. Sampling follows that velocity back from
t = 1 to t = 0 with Euler or Heun steps.

Both use classifier-free guidance (Ho and Salimans, 2022): the class is dropped 10% of the time in training, and
when sampling the answer is pushed away from the class-free one: out = free + w (with class - free).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

STEPS = 1000                      # DDPM's training noise levels


def ddpm_schedule(device="cpu"):
    """alpha_bar[t] for t = 0..999: how much of the image is left at each noise level (linear betas, as in DDPM)."""
    betas = torch.linspace(1e-4, 0.02, STEPS, dtype=torch.float64)
    return torch.cumprod(1 - betas, 0).float().to(device)


def drop_labels(labels, classes, generator, p=0.1):
    keep = torch.rand(len(labels), generator=generator, device=labels.device) >= p
    return torch.where(keep, labels, torch.full_like(labels, classes))


def ddpm_loss(model, images, labels, generator):
    alpha_bar = ddpm_schedule(images.device)
    t = torch.randint(0, STEPS, (len(images),), generator=generator, device=images.device)
    noise = torch.randn(images.shape, generator=generator, device=images.device)
    a = alpha_bar[t][:, None, None, None]
    noisy = a.sqrt() * images + (1 - a).sqrt() * noise
    return F.mse_loss(model(noisy, t.float(), drop_labels(labels, model.classes, generator)), noise)


def flow_loss(model, images, labels, generator):
    t = torch.rand(len(images), generator=generator, device=images.device)
    noise = torch.randn(images.shape, generator=generator, device=images.device)
    s = t[:, None, None, None]
    blended = (1 - s) * images + s * noise
    return F.mse_loss(model(blended, 1000 * t, drop_labels(labels, model.classes, generator)), noise - images)


def guided(model, x, t, labels, scale):
    """Classifier-free guidance; scale 1 means plain conditional sampling and costs one network call, not two."""
    if scale == 1:
        return model(x, t, labels)
    both = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([labels, torch.full_like(labels, model.classes)]))
    with_class, free = both.chunk(2)
    return free + scale * (with_class - free)


def ddpm_times(steps):
    """Evenly spaced noise levels from the noisiest (999) down, e.g. 999, 899, ..., 99 for 10 steps."""
    return [int(t) for t in np.arange(steps, 0, -1) * STEPS // steps - 1]


@torch.no_grad()
def sample_ddpm(model, labels, steps, scale=1.0, generator=None, random=False):
    """DDIM (random=False, deterministic) or ancestral DDPM (random=True) with the given number of steps."""
    device = labels.device
    alpha_bar = ddpm_schedule(device)
    x = torch.randn((len(labels), 3, 32, 32), generator=generator, device=device)
    times = ddpm_times(steps)
    for k, t in enumerate(times):
        a = alpha_bar[t]
        a_next = alpha_bar[times[k + 1]] if k + 1 < len(times) else torch.tensor(1.0, device=device)
        noise = guided(model, x, torch.full((len(x),), float(t), device=device), labels, scale)
        image = ((x - (1 - a).sqrt() * noise) / a.sqrt()).clamp(-1, 1)
        noise = (x - a.sqrt() * image) / (1 - a).sqrt()
        if random:                                                       # the DDPM posterior, with skipped steps folded in
            beta = 1 - a / a_next
            mean = (a_next.sqrt() * beta * image + (1 - beta).sqrt() * (1 - a_next) * x) / (1 - a)
            spread = ((1 - a_next) / (1 - a) * beta).sqrt()
            x = mean + (spread * torch.randn(x.shape, generator=generator, device=device) if k + 1 < len(times) else 0)
        else:
            x = a_next.sqrt() * image + (1 - a_next).sqrt() * noise
    return x.clamp(-1, 1)


@torch.no_grad()
def sample_flow(model, labels, steps, scale=1.0, generator=None, heun=False):
    """Follow the learned velocity from noise (t = 1) to an image (t = 0) in equal time steps."""
    device = labels.device
    x = torch.randn((len(labels), 3, 32, 32), generator=generator, device=device)
    times = torch.linspace(1, 0, steps + 1, device=device)
    velocity = lambda x, t: guided(model, x, torch.full((len(x),), 1000 * float(t), device=device), labels, scale)   # noqa: E731
    for k in range(steps):
        t, t_next = times[k], times[k + 1]
        v = velocity(x, t)
        moved = x + (t_next - t) * v
        if heun and k + 1 < steps:                                       # average with the slope at the far end
            moved = x + (t_next - t) * 0.5 * (v + velocity(moved, t_next))
        x = moved
    return x.clamp(-1, 1)


def network_calls(method, steps):
    """Calls to the network per image, before guidance doubles them: the fair measure of sampling cost."""
    return 2 * steps - 1 if method == "heun" else steps
