import pathlib
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image

from diffusion import data, methods
from diffusion.judge import Judge, frechet_distance
from diffusion.unet import UNet

TARGET = torch.linspace(-0.9, 0.9, 3 * 32 * 32).reshape(1, 3, 32, 32)


class Oracle:
    """The best possible network when the training set is one image: every answer can be worked out exactly."""
    classes = 10

    def __init__(self, kind):
        self.kind = kind

    def __call__(self, x, t, labels):
        if self.kind == "noise":                                         # DDPM: the noise that was added
            a = methods.ddpm_schedule()[t.long()][:, None, None, None]
            return (x - a.sqrt() * TARGET) / (1 - a).sqrt()
        s = (t / 1000)[:, None, None, None]                              # flow: the straight line's velocity
        return (x - TARGET) / s


class Samplers(unittest.TestCase):
    """With the exact answers, every sampler must land on the one training image, whatever the step count."""

    def test_ddim_and_ancestral(self):
        labels = torch.zeros(4, dtype=torch.long)
        for steps in (1, 3, 10, 50):
            np.testing.assert_allclose(methods.sample_ddpm(Oracle("noise"), labels, steps), TARGET.expand(4, -1, -1, -1), atol=1e-4)
            np.testing.assert_allclose(methods.sample_ddpm(Oracle("noise"), labels, steps, random=True), TARGET.expand(4, -1, -1, -1), atol=1e-4)

    def test_euler_and_heun(self):
        labels = torch.zeros(4, dtype=torch.long)
        for steps in (1, 2, 7):
            np.testing.assert_allclose(methods.sample_flow(Oracle("velocity"), labels, steps), TARGET.expand(4, -1, -1, -1), atol=1e-4)
            np.testing.assert_allclose(methods.sample_flow(Oracle("velocity"), labels, steps, heun=True), TARGET.expand(4, -1, -1, -1), atol=1e-4)

    def test_heun_is_exact_for_a_velocity_that_changes_evenly(self):
        """Velocity 0.6 t whatever the image: the true move from t = 1 to 0 is -0.3. Heun's averaged slope gets every
        step right but the last, which it takes as Euler does; Euler is off on every step."""
        field = lambda x, t, labels: 0.6 * (t / 1000)[:, None, None, None] * torch.ones_like(x)       # noqa: E731
        labels = torch.zeros(2, dtype=torch.long)
        start = torch.randn((2, 3, 32, 32), generator=torch.Generator().manual_seed(5))
        euler = methods.sample_flow(field, labels, 4, generator=torch.Generator().manual_seed(5))
        heun = methods.sample_flow(field, labels, 4, generator=torch.Generator().manual_seed(5), heun=True)
        torch.testing.assert_close(euler, (start - 0.6 * 0.25 * (1 + 0.75 + 0.5 + 0.25)).clamp(-1, 1), atol=1e-5, rtol=0)
        torch.testing.assert_close(heun, (start - 0.6 * 0.25 * (0.875 + 0.625 + 0.375 + 0.25)).clamp(-1, 1), atol=1e-5, rtol=0)

    def test_random_steps_keep_the_right_amount_of_noise(self):
        """On the way down, the sample at noise level t must be sqrt(a_t) image + sqrt(1 - a_t) noise, with noise of
        unit size that has nothing to do with the image: that is what the network was trained to expect."""
        seen, oracle, schedule = [], Oracle("noise"), methods.ddpm_schedule()

        def watching(x, t, labels):
            a = schedule[t.long()][:, None, None, None]
            seen.append((x - a.sqrt() * TARGET) / (1 - a).sqrt())
            return oracle(x, t, labels)
        watching.classes = 10
        methods.sample_ddpm(watching, torch.zeros(16, dtype=torch.long), 10, generator=torch.Generator().manual_seed(0), random=True)
        self.assertEqual(len(seen), 10)
        for noise in seen:
            self.assertAlmostEqual(noise.std().item(), 1.0, delta=0.02)
            self.assertLess(abs(torch.corrcoef(torch.stack([noise.mean(0).flatten(), TARGET.flatten()]))[0, 1].item()), 0.05)

    def test_losses_are_zero_for_the_oracle(self):
        g = torch.Generator().manual_seed(0)
        images, labels = TARGET.expand(64, -1, -1, -1), torch.zeros(64, dtype=torch.long)
        self.assertLess(methods.ddpm_loss(Oracle("noise"), images, labels, g).item(), 1e-6)
        self.assertLess(methods.flow_loss(Oracle("velocity"), images, labels, g).item(), 1e-4)

    def test_schedule_and_times(self):
        a = methods.ddpm_schedule()
        self.assertTrue(torch.all(a[1:] < a[:-1]))
        self.assertAlmostEqual(a[0].item(), 1 - 1e-4, places=6)
        self.assertLess(a[-1].item(), 1e-4)
        self.assertEqual(methods.ddpm_times(10), [999, 899, 799, 699, 599, 499, 399, 299, 199, 99])
        self.assertEqual(methods.ddpm_times(1000), list(range(999, -1, -1)))
        self.assertEqual([methods.network_calls("heun", n) for n in (2, 4, 8)], [3, 7, 15])
        self.assertEqual(methods.network_calls("DDIM", 8), 8)

    def test_guidance(self):
        class Fixed:
            classes, calls = 5, 0

            def __call__(self, x, t, labels):
                Fixed.calls += 1
                return torch.where(labels == 5, 1.0, 3.0)[:, None, None, None].expand_as(x).clone()
        model, x, labels = Fixed(), torch.zeros(2, 3, 32, 32), torch.tensor([0, 1])
        self.assertTrue(torch.all(methods.guided(model, x, torch.zeros(2), labels, 2.5) == 1 + 2.5 * (3 - 1)))
        Fixed.calls = 0
        methods.guided(model, x, torch.zeros(2), labels, 1.0)
        self.assertEqual(Fixed.calls, 1)                                    # no class-free call needed
        g = torch.Generator().manual_seed(0)
        dropped = methods.drop_labels(torch.zeros(10000, dtype=torch.long), 5, g)
        self.assertAlmostEqual((dropped == 5).float().mean().item(), 0.1, delta=0.01)


class Networks(unittest.TestCase):
    def test_unet(self):
        torch.manual_seed(0)
        model = UNet(classes=10, width=32).eval()                           # no dropout
        x, t, y = torch.randn(2, 3, 32, 32), torch.tensor([10.0, 900.0]), torch.tensor([3, 10])
        out = model(x, t, y)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.abs().max().item(), 0.0)                       # the last layer starts at zero
        for p in model.parameters():
            p.data.add_(0.01 * torch.randn_like(p))
        a, b = model(x, t, y), model(x, t, torch.tensor([4, 10]))
        self.assertGreater((a[0] - b[0]).abs().max().item(), 0)            # the class matters
        np.testing.assert_allclose(a[1].detach(), b[1].detach())

    def test_learns_two_images(self):
        """A small network trained on two images with flow matching produces images near them, not noise."""
        torch.manual_seed(0)
        g = torch.Generator().manual_seed(0)
        pictures = torch.stack([TARGET[0], -TARGET[0]])
        model = UNet(classes=2, width=32, levels=(1, 2), blocks=1, dropout=0.0)          # small, to keep the test quick
        optimiser = torch.optim.Adam(model.parameters(), 2e-3)
        for _ in range(80):
            labels = torch.randint(0, 2, (8,), generator=g)
            loss = methods.flow_loss(model, pictures[labels], labels, g)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        model.eval()
        labels = torch.tensor([0, 1, 0, 1])
        out = methods.sample_flow(model, labels, 20, 1.0, torch.Generator().manual_seed(1))
        distance = (out - pictures[labels]).pow(2).mean((1, 2, 3)).sqrt()
        self.assertTrue(torch.all(distance < 0.25), distance)              # noise would be about 1.2 away

    def test_judge(self):
        judge = Judge(classes=7, width=8).eval()
        self.assertEqual(judge(torch.randn(3, 3, 32, 32)).shape, (3, 7))
        self.assertEqual(judge.features(torch.randn(3, 3, 32, 32)).shape, (3, 64))


class Distances(unittest.TestCase):
    def test_frechet(self):
        rng = np.random.default_rng(0)
        a = rng.normal(0, 1, (20000, 2))
        self.assertAlmostEqual(frechet_distance(a, a), 0, places=6)
        self.assertAlmostEqual(frechet_distance(a, a + [3, 4]), 25, places=6)
        b = rng.normal(0, 2, (20000, 2))
        self.assertAlmostEqual(frechet_distance(a, b), 2 * (2 - 1) ** 2, delta=0.1)    # (sigma_a - sigma_b)^2 per axis


class Data(unittest.TestCase):
    def test_shrink(self):
        image = np.zeros((64, 64, 3), np.uint8)
        image[0, 0], image[0, 1], image[1, 0], image[1, 1] = 0, 100, 200, 101
        self.assertEqual(data.shrink(image)[0, 0, 0], 100)                  # round(401 / 4)

    def test_loading_a_small_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            (root / "words.txt").write_text("n01\tgoldfish, Carassius auratus\nn02\tschool bus\n")
            for k, wnid in enumerate(("n02", "n01")):
                (root / "train" / wnid / "images").mkdir(parents=True)
                for i in range(2):
                    Image.fromarray(np.full((64, 64, 3), 10 * k + i, np.uint8)).save(root / "train" / wnid / "images" / f"{wnid}_{i}.JPEG", quality=100)
            (root / "val/images").mkdir(parents=True)
            Image.fromarray(np.full((64, 64, 3), 50, np.uint8)).save(root / "val/images/val_0.JPEG", quality=100)
            (root / "val/val_annotations.txt").write_text("val_0.JPEG\tn02\t0\t0\t63\t63\n")
            images, labels = data.load(root, "train")
            self.assertEqual(images.shape, (4, 32, 32, 3))
            self.assertEqual(labels.tolist(), [0, 0, 1, 1])                 # classes in sorted order: n01, n02
            self.assertEqual(images[:, 0, 0, 0].tolist(), [10, 11, 0, 1])
            self.assertEqual(data.class_names(root), ["goldfish", "school bus"])
            self.assertEqual(data.load(root, "val")[1].tolist(), [1])
            self.assertTrue((root / "train_32.npz").exists())


if __name__ == "__main__":
    unittest.main()
