# diffusion-from-scratch

Two ways of teaching a network to turn noise into pictures, written from scratch in PyTorch and compared on equal
terms: DDPM, which learns to remove noise added in a thousand small steps, and flow matching, which learns the
straight path from noise to image. Same network, same data, same batch size, steps and optimiser; only the training
target and the sampler differ. Both take a class name and draw that class, with classifier-free guidance.

![Samples from the flow-matching model](docs/samples_flow.png)

Samples from the flow-matching model, one class per row: goldfish, school bus, monarch butterfly, lemon, jellyfish,
sports car, mushroom, volleyball. 32 x 32 pixels, 32 sampling steps, guidance 2 (the defaults of `sample.py`). Every
image here was generated; none is a photograph from the dataset.

## Results

Trained on Tiny ImageNet shrunk to 32 x 32 pixels: 100,000 images in 200 classes. Each model is a 7.0 million
parameter U-Net trained for 12,000 steps of 64 images, which is under eight passes over the data and took 84 minutes
(flow matching) and 99 minutes (DDPM) on an Apple M3 Pro.

Samples are judged by a separate classifier trained on the real images (54.9% correct on real validation images).
"Fréchet distance" is the distance between its features for 2,000 samples, ten per class, and for the 10,000 real
validation images. It is the formula behind FID with this classifier in place of Inception, so it cannot be compared
with published FID scores. For scale, 2,000 real training images score 2.6.

![Quality against sampling cost, and the effect of guidance](docs/overview.png)

Fréchet distance (lower is better) by the number of network calls spent on each image:

| Sampler | 4 calls | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| DDPM model, DDIM steps | 53.7 | 30.7 | 21.3 | 17.2 | 16.6 |
| DDPM model, original random steps | | | 32.3 | 23.1 | 17.1 |
| Flow matching, Euler steps | 35.8 | 18.8 | 12.3 | 10.2 | **9.5** |
| Flow matching, Heun steps (3, 7, 15, 31 calls) | 53.6 | 18.8 | 11.8 | 10.0 | |

- **Flow matching was better at every budget.** With 8 calls it reaches 18.8; the DDPM model needs about 32 calls to
  pass that, and levels off near 16.6. This is one training run of each, on one small network and a short schedule, so
  it says how they compare here, not in general.
- **Few steps is where the difference is largest.** Flow matching's paths are close to straight, so large steps stay
  on them: from 16 calls to 64 its score moves from 12.3 to 9.5, while DDIM's moves from 21.3 to 16.6 and its 4-call
  samples are far worse (53.7 against 35.8).
- **Heun's second-order step is a small gain, and only in the middle.** At 15 and 31 calls it is ahead of Euler at 16
  and 32 (11.8 against 12.3, 10.0 against 10.2). At 7 calls it is level, and at 3 calls much worse, because two large
  steps are too few whatever their order.
- **Random steps need many steps.** The original DDPM sampler is far behind DDIM at 16 calls (32.3 against 21.3) and
  level with it at 64 (17.1 against 16.6), where its samples are also more often recognised as the right class
  (35% against 27%).

Guidance, at 16 steps:

| Guidance scale | 1 (none) | 1.5 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Flow matching: Fréchet distance | 19.6 | 16.2 | 13.8 | **12.3** | 13.2 |
| Flow matching: judged as the class asked for | 6.5% | 13.9% | 23.3% | 36.5% | 44.2% |
| DDPM (DDIM): Fréchet distance | 28.4 | 26.1 | 24.1 | 21.8 | **21.3** |
| DDPM (DDIM): judged as the class asked for | 2.6% | 5.0% | 8.3% | 16.4% | 21.4% |

- **Without guidance the class is nearly ignored**: 6.5% of flow-matching samples are judged as the class asked for,
  where chance is 0.5% and real images get 54.9%. Guidance 4 raises that to 44.2%.
- **More guidance is not always more realistic.** For flow matching the Fréchet distance is best at 3 and worse again
  at 4, while class accuracy keeps rising: pictures become more typical of their class and less varied.
- Guidance doubles the cost of a step: 16 steps take 34 ms per image without it and 68 ms with it (M3 Pro GPU, batches
  of 250).

The step-count table uses the best guidance scale from this sweep for each model (3 for flow matching, 4 for DDPM).

## How it works

1. **The network** ([`diffusion/unet.py`](diffusion/unet.py)) is a U-Net with residual blocks at 32, 16 and 8 pixels and
   self-attention at 8. It reads a noisy image, how noisy it is, and a class, and its last layer starts at zero.
2. **DDPM** ([`diffusion/methods.py`](diffusion/methods.py)) mixes an image with noise at one of 1,000 levels and trains
   the network to say which noise was added. Sampling starts from pure noise and removes it level by level: DDIM
   skips levels and adds no new randomness, the original sampler adds a little fresh noise at each step.
3. **Flow matching** blends image and noise along a straight line, `x_t = (1 - t) image + t noise`, and trains the
   network to output the line's direction, `noise - image`. Sampling follows that direction back from noise with
   Euler steps, or Heun steps that average the slope at both ends of a step.
4. **Classifier-free guidance.** In training the class is hidden one time in ten, so one network learns both "an
   image" and "an image of a goldfish". When sampling, the answer is pushed away from the first and towards the
   second: `out = free + w (with class - free)`.
5. **The judge** ([`diffusion/judge.py`](diffusion/judge.py)) is a residual classifier trained by
   [`train_judge.py`](train_judge.py) on the real images. [`evaluate.py`](evaluate.py) draws every setting from the same
   starting noise, so settings differ only in what is being tested.

The samplers are checked against a case with a known answer. If the training set were a single image, the perfect
network could be written down by hand; given that network, every sampler must return that image exactly, at any
number of steps. The tests do this for all four samplers.

## Limits

- **Small and short.** 32 x 32 pixels, 7 million parameters, under eight passes over the data. Samples show the right
  colours, layout and often the object, not detail, and the best score (9.5) is still far from real images (2.6).
- **One run of each method**, with one seed. The gap between the two is large, but nothing here measures how much
  either would move from run to run.
- **The comparison is of two common recipes**, not of the ideas alone: DDPM here means the linear noise schedule and
  noise prediction of the original paper. A different schedule or training target could narrow the gap.
- **Guidance was chosen on the scores it is reported with**, from five values at 16 steps. For DDPM the best value was
  the largest one tried, so a larger one might do better.
- **The judge is modest** (54.9% on real images), and its Fréchet distance is not FID.
- Trained weights are not included. Tiny ImageNet comes from ImageNet, whose images are for non-commercial research.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. To train, download [Tiny ImageNet](http://cs231n.stanford.edu/tiny-imagenet-200.zip) (about
250 MB) and unpack it in `../datasets/tiny-imagenet`, where the path at the top of [`common.py`](common.py) points, or
pass `--data` with the unpacked `tiny-imagenet-200` folder.

```bash
python3 train_judge.py                       # the classifier that scores samples
python3 train.py --method ddpm
python3 train.py --method flow
python3 evaluate.py                          # every sampler, step count and guidance scale
python3 scripts/plot.py
python3 sample.py --method flow --classes goldfish "school bus" lemon --out samples.png
```

## Tests

13 tests: every sampler landing on the one training image when given the perfect network, at any step count; Euler
and Heun each giving the result worked out by hand on a velocity that changes evenly; the random sampler keeping the
right amount of noise at every level; both losses zero for the perfect network; the noise schedule and the levels visited;
guidance arithmetic, its single call when off, and classes hidden one time in ten; the U-Net's shapes, zero start and
use of the class; a small network learning two images; the judge; the Fréchet distance on cases worked out by hand;
and reading the dataset from a small copy made on the spot.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). Tiny ImageNet is from Stanford's CS231n course and is not included. The methods are from
Ho, Jain and Abbeel (DDPM, 2020), Song, Meng and Ermon (DDIM, 2021), Ho and Salimans (classifier-free guidance,
2022), Lipman et al. (flow matching, 2023) and Liu, Gong and Liu (rectified flow, 2023).
