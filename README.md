# DuelGAN · PyTorch modernization

*A Duel Between Two Discriminators Stabilizes the GAN Training*

**ECCV 2022** · Jiaheng Wei\*, Minghao Liu\*, Jiahao Luo, Andrew Zhu, James Davis, Yang Liu<br>
\* Equal contribution

[Paper](https://arxiv.org/abs/2101.07524) · [Original repository](https://github.com/UCSC-REAL/DuelGAN) · [Interactive benchmarks](https://mikelmh025.github.io/Minghao-web-page/labs/duelgan/) · [All results](modern/results.md) · [Publication](https://mikelmh025.github.io/Minghao-web-page/pub/#duel)

![Generated samples on the ring and grid for one discriminator, two discriminators without a duel, and the two target variants](modern/samples.svg)

*Seed 0 at 12,000 steps. Teal points are 512 generated samples per panel, clipped to the plot. Orange rings mark target centers. The summary below includes all three seeds.*

## What does the duel add?

Two discriminators share a generator. Each learns from the other discriminator's prediction on the same example, with a subtraction term based on independently sampled examples. The peer prediction is held fixed during that update.

This co-author fork compares one discriminator, two without a duel, and two with hard or soft peer targets. It rebuilds the synthetic task from Section 5.1 and adds a grid stress test and paired MNIST and Fashion-MNIST comparisons. All numbers here come from these runs. The original paper used different networks and evaluation protocols.

| Method | Ring ↓ | Grid ↓ | MNIST ↓ | Fashion-MNIST ↓ |
| --- | ---: | ---: | ---: | ---: |
| Single discriminator | 0.0862 | 0.3900 | **109.7** | 94.9 |
| Two, no duel | 0.0834 | 0.3294 | 116.1 | 83.6 |
| Hard peer targets | 0.0815 | **0.2567** | 276.7 | **67.7** |
| Soft peer targets | **0.0735** | 0.3195 | 153.7 | 79.0 |
| Hard, scheduled | — | — | 129.2 | 76.2 |
| Soft, scheduled | — | — | 136.8 | 80.7 |

Ring and grid report sliced Wasserstein-1 at 12,000 steps. Each grayscale dataset uses its own frozen classifier to measure Fréchet distance after 2,500 generator steps. Compare methods **within a column**. The classifier distances use different feature spaces from Inception FID.

All four methods covered the eight ring modes at 12,000 steps. The hard-target model improved grid coverage quality, with 24.3% of samples inside a target box versus 17.9% for two discriminators without a duel. On MNIST it was unstable. Seed 2 reached a feature distance of 658.0. The scheduled variant reduced that failure, while the single discriminator still had the lowest mean distance. Three seeds give limited evidence about stability.

On [Fashion-MNIST](modern/fashion.csv), fixed hard targets had the lowest average distance (67.66 ± 18.72). They beat the single discriminator in all three paired seeds and beat the two-discriminator control in two. The opposite ranking on MNIST illustrates how sensitive this comparison is to the dataset.

## CIFAR-10 and STL-10 · Does the duel help?

The historical configuration selects a file called `dcgan_shallow`. Its active network uses fully connected layers. We kept that implementation and trained a convolutional counterpart under the same 10-epoch budget.

| Objective | CIFAR-10 MLP ↓ | CIFAR-10 Conv ↓ | STL-10 Deep32 ↓ |
| --- | ---: | ---: | ---: |
| One discriminator | 280.11 ± 1.56 | 139.43 ± 20.37 | 209.97 ± 17.72 |
| Two, no duel | 276.04 ± 3.84 | 129.98 ± 20.51 | **175.36 ± 13.71** |
| Soft targets | 269.43 ± 1.74 | 126.52 ± 9.65 | 191.30 ± 15.38 |
| Hard targets | 275.82 ± 2.11 | 134.21 ± 9.96 | 195.71 ± 6.42 |

FID on 5,000 samples, mean ± sample standard deviation over seeds 0, 1 and 2. On CIFAR-10, soft peer targets had the lowest mean in both architectures. Switching architectures changed the scores more than switching the objective. The differences between convolutional objectives are small relative to run-to-run variability. These short runs do not establish the paper’s full-budget ranking.

On STL-10, two discriminators without the duel had the lowest mean FID. The runs use the original Deep32 networks with the corrected loss. Ten epochs give 780 updates on STL-10 and 7,810 on CIFAR-10. Compare objectives within each column.

[Inspect CIFAR samples](https://mikelmh025.github.io/Minghao-web-page/labs/duelgan/#compare) · [24 CIFAR runs](modern/cifar.csv) · [12 STL runs](modern/stl10.csv) · [Train and evaluate](modern/protocol.md#cifar-10)

## Run locally

Use Python 3.10+ and a compatible PyTorch and torchvision pair. The 2D study needs only PyTorch and the tests also use NumPy. The original root requirements describe the historical environment.

```bash
git clone https://github.com/mikelmh025/DuelGAN.git
cd DuelGAN
python -m pip install -r modern/requirements.txt
python -m unittest modern.test_duel modern.test_cifar
python -m modern.benchmark --tasks ring --steps 100 --seeds 0
```

Reproduce the full study from the repository root. The first two commands run on CPU. MNIST downloads via torchvision and uses CUDA when available.

```bash
python -m modern.benchmark --steps 3000 --out runs/short/metrics.csv
python -m modern.benchmark --steps 12000 --out runs/long/metrics.csv --save
python -m modern.plot runs/long
python -m modern.mnist
python -m modern.mnist --rescore
python -m modern.mnist --dataset fashion
python -m modern.report
```

The training commands write new data under `runs/`. The report command summarizes the committed [48 mixture runs](modern/mixtures.csv), [18 MNIST runs](modern/mnist.csv) and [24 CIFAR runs](modern/cifar.csv). See [the protocol](modern/protocol.md) for metrics, implementation choices and how to summarize new runs.

## Code changes and scope

- [Modern training](modern/benchmark.py) shares a logits-based objective with [MNIST](modern/mnist.py). It uses independent random streams for training data, peer draws and evaluation.
- [The original image trainer](gan_training/train.py) now keeps the duel term in the discriminator graph, preserves gradient penalties and samples without in-place NumPy shuffling. Both discriminator updates share one implementation. [Tests](modern/test_duel.py) check that the peer weight affects each update.
- The root training scripts, clustering and historical TensorFlow metrics are retained for reference. The full historical CIFAR-10, STL-10 and other image pipelines have not been revalidated. See [the upstream snapshot](https://github.com/UCSC-REAL/DuelGAN/tree/27b28d6) for the original code and README.

The historical implementation builds on [Self-Conditioned GANs](https://github.com/stevliu/self-conditioned-gan) and uses [TTUR](https://github.com/bioinf-jku/TTUR) for FID. Original authorship and third-party terms remain unchanged.
