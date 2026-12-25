# DuelGAN · PyTorch modernization

*A Duel Between Two Discriminators Stabilizes the GAN Training*

**ECCV 2022** · Jiaheng Wei\*, Minghao Liu\*, Jiahao Luo, Andrew Zhu, James Davis, Yang Liu<br>
\* Equal contribution

[Paper](https://arxiv.org/abs/2101.07524) · [Original repository](https://github.com/UCSC-REAL/DuelGAN) · [Interactive benchmarks](https://mikelmh025.github.io/Minghao-web-page/labs/duelgan/) · [Hugging Face weights](https://huggingface.co/mikelmh025/DuelGAN) · [v1.0.0](https://github.com/mikelmh025/DuelGAN/releases/tag/v1.0.0) · [Results](modern/results.md) · [Publication](https://mikelmh025.github.io/Minghao-web-page/pub/#duel)

## What changed when we revisited DuelGAN?

**Soft Duel climbed from 8th to 3rd among ten methods on STL-10.** In our reconstruction, two of three seeds produced nearly repetitive images. Bounding the auxiliary logits and averaging over independent pairs brought mean FID from 185.11 to 59.52. Averaging generator weights lowered it to **56.60**. WGAN-GP (51.15) and RSGAN (54.77) finished ahead.

[![Soft Duel rises from eighth to third with bounded training and stays third with EMA.](modern/studies/ten/rank.svg)](modern/studies/ten/README.md)

**Which change helped?** In a separate [2 × 2 ablation](modern/studies/factorial/README.md), bounding the auxiliary logits lowered FID on every paired seed under both pairing rules. With the bound in place, averaging over pairs lowered mean FID by 0.29 with raw weights and 3.11 with EMA. [Compare all four sample grids](https://mikelmh025.github.io/Minghao-web-page/labs/duelgan/#ablation).

### Generate 64 images on CPU

Use Python 3.10+ with the [18 pretrained generators](https://huggingface.co/mikelmh025/DuelGAN). No training data or GPU is needed. The sampler downloads one SafeTensors file from a pinned revision and checks its SHA-256 before loading.

```bash
git clone --depth 1 --branch v1.0.0 https://github.com/mikelmh025/DuelGAN.git
cd DuelGAN
python -m pip install torch safetensors pillow numpy
python -m modern.pretrained --model stl10-soft --seed 0 --noise-seed 42 --out sample.png
```

Choose `stl10-soft`, `stl10-hard`, `stl10-soft-independent`, `stl10-soft-shared`, `cifar10-soft` or `cifar10-hard`. Each has three training seeds (0–2). Change `--noise-seed` for new images from the same weights. [Preview the default grid](https://huggingface.co/mikelmh025/DuelGAN/blob/main/samples.png) · [Scores and checksums](modern/studies/generators.csv)

<details>
<summary>All ten methods, three stages and final scores by seed</summary>

| Method | Rebuild | Bounded | EMA | EMA seeds |
| --- | ---: | ---: | ---: | --- |
| WGAN-GP | #1 · 56.01 ± 1.84 | #1 · 56.01 ± 1.84 | #1 · 51.15 ± 1.60 | 52.49 / 51.59 / 49.38 |
| RSGAN | #2 · 58.14 ± 4.00 | #2 · 58.14 ± 4.00 | #2 · 54.77 ± 2.65 | 56.36 / 51.71 / 56.24 |
| Soft Duel | #8 · 185.11 ± 100.17 | #3 · 59.52 ± 2.10 | #3 · 56.60 ± 1.38 | 55.43 / 58.12 / 56.24 |
| Hard Duel | #7 · 169.59 ± 81.25 | #5 · 60.68 ± 4.23 | #4 · 57.30 ± 1.62 | 58.91 / 55.68 / 57.30 |
| Two, no duel | #3 · 59.42 ± 1.95 | #4 · 60.07 ± 6.65 | #5 · 57.67 ± 4.30 | 62.46 / 54.12 / 56.44 |
| RaLSGAN | #4 · 63.29 ± 2.60 | #6 · 63.29 ± 2.60 | #6 · 61.21 ± 2.75 | 64.36 / 59.24 / 60.03 |
| Single D | #5 · 68.71 ± 4.01 | #7 · 67.24 ± 0.38 | #7 · 63.07 ± 1.38 | 63.78 / 63.96 / 61.48 |
| RaGAN | #6 · 72.89 ± 7.37 | #8 · 72.89 ± 7.37 | #8 · 64.03 ± 2.38 | 66.67 / 63.39 / 62.03 |
| LSGAN | #9 · 229.73 ± 133.80 | #9 · 229.73 ± 133.80 | #9 · 205.18 ± 115.02 | 332.65 / 173.72 / 109.15 |
| Hinge | #10 · 246.19 ± 60.23 | #10 · 246.19 ± 60.23 | #10 · 320.80 ± 29.33 | 343.95 / 330.62 / 287.82 |

The six single-discriminator additions reuse their raw checkpoints in the first two columns. The original single and double discriminator controls were rerun. Every method uses generator EMA in the last column. WGAN-GP uses one critic update per generator update.

[Training protocol](modern/studies/classics.md) · [Four original methods](modern/studies/models.csv) · [Six additional controls](modern/studies/ten/classics.csv)

</details>

**How to read the chart.** Each column ranks the same ten methods by mean FID-5k across three seeds. Lower scores rank higher. All stages use 250 epochs and final-checkpoint FID on 5,000 samples. The first point is our reconstructed soft variant. The [ECCV paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136830290.pdf#page=12) reports 51.37 on STL-10 using best-checkpoint selection. We keep that number outside this comparison.

**What the duel contributes.** With EMA on both sides, Soft Duel reached **56.60 ± 1.38** versus **57.67 ± 4.30** for two discriminators without the duel. It won two of three seeds. The small mean gap leaves the ranking uncertain. The stronger finding is that the two large failures disappeared.

<details>
<summary>Original four-method comparison and seed scores</summary>

![Soft Duel mean FID and the three seed scores for each EMA method.](modern/studies/board/progress.svg)

</details>

[Method and PyTorch example](modern/studies/README.md) · [Model zoo](modern/studies/models.csv) · [Ten-method protocol](modern/studies/classics.md) · [Related work](modern/studies/references.md) · [Augmentation results](modern/studies/README.md#independent-versus-shared-views)

Open [the original four-method leaderboard](modern/studies/board/index.html) in a browser after cloning. Select a method, stage and seed to compare sample grids. Run `python -m modern.zoo list` to inspect the original 36 checkpoint entries. Use `python -m modern.zoo list --classics modern/studies/ten/classics.csv` for the 36 additional entries. The two indexes refer to original training artifacts. Use the sampler above for the public EMA exports.

<details>
<summary><b>Earlier benchmarks · Ring, grid, MNIST and Fashion-MNIST</b></summary>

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

</details>

<details>
<summary><b>Earlier benchmarks · CIFAR-10 and STL-10 at 10 and 250 epochs</b></summary>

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

### What changes after 250 epochs?

We reran each configuration from scratch, stretching the schedule over the entire run. These are final-checkpoint FIDs on 5,000 samples per seed. Lower is better.

| Objective | CIFAR-10 MLP | CIFAR-10 Conv | STL-10 Deep32 |
| --- | ---: | ---: | ---: |
| One discriminator | **243.11 ± 0.25** | 70.80 ± 2.66 | 68.71 ± 4.01 |
| Two, no duel | 247.83 ± 3.96 | **68.87 ± 3.40** | **59.42 ± 1.95** |
| Soft targets | 246.44 ± 3.45 | 70.48 ± 1.57 | 185.11 ± 100.17 |
| Hard targets | 246.13 ± 3.14 | 71.58 ± 0.62 | 169.59 ± 81.25 |

The early CIFAR-10 advantage disappeared. On STL-10, both peer variants lost to the two-discriminator control in every paired seed. On seed 1, the absolute discriminator loss logged at epoch end exceeded a million with hard targets. This motivated an [optional bounded peer loss](modern/studies/README.md).

**CIFAR-10 follow-up.** With the bounded loss and generator EMA, Hard Duel scored 66.17 and Soft Duel 66.28, compared with 66.36 for two discriminators without a duel. Each won one of the three seeds. [See all 12 reruns](modern/studies/README.md#cifar-10-at-250-epochs).

[36 long runs](modern/studies/rgb250.csv) · [Training protocol](modern/protocol.md#stl-10-and-the-longer-rgb-experiments)

</details>

## Run locally

Use Python 3.10+ and a compatible PyTorch and torchvision pair. The 2D study needs only PyTorch and the tests also use NumPy. The original root requirements describe the historical environment.

```bash
git clone https://github.com/mikelmh025/DuelGAN.git
cd DuelGAN
python -m pip install -r modern/requirements.txt
python -m unittest discover -s modern -t .
python -m modern.benchmark --tasks ring --steps 100 --seeds 0
```

Run the mixture and grayscale studies from the repository root. The first two commands run on CPU. MNIST downloads via torchvision and uses CUDA when available.

```bash
python -m modern.benchmark --steps 3000 --out runs/short/metrics.csv
python -m modern.benchmark --steps 12000 --out runs/long/metrics.csv --save
python -m modern.plot runs/long
python -m modern.mnist
python -m modern.mnist --rescore
python -m modern.mnist --dataset fashion
python -m modern.report
```

The training commands write new data under `runs/`. The report command summarizes saved score tables. Use `python -m modern.board` to rebuild the chart and offline scoreboard data from the model index. See [the protocol](modern/protocol.md) for metrics, implementation choices and how to summarize new runs.

## Code changes and scope

- [Modern training](modern/benchmark.py) shares a logits-based objective with [MNIST](modern/mnist.py). It uses independent random streams for training data, peer draws and evaluation.
- [The original image trainer](gan_training/train.py) now keeps the duel term in the discriminator graph, preserves gradient penalties and samples without in-place NumPy shuffling. Both discriminator updates share one implementation. [Tests](modern/test_duel.py) check that the peer weight affects each update.
- The root training scripts, clustering and historical TensorFlow metrics are retained for reference. The full historical CIFAR-10, STL-10 and other image pipelines have not been revalidated. See [the upstream snapshot](https://github.com/UCSC-REAL/DuelGAN/tree/27b28d6) for the original code and README.

The historical implementation builds on [Self-Conditioned GANs](https://github.com/stevliu/self-conditioned-gan) and uses [TTUR](https://github.com/bioinf-jku/TTUR) for FID. Original authorship and third-party terms remain unchanged.

## Citation

```bibtex
@inproceedings{wei2022duelgan,
  title = {{DuelGAN: A Duel Between Two Discriminators Stabilizes the GAN Training}},
  author = {Jiaheng Wei and Minghao Liu and Jiahao Luo and Andrew Zhu and James Davis and Yang Liu},
  year = {2022},
  booktitle = {Computer Vision -- ECCV 2022},
  pages = {290--317},
  doi = {10.1007/978-3-031-20050-2_18}
}
```
