# Stabilizing the duel

[Overview](../../README.md) · [Ten-method results](ten/README.md) · [Protocol](classics.md) · [Training protocol](../protocol.md) · [250-epoch baseline](rgb250.csv)

The 250-epoch RGB experiment exposed a failure on STL-10. As a discriminator becomes confident and correct, its ordinary real/fake loss can approach zero. The subtracted cross-entropy on independently paired inputs can still grow without limit. A discriminator can therefore drive the objective lower by amplifying already extreme logits. A negative loss alone does not show collapse. We check final samples and FID as well.

## Two small changes to the peer loss

1. Keep the real/fake and generator logits untouched. For the **student in the auxiliary loss only**, use `u = 4 tanh(logit / 4)`. Around zero the slope is one. At high confidence, the peer term saturates. For a binary target in [0, 1], each peer BCE now lies between 0 and about 4.0182. This bounds the auxiliary contribution, without guaranteeing stable training.
2. Keep the detached peer target on the matching example. For the independent term use the **batch mean of the detached targets** over the mixed real/fake batch. For fixed student logit u, BCE is `softplus(u) − target × u`. Replacing the random target by its mean gives the exact average over all ordered pairs with replacement in this minibatch, in linear time. No additional networks are required.

The two changes are tested together. We cannot attribute a gain to either one in isolation. The default training path still uses the sampled, uncapped objective.

### Using the loss in another PyTorch trainer

Feed both discriminators the **same ordered batch** of real and detached generated images. Each must return one logit per image, before sigmoid. The helper already sums the two peer directions. Here `d_loss` is the sum of the ordinary losses of both discriminators.

```python
import torch
from modern.benchmark import bounded_duel

batch = torch.cat([real, fake.detach()])
logits = torch.stack([d(batch).reshape(-1, 1) for d in (d1, d2)])
d_loss = (torch.nn.functional.softplus(-logits[:, :len(real)]).mean((1, 2))
          + torch.nn.functional.softplus(logits[:, len(real):]).mean((1, 2))).sum()
t = epoch / epochs  # zero-based epoch
arc = 4 * t * (1 - t)
loss = d_loss + (0.5 * arc) * bounded_duel(logits, alpha=0.3 * arc, soft=True)
loss.backward()
```

Use equal real and fake batch sizes, clear both discriminator gradients before this step and update both afterward. The generator still uses the ordinary non-saturating loss. Neither discriminator is needed for inference.

## RGB comparison

All four methods use the same architecture, Adam settings, data order, batch size, 250-epoch budget and final 5,000-sample FID protocol as the [baseline](rgb250.csv). The two peer methods retain peak α = 0.3 and β = 0.5 with the original arc schedule. The single and two-discriminator controls ignore the peer term. The main comparison is bounded soft targets against two discriminators without a duel, with the same weight averaging on both sides.

We save the final generator and an exponential moving average (EMA) from the same trajectory. The half-life ramps up to 10,000 images, capped at 5% of images seen. We average floating-point BatchNorm buffers and copy integer counters. Evaluate both checkpoints to measure the effect of averaging separately. No best-epoch selection.

### STL-10 · Soft targets at 250 epochs

| Method | Seed 0 | Seed 1 | Seed 2 | Mean FID ± sample SD ↓ |
| --- | ---: | ---: | ---: | ---: |
| Prior sampled soft duel | 253.64 | 231.55 | 70.14 | 185.11 ± 100.17 |
| Two, no duel · rerun | 67.69 | 55.37 | 57.16 | 60.07 ± 6.65 |
| Bounded soft duel | 57.10 | 60.60 | 60.87 | 59.52 ± 2.10 |
| Two, no duel · rerun + EMA | 62.46 | 54.12 | 56.44 | 57.67 ± 4.30 |
| Bounded soft duel + EMA | 55.43 | 58.12 | 56.24 | 56.60 ± 1.38 |

The two large failures did not recur. Even before averaging, the bounded variant improved on the earlier sampled soft loss in all three seeds. The maximum absolute discriminator loss at the last batch of each epoch fell from over 79,000 in each sampled run to below 3.2 in every bounded run. This is a diagnostic of the changed objective. Sample quality is measured separately by FID.

Both reruns benefit from EMA. With EMA, the bounded variant beat the matched control in two of three seeds, by 7.03 and 0.19 points, and lost by 4.00 in the other. The mean gap of 1.08 points, computed before rounding, is small relative to the variation across seeds. The earlier control scored 59.42 ± 1.95 without EMA. GPU reruns can vary even at fixed seeds. The original soft checkpoints have no EMA history. This is an exploratory comparison after observing instability on these seeds.

[Per-seed FID and loss diagnostics](stl-soft.csv) · [Earlier protocol](../protocol.md#stl-10-and-the-longer-rgb-experiments)

### CIFAR-10 at 250 epochs

On CIFAR-10 the three two-discriminator methods finished within 0.19 FID of each other with EMA. Each won one seed. The small differences in mean scores give little evidence that the peer loss helps on this task.

| Convolutional model | Earlier run | Rerun | Rerun with EMA |
| --- | ---: | ---: | ---: |
| Single D | 70.80 ± 2.66 | 71.74 ± 1.93 | 71.01 ± 2.24 |
| Two, no duel | 68.87 ± 3.40 | 67.11 ± 2.89 | 66.36 ± 2.77 |
| Hard Duel | 71.58 ± 0.62 | 67.47 ± 1.55 | 66.17 ± 1.79 |
| Soft Duel | 70.48 ± 1.57 | 66.82 ± 1.81 | 66.28 ± 1.62 |

Final FID-5k, mean ± sample SD over seeds 0, 1 and 2. The [earlier runs](rgb250.csv) used randomly sampled independent pairs in the Duel variants. The [reruns](cifar-bounded.csv) applied bounded logits and exact pair averaging to the two Duel variants. The controls were trained again without a peer loss. The last two columns evaluate the same training trajectories.

With EMA, Soft Duel beat the no-duel control by 3.28 points on seed 0 and trailed by 2.75 and 0.30 on seeds 1 and 2. The paired difference averaged −0.07 ± 3.03 before rounding. The control also improved on its earlier run, so the full change from the first to the last column cannot be attributed to the new loss.

### Reproduce the RGB comparison

Run from the repository root with the [modern dependencies](../requirements.txt). For CIFAR-10 use `dataset=cifar10` and `arch=conv`. Use a fresh output directory when changing the training protocol.

```bash
dataset=stl10
arch=deep32
out="runs/bounded/$dataset-$arch"
for seed in 0 1 2; do
  python -m modern.cifar --dataset "$dataset" --arch "$arch" --epochs 250 \
    --bounded --ema-kimg 10 --seeds "$seed" --out "$out/seed-$seed" --resume
  for weights in raw ema; do
    flag=""
    if [ "$weights" = ema ]; then flag=--use-ema; fi
    python -m modern.cifar --dataset "$dataset" --arch "$arch" --epochs 250 \
      --bounded --ema-kimg 10 --seeds "$seed" --out "$out/seed-$seed" --evaluate $flag
  done
done
python -m modern.collect "$out"/seed-* --out "$out/raw.csv"
python -m modern.collect "$out"/seed-* --use-ema --out "$out/ema.csv"
```

## Mixture sweep

The ring and grid use 12,000 CPU steps, no EMA, fixed α = 0.3 and fixed β. We use seeds 0–2 for exploration and seeds 3–7 for a separate check. We compare sliced Wasserstein-1 at the final step, with smaller distances indicating a closer distribution. The extra seeds test sensitivity to randomness on the same tasks.

```bash
python -m modern.benchmark --steps 12000 --seeds 3 4 5 6 7 --out runs/check/control.csv
for beta in 0.25 0.5; do
  python -m modern.benchmark --steps 12000 --bounded --beta "$beta" --methods hard soft \
    --seeds 0 1 2 3 4 5 6 7 --out "runs/check/bounded-$beta.csv"
done
```

### Do the pilot gains transfer to new seeds?

The [pilot](pilot.csv) favored β = 0.5 with hard targets on the grid and soft targets on the ring. We reran all variants and controls on five additional seeds. Values below are mean sliced Wasserstein-1, lower is better.

| Task and seed set | Two, no duel | Sampled peer loss | Bounded, β = 0.25 | Bounded, β = 0.5 |
| --- | ---: | ---: | ---: | ---: |
| Grid · hard · 0–2 | 0.3294 | 0.2567 | 0.2799 | 0.2549 |
| Grid · hard · 3–7 | 0.3362 | 0.2415 | 0.2924 | 0.2680 |
| Ring · soft · 0–2 | 0.0834 | 0.0735 | 0.0753 | 0.0704 |
| Ring · soft · 3–7 | 0.0841 | 0.0945 | 0.0991 | 0.0937 |

On the new seeds the bounded hard loss at β = 0.5 beat the no-duel control on the grid in four of five cases. The sampled hard loss had an even lower mean distance. The ring advantage did not hold up. Keep the existing default for mixtures. Treat the bounded loss as an option for high-confidence failures in image training.

[Original controls](../mixtures.csv) · [All 80 additional-seed runs](validation.csv) · [Full means and sample deviations](../results.md)

## Local model zoo

The [model index](models.csv) covers four methods, three training seeds and three stages. It records the SHA-256, checkpoint path and score for each generator. The two controls in the bounded stage are fresh runs with no peer loss. The EMA stage reads averaged weights from the same training runs as the bounded stage.

The [offline leaderboard](board/index.html) includes all 36 sample grids. Open the HTML file locally after cloning. The charts and sampling grids work without PyTorch or a web server.

```bash
python -m modern.zoo list
python -m modern.board --standalone runs/DuelGAN-STL10.html
```

[Hugging Face](https://huggingface.co/mikelmh025/DuelGAN) hosts 18 SafeTensors exports of final DuelGAN EMA weights. The [public manifest](generators.csv) includes the six STL-10 Duel generators from the four-method study, six additional view variants and six CIFAR-10 generators. It records both the original and exported file hashes. Use [the v1.0.0 sampler](../../README.md#generate-64-images-on-cpu) for these exports.

The following archive commands use the original 36 PyTorch files. When those artifacts are present under `runs/zoo` or another directory passed via `--root`, use the commands below. Sampling checks the file hash, loads a tensor-only state dictionary on CPU and draws new noise. The published grids in the scorecard were drawn on CUDA during evaluation.

```bash
python -m modern.zoo verify
python -m modern.zoo sample --stage ema --method soft-arc --seed 0 --noise-seed 42
```

For a new training run, use the training and evaluation commands above. Its scores and sample grids will be in the output directory. The stored hashes identify the exact archived weights. New runs can produce different weights with the same seed.

## Independent versus shared views

**Augmentation helped both models.** With independent views, Soft Duel improved from 56.60 to 52.25 mean FID. The matched control improved from 57.67 to 52.44. Soft Duel won two of three paired seeds, with a mean advantage of only 0.19 points and a sample SD of 1.53 for the paired differences.

**The strongest mean came from two discriminators sharing a view without a duel.** This control scored 51.58 and beat shared-view Soft Duel (52.75) in all three seeds. Moving from shared to independent views lowered Soft Duel FID by 0.50 but raised control FID by 0.86. The change in the paired gap was −1.36 ± 2.22. Three seeds leave substantial uncertainty about the benefit of independent views for peer training.

These comparisons use final EMA weights. The ten-method benchmark keeps its original augmentation policy throughout.

![STL-10 FID for both methods across baseline, shared and independent views](board/views.svg)

[Per-seed scores](views.csv) · [Baseline scores](models.csv) · [Comparison design](references.md#shared-versus-independent-views)

<details>
<summary>All 24 scores and paired differences</summary>

Deep32, 250 epochs, FID on 5,000 samples. Lower is better. Each difference uses equal training seeds. Negative gaps favor Soft Duel.

#### EMA

| Views | Method | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
| --- | --- | ---: | ---: | ---: | ---: |
| independent | Two, no duel | 53.00 | 52.32 | 52.00 | 52.44 ± 0.51 |
| independent | Soft Duel | 51.72 | 53.89 | 51.15 | 52.25 ± 1.44 |
| independent | Duel gap | -1.28 | 1.56 | -0.85 | -0.19 ± 1.53 |
| shared | Two, no duel | 48.88 | 51.51 | 54.34 | 51.58 ± 2.73 |
| shared | Soft Duel | 51.03 | 52.09 | 55.14 | 52.75 ± 2.13 |
| shared | Duel gap | 2.15 | 0.58 | 0.80 | 1.18 ± 0.85 |
| Independent − shared | Change in gap | -3.43 | 0.99 | -1.65 | -1.36 ± 2.22 |

#### Raw weights

| Views | Method | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
| --- | --- | ---: | ---: | ---: | ---: |
| independent | Two, no duel | 53.47 | 56.35 | 53.82 | 54.55 ± 1.57 |
| independent | Soft Duel | 54.82 | 55.05 | 52.97 | 54.28 ± 1.14 |
| independent | Duel gap | 1.34 | -1.29 | -0.85 | -0.27 ± 1.41 |
| shared | Two, no duel | 49.57 | 54.00 | 56.44 | 53.34 ± 3.48 |
| shared | Soft Duel | 54.15 | 52.98 | 55.91 | 54.35 ± 1.47 |
| shared | Duel gap | 4.59 | -1.02 | -0.53 | 1.01 ± 3.11 |
| Independent − shared | Change in gap | -3.24 | -0.28 | -0.32 | -1.28 ± 1.70 |

</details>

### Reproduce the view comparison

The [research notes](references.md) explain the controls. Each view shifts the image by an integer from −4 to +4 on each axis with reflection padding, multiplies it by a uniform factor in [0.8, 1.2] and adds a uniform offset in [−0.1, 0.1]. Real and fake images use the same distribution. Fresh views are drawn on the generator step. In independent mode the two discriminators receive different transformations of the same underlying examples in matching order. Their augmentation streams are separate from data shuffling, latent noise and peer draws. No augmentation runs during inference.

The following Bash recipe keeps output directories separate. Each job saves one raw and one EMA score. The report requires all 12 training runs and all 24 scores.

```bash
set -e
root=runs/views
for view in independent shared; do
  for seed in 0 1 2; do
    for method in two soft-arc; do
      out="$root/$view/stl10-deep32/seed-$seed/$method"
      args=(--dataset stl10 --arch deep32 --epochs 250 --seeds "$seed" --methods "$method"
            --bounded --ema-kimg 10 --views "$view" --out "$out")
      python -m modern.cifar "${args[@]}" --resume
      python -m modern.cifar "${args[@]}" --evaluate
      python -m modern.cifar "${args[@]}" --evaluate --use-ema
    done
  done
done
python -m modern.views_report "$root"
```
