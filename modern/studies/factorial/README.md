# Which change helped Soft Duel?

STL-10 · Deep32 · 250 epochs · Three paired training seeds · Final FID-5k ↓

[Compare sample grids](https://mikelmh025.github.io/Minghao-web-page/labs/duelgan/#ablation) · [Scores and sample hashes](scores.csv) · [Distribution](distribution.csv) · [Paired effects](effects.csv) · [EMA differences](ema-minus-raw.csv)

**The logit bound helped most consistently.** With either pairing rule, it lowered raw FID on all three seeds. Once the bound was in place, averaging over pairs lowered mean FID by 0.29 on raw weights and 3.11 on EMA weights. On seed 2, the same change made the raw score worse and the EMA score better.

![Raw and EMA scores by seed. The unusually high score for seed 0 pulls the baseline mean far above its median.](paired.svg)

## Final scores

Each seed column gives **raw → EMA** from the same training run. Summary columns give mean ± sample SD. Raw is the primary comparison. EMA adds no training replicates.

| Bounds / pairs | Seed 0 | Seed 1 | Seed 2 | Raw | EMA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 00 · Neither | 298.09 → 290.68 | 65.69 → 67.88 | 78.33 → 75.66 | 147.37 ± 130.68 | 144.74 ± 126.45 |
| 10 · Bound only | 59.76 → 59.98 | 64.06 → 61.63 | 58.19 → 57.94 | 60.67 ± 3.04 | 59.85 ± 1.85 |
| 01 · Pair average only | 79.65 → 75.12 | 83.94 → 77.38 | 74.86 → 72.20 | 79.48 ± 4.54 | 74.90 ± 2.60 |
| 11 · Both | 57.10 → 55.43 | 63.18 → 58.53 | 60.87 → 56.24 | **60.38 ± 3.07** | **56.73 ± 1.61** |

### Paired differences

Subtract off from on within each seed. Negative values favor the change. For each main effect, weight both settings of the other factor equally. The interaction is (11 − 10) − (01 − 00), calculated on the original FID scale.

| Contrast | Raw seeds 0 / 1 / 2 | Raw mean | EMA seeds 0 / 1 / 2 | EMA mean |
| --- | ---: | ---: | ---: | ---: |
| Bound | −130.44 / −11.19 / −17.07 | −52.90 | −125.20 / −12.55 / −16.84 | −51.53 |
| Pair average | −110.55 / +8.69 / −0.39 | −34.09 | −110.06 / +3.20 / −2.57 | −36.48 |
| Interaction | +215.77 / −19.12 / +6.15 | +67.60 | +211.01 / −12.60 / +1.76 | +66.73 |
| Pair average with bound | −2.66 / −0.88 / +2.68 | −0.29 | −4.55 / −3.10 / −1.69 | −3.11 |

The run with neither change on seed 0 dominates the mean interaction. Either switch alone improved that run by more than 200 FID. The interaction changes sign across seeds, so the data offer little evidence of a consistent interaction. The raw median favors the bound alone (59.76 vs. 60.87 with both).

### The failure the threshold missed

[Seed 0 with neither change](https://mikelmh025.github.io/Minghao-web-page/labs/duelgan/factorial/00-0-raw.png) shows repeated stripes. Its raw FID was 298.09. We retained it in every summary.

The [analysis plan](plan.md) defined a final diversity flag before new training. For the same Inception features used for FID, compute total variance tr(C) and participation ratio tr(C)² / Σᵢⱼ Cᵢⱼ², with zero for zero covariance. Flag a checkpoint if either generated-to-real ratio is below 0.10. The effective dimension ratios on that run were 0.107 raw and 0.167 EMA.

- At 0.05 and 0.10 every condition recorded 0/3 flags for each weight choice.
- At 0.20 only the baseline recorded 1/3, for both raw and EMA. Only that run also triggered the separate FID ≥ 150 warning.
- These are observed counts. Three seeds cannot establish a failure probability. The feature test can miss semantic repetition and transient failures.

## Protocol and provenance

The two factors act only inside the discriminator peer objective. The teacher uses the detached sigmoid of its raw score. The student uses either x or 4 tanh(x/4) in both auxiliary terms. The GAN losses retain their raw logits. For the independent term, draw 128 ordered pairs with replacement per direction or average over all 128² pairs, including self-pairs. BCE is affine in its target, so the batch mean teacher probability gives the exact average.

The two changes address different issues. For student score u, target y and mean target m, the averaged auxiliary loss is (1 − α) softplus(u) − (y − αm)u. When y < αm, this term can decrease without bound as u tends to negative infinity. Averaging removes pairing noise but leaves this possibility. Bounding u limits this term. This argument concerns the auxiliary term alone.

We trained on all 5,000 STL-10 training images without labels, resized to 32 × 32. Deep32 used 78 full batches of 64 per epoch, one joint discriminator update and one generator update per batch, and 19,500 steps of each. Adam used learning rate 0.0001 and betas (0, 0.99). With zero-based epoch e and t = e/250, α and β follow 4t(1−t) with peaks 0.3 and 0.5. No additional view augmentation was active. EMA used a half-life of 10,000 images capped at 5% of images seen.

The initialization seed was s. Data and latent sampling used s+11, with a separate s+22 stream for sampled pairs. Each final evaluation used 5,000 real training images (permutation seed 2025) and 5,000 generated images (uniform noise, seed s+33), with the same inputs for raw and EMA. Each grid shows the first 64 outputs. We used PyTorch 2.3.0, torchvision 0.18.0 and pytorch-fid 0.3.0 with 2,048 pool3 features. GPU runs can differ with the same seeds.

**Why 56.73 here and 56.60 on the [leaderboard](../ten/README.md)?** We trained ten runs and rescored two archived runs. The earlier baseline had no EMA, so we retrained all baseline seeds. Both-on seeds 0 and 2 matched the [archived hashes](../models.csv) and protocol. For seed 1, the loss source file had changed after launch and the launch version was uncertain. We chose to rerun it before any new training finished. Earlier endpoint scores were already known. These comparisons share two runs with the leaderboard and leave its ranking unchanged.

## Reproduce

Use the main branch for these switches. From the repository root, review the included data with Python's standard library.

```bash
python modern/studies/factorial/summary.py
```

To repeat all 12 trainings and 24 evaluations with the [training dependencies](../../requirements.txt), use a separate output directory. The runner starts all cells from scratch on first use. Running it again resumes saved training states and repeats scoring. Dataset and Inception loaders may download missing files.

```bash
python -m unittest modern.test_factorial
bash modern/studies/factorial/run.sh runs/soft-factorial data
python modern/studies/factorial/summary.py runs/soft-factorial
```

The first bit enables `--limit`, the second enables `--pairs`. Passing both is equivalent to the existing `--bounded` for Soft Duel. See the [loss](../../benchmark.py), [training and evaluation](../../cifar.py) and [runner](run.sh). The score manifest points to generated samples and records the original checkpoint hashes. This study does not distribute additional weights.
