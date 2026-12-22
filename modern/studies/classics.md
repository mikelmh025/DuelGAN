# Ten GAN objectives on STL-10

[Ten-method results](ten/README.md) · [Checkpoint index](ten/classics.csv) · [Benchmark](README.md) · [Original four-method chart](board/rank.svg) · [Loss functions](../objectives.py) · [Training loop](../cifar.py)

Soft Duel moved from eighth to third in a field of ten methods fixed before scoring. The four existing entries are the non-saturating GAN, two discriminators without a duel, Hard Duel and Soft Duel. Six more objectives use one discriminator each.

| CLI name | Objective | Implementation choice |
| --- | --- | --- |
| `hinge` | [Hinge adversarial loss](https://arxiv.org/pdf/1802.05957#page=6) | Unit margin for the discriminator. The generator maximizes the mean fake score. The backbone has no spectral normalization. |
| `lsgan` | [Least Squares GAN](https://arxiv.org/abs/1611.04076) | Real, fake and generator targets are 1, 0 and 1. |
| `rsgan` | [Relativistic standard GAN](https://arxiv.org/abs/1807.00734) | Logistic comparison of a real and a fake score at the same batch index. |
| `ragan` | [Relativistic average GAN](https://arxiv.org/abs/1807.00734) | Compare each score to the opposite batch mean using logistic loss. |
| `ralsgan` | [Relativistic average least squares](https://arxiv.org/abs/1807.00734) | Square the errors of the two mean-relative scores against +1 and −1. |
| `wgan-gp` | [Wasserstein GAN with gradient penalty](https://arxiv.org/abs/1704.00028) | Penalty weight 10 on random real–fake interpolations. One critic update per generator update in this comparison. |

For all three relativistic objectives we recompute the real scores after the discriminator update, reverse the classification roles and allow the generator gradient to pass through the fake batch mean where applicable.

## What the ranks measure

- **Common training budget.** All methods use the unconditional Deep32 generator, batch size 64 and 250 epochs of the 5,000 labeled STL-10 training images resized to 32 × 32. Labels are ignored. Each run has 19,500 generator steps and 19,500 discriminator optimizer steps with Adam at 0.0001 and betas (0, 0.99). Two discriminators and gradient penalties cost extra compute. The comparison fixes steps, so it cannot measure GPU efficiency or the best performance of each original paper.
- **One evaluation.** Final FID-5k compares 5,000 generated images to the training split. Rank by mean FID over seeds 0, 1 and 2. Report sample standard deviations and individual scores. Small differences can reverse with another seed. No best-checkpoint search or augmentation sweep enters the ranking.
- **Three columns.** The first two reuse the [archived four-method runs](models.csv) for the reconstruction and bounded versions. Their single and double discriminator controls were trained again in the second stage. Each new baseline has no peer term, so the same raw weights fill both columns. In the last column **all ten methods** use their generator EMA with a 10 kimg half-life and warmup. The [view experiment](README.md#independent-versus-shared-views) is separate.

## Run the six new controls

Use the [RGB environment](../requirements.txt) on Linux with Bash and `flock`. From the repository root, run the following commands. The first argument is the torchvision data directory. To share the work, start the same command on another GPU with the same output directory. Wait for all workers before generating the report.

```bash
CUDA_VISIBLE_DEVICES=0 bash modern/run_classics.sh data runs/classics
python -m modern.classic_report runs/classics
python -m modern.zoo verify --classics runs/classics/report/classics.csv --root runs/classics
python -m modern.zoo sample --classics runs/classics/report/classics.csv --root runs/classics \
    --method hinge --stage ema --seed 0 --out runs/hinge.png
```

The worker logs each run under `seed-N/METHOD/`, saves resume state every ten epochs and skips completed runs on restart. The report validates all 18 raw/EMA pairs, hashes the 36 checkpoints and writes `report/README.md`, `report/rank.svg` and `report/classics.csv`. The archived four-method scores ship with this repo. Their weights are unnecessary for drawing the chart.

To try just one loss, use a separate directory. This example trains and evaluates the EMA generator.

```bash
args=(--dataset stl10 --arch deep32 --methods ragan --seeds 0 --epochs 250
      --ema-kimg 10 --out runs/try-ragan)
python -m modern.cifar "${args[@]}" --resume
python -m modern.cifar "${args[@]}" --evaluate --use-ema
```
