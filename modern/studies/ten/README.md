# DuelGAN · STL-10 loss comparison

![Soft Duel across the same ten methods](rank.svg)

Deep32 · 250 epochs · final FID-5k · mean ± sample SD over seeds 0, 1 and 2. Lower scores rank higher. These are runs in this fork.

The six additional controls use identical raw scores in the first two columns. Only peer training changes in the bounded objective. The original single and double discriminator controls were rerun. Every method uses EMA in the last column. WGAN-GP uses one critic update per generator update.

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
