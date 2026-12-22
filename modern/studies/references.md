# Which GANs belong on the same chart?

[Benchmark](README.md) · [Score manifest](models.csv) · [Training recipes](../protocol.md)

## Existing model zoos

| Resource | What it offers | How we use it |
| --- | --- | --- |
| [StudioGAN](https://github.com/POSTECH-CVLab/PyTorch-StudioGAN) · [benchmark paper](https://arxiv.org/abs/2206.09479) | A shared trainer, GAN architectures, multiple feature extractors, checkpoints and logs | Use a common evaluation path and keep weights tied to a specific run. Its CIFAR-10 benchmarks are a useful starting point for a separate comparison. |
| [MMagic unconditional GAN zoo](https://mmagic.readthedocs.io/en/latest/model_zoo/unconditional_gans.html) | Model configurations, weights and sampling examples across unconditional architectures | Make the generator usable without retraining the discriminators. Inspect the dataset and resolution before reusing weights. |
| [GenForce model zoo](https://github.com/genforce/genforce/blob/master/MODEL_ZOO.md) | Pretrained generators with dataset and training-budget information | Record the data and budget with the score, even when the network names match. |

The scorecard in this repository is narrower. It answers a question about the *same* Deep32 generator on 32 × 32 STL-10. We rank objectives within one stage, evaluate 5,000 samples at the final epoch and show every training seed. No external checkpoint appears in that ranking.

The [ECCV 2022 paper, §5.2 and Table 1](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136830290.pdf#page=12) reports 51.37 on STL-10 and 21.55 on CIFAR-10. It selected the best performing checkpoints. The reconstructed soft-target variant was added in this fork. Its 185.11 is a failure observed here. It cannot be used as the paper's score. See [Parmar et al. on evaluation sensitivity](https://arxiv.org/abs/2104.11222) for why resizing, compression and feature pipelines matter even at the same sample count.

## What to borrow

| Work | Relevant idea | Decision for this benchmark |
| --- | --- | --- |
| [DuelGAN](https://arxiv.org/abs/2101.07524), ECCV 2022 | Compare peer predictions on matched and independent samples. | Preserve the two discriminators, paired examples and subtraction term. Bound the auxiliary student logit and integrate over independent pairs in the minibatch. |
| [DiffAugment](https://arxiv.org/abs/2006.10738), NeurIPS 2020 | Transform real and generated examples, allowing gradients to reach the generator. | Use differentiable translations and mild brightness and contrast jitter. The policy here is custom. |
| [IG-GAN](https://openaccess.thecvf.com/content/WACV2024/papers/Zhang_Improving_the_Fairness_of_the_Min-Max_Game_in_GANs_Training_WACV_2024_paper.pdf), WACV 2024 | Give the two discriminators different information through augmentation. | Compare two draws from the **same** policy to one shared draw. Keep the example index aligned for the peer term. This tests view diversity with a fixed augmentation distribution. |
| [Improved Consistency Regularization](https://arxiv.org/abs/2002.04724), 2020 | Balance how consistency is enforced on real and generated images. | Apply the same policy to both sources. We do not add a separate consistency penalty or enforce equality between the two discriminators. |
| [ADA](https://arxiv.org/abs/2006.06676), NeurIPS 2020 | Adapt augmentation strength during training with limited data. | Keep strength fixed for the first ablation. If both controls improve but the strongest view policy hurts, test adaptive strength as a separate factor. |
| [LeCam regularization](https://arxiv.org/abs/2104.03310), CVPR 2021 | Regularize discriminator outputs around moving anchors under limited data. | An alternative to test for extreme discriminator confidence. Only the auxiliary student logits are bounded here. |
| [R3GAN](https://arxiv.org/abs/2501.05441), NeurIPS 2024 | Combine a regularized relativistic objective with a redesigned modern backbone. | A useful stronger baseline. Changing the game and backbone together would obscure the effect of the peer loss in this study. |
| [Generalized Dual Discriminator GANs](https://arxiv.org/abs/2507.17684), ITW 2025 | Generalize the asymmetric real- and fake-preferring critics of D2GAN. | A related two-discriminator family. Our discriminators each see both classes and interact via detached peer targets. |

<a id="the-next-experiment"></a>
## Shared versus independent views

[Results and all paired differences](README.md#independent-versus-shared-views) · [Per-seed scores](views.csv)

**Can two independently augmented views improve a peer discriminator?** Keep the same images in the same order for both networks. Draw a separate spatial translation and photometric perturbation for each view. The matching term still compares predictions for one underlying image. The negative term uses the other discriminator's mean target across the mixed batch. The generator sees gradients through both transforms. Evaluation always uses the unaugmented generator.

| Training views | Two, no duel | Bounded Soft Duel |
| --- | --- | --- |
| No added transform | Existing matched control | Existing bounded variant |
| Same transform for both networks | Generic augmentation control | Test augmentation with a shared view |
| Independent transforms per network | Test view diversity alone | Test view diversity with peer exchange |

The **primary comparison** is independent-view Soft Duel versus independent-view two-discriminator training at the final EMA checkpoint. Also compare to shared-view Soft Duel. To separate effects, subtract the no-duel FID from Soft Duel FID within each view policy, then compare those paired differences. A negative change favors independent views. Report all three seeds and the raw weights. An improvement common to both methods belongs to augmentation. Keep pilot scores off the ranking until all paired runs complete.
