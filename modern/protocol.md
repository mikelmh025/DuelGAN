# Experimental protocol

[Summary](../README.md) · [Means and sample standard deviations](results.md)

For mixtures and MNIST, each row in the CSVs is a final evaluation for one seed, method and training budget. We ran seeds 0, 1 and 2 using PyTorch 2.3.0. Mixtures ran on CPU with one Torch thread. MNIST ran on CUDA. Device, library and kernel differences can affect adversarial training.

## Matched comparisons

All models use Adam with learning rate 0.0002, betas (0.5, 0.999) and batch size 128. We initialize the generator and first discriminator in the same order for each method. We average the non-saturating generator losses. Discriminator losses sum across independently parameterized discriminators. We take one discriminator update followed by one generator update.

The peer term for each discriminator is BCE on matching examples minus α times BCE on independently paired examples. Sampling uses the real/fake mixture with replacement for the independent term. Hard targets threshold peer logits at zero. Soft targets use detached sigmoid probabilities. The fixed coefficients are α = 0.3 and β = 0.5, with β multiplying the whole peer term. The MNIST arc variants multiply both by 4t(1−t) over normalized training progress, adapting the upstream epoch schedule to steps. These variants were added after observing instability, using the same seeds.

## Gaussian mixtures

The ring uses eight equally likely components on a radius-2 circle with covariance 0.02 I from Section 5.1. The extra 5 × 5 grid uses spacing 2 and standard deviation 0.05 from the original 2d_mix inputs. Each network uses two 128-unit LeakyReLU hidden layers. Generator inputs are 2D standard normal. We score 10,000 generated samples and draw 10,000 independent reference points. There is no checkpoint selection.

- **modes** counts centers hit at least once inside a box extending three standard deviations along each axis. **good** is the fraction of points in those boxes.
- **kl** uses the distribution over nearest centers relative to uniform, including points outside boxes.
- **symmetric_kl** averages both KL directions on 48 × 48 histograms spanning [−6, 6] per axis. Overflow goes to the outer cells. Each bin receives a pseudocount of 0.000001. This score is sensitive to bin width and smoothing.
- **sliced_w1** averages 1D Wasserstein distances on 64 evenly spaced projections. This differs from full 2D transport.

The MLPs and metric details are reconstruction choices. The study excludes D2GAN and does not reproduce the published figure numerically.

## MNIST

The generator maps 64 normal coordinates through a linear projection and two transposed convolutions. Discriminators use two strided convolutions and a hidden layer. Training samples the 60,000 training digits with replacement. We compare 10,000 generated digits with the 10,000 test digits.

All 18 saved generators were rescored with one frozen evaluator trained for 1,500 Adam updates on the training split. Test accuracy was 98.63%. The feature distance fits Gaussians in the penultimate 128-dimensional representation. Class TV compares the mean predicted class probabilities to uniform. Confidence is the average maximum predicted probability and can be high even for a collapsed generator. The evaluator, sample grids and generator state dictionaries stay under the selected output folder.

## Summarize a new run

From the checkout, preserve the original CSVs and point the report functions at a separate directory.

```bash
mkdir -p runs/summary
cp modern/report.py runs/summary/
cat runs/short/metrics.csv > runs/summary/mixtures.csv
tail -n +2 runs/long/metrics.csv >> runs/summary/mixtures.csv
cp runs/mnist/metrics.csv runs/summary/mnist.csv
cp modern/cifar.csv runs/summary/  # retain the published CIFAR rows
python runs/summary/report.py
```

## CIFAR-10

Run from the repository root after installing the modern requirements. The first command per architecture trains the models. The second evaluates the saved generators with pytorch-fid 0.3.0's Inception weights. The first invocation may download CIFAR-10 and the evaluator. Keep output folders separate.

```bash
for arch in mlp conv; do
  python -m modern.cifar --arch "$arch" --out "runs/$arch" --seeds 0 1 2
  python -m modern.cifar --arch "$arch" --out "runs/$arch" --seeds 0 1 2 --evaluate
done
```

The original [CIFAR configuration](../configs/dual/dual_cifar10.yaml) selects [dcgan_shallow](../gan_training/models/dcgan_shallow.py). Its active classes are fully connected. The convolutional variant is a new comparison using a transposed-convolution generator and a strided-convolution discriminator. The MLP retains the original BatchNorm epsilon. Both use 100-dimensional uniform noise in [−1, 1], random horizontal flips, pixel jitter, Adam at 0.0001 with betas (0, 0.99), batch size 64 and 781 steps per epoch. Training uses the same sample order and augmentation stream within a seed. The convolutional training path permits TF32.

We trained for 10 epochs, shorter than the historical script's 250-epoch default. Both discriminators update from one shared batch before the generator update. The arc schedule scales α = 0.3 and β = 0.5 by 4t(1−t), with t equal to the zero-based epoch divided by 10. Hard and soft variants use the same independent-pair loss as the mixture study. The evaluation uses the final generator in eval mode.

FID compares 5,000 generated samples to the same random subset of 5,000 unaugmented CIFAR-10 training images (seed 2025). The [pytorch-fid](https://github.com/mseitzer/pytorch-fid) Inception network supplies 2,048-dimensional pool features. Images are supplied as floats in [0, 1]. The feature covariance calculation uses float64. The sample count, training duration and preprocessing affect the estimate. Avoid comparing these scores directly to the published FID. Sample grids show the first 64 outputs per run.
