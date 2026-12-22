# Experimental protocol

[Summary](../README.md) · [Means and sample standard deviations](results.md)

Each row in the CSVs is a final evaluation for one seed, method and training budget. We ran seeds 0, 1 and 2 using PyTorch 2.3.0. Mixtures ran on CPU with one Torch thread. MNIST ran on CUDA. Device, library and kernel differences can affect adversarial training.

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
python runs/summary/report.py
```
