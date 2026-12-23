"""Unconditional 2-D DuelGAN study. Run from the checkout with python -m modern.benchmark."""
import argparse
import csv
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

METHODS = {"gan": 1, "two": 2, "hard": 2, "soft": 2}


def duel(logits, peer, left, right, alpha, soft=False):
    """Same-example agreement minus independent-example agreement. Stop only the teacher."""
    target = peer.detach().sigmoid() if soft else (peer.detach() > 0).to(logits.dtype)
    bce = F.binary_cross_entropy_with_logits
    return bce(logits, target) - alpha * bce(logits[left], target[right])


def bounded_duel(scores, alpha, soft, *, limit=True):
    """All-pairs peer loss. Optionally bound the auxiliary student logits.

    BCE is affine in its target. Averaging over every independent peer index
    therefore costs one batch mean, without constructing an N x N matrix.
    """
    teacher = scores.detach().flip(0)
    target = teacher.sigmoid() if soft else (teacher > 0).to(scores.dtype)
    student = 4.0 * torch.tanh(scores / 4.0) if limit else scores
    marginal = target.mean(dim=1, keepdim=True).expand_as(target)
    bce = F.binary_cross_entropy_with_logits
    return 2.0 * (bce(student, target) - alpha * bce(student, marginal))


def discriminator_loss(scores, alpha, beta, method, rng, *, bounded=False, limit=False, pairs=False):
    # Scores have shape (discriminators, real + fake, 1).
    real, fake = scores.chunk(2, dim=1)
    loss = (F.softplus(-real) + F.softplus(fake)).mean((1, 2)).sum()
    if method in ("soft", "hard"):
        if bounded or pairs:
            return loss + beta * bounded_duel(scores, alpha, method == "soft", limit=bounded or limit)
        student = 4.0 * torch.tanh(scores / 4.0) if limit else scores
        n = scores.size(1)
        for i in range(2):
            left, right = torch.randint(n, (2, n), generator=rng, device=scores.device)
            loss = loss + beta * duel(student[i], scores[1-i], left, right, alpha, method == "soft")
    return loss


def mixture(name, device):
    if name == "ring":
        angle = torch.arange(8, device=device) * (math.pi / 4)
        return 2 * torch.stack((angle.sin(), angle.cos()), 1), math.sqrt(0.02)
    axis = torch.arange(-4., 5., 2., device=device)
    return torch.cartesian_prod(axis, axis), 0.05


def sample(centers, std, n, rng):
    device = centers.device
    ids = torch.randint(len(centers), (n,), device=device, generator=rng)
    return centers[ids] + std * torch.randn(n, 2, generator=rng, device=device)


def metrics(x, y, centers, std):
    # Preserve the upstream 2d_mix box test and nearest-center KL.
    delta = x[:, None] - centers
    hits = (delta.abs() < 3 * std).all(-1)
    ids = delta.square().sum(-1).argmin(-1)
    p = torch.bincount(ids, minlength=len(centers)) / len(x)
    kl = torch.special.xlogy(p, p * len(centers)).sum()
    # Include overflow in the edge cells. Bin edges and smoothing are study choices.
    def histogram(v):
        i, j = ((v + 6) * 4).floor().long().clamp(0, 47).T
        h = torch.bincount(48*i + j, minlength=48**2).double() + 1e-6
        return h / h.sum()
    a, b = histogram(x), histogram(y)
    skl = ((a-b) * (a.log()-b.log())).sum() / 2
    angle = torch.arange(64, device=x.device) * (math.pi / 64)
    axes = torch.stack((angle.cos(), angle.sin()))
    sw1 = ((x @ axes).sort(0).values - (y @ axes).sort(0).values).abs().mean()
    return dict(modes=hits.any(0).sum().item(), good=hits.any(1).float().mean().item(),
                kl=kl.item(), symmetric_kl=skl.item(), sliced_w1=sw1.item())


def network(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 128), nn.LeakyReLU(.2),
                         nn.Linear(128, 128), nn.LeakyReLU(.2), nn.Linear(128, outputs))


def run(args, task, method, seed):
    device = args.device
    torch.manual_seed(seed)
    g = network(2, 2).to(device)
    ds = nn.ModuleList(network(2, 1) for _ in range(METHODS[method])).to(device)
    opt_g, opt_d = (torch.optim.Adam(net.parameters(), lr=args.lr, betas=(.5, .999))
                    for net in (g, ds))
    data, peer, test = [torch.Generator(device=device).manual_seed(seed+i) for i in (11, 22, 33)]
    centers, std = mixture(task, device)
    for _ in range(args.steps):
        real = sample(centers, std, args.batch, data)
        fake = g(torch.randn(args.batch, 2, generator=data, device=device))
        batch = torch.cat((real, fake.detach()))
        opt_d.zero_grad(set_to_none=True)
        scores = torch.stack([d(batch) for d in ds])
        loss = discriminator_loss(scores, args.alpha, args.beta, method, peer,
                                  bounded=getattr(args, "bounded", False))
        loss.backward()
        opt_d.step()
        opt_g.zero_grad(set_to_none=True)
        ds.requires_grad_(False)
        F.softplus(-torch.stack([d(fake) for d in ds])).mean().backward()
        opt_g.step()
        ds.requires_grad_(True)
    with torch.no_grad():
        x = g(torch.randn(10000, 2, generator=test, device=device))
        y = sample(centers, std, len(x), test)
        if not torch.isfinite(x).all():
            raise FloatingPointError("Generator produced non-finite samples")
        if args.save:
            path = args.out.parent / f"{task}-{method}-{seed}.pt"
            torch.save(g.state_dict(), path)
        return dict(task=task, method=method, seed=seed, steps=args.steps,
                    **metrics(x, y, centers, std))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=.0002)
    p.add_argument("--alpha", type=float, default=.3)
    p.add_argument("--bounded", action="store_true", help="Bound peer logits and integrate independent targets")
    p.add_argument("--beta", type=float, default=.5)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--tasks", nargs="+", choices=["ring", "grid"], default=["ring", "grid"])
    p.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--save", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs/metrics.csv"))
    args = p.parse_args()
    if args.steps < 1 or args.batch < 1:
        p.error("steps and batch must be positive")
    torch.set_num_threads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = None
        for task in args.tasks:
            for seed in args.seeds:
                for method in args.methods:
                    row = run(args, task, method, seed)
                    if args.bounded:
                        row.update(duel="bounded4-all-pairs", alpha=args.alpha, beta=args.beta)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    print(row, flush=True)


if __name__ == "__main__":
    main()
