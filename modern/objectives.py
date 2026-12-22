"""Single-discriminator controls on raw, unbounded Deep32 logits."""
import torch
from torch.nn import functional as F

RELATIVE = ('rsgan', 'ragan', 'ralsgan')


def relative_loss(method, positive, negative):
    # Swap the roles of real and fake for G. Keep gradients through both means.
    if method == 'rsgan':
        return F.softplus(negative - positive).mean()
    pos = positive - negative.mean()
    neg = negative - positive.mean()
    if method == 'ragan':
        return F.softplus(-pos).mean() + F.softplus(neg).mean()
    if method == 'ralsgan':
        return ((pos - 1).square().mean() + (neg + 1).square().mean()) / 2
    raise ValueError(method)


def gradient_penalty(critic, batch, rng):
    real, fake = batch.detach().chunk(2)
    shape = (len(real),) + (1,) * (real.ndim - 1)
    t = torch.rand(shape, device=batch.device, dtype=batch.dtype, generator=rng)
    x = torch.lerp(real, fake, t).requires_grad_(True)
    grad, = torch.autograd.grad(critic(x).sum(), x, create_graph=True)
    return (grad.flatten(1).norm(dim=1) - 1).square().mean()


def classic_d(method, logits, critic, batch, rng):
    real, fake = logits.chunk(2)
    if method == 'hinge':
        return F.relu(1 - real).mean() + F.relu(1 + fake).mean()
    if method == 'lsgan':
        return ((real - 1).square().mean() + fake.square().mean()) / 2
    if method == 'wgan-gp':
        return fake.mean() - real.mean() + 10 * gradient_penalty(critic, batch, rng)
    return relative_loss(method, real, fake)


def classic_g(method, fake, real=None):
    if method in ('hinge', 'wgan-gp'):
        return -fake.mean()
    if method == 'lsgan':
        return (fake - 1).square().mean() / 2
    return relative_loss(method, fake, real)
