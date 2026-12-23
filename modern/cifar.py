"""CIFAR-10 and STL-10 experiments with checkpointed training and separate FID evaluation."""
import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from gan_training.models.dcgan_shallow import Discriminator
from gan_training.models import dcgan_deep32
from .benchmark import discriminator_loss
from .objectives import RELATIVE, classic_d, classic_g
from .zoo import CLASSICS
from .generators import make_generator

METHODS = {'gan': 1, 'two': 2, 'soft-arc': 2, 'hard-arc': 2}


def make_discriminator(arch):
    if arch == 'deep32':
        return nn.Sequential(dcgan_deep32.Discriminator(1, 'unconditional'),
                             nn.Unflatten(0, (-1, 1)))
    if arch == 'mlp':
        return Discriminator(1, 'unconditional')
    return nn.Sequential(nn.Conv2d(3, 64, 4, 2, 1), nn.LeakyReLU(.2),
                         nn.Conv2d(64, 128, 4, 2, 1), nn.LeakyReLU(.2),
                         nn.Conv2d(128, 256, 4, 2, 1), nn.LeakyReLU(.2),
                         nn.Conv2d(256, 1, 4), nn.Flatten())


def augment_view(x, rng):
    """Per-example reflected translations and mild photometric jitter."""
    n, c, h, w = x.shape
    pad = 4
    offsets = torch.randint(2 * pad + 1, (2, n, 1, 1), device=x.device, generator=rng)
    y = torch.arange(h, device=x.device)[None, :, None] + offsets[0]
    col = torch.arange(w, device=x.device)[None, None, :] + offsets[1]
    indices = (y * (w + 2 * pad) + col).flatten(1)
    padded = F.pad(x, (pad,) * 4, mode='reflect').flatten(2)
    crop = padded.gather(2, indices[:, None].expand(-1, c, -1)).view_as(x)
    b, k = torch.rand(2, n, 1, 1, 1, device=x.device, generator=rng) - .5
    return crop * (1 + .4 * k) + .2 * b


def view_logits(ds, x, views, streams):
    """Preserve sample order across peers and the gradient to fake images."""
    if views == 'none':
        return torch.stack([d(x) for d in ds])
    if views == 'shared':
        view = augment_view(x, streams[0])
        return torch.stack([d(view) for d in ds])
    if views != 'independent':
        raise ValueError(views)
    return torch.stack([d(augment_view(x, streams[i])) for i, d in enumerate(ds)])


def atomic_save(state, path):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


@torch.no_grad()
def update_ema(average, generator, step, half_life_kimg):
    # Ramp up the half-life to suppress initial random weights. Include BN
    # running moments, which are part of the generator at inference time.
    seen = step * 64
    half_life = min(half_life_kimg * 1000, seen * 0.05)
    weight = 1 - 0.5 ** (64 / half_life)
    for dst, src in zip(average.state_dict().values(), generator.state_dict().values()):
        if dst.is_floating_point():
            dst.lerp_(src, weight)
        else:
            dst.copy_(src)


def train(data, method, seed, epochs, folder, arch, resume=False, interval=10,
          *, bounded=False, limit=False, pairs=False, beta=.5, ema_kimg=0., views='none'):
    classic = method in CLASSICS
    if classic and (bounded or limit or pairs or beta != .5 or views != 'none'):
        raise ValueError("Classic controls use the base protocol without duel or view options")
    if (limit or pairs) and method not in ('soft-arc', 'hard-arc'):
        raise ValueError('Independent duel switches require a peer objective')
    device = data.device
    output = folder / f"{method}-{seed}.pt"
    checkpoint = folder / f"{method}-{seed}.resume.pt"
    ema_path = folder / f"{method}-{seed}.ema.pt"
    if resume and output.is_file() and (not ema_kimg or ema_path.is_file()):
        print("Already complete", method, seed, flush=True)
        return
    torch.manual_seed(seed)
    g = make_generator(arch).to(device)
    ema = copy.deepcopy(g).eval().requires_grad_(False) if ema_kimg else None
    ds = nn.ModuleList(make_discriminator(arch) for _ in range(1 if classic else METHODS[method])).to(device)
    opt_g, opt_d = (torch.optim.Adam(net.parameters(), lr=1e-4, betas=(0., .99))
                    for net in (g, ds))
    rng, peer = [torch.Generator(device=device).manual_seed(seed+i) for i in (11, 22)]
    streams = [torch.Generator(device=device).manual_seed(seed+i) for i in (44, 55)] if views != 'none' else []
    first = 0
    if resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        first = state['next_epoch']
        for name, obj in [('g', g), ('ds', ds), ('opt_g', opt_g), ('opt_d', opt_d)]:
            obj.load_state_dict(state[name])
        if ema is not None:
            ema.load_state_dict(state['ema'])
        rng.set_state(state['rng'])
        peer.set_state(state['peer'])
        for i, stream in enumerate(streams):
            stream.set_state(state['view_rng'][i])
        del state
    step = first * (len(data) // 64)
    start = time.monotonic()
    for epoch in range(first, epochs):
        progress = epoch/epochs
        scale = 4*progress*(1-progress)
        order = torch.randperm(len(data), generator=rng, device=device)
        for ids in order[:len(data)//64*64].view(-1, 64):
            real = data[ids].float()/127.5 - 1
            flip = torch.rand(64, 1, 1, 1, device=device, generator=rng) < .5
            real = torch.where(flip, real.flip(-1), real)
            real += torch.rand(real.shape, device=device, generator=rng)/128
            z = torch.rand(64, 100, device=device, generator=rng)*2-1
            fake = g(z)
            opt_d.zero_grad(set_to_none=True)
            batch = torch.cat((real, fake.detach()))
            logits = view_logits(ds, batch, views, streams)
            if classic:
                loss = classic_d(method, logits[0], ds[0], batch, peer)
            else:
                loss = discriminator_loss(logits, .3*scale, beta*scale, method.split('-')[0],
                                          peer, bounded=bounded, limit=limit, pairs=pairs)
            loss.backward()
            opt_d.step()
            ds.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            fake_scores = view_logits(ds, fake, views, streams)
            if classic:
                # The discriminator changed since the D step. Recompute the
                # real reference for relativistic losses with the new weights.
                reference = ds[0](real) if method in RELATIVE else None
                objective = classic_g(method, fake_scores[0], reference)
            else:
                objective = F.softplus(-fake_scores).mean()
            objective.backward()
            opt_g.step()
            ds.requires_grad_(True)
            step += 1
            if ema is not None:
                update_ema(ema, g, step, ema_kimg)
        values = loss.item(), objective.item()
        if not all(map(math.isfinite, values)):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch+1}")
        print(method, seed, epoch+1, round(time.monotonic()-start, 1), *values, flush=True)
        if resume and (epoch+1) % interval == 0 and epoch+1 < epochs:
            atomic_save(dict(next_epoch=epoch+1, g=g.state_dict(), ds=ds.state_dict(),
                             opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict(),
                             ema=ema.state_dict() if ema is not None else None,
                             view_rng=[stream.get_state() for stream in streams],
                             rng=rng.get_state(), peer=peer.get_state()), checkpoint)
    if ema is not None:
        atomic_save(ema.state_dict(), ema_path)
    atomic_save(g.state_dict(), output)
    checkpoint.unlink(missing_ok=True)


def feature_spread(features):
    """Trace and participation ratio of the sample covariance."""
    cov = features.double().T.cov()
    trace = cov.trace().item()
    return trace, trace**2 / cov.square().sum().item() if trace else 0.


@torch.inference_mode()
def evaluate(data, args):
    from torchvision.utils import save_image
    from pytorch_fid.inception import InceptionV3
    from .mnist import distance
    device = data.device
    feature_net = InceptionV3([3]).eval().to(device)
    def features(x):
        return torch.cat([feature_net(batch)[0].flatten(1) for batch in x.split(64)])
    rng = torch.Generator(device=device).manual_seed(2025)
    ids = torch.randperm(len(data), generator=rng, device=device)[:args.count]
    ref = features(data[ids].float()/255)
    suffix = '.ema' if args.use_ema else ''
    with (args.out/f'scores{suffix}.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['method','seed','epochs','samples','fid'])
        for seed in args.seeds:
            rng.manual_seed(33+seed)
            z = torch.rand(args.count, 100, device=device, generator=rng)*2-1
            for method in args.methods:
                g = make_generator(args.arch).to(device).eval()
                g.load_state_dict(torch.load(args.out/f"{method}-{seed}{suffix}.pt",
                                             map_location=device, weights_only=True))
                images = torch.cat([(g(b)+1)/2 for b in z.split(256)])
                save_image(images[:64], args.out/f"{method}-{seed}{suffix}.png")
                gen = features(images)
                fid = distance(ref, gen)
                if not math.isfinite(fid):
                    raise FloatingPointError('Nonfinite FID')
                if args.diversity:
                    rt, rp = feature_spread(ref)
                    gt, gp = feature_spread(gen)
                    t, r = gt / rt, gp / rp
                    metrics = dict(fid=fid, trace_ratio=t, pr_ratio=r,
                                   collapse=min(t, r) < .10, high_fid=fid >= 150)
                    path = args.out / f"{method}-{seed}{suffix}.diversity.json"
                    path.write_text(json.dumps(metrics, allow_nan=False) + '\n')
                print(method, seed, fid, flush=True)
                w.writerow([method, seed, args.epochs, args.count, fid])
                f.flush()


def load_images(dataset, root):
    from torchvision.datasets import CIFAR10, STL10
    if dataset == 'cifar10':
        raw = CIFAR10(root=root, train=True, download=True).data
        return torch.from_numpy(raw).permute(0, 3, 1, 2).contiguous()
    # Use the official HTTPS endpoint even with older torchvision releases.
    class SecureSTL10(STL10):
        url = STL10.url.replace('http://', 'https://')
    raw = SecureSTL10(root=root, split='train', download=True).data
    return torch.cat([F.interpolate(batch.float(), size=32, mode='bilinear',
                                    align_corners=False, antialias=True).round().byte()
                      for batch in torch.from_numpy(raw).split(256)])


def check_protocol(args):
    identity = dict(architecture=args.arch, dataset=args.dataset, epochs=args.epochs)
    limit = getattr(args, 'limit', False)
    pairs = getattr(args, 'pairs', False)
    if getattr(args, 'bounded', False) or (limit and pairs):
        identity['duel'] = 'bounded4-all-pairs'
    elif limit:
        identity['duel'] = 'bounded4-sampled'
    elif pairs:
        identity['duel'] = 'unbounded-all-pairs'
    if getattr(args, 'beta', .5) != .5:
        identity['beta'] = args.beta
    if getattr(args, 'ema_kimg', 0):
        identity['ema_kimg'] = args.ema_kimg
    if getattr(args, 'views', 'none') != 'none':
        identity['views'] = args.views
    path = args.out/'protocol.json'
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError("Use a different output directory for each training protocol")
    elif any(args.out.glob('*.pt')):
        if not args.evaluate or len(identity) > 3:
            raise ValueError("Unversioned checkpoints only support legacy evaluation")
    elif not args.evaluate:
        path.write_text(json.dumps(identity) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--methods', nargs='+', choices=[*METHODS, *CLASSICS], default=list(METHODS))
    p.add_argument('--seeds', nargs='+', type=int, default=[0])
    p.add_argument('--dataset', choices=['cifar10', 'stl10'], default='cifar10')
    p.add_argument('--arch', choices=['mlp','conv','deep32'])
    p.add_argument('--resume', action='store_true', help='Save state every ten epochs and continue interrupted runs')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--root', default='data')
    p.add_argument('--out', type=Path)
    p.add_argument('--count', type=int, default=5000)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--views', choices=['none', 'shared', 'independent'], default='none',
                   help='Differentiable augmentation for both discriminator and generator steps')
    p.add_argument('--bounded', action='store_true', help='Use bounded duel logits and exact batch marginals')
    p.add_argument('--limit', action='store_true', help='Apply 4 tanh(x/4) to auxiliary student logits')
    p.add_argument('--pairs', action='store_true', help='Average over all ordered peer pairs')
    p.add_argument('--diversity', action='store_true', help='Save feature diversity diagnostics during evaluation')
    p.add_argument('--beta', type=float, default=.5, help='Peak weight of the duel term')
    p.add_argument('--ema-kimg', type=float, default=0., help='Generator EMA half-life in thousands of images (0 disables)')
    p.add_argument('--use-ema', action='store_true', help='Evaluate EMA weights into scores.ema.csv')
    p.add_argument('--evaluate', action='store_true')
    args = p.parse_args()
    if not all(math.isfinite(x) and x >= 0 for x in (args.beta, args.ema_kimg)):
        p.error('Expected finite nonnegative beta and EMA half-life')
    if args.use_ema and not (args.evaluate and args.ema_kimg):
        p.error('--use-ema needs --evaluate and a positive --ema-kimg')
    if args.diversity and not args.evaluate:
        p.error('--diversity requires --evaluate')
    if (args.limit or args.pairs) and set(args.methods) - {'soft-arc', 'hard-arc'}:
        p.error('Use --limit and --pairs with --methods soft-arc or hard-arc')
    if set(args.methods).intersection(CLASSICS) and (
            args.bounded or args.beta != .5 or args.views != 'none'):
        p.error('Classic controls require the base protocol without duel or view options')
    stl = args.dataset == 'stl10'
    args.arch = args.arch or ('deep32' if stl else 'mlp')
    args.out = args.out or Path('runs/stl10' if stl else 'runs/cifar')
    if args.epochs < 1 or not 2 <= args.count <= (5000 if stl else 50000):
        p.error('Invalid epoch or sample count')
    if args.arch in ('conv', 'deep32') and not args.evaluate:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    args.out.mkdir(exist_ok=True, parents=True)
    check_protocol(args)
    data = load_images(args.dataset, args.root).to(args.device)
    if args.evaluate:
        evaluate(data, args)
    else:
        for seed in args.seeds:
            for method in args.methods:
                train(data, method, seed, args.epochs, args.out, args.arch, args.resume,
                      bounded=args.bounded, limit=args.limit, pairs=args.pairs,
                      beta=args.beta, ema_kimg=args.ema_kimg, views=args.views)
