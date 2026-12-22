"""CIFAR-10 experiment using the active MLP in configs/dual/dual_cifar10.yaml."""
import argparse
import csv
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10
from torchvision.utils import save_image

from gan_training.models.dcgan_shallow import Discriminator, Generator
from .benchmark import discriminator_loss

METHODS = {'gan': 1, 'two': 2, 'soft-arc': 2, 'hard-arc': 2}


def make_generator(arch):
    if arch == 'mlp':
        return Generator(1, 'unconditional')
    return nn.Sequential(nn.Unflatten(1, (100, 1, 1)),
                         nn.ConvTranspose2d(100, 256, 4, bias=False),
                         nn.BatchNorm2d(256), nn.ReLU(),
                         nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
                         nn.BatchNorm2d(128), nn.ReLU(),
                         nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
                         nn.BatchNorm2d(64), nn.ReLU(),
                         nn.ConvTranspose2d(64, 3, 4, 2, 1), nn.Tanh())


def make_discriminator(arch):
    if arch == 'mlp':
        return Discriminator(1, 'unconditional')
    return nn.Sequential(nn.Conv2d(3, 64, 4, 2, 1), nn.LeakyReLU(.2),
                         nn.Conv2d(64, 128, 4, 2, 1), nn.LeakyReLU(.2),
                         nn.Conv2d(128, 256, 4, 2, 1), nn.LeakyReLU(.2),
                         nn.Conv2d(256, 1, 4), nn.Flatten())


def train(data, method, seed, epochs, folder, arch):
    device = data.device
    torch.manual_seed(seed)
    g = make_generator(arch).to(device)
    ds = nn.ModuleList(make_discriminator(arch) for _ in range(METHODS[method])).to(device)
    opt_g, opt_d = (torch.optim.Adam(net.parameters(), lr=1e-4, betas=(0., .99))
                    for net in (g, ds))
    rng, peer = [torch.Generator(device=device).manual_seed(seed+i) for i in (11, 22)]
    start = time.monotonic()
    for epoch in range(epochs):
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
            logits = torch.stack([d(batch) for d in ds])
            loss = discriminator_loss(logits, .3*scale, .5*scale, method.split('-')[0], peer)
            loss.backward()
            opt_d.step()
            ds.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            objective = F.softplus(-torch.stack([d(fake) for d in ds])).mean()
            objective.backward()
            opt_g.step()
            ds.requires_grad_(True)
        print(method, seed, epoch+1, round(time.monotonic()-start, 1), loss.item(), objective.item(), flush=True)
    torch.save(g.state_dict(), folder/f"{method}-{seed}.pt")


@torch.inference_mode()
def evaluate(data, args):
    from pytorch_fid.inception import InceptionV3
    from .mnist import distance
    device = data.device
    feature_net = InceptionV3([3]).eval().to(device)
    def features(x):
        return torch.cat([feature_net(batch)[0].flatten(1) for batch in x.split(64)])
    rng = torch.Generator(device=device).manual_seed(2025)
    ids = torch.randperm(len(data), generator=rng, device=device)[:args.count]
    ref = features(data[ids].float()/255)
    with (args.out/'scores.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['method','seed','epochs','samples','fid'])
        for seed in args.seeds:
            rng.manual_seed(33+seed)
            z = torch.rand(args.count, 100, device=device, generator=rng)*2-1
            for method in args.methods:
                g = make_generator(args.arch).to(device).eval()
                g.load_state_dict(torch.load(args.out/f"{method}-{seed}.pt",
                                             map_location=device, weights_only=True))
                images = torch.cat([(g(b)+1)/2 for b in z.split(256)])
                save_image(images[:64], args.out/f"{method}-{seed}.png")
                fid = distance(ref, features(images))
                print(method, seed, fid, flush=True)
                w.writerow([method, seed, args.epochs, args.count, fid])
                f.flush()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--methods', nargs='+', choices=list(METHODS), default=list(METHODS))
    p.add_argument('--seeds', nargs='+', type=int, default=[0])
    p.add_argument('--arch', choices=['mlp','conv'], default='mlp')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--root', default='data')
    p.add_argument('--out', type=Path, default=Path('runs/cifar'))
    p.add_argument('--count', type=int, default=5000)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--evaluate', action='store_true')
    args = p.parse_args()
    if args.epochs < 1 or not 2 <= args.count <= 50000:
        p.error('Invalid epoch or sample count')
    if args.arch == 'conv' and not args.evaluate:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    args.out.mkdir(exist_ok=True, parents=True)
    ds = CIFAR10(root=args.root, train=True, download=True)
    data = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous().to(args.device)
    if args.evaluate:
        evaluate(data, args)
    else:
        for seed in args.seeds:
            for method in args.methods:
                train(data, method, seed, args.epochs, args.out, args.arch)
