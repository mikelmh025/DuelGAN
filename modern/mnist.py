"""MNIST and Fashion-MNIST with a separate frozen evaluator for each dataset."""
import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import MNIST, FashionMNIST
from torchvision.utils import save_image
from torchvision.datasets.utils import download_url

from .benchmark import METHODS, discriminator_loss

VARIANTS = [*METHODS, "hard-arc", "soft-arc"]


def classifier(n=1):
    return nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.LeakyReLU(.2),
                         nn.Conv2d(32, 64, 4, 2, 1), nn.LeakyReLU(.2), nn.Flatten(),
                         nn.Linear(64 * 7 * 7, 128), nn.LeakyReLU(.2), nn.Linear(128, n))


def generator():
    return nn.Sequential(nn.Linear(64, 128 * 7 * 7), nn.Unflatten(1, (128, 7, 7)),
                         nn.BatchNorm2d(128), nn.ReLU(), nn.ConvTranspose2d(128, 64, 4, 2, 1),
                         nn.BatchNorm2d(64), nn.ReLU(), nn.ConvTranspose2d(64, 1, 4, 2, 1), nn.Tanh())


def evaluator(x, y):
    torch.manual_seed(2025)
    model = classifier(10).to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    for _ in range(1500):
        ids = torch.randint(len(x), (128,), device=x.device)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x[ids]), y[ids]).backward()
        opt.step()
    return model.eval().requires_grad_(False)


def distance(x, y):
    # Frechet distance between Gaussian fits, using the symmetric sandwich.
    x, y = x.double(), y.double()
    a, b = x.T.cov(), y.T.cov()
    e, u = torch.linalg.eigh(a)
    root = (u * e.clamp_min(0).sqrt()) @ u.T
    cross = torch.linalg.eigvalsh(root @ b @ root).clamp_min(0).sqrt().sum()
    return ((x.mean(0)-y.mean(0)).square().sum() + a.trace() + b.trace() - 2*cross).item()


def train(args, x, method, seed):
    method, _, schedule = method.partition("-")
    torch.manual_seed(seed)
    g = generator().to(x.device)
    ds = nn.ModuleList(classifier() for _ in range(METHODS[method])).to(x.device)
    og, od = (torch.optim.Adam(net.parameters(), lr=.0002, betas=(.5, .999)) for net in (g, ds))
    rng, peer = [torch.Generator(device=x.device).manual_seed(seed+i) for i in (11, 22)]
    for step in range(args.steps):
        real = x[torch.randint(len(x), (128,), generator=rng, device=x.device)]
        fake = g(torch.randn(128, 64, generator=rng, device=x.device))
        batch = torch.cat([real, fake.detach()])
        od.zero_grad(set_to_none=True)
        scores = torch.stack([d(batch) for d in ds])
        progress = step / max(args.steps - 1, 1)
        scale = 4 * progress * (1 - progress) if schedule else 1.
        discriminator_loss(scores, .3 * scale, .5 * scale, method, peer).backward()
        od.step()
        ds.requires_grad_(False)
        og.zero_grad(set_to_none=True)
        F.softplus(-torch.stack([d(fake) for d in ds])).mean().backward()
        og.step()
        ds.requires_grad_(True)
    return g.eval()


@torch.no_grad()
def score(g, model, test_features, seed, stem):
    rng = torch.Generator(device=test_features.device).manual_seed(seed + 33)
    noise = torch.randn(len(test_features), 64, generator=rng, device=test_features.device)
    fake = torch.cat([g(z) for z in noise.split(256)])
    save_image((fake[:64]+1)/2, stem.with_suffix(".png"))
    features = torch.cat([model[:-1](im) for im in fake.split(256)])
    prob = model[-1](features).softmax(1)
    return dict(feature_distance=distance(test_features, features),
                class_tv=(prob.mean(0)-.1).abs().sum().item()/2,
                confidence=prob.amax(1).mean().item())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rescore", action="store_true", help="Evaluate saved generators in --out")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--methods", nargs="+", choices=VARIANTS, default=VARIANTS)
    p.add_argument("--dataset", choices=["mnist", "fashion"], default="mnist")
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    args.out = args.out or Path("runs") / args.dataset
    dataset = FashionMNIST if args.dataset == "fashion" else MNIST
    if args.steps < 1:
        p.error("Expected positive step count")
    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=True, parents=True)
    manifest = args.out / "dataset.txt"
    if manifest.exists() and manifest.read_text().strip() != args.dataset:
        p.error("Choose a separate --out for each dataset")
    if not manifest.exists() and any(args.out.glob("*.pt")) and args.dataset != "mnist":
        p.error("Choose a fresh directory for Fashion-MNIST")
    manifest.write_text(args.dataset + "\n")

    if args.dataset == "fashion":
        # Older torchvision versions only ship an HTTP mirror.
        raw = args.root / "FashionMNIST" / "raw"
        for filename, digest in FashionMNIST.resources:
            if not (raw / filename.removesuffix(".gz")).exists():
                download_url("https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/"
                             "master/data/fashion/" + filename, str(raw), md5=digest)

    def data(train):
        ds = dataset(args.root, train=train, download=True)
        return ds.data[:, None].to(args.device).float()/127.5-1, ds.targets.to(args.device)
    x, y = data(True)
    test, labels = data(False)
    evaluator_path = args.out/"classifier.pt"
    if args.rescore and evaluator_path.exists():
        model = classifier(10).to(x.device)
        model.load_state_dict(torch.load(evaluator_path, map_location=x.device, weights_only=True))
        model.eval().requires_grad_(False)
    else:
        model = evaluator(x, y)
        torch.save(model.state_dict(), evaluator_path)
    features = torch.cat([model[:-1](im) for im in test.split(256)])
    accuracy = (model[-1](features).argmax(1) == labels).float().mean().item()
    print("Classifier test accuracy", accuracy, flush=True)
    with (args.out/"metrics.csv").open("w", newline="") as f:
        writer = None
        for seed in args.seeds:
            for method in args.methods:
                if args.rescore:
                    g = generator().to(x.device)
                    state = torch.load(args.out/f"{method}-{seed}.pt", map_location=x.device,
                                       weights_only=True)
                    g.load_state_dict(state)
                    g.eval()
                else:
                    g = train(args, x, method, seed)
                    torch.save(g.state_dict(), args.out/f"{method}-{seed}.pt")
                row = dict(method=method, seed=seed, steps=args.steps, accuracy=accuracy,
                           **score(g, model, features, seed, args.out/f"{method}-{seed}"))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(row, flush=True)


if __name__ == "__main__":
    main()
