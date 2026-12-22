"""List and sample local STL-10 Deep32 generators from the benchmark."""
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import mean, stdev

INDEX = Path(__file__).with_name("studies") / "models.csv"
BASE = Path("runs/zoo")
METHODS = ("gan", "two", "hard-arc", "soft-arc")
STAGES = ("rebuild", "bounded", "ema")
CLASSIC_NAMES = {"hinge": "Hinge", "lsgan": "LSGAN", "rsgan": "RSGAN",
                 "ragan": "RaGAN", "ralsgan": "RaLSGAN", "wgan-gp": "WGAN-GP"}
CLASSICS = tuple(CLASSIC_NAMES)


def index(path=INDEX, *, stages=STAGES, methods=METHODS):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    by_key = {(r["stage"], r["method"], int(r["seed"])): r for r in rows}
    keys = {(s, m, i) for s in stages for m in methods for i in range(3)}
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Expected a unique entry for every stage, method and training seed")
    return by_key


def locate(row, root):
    path = (root / row["checkpoint"]).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise FileNotFoundError(f"Missing local checkpoint {path}. See modern/studies/README.md")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch for {path}")
    return path


def sample(path, noise_seed, out):
    import torch
    from gan_training.models.dcgan_deep32 import Generator
    model = Generator(1, "unconditional", z_dim=100).eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    save_grid(model, noise_seed, out)


def save_grid(model, noise_seed, out):
    import torch
    from PIL import Image
    with torch.inference_mode():
        z = 2 * torch.rand((64, 100), generator=torch.Generator().manual_seed(noise_seed)) - 1
        batch = model(z)
        if not torch.isfinite(batch).all():
            raise FloatingPointError("Non-finite sample")
        grid = batch.reshape(8, 8, 3, 32, 32).permute(0, 3, 1, 4, 2).reshape(256, 256, 3)
        pixels = ((grid + 1) * 127.5).round().clamp(0, 255).byte()
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels.numpy()).save(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["list", "verify", "sample"], nargs="?", default="list")
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--classics", type=Path, help="Load a classic_report checkpoint index instead")
    p.add_argument("--stage", choices=(*STAGES, "raw"), default="ema")
    p.add_argument("--method", choices=(*METHODS, *CLASSICS))
    p.add_argument("--seed", type=int, choices=range(3), default=0)
    p.add_argument("--noise-seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("runs/sample.png"))
    args = p.parse_args()
    stages, methods = (("raw", "ema"), CLASSICS) if args.classics else (STAGES, METHODS)
    rows = index(args.classics or INDEX, stages=stages, methods=methods)
    if args.action == "list":
        print("STL-10 / Deep32 / 250 epochs / FID-5k / three seeds")
        for stage in stages:
            for method in methods:
                group = [rows[stage, method, i] for i in range(3)]
                vals = [float(r["fid"]) for r in group]
                count = sum((args.root/r["checkpoint"]).is_file() for r in group)
                print(f"{stage:9} {method:9} {mean(vals):6.2f} ± {stdev(vals):6.2f}   {count}/3 local")
    elif args.action == "verify":
        for row in rows.values():
            locate(row, args.root)
        print(f"Verified {len(rows)} generator checkpoints")
    else:
        method = args.method or ("hinge" if args.classics else "soft-arc")
        if args.stage not in stages or method not in methods:
            p.error("Stage or method is not in the selected checkpoint index")
        row = rows[args.stage, method, args.seed]
        sample(locate(row, args.root), args.noise_seed, args.out)
        print(args.out)


if __name__ == "__main__":
    main()
