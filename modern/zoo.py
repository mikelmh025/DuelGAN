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


def index(path=INDEX):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    by_key = {(r["stage"], r["method"], int(r["seed"])): r for r in rows}
    keys = {(s, m, i) for s in STAGES for m in METHODS for i in range(3)}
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
    from PIL import Image
    from gan_training.models.dcgan_deep32 import Generator
    model = Generator(1, "unconditional", z_dim=100).eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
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
    p.add_argument("--stage", choices=STAGES, default="ema")
    p.add_argument("--method", choices=METHODS, default="soft-arc")
    p.add_argument("--seed", type=int, choices=range(3), default=0)
    p.add_argument("--noise-seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("runs/sample.png"))
    args = p.parse_args()
    rows = index()
    if args.action == "list":
        print("STL-10 / Deep32 / 250 epochs / FID-5k / three seeds")
        for stage in STAGES:
            for method in METHODS:
                group = [rows[stage, method, i] for i in range(3)]
                vals = [float(r["fid"]) for r in group]
                count = sum((args.root/r["checkpoint"]).is_file() for r in group)
                print(f"{stage:9} {method:9} {mean(vals):6.2f} ± {stdev(vals):6.2f}   {count}/3 local")
    elif args.action == "verify":
        for row in rows.values():
            locate(row, args.root)
        print(f"Verified {len(rows)} generator checkpoints")
    else:
        row = rows[args.stage, args.method, args.seed]
        sample(locate(row, args.root), args.noise_seed, args.out)
        print(args.out)


if __name__ == "__main__":
    main()
