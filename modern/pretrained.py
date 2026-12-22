"""Download and sample the published DuelGAN EMA generators on CPU."""
import argparse
import csv
import hashlib
from pathlib import Path

from .zoo import save_grid

MANIFEST = Path(__file__).with_name("studies") / "generators.csv"
REPO = "https://huggingface.co/mikelmh025/DuelGAN/resolve/b0034f2c39792c8894d5299199804faab16aebed"


def manifest():
    with MANIFEST.open() as f:
        return {(row["model"], int(row["seed"])): row for row in csv.DictReader(f)}


def load_generator(model="stl10-soft", seed=0, cache=None):
    import torch
    from safetensors.torch import load
    from .generators import make_generator

    row = manifest()[model, seed]
    folder = Path(cache) if cache is not None else Path(torch.hub.get_dir()) / "duelgan-v1"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / row["filename"]
    if not path.exists():
        torch.hub.download_url_to_file(f"{REPO}/{path.name}", str(path), hash_prefix=row["sha256"])
    weights = path.read_bytes()
    if hashlib.sha256(weights).hexdigest() != row["sha256"]:
        raise ValueError(f"Unexpected checksum for {path}. Use a fresh cache directory.")
    net = make_generator(row["architecture"])
    net.load_state_dict(load(weights), strict=True)
    return net.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted({key[0] for key in manifest()}), default="stl10-soft")
    parser.add_argument("--seed", choices=range(3), type=int, default=0, help="Training seed")
    parser.add_argument("--noise-seed", type=int, default=42)
    parser.add_argument("--cache", type=Path, help="Optional folder of downloaded SafeTensors files")
    parser.add_argument("--out", type=Path, default=Path("runs/sample.png"))
    args = parser.parse_args()
    save_grid(load_generator(args.model, args.seed, args.cache), args.noise_seed, args.out)
    print(args.out)
