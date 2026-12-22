"""Draw seed-zero generation samples for the two synthetic tasks."""
import argparse
from pathlib import Path

import torch
from .benchmark import mixture, network


@torch.no_grad()
def plot(folder, output):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 540" width="1000" height="540">',
           '<rect width="100%" height="100%" fill="#f8faf9"/>',
           '<g fill="#153932" font-family="sans-serif" text-anchor="middle" font-size="19">']
    for j, (method, title) in enumerate([("gan", "One discriminator"), ("two", "Two · no duel"),
                                          ("hard", "Duel · hard targets"), ("soft", "Duel · soft targets")]):
        x = 145 + j * 239
        svg.append(f'<text x="{x}" y="34">{title}</text>')
        for i, task in enumerate(("ring", "grid")):
            y = 163 + i * 237
            svg.append(f'<rect x="{x-110}" y="{y-110}" width="220" height="220" fill="white" stroke="#dce7e4"/>')
            if j == 0:
                svg.append(f'<text transform="translate(23 {y}) rotate(-90)">{task.upper()}</text>')
            net = network(2, 2)
            net.load_state_dict(torch.load(folder/f"{task}-{method}-0.pt", map_location="cpu", weights_only=True))
            noise = torch.randn(10000, 2, generator=torch.Generator().manual_seed(33))
            scale = (34 if task == "ring" else 20)
            for a, b in net(noise)[:512].tolist():
                if max(abs(a), abs(b))*scale < 109:
                    svg.append(f'<circle cx="{x+a*scale:.1f}" cy="{y-b*scale:.1f}" r="1.6" fill="#087e82" opacity=".55"/>')
            for a, b in mixture(task, "cpu")[0].tolist():
                svg.append(f'<circle cx="{x+a*scale:.1f}" cy="{y-b*scale:.1f}" r="4" fill="none" stroke="#d55723" stroke-width="1.8"/>')
    svg.append('</g></svg>')
    output.write_text('\n'.join(svg)+'\n')


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, default=Path("samples.svg"))
    args = p.parse_args()
    plot(args.folder, args.out)
