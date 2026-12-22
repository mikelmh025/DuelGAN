"""Regenerate the README graphic and offline benchmark data from the zoo CSV."""
import argparse
import base64
import json
from pathlib import Path
from statistics import mean, stdev

from .zoo import METHODS, STAGES, INDEX, index

NAMES = {"gan": "Single D", "two": "Two, no duel", "hard-arc": "Hard Duel", "soft-arc": "Soft Duel"}
STAGE_NAMES = ["Rebuild", "Bounded", "+ EMA"]


def summarize(rows):
    data = {}
    for stage in STAGES:
        data[stage] = {}
        for method in METHODS:
            values = [float(rows[stage, method, i]["fid"]) for i in range(3)]
            data[stage][method] = dict(values=values, avg=round(mean(values), 10), sd=round(stdev(values), 10))
    return data


def chart(data):
    ink, teal, gray, gold = "#122f36", "#007567", "#4f6971", "#bb5926"
    svg = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 450" width="1160" height="450" role="img" aria-labelledby="title desc">
<title id="title">DuelGAN on STL-10 at 250 epochs</title>
<desc id="desc">Lower FID is plotted higher. The left panel tracks Soft Duel from the reconstruction to bounded training and EMA. The right panel shows the individual runs of all four EMA methods.</desc>
<defs><linearGradient id="fill" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#19a18a" stop-opacity=".16"/><stop offset="1" stop-color="#19a18a" stop-opacity=".01"/></linearGradient></defs>
<rect width="1160" height="450" rx="18" fill="#f6f9f8"/>
<g font-family="Inter, -apple-system, BlinkMacSystemFont, Arial, sans-serif" style="font-variant-numeric:tabular-nums">''']

    def label(x, y, value, size=16, color=ink, weight=500, align="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{value}</text>')

    def line(x, y, x2, y2, color="#d5e1df", width=1):
        svg.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')

    def point(x, y, r, color):
        svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" stroke="#f6f9f8" stroke-width="2"/>')

    label(34, 39, "STL-10    /    DEEP32    /    250 EPOCHS", 15, teal, 700)
    label(1126, 39, "FID-5k    ·    Lower is better    ·    3 seeds", 16, gray, 500, "end")
    line(34, 60, 1126, 60)
    label(34, 103, "Soft Duel across versions", 26, ink, 700)
    label(639, 103, "Final scores with EMA", 26, ink, 700)
    line(607, 87, 607, 386)
    def y(v):
        return round(147 + (v-40) * 1.24, 2)
    for tick in (40, 80, 120, 160, 200):
        if tick != 40:
            line(80, y(tick), 563, y(tick))
        label(64, y(tick)+5, tick, 14, gray, 500, "end")
    xs = [136, 329, 503]
    vals = [data[s]["soft-arc"]["avg"] for s in STAGES]
    coords = ' '.join(f'{x},{y(v)}' for x,v in zip(xs, vals))
    svg.append(f'<polygon points="{coords} 503,346 136,346" fill="url(#fill)"/>')
    svg.append(f'<polyline points="{coords}" stroke="{teal}" stroke-width="4" stroke-linejoin="round" fill="none"/>')
    for i,(x, value) in enumerate(zip(xs, vals)):
        col = teal if i else gold
        point(x, y(value), 8, col)
        label(x if i else x-15, y(value)-(17 if i else 23), f"{value:.2f}", 23, col, 700, "middle")
        label(x, 378, STAGE_NAMES[i], 17, gray, 600, "middle")
    def pos(v):
        return round(810 + (v-52)*12, 2)
    for tick in (52, 56, 60, 64, 68):
        line(pos(tick), 145, pos(tick), 345)
        label(pos(tick), 378, tick, 14, gray, 500, "middle")
    label(1124, 139, "Mean", 14, gray, 500, "end")
    for i, (method, stats) in enumerate(sorted(data['ema'].items(), key=lambda a: a[1]['avg'])):
        cy = 169 + 51*i
        col = teal if i == 0 else gray
        label(640, cy+6, str(i+1).zfill(2), 14, col, 600)
        label(675, cy+6, NAMES[method], 17, col, 650 if not i else 500)
        points = stats["values"]
        line(pos(min(points)), cy, pos(max(points)), cy, col, 2)
        for v in points:
            # Offset close markers so that all three runs remain visible.
            offset = sum(6 if v > u else -6 for u in points if 0 < abs(v-u) < .86)
            point(pos(v), cy + offset, 5.7, col)
        label(1124, cy+6, f"{stats['avg']:.2f}", 20, col, 700, "end")
    line(34, 398, 1126, 398)
    label(34, 430, "Rebuild = sampled soft loss in this fork. The ECCV paper used a different protocol.", 15, gray)
    label(1126, 430, "Each dot at right is one run.", 15, gray, 500, "end")
    return '\n'.join(svg+['</g></svg>'])+'\n'


def standalone(folder, out):
    """Bundle the scorecard, images and downloadable CSV for offline sharing."""
    def uri(mime, path):
        return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")

    pics = {f"samples/{s}-{m}-{i}.png": uri("image/png", folder/"samples"/f"{s}-{m}-{i}.png")
            for s in STAGES for m in METHODS for i in range(3)}
    doc = (folder/"index.html").read_text()
    js = (folder/"scores.js").read_text()
    doc = doc.replace('<script src="scores.js"></script>',
                      '<script>' + js + 'window.embedded = ' + json.dumps(pics) + ';</script>')
    doc = doc.replace('href="../models.csv"', f'href="{uri("text/csv", INDEX)}"')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--standalone", type=Path, help="Also export a single portable HTML file")
    args = p.parse_args()
    folder = INDEX.parent/'board'
    folder.mkdir(exist_ok=True)
    data = summarize(index())
    (folder/'scores.js').write_text('const scores = '+json.dumps(data, indent=2)+';\n')
    (folder/'progress.svg').write_text(chart(data))
    if args.standalone:
        standalone(folder, args.standalone)


if __name__ == "__main__":
    main()
