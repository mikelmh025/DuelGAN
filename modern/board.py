"""Regenerate the README graphic and offline benchmark data from the zoo CSV."""
import argparse
import base64
import json
from pathlib import Path
from statistics import mean, stdev

from .zoo import CLASSIC_NAMES, METHODS, STAGES, INDEX, index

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


def rankings(data):
    """Competition ranking by full-precision mean FID, with ties sharing a rank."""
    return {s: {m: 1 + sum(other['avg'] < row['avg'] for other in group.values())
                for m, row in group.items()} for s, group in data.items()}


def rank_card(data):
    """A three-stage rank chart. All card positions come from the measured means."""
    ranks = rankings(data)
    focus = 'soft-arc'
    if any(len(set(r.values())) != len(r) for r in ranks.values()):
        raise ValueError('Handle tied positions explicitly before rendering a rank card')
    a, b, c = [ranks[s][focus] for s in STAGES]
    white, muted, mint, ink = '#f4f7fb', '#a6b8ce', '#70f6c2', '#0d192a'
    names = {**NAMES, **CLASSIC_NAMES}
    methods = tuple(data['rebuild'])
    if any(set(data[s]) != set(methods) for s in STAGES):
        raise ValueError('Every stage needs the same methods')
    count = 'four' if len(methods) == 4 else str(len(methods))
    extra = max(0, (len(methods) - 4) * 74)
    height = 720 + extra
    svg = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="{height}" viewBox="0 0 1280 {height}" role="img" aria-labelledby="rank-title rank-description">
<title id="rank-title">Soft Duel moves from #{a} to #{c} among {count} methods in the DuelGAN STL-10 benchmark</title>
<desc id="rank-description">Ranks by mean FID-5k over three seeds. Soft Duel ranks {a} in the rebuild, {b} with bounded training and {c} with EMA. The original paper is outside this comparison.</desc>
<defs>
<radialGradient id="halo"><stop stop-color="#12514a" stop-opacity=".42"/><stop offset="1" stop-color="#12514a" stop-opacity="0"/></radialGradient>
<linearGradient id="duel-rank-ink"><stop stop-color="#24bca3"/><stop offset="1" stop-color="{mint}"/></linearGradient>
<pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.3" fill="#42536a" opacity=".38"/></pattern>
</defs>
<rect width="1280" height="{height}" fill="{ink}"/>
<ellipse cx="1035" cy="232" rx="468" ry="310" fill="url(#halo)"/>
<rect x="380" y="228" width="516" height="{360+extra}" fill="url(#grid)"/>
<g font-family="Inter, -apple-system, BlinkMacSystemFont, Arial, sans-serif" style="font-variant-numeric:tabular-nums">''']

    def text(x, y, label, size=22, color=white, weight=500, anchor="start", spacing=0):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" letter-spacing="{spacing}" fill="{color}" text-anchor="{anchor}">{label}</text>')

    svg.append('<path d="M48 57h8V44h-8z M61 57h8V36h-8z M74 57h8V28h-8z" fill="#70f6c2"/>')
    text(96, 54, 'DuelGAN', 28, white, 750, spacing=-.6)
    text(237, 53, '/    STL-10', 23, muted, 550)
    text(1232, 52, 'DEEP32    /    250 EPOCHS    /    3 SEEDS', 17, muted, 650, 'end', 1.4)
    text(48, 141, 'Soft Duel', 68, white, 750, spacing=-2.5)
    text(355, 141, f'#{a}  →  #{c}', 68, mint, 750, spacing=-2.5)
    text(1232, 109, f'{count.capitalize()} training methods', 24, white, 650, 'end')
    text(1232, 143, 'Ranked by mean FID-5k ↓', 21, muted, 500, 'end')
    svg.append(f'<path d="M48 177H1232 M48 {615+extra}H1232" stroke="#33465b" stroke-width="1.5"/>')
    text(48, 217, '01    REBUILD', 18, muted, 700, spacing=1.8)
    text(690, 217, '02    BOUNDED', 18, muted, 700, 'middle', 1.8)
    text(907, 217, '03    + GENERATOR EMA', 18, muted, 700, spacing=1.8)

    def y(rank):
        return 278 + round((rank-1) * (273+extra) / (len(methods)-1))

    for method in [m for m in methods if m != focus] + [focus]:
        first, mid, last = [y(ranks[s][method]) for s in STAGES]
        path = (f'M364 {first} C484 {first} 501 {mid} 632 {mid} '
                f'H748 C823 {mid} 820 {last} {879 if method == focus else 909} {last}')
        if method == focus:
            svg.append(f'<path d="{path}" stroke="{ink}" stroke-width="18" fill="none"/>')
            stroke = mint if first == mid == last else 'url(#duel-rank-ink)'
            svg.append(f'<path id="flight" d="{path}" stroke="{stroke}" stroke-width="9" fill="none"/>')
            svg.append(f'<path id="tip" d="M-28 -17 L2 0 L-28 17 L-22 0Z" fill="{mint}" transform="translate(902 {last})"/>')
        else:
            svg.append(f'<path class="trail" d="{path}" stroke="#657b98" stroke-width="3" fill="none"/>')
    for s, x, width in zip(STAGES, (48, 626, 904), (326, 128, 328)):
        svg.append(f'<g id="{s}-cards">')
        for method in sorted(methods, key=ranks[s].get):
            rank = ranks[s][method]
            center = y(rank)
            active = method == focus
            score = f"{data[s][method]['avg']:.2f}"
            bg, stroke, fg = '#17283e', '#324761', '#c2d1e3'
            if active:
                bg, stroke, fg = ('#123d3e', '#52d8ae', mint) if s != 'ema' else (mint, mint, ink)
            if s == 'bounded':
                svg.append(f'<g class="mid-{method}"><rect x="{x}" y="{center-24}" width="{width}" height="48" rx="24" fill="{bg}" stroke="{stroke}" stroke-width="1.5"/>')
                text(x+width//2, center+8, score, 24, fg, 700 if active else 550, 'middle')
            else:
                svg.append(f'<g class="row-{method}"><rect x="{x}" y="{center-34}" width="{width}" height="68" rx="12" fill="{bg}" stroke="{stroke}" stroke-width="1.5"/>')
                text(x+17, center+8, f'#{rank}', 22, fg if active else '#91a7c2', 700)
                text(x+66, center+8, names[method], 23, fg if active else white, 680 if active else 550, spacing=-.45)
                text(x+width-18, center+8, score, 23, fg, 700 if active else 550, 'end')
            svg.append('</g>')
        svg.append('</g>')
    text(48, 657+extra, 'Same generator. Bounded peer logits, exact pair averaging, then generator EMA.', 22, white, 550)
    text(48, 693+extra, 'Final checkpoints in this fork. The ECCV 2022 paper used a different evaluation protocol.', 18, muted, 450)
    text(1232, 693+extra, 'github.com/mikelmh025/DuelGAN', 17, mint, 550, 'end')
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
    motion = (folder/"motion.js").read_text()
    doc = doc.replace('<script src="motion.js"></script>', '<script>' + motion + '</script>')
    doc = doc.replace('href="rank.svg"', 'href="'+uri("image/svg+xml", folder/"rank.svg")+'"')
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
    graphic = rank_card(data)
    (folder/'rank.svg').write_text(graphic)
    page = folder/'index.html'
    before, block = page.read_text().split('<!-- rank:begin -->')
    _, after = block.split('<!-- rank:end -->')
    page.write_text(before + '<!-- rank:begin -->\n' + graphic + '<!-- rank:end -->' + after)
    if args.standalone:
        standalone(folder, args.standalone)


if __name__ == "__main__":
    main()
