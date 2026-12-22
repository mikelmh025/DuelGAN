"""Compare matched two-discriminator runs across augmentation policies."""
import argparse
import csv
from io import StringIO
from pathlib import Path
from statistics import mean, stdev

from .collect import collect

METHODS = ('two', 'soft-arc')
SEEDS = range(3)


def load(root):
    scores = {}
    for view in ('independent', 'shared'):
        folders = [root/view/'stl10-deep32'/f'seed-{s}'/m for s in SEEDS for m in METHODS]
        for ema in (False, True):
            rows = collect(folders, ema=ema, methods=METHODS)
            for r in rows:
                if (r.get('views') != view or r.get('duel') != 'bounded4-all-pairs' or
                    r['architecture'] != 'deep32' or r['dataset'] != 'stl10' or
                    int(r['epochs']) != 250 or int(r['samples']) != 5000 or
                    r.get('ema_kimg') != 10 or r.get('beta', .5) != .5):
                    raise ValueError(f'Unexpected training protocol in {view}')
                scores[view, r['weights'], r['method'], int(r['seed'])] = float(r['fid'])
    return scores


def render(scores):
    out = StringIO()
    print('# STL-10 · Augmented views\n', file=out)
    print('Deep32, 250 epochs, FID on 5,000 samples. Lower is better. '
          'Each difference uses equal training seeds. Negative gaps favor Soft Duel.\n', file=out)
    for weight in ('ema', 'raw'):
        print(f'## {weight.upper()}\n', file=out)
        print('| Views | Method | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |', file=out)
        print('| --- | --- | ---: | ---: | ---: | ---: |', file=out)

        def line(view, label, values):
            cells = [f'{value:.2f}' for value in values]
            cells += [f'{mean(values):.2f} ± {stdev(values):.2f}']
            print('| ' + ' | '.join([view, label] + cells) + ' |', file=out)

        effects = {}
        for view in ('independent', 'shared'):
            control, peer = [[scores[view, weight, m, s] for s in SEEDS] for m in METHODS]
            effects[view] = [a-b for a,b in zip(peer, control)]
            line(view, 'Two, no duel', control)
            line(view, 'Soft Duel', peer)
            line(view, 'Duel gap', effects[view])
        line('Independent − shared', 'Change in gap',
             [a-b for a,b in zip(effects['independent'], effects['shared'])])
        print(file=out)
    return out.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    args = p.parse_args()
    scores = load(args.root)
    md = render(scores)
    path = args.root/'views.csv'
    with path.with_suffix('.tmp').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['views', 'weights', 'method', 'seed', 'fid'])
        writer.writerows([*k, v] for k, v in sorted(scores.items()))
    path.with_suffix('.tmp').replace(path)
    dest = args.root/'comparison.md'
    dest.with_suffix('.tmp').write_text(md)
    dest.with_suffix('.tmp').replace(dest)
    print(md)


if __name__ == '__main__':
    main()
