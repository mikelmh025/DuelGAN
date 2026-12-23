"""Summarize the published scores or the output of run.sh."""
import csv
import json
import math
from pathlib import Path
import statistics
import sys

CELLS = ('00', '10', '01', '11')


def collect(root):
    for cell in CELLS:
        for seed in range(3):
            folder = root / cell / f'seed-{seed}'
            protocol = dict(dataset='stl10', architecture='deep32', epochs=250, ema_kimg=10)
            if cell != '00':
                protocol['duel'] = {'10': 'bounded4-sampled', '01': 'unbounded-all-pairs',
                                    '11': 'bounded4-all-pairs'}[cell]
            if json.loads((folder / 'protocol.json').read_text()) != protocol:
                raise ValueError(f'Protocol mismatch in {folder}')
            for weights, suffix in [('raw', ''), ('ema', '.ema')]:
                stem = f'soft-arc-{seed}{suffix}'
                metrics = json.loads((folder / f'{stem}.diversity.json').read_text())
                with (folder / f'scores{suffix}.csv').open() as f:
                    row, = csv.DictReader(f)
                if (row['method'], row['seed'], row['epochs'], row['samples'], float(row['fid'])) != (
                        'soft-arc', str(seed), '250', '5000', metrics['fid']):
                    raise ValueError(f'Inconsistent scores in {folder}')
                if metrics.get('seed', seed) != seed or metrics.get('weight', suffix or 'raw') != (suffix or 'raw'):
                    raise ValueError(f'Inconsistent diagnostics in {folder}')
                yield dict(cell=cell, seed=seed, weights=weights, fid=metrics['fid'],
                           trace_ratio=metrics['trace_ratio'], pr_ratio=metrics['pr_ratio'])


def summarize(rows):
    scores = {}
    flags = {}
    for row in rows:
        key = row['weights'], row['cell'], int(row['seed'])
        f, t, r = (float(row[k]) for k in ('fid', 'trace_ratio', 'pr_ratio'))
        if key in scores or not all(math.isfinite(v) and v >= 0 for v in (f, t, r)):
            raise ValueError(f'Invalid or duplicate observation {key}')
        scores[key], flags[key] = f, min(t, r) < .10
    if len(scores) != 24:
        raise ValueError('Expected 12 training runs with both raw and EMA scores')
    for w in ('raw', 'ema'):
        print(f'{w:>5}      seed0   seed1   seed2    mean      SD   median  flagged')
        for cell in CELLS:
            vals = [scores[w, cell, s] for s in range(3)]
            count = sum(flags[w, cell, s] for s in range(3))
            stats = [statistics.mean(vals), statistics.stdev(vals), statistics.median(vals)]
            print(f'   {cell}   ' + ''.join(f'{v:8.2f}' for v in vals + stats) + f'    {count}/3')
        effects = []
        for s in range(3):
            a, b, c, d = [scores[w, cell, s] for cell in CELLS]
            effects.append(((b-a+d-c)/2, (c-a+d-b)/2, d-c-b+a, d-b))
        for name, vals in zip(('Limit', 'Pairs', 'Interaction', 'Pairs given limit'), zip(*effects)):
            print(f'{name:>20}  {statistics.mean(vals):+7.2f}   by seed', *(f'{x:+.2f}' for x in vals))


if __name__ == '__main__':
    if len(sys.argv) == 1:
        with Path(__file__).with_name('scores.csv').open() as source:
            summarize(csv.DictReader(source))
    else:
        summarize(collect(Path(sys.argv[1])))
