"""Build a fixed-field STL-10 rank card and a local classic checkpoint index."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

from . import board, zoo

PROTOCOL = dict(dataset='stl10', architecture='deep32', epochs=250, ema_kimg=10)


def validate(row, method, seed):
    if (row['method'] != method or int(row['seed']) != seed or int(row['epochs']) != 250
            or int(row['samples']) != 5000 or not math.isfinite(float(row['fid']))
            or float(row['fid']) < 0):
        raise ValueError(f'Unexpected score for {method}, seed {seed}')


def checkpoints(root):
    rows = {}
    for method in zoo.CLASSICS:
        for seed in range(3):
            folder = root/f'seed-{seed}'/method
            if json.loads((folder/'protocol.json').read_text()) != PROTOCOL:
                raise ValueError(f'Unexpected training protocol in {folder}')
            for weights, suffix in [('raw', ''), ('ema', '.ema')]:
                with (folder/f'scores{suffix}.csv').open() as f:
                    row, = csv.DictReader(f)
                validate(row, method, seed)
                path = folder/f'{method}-{seed}{suffix}.pt'
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                rows[weights, method, seed] = dict(
                    stage=weights, method=method, seed=seed, dataset='stl10',
                    architecture='deep32', epochs=250, samples=5000, fid=row['fid'],
                    checkpoint=str(path.relative_to(root)), sha256=sha)
    return rows


def combine(classics):
    original = zoo.index()
    for (_, method, seed), row in original.items():
        validate(row, method, seed)
        if (row['dataset'], row['architecture']) != ('stl10', 'deep32'):
            raise ValueError('Unexpected protocol in the archived results')
    data = board.summarize(original)
    for stage in zoo.STAGES:
        # No peer term to bound in a single-D control. Reuse its raw score.
        weights = 'ema' if stage == 'ema' else 'raw'
        for method in zoo.CLASSICS:
            values = [float(classics[weights, method, seed]['fid']) for seed in range(3)]
            data[stage][method] = dict(values=values, avg=mean(values), sd=stdev(values))
    return data


def markdown(data):
    ranks = board.rankings(data)
    names = {**board.NAMES, **zoo.CLASSIC_NAMES}
    lines = ['# DuelGAN · STL-10 loss comparison', '',
             '![Soft Duel across the same ten methods](rank.svg)', '',
             'Deep32 · 250 epochs · final FID-5k · mean ± sample SD over seeds 0, 1 and 2. '
             'Lower scores rank higher. These are runs in this fork.', '',
             'The six additional controls use identical raw scores in the first two columns. '
             'Only peer training changes in the bounded objective. The original single and '
             'double discriminator controls were rerun. Every method uses EMA in the last column. '
             'WGAN-GP uses one critic update per generator update.', '',
             '| Method | Rebuild | Bounded | EMA | EMA seeds |',
             '| --- | ---: | ---: | ---: | --- |']
    for method in sorted(names, key=ranks['ema'].get):
        cells = [names[method]]
        for stage in zoo.STAGES:
            stats = data[stage][method]
            cells.append(f"#{ranks[stage][method]} · {stats['avg']:.2f} ± {stats['sd']:.2f}")
        cells.append(' / '.join(f'{v:.2f}' for v in data['ema'][method]['values']))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def report(root):
    rows = checkpoints(root)
    data = combine(rows)
    svg = board.rank_card(data)
    table = markdown(data)
    folder = root/'report'
    folder.mkdir(exist_ok=True)
    with (folder/'classics.tmp').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows.values())
    (folder/'classics.tmp').replace(folder/'classics.csv')
    for name, text in [('rank.svg', svg), ('README.md', table)]:
        tmp = folder/(name+'.tmp')
        tmp.write_text(text)
        tmp.replace(folder/name)
    return table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(report(parser.parse_args().root))
