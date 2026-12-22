"""Validate and merge per-seed RGB benchmark folders into a single CSV."""
import argparse
import csv
import json
import math
from pathlib import Path

METHODS = {'gan', 'two', 'hard-arc', 'soft-arc'}


def collect(folders):
    rows = []
    seen = set()
    for folder in folders:
        protocol = json.loads((folder/'protocol.json').read_text())
        with (folder/'scores.csv').open() as f:
            for row in csv.DictReader(f):
                if int(row['epochs']) != protocol['epochs'] or not math.isfinite(float(row['fid'])):
                    raise ValueError(f'Invalid scores in {folder}')
                key = row['method'], int(row['seed'])
                if key in seen:
                    raise ValueError(f'Duplicate {key}')
                seen.add(key)
                rows.append({**protocol, **row})
    if seen != {(m, s) for m in METHODS for s in range(3)}:
        raise ValueError('Expected four methods and three seeds')
    if len({(r['dataset'], r['architecture'], r['epochs'], r['samples']) for r in rows}) != 1:
        raise ValueError('Cannot combine different protocols')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    data = collect(args.folders)
    temp = args.out.with_suffix('.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    temp.replace(args.out)
