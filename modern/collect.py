"""Validate and merge per-seed RGB benchmark folders into a single CSV."""
import argparse
import csv
import json
import math
from pathlib import Path

METHODS = {'gan', 'two', 'hard-arc', 'soft-arc'}


def collect(folders, *, ema=False, methods=METHODS):
    rows = []
    seen = set()
    first_protocol = None
    for folder in folders:
        protocol = json.loads((folder/'protocol.json').read_text())
        if first_protocol is not None and protocol != first_protocol:
            raise ValueError("Cannot combine different protocols")
        first_protocol = protocol
        if ema and not protocol.get('ema_kimg'):
            raise ValueError("No EMA configured in this protocol")
        with (folder/('scores.ema.csv' if ema else 'scores.csv')).open() as f:
            for row in csv.DictReader(f):
                if (int(row['epochs']) != protocol['epochs'] or not math.isfinite(float(row['fid']))
                        or float(row['fid']) < 0 or int(row['samples']) < 2):
                    raise ValueError(f'Invalid scores in {folder}')
                key = row['method'], int(row['seed'])
                if key in seen:
                    raise ValueError(f'Duplicate {key}')
                seen.add(key)
                item = {**protocol, **row}
                if protocol.get('ema_kimg'):
                    item['weights'] = 'ema' if ema else 'raw'
                rows.append(item)
    if seen != {(m, s) for m in methods for s in range(3)}:
        raise ValueError(f'Expected {len(methods)} methods and three seeds')
    if len({(r['dataset'], r['architecture'], r['epochs'], r['samples']) for r in rows}) != 1:
        raise ValueError('Cannot combine different protocols')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--use-ema', action='store_true', help='Collect scores.ema.csv')
    args = parser.parse_args()
    data = collect(args.folders, ema=args.use_ema)
    temp = args.out.with_suffix('.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    temp.replace(args.out)
