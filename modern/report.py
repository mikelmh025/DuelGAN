"""Render mean and sample standard deviation for each protocol."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def report(path, keys, metrics, prec):
    by = defaultdict(dict)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            group = tuple(row[key] for key in keys)
            if row['seed'] in by[group]:
                raise ValueError("Repeated seed in " + str(group))
            by[group][row['seed']] = row
    print('| ' + ' | '.join(keys+metrics) + ' |')
    print('|' + ' --- |'*len(keys) + ' ---: |'*len(metrics))
    for group, rows in sorted(by.items()):
        if set(rows) != {'0', '1', '2'}:
            raise ValueError("Expected three paired seeds")
        cells = list(group)
        for field in metrics:
            x = [float(row[field]) for row in rows.values()]
            cells.append(f"{mean(x):.{prec}f} ± {stdev(x):.{prec}f}")
        print('| ' + ' | '.join(cells) + ' |')


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    print("## Gaussian mixtures\n")
    report(folder/'mixtures.csv', ['task', 'steps', 'method'],
           ['modes', 'good', 'kl', 'symmetric_kl', 'sliced_w1'], 4)
    print("\n## MNIST\n")
    report(folder/'mnist.csv', ['steps', 'method'],
           ['feature_distance', 'class_tv', 'confidence'], 3)
    if (folder/'fashion.csv').is_file():
        print("\n## Fashion-MNIST\n")
        report(folder/'fashion.csv', ['steps', 'method'],
               ['feature_distance', 'class_tv', 'confidence'], 3)
    print("\n## CIFAR-10\n")
    report(folder/'cifar.csv', ['architecture', 'method', 'epochs', 'samples'], ['fid'], 2)
    if (folder/'stl10.csv').is_file():
        print("\n## STL-10\n")
        report(folder/'stl10.csv', ['architecture', 'method', 'epochs', 'samples'], ['fid'], 2)
