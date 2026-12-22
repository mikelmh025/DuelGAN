"""Render mean and sample standard deviation for each protocol."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def report(path, keys, metrics, prec, seeds=(0, 1, 2)):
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
        if set(rows) != set(map(str, seeds)):
            raise ValueError(f"Expected paired seeds {list(seeds)}")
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

    if (folder/'studies/rgb250.csv').is_file():
        print("\n## RGB at 250 epochs\n")
        report(folder/'studies/rgb250.csv', ['dataset', 'architecture', 'method', 'epochs', 'samples'], ['fid'], 2)

    for split, seeds in [('pilot', range(3)), ('validation', range(3, 8))]:
        path = folder/'studies'/f'{split}.csv'
        if path.is_file():
            print(f"\n## Mixture {split} · 12,000 steps · seeds {seeds.start}–{seeds.stop-1}\n")
            report(path, ['task', 'method', 'duel', 'beta'], ['sliced_w1', 'good'], 4, seeds)

    if (folder/'studies/stl-soft.csv').is_file():
        print("\n## STL-10 soft targets · 250 epochs\n")
        report(folder/'studies/stl-soft.csv', ['method', 'duel', 'weights'], ['fid'], 2)

    if (folder/'studies/cifar-bounded.csv').is_file():
        print("\n## CIFAR-10 convolutional reruns · 250 epochs\n")
        report(folder/'studies/cifar-bounded.csv', ['weights', 'method', 'duel', 'epochs', 'samples'], ['fid'], 2)
