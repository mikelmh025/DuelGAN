"""Check the public generator catalog against the recorded per-seed results."""
import csv
import unittest

from .pretrained import MANIFEST, manifest
from .zoo import index


class PublishedTests(unittest.TestCase):
    def test_release(self):
        catalog = manifest()
        expected = {}
        for (stage, method, seed), row in index().items():
            if stage == 'ema' and method.endswith('-arc'):
                key = ('stl10-' + method.split('-')[0], seed)
                expected[key] = row['fid']
                self.assertEqual(catalog[key]['source_sha256'], row['sha256'])
        for filename in ['views.csv', 'cifar-bounded.csv']:
            with (MANIFEST.parent / filename).open() as f:
                for row in csv.DictReader(f):
                    if row['weights'] != 'ema' or not row['method'].endswith('-arc'):
                        continue
                    name = ('stl10-soft-' + row['views'] if 'views' in row
                            else 'cifar10-' + row['method'].split('-')[0])
                    expected[name, int(row['seed'])] = row['fid']
        self.assertEqual(len(expected), 18)
        self.assertEqual({key: row['fid'] for key, row in catalog.items()}, expected)
        self.assertEqual(len({r['sha256'] for r in catalog.values()}), 18)
        for (name, seed), row in catalog.items():
            self.assertEqual(row['filename'], f'{name}-{seed}.safetensors')
            self.assertEqual(row['architecture'], 'deep32' if name.startswith('stl10') else 'conv')
            for field in ('sha256', 'source_sha256'):
                self.assertRegex(row[field], '^[a-f0-9]{64}$')
