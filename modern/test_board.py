import csv
import json
import re
from pathlib import Path
import tempfile
import unittest

from . import board, views_report, zoo


class BoardTests(unittest.TestCase):
    def test_assets_and_scores(self):
        folder = zoo.INDEX.parent
        rows = zoo.index()
        data = board.summarize(rows)
        self.assertEqual((folder/'board/progress.svg').read_text(), board.chart(data))
        js = (folder/'board/scores.js').read_text()
        self.assertEqual(json.loads(js.removeprefix('const scores = ').strip().rstrip(';')), data)
        for (stage, method, seed), r in rows.items():
            self.assertTrue((folder/'board/samples'/f'{stage}-{method}-{seed}.png').is_file())
            self.assertEqual((r['architecture'],r['dataset'],r['epochs'],r['samples']),
                             ('deep32','stl10','250','5000'))
            self.assertEqual(len(r['sha256']), 64)
        for name in ['rgb250', 'stl-soft']:
            with (folder/f'{name}.csv').open() as f:
                for r in csv.DictReader(f):
                    if r['dataset'] != 'stl10':
                        continue
                    stage = 'rebuild' if name=='rgb250' or r['duel']=='sampled' else (
                            'ema' if r['weights']=='ema' else 'bounded')
                    self.assertEqual(rows[stage, r['method'], int(r['seed'])]['fid'], r['fid'])

    def test_rank_card(self):
        folder = zoo.INDEX.parent/'board'
        data = board.summarize(zoo.index())
        ranks = board.rankings(data)
        self.assertEqual([ranks[s]['soft-arc'] for s in zoo.STAGES], [4, 1, 1])
        for stage in zoo.STAGES:
            self.assertEqual(sorted(ranks[stage].values()), [1, 2, 3, 4])
        svg = board.rank_card(data)
        self.assertEqual(svg, (folder/'rank.svg').read_text())
        html = (folder/'index.html').read_text()
        self.assertIn(svg, html)
        ids = re.findall(r' id="([^"]+)"', html)
        self.assertEqual(len(ids), len(set(ids)))
        data['ema']['hard-arc']['avg'] = data['ema']['soft-arc']['avg']
        self.assertEqual(board.rankings(data)['ema']['hard-arc'], 1)
        with self.assertRaises(ValueError):
            board.rank_card(data)

    def test_report_requires_complete_matching_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for view in ('independent', 'shared'):
                for seed in range(3):
                    for method in ('two', 'soft-arc'):
                        folder = root/view/'stl10-deep32'/f'seed-{seed}'/method
                        folder.mkdir(parents=True)
                        meta = dict(views=view, architecture='deep32', dataset='stl10',
                                    epochs=250, ema_kimg=10, duel='bounded4-all-pairs')
                        (folder/'protocol.json').write_text(json.dumps(meta))
                        for suffix in ('', '.ema'):
                            delta = int(method=='soft-arc') * (1 + int(view=='independent'))
                            score = 60 - delta + seed
                            (folder/f'scores{suffix}.csv').write_text(
                                'method,seed,epochs,samples,fid\n'+f'{method},{seed},250,5000,{score}\n')
            data = views_report.load(root)
            self.assertEqual(len(data), 24)
            self.assertIn('Change in gap | -1.00 | -1.00 | -1.00', views_report.render(data))
            (folder/'protocol.json').write_text(json.dumps({**meta, 'views':'independent'}))
            with self.assertRaises(ValueError):
                views_report.load(root)
            (folder/'protocol.json').write_text(json.dumps(meta))
            (folder/'scores.ema.csv').write_text('method,seed,epochs,samples,fid\n')
            with self.assertRaises(ValueError):
                views_report.load(root)

    def test_reject_modified_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = next(iter(zoo.index().values()))
            root = Path(tmp)
            target = root/row['checkpoint']
            target.parent.mkdir(parents=True)
            target.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                zoo.locate(row, root)
