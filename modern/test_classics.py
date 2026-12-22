import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from . import classic_report as report, zoo


class ReportTests(unittest.TestCase):
    def test_complete_field_and_rejections(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, method in enumerate(zoo.CLASSICS):
                for seed in range(3):
                    folder = root/f'seed-{seed}'/method
                    folder.mkdir(parents=True)
                    meta = folder/'protocol.json'
                    meta.write_text(json.dumps(report.PROTOCOL))
                    for suffix in ('', '.ema'):
                        path = folder/f'scores{suffix}.csv'
                        value = 50 + 6*i + seed - bool(suffix)
                        score = f'method,seed,epochs,samples,fid\n{method},{seed},250,5000,{value}\n'
                        path.write_text(score)
                        model = folder/f'{method}-{seed}{suffix}.pt'
                        model.write_bytes(b'test')
            table = report.report(root)
            self.assertIn('| Hinge | #1 · 51.00 ± 1.00 | #1 · 51.00 ± 1.00 | #1 · 50.00', table)
            card = root/'report/rank.svg'
            ET.parse(card)
            self.assertEqual(card.read_text().count('class="row-'), 20)
            rows = zoo.index(root/'report/classics.csv', stages=('raw', 'ema'), methods=zoo.CLASSICS)
            for row in rows.values():
                zoo.locate(row, root)
            for bad in (score.splitlines()[0], score.replace('5000','4999'),
                        score.replace(',2,',',0,'), score.replace(f',{value}\n',',nan\n')):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    report.report(root)
            path.write_text(score)
            meta.write_text(json.dumps(dict(report.PROTOCOL, views='shared')))
            with self.assertRaises(ValueError):
                report.report(root)
