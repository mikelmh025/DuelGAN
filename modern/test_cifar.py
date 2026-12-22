import csv
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from .cifar import make_generator, make_discriminator, METHODS, train, atomic_save, check_protocol
from .benchmark import discriminator_loss


class CifarTests(unittest.TestCase):
    def test_update_paths(self):
        for name in ('mlp', 'conv', 'deep32'):
            g = make_generator(name)
            ds = [make_discriminator(name) for _ in range(2)]
            fake = g(torch.rand(3, 100)*2-1)
            self.assertEqual(tuple(fake.shape), (3,3,32,32))
            x = torch.cat([torch.zeros_like(fake),fake.detach()])
            logits = torch.stack([d(x) for d in ds])
            objective = discriminator_loss(logits, .3, .5, 'soft', torch.Generator())
            objective.backward()
            self.assertTrue(all(next(d.parameters()).grad.abs().sum() > 0 for d in ds))
            self.assertIsNone(next(g.parameters()).grad)

    def test_coverage(self):
        with Path(__file__).with_name("cifar.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 24)
        self.assertEqual({(r['architecture'],r['method'],int(r['seed'])) for r in rows},
                         {(a,m,s) for a in ('conv','mlp') for m in METHODS for s in range(3)})
        self.assertTrue(all(r['samples']=='5000' and r['epochs']=='10' for r in rows))

    def test_protocol_mismatch(self):
        with TemporaryDirectory() as d:
            args = SimpleNamespace(out=Path(d), arch='mlp', dataset='cifar10',
                                   epochs=250, evaluate=False)
            check_protocol(args)
            check_protocol(args)
            for attr, value in (('epochs', 10), ('arch', 'deep32'), ('dataset', 'stl10')):
                with self.subTest(attr=attr), self.assertRaises(ValueError):
                    check_protocol(SimpleNamespace(**{**vars(args), attr: value}))

    def test_resume_matches_uninterrupted(self):
        data = torch.arange(64*3*32*32, dtype=torch.uint8).reshape(64, 3, 32, 32)
        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            def run(folder):
                train(data, 'hard-arc', 9, 3, Path(folder), 'mlp', resume=True, interval=1)

            def interrupt(state, path):
                atomic_save(state, path)
                raise InterruptedError

            run(first)
            with patch('modern.cifar.atomic_save', interrupt), self.assertRaises(InterruptedError):
                run(second)
            run(second)
            states = [torch.load(Path(folder)/'hard-arc-9.pt', weights_only=True)
                      for folder in (first, second)]
            torch.testing.assert_close(*states, rtol=0, atol=0)
            self.assertFalse((Path(second)/'hard-arc-9.resume.pt').exists())

    def test_collect_rejects_unpaired_or_mixed_runs(self):
        from modern.collect import collect
        with TemporaryDirectory() as folder:
            paths = []
            for seed in range(3):
                path = Path(folder)/str(seed)
                paths.append(path)
                path.mkdir()
                check_protocol(SimpleNamespace(out=path, dataset='stl10', arch='deep32',
                                               epochs=10, evaluate=False))
                with (path/'scores.csv').open('w') as f:
                    f.write('method,seed,epochs,samples,fid\n')
                    for method in METHODS:
                        f.write(f'{method},{seed},10,5000,100\n')
            self.assertEqual(len(collect(paths)), 12)
            for invalid in (paths[:2], paths+paths[:1]):
                with self.assertRaises(ValueError):
                    collect(invalid)
            protocol = paths[-1]/'protocol.json'
            protocol.write_text(protocol.read_text().replace('deep32', 'mlp'))
            with self.assertRaises(ValueError):
                collect(paths)
