import csv
from pathlib import Path
import unittest

import torch
from .cifar import make_generator, make_discriminator, METHODS
from .benchmark import discriminator_loss


class CifarTests(unittest.TestCase):
    def test_update_paths(self):
        for name in ('mlp', 'conv'):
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
