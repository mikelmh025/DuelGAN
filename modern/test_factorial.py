"""Independent Soft Duel switches and their checkpoint identities."""
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from .benchmark import discriminator_loss
from .cifar import check_protocol, feature_spread


class FactorialTests(unittest.TestCase):
    def test_explicit_reference(self):
        for limit, pairs in itertools.product((False, True), repeat=2):
            with self.subTest(limit=limit, pairs=pairs):
                self.compare(limit, pairs)

    def compare(self, limit, pairs):
        x = torch.linspace(-9., 10., 16, dtype=torch.float64).reshape(2, 8, 1).requires_grad_()
        rng = torch.Generator().manual_seed(42)
        ref_rng = torch.Generator().manual_seed(42)
        actual = discriminator_loss(x, .3, .5, 'soft', rng, limit=limit, pairs=pairs)
        expected = sum(F.softplus(-z[:4]).mean() + F.softplus(z[4:]).mean() for z in x)
        bce = F.binary_cross_entropy_with_logits
        for i in (0, 1):
            u = 4 * (x[i] / 4).tanh() if limit else x[i]
            y = x[1-i].detach().sigmoid()
            if pairs:
                marginal = bce(u.expand(8, 8), y.T.expand(8, 8))
            else:
                left, right = torch.randint(8, (2, 8), generator=ref_rng)
                marginal = bce(u[left], y[right])
            expected = expected + .5 * (bce(u, y) - .3 * marginal)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, x), torch.autograd.grad(expected, x))
        self.assertTrue(torch.equal(rng.get_state(), ref_rng.get_state()))
        if limit and pairs:
            legacy = discriminator_loss(x, .3, .5, 'soft', None, bounded=True)
            torch.testing.assert_close(actual, legacy)

    def test_distinct_protocols_and_alias(self):
        with TemporaryDirectory() as tmp:
            for limit, pairs in itertools.product((False, True), repeat=2):
                out = Path(tmp) / f'{int(limit)}{int(pairs)}'
                out.mkdir()
                args = SimpleNamespace(out=out, arch='deep32', dataset='stl10', epochs=250,
                                       evaluate=False, limit=limit, pairs=pairs)
                check_protocol(args)
                args.limit = not limit
                with self.assertRaises(ValueError):
                    check_protocol(args)
                args.limit, args.pairs = limit, not pairs
                with self.assertRaises(ValueError):
                    check_protocol(args)
            args.limit = args.pairs = False
            args.bounded = True
            check_protocol(args)

    def test_spread(self):
        self.assertEqual(feature_spread(torch.zeros(4, 2)), (0., 0.))
        _, pr = feature_spread(torch.tensor([[1, 0], [0, 1], [-1, 0], [0, -1]]))
        self.assertAlmostEqual(pr, 2.)
