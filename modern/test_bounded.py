"""Properties of the optional bounded peer objective and generator averaging."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from .benchmark import bounded_duel, discriminator_loss, run
from .cifar import atomic_save, check_protocol, train
from .collect import collect


class BoundedTests(unittest.TestCase):
    def test_integrated_loss_and_gradient_match_all_pairs(self):
        for soft in (False, True):
            x = torch.tensor([[1., -2., 3., -1.], [-1., 2., 0., 4.]],
                             requires_grad=True).unsqueeze(-1)
            got = bounded_duel(x, .3, soft)
            expected = 0.
            for i in (0, 1):
                logits = 4 * (x[i] / 4).tanh()
                teacher = x[1-i].detach()
                y = teacher.sigmoid() if soft else (teacher > 0).float()
                bce = F.binary_cross_entropy_with_logits
                all_pairs = bce(logits.expand(4, 4), y.T.expand(4, 4))
                expected += bce(logits, y) - .3 * all_pairs
            torch.testing.assert_close(got, expected)
            torch.testing.assert_close(torch.autograd.grad(got, x), torch.autograd.grad(expected, x))

    def test_extreme_logits_and_unmodified_gan_path(self):
        scores = torch.tensor([[1e6, 1e6, -1e6, -1e6]] * 2, requires_grad=True).unsqueeze(-1)
        for soft in (False, True):
            aux = bounded_duel(scores, .3, soft)
            self.assertLess(abs(aux.item()), 9.)
            self.assertTrue(torch.isfinite(torch.autograd.grad(aux, scores)[0]).all())
        # Wrong predictions must still get the full adversarial gradient.
        wrong = -scores
        loss = discriminator_loss(wrong, .3, .5, 'soft', None, bounded=True)
        self.assertGreater(loss.item(), 3.9e6)
        self.assertTrue(torch.autograd.grad(loss, wrong)[0].abs().min() > .49)

    def test_training_paths_use_bounded_loss(self):
        args = SimpleNamespace(device='cpu', steps=2, batch=16, alpha=.3, beta=.5,
                               lr=.0002, bounded=True, save=False)
        with patch('modern.benchmark.bounded_duel', wraps=bounded_duel) as peer:
            run(args, 'ring', 'hard', 1)
            self.assertEqual(peer.call_count, 2)
            with TemporaryDirectory() as folder:
                data = torch.zeros(64, 3, 32, 32, dtype=torch.uint8)
                train(data, 'soft-arc', 1, 2, Path(folder), 'mlp', bounded=True)
            self.assertEqual(peer.call_count, 4)

    def test_zero_beta_matches_control(self):
        x = torch.randn(2, 8, 1, requires_grad=True)
        a = discriminator_loss(x, .3, 0., 'soft', None, bounded=True)
        b = discriminator_loss(x, .3, .5, 'two', None)
        torch.testing.assert_close(torch.autograd.grad(a, x), torch.autograd.grad(b, x))

    def test_ema_resume_and_no_effect_on_raw_weights(self):
        data = torch.arange(64*3*32*32, dtype=torch.uint8).reshape(64, 3, 32, 32)
        with TemporaryDirectory() as folder:
            outputs = [Path(folder)/n for n in ('full', 'resume', 'raw')]
            for path in outputs:
                path.mkdir()

            def run(path):
                train(data, 'soft-arc', 2, 4, path, 'conv', resume=True, interval=2,
                      bounded=True, ema_kimg=0 if path == outputs[2] else 10)

            def interrupt(state, path):
                atomic_save(state, path)
                raise InterruptedError

            with patch('modern.cifar.atomic_save', interrupt), self.assertRaises(InterruptedError):
                run(outputs[1])
            for path in outputs:
                run(path)
            for suffix in ('.pt', '.ema.pt'):
                states = [torch.load(p/('soft-arc-2'+suffix), weights_only=True)
                          for p in outputs if suffix == '.pt' or p != outputs[2]]
                for state in states[1:]:
                    torch.testing.assert_close(states[0], state, rtol=0, atol=0)
                if suffix == '.pt':
                    raw = states[0]
            self.assertFalse(torch.equal(raw['1.weight'], states[0]['1.weight']))
            self.assertEqual(states[0]['2.num_batches_tracked'].item(), 4)

    def test_protocol_and_collection(self):
        with TemporaryDirectory() as folder:
            base = dict(out=Path(folder), arch='conv', dataset='cifar10', epochs=250,
                        bounded=True, ema_kimg=10, beta=.5, evaluate=False)
            check_protocol(SimpleNamespace(**base))
            for changes in (dict(bounded=False), dict(beta=.25), dict(ema_kimg=0)):
                with self.assertRaises(ValueError):
                    check_protocol(SimpleNamespace(**{**base, **changes}))
            for ema in (False, True):
                file = Path(folder)/('scores.ema.csv' if ema else 'scores.csv')
                with file.open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['method','seed','epochs','samples','fid'])
                    for m in ('gan', 'two', 'hard-arc', 'soft-arc'):
                        for seed in range(3):
                            writer.writerow([m, seed, 250, 5000, 50 if ema else 60])
                rows = collect([Path(folder)], ema=ema)
                self.assertEqual({r['weights'] for r in rows}, {'ema' if ema else 'raw'})
                self.assertEqual({r['fid'] for r in rows}, {'50' if ema else '60'})


class ViewTests(unittest.TestCase):
    def test_paired_streams_and_generator_gradients(self):
        from .cifar import view_logits
        x = torch.randn(8, 3, 32, 32, requires_grad=True)
        ds = [torch.nn.Identity(), torch.nn.Identity()]
        def draw(mode):
            return view_logits(ds, x, mode, [torch.Generator().manual_seed(i) for i in (44, 55)])
        shared, cross = draw('shared'), draw('independent')
        torch.testing.assert_close(draw('none'), torch.stack([x, x]))
        torch.testing.assert_close(shared[0], shared[1])
        torch.testing.assert_close(shared[0], cross[0])
        self.assertFalse(torch.equal(cross[0], cross[1]))
        self.assertTrue((torch.autograd.grad(cross.sum(), x)[0].flatten(1).sum(1) > 0).all())
        # Distinct brightness offsets never change the order of these constant images.
        ids = torch.arange(8).view(-1, 1, 1, 1) * 2. - 7.
        for view in view_logits(ds, ids.expand_as(x), 'independent',
                                [torch.Generator().manual_seed(i) for i in (44, 55)]):
            self.assertTrue(torch.equal(view[:, 0, 0, 0].sign(), ids.flatten().sign()))

    def test_view_resume(self):
        with TemporaryDirectory() as folder:
            a, b = Path(folder)/'a', Path(folder)/'b'
            a.mkdir()
            b.mkdir()
            def run(path):
                train(torch.zeros(64, 3, 32, 32, dtype=torch.uint8), 'soft-arc', 1, 3, path,
                      'conv', resume=True, interval=1, bounded=True, views='independent', ema_kimg=10)
            def stop(state, path):
                atomic_save(state, path)
                raise InterruptedError
            run(a)
            with patch('modern.cifar.atomic_save', stop), self.assertRaises(InterruptedError):
                run(b)
            run(b)
            for name in ('soft-arc-1.pt', 'soft-arc-1.ema.pt'):
                torch.testing.assert_close(torch.load(a/name, weights_only=True),
                                           torch.load(b/name, weights_only=True), atol=0, rtol=0)
