from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from .cifar import atomic_save, train
from .objectives import classic_d, classic_g, gradient_penalty
from .zoo import CLASSICS


class ObjectiveTests(unittest.TestCase):
    def test_reference_losses_and_generator_gradients(self):
        pos = torch.tensor([.2, .9])
        neg = torch.tensor([-.1, .5], requires_grad=True)
        def reference(a, b):
            u, v = a - b.mean(), b - a.mean()
            return {
                'hinge': (1 - a).relu().mean() + (1 + b).relu().mean(),
                'lsgan': ((a - 1).square() + b.square()).mean() / 2,
                'rsgan': -F.logsigmoid(a-b).mean(),
                'ragan': -(F.logsigmoid(u) + F.logsigmoid(-v)).mean(),
                'ralsgan': ((u-1).square() + (v+1).square()).mean() / 2,
            }
        expected_d = reference(pos, neg)
        expected_g = {**reference(neg, pos), 'hinge': -neg.mean(), 'wgan-gp': -neg.mean(),
                      'lsgan': (neg-1).square().mean() / 2}
        for method in CLASSICS:
            if method in expected_d:
                d = classic_d(method, torch.cat([pos, neg]), None, None, None)
                torch.testing.assert_close(d, expected_d[method])
            g = classic_g(method, neg, pos)
            torch.testing.assert_close(g, expected_g[method])
            torch.testing.assert_close(torch.autograd.grad(g, neg),
                                       torch.autograd.grad(expected_g[method], neg))

    def test_linear_critic_and_penalty(self):
        critic = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            critic.weight.copy_(torch.tensor([[3., 4.]]))
        batch = torch.eye(2).requires_grad_()
        penalty = gradient_penalty(critic, batch, torch.Generator())
        self.assertEqual(penalty.item(), 16.)
        penalty.backward()
        torch.testing.assert_close(critic.weight.grad, torch.tensor([[4.8, 6.4]]))
        self.assertIsNone(batch.grad)
        loss = classic_d('wgan-gp', critic(batch), critic, batch, torch.Generator())
        self.assertEqual(loss.item(), 161.)

    def test_gp_resume(self):
        data = torch.arange(64*3*32*32, dtype=torch.uint8).reshape(64, 3, 32, 32)
        def run(folder):
            train(data, 'wgan-gp', 1, 2, Path(folder), 'mlp', resume=True, interval=1, ema_kimg=10)
        def interrupt(state, path):
            atomic_save(state, path)
            raise InterruptedError
        with TemporaryDirectory() as a, TemporaryDirectory() as b:
            run(a)
            with patch('modern.cifar.atomic_save', interrupt), self.assertRaises(InterruptedError):
                run(b)
            run(b)
            for suffix in ('', '.ema'):
                states = [torch.load(Path(d)/f'wgan-gp-1{suffix}.pt', weights_only=True) for d in (a,b)]
                torch.testing.assert_close(*states, rtol=0, atol=0)
