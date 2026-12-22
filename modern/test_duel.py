import unittest
from types import SimpleNamespace

import torch
from torch import nn

from modern.benchmark import duel, metrics, mixture, run
from gan_training.train import Trainer


class Tests(unittest.TestCase):
    def test_student_only(self):
        student = torch.tensor([0., 1.], requires_grad=True)
        teacher = torch.tensor([-3., 4.], requires_grad=True)
        duel(student, teacher, [0,1], [1,0], .3).backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(student.grad[0] > 0 > student.grad[1])

    def test_both_legacy_paths_use_duel_gradient(self):
        def update(beta, index):
            torch.manual_seed(4)
            g, d1, d2 = nn.Linear(2, 2), nn.Linear(2, 1), nn.Linear(2, 1)
            opt = [torch.optim.SGD(m.parameters(), lr=.1) for m in (g, d1, d2)]
            loader = torch.utils.data.DataLoader(torch.zeros(2))
            tr = Trainer(g, d1, d2, *opt, 'standard', 'real_fake', .01, loader,
                         torch.FloatTensor, 2, .3, beta)
            real = torch.randn(9, 1, 1, 2)
            before = real.clone()
            step = [tr.discriminator1_trainstep, tr.discriminator2_trainstep][index]
            step(real, torch.randn_like(real))
            torch.testing.assert_close(before, real)
            self.assertIsNone([d2, d1][index].weight.grad)
            return [d1, d2][index].weight.detach()
        for i in (0, 1):
            self.assertFalse(torch.equal(update(0, i), update(.5, i)))

    def test_reference_distribution(self):
        for task, count in [('ring', 8), ('grid', 25)]:
            c, s = mixture(task, 'cpu')
            stats = metrics(c, c, c, s)
            self.assertEqual(stats['modes'], count)
            self.assertEqual(stats['good'], 1)
            for k in ('kl', 'symmetric_kl', 'sliced_w1'):
                self.assertAlmostEqual(stats[k], 0, places=6)

    def test_paired_control(self):
        args = SimpleNamespace(device='cpu', steps=4, batch=17, alpha=.3,
                               beta=0., lr=.0002, save=False)
        two = run(args, 'ring', 'two', 0)
        hard = run(args, 'ring', 'hard', 0)
        self.assertEqual(two['sliced_w1'], hard['sliced_w1'])
