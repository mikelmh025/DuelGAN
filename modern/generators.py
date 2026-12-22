"""Shared RGB generator architectures for training and CPU sampling."""
from torch import nn

from gan_training.models import dcgan_deep32
from gan_training.models.dcgan_shallow import Generator


def make_generator(arch):
    if arch == 'deep32':
        return dcgan_deep32.Generator(1, 'unconditional', z_dim=100)
    if arch == 'mlp':
        return Generator(1, 'unconditional')
    return nn.Sequential(nn.Unflatten(1, (100, 1, 1)),
                         nn.ConvTranspose2d(100, 256, 4, bias=False),
                         nn.BatchNorm2d(256), nn.ReLU(),
                         nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
                         nn.BatchNorm2d(128), nn.ReLU(),
                         nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
                         nn.BatchNorm2d(64), nn.ReLU(),
                         nn.ConvTranspose2d(64, 3, 4, 2, 1), nn.Tanh())
