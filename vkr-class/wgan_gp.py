from __future__ import annotations

import torch
from torch import nn


def weights_init(module: nn.Module) -> None:
    classname = module.__class__.__name__

    if classname.find('Conv') != -1:
        if hasattr(module, 'weight') and module.weight is not None:
            std = 0.02 if isinstance(module, nn.ConvTranspose2d) else 0.01
            nn.init.normal_(module.weight.data, 0.0, std)


class ConditionalGenerator(nn.Module):
    """
    Conditional generator for WGAN-GP.
    Supports image_size 64 and 128.
    """

    def __init__(
        self,
        latent_dim: int = 100,
        num_classes: int = 6,
        image_size: int = 64,
        embedding_dim: int = 100,
        ngf: int = 64,
    ) -> None:
        super().__init__()

        if image_size not in (64, 128):
            raise ValueError(
                f'ConditionalGenerator supports only image_size=64 or 128, got {image_size}'
            )

        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.image_size = image_size
        self.embedding_dim = embedding_dim
        self.label_emb = nn.Embedding(num_classes, embedding_dim)

        in_channels = latent_dim + embedding_dim

        if image_size == 64:
            self.net = nn.Sequential(
                nn.ConvTranspose2d(in_channels, ngf * 8, 4, 1, 0, bias=False),
                nn.InstanceNorm2d(ngf * 8, affine=True),
                nn.ReLU(True),

                nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(ngf * 4, affine=True),
                nn.ReLU(True),

                nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(ngf * 2, affine=True),
                nn.ReLU(True),

                nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(ngf, affine=True),
                nn.ReLU(True),

                nn.ConvTranspose2d(ngf, 3, 4, 2, 1, bias=False),
                nn.Tanh(),
            )
        else:
            self.net = nn.Sequential(
                nn.ConvTranspose2d(in_channels, ngf * 16, 4, 1, 0, bias=False),
                nn.InstanceNorm2d(ngf * 16, affine=True),
                nn.ReLU(True),

                nn.ConvTranspose2d(ngf * 16, ngf * 8, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(ngf * 8, affine=True),
                nn.ReLU(True),

                nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(ngf * 4, affine=True),
                nn.ReLU(True),

                nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(ngf * 2, affine=True),
                nn.ReLU(True),

                nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
                nn.InstanceNorm2d(ngf, affine=True),
                nn.ReLU(True),

                nn.ConvTranspose2d(ngf, 3, 4, 2, 1, bias=False),
                nn.Tanh(),
            )

        self.apply(weights_init)

    def forward(
        self,
        z: torch.Tensor,
        labels: torch.Tensor,
        condition_strength: float = 1.0,
    ) -> torch.Tensor:
        label_vec = self.label_emb(labels) * condition_strength
        label_vec = label_vec.unsqueeze(2).unsqueeze(3)
        x = torch.cat([z, label_vec], dim=1)
        return self.net(x)


class ConditionalCritic(nn.Module):
    """
    Conditional critic for WGAN-GP.
    Без Sigmoid и BatchNorm — требование WGAN-GP.
    Supports image_size 64 and 128.
    """

    def __init__(
        self,
        num_classes: int = 6,
        image_size: int = 64,
        ndf: int = 64,
    ) -> None:
        super().__init__()

        if image_size not in (64, 128):
            raise ValueError(
                f'ConditionalCritic supports only image_size=64 or 128, got {image_size}'
            )

        self.num_classes = num_classes
        self.image_size = image_size
        self.label_emb = nn.Embedding(num_classes, image_size * image_size)

        if image_size == 64:
            self.net = nn.Sequential(
                nn.Conv2d(4, ndf, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),

                nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),

                nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),

                nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),

                nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            )
        else:
            self.net = nn.Sequential(
                nn.Conv2d(4, ndf, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),

                nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),

                nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),

                nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),

                nn.Conv2d(ndf * 8, ndf * 16, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True),

                nn.Conv2d(ndf * 16, 1, 4, 1, 0, bias=False),
            )

        self.apply(weights_init)

    def forward(self, img: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = img.shape
        if height != self.image_size or width != self.image_size:
            raise ValueError(
                f'Critic expected {self.image_size}x{self.image_size}, got {height}x{width}'
            )

        label_map = self.label_emb(labels).view(
            batch_size,
            1,
            self.image_size,
            self.image_size,
        )
        x = torch.cat([img, label_map], dim=1)
        return self.net(x).view(-1)