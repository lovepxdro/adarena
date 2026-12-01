"""E9: discriminator for a conditional perturbation GAN in feature space.

The generator is injected (e.g. the E5 A1). The real distribution is
unmodified DDoS training features. No network traffic is generated here.
"""
from __future__ import annotations

import torch
from torch import nn


class DiscriminadorAtacante(nn.Module):
    """Real DDoS vs generated DDoS, logits (not security labels)."""

    def __init__(self, input_dim: int = 77):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(input_dim, 128), nn.LeakyReLU(0.2),
            nn.Linear(128, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rede(x).squeeze(-1)


class GANAtacante(nn.Module):
    """Wrap A1 without changing its checkpoint format or original code."""

    def __init__(self, gerador: nn.Module, input_dim: int = 77, epsilon: float = 0.3):
        super().__init__()
        if not 0 < epsilon <= 1:
            raise ValueError('epsilon deve estar em (0,1]')
        self.gerador = gerador
        self.discriminador = DiscriminadorAtacante(input_dim)
        self.epsilon = epsilon

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        # A1 already bounds delta to [-1,1]. No raw packet realization implied.
        delta = self.gerador(x, z)
        if delta.shape != x.shape:
            raise ValueError('Shape da perturbação incompatível')
        return x + self.epsilon * delta
