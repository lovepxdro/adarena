"""E6 — defensores baseados em reconstrução de fluxos benignos.

Isolado da implementação do MLP E0. AE e VAE não são GANs.
O score é determinístico e diferenciável: erro quadrático médio por linha.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class Decoder(nn.Module):
    def __init__(self, input_dim: int = 77, latent_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, input_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class AutoencoderBenigno(nn.Module):
    """Controle D1: AE determinístico treinado só com fluxos Benign."""
    def __init__(self, input_dim: int = 77, latent_dim: int = 16):
        super().__init__()
        if input_dim < 1 or latent_dim < 1:
            raise ValueError('Dimensões devem ser positivas')
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        self.decoder = Decoder(input_dim, latent_dim)

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def score(self, x: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(self.reconstruct(x), x, reduction='none').mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.reconstruct(x)


class VAEBenigno(nn.Module):
    """Controle D2: VAE com prior N(0,I), gerador Decoder e score determinístico.

    Treinamento: ELBO aproximada (MSE + beta * KL). Avaliação: decoder(mu(x))
    para não acrescentar ruído à classificação/gradientes de um adversário.
    """
    def __init__(self, input_dim: int = 77, latent_dim: int = 16):
        super().__init__()
        if input_dim < 1 or latent_dim < 1:
            raise ValueError('Dimensões devem ser positivas')
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
        )
        self.mu = nn.Linear(64, latent_dim)
        self.logvar = nn.Linear(64, latent_dim)
        self.decoder = Decoder(input_dim, latent_dim)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def forward(self, x: torch.Tensor, *, sample: bool = True):
        mu, logvar = self.encode(x)
        if sample:
            # Reparametrização; sempre com grafo para treinamento.
            z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        else:
            z = mu
        return self.decoder(z), mu, logvar

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        rec, _, _ = self.forward(x, sample=False)
        return rec

    def score(self, x: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(self.reconstruct(x), x, reduction='none').mean(dim=1)

    def generate(self, n: int, *, device: str = 'cpu') -> torch.Tensor:
        if n < 1:
            raise ValueError('n deve ser positivo')
        return self.decoder(torch.randn(n, self.latent_dim, device=device))

    def loss(self, x: torch.Tensor, *, beta: float = 0.01):
        if beta < 0:
            raise ValueError('beta deve ser não negativo')
        rec, mu, logvar = self.forward(x, sample=True)
        recon_error = F.mse_loss(rec, x, reduction='none').mean(dim=1)
        kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(dim=1)
        return (recon_error + beta * kl / self.latent_dim).mean(), {
            'reconstruction': recon_error.detach().mean().item(),
            'kl': kl.detach().mean().item(),
        }
