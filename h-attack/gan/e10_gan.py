"""E10: benign-only adversarial reconstruction model for anomaly detection.

The generator is an encoder-decoder. The discriminator is trained on
real benign examples vs reconstructed benign examples. The detection score
is deterministic reconstruction MSE; it is not a probability of attack.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GeradorReconstrutivo(nn.Module):
    def __init__(self, input_dim: int = 77, latent_dim: int = 16):
        super().__init__()
        if min(input_dim, latent_dim) <= 0:
            raise ValueError('Dimensões devem ser positivas')
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.LeakyReLU(0.2),
            nn.Linear(128, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 128), nn.LeakyReLU(0.2),
            nn.Linear(128, input_dim),
        )  # StandardScaler does not bound features to [-1,1].

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class GANDefensora(nn.Module):
    def __init__(self, input_dim: int = 77, latent_dim: int = 16):
        super().__init__()
        self.gerador = GeradorReconstrutivo(input_dim, latent_dim)
        self.discriminador = nn.Sequential(
            nn.Linear(input_dim, 128), nn.LeakyReLU(0.2),
            nn.Linear(128, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.gerador(x)).square().mean(dim=-1)

    def classifica(self, x: torch.Tensor, threshold: float) -> torch.Tensor:
        return (self(x) >= threshold).long()

    def train_batch(self, x: torch.Tensor, opt_g: torch.optim.Optimizer,
                    opt_d: torch.optim.Optimizer, lambda_adv: float = 0.1) -> dict[str, float]:
        """One update per network. Caller must supply benign training data only.

        lambda_adv=0 trains the matched reconstruction-only control.
        """
        if lambda_adv < 0:
            raise ValueError('lambda_adv deve ser não-negativo')
        self.train()
        opt_d.zero_grad(set_to_none=True)
        loss_d = x.new_zeros(())
        if lambda_adv > 0:
            with torch.no_grad():
                fake = self.gerador(x)
            real_logits = self.discriminador(x)
            fake_logits = self.discriminador(fake)
            loss_d = 0.5 * (F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits))
                            + F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits)))
            loss_d.backward()
            opt_d.step()
            opt_d.zero_grad(set_to_none=True)
        opt_g.zero_grad(set_to_none=True)
        rec = self.gerador(x)
        loss_rec = F.mse_loss(rec, x)
        loss_adv = x.new_zeros(())
        flags = [p.requires_grad for p in self.discriminador.parameters()]
        try:
            self.discriminador.requires_grad_(False)
            if lambda_adv > 0:
                logits = self.discriminador(rec)
                loss_adv = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
            loss_g = loss_rec + lambda_adv * loss_adv
            loss_g.backward()
            opt_g.step()
        finally:
            for p, flag in zip(self.discriminador.parameters(), flags):
                p.requires_grad_(flag)
        return {'loss_d': loss_d.item(), 'loss_rec': loss_rec.item(),
                'loss_adv': loss_adv.item(), 'loss_g': loss_g.item()}
