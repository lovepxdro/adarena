"""Testes E6: AE/VAE têm scores determinísticos e uma trajetória de gradiente."""
import pytest
import torch
from gan.e6_vae import AutoencoderBenigno, VAEBenigno


def test_ae_shapes_scores_gradients():
    m = AutoencoderBenigno(input_dim=7, latent_dim=3)
    x = torch.randn(8, 7, requires_grad=True)
    assert m(x).shape == (8, 7)
    score = m.score(x)
    assert score.shape == (8,)
    assert (score >= 0).all()
    assert torch.equal(score, m.score(x))
    score.mean().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_vae_reconstruction_score_repeatable():
    m = VAEBenigno(input_dim=7, latent_dim=3)
    x = torch.randn(8, 7)
    a = m.score(x)
    b = m.score(x)
    assert torch.equal(a, b)
    assert m.generate(4).shape == (4, 7)


def test_vae_loss_gradients():
    m = VAEBenigno(input_dim=7, latent_dim=3)
    x = torch.randn(8, 7)
    loss, d = m.loss(x, beta=0.01)
    assert torch.isfinite(loss)
    assert d['kl'] >= 0
    loss.backward()
    assert m.mu.weight.grad is not None and m.mu.weight.grad.abs().sum() > 0
    assert m.logvar.weight.grad is not None and m.logvar.weight.grad.abs().sum() > 0
    assert m.decoder.net[-1].weight.grad is not None


def test_vae_robustness_score_gradient():
    m = VAEBenigno(input_dim=7, latent_dim=3)
    x = torch.randn(8, 7, requires_grad=True)
    m.score(x).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0


def test_invalid_settings():
    with pytest.raises(ValueError):
        VAEBenigno(input_dim=0)
    with pytest.raises(ValueError):
        AutoencoderBenigno(latent_dim=0)
    with pytest.raises(ValueError):
        VAEBenigno().generate(0)
    with pytest.raises(ValueError):
        VAEBenigno().loss(torch.randn(2, 77), beta=-1)
