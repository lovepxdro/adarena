import pytest
import torch
from torch import nn

from gan.e9_gan import GANAtacante
from gan.e10_gan import GANDefensora


class ToyConditional(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(77 + 32, 77)

    def forward(self, x, z):
        return torch.tanh(self.layer(torch.cat([x, z], dim=-1)))


def test_e9_contract():
    torch.manual_seed(42)
    model = GANAtacante(ToyConditional())
    x, z = torch.randn(8, 77), torch.randn(8, 32)
    fake = model(x, z)
    assert fake.shape == x.shape
    assert (fake - x).abs().max() <= 0.300001
    assert model.discriminador(fake).shape == (8,)
    model.discriminador(fake).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.gerador.parameters())


@pytest.mark.parametrize('weight', [0.0, 0.1])
def test_e10_training(weight):
    torch.manual_seed(42)
    model = GANDefensora()
    x = torch.randn(16, 77)
    og = torch.optim.Adam(model.gerador.parameters(), lr=0.0002)
    od = torch.optim.Adam(model.discriminador.parameters(), lr=0.0002)
    before_g = [p.detach().clone() for p in model.gerador.parameters()]
    before_d = [p.detach().clone() for p in model.discriminador.parameters()]
    losses = model.train_batch(x, og, od, weight)
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
    assert any(not torch.equal(a, b) for a, b in zip(before_g, model.gerador.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(before_d, model.discriminador.parameters())) == (weight > 0)
    model.eval()
    score = model(x)
    assert score.shape == (16,) and (score >= 0).all()
    assert torch.equal(score, model(x))
    assert model.classifica(x, float(score.detach().median())).shape == (16,)
    assert all(p.grad is None for p in model.discriminador.parameters())
