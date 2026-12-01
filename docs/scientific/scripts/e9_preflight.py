"""E9-P: auditoria E5 e integração da GAN com A1, sem treino ou teste."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from gan.e5_conditional import AtacanteCondicional
from gan.e9_gan import GANAtacante
from e5_preflight import auditar_seed, localizar_run


def run_seed(root: Path, seed: int) -> dict:
    run = localizar_run(root, seed)
    audit = auditar_seed(run, seed)
    dim, noise, epsilon = audit['n_features'], audit['noise_dim'], audit['epsilon']
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19000 + seed)
        a1 = AtacanteCondicional(noise_dim=noise, input_dim=dim)
        state = torch.load(run / 'checkpoints/atacante_rodada_20.pth',
                           map_location='cpu', weights_only=True)
        a1.carregar_base_a20(state)
        model = GANAtacante(a1, input_dim=dim, epsilon=epsilon).eval()
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        rng = torch.Generator().manual_seed(29000 + seed)
        x = torch.randn(16, dim, generator=rng)
        z = torch.randn(16, noise, generator=rng)
        with torch.no_grad():
            out = model(x, z)
            ref = a1.perturba(x, z, epsilon)
            logits = model.discriminador(out)
            assert out.shape == x.shape and logits.shape == (len(x),)
            assert torch.isfinite(out).all() and torch.isfinite(logits).all()
            error = float((out - ref).abs().max())
            assert error <= 1e-7, 'Wrapper diverge do contrato A1'
            bound = float((out - x).abs().max())
            assert bound <= epsilon + 1e-6
        assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
        assert all(p.grad is None for p in model.parameters())
        return {'seed': seed, 'status': 'aprovado', 'auditoria_e5': audit,
                'wrapper_erro_max': error, 'max_abs_perturbacao_sintetica': bound,
                'shape_discriminador': list(logits.shape),
                'params_discriminador': sum(p.numel() for p in model.discriminador.parameters()),
                'estado_inalterado': True}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs-root', type=Path, default=Path('models/e0/experiments'))
    ap.add_argument('--seeds', nargs='+', type=int, default=[20, 42])
    ap.add_argument('--output-dir', type=Path, default=Path('models/e9/preflight'))
    args = ap.parse_args()
    out = args.output_dir / 'e9_preflight.json'
    if out.exists() or len(set(args.seeds)) != len(args.seeds):
        ap.error('Saída já existe ou seeds duplicadas; não sobrescrever')
    entries = []
    for seed in args.seeds:
        entries.append(run_seed(args.runs_root, seed))
        print(f'[E9-P] Seed {seed}: aprovada', flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as f:
        json.dump({'experimento': 'E9-P', 'status': 'aprovado',
                   'observacao': 'Auditoria de artefatos E0 e integração A1 em entradas sintéticas; sem treino ou avaliação no teste.',
                   'seeds': entries}, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(f'[E9-P] Salvo em {out}')


if __name__ == '__main__':
    main()
