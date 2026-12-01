"""E10-P: audit E0 data and validate benign-only GAN/AE contracts on synthetic data.
Run from the repository root. No fitting or scoring on the E0 test or Wednesday.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from e6_preflight import run as audit_e6, sha256
from gan.e10_gan import GANDefensora


def calibrate_threshold(scores, target_fpr: float) -> dict:
    """Closest achievable calibration FPR under score >= threshold.

    Ties cannot be split. If equally close, prefer the lower FPR.
    Thresholds are evaluated in float64; inference must use float64 scores.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or not s.size or not np.isfinite(s).all() or not 0 <= target_fpr <= 1:
        raise ValueError('Scores ou FPR inválidos')
    values, counts = np.unique(s, return_counts=True)
    thresholds = np.r_[values, np.nextafter(values[-1], np.inf)]
    positive = np.r_[np.cumsum(counts[::-1])[::-1], 0]
    # Target D20 FPR is a proportion on the same calibration set.
    # Minimize difference in number of positives to avoid float tie artifacts.
    desired = target_fpr * s.size
    best = min(range(len(positive)), key=lambda i: (round(abs(float(positive[i]) - desired), 12), int(positive[i])))
    threshold = float(thresholds[best])
    if not math.isfinite(threshold):
        raise ValueError('Limiar não finito')
    return {'threshold': threshold, 'fpr_alvo': float(target_fpr),
            'fpr_alcancado': float(positive[best] / s.size),
            'n_positivos': int(positive[best]), 'n': int(s.size)}


def state(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def check_calibration():
    cases = [([0., 1., 2., 3.], .25, .25), ([0., 1., 1., 2.], .5, .25),
             ([0., 1., 2., 3.], 0., 0.), ([0., 1., 2., 3.], 1., 1.),
             ([1., 1., 1., 1.], .25, 0.)]
    result = []
    for scores, target, expected in cases:
        row = calibrate_threshold(scores, target)
        actual = float(np.mean(np.asarray(scores, dtype=np.float64) >= row['threshold']))
        assert actual == expected == row['fpr_alcancado']
        result.append(row)
    return result


def check_models(seed):
    torch.manual_seed(seed)
    g = GANDefensora(input_dim=77, latent_dim=16)
    ae = copy.deepcopy(g)
    x = torch.randn(128, 77)
    assert same(state(g.gerador), state(ae.gerador))
    assert same(state(g.discriminador), state(ae.discriminador))
    initial_g = state(g.gerador)
    initial_d = state(g.discriminador)
    out = {'seed': seed, 'n_sintetico': len(x), 'input_dim': 77, 'latent_dim': 16,
           'inicializacao_pareada': True, 'modelos': {}}
    for name, model, weight in [('GAN', g, .1), ('AE', ae, 0.)]:
        og = torch.optim.Adam(model.gerador.parameters(), lr=2e-4, betas=(.5,.999))
        od = torch.optim.Adam(model.discriminador.parameters(), lr=2e-4, betas=(.5,.999))
        # Verify isolation of the optimizers independently of training results.
        pg = {id(p) for p in model.gerador.parameters()}
        pd = {id(p) for p in model.discriminador.parameters()}
        assert not pg & pd
        assert {id(p) for group in og.param_groups for p in group['params']} == pg
        assert {id(p) for group in od.param_groups for p in group['params']} == pd
        losses = model.train_batch(x, og, od, lambda_adv=weight)
        assert all(math.isfinite(v) for v in losses.values())
        assert all(torch.isfinite(v).all() for v in model.state_dict().values())
        assert not same(initial_g, state(model.gerador))
        changed_d = not same(initial_d, state(model.discriminador))
        assert changed_d == (weight > 0)
        assert all(p.grad is None for p in model.discriminador.parameters())
        assert all(p.requires_grad for p in model.discriminador.parameters())
        if weight == 0:
            assert losses['loss_d'] == losses['loss_adv'] == 0
        model.eval()
        snapshot = state(model)
        with torch.no_grad():
            score = model(x)
            assert score.shape == (len(x),) and torch.isfinite(score).all() and (score >= 0).all()
            assert torch.equal(score, model(x))
            assert torch.equal(score, (model.gerador(x)-x).square().mean(-1))
            # Score uses reconstruction, not the discriminator.
            saved = state(model.discriminador)
            for p in model.discriminador.parameters():
                p.zero_()
            assert torch.equal(score, model(x))
            model.discriminador.load_state_dict(saved)
        assert same(snapshot, state(model))
        out['modelos'][name] = {'lambda_adv': weight, 'losses': losses,
            'gerador_atualizado': True, 'discriminador_atualizado': changed_d,
            'score_deterministico': True, 'score_independente_discriminador': True,
            'params_gerador': sum(p.numel() for p in model.gerador.parameters()),
            'params_discriminador': sum(p.numel() for p in model.discriminador.parameters()),
            'status': 'aprovado'}
    out['status'] = 'aprovado'
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs-root', type=Path, default=Path('models/e0/experiments'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[20,42])
    ap.add_argument('--wednesday', type=Path, default=Path('data/DoS-Wednesday-no-metadata.parquet'))
    ap.add_argument('--output-dir', type=Path, default=Path('models/e10/preflight'))
    args = ap.parse_args(argv)
    out = args.output_dir / 'e10_preflight.json'
    if out.exists():
        ap.error(f'Arquivo já existe: {out}')
    if not args.wednesday.is_file():
        ap.error(f'Arquivo Wednesday não encontrado: {args.wednesday}')
    checks = check_calibration()
    contracts = [check_models(s) for s in args.seeds]
    audit = audit_e6(args)
    # Reuse E6's audited split identities; no mutation of E0/E6 artifacts.
    result = {'experimento': 'E10-P', 'status': 'aprovado',
              'observacao': 'Auditoria de dados E0 e contratos sintéticos; nenhum treinamento em dados reais ou métricas no teste.',
              'auditoria_script_sha256': sha256(Path(__file__).with_name('e6_preflight.py')),
              'auditoria_e0': {k:v for k,v in audit.items() if k not in ('experimento','protocolo')},
              'contratos_sinteticos': contracts, 'calibracao_sintetica': checks,
              'protocolo': {'treino_GAN_AE': 'somente benignos do treino E0',
                'scaler': 'E0 por seed (originalmente ajustado com ambas as classes do treino)',
                'selecao': 'val_early benigno', 'calibracao': 'val_calibration benigno, FPR D20',
                'score': 'MSE de reconstrução por amostra',
                'regra_limiar': 'score float64 >= threshold; FPR mais próximo, empate favorece menor FPR',
                'teste': 'sem inferência; reservado para avaliação final'}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents overwriting previous results.
    with out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(f'[E10-P] Aprovado: {out}')


if __name__ == '__main__':
    main()
