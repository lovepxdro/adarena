"""E10-A: paired benign-only reconstruction pilot. No test/Wednesday inference."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from e6_preflight import (deduplicate, locate_run, make_splits, sha256, sha_ids,
                          split_benign_validation)
from e10_preflight import calibrate_threshold, same, state
from gan.e10_gan import GANDefensora


@torch.no_grad()
def scores(model, x, batch_size=1024):
    model.eval()
    s = np.concatenate([model(b).cpu().numpy().astype(np.float64)
                        for b in x.split(batch_size)])
    if not np.isfinite(s).all() or (s < 0).any():
        raise RuntimeError('Score inválido')
    return s


def summarize(s):
    return {'n': len(s), 'mean': float(s.mean()), 'median': float(np.median(s)),
            'p95': float(np.quantile(s, .95)), 'p99': float(np.quantile(s, .99)),
            'max': float(s.max())}


def train_pair(train, early, calibration, target, seed, epochs, batch_size, lr, weight):
    torch.manual_seed(seed)
    gan = GANDefensora(input_dim=train.shape[1], latent_dim=16)
    ae = copy.deepcopy(gan)
    assert same(state(ae.gerador), state(gan.gerador))
    models = {'AE': ae, 'GAN': gan}
    optimizers = {name: (torch.optim.Adam(m.gerador.parameters(), lr=lr, betas=(.5,.999)),
                         torch.optim.Adam(m.discriminador.parameters(), lr=lr, betas=(.5,.999)))
                  for name, m in models.items()}
    weights = {'AE': 0., 'GAN': weight}
    result = {name: {'lambda_adv': weights[name], 'initial_early': summarize(scores(m, early)),
                     'history': []} for name, m in models.items()}
    best = {name: (math.inf, None, None) for name in models}
    initial_disc = state(ae.discriminador)
    rng = torch.Generator().manual_seed(101000 + seed)
    for epoch in range(1, epochs + 1):
        # Same samples, order, batch sizes and training duration for both models.
        perm = torch.randperm(len(train), generator=rng)
        for name, model in models.items():
            totals = {}
            for ids in perm.split(batch_size):
                losses = model.train_batch(train[ids], *optimizers[name], lambda_adv=weights[name])
                if not all(math.isfinite(v) for v in losses.values()):
                    raise RuntimeError(f'Loss não finita: {name}, epoch {epoch}')
                for k, v in losses.items():
                    totals[k] = totals.get(k, 0.) + len(ids) * v
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise RuntimeError(f'Parâmetros não finitos: {name}, epoch {epoch}')
            val = summarize(scores(model, early))
            result[name]['history'].append({'epoch': epoch, 'losses': {k: v/len(train) for k,v in totals.items()},
                                            'early_benign': val})
            if val['mean'] < best[name][0]:
                best[name] = (val['mean'], epoch, state(model))
        print(f'[E10-A] seed={seed} epoch={epoch}/{epochs} early AE={result["AE"]["history"][-1]["early_benign"]["mean"]:.6g} GAN={result["GAN"]["history"][-1]["early_benign"]["mean"]:.6g}', flush=True)
    assert same(initial_disc, state(ae.discriminador))
    for name, model in models.items():
        _, ep, saved = best[name]
        model.load_state_dict(saved)
        cal = scores(model, calibration)
        rule = calibrate_threshold(cal, target)
        assert float(np.mean(cal >= rule['threshold'])) == rule['fpr_alcancado']
        result[name].update(best_epoch=ep, selected_early=summarize(scores(model, early)),
                            calibration_scores=summarize(cal), calibration=rule)
    return models, result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--preflight', type=Path, default=Path('models/e10/preflight/e10_preflight.json'))
    ap.add_argument('--runs-root', type=Path, default=Path('models/e0/experiments'))
    ap.add_argument('--output-dir', type=Path, default=Path('models/e10/piloto'))
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--max-train-samples', type=int, default=10000)
    ap.add_argument('--lr', type=float, default=.0002)
    ap.add_argument('--lambda-adv', type=float, default=.1)
    ap.add_argument('--threads', type=int, default=1)
    args = ap.parse_args(argv)
    if min(args.epochs,args.batch_size,args.threads) <= 0 or args.max_train_samples < 0 or not (math.isfinite(args.lr) and args.lr > 0 and math.isfinite(args.lambda_adv) and args.lambda_adv > 0):
        ap.error('Hiperparâmetros inválidos')
    if args.output_dir.exists():
        ap.error('Diretório de saída já existe; use outro para preservar a execução')
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    preflight = json.loads(args.preflight.read_text())
    assert preflight['experimento'] == 'E10-P' and preflight['status'] == 'aprovado'
    assert sha256(Path(__file__).with_name('e6_preflight.py')) == preflight['auditoria_script_sha256']
    audit = preflight['auditoria_e0']
    assert audit['status'] == 'aprovado'
    from adarena.builtin import create_default_registry
    from gan.preprocessing import Preprocessador
    entries = audit['seeds']
    assert entries and len({r['seed'] for r in entries}) == len(entries)
    first = locate_run(args.runs_root, entries[0]['seed'])
    cfg = json.loads((first/'config_execucao.json').read_text())['dataset_config']
    dataset = create_default_registry().create(cfg['component_id'], **cfg.get('params', {})).load(cfg['source'])
    x, y = np.asarray(dataset.X), np.asarray(dataset.y)
    features = list(dataset.schema.feature_names)
    assert features == audit['features'] and len(x) == audit['n_amostras_original']
    assert x.ndim == 2 and x.shape[1] == 77 and np.isfinite(x).all() and set(np.unique(y)) == {0,1}
    kept = deduplicate(x, y)
    x, y = x[kept], y[kept]
    assert len(x) == audit['n_apos_deduplicacao']
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = {'experimento': 'E10-A', 'status': 'concluido', 'preflight_sha256': sha256(args.preflight),
              'dataset_sha256': sha256(Path(cfg['source'])), 'epochs': args.epochs, 'batch_size': args.batch_size,
              'max_train_samples': args.max_train_samples, 'lr': args.lr, 'betas': [.5,.999],
              'lambda_adv': args.lambda_adv, 'latent_dim': 16, 'threads': args.threads,
              'torch_version': str(torch.__version__), 'selecao': 'menor MSE médio em val_early benigno; empate favorece primeira época',
              'observacao': 'Treino e seleção benignos; scaler E0 misto; calibração separada. Sem inferência no teste ou Wednesday.', 'seeds': []}
    for row in entries:
        seed = row['seed']
        assert row['status'] == 'aprovado'
        p = locate_run(args.runs_root, seed)
        config = json.loads((p/'config_execucao.json').read_text())
        assert config['dataset_config'] == cfg
        assert sha256(p/'preprocessador/scaler.pkl') == row['scaler_sha256']
        assert sha256(p/'checkpoints/defensor_rodada_20.pth') == row['d20_sha256']
        tr, val, test = make_splits(y, seed=seed, test_size=config['dados']['test_size'], val_size=config['dados']['validation_size'])
        early, cal = split_benign_validation(val, y, seed)
        for ids, k in [(tr,'train'),(val,'val'),(test,'test'),(early,'val_early'),(cal,'val_calibration')]:
            assert sha_ids(ids) == row[k+'_ids_sha256' if k in ('train','val','test') else k+'_sha256']
        benign = tr[y[tr] == 0]
        assert len(benign) == row['n_train_benign']
        if args.max_train_samples and args.max_train_samples < len(benign):
            benign = np.sort(np.random.default_rng(102000+seed).choice(benign, args.max_train_samples, replace=False))
        assert not np.intersect1d(benign, test).size
        pre = Preprocessador.carregar(p/'preprocessador')
        def scaled(ids):
            assert np.all(y[ids] == 0)
            a = pre.scaler.transform(x[ids]).astype(np.float32)
            assert np.isfinite(a).all()
            return torch.from_numpy(a)
        models, metrics = train_pair(scaled(benign),scaled(early),scaled(cal),row['val_calibration_fpr_d20'],seed,args.epochs,args.batch_size,args.lr,args.lambda_adv)
        dest = args.output_dir / f'seed_{seed}'
        dest.mkdir()
        for name, model in models.items():
            path = dest/f'{name.lower()}_best.pth'
            torch.save({'state_dict': model.state_dict(), 'input_dim': 77, 'latent_dim': 16,
                        'seed': seed, 'model': name, 'lambda_adv': metrics[name]['lambda_adv'],
                        'best_epoch': metrics[name]['best_epoch'], 'threshold': metrics[name]['calibration']['threshold']}, path)
            metrics[name].update(checkpoint=str(path), sha256_checkpoint=sha256(path))
        result['seeds'].append({'seed': seed, 'n_train_benign': len(benign), 'train_subset_sha256': sha_ids(benign),
                                'n_early': len(early), 'n_calibration': len(cal), 'fpr_d20': row['val_calibration_fpr_d20'], 'models': metrics})
    out = args.output_dir/'e10a_resultados.json'
    with out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(f'[E10-A] Concluído: {out}')


if __name__ == '__main__':
    main()
