"""E9-A0: piloto generativo offline. Não otimiza nem avalia evasão de IDS."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from e5_train import (atomic_json, deduplicate_indices, ensure_finite, locate_run,
                      seed_everything, select_ddos, sha256_file, split_indices,
                      stable_seed)
from gan.e5_conditional import AtacanteCondicional
from gan.e9_gan import GANAtacante
from gan.preprocessing import Preprocessador


def prepare(root, seed, entry):
    from adarena.builtin import create_default_registry
    path = locate_run(root, seed)
    audit = entry['auditoria_e5']
    for name, rel in [('sha256_a20', 'checkpoints/atacante_rodada_20.pth'),
                      ('sha256_d20', 'checkpoints/defensor_rodada_20.pth'),
                      ('sha256_scaler', 'preprocessador/scaler.pkl')]:
        if sha256_file(path / rel) != audit[name]:
            raise ValueError(f'Seed {seed}: hash {name} mudou desde E9-P')
    cfg = json.loads((path / 'config_execucao.json').read_text())
    spec = cfg['dataset_config']
    dataset = create_default_registry().create(spec['component_id'], **spec.get('params', {})).load(spec['source'])
    x, y = np.asarray(dataset.X), np.asarray(dataset.y)
    ensure_finite(x, 'dataset bruto')
    keep = deduplicate_indices(x, y)
    removed = len(x) - len(keep)
    x, y = x[keep], y[keep]
    pre = Preprocessador.carregar(path / 'preprocessador')
    features = list(dataset.schema.feature_names)
    if features != list(pre.feature_names) or features != cfg['dados']['feature_names']:
        raise ValueError('Ordem de features diverge do E0')
    tr, va, te = split_indices(y, seed, float(cfg['dados']['test_size']), float(cfg['dados']['validation_size']))
    if {k: len(v) for k, v in [('treino', tr), ('validacao', va), ('teste', te)]} != audit['split_original']:
        raise ValueError('Split diverge do E9-P')
    if removed != int(pre.audit_info['duplicatas_removidas']):
        raise ValueError('Deduplicação diverge do E0')
    scaler = StandardScaler().fit(x[tr])
    for k in ('mean_', 'var_', 'scale_'):
        if not np.allclose(getattr(scaler,k), getattr(pre.scaler,k), rtol=3e-6, atol=1e-8):
            raise ValueError(f'Scaler divergente: {k}')
    return path, x, y, tr, va, pre.scaler


def check_grad(net):
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):
        raise FloatingPointError('Gradientes ausentes ou não finitos')
    return float(torch.sqrt(sum(g.detach().double().square().sum() for g in grads)))


def generate(model, x, z):
    fake = model(x, z)
    if not torch.isfinite(fake).all() or float((fake-x).detach().abs().max()) > model.epsilon + 1e-6:
        raise FloatingPointError('Saída não finita ou fora do limite')
    return fake


def step(model, x, z, opt_g, opt_d):
    model.train()
    d = model.discriminador
    opt_d.zero_grad(set_to_none=True)
    # Evita atualizar buffers do gerador durante a etapa do discriminador.
    model.gerador.eval()
    with torch.no_grad():
        fake = generate(model, x, z)
    model.gerador.train()
    r, f = d(x), d(fake)
    ld = 0.5 * (F.binary_cross_entropy_with_logits(r, torch.ones_like(r)) +
                F.binary_cross_entropy_with_logits(f, torch.zeros_like(f)))
    if not torch.isfinite(ld):
        raise FloatingPointError('Loss D não finita')
    ld.backward()
    gd = check_grad(d)
    opt_d.step()
    opt_d.zero_grad(set_to_none=True)
    opt_g.zero_grad(set_to_none=True)
    flags = [p.requires_grad for p in d.parameters()]
    try:
        d.requires_grad_(False)
        f = d(generate(model, x, z))
        lg = F.binary_cross_entropy_with_logits(f, torch.ones_like(f))
        if not torch.isfinite(lg):
            raise FloatingPointError('Loss G não finita')
        lg.backward()
        gg = check_grad(model.gerador)
        opt_g.step()
    finally:
        for p, flag in zip(d.parameters(), flags):
            p.requires_grad_(flag)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError('Parâmetros não finitos')
    return [float(ld.detach()), float(lg.detach()), gd, gg]


@torch.no_grad()
def evaluate(model, x, noise_dim, seed, batch):
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    diffs, diversity, generated = [], [], []
    correct = 0
    for xb in x.split(batch):
        f1 = generate(model, xb, torch.randn(len(xb), noise_dim, generator=rng))
        f2 = generate(model, xb, torch.randn(len(xb), noise_dim, generator=rng))
        generated.append(f1)
        diffs.append((f1-xb).abs().amax(dim=1))
        diversity.append((f1-f2).norm(dim=1))
        correct += int((model.discriminador(xb)>=0).sum()) + int((model.discriminador(f1)<0).sum())
    fake = torch.cat(generated)
    delta = torch.cat(diffs)
    return {'n': len(x), 'acuracia_discriminador_balanceada': correct/(2*len(x)),
            'delta_linf_media': float(delta.mean()), 'delta_linf_max': float(delta.max()),
            'diversidade_l2_media': float(torch.cat(diversity).mean()),
            'distancia_medias_mae': float((fake.mean(0)-x.mean(0)).abs().mean()),
            'distancia_desvios_mae': float((fake.std(0,unbiased=False)-x.std(0,unbiased=False)).abs().mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs-root', type=Path, default=Path('models/e0/experiments'))
    ap.add_argument('--preflight', type=Path, default=Path('models/e9/preflight/e9_preflight.json'))
    ap.add_argument('--output-dir', type=Path, default=Path('models/e9/piloto_generativo'))
    ap.add_argument('--seeds', nargs='+', type=int, default=[20,42])
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--max-train-samples', type=int, default=5000)
    ap.add_argument('--val-samples', type=int, default=2000)
    args = ap.parse_args()
    if min(args.epochs, args.batch_size//2, args.max_train_samples//2, args.val_samples) < 1 or len(set(args.seeds)) != len(args.seeds):
        ap.error('Orçamento inválido ou seeds duplicadas')
    report = json.loads(args.preflight.read_text())
    if report['experimento'] != 'E9-P' or report['status'] != 'aprovado':
        raise ValueError('E9-P não aprovado')
    entries = {i['seed']:i for i in report['seeds']}
    for s in args.seeds:
        if entries[s]['status'] != 'aprovado':
            raise ValueError(f'E9-P não aprovado: {s}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise FileExistsError('Saída não vazia; use nova pasta')
    result = {'experimento':'E9-A0', 'objetivo':'piloto de modelagem generativa, sem objetivo de evasão',
              'preflight_sha256':sha256_file(args.preflight), 'epochs':args.epochs,
              'batch_size':args.batch_size,'lr_g':0.0002,'lr_d':0.0002,'betas':[0.5,0.999], 'seeds':[]}
    for seed in args.seeds:
        path,x,y,tr,va,scaler = prepare(args.runs_root,seed,entries[seed])
        a = entries[seed]['auditoria_e5']
        seed_everything(stable_seed('e9-a0-init',seed))
        model = AtacanteCondicional(noise_dim=a['noise_dim'],input_dim=a['n_features'])
        model.carregar_base_a20(torch.load(path/'checkpoints/atacante_rodada_20.pth',map_location='cpu',weights_only=True))
        gan = GANAtacante(model,input_dim=a['n_features'],epsilon=a['epsilon'])
        ti = select_ddos(tr,y,args.max_train_samples,stable_seed('e9-a0-train',seed))
        vi = select_ddos(va,y,args.val_samples,stable_seed('e9-a0-val',seed))
        train = torch.from_numpy(scaler.transform(x[ti]).astype(np.float32))
        val = torch.from_numpy(scaler.transform(x[vi]).astype(np.float32))
        og = torch.optim.Adam(gan.gerador.parameters(),lr=0.0002,betas=(0.5,0.999))
        od = torch.optim.Adam(gan.discriminador.parameters(),lr=0.0002,betas=(0.5,0.999))
        order = torch.Generator().manual_seed(stable_seed('e9-a0-order',seed))
        noise = torch.Generator().manual_seed(stable_seed('e9-a0-noise',seed))
        eval_seed = stable_seed('e9-a0-eval',seed)
        record = {'seed':seed,'n_treino':len(train),'n_validacao':len(val),
                  'inicial':evaluate(gan,val,a['noise_dim'],eval_seed,args.batch_size),'curvas':[]}
        for epoch in range(1,args.epochs+1):
            rows = []
            for ids in torch.randperm(len(train),generator=order).split(args.batch_size):
                if len(ids)<2:
                    continue
                rows.append(step(gan,train[ids],torch.randn(len(ids),a['noise_dim'],generator=noise),og,od))
            if not rows:
                raise ValueError('Nenhum batch válido')
            means = np.mean(rows,axis=0).tolist()
            r = dict(zip(('loss_d','loss_g','grad_d','grad_g'),means))
            r.update(epoch=epoch,n_batches=len(rows),validacao=evaluate(gan,val,a['noise_dim'],eval_seed,args.batch_size))
            record['curvas'].append(r)
            print(f'[E9-A0] seed={seed} epoch={epoch} loss_d={means[0]:.5f} loss_g={means[1]:.5f}',flush=True)
        result['seeds'].append(record)
        atomic_json(args.output_dir/'e9a0_resultados.json',result)
    print('[E9-A0] Piloto concluído (somente treino e validação)',flush=True)


if __name__ == '__main__':
    main()
