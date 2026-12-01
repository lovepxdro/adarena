"""E9-A1: comparação generativa offline e persistência de checkpoints.
Reproduz E9-A0; não otimiza/mede evasão nem usa dados do teste.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from e5_train import (atomic_json, save_weights, seed_everything, select_ddos,
                      sha256_file, stable_seed)
from e9a_piloto import prepare, generate, step, evaluate
from gan.e5_conditional import AtacanteCondicional
from gan.e9_gan import GANAtacante


def distribution_metrics(real, fake, train_min, train_max):
    """Marginais, correlação e suporte empírico, sem afirmar validade semântica."""
    real, fake = np.asarray(real, dtype=np.float64), np.asarray(fake, dtype=np.float64)
    if real.shape != fake.shape or real.ndim != 2 or len(real) < 2:
        raise ValueError('Matrizes pareadas inválidas')
    if not np.isfinite(real).all() or not np.isfinite(fake).all():
        raise ValueError('Features não finitas')
    rs, fs = real.std(0), fake.std(0)
    # Excluir correlações indefinidas; registrar quantas foram excluídas.
    active = (rs > 1e-8) & (fs > 1e-8)
    n_active = int(active.sum())
    if n_active >= 2:
        r, f = np.corrcoef(real[:, active], rowvar=False), np.corrcoef(fake[:, active], rowvar=False)
        ij = np.triu_indices(n_active, k=1)
        corr_mae = float(np.abs(r-f)[ij].mean())
    else:
        corr_mae = None
    ref_constant = rs <= 1e-8
    # Quantidade de features constantes na validação que se tornam variáveis.
    tol = 1e-6
    real_out = (real < train_min-tol) | (real > train_max+tol)
    fake_out = (fake < train_min-tol) | (fake > train_max+tol)
    return {
        'correlacao_pearson_mae': corr_mae,
        'n_features_correlacao': n_active,
        'n_pares_correlacao': n_active*(n_active-1)//2,
        'n_features_constantes_referencia': int(ref_constant.sum()),
        'n_features_constantes_que_variaram': int((ref_constant & (fs > 1e-8)).sum()),
        'n_features_constantes_alteradas': int((ref_constant & (np.abs(fake-real).max(0)>tol)).sum()),
        'fracao_celulas_fora_suporte_real': float(real_out.mean()),
        'fracao_celulas_fora_suporte_gerado': float(fake_out.mean()),
        'fracao_celulas_novas_fora_suporte': float((fake_out & ~real_out).mean()),
        'fracao_amostras_novas_fora_suporte': float((fake_out & ~real_out).any(1).mean()),
        'distancia_quantis_mae': float(np.abs(np.quantile(real,[.05,.25,.5,.75,.95],axis=0)-np.quantile(fake,[.05,.25,.5,.75,.95],axis=0)).mean()),
    }


@torch.no_grad()
def assess(model, val, noise_dim, eval_seed, batch, lo, hi):
    model.eval()
    # Mesma sequência de ruídos da função evaluate do E9-A0.
    rng = torch.Generator().manual_seed(eval_seed)
    outputs, diversity = [], []
    for xb in val.split(batch):
        f1 = generate(model, xb, torch.randn(len(xb), noise_dim, generator=rng))
        f2 = generate(model, xb, torch.randn(len(xb), noise_dim, generator=rng))
        outputs.append(f1)
        diversity.append((f1-f2).norm(dim=1))
    fake = torch.cat(outputs)
    delta = (fake-val).abs().amax(1)
    result = {'n':len(val), 'delta_linf_media':float(delta.mean()),
              'delta_linf_max':float(delta.max()),
              'diversidade_l2_media':float(torch.cat(diversity).mean()),
              'distancia_medias_mae':float((fake.mean(0)-val.mean(0)).abs().mean()),
              'distancia_desvios_mae':float((fake.std(0,unbiased=False)-val.std(0,unbiased=False)).abs().mean())}
    result.update(distribution_metrics(val.numpy(), fake.numpy(), lo, hi))
    return result


def init_gan(path, seed, audit):
    seed_everything(stable_seed('e9-a0-init',seed))
    model = AtacanteCondicional(noise_dim=audit['noise_dim'],input_dim=audit['n_features'])
    model.carregar_base_a20(torch.load(path/'checkpoints/atacante_rodada_20.pth',map_location='cpu',weights_only=True))
    return GANAtacante(model,input_dim=audit['n_features'],epsilon=audit['epsilon'])


def check_reproduction(actual, expected):
    differences = {k:abs(float(actual[k])-float(expected[k])) for k in expected if k in actual}
    return {'diferencas_absolutas':differences,
            'reproduzido_tolerancia_1e-5':all(v<=1e-5 for v in differences.values())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-root',type=Path,default=Path('models/e0/experiments'))
    p.add_argument('--preflight',type=Path,default=Path('models/e9/preflight/e9_preflight.json'))
    p.add_argument('--a0-report',type=Path,default=Path('models/e9/piloto_generativo/e9a0_resultados.json'))
    p.add_argument('--e5-root',type=Path,default=None,help='Referência opcional: campanha E5-B já concluída')
    p.add_argument('--e5-replicas',type=int,nargs='+',default=[1042,1043,1044])
    p.add_argument('--output-dir',type=Path,default=Path('models/e9/comparacao_generativa'))
    args=p.parse_args()
    pre=json.loads(args.preflight.read_text())
    a0=json.loads(args.a0_report.read_text())
    if pre['experimento']!='E9-P' or pre['status']!='aprovado' or a0['experimento']!='E9-A0':
        raise ValueError('Relatórios anteriores incompatíveis')
    if a0['preflight_sha256']!=sha256_file(args.preflight):
        raise ValueError('Preflight diverge do E9-A0')
    if len(set(args.e5_replicas))!=len(args.e5_replicas):
        raise ValueError('Réplicas E5 duplicadas')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise FileExistsError('Saída não vazia; use nova pasta')
    entries={s['seed']:s for s in pre['seeds']}
    batch=int(a0['batch_size']); epochs=int(a0['epochs'])
    result={'experimento':'E9-A1','status':'em_andamento','a0_sha256':sha256_file(args.a0_report),
            'preflight_sha256':sha256_file(args.preflight),'epochs':epochs,'batch_size':batch,
            'lr_g':a0['lr_g'],'lr_d':a0['lr_d'],'betas':a0['betas'],
            'observacao':'Comparação descritiva em validação reutilizada; A1 inicial sem treino adicional. Referência E5 opcional tem objetivo/orçamento diferentes. Suporte empírico não comprova validade de rede.',
            'seeds':[]}
    for prior in a0['seeds']:
        seed=prior['seed']; entry=entries[seed]; a=entry['auditoria_e5']
        if entry['status']!='aprovado': raise ValueError(f'Preflight seed {seed} não aprovado')
        path,x,y,tr,va,scaler=prepare(args.runs_root,seed,entry)
        gan=init_gan(path,seed,a)
        ti=select_ddos(tr,y,prior['n_treino'],stable_seed('e9-a0-train',seed))
        vi=select_ddos(va,y,prior['n_validacao'],stable_seed('e9-a0-val',seed))
        train=torch.from_numpy(scaler.transform(x[ti]).astype(np.float32))
        val=torch.from_numpy(scaler.transform(x[vi]).astype(np.float32))
        if len(train)!=prior['n_treino'] or len(val)!=prior['n_validacao']:
            raise ValueError('Tamanhos não reproduzidos')
        # Suporte calculado com todos os DDoS da partição de treino original.
        support=scaler.transform(x[tr[y[tr]==1]])
        lo,hi=support.min(0),support.max(0)
        del support
        eval_seed=stable_seed('e9-a0-eval',seed)
        def metrics(m): return assess(m,val,a['noise_dim'],eval_seed,batch,lo,hi)
        initial=metrics(gan)
        init_check=check_reproduction(evaluate(gan,val,a['noise_dim'],eval_seed,batch),prior['inicial'])
        og=torch.optim.Adam(gan.gerador.parameters(),lr=a0['lr_g'],betas=tuple(a0['betas']))
        od=torch.optim.Adam(gan.discriminador.parameters(),lr=a0['lr_d'],betas=tuple(a0['betas']))
        order=torch.Generator().manual_seed(stable_seed('e9-a0-order',seed))
        noise=torch.Generator().manual_seed(stable_seed('e9-a0-noise',seed))
        curves=[]
        for epoch in range(1,epochs+1):
            rows=[]
            for ids in torch.randperm(len(train),generator=order).split(batch):
                if len(ids)<2: continue
                rows.append(step(gan,train[ids],torch.randn(len(ids),a['noise_dim'],generator=noise),og,od))
            if not rows: raise ValueError('Nenhum batch válido')
            r=dict(zip(('loss_d','loss_g','grad_d','grad_g'),np.mean(rows,axis=0).tolist()))
            r.update(epoch=epoch,n_batches=len(rows),validacao=evaluate(gan,val,a['noise_dim'],eval_seed,batch))
            curves.append(r)
            print(f'[E9-A1] seed={seed} epoch={epoch}/{epochs}',flush=True)
        final=metrics(gan)
        dest=args.output_dir/f'seed_{seed}'; dest.mkdir()
        ckpt=dest/'gan_final.pth'
        save_weights(ckpt,gan.state_dict())
        record={'seed':seed,'n_treino':len(train),'n_validacao':len(val),'a1_inicial':initial,'gan_final':final,
                'curvas':curves,'reproducao_inicial':init_check,
                'reproducao_final':check_reproduction(curves[-1]['validacao'],prior['curvas'][-1]['validacao']),
                'checkpoint':str(ckpt),'sha256_checkpoint':sha256_file(ckpt),
                'epsilon':a['epsilon'],'n_features':a['n_features'],'noise_dim':a['noise_dim'],
                'a1_e5_referencias':[]}
        if args.e5_root is not None:
            for rep in args.e5_replicas:
                src=args.e5_root/f'seed_{seed}'/f'rep_{rep}'/'A1'
                w=src/'atacante_final.pth'
                if not w.is_file() or not (src/'treinamento.json').is_file():
                    raise FileNotFoundError(f'Referência E5 ausente: {src}')
                meta=json.loads((src/'treinamento.json').read_text())
                sha=sha256_file(w)
                if (meta['seed_e0'],meta['replica'],meta['braco'],meta['sha256_checkpoint'])!=(seed,rep,'A1',sha):
                    raise ValueError(f'Referência E5 divergente: {src}')
                ref=init_gan(path,seed,a)
                ref.gerador.load_state_dict(torch.load(w,map_location='cpu',weights_only=True),strict=True)
                record['a1_e5_referencias'].append({'replica':rep,'sha256_checkpoint':sha,'metricas':metrics(ref)})
        atomic_json(dest/'metricas.json',record)
        result['seeds'].append(record)
        atomic_json(args.output_dir/'e9a1_resultados.json',result)
    result['status']='concluido'
    atomic_json(args.output_dir/'e9a1_resultados.json',result)
    print('[E9-A1] Concluído. Nenhum conjunto de teste avaliado.',flush=True)


if __name__=='__main__':
    main()
