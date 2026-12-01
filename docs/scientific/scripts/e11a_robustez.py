"""E11-A: avaliação offline de modelos congelados, somente em vetores de features.
Não treina, não otimiza exemplos, não gera tráfego e não exporta amostras.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from e3_preflight import preparar
from e6_preflight import sha256, sha_ids
from e10b_avaliacao import load_models, read_json, require
from e11_preflight import by_seed, check_hash, frozen_record, report
from e9a1_compare import init_gan
from gan.models import Atacante
from gan.e5_conditional import AtacanteCondicional


def transitions(clean, altered, common):
    clean, altered, common = (np.asarray(a, dtype=bool) for a in (clean, altered, common))
    if clean.ndim != 1 or clean.shape != altered.shape or clean.shape != common.shape or not len(clean):
        raise ValueError('Predições incompatíveis ou vazias')
    if np.any(common & ~clean):
        raise ValueError('Interseção não contida na detecção limpa')
    n = len(clean)
    detected = int(clean.sum())
    lost = int((clean & ~altered).sum())
    gained = int((~clean & altered).sum())
    retained = int((clean & altered).sum())
    common_n = int(common.sum())
    return {'n': n, 'detectados_limpos': detected, 'detectados_perturbados': int(altered.sum()),
            'detectados_retidos': retained, 'perdas': lost, 'ganhos': gained,
            'nao_detectados_em_ambos': int((~clean & ~altered).sum()),
            'recall_limpo': detected/n, 'recall_perturbado': float(altered.mean()),
            'perda_liquida_recall': (lost-gained)/n,
            'fracao_perdida_condicional': lost/detected if detected else None,
            'n_detectados_limpos_comuns': common_n,
            'fracao_perdida_no_subconjunto_comum': int((common & ~altered).sum())/common_n if common_n else None}


@torch.inference_mode()
def predict(model, x, threshold, batch):
    out=[]
    for st in range(0,len(x),batch):
        values=model(x[st:st+batch]).reshape(-1).cpu().numpy().astype(np.float64)
        require(len(values)==min(batch,len(x)-st) and np.isfinite(values).all(), 'Scores inválidos')
        out.append(values>=threshold)
    return np.concatenate(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preflight',type=Path,default=Path('models/e11/preflight/e11_preflight.json'))
    p.add_argument('--e9-pre',type=Path,default=Path('models/e9/preflight/e9_preflight.json'))
    p.add_argument('--e10-pre',type=Path,default=Path('models/e10/preflight/e10_preflight.json'))
    p.add_argument('--e10-train',type=Path,default=Path('models/e10/piloto/e10a_resultados.json'))
    p.add_argument('--e10-eval',type=Path,default=Path('models/e10/avaliacao/e10b_resultados.json'))
    p.add_argument('--runs-root',type=Path,default=Path('models/e0/experiments'))
    p.add_argument('--config-dir',type=Path,default=Path('configs/e0'))
    p.add_argument('--output-dir',type=Path,default=Path('models/e11/robustez'))
    args=p.parse_args()
    require(not args.output_dir.exists(), 'Diretório de saída já existe')
    pre=report(args.preflight,'E11-P','aprovado')
    for key in ('e9_pre','e10_pre','e10_train','e10_eval'):
        check_hash(getattr(args,key),pre['relatorios_sha256'][key])
    a9=by_seed(read_json(args.e9_pre)['seeds'])
    audit=by_seed(read_json(args.e10_pre)['auditoria_e0']['seeds'])
    pilot=read_json(args.e10_train)
    train=by_seed(pilot['seeds'])
    earlier=read_json(args.e10_eval)
    reference={(r['seed'],r['model']):r for r in earlier['metricas'] if r['dominio']=='Friday'}
    records=by_seed(pre['seeds'])
    seeds=(20,42)
    require(all(set(r)==set(seeds) for r in (a9,audit,train,records)), 'Seeds incompatíveis')
    torch.set_num_threads(pilot['threads'])
    torch.use_deterministic_algorithms(True)
    require(str(torch.__version__)==pilot['torch_version'],'Versão PyTorch divergente')
    X,y,features,runs,_=preparar(seeds,args.runs_root,args.config_dir)
    require(features==pre['features'] and set(np.unique(y))=={0,1}, 'Dataset incompatível')
    result={'experimento':'E11-A','status':'concluido','preflight_sha256':sha256(args.preflight),
            'dataset_friday_sha256':pre['dataset_friday_sha256'],'seeds':[], 'batch_size':1024,
            'observacao':'Exploratório; modelos congelados; uma realização de ruído fixada por amostra, compartilhada entre atacantes; apenas espaço de features. Objetivos e orçamentos dos atacantes distintos; sem prova de realizabilidade em rede. Benignos não perturbados.'}
    for s in seeds:
        run=runs[s]; rec=records[s]; aa=a9[s]['auditoria_e5']
        require(rec['status']=='aprovado' and str(run.path)==rec['run_dir'], 'Run divergente')
        check_hash(Path(run.config['dataset_config']['source']),pre['dataset_friday_sha256'])
        check_hash(run.path/'preprocessador/scaler.pkl',rec['scaler_sha256'])
        for ids,k in ((run.train_ids,'train_ids_sha256'),(run.val_ids,'val_ids_sha256'),(run.test_ids,'test_ids_sha256')):
            require(sha_ids(ids)==rec['split_sha256'][k],f'Split divergente {k}')
        defenders,thresholds,repro=load_models(run,train[s],audit[s],1024,X,y)
        for name,model in defenders.items():
            model.eval().requires_grad_(False)
            require(thresholds[name]==rec['defesas'][name]['threshold'] and repro[name]==rec['defesas'][name]['calibracao'], 'Calibração divergente')
        epsilon=float(aa['epsilon']); noise_dim=int(aa['noise_dim']); dim=int(aa['n_features'])
        require(epsilon==float(run.config['treinamento']['epsilon']) and dim==X.shape[1], 'Configuração divergente')
        attackers={}
        for name, info in rec['atacantes'].items():
            if name=='A0_A20': model=Atacante(noise_dim=noise_dim,output_dim=dim)
            elif name in ('A1_rep_1042','A1_rep_1043','A1_rep_1044'): model=AtacanteCondicional(noise_dim=noise_dim,input_dim=dim)
            elif name=='GAN_E9': model=init_gan(run.path,s,aa)
            else: raise ValueError('Modelo inesperado')
            actual=frozen_record(model,Path(info['checkpoint']),info['sha256'])
            require(actual==info,'Checkpoint divergente do preflight')
            attackers[name]=model
        require(set(attackers)=={'A0_A20','A1_rep_1042','A1_rep_1043','A1_rep_1044','GAN_E9'}, 'Atacantes incompletos')
        ids=run.test_ids; labels=y[ids]; mal=labels==1
        require(len(ids)==rec['n_test_somente_contagem'] and mal.any() and (~mal).any(),'Teste inválido')
        # Um único espaço padronizado para todos os modelos.
        x=torch.from_numpy(np.asarray(run.pre.scaler.transform(X[ids]),dtype=np.float32))
        require(torch.isfinite(x).all().item(),'Entrada não finita')
        clean={k:predict(m,x,thresholds[k],1024) for k,m in defenders.items()}
        common=np.logical_and.reduce([v[mal] for v in clean.values()])
        entry={'seed':s,'epsilon':epsilon,'n_test':len(ids),'n_ddos':int(mal.sum()),
               'n_benign':int((~mal).sum()),'noise_seed':111000+s,'baseline':{},'comparacoes':[]}
        for k,v in clean.items():
            matrix=[[int((~v & ~mal).sum()),int((v & ~mal).sum())],[int((~v & mal).sum()),int((v & mal).sum())]]
            expected=reference[s,k]['confusion_matrix']
            entry['baseline'][k]={'confusion_matrix':matrix,'matriz_e10b':expected,'reproduzido':matrix==expected,
                                   'fpr':float(v[~mal].mean()),'recall':float(v[mal].mean())}
            # Registra explicitamente divergências numéricas caso a padronização compartilhada altere decisões.
        xm=x[torch.from_numpy(mal)]
        with torch.inference_mode():
            for name,model in attackers.items():
                rng=torch.Generator(device='cpu').manual_seed(entry['noise_seed'])
                predictions={k:[] for k in defenders}; max_delta=0.
                for st in range(0,len(xm),1024):
                    xb=xm[st:st+1024]
                    z=torch.randn(len(xb),noise_dim,generator=rng)
                    if name=='GAN_E9': altered=model(xb,z)
                    elif name=='A0_A20': altered=xb+epsilon*model(z)
                    else: altered=xb+epsilon*model(xb,z)
                    require(altered.shape==xb.shape and torch.isfinite(altered).all().item(),'Saída inválida')
                    delta=float((altered-xb).abs().max())
                    require(delta<=epsilon+1e-5,'Orçamento E0 excedido')
                    max_delta=max(max_delta,delta)
                    for k,d in defenders.items(): predictions[k].append(predict(d,altered,thresholds[k],1024))
                for k,parts in predictions.items():
                    entry['comparacoes'].append({'atacante':name,'defesa':k,'delta_linf_max':max_delta,
                                                 **transitions(clean[k][mal],np.concatenate(parts),common)})
                print(f'[E11-A] seed={s}: {name} avaliado',flush=True)
        result['seeds'].append(entry)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    dest=args.output_dir/'e11a_resultados.json'
    with dest.open('x',encoding='utf-8') as f: json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(dest)


if __name__=='__main__':
    main()
