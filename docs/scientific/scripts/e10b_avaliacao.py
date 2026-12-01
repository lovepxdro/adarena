"""E10-B: avaliação offline dos checkpoints congelados E10-A e D20.
Reutiliza a filtragem de Wednesday do E4. Nenhum treino ou recalibração.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, matthews_corrcoef

from e3_preflight import preparar
from e4_preflight import header, read_chunks, schema_report
from e4_piloto import (FAMILIAS, EXCLUIDO, IndiceIntersecao, labels_padronizados,
                      mascara_avaliavel, carregar_defender, verificar_baseline)
from e6_preflight import sha256, sha_ids, split_benign_validation
from e10a_piloto import scores as reconstruction_scores
from gan.e10_gan import GANDefensora


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def metrics(labels, scores, threshold):
    labels = np.asarray(labels, dtype=str)
    scores = np.asarray(scores, dtype=np.float64)
    require(scores.shape == labels.shape and np.isfinite(scores).all(), 'Scores inválidos')
    require(np.isfinite(threshold), 'Limiar inválido')
    y = labels != 'Benign'
    require(y.any() and (~y).any(), 'Avaliação exige ambas as classes')
    pred = scores >= threshold
    tn, fp, fn, tp = (int(m.sum()) for m in ((~y)&(~pred), (~y)&pred, y&(~pred), y&pred))
    families = {}
    for lab in sorted(set(labels)):
        mask = labels == lab
        n = int(mask.sum())
        pos = int(pred[mask].sum())
        families[lab] = {'n': n, 'pred_ataque': pos, 'taxa': pos/n,
                         'tipo_taxa': 'FPR' if lab == 'Benign' else 'recall'}
    return {'n': len(y), 'threshold': float(threshold), 'confusion_matrix': [[tn,fp],[fn,tp]],
            'fpr': fp/(fp+tn), 'recall': tp/(tp+fn),
            'precision': tp/(tp+fp) if tp+fp else 0.,
            'f1': 2*tp/(2*tp+fp+fn), 'mcc': float(matthews_corrcoef(y,pred)),
            'accuracy': (tp+tn)/len(y), 'auroc': float(roc_auc_score(y,scores)),
            'auprc_ap': float(average_precision_score(y,scores)),
            'prevalencia_ataque': float(y.mean()),
            'recall_macro_familias': float(np.mean([v['taxa'] for k,v in families.items() if k!='Benign'])),
            'familias': families}


@torch.inference_mode()
def infer(model, scaler, raw, kind, batch_size, *, cast64=False):
    parts = []
    model.eval()
    for start in range(0,len(raw),batch_size):
        data = raw[start:start+batch_size]
        if cast64:
            data = np.asarray(data,dtype=np.float64)
        x = np.asarray(scaler.transform(data),dtype=np.float32)
        require(np.isfinite(x).all(), 'Features não finitas após scaler')
        p = model(torch.from_numpy(x)).reshape(-1).cpu().numpy().astype(np.float64)
        require(len(p)==len(x) and np.isfinite(p).all(), 'Inferência inválida')
        if kind=='D20':
            require(((p>=0)&(p<=1)).all(), 'Probabilidades D20 inválidas')
        else:
            require((p>=0).all(), 'MSE negativo')
        parts.append(p)
    return np.concatenate(parts) if parts else np.empty(0,dtype=np.float64)


def load_models(run, pilot, audit, batch_size, X, y):
    s = run.seed
    require(sha256(run.path/'preprocessador/scaler.pkl') == audit['scaler_sha256'], f'Seed {s}: scaler divergente')
    require(sha256(run.path/'checkpoints/defensor_rodada_20.pth') == audit['d20_sha256'], f'Seed {s}: D20 divergente')
    for ids, key in [(run.train_ids,'train_ids_sha256'),(run.val_ids,'val_ids_sha256'),(run.test_ids,'test_ids_sha256')]:
        require(sha_ids(ids)==audit[key], f'Seed {s}: split divergente {key}')
    early, cal = split_benign_validation(run.val_ids,y,s)
    require(sha_ids(early)==audit['val_early_sha256'] and sha_ids(cal)==audit['val_calibration_sha256'], 'Validação divergente')
    subset = run.train_ids[y[run.train_ids]==0]
    n = pilot['n_train_benign']
    require(0<n<=len(subset), 'Subconjunto inválido')
    if n<len(subset):
        subset=np.sort(np.random.default_rng(102000+s).choice(subset,n,replace=False))
    require(sha_ids(subset)==pilot['train_subset_sha256'], 'Subconjunto de treino divergente')
    models = {'D20': carregar_defender(run)}
    thresholds = {'D20': float(run.config['treinamento']['classification_threshold'])}
    require(thresholds['D20']==.5,'Limiar D20 difere do preflight')
    cal_raw = X[cal]
    cal_scaled = torch.from_numpy(run.pre.scaler.transform(cal_raw).astype(np.float32))
    # Mesma operação e tamanho de lote do E10-A na reprodução da calibração.
    d20_cal = infer(models['D20'],run.pre.scaler,cal_raw,'D20',2048)
    require(float((d20_cal>=thresholds['D20']).mean())==audit['val_calibration_fpr_d20']==pilot['fpr_d20'], 'FPR D20 divergente')
    reproduction = {'D20': {'fpr': pilot['fpr_d20']}}
    for name in ('AE','GAN'):
        record = pilot['models'][name]
        path = Path(record['checkpoint'])
        require(sha256(path)==record['sha256_checkpoint'], f'Checkpoint {name} divergente')
        cp = torch.load(path,map_location='cpu',weights_only=True)
        for k,v in {'seed':s,'model':name,'input_dim':X.shape[1],'latent_dim':16,
                    'lambda_adv':record['lambda_adv'],'best_epoch':record['best_epoch'],
                    'threshold':record['calibration']['threshold']}.items():
            require(cp[k]==v,f'Checkpoint {name}: metadado divergente {k}')
        model = GANDefensora(input_dim=cp['input_dim'],latent_dim=cp['latent_dim'])
        model.load_state_dict(cp['state_dict'],strict=True)
        model.eval().requires_grad_(False)
        models[name] = model
        thresholds[name] = float(cp['threshold'])
        values = reconstruction_scores(model,cal_scaled)
        positive = int((values>=thresholds[name]).sum())
        require(positive==record['calibration']['n_positivos'] and len(values)==record['calibration']['n'],f'Calibração {name} não reproduzida')
        reproduction[name] = {'fpr':positive/len(values),'n_positivos':positive,'sha256_checkpoint':record['sha256_checkpoint']}
    return models,thresholds,reproduction


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preflight',type=Path,default=Path('models/e10/preflight/e10_preflight.json'))
    p.add_argument('--pilot',type=Path,default=Path('models/e10/piloto/e10a_resultados.json'))
    p.add_argument('--e4-audit',type=Path,default=Path('models/e4/preflight/auditoria_dataset.json'))
    p.add_argument('--wednesday',type=Path,default=Path('data/DoS-Wednesday-no-metadata.parquet'))
    p.add_argument('--runs-root',type=Path,default=Path('models/e0/experiments'))
    p.add_argument('--config-dir',type=Path,default=Path('configs/e0'))
    p.add_argument('--output-dir',type=Path,default=Path('models/e10/avaliacao'))
    p.add_argument('--batch-size',type=int,default=1024)
    p.add_argument('--chunksize',type=int,default=25000)
    args=p.parse_args()
    require(min(args.batch_size,args.chunksize)>0,'Tamanhos de lote inválidos')
    require(not args.output_dir.exists(),'Diretório de saída já existe')
    pre,pilot,e4=map(read_json,(args.preflight,args.pilot,args.e4_audit))
    require(pre['experimento']=='E10-P' and pre['status']=='aprovado' and pilot['experimento']=='E10-A' and pilot['status']=='concluido','Etapas anteriores não aprovadas')
    require(sha256(args.preflight)==pilot['preflight_sha256'],'Hash preflight divergente')
    require(sha256(Path(__file__).with_name('e6_preflight.py'))==pre['auditoria_script_sha256'],'Script de auditoria divergente')
    audit=pre['auditoria_e0']
    require(audit['status']=='aprovado','Auditoria E0 não aprovada')
    aud={r['seed']:r for r in audit['seeds']}
    pil={r['seed']:r for r in pilot['seeds']}
    require(set(aud)==set(pil) and len(aud)==len(audit['seeds'])==len(pilot['seeds']) and bool(aud),'Seeds divergentes')
    seeds=tuple(sorted(aud))
    torch.set_num_threads(pilot['threads'])
    torch.use_deterministic_algorithms(True)
    require(str(torch.__version__)==pilot['torch_version'],'Versão PyTorch difere do piloto')
    X,y,features,runs,n_removed=preparar(seeds,args.runs_root,args.config_dir)
    require(features==audit['features'] and len(X)==audit['n_apos_deduplicacao'] and n_removed==audit['n_duplicatas_e0'],'Origem divergente')
    require(set(np.unique(y))=={0,1},'Rótulos Friday inválidos')
    for run in runs.values():
        require(sha256(Path(run.config['dataset_config']['source']))==pilot['dataset_sha256'],'Hash Friday divergente')
    dest_hash=sha256(args.wednesday)
    require(dest_hash==e4['sha256']==audit['destino_auditado_sem_tuning']['sha256'],'Hash Wednesday divergente')
    require(e4['estado']=='apto_a_validacao_semantica' and not e4['qualidade_features_com_problemas'],'Auditoria E4 inválida')
    require(e4['auditoria']['duplicatas_checadas'] and not e4['auditoria'].get('possiveis_duplicatas_hash64',0),'Duplicatas Wednesday não auditadas/resolvidas')
    schema=schema_report(header(args.wednesday),features)
    require(schema['status']=='compativel_nomes' and schema['mesma_ordem'] and schema==e4['schema'],'Schema Wednesday divergente')
    models,thresholds,reproduction={}, {}, {}
    for s,run in runs.items():
        models[s],thresholds[s],reproduction[s]=load_models(run,pil[s],aud[s],args.batch_size,X,y)
        reproduction[s]['baseline_e0']=verificar_baseline(run,models[s]['D20'],X,y,2048)
        print(f'[E10-B] seed={s}: artefatos, calibração e D20 reproduzidos',flush=True)
    rows=[]
    for s,run in runs.items():
        ids=run.test_ids
        labels=np.where(y[ids]==0,'Benign','DDoS')
        for name,model in models[s].items():
            values=infer(model,run.pre.scaler,X[ids],name,args.batch_size,cast64=(name=='D20'))
            row=metrics(labels,values,thresholds[s][name])
            if name=='D20':
                require(row['confusion_matrix']==reproduction[s]['baseline_e0']['confusion_matrix'],'D20 Friday: matriz divergente')
            rows.append({'seed':s,'dominio':'Friday','model':name,**row})
    # Mesmo critério E4: exclusão do treino E0 completo e Heartbleed.
    indice=IndiceIntersecao(X,{s:r.train_ids for s,r in runs.items()})
    # Diagnóstico adicional de coincidências com a validação E0, sem mudar a população E4.
    val_index=IndiceIntersecao(X,{s:r.val_ids for s,r in runs.items()})
    labels_by_seed={s:[] for s in seeds}
    scores_by_seed={s:{n:[] for n in models[s]} for s in seeds}
    overlaps={s:Counter() for s in seeds}
    val_overlaps={s:Counter() for s in seeds}
    all_labels=Counter()
    total=0
    for part in read_chunks(args.wednesday,args.chunksize):
        labels=labels_padronizados(part[schema['label_col_original']]).to_numpy(dtype=str)
        require(not(set(labels)-set(FAMILIAS)-{EXCLUIDO}),'Rótulo Wednesday inesperado')
        raw=np.asarray(part.loc[:,features],dtype=np.float64)
        require(np.isfinite(raw).all(),'Wednesday contém valores inválidos')
        all_labels.update(labels.tolist())
        ids,hit=indice.localizar(raw)
        vi,vh=val_index.localizar(raw)
        for s,run in runs.items():
            overlap=indice.mascara(s,ids,hit)
            keep=mascara_avaliavel(labels,overlap)
            overlaps[s].update(labels[overlap].tolist())
            val_overlaps[s].update(labels[keep & val_index.mascara(s,vi,vh)].tolist())
            labels_by_seed[s].append(labels[keep])
            for name,model in models[s].items():
                scores_by_seed[s][name].append(infer(model,run.pre.scaler,raw[keep],name,args.batch_size,cast64=True))
        total+=len(part)
        if total%(args.chunksize*4)<len(part):
            print(f'[E10-B] Wednesday: {total} linhas processadas',flush=True)
    require(total==e4['auditoria']['n_linhas']==audit['destino_auditado_sem_tuning']['n_linhas_metadata'] and dict(all_labels)==e4['auditoria']['rotulos_originais_apos_strip'],'Contagens Wednesday divergentes')
    retained={}
    for s in seeds:
        labels=np.concatenate(labels_by_seed[s])
        counts=Counter(labels.tolist())
        require(all(counts[k]>0 and counts[k]==all_labels[k]-overlaps[s][k] for k in FAMILIAS),'Contagens elegíveis divergentes')
        retained[s]=dict(counts)
        for name in models[s]:
            values=np.concatenate(scores_by_seed[s][name])
            rows.append({'seed':s,'dominio':'Wednesday','model':name,**metrics(labels,values,thresholds[s][name])})
    result={'experimento':'E10-B','status':'concluido','seeds':list(seeds),'pilot_sha256':sha256(args.pilot),
            'preflight_sha256':sha256(args.preflight),'e4_audit_sha256':sha256(args.e4_audit),
            'dataset_friday_sha256':pilot['dataset_sha256'],'dataset_wednesday_sha256':dest_hash,
            'sem_treino_ou_recalibracao':True,'reproducao':reproduction,'wednesday':{
                'n_total':total,'rotulos':dict(all_labels),'excluidas_treino_e0_por_classe':{s:dict(c) for s,c in overlaps.items()},
                'heartbleed_excluido_adicional':{s:all_labels[EXCLUIDO]-overlaps[s][EXCLUIDO] for s in seeds},
                'retidas_por_classe':retained,'coincidencias_retidas_validacao_e0':{s:dict(c) for s,c in val_overlaps.items()}},
            'observacao':'Piloto de duas seeds. Filtragem E4 por igualdade exata de features e exclusão Heartbleed; não prova independência dos fluxos. Coincidências com validação apenas diagnosticadas. Mudança conjunta de dia e família. AUPRC calculada como average precision. FPR equiparado na calibração, não no teste.',
            'metricas':rows}
    args.output_dir.mkdir(parents=True,exist_ok=False)
    with (args.output_dir/'e10b_resultados.json').open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
    fields=['seed','dominio','model','n','threshold','fpr','recall','precision','f1','mcc','accuracy','auroc','auprc_ap','prevalencia_ataque','recall_macro_familias']
    with (args.output_dir/'metricas.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)
    with (args.output_dir/'metricas_por_familia.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['seed','dominio','model','familia','n','pred_ataque','taxa','tipo_taxa']); writer.writeheader()
        for row in rows:
            for lab,values in row['familias'].items():
                writer.writerow({**{k:row[k] for k in ('seed','dominio','model')},'familia':lab,**values})
    for r in rows:
        print(f"seed={r['seed']} {r['dominio']} {r['model']} FPR={r['fpr']:.2%} recall={r['recall']:.2%} MCC={r['mcc']:.4f}")
    print(f'[E10-B] Concluído: {args.output_dir}')


if __name__=='__main__':
    main()
