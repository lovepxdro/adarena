"""E11-B0: avaliação exploratória de fusão de scores, sem treinamento."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
import torch
from e3_preflight import preparar
from e4_preflight import header, read_chunks, schema_report
from e4_piloto import (FAMILIAS, EXCLUIDO, IndiceIntersecao, labels_padronizados,
                      mascara_avaliavel, verificar_baseline)
from e6_preflight import sha256, sha_ids, split_benign_validation
from e10b_avaliacao import read_json, require, metrics, infer, load_models
from e10_preflight import calibrate_threshold

BASE = ('D20', 'AE', 'GAN')
HYBRIDS = {'D20_AE': 'AE', 'D20_GAN': 'GAN'}


def percentile(reference, values):
    """ECDF right-continuous: fraction of reference scores <= value."""
    ref = np.asarray(reference, dtype=np.float64)
    x = np.asarray(values, dtype=np.float64)
    if ref.ndim != 1 or not ref.size or x.ndim != 1 or not np.isfinite(ref).all() or not np.isfinite(x).all():
        raise ValueError('Scores inválidos')
    if np.any(ref[1:] < ref[:-1]):
        raise ValueError('Referência deve estar ordenada')
    return np.searchsorted(ref, x, side='right').astype(np.float64) / ref.size


def fused(refs, values, other):
    return np.maximum(percentile(refs['D20'], values['D20']),
                      percentile(refs[other], values[other]))


def score_all(models, scaler, raw, batch_size, *, cast64=False):
    return {name: infer(models[name], scaler, raw, name, batch_size,
                        cast64=cast64 or name=='D20') for name in BASE}


def fit_fusion(models, run, X, y, target, batch_size):
    early, cal = split_benign_validation(run.val_ids, y, run.seed)
    require(not np.intersect1d(early,cal).size and np.all(y[early]==0) and np.all(y[cal]==0), 'Partições de fusão inválidas')
    refs = {name: np.sort(v) for name,v in score_all(models,run.pre.scaler,X[early],batch_size).items()}
    cal_scores = score_all(models,run.pre.scaler,X[cal],batch_size)
    result = {'n_early':len(early), 'n_calibration':len(cal), 'early_sha256':sha_ids(early),
              'calibration_sha256':sha_ids(cal), 'modelos':{}}
    for name, other in HYBRIDS.items():
        values = fused(refs,cal_scores,other)
        rule = calibrate_threshold(values,target)
        pred = values >= rule['threshold']
        require(float(pred.mean())==rule['fpr_alcancado'], 'Calibração híbrida inconsistente')
        rule.update(n_scores_distintos=int(np.unique(values).size),
                    n_scores_saturados=int((values==1).sum()),
                    diferenca_fpr=rule['fpr_alcancado']-target,
                    fpr_exato=rule['fpr_alcancado']==target)
        result['modelos'][name]=rule
    return refs,result


def evaluate_all(labels, values, refs, thresholds):
    values=dict(values)
    for name,other in HYBRIDS.items():
        values[name]=fused(refs,values,other)
    return {name:metrics(labels,values[name],thresholds[name]) for name in (*BASE,*HYBRIDS)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--e11-preflight',type=Path,default=Path('models/e11/preflight/e11_preflight.json'))
    p.add_argument('--campaign',type=Path,help='Manifesto E10-C auditado no E11-P para lotes adicionais')
    p.add_argument('--reference',type=Path,default=Path('models/e10/avaliacao/e10b_resultados.json'))
    p.add_argument('--preflight',type=Path,default=Path('models/e10/preflight/e10_preflight.json'))
    p.add_argument('--pilot',type=Path,default=Path('models/e10/piloto/e10a_resultados.json'))
    p.add_argument('--e4-audit',type=Path,default=Path('models/e4/preflight/auditoria_dataset.json'))
    p.add_argument('--wednesday',type=Path,default=Path('data/DoS-Wednesday-no-metadata.parquet'))
    p.add_argument('--runs-root',type=Path,default=Path('models/e0/experiments'))
    p.add_argument('--config-dir',type=Path,default=Path('configs/e0'))
    p.add_argument('--output-dir',type=Path,default=Path('models/e11/hibrido_piloto'))
    p.add_argument('--batch-size',type=int,default=1024)
    p.add_argument('--chunksize',type=int,default=25000)
    args=p.parse_args()
    require(min(args.batch_size,args.chunksize)>0,'Tamanhos de lote inválidos')
    require(not args.output_dir.exists(),'Diretório de saída já existe')
    pre,pilot,e4=map(read_json,(args.preflight,args.pilot,args.e4_audit))
    require(pre['experimento']=='E10-P' and pre['status']=='aprovado' and pilot['experimento']=='E10-A' and pilot['status']=='concluido','Etapas anteriores não aprovadas')
    require(sha256(args.preflight)==pilot['preflight_sha256'],'Hash preflight divergente')
    require(sha256(Path(__file__).with_name('e6_preflight.py'))==pre['auditoria_script_sha256'],'Script de auditoria divergente')
    previous=read_json(args.reference)
    e11=read_json(args.e11_preflight)
    require(e11['experimento']=='E11-P' and e11['status']=='aprovado','E11-P não aprovado')
    require(previous['experimento']=='E10-B' and previous['status']=='concluido','E10-B inválido')
    require(sha256(args.e4_audit)==e11['relatorios_sha256']['e4_audit'],'Hash E4 divergente')
    if args.campaign is None:
        for key,path in [('e10_pre',args.preflight),('e10_train',args.pilot),('e10_eval',args.reference)]:
            require(sha256(path)==e11['relatorios_sha256'][key],f'Hash E11-P divergente: {key}')
    else:
        require(sha256(args.campaign)==e11['relatorios_sha256']['e10_campaign'],'Hash E10-C divergente')
        campaign=read_json(args.campaign)
        require(campaign['experimento']=='E10-C' and campaign['status']=='concluido','E10-C incompleto')
        matches=[l for l in campaign['lotes'] if all(sha256(path)==l[key] for key,path in [('preflight_sha256',args.preflight),('treino_sha256',args.pilot),('avaliacao_sha256',args.reference)])]
        require(len(matches)==1,'Lote não identificado no manifesto E10-C')
        require(sorted(matches[0]['seeds'])==sorted(previous['seeds']),'Seeds do lote divergentes')
        require(previous['preflight_sha256']==sha256(args.preflight) and previous['pilot_sha256']==sha256(args.pilot),'Proveniência E10-B divergente')
    prior={(r['seed'],r['dominio'],r['model']):r for r in previous['metricas']}
    audit=pre['auditoria_e0']
    require(audit['status']=='aprovado','Auditoria E0 não aprovada')
    aud={r['seed']:r for r in audit['seeds']}
    pil={r['seed']:r for r in pilot['seeds']}
    require(set(aud)==set(pil) and len(aud)==len(audit['seeds'])==len(pilot['seeds']) and bool(aud),'Seeds divergentes')
    seeds=tuple(sorted(aud))
    require(seeds==tuple(sorted(previous['seeds'])),'Seeds E10-B divergentes')
    if args.campaign is None:
        require(seeds==(20,42),'E11-B0 reservado às seeds 20 e 42')
    else:
        require(set(seeds)<=set(campaign['seeds_novas']),'Seeds fora das replicações adicionais')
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
    refs, fusion = {}, {}
    for s,run in runs.items():
        models[s],thresholds[s],reproduction[s]=load_models(run,pil[s],aud[s],args.batch_size,X,y)
        reproduction[s]['baseline_e0']=verificar_baseline(run,models[s]['D20'],X,y,2048)
        require(all(reproduction[s][n]==previous['reproducao'][str(s)][n] for n in BASE),'Calibração E10-B divergente')
        for model in models[s].values():
            model.eval().requires_grad_(False)
        refs[s],fusion[s]=fit_fusion(models[s],run,X,y,pil[s]['fpr_d20'],args.batch_size)
        thresholds[s].update({name:r['threshold'] for name,r in fusion[s]['modelos'].items()})
        print(f'[E11-B0] seed={s}: calibração híbrida concluída',flush=True)
    rows=[]
    for s,run in runs.items():
        ids=run.test_ids
        labels=np.where(y[ids]==0,'Benign','DDoS')
        values=score_all(models[s],run.pre.scaler,X[ids],args.batch_size)
        for name,row in evaluate_all(labels,values,refs[s],thresholds[s]).items():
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
            print(f'[E11-B0] Wednesday: {total} linhas processadas',flush=True)
    require(total==e4['auditoria']['n_linhas']==audit['destino_auditado_sem_tuning']['n_linhas_metadata'] and dict(all_labels)==e4['auditoria']['rotulos_originais_apos_strip'],'Contagens Wednesday divergentes')
    retained={}
    for s in seeds:
        labels=np.concatenate(labels_by_seed[s])
        counts=Counter(labels.tolist())
        require(all(counts[k]>0 and counts[k]==all_labels[k]-overlaps[s][k] for k in FAMILIAS),'Contagens elegíveis divergentes')
        retained[s]=dict(counts)
        values={name:np.concatenate(scores_by_seed[s][name]) for name in BASE}
        for name,row in evaluate_all(labels,values,refs[s],thresholds[s]).items():
            rows.append({'seed':s,'dominio':'Wednesday','model':name,**row})
    for row in rows:
        if row['model'] in BASE:
            key=(row['seed'],row['dominio'],row['model'])
            require(row['confusion_matrix']==prior[key]['confusion_matrix'] and row['familias']==prior[key]['familias'],f'Baseline E10-B divergente: {key}')
    require(len(rows)==len(seeds)*2*5,'Número de avaliações divergente')
    result={'experimento':'E11-B0','status':'concluido','seeds':list(seeds),'pilot_sha256':sha256(args.pilot),
            'preflight_sha256':sha256(args.preflight),'e4_audit_sha256':sha256(args.e4_audit),
            'dataset_friday_sha256':pilot['dataset_sha256'],'dataset_wednesday_sha256':dest_hash,
            'sem_treino':True,'limiares_individuais_preservados':True,'fusao_calibrada':fusion,
            'e11_preflight_sha256':sha256(args.e11_preflight),'reference_e10b_sha256':sha256(args.reference),'reproducao':reproduction,'wednesday':{
                'n_total':total,'rotulos':dict(all_labels),'excluidas_treino_e0_por_classe':{s:dict(c) for s,c in overlaps.items()},
                'heartbleed_excluido_adicional':{s:all_labels[EXCLUIDO]-overlaps[s][EXCLUIDO] for s in seeds},
                'retidas_por_classe':retained,'coincidencias_retidas_validacao_e0':{s:dict(c) for s,c in val_overlaps.items()}},
            'observacao':'Exploratório em testes já examinados. Fusão fixa max de ECDFs da seleção benigna, limiar mais próximo do FPR D20 na calibração (empate favorece menor FPR). ECDF discreta pode gerar empates/saturação e FPR não exato. Sem ajuste em teste. Filtragem E4; coincidências com validação apenas diagnosticadas. AUPRC = average precision.',
            'metricas':rows}
    if args.campaign is not None:
        result['experimento']='E11-B1-lote'
        result['e10_campaign_sha256']=sha256(args.campaign)
    require(json.loads(json.dumps(result['wednesday']))==previous['wednesday'],'População Wednesday difere de E10-B')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    result['referencias_ecdf']={}
    for seed in seeds:
        path=args.output_dir/f'seed_{seed}_ecdf.npz'
        np.savez_compressed(path,**refs[seed])
        result['referencias_ecdf'][seed]={'path':str(path),'sha256':sha256(path)}
    with (args.output_dir/'e11b0_resultados.json').open('x',encoding='utf-8') as f:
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
    print(f'[E11-B0] Concluído: {args.output_dir}')


if __name__=='__main__':
    main()
