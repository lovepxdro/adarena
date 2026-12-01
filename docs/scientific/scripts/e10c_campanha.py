"""E10-C: replicações pareadas congeladas, reutilizando E10-P/A/B sem alterações."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import subprocess
import sys

ALL = (1,2,3,4,5,6,7,8,9,10,20,40,42,80,100)
PILOT = (20,42)
GROUPS = ((1,2,3,4),(5,6,7,8),(9,10,40),(80,100))
CONFIG = {'epochs':10,'batch_size':128,'max_train_samples':10000,'lr':.0002,
          'betas':[.5,.999],'lambda_adv':.1,'latent_dim':16,'threads':1}
METRICS = ('fpr','recall','recall_macro_familias','f1','mcc','auroc','auprc_ap','precision','accuracy')
MODELS = ('D20','AE','GAN')
DOMAINS = ('Friday','Wednesday')
SCRIPTS = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    path = Path(path)
    require(not path.exists(), f'Não sobrescrever: {path}')
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def launch(script, args):
    cmd = [sys.executable,str(SCRIPTS/script),*map(str,args)]
    print('[E10-C] '+ ' '.join(cmd),flush=True)
    subprocess.run(cmd,check=True)


def check_pre(pre, seeds):
    require(pre['experimento']=='E10-P' and pre['status']=='aprovado','Preflight não aprovado')
    require(sorted(r['seed'] for r in pre['auditoria_e0']['seeds'])==sorted(seeds),'Seeds preflight divergentes')
    require(all(r['status']=='aprovado' for r in pre['auditoria_e0']['seeds']),'Auditoria não aprovada')


def check_train(train, pre_path, seeds, reference):
    require(train['experimento']=='E10-A' and train['status']=='concluido','Treino incompleto')
    require(train['preflight_sha256']==digest(pre_path),'Hash do preflight divergente')
    require(all(train[k]==v for k,v in CONFIG.items()),'Protocolo de treino divergente')
    for k in ('dataset_sha256','torch_version','selecao'):
        require(train[k]==reference[k],f'Treino difere do piloto em {k}')
    require(sorted(r['seed'] for r in train['seeds'])==sorted(seeds),'Seeds de treino divergentes')
    for row in train['seeds']:
        require(row['n_train_benign']==10000,'Subconjunto de treino divergente')
        require(set(row['models'])=={'AE','GAN'},'Modelos divergentes')
        for m in row['models'].values():
            require(digest(m['checkpoint'])==m['sha256_checkpoint'],'Checkpoint divergente')


def check_eval(ev, pre_path, train_path, seeds, reference):
    require(ev['experimento']=='E10-B' and ev['status']=='concluido' and ev['sem_treino_ou_recalibracao'],'Avaliação incompleta')
    require(ev['preflight_sha256']==digest(pre_path) and ev['pilot_sha256']==digest(train_path),'Proveniência da avaliação divergente')
    require(sorted(ev['seeds'])==sorted(seeds),'Seeds da avaliação divergentes')
    for k in ('dataset_friday_sha256','dataset_wednesday_sha256','e4_audit_sha256'):
        require(ev[k]==reference[k],f'Avaliação difere do piloto em {k}')
    expected={(s,d,m) for s in seeds for d in DOMAINS for m in MODELS}
    actual={(r['seed'],r['dominio'],r['model']) for r in ev['metricas']}
    require(expected==actual and len(ev['metricas'])==len(expected),'Métricas ausentes ou duplicadas')
    require(all(ev['reproducao'][str(s)]['baseline_e0']['reproduzido'] for s in seeds),'D20 não reproduzido')
    for r in ev['metricas']:
        require(all(math.isfinite(r[k]) for k in METRICS),'Métrica não finita')


def describe(values):
    return {'n':len(values),'media':st.mean(values),'dp_amostral':st.stdev(values) if len(values)>1 else None,
            'mediana':st.median(values),'min':min(values),'max':max(values)}


def summarize(rows, seeds):
    index={(r['seed'],r['dominio'],r['model']):r for r in rows}
    out={}
    for domain in DOMAINS:
        def group(model):
            return [index[s,domain,model] for s in seeds]
        summary={}
        for model in MODELS:
            rs=group(model)
            families=sorted(rs[0]['familias'])
            require(all(set(r['familias'])==set(families) for r in rs),'Famílias divergentes')
            summary[model]={'metricas':{k:describe([r[k] for r in rs]) for k in METRICS},
                            'familias':{f:describe([r['familias'][f]['taxa'] for r in rs]) for f in families}}
        pairs={}
        for a,b in (('GAN','AE'),('AE','D20'),('GAN','D20')):
            pair={}
            for k in METRICS:
                deltas=[x[k]-y[k] for x,y in zip(group(a),group(b))]
                # Signed difference is always A-B. Lower is preferable only for FPR.
                signed=[-v if k=='fpr' else v for v in deltas]
                pair[k]={**describe(deltas),'vitorias_a':sum(v>1e-12 for v in signed),
                         'empates':sum(abs(v)<=1e-12 for v in signed),'derrotas_a':sum(v<-1e-12 for v in signed)}
            pairs[f'{a}_menos_{b}']=pair
        out[domain]={'modelos':summary,'diferencas_pareadas':pairs}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=Path('models/e10/campanha'))
    p.add_argument('--pilot-preflight',type=Path,default=Path('models/e10/preflight/e10_preflight.json'))
    p.add_argument('--pilot-train',type=Path,default=Path('models/e10/piloto/e10a_resultados.json'))
    p.add_argument('--pilot-eval',type=Path,default=Path('models/e10/avaliacao/e10b_resultados.json'))
    p.add_argument('--runs-root',type=Path,default=Path('models/e0/experiments'))
    p.add_argument('--config-dir',type=Path,default=Path('configs/e0'))
    p.add_argument('--e4-audit',type=Path,default=Path('models/e4/preflight/auditoria_dataset.json'))
    p.add_argument('--wednesday',type=Path,default=Path('data/DoS-Wednesday-no-metadata.parquet'))
    args=p.parse_args()
    pre,train,ev=map(read,(args.pilot_preflight,args.pilot_train,args.pilot_eval))
    check_pre(pre,PILOT)
    check_train(train,args.pilot_preflight,PILOT,train)
    check_eval(ev,args.pilot_preflight,args.pilot_train,PILOT,ev)
    require(digest(args.wednesday)==ev['dataset_wednesday_sha256'] and digest(args.e4_audit)==ev['e4_audit_sha256'],'Artefatos E4 divergentes')
    require(digest(pre['auditoria_e0']['origem'])==ev['dataset_friday_sha256']==train['dataset_sha256'],'Dataset Friday divergente')
    import torch
    require(str(torch.__version__)==train['torch_version'],'Versão PyTorch diferente do piloto')
    script_names=('e10c_campanha.py','e10_preflight.py','e10a_piloto.py','e10b_avaliacao.py','e6_preflight.py','e3_preflight.py','e4_preflight.py','e4_piloto.py')
    plan={'experimento':'E10-C','config':CONFIG,'piloto':list(PILOT),'lotes':[list(g) for g in GROUPS],
          'argumentos':{k:str(v) for k,v in vars(args).items()},
          'scripts_sha256':{name:digest(SCRIPTS/name) for name in script_names},
          'piloto_sha256':{k:digest(v) for k,v in [('preflight',args.pilot_preflight),('treino',args.pilot_train),('avaliacao',args.pilot_eval)]},
          'datasets_sha256':{'Friday':ev['dataset_friday_sha256'],'Wednesday':ev['dataset_wednesday_sha256']},
          'e4_audit_sha256':ev['e4_audit_sha256']}
    root=args.output_dir
    root.mkdir(parents=True,exist_ok=True)
    plan_path=root/'protocolo.json'
    if plan_path.exists():
        require(read(plan_path)==plan,'Protocolo existente difere; não misturar execuções')
    else:
        require(not any(root.iterdir()),'Diretório de campanha não vazio sem protocolo')
        write(plan_path,plan)
    rows=list(ev['metricas']); provenance=[]
    for i,seeds in enumerate(GROUPS,1):
        group=root/f'lote_{i:02d}'
        group.mkdir(exist_ok=True)
        pf=group/'preflight'/'e10_preflight.json'
        tr=group/'treino'/'e10a_resultados.json'
        va=group/'avaliacao'/'e10b_resultados.json'
        print(f'[E10-C] Lote {i}/{len(GROUPS)}: {seeds}',flush=True)
        if not pf.exists():
            launch('e10_preflight.py',['--runs-root',args.runs_root,'--seeds',*seeds,'--wednesday',args.wednesday,'--output-dir',pf.parent])
        check_pre(read(pf),seeds)
        if not tr.exists():
            require(not tr.parent.exists(),f'Treino parcial em {tr.parent}; mova apenas esta pasta para backup antes de retomar')
            launch('e10a_piloto.py',['--preflight',pf,'--runs-root',args.runs_root,'--output-dir',tr.parent,'--epochs',10,'--batch-size',128,'--max-train-samples',10000,'--lr',.0002,'--lambda-adv',.1,'--threads',1])
        check_train(read(tr),pf,seeds,train)
        if not va.exists():
            require(not va.parent.exists(),f'Avaliação parcial em {va.parent}; mova apenas esta pasta para backup antes de retomar')
            launch('e10b_avaliacao.py',['--preflight',pf,'--pilot',tr,'--runs-root',args.runs_root,'--config-dir',args.config_dir,'--e4-audit',args.e4_audit,'--wednesday',args.wednesday,'--output-dir',va.parent,'--batch-size',1024,'--chunksize',25000])
        e=read(va)
        check_eval(e,pf,tr,seeds,ev)
        rows.extend(e['metricas'])
        provenance.append({'seeds':list(seeds),'preflight':str(pf),'preflight_sha256':digest(pf),'treino':str(tr),'treino_sha256':digest(tr),'avaliacao':str(va),'avaliacao_sha256':digest(va),'wednesday':e['wednesday']})
    require(len(rows)==90 and {r['seed'] for r in rows}==set(ALL),'Campanha incompleta')
    new=[s for s in ALL if s not in PILOT]
    rows.sort(key=lambda r:(r['seed'],r['dominio'],r['model']))
    result={'experimento':'E10-C','status':'concluido','protocolo_sha256':digest(plan_path),'seeds':list(ALL),'seeds_novas':new,'seeds_piloto':list(PILOT),
            'observacao':'Replicações adicionais com partições sobrepostas do mesmo corpus; não são validações externas independentes. FPR equiparado apenas na calibração. Resumos descritivos por seed; sem testes de significância ou inferência populacional.',
            'lotes':provenance,'piloto_wednesday':ev['wednesday'],'metricas':rows,
            'resumos':{'novas_13':summarize(rows,new),'todas_15':summarize(rows,ALL),'pilotos_2':summarize(rows,PILOT)}}
    out=root/'e10c_resultados.json'
    if out.exists():
        require(read(out)==result,'Resultado consolidado existente divergente')
    else:
        write(out,result)
    fields=['seed','dominio','model','n','threshold',*METRICS,'prevalencia_ataque']
    with (root/'metricas.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    with (root/'metricas_por_familia.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['seed','dominio','model','familia','n','pred_ataque','taxa','tipo_taxa']); w.writeheader()
        for r in rows:
            for label,values in r['familias'].items():
                w.writerow({**{k:r[k] for k in ('seed','dominio','model')},'familia':label,**values})
    for domain,summary in result['resumos']['novas_13'].items():
        for model,v in summary['modelos'].items():
            print(f"{domain} {model}: recall={v['metricas']['recall']['media']:.2%} FPR={v['metricas']['fpr']['media']:.2%}")
    print(f'[E10-C] Concluído: {out}')


if __name__=='__main__':
    main()
