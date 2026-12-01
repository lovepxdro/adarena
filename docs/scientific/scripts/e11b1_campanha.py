"""E11-B1: replicar a fusão fixa do E11-B0 sem treinamento."""
from __future__ import annotations
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from e10c_campanha import (ALL, PILOT, GROUPS, DOMAINS, METRICS, SCRIPTS,
                           read, write, require, digest, describe, launch)

MODELS=('D20','AE','GAN','D20_AE','D20_GAN')


def verify(result,seeds,reference,preflight_hash,campaign_hash=None):
    require(result['status']=='concluido' and result['sem_treino'] and result['limiares_individuais_preservados'],'Resultado incompleto')
    require(sorted(result['seeds'])==sorted(seeds),'Seeds divergentes')
    require(result['e11_preflight_sha256']==preflight_hash,'E11-P divergente')
    require(result['experimento']==('E11-B1-lote' if campaign_hash else 'E11-B0'),'Etapa divergente')
    if campaign_hash:
        require(result['e10_campaign_sha256']==campaign_hash,'Campanha divergente')
    for k in ('dataset_friday_sha256','dataset_wednesday_sha256','e4_audit_sha256'):
        require(result[k]==reference[k],f'Hash divergente: {k}')
    expected={(s,d,m) for s in seeds for d in DOMAINS for m in MODELS}
    rows=result['metricas']; actual={(r['seed'],r['dominio'],r['model']) for r in rows}
    require(actual==expected and len(rows)==len(expected),'Avaliações ausentes/duplicadas')
    prior={(r['seed'],r['dominio'],r['model']):r for r in reference['metricas']}
    for r in rows:
        require(all(math.isfinite(r[k]) for k in METRICS),'Métrica inválida')
        key=(r['seed'],r['dominio'],r['model'])
        if r['model'] in MODELS[:3]:
            require(r['confusion_matrix']==prior[key]['confusion_matrix'] and r['familias']==prior[key]['familias'],'Baseline E10 divergente')
    require(set(result['fusao_calibrada'])=={str(s) for s in seeds},'Calibrações ausentes')
    require(set(result['referencias_ecdf'])=={str(s) for s in seeds},'ECDFs ausentes')
    for s in seeds:
        ref=result['referencias_ecdf'][str(s)]
        require(digest(ref['path'])==ref['sha256'],'ECDF divergente')
        rules=result['fusao_calibrada'][str(s)]['modelos']
        require(set(rules)==set(MODELS[3:]),'Regras híbridas ausentes')
        for m,rule in rules.items():
            require(rule['fpr_alvo']==reference['reproducao'][str(s)]['D20']['fpr'],'FPR alvo divergente')
            require(abs(rule['fpr_alcancado']-rule['n_positivos']/rule['n'])<1e-12,'FPR obtido inconsistente')
            require(all(r['threshold']==rule['threshold'] for r in rows if r['seed']==s and r['model']==m),'Limiar divergente')
    require(result['wednesday']==reference['wednesday'],'População Wednesday divergente')


def paired(a,b,lower=False):
    delta=[x-y for x,y in zip(a,b)]
    sign=[-v if lower else v for v in delta]
    return {**describe(delta),'vitorias_a':sum(v>1e-12 for v in sign),'empates':sum(abs(v)<=1e-12 for v in sign),'derrotas_a':sum(v<-1e-12 for v in sign)}


def summarize(rows,cal,seeds):
    idx={(r['seed'],r['dominio'],r['model']):r for r in rows}
    out={}
    for d in DOMAINS:
        group={m:[idx[s,d,m] for s in seeds] for m in MODELS}
        vals=lambda m,k:[r[k] for r in group[m]]
        families=sorted(group['D20'][0]['familias'])
        fvals=lambda m,f:[r['familias'][f]['taxa'] for r in group[m]]
        out[d]={'modelos':{m:{'metricas':{k:describe(vals(m,k)) for k in METRICS},'familias':{f:describe(fvals(m,f)) for f in families}} for m in MODELS},'diferencas_pareadas':{}}
        for a,b in itertools.combinations(reversed(MODELS),2):
            out[d]['diferencas_pareadas'][f'{a}_menos_{b}']={'metricas':{k:paired(vals(a,k),vals(b,k),k=='fpr') for k in METRICS},'familias':{f:paired(fvals(a,f),fvals(b,f),f=='Benign') for f in families}}
    out['calibracao']={}
    for m in MODELS[3:]:
        rules=[cal[str(s)]['modelos'][m] for s in seeds]
        delta=[r['diferenca_fpr'] for r in rules]
        out['calibracao'][m]={'desvio_fpr':describe(delta),'desvio_absoluto_fpr':describe([abs(v) for v in delta]),'n_exatos':sum(r['fpr_exato'] for r in rules),'n_acima':sum(v>0 for v in delta),'n_abaixo':sum(v<0 for v in delta)}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=Path('models/e11/hibrido_campanha'))
    p.add_argument('--campaign',type=Path,default=Path('models/e10/campanha/e10c_resultados.json'))
    p.add_argument('--e11-preflight',type=Path,default=Path('models/e11/preflight/e11_preflight.json'))
    p.add_argument('--pilot',type=Path,default=Path('models/e11/hibrido_piloto/e11b0_resultados.json'))
    p.add_argument('--pilot-reference',type=Path,default=Path('models/e10/avaliacao/e10b_resultados.json'))
    p.add_argument('--e4-audit',type=Path,default=Path('models/e4/preflight/auditoria_dataset.json'))
    p.add_argument('--wednesday',type=Path,default=Path('data/DoS-Wednesday-no-metadata.parquet'))
    p.add_argument('--runs-root',type=Path,default=Path('models/e0/experiments'))
    p.add_argument('--config-dir',type=Path,default=Path('configs/e0'))
    a=p.parse_args()
    e11,camp,pilot,ref=map(read,(a.e11_preflight,a.campaign,a.pilot,a.pilot_reference))
    eh,ch=digest(a.e11_preflight),digest(a.campaign)
    require(e11['status']=='aprovado' and ch==e11['relatorios_sha256']['e10_campaign'],'E10-C não auditado')
    require(camp['status']=='concluido' and sorted(camp['seeds'])==sorted(ALL) and [tuple(l['seeds']) for l in camp['lotes']]==list(GROUPS),'Manifesto E10-C divergente')
    require(digest(a.pilot_reference)==e11['relatorios_sha256']['e10_eval']==pilot['reference_e10b_sha256'],'Referência piloto divergente')
    require(digest(a.e4_audit)==ref['e4_audit_sha256'] and digest(a.wednesday)==ref['dataset_wednesday_sha256'],'E4 divergente')
    verify(pilot,PILOT,ref,eh)
    root=a.output_dir; root.mkdir(parents=True,exist_ok=True)
    plan={'experimento':'E11-B1','seeds':list(ALL),'lotes':[list(g) for g in GROUPS],'fusao':'max ECDF seleção benigna; calibração FPR D20','batch_size':1024,'chunksize':25000,'argumentos':{k:str(v) for k,v in vars(a).items()},'e10_campaign_sha256':ch,'e11_preflight_sha256':eh,'pilot_sha256':digest(a.pilot),'scripts_sha256':{n:digest(SCRIPTS/n) for n in ('e11b1_campanha.py','e11b0_hibrido.py','e10b_avaliacao.py','e10c_campanha.py','e6_preflight.py','e3_preflight.py','e4_preflight.py','e4_piloto.py','e10_preflight.py')}}
    pp=root/'protocolo.json'
    if pp.exists(): require(read(pp)==plan,'Protocolo divergente')
    else:
        require(not any(root.iterdir()),'Saída não vazia sem protocolo')
        write(pp,plan)
    rows=list(pilot['metricas']); cal=dict(pilot['fusao_calibrada']); ecdf=dict(pilot['referencias_ecdf']); provenance=[]
    for i,l in enumerate(camp['lotes'],1):
        seeds=l['seeds']; pf,tr,ev=(Path(l[k]) for k in ('preflight','treino','avaliacao'))
        for key,path in [('preflight_sha256',pf),('treino_sha256',tr),('avaliacao_sha256',ev)]:
            require(digest(path)==l[key],f'Artefato E10-C divergente: {path}')
        reference=read(ev)
        folder=root/f'lote_{i:02d}'; dest=folder/'e11b0_resultados.json'
        print(f'[E11-B1] lote {i}: {seeds}',flush=True)
        if not dest.exists():
            require(not folder.exists(),f'Lote parcial: mova {folder} para backup antes de retomar')
            launch('e11b0_hibrido.py',['--campaign',a.campaign,'--e11-preflight',a.e11_preflight,'--reference',ev,'--preflight',pf,'--pilot',tr,'--e4-audit',a.e4_audit,'--wednesday',a.wednesday,'--runs-root',a.runs_root,'--config-dir',a.config_dir,'--output-dir',folder,'--batch-size',1024,'--chunksize',25000])
        r=read(dest); verify(r,seeds,reference,eh,ch)
        require(r['reference_e10b_sha256']==digest(ev) and r['preflight_sha256']==digest(pf) and r['pilot_sha256']==digest(tr),'Proveniência lote divergente')
        rows.extend(r['metricas']); cal.update(r['fusao_calibrada']); ecdf.update(r['referencias_ecdf'])
        provenance.append({'seeds':seeds,'resultado':str(dest),'sha256':digest(dest),'wednesday':r['wednesday']})
    require(len(rows)==150 and len({(r['seed'],r['dominio'],r['model']) for r in rows})==150,'Campanha incompleta')
    rows.sort(key=lambda r:(r['seed'],r['dominio'],r['model']))
    new=[s for s in ALL if s not in PILOT]
    result={'experimento':'E11-B1','status':'concluido','protocolo_sha256':digest(pp),'seeds':list(ALL),'seeds_novas':new,'seeds_piloto':list(PILOT),'sem_treino':True,'observacao':'Exploratório: testes previamente examinados, partições sobrepostas do mesmo corpus. Desvios de FPR registrados; sem inferência populacional.','lotes':provenance,'piloto_sha256':digest(a.pilot),'piloto_wednesday':pilot['wednesday'],'fusao_calibrada':cal,'referencias_ecdf':ecdf,'metricas':rows,'resumos':{name:summarize(rows,cal,seeds) for name,seeds in [('novas_13',new),('todas_15',ALL),('pilotos_2',PILOT)]},'seeds_fpr_baixo':{str(s):[r for r in rows if r['seed']==s] for s in (6,80,100)}}
    out=root/'e11b1_resultados.json'
    if out.exists(): require(read(out)==result,'Consolidação existente divergente')
    else: write(out,result)
    with (root/'metricas.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['seed','dominio','model','n','threshold',*METRICS,'prevalencia_ataque'],extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    with (root/'metricas_por_familia.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['seed','dominio','model','familia','n','pred_ataque','taxa','tipo_taxa']); w.writeheader()
        for r in rows:
            for lab,v in r['familias'].items(): w.writerow({**{k:r[k] for k in ('seed','dominio','model')},'familia':lab,**v})
    print(f'[E11-B1] Concluído: {out}',flush=True)


if __name__=='__main__': main()
