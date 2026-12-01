"""E11-P: auditoria offline dos checkpoints congelados e da calibração E10.
Não gera perturbações, não treina e não executa inferência no teste.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from e3_preflight import preparar
from e6_preflight import sha256, sha_ids, split_benign_validation
from e10b_avaliacao import load_models, read_json, require
from e9a1_compare import init_gan
from gan.models import Atacante
from gan.e5_conditional import AtacanteCondicional


def report(path, experiment, status):
    result = read_json(path)
    require(result['experimento'] == experiment and result['status'] == status,
            f'Relatório não aprovado/concluído: {path}')
    return result


def by_seed(entries):
    result = {r['seed']: r for r in entries}
    require(len(result) == len(entries), 'Seeds duplicadas')
    return result


def check_hash(path, expected):
    path = Path(path)
    actual = sha256(path)
    require(actual == expected, f'Hash divergente: {path}')
    return actual


def frozen_record(model, path, expected):
    digest = check_hash(path, expected)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    model.eval().requires_grad_(False)
    require(all(torch.isfinite(t).all().item() for t in model.state_dict().values()),
            f'Estado não finito: {path}')
    return {'checkpoint': str(path), 'sha256': digest,
            'n_parametros': sum(p.numel() for p in model.parameters()),
            'congelado': not any(p.requires_grad for p in model.parameters()) and not model.training}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-root', type=Path, default=Path('models/e0/experiments'))
    p.add_argument('--config-dir', type=Path, default=Path('configs/e0'))
    p.add_argument('--e5-root', type=Path, default=Path('models/e5/b_campanha'))
    p.add_argument('--e9-pre', type=Path, default=Path('models/e9/preflight/e9_preflight.json'))
    p.add_argument('--e9-a0', type=Path, default=Path('models/e9/piloto_generativo/e9a0_resultados.json'))
    p.add_argument('--e9-a1', type=Path, default=Path('models/e9/comparacao_generativa/e9a1_resultados.json'))
    p.add_argument('--e10-pre', type=Path, default=Path('models/e10/preflight/e10_preflight.json'))
    p.add_argument('--e10-train', type=Path, default=Path('models/e10/piloto/e10a_resultados.json'))
    p.add_argument('--e10-eval', type=Path, default=Path('models/e10/avaliacao/e10b_resultados.json'))
    p.add_argument('--e10-campaign', type=Path, default=Path('models/e10/campanha/e10c_resultados.json'))
    p.add_argument('--e4-audit', type=Path, default=Path('models/e4/preflight/auditoria_dataset.json'))
    p.add_argument('--wednesday', type=Path, default=Path('data/DoS-Wednesday-no-metadata.parquet'))
    p.add_argument('--output-dir', type=Path, default=Path('models/e11/preflight'))
    args = p.parse_args()
    dest = args.output_dir / 'e11_preflight.json'
    require(not dest.exists(), 'Relatório já existe; use outro diretório')
    seeds = (20, 42)
    a9p = report(args.e9_pre, 'E9-P', 'aprovado')
    a9a0 = read_json(args.e9_a0)
    require(a9a0['experimento'] == 'E9-A0', 'E9-A0 incompatível')
    a9 = report(args.e9_a1, 'E9-A1', 'concluido')
    d10p = report(args.e10_pre, 'E10-P', 'aprovado')
    d10 = report(args.e10_train, 'E10-A', 'concluido')
    d10b = report(args.e10_eval, 'E10-B', 'concluido')
    d10c = report(args.e10_campaign, 'E10-C', 'concluido')
    check_hash(args.e9_pre, a9['preflight_sha256'])
    check_hash(args.e9_pre, a9a0['preflight_sha256'])
    check_hash(args.e9_a0, a9['a0_sha256'])
    check_hash(args.e10_pre, d10['preflight_sha256'])
    check_hash(args.e10_pre, d10b['preflight_sha256'])
    check_hash(args.e10_train, d10b['pilot_sha256'])
    require(d10b['sem_treino_ou_recalibracao'] is True, 'E10-B não congelado')
    require(set(d10c['seeds']) == set(range(1,11)) | {20,40,42,80,100}, 'Campanha E10 incompleta')
    require(set(d10c['seeds_piloto']) == set(seeds), 'Pilotos da campanha divergentes')
    protocol_path = args.e10_campaign.parent / 'protocolo.json'
    check_hash(protocol_path, d10c['protocolo_sha256'])
    protocol = read_json(protocol_path)
    for key,path in [('preflight',args.e10_pre),('treino',args.e10_train),('avaliacao',args.e10_eval)]:
        check_hash(path, protocol['piloto_sha256'][key])
    check_hash(args.e4_audit, d10b['e4_audit_sha256'])
    check_hash(args.wednesday, d10b['dataset_wednesday_sha256'])
    require(d10p['auditoria_e0']['destino_auditado_sem_tuning']['sha256'] == d10b['dataset_wednesday_sha256'], 'Wednesday divergente')
    torch.set_num_threads(d10['threads'])
    torch.use_deterministic_algorithms(True)
    require(str(torch.__version__) == d10['torch_version'], 'Versão PyTorch divergente')
    X,y,features,runs,removed = preparar(seeds,args.runs_root,args.config_dir)
    audit = d10p['auditoria_e0']
    require(features == audit['features'] and len(X) == audit['n_apos_deduplicacao'] and removed == audit['n_duplicatas_e0'], 'Friday divergente')
    require(set(np.unique(y)) == {0,1}, 'Classes Friday inválidas')
    records = [by_seed(r) for r in (a9p['seeds'], a9['seeds'], audit['seeds'], d10['seeds'])]
    require(all(set(r) == set(seeds) for r in records), 'Seeds dos pilotos divergentes')
    result = {'experimento':'E11-P','status':'aprovado', 'seeds':[],
              'observacao':'Somente auditoria, carregamento estrito e calibração defensiva preexistente; nenhuma inferência no teste, nenhum treino ou geração de exemplos.',
              'relatorios_sha256': {name:sha256(getattr(args,name)) for name in ('e9_pre','e9_a0','e9_a1','e10_pre','e10_train','e10_eval','e10_campaign','e4_audit')},
              'dataset_friday_sha256':d10['dataset_sha256'], 'dataset_wednesday_sha256':d10b['dataset_wednesday_sha256'],
              'features':features}
    for seed,run in runs.items():
        ap, ar, da, dt = (r[seed] for r in records)
        aa = ap['auditoria_e5']
        require(ap['status'] == da['status'] == 'aprovado', 'Auditoria anterior não aprovada')
        require(ar['reproducao_inicial']['reproduzido_tolerancia_1e-5'] and ar['reproducao_final']['reproduzido_tolerancia_1e-5'], 'E9 não reproduzido')
        require(aa['sha256_d20'] == da['d20_sha256'] and aa['sha256_scaler'] == da['scaler_sha256'], 'Artefatos E9/E10 divergentes')
        check_hash(Path(run.config['dataset_config']['source']),d10['dataset_sha256'])
        require(d10['dataset_sha256'] == d10b['dataset_friday_sha256'], 'Friday hash divergente')
        require(ar['n_features'] == aa['n_features'] == X.shape[1] and ar['noise_dim'] == aa['noise_dim'] == run.config['dados']['noise_dim'], 'Dimensões E9/E0 divergentes')
        require(ar['epsilon'] == aa['epsilon'] == run.config['treinamento']['epsilon'], 'Configuração E9/E0 divergente')
        defenders,thresholds,repro = load_models(run,dt,da,1024,X,y)
        prior = d10b['reproducao'][str(seed)]
        require(all(repro[name] == prior[name] for name in ('D20','AE','GAN')), 'Calibração anterior divergente')
        for model in defenders.values():
            model.eval().requires_grad_(False)
            require(all(torch.isfinite(t).all().item() for t in model.state_dict().values()), 'Defesa contém estado não finito')
        a0_path = run.path/'checkpoints/atacante_rodada_20.pth'
        a0 = Atacante(noise_dim=aa['noise_dim'],output_dim=aa['n_features'])
        attackers = {'A0_A20':frozen_record(a0,a0_path,aa['sha256_a20'])}
        refs = {r['replica']:r for r in ar['a1_e5_referencias']}
        require(len(refs)==len(ar['a1_e5_referencias']) and set(refs)=={1042,1043,1044}, 'Réplicas E5 incompletas')
        for rep, ref in sorted(refs.items()):
            root = args.e5_root/f'seed_{seed}'/f'rep_{rep}'/'A1'
            meta = read_json(root/'treinamento.json')
            require((meta['seed_e0'],meta['replica'],meta['braco'],meta['sha256_checkpoint']) == (seed,rep,'A1',ref['sha256_checkpoint']), 'Metadados A1 divergentes')
            model = AtacanteCondicional(noise_dim=aa['noise_dim'],input_dim=aa['n_features'])
            attackers[f'A1_rep_{rep}'] = frozen_record(model,root/'atacante_final.pth',ref['sha256_checkpoint'])
        gan = init_gan(run.path,seed,aa)
        attackers['GAN_E9'] = frozen_record(gan,Path(ar['checkpoint']),ar['sha256_checkpoint'])
        early,cal = split_benign_validation(run.val_ids,y,seed)
        result['seeds'].append({'seed':seed,'status':'aprovado','run_dir':str(run.path),
            'scaler_sha256':da['scaler_sha256'],'split_sha256':{k:da[k] for k in ('train_ids_sha256','val_ids_sha256','test_ids_sha256')},
            'val_early_benign':{'n':len(early),'sha256':sha_ids(early)},
            'val_calibration_benign':{'n':len(cal),'sha256':sha_ids(cal)},
            'n_test_somente_contagem':len(run.test_ids),'atacantes':attackers,
            'defesas':{name:{'threshold':thresholds[name],'calibracao':repro[name],
                            'sha256_checkpoint':da['d20_sha256'] if name=='D20' else dt['models'][name]['sha256_checkpoint'],
                            'congelado':not model.training and not any(p.requires_grad for p in model.parameters())}
                       for name,model in defenders.items()}})
        print(f'[E11-P] seed={seed}: checkpoints e calibração OK',flush=True)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with dest.open('x',encoding='utf-8') as handle:
        json.dump(result,handle,ensure_ascii=False,indent=2,allow_nan=False)
        handle.write('\n')
    print(f'[E11-P] Salvo em {dest}',flush=True)


if __name__ == '__main__':
    main()
