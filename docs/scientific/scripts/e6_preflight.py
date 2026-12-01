"""E6-P — valida origem, E0, scalers e calibração sem inferir sobre o teste.

Usar na raiz do repositório com `uv run python docs/scientific/scripts/e6_preflight.py`.
Reconstitui os índices do split E0 sem usar o teste para treino, tuning ou métricas;
não treina novos modelos nem usa Wednesday na calibração.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def sha_ids(ids: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest()


def locate_run(root: Path, seed: int) -> Path:
    runs = []
    for p in sorted(root.glob(f'run_*_seed{seed}')):
        cfg = p / 'config_execucao.json'
        if cfg.is_file() and int(json.loads(cfg.read_text(encoding='utf-8')).get('seed', -1)) == seed:
            runs.append(p)
    if len(runs) != 1:
        raise RuntimeError(f'Seed {seed}: esperado 1 run E0, encontrados {len(runs)}')
    return runs[0]


def deduplicate(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mesma deduplicação do Preprocessador E0 (features + label, keep first)."""
    df = pd.DataFrame(x)
    df['_label'] = y
    return np.flatnonzero(~df.duplicated(keep='first').to_numpy())


def make_splits(y: np.ndarray, *, seed: int, test_size: float, val_size: float):
    """Reproduz os dois train_test_split estratificados do E0."""
    if min(test_size, val_size) <= 0 or test_size + val_size >= 1:
        raise ValueError('Frações de split inválidas')
    ids = np.arange(len(y), dtype=np.int64)
    rem, test = train_test_split(ids, test_size=test_size, random_state=seed, stratify=y)
    train, val = train_test_split(rem, test_size=val_size/(1-test_size),
                                  random_state=seed, stratify=y[rem])
    return train, val, test


def split_benign_validation(val_ids: np.ndarray, y: np.ndarray, seed: int):
    """Separa validação benigna para early stopping e calibração de limiar."""
    benign = np.asarray(val_ids[y[val_ids] == 0], dtype=np.int64)
    if len(benign) < 100:
        raise ValueError('Validação benigna insuficiente para calibrar o score')
    order = np.random.default_rng(606000 + seed).permutation(benign)
    pivot = len(order) // 2
    early, calibration = np.sort(order[:pivot]), np.sort(order[pivot:])
    assert np.intersect1d(early, calibration).size == 0
    return early, calibration


def baseline_fpr(model: torch.nn.Module, x_scaled: np.ndarray, *, batch_size: int = 2048):
    if x_scaled.ndim != 2 or len(x_scaled) == 0:
        raise ValueError('Calibração vazia')
    predictions = []
    model.eval()
    with torch.no_grad():
        for st in range(0, len(x_scaled), batch_size):
            p = model(torch.from_numpy(np.asarray(x_scaled[st:st + batch_size], dtype=np.float32)))
            predictions.append((p >= 0.5).to(torch.uint8).numpy())
    return float(np.concatenate(predictions).mean())


def inspect_wednesday(path: Path, features: list[str]) -> dict:
    """Audita somente o schema do domínio destino; não lê rótulos para tuning."""
    import pyarrow.parquet as pq
    parquet = pq.ParquetFile(path)
    cols = list(parquet.schema_arrow.names)
    label_cols = [c for c in cols if c.strip().lower() == 'label']
    if len(label_cols) != 1:
        raise AssertionError('Wednesday: esperada uma coluna Label')
    original = [c for c in cols if c != label_cols[0]]
    if original != features:
        missing = sorted(set(features) - set(original))
        extra = sorted(set(original) - set(features))
        raise AssertionError(f'Schema Wednesday diferente do E0: faltantes={missing}; extras={extra}; ordem={original == features}')
    return {'path': str(path), 'sha256': sha256(path), 'n_linhas_metadata': parquet.metadata.num_rows,
            'features_compativeis_nomes_ordem': True, 'nota': 'Equivalência semântica/unidades deve ser confirmada pela procedência.'}


def run(args) -> dict:
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Seeds duplicadas')
    runs = {s: locate_run(args.runs_root, s) for s in args.seeds}
    configs = {s: json.loads((run / 'config_execucao.json').read_text(encoding='utf-8')) for s, run in runs.items()}
    specs = {(cfg['dataset_config']['component_id'], cfg['dataset_config']['source'],
              json.dumps(cfg['dataset_config'].get('params', {}), sort_keys=True)) for cfg in configs.values()}
    if len(specs) != 1:
        raise AssertionError('Runs E0 usam datasets/adapters diferentes')
    from adarena.builtin import create_default_registry
    from gan.models import Defensor
    from gan.preprocessing import Preprocessador
    cfg = next(iter(configs.values()))['dataset_config']
    dataset = create_default_registry().create(cfg['component_id'], **cfg.get('params', {})).load(cfg['source'])
    x = np.asarray(dataset.X)
    y = np.asarray(dataset.y)
    features = list(dataset.schema.feature_names)
    if x.ndim != 2 or x.shape[1] != 77 or len(y) != len(x) or not np.isfinite(x).all():
        raise AssertionError('Dataset E0 com shape/features/valores inválidos')
    if set(np.unique(y).tolist()) != {0, 1}:
        raise AssertionError('Esperados rótulos 0 Benign e 1 DDoS')
    kept = deduplicate(x, y)
    removed = int(len(x) - len(kept))
    x, y = x[kept], y[kept]
    entries = []
    for seed in args.seeds:
        p = runs[seed]
        config = configs[seed]
        if config['components']['defender'] != 'adarena.binary_mlp_defender':
            raise AssertionError('Defender E0 inesperado')
        if config['dados']['feature_names'] != features:
            raise AssertionError('Ordem de features diverge da origem')
        if config['dados']['input_dim'] != len(features):
            raise AssertionError('Input dim diverge')
        tr, val, test = make_splits(y, seed=seed,
                                   test_size=config['dados']['test_size'],
                                   val_size=config['dados']['validation_size'])
        pre = Preprocessador.carregar(p / 'preprocessador')
        audit = pre.audit_info
        if pre.feature_names != features or int(audit.get('duplicatas_removidas', -1)) != removed:
            raise AssertionError(f'Seed {seed}: features/deduplicação divergentes')
        if any(int(audit['split'][k]) != n for k, n in [('treino', len(tr)), ('validacao', len(val)), ('teste', len(test))]):
            raise AssertionError(f'Seed {seed}: splits E0 divergentes')
        if int(audit.get('random_state', -1)) != seed or any(int(v) for v in audit['intersecoes'].values()):
            raise AssertionError(f'Seed {seed}: auditoria original inválida')
        fit = StandardScaler().fit(x[tr])
        for key in ('mean_', 'var_', 'scale_'):
            if not np.allclose(getattr(pre.scaler, key), getattr(fit, key), rtol=3e-6, atol=1e-8):
                raise AssertionError(f'Seed {seed}: scaler E0 não corresponde ao treino')
        if len(np.intersect1d(tr, val)) or len(np.intersect1d(tr, test)) or len(np.intersect1d(val, test)):
            raise AssertionError('Vazamento de índices')
        if not np.any(y[tr] == 0) or not np.any(y[tr] == 1):
            raise AssertionError(f'Seed {seed}: treino sem classe esperada')
        early, calibration = split_benign_validation(val, y, seed)
        dpath = p / 'checkpoints/defensor_rodada_20.pth'
        model = Defensor(input_dim=len(features))
        model.load_state_dict(torch.load(dpath, map_location='cpu', weights_only=True), strict=True)
        scale_data = pre.scaler.transform(x[calibration]).astype(np.float32)
        fpr = baseline_fpr(model, scale_data)
        if not 0 < fpr < 1:
            raise AssertionError(f'Seed {seed}: FPR de calibração D20 inesperado ({fpr}); precisa de decisão explícita')
        row = {
            'seed': seed, 'run_dir': str(p), 'n_train': int(len(tr)),
            'n_train_benign': int(np.count_nonzero(y[tr] == 0)),
            'n_train_ddos': int(np.count_nonzero(y[tr] == 1)),
            'n_validation': int(len(val)), 'n_val_early_benign': int(len(early)),
            'n_val_calibration_benign': int(len(calibration)),
            'n_test_somente_contagem': int(len(test)),
            'val_calibration_fpr_d20': fpr,
            'train_ids_sha256': sha_ids(tr),
            'val_ids_sha256': sha_ids(val),
            'val_early_sha256': sha_ids(early),
            'val_calibration_sha256': sha_ids(calibration),
            'test_ids_sha256': sha_ids(test),
            'd20_sha256': sha256(dpath),
            'scaler_sha256': sha256(p / 'preprocessador/scaler.pkl'),
            'status': 'aprovado',
        }
        entries.append(row)
        print(f'[E6-P] Seed {seed}: treino benigno={row["n_train_benign"]}, '
              f'val calibracao={row["n_val_calibration_benign"]}, '
              f'FPR D20={fpr:.4%}', flush=True)
    dest = inspect_wednesday(args.wednesday, features) if args.wednesday else None
    return {
        'experimento': 'E6-P', 'status': 'aprovado',
        'origem': str(cfg['source']), 'n_amostras_original': int(len(dataset.X)),
        'n_apos_deduplicacao': int(len(x)), 'n_duplicatas_e0': removed,
        'features': features,
        'destino_auditado_sem_tuning': dest,
        'protocolo': {
            'D0': 'D20 supervisionado E0, congelado',
            'D1': 'AE deterministic benign-only',
            'D2': 'VAE benign-only, score deterministico de reconstrucao',
            'scaler': 'E0 por seed, ajuste somente no treino original E0',
            'treino_D1_D2': 'somente registros benignos do treino E0',
            'early_stopping': 'metade 1 das amostras benignas de validacao E0',
            'calibration': 'metade 2 das amostras benignas de validacao E0',
            'threshold': 'FPR de D1/D2 ajustado ao FPR do D20 nessa calibracao, por seed',
            'teste': 'intocado no E6-P; reservado para avaliação final',
        },
        'seeds': entries,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs-root', type=Path, default=Path('models/e0/experiments'))
    ap.add_argument('--seeds', type=int, nargs='+', default=[20, 42])
    ap.add_argument('--wednesday', type=Path, default=Path('data/DoS-Wednesday-no-metadata.parquet'))
    ap.add_argument('--output-dir', type=Path, default=Path('models/e6/preflight'))
    args = ap.parse_args(argv)
    if (args.output_dir / "e6_preflight.json").exists():
        ap.error(f"Arquivo já existe (não sobrescrever): {args.output_dir / 'e6_preflight.json'}")
    if not args.wednesday.is_file():
        ap.error(f'Arquivo Wednesday não existe: {args.wednesday}')
    result = run(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / 'e6_preflight.json'
    if out.exists():
        ap.error(f'Arquivo já existe (não sobrescrever): {out}')
    tmp = out.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(out)
    print(f'[E6-P] Aprovado: {out}')


if __name__ == '__main__':
    main()
