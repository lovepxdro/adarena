# E6-P — instalação e pré-validação

Na raiz do repositório `dual-gam`:

```bash
unzip -o ~/Downloads/e6_planejamento_e_preflight.zip -d .
uv run pytest -q h-attack/tests/adarena/test_e6_vae.py h-attack/tests/adarena/test_e6_preflight.py
uv run python docs/scientific/scripts/e6_preflight.py \
  --seeds 20 42 \
  --wednesday data/DoS-Wednesday-no-metadata.parquet \
  --output-dir models/e6/preflight
```

Enviar `models/e6/preflight/e6_preflight.json`.

Esta etapa não treina modelos e **não avalia o teste**. O scanner do Wednesday só lê o schema do Parquet e metadados de quantidade de linhas; não calibra com os dados de quarta-feira. O preflight preserva os artefatos E0 e só grava `models/e6/preflight/e6_preflight.json`.

Se repetir, altere `--output-dir` para outro diretório; o preflight recusa sobrescrita deliberadamente.

O arquivo `h-attack/gan/e6_vae.py` prepara o AE e o VAE e testa formas, gradientes, score determinístico e amostragem. A presença desse módulo **não** significa que foram treinados ou avaliados.
