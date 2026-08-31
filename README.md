# BTC · Previsão de preço com Chronos

Predição de série temporal do preço do Bitcoin com **foundation models
zero-shot** (Chronos/Amazon como base, + TimesFM/Google, Moirai/Salesforce,
Lag-Llama e TTM/IBM como comparação e ensemble), app em Streamlit,
fine-tuning opcional do Chronos e versionamento de modelos via MLflow.

> Realidade: prever a **direção** do BTC em horizonte curto é ~passeio aleatório
> (≈50% em avaliação justa). O fine-tuning não supera o base de forma robusta.
> Detalhes em [docs/PROJETO.md](docs/PROJETO.md).

## Instalação

Python **3.11** (os foundation models não têm wheels p/ 3.14). Use o `uv`:

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
VIRTUAL_ENV=.venv uv pip install -r requirements.txt
```

Chronos roda em **MPS** (Apple Silicon) automaticamente; os demais foundation
models rodam em CPU e baixam o checkpoint na 1ª seleção no app.

## Uso (CLI)

O 1º argumento é a operação:

```bash
python -m v2 run                  # app Streamlit (porta 8500)
python -m v2 make --asset BTC --interval 5m --start 2017-08-17   # baixa candles (BTC/ETH/BNB/SOL/Sonic)
python -m v2 tune --csv data/btc_5m_raw.csv --context 2048 --lr 1e-4   # fine-tuning
python -m v2 bt --csv data/btc_5m_raw.csv --windows 3000   # backtest direcional
python -m v2 panel --csv data/btc_5m_raw.csv --interval 1h --horizon 12  # baselines clássicos (Projeto 2)
python -m v2 base --csv data/btc_5m_raw.csv              # registra o base no MLflow
python -m v2 undo [base|best|temp] [--list]              # restaura modelo
python -m v2 save [best|base|temp]                       # salva snapshot do ativo
```

## Uso como biblioteca

```python
from v2.data import load_series
from v2.models import load_pipeline, forecast
close = load_series("data/btc_5m_raw.csv")
fc = forecast(load_pipeline(), close, context=256, horizon=12)
```

Importe direto dos submódulos. `from v2.data import ...` é leve (pandas/requests);
o torch/chronos só carregam ao importar `v2.models`/`v2.training`.

## Estrutura

```
v2/
  __init__.py   API pública (lazy)            cli.py        parsing único (subcomandos)
  data.py       IO / Binance / reamostragem   __main__.py   python -m v2 -> cli
  models.py     Chronos: load/forecast/backtest/conformal
  foundation.py TimesFM · Moirai · Lag-Llama · TTM (mesma interface)
  pipeline.py   funil de decisão (todos os modelos + portas + sizing)
  patterns.py   análise técnica (RSI/MACD/candles/S-R + placar)
  classic.py    diagnóstico (variance ratio/ACF) + estratégia/PnL + risco
  baselines.py  painel clássico sklearn (Ridge/ElasticNet/RF/GB) sobre log-retorno
  denoise.py    redução de ruído (EMA/mediana/SMA/Savitzky-Golay)
  multiasset.py análise conjunta (correlação, lead-lag, desempenho relativo)
  training.py   finetune do Chronos (sem treino do zero)
  registry.py   snapshots locais + MLflow
  app.py        Streamlit + Plotly
data/    CSVs por ativo (btc/eth/bnb/sol/sonic _5m_raw.csv; deltas via reamostragem)
models/  cópia local dos modelos (chronos-bolt-small base · timesfm/moirai/lag-llama/ttm)
docs/    PROJETO.md — documentação completa
```

## Documentação

Visão completa: **[docs/PROJETO.md](docs/PROJETO.md)**.
