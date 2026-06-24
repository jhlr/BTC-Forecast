# BTC · Previsão de preço com Chronos

Predição de série temporal do preço do Bitcoin com o **Chronos** (foundation
zero-shot da Amazon, PyTorch), app em Streamlit, fine-tuning opcional e
versionamento de modelos via MLflow.

> Realidade: prever a **direção** do BTC em horizonte curto é ~passeio aleatório
> (≈50% em avaliação justa). O fine-tuning não supera o base de forma robusta.
> Detalhes em [docs/PROJETO.md](docs/PROJETO.md).

## Instalação

```bash
.venv/bin/python -m pip install -r requirements.txt   # pip está com alias global; use o do venv
```

Python 3.14, MPS (Apple Silicon) usado automaticamente quando disponível.

## Uso (CLI)

O 1º argumento é a operação:

```bash
python -m v2 run                  # app Streamlit (porta 8500)
python -m v2 make --interval 5m --start 2017-08-17   # baixa candles da Binance
python -m v2 tune --csv data/btc_5m_raw.csv --context 2048 --lr 1e-4   # fine-tuning
python -m v2 bt --csv data/btc_5m_raw.csv --windows 3000   # backtest direcional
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
  __init__.py   API pública (lazy)            cli.py       parsing único (subcomandos)
  data.py       IO / Binance / reamostragem   __main__.py  python -m v2 -> cli
  models.py     Chronos: load/forecast/backtest
  training.py   finetune (parte do zero-shot)
  registry.py   snapshots locais + MLflow
  app.py        Streamlit + Plotly
data/    CSVs (base 5m; deltas via reamostragem)
models/  chronos-btc (ativo) · chronos-base · chronos-best · chronos-temp
docs/    PROJETO.md — documentação completa
```

## Documentação

Visão completa: **[docs/PROJETO.md](docs/PROJETO.md)**.
