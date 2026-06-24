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

## Uso

O 1º argumento é sempre a operação:

```bash
python -m src run                 # app Streamlit (porta 8500)
python -m src make --interval 5m --start 2017-08-17   # baixa candles da Binance
python -m src tune --csv data/btc_5m_raw.csv --context 2048 --lr 1e-4   # fine-tuning
python -m src bt --csv data/btc_5m_raw.csv --windows 3000   # backtest direcional
python -m src base --csv data/btc_5m_raw.csv              # registra o base no MLflow
python -m src undo [base|best|temp] [--list]              # restaura modelo
python -m src save [best|base|temp]                       # salva snapshot do ativo
```

Também é importável como biblioteca:

```python
from src import load_series, load_pipeline, forecast
close = load_series("data/btc_5m_raw.csv")
fc = forecast(load_pipeline(), close, context=256, horizon=12)
```

## Estrutura

```
src/        pacote: __main__ (dispatch), core, app, finetune, make_data,
            log_base, revert, save
data/       CSVs de candles (base 5m; granularidades maiores via reamostragem)
models/     chronos-btc (ativo) · chronos-base · chronos-best · chronos-temp
mlflow.db   tracking do MLflow (experimento bitcoin-chronos)
docs/       PROJETO.md — documentação completa
```

## Documentação

Visão completa (modelo, app, delta/reamostragem, multi-escala, MLflow,
conclusões técnicas e armadilhas): **[docs/PROJETO.md](docs/PROJETO.md)**.
