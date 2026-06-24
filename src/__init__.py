"""
Biblioteca de predição do preço do Bitcoin com Chronos (foundation zero-shot).

Importe e use as funções do núcleo direto:

    from src import load_series, load_pipeline, forecast, backtest

    close = load_series("data/btc_1h_raw.csv")
    pipe = load_pipeline()
    fc = forecast(pipe, close, context=256, horizon=12)

Ou use a CLI por operação:

    python -m src run      # app Streamlit
    python -m src tune     # fine-tuning
    python -m src make     # baixa dados da Binance
    python -m src undo     # reverte para o melhor modelo do MLflow
    python -m src base     # registra o base no MLflow
    python -m src bt        # backtest do modelo ativo

A API do núcleo é carregada de forma preguiçosa: importar `src` não puxa o stack
pesado (torch/chronos). Quem só baixa dados (`make`) não precisa do modelo.
"""

from __future__ import annotations
from .core import *

# nomes expostos pela API -> resolvidos sob demanda em core (ver __getattr__)
__all__ = [
    "MODELO", "FINETUNED", "TRACKING",
    "load_series", "load_pipeline", "interval_from_path",
    "fetch_recent", "append_live",
    "forecast", "forecast_holdout", "backtest",
]


def __getattr__(name: str):
    """Importa o núcleo só quando um nome da API é realmente acessado."""
    if name in __all__:
        return getattr(core, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
