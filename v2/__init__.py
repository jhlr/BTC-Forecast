"""
v2 — biblioteca de predição do preço do BTC com Chronos (foundation zero-shot).

Importe direto dos submódulos (sem mágica):

    from v2.data import load_series, resample_series
    from v2.models import load_pipeline, forecast, backtest
    from v2.training import finetune

Ou use a CLI: `python -m v2 run | make | tune | bt | base | undo | save`.

Módulos: data (IO/Binance), models (Chronos), training (finetune),
registry (snapshots + MLflow), app (Streamlit), cli (parsing).
"""
