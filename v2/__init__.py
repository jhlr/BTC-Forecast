"""
v2 — biblioteca de predição do preço do BTC com Chronos (foundation zero-shot).

Uso como biblioteca:

    from v2 import load_series, load_pipeline, forecast, backtest, finetune
    close = load_series("data/btc_5m_raw.csv")
    fc = forecast(load_pipeline(), close, context=256, horizon=12)

Ou pela CLI (1º argumento = operação):

    python -m v2 run | make | tune | bt | base | undo | save

Módulos: data (IO/Binance), models (Chronos), training (finetune),
registry (snapshots + MLflow), app (Streamlit), cli (parsing).

A API é resolvida de forma preguiçosa: `import v2` não puxa torch/chronos —
só ao acessar um nome do módulo models/training é que o stack pesado carrega.
"""

from __future__ import annotations

import os as _os

# limita threads de BLAS/OpenMP p/ um treino/inferência não engasgar a máquina
# inteira (evita oversubscription -> load average altíssimo). Respeita override.
_CAP = str(max(1, (_os.cpu_count() or 4) // 2))
for _v in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    _os.environ.setdefault(_v, _CAP)

# nome público -> módulo onde vive (resolvido sob demanda em __getattr__)
_API = {
    "load_series": "data",
    "load_ohlcv": "data",
    "resample_series": "data",
    "resample_ohlcv": "data",
    "fetch_recent": "data",
    "append_live": "data",
    "download": "data",
    "interval_from_path": "data",
    "freq_from_interval": "data",
    "step_from_interval": "data",
    "load_pipeline": "models",
    "forecast": "models",
    "forecast_holdout": "models",
    "forecast_at": "models",
    "backtest": "models",
    "MODELO": "models",
    "FINETUNED": "models",
    "MODELOS_ZS": "models",
    "DEVICE": "models",
    "build_features": "baselines",
    "temporal_split": "baselines",
    "run_panel": "baselines",
    "format_panel": "baselines",
    "forecast_point": "baselines",
    "finetune": "training",
    "save_snapshot": "registry",
    "restore_snapshot": "registry",
    "restore_run": "registry",
    "log_base": "registry",
    "list_runs": "registry",
}

__all__ = list(_API)


def __getattr__(name: str):
    if name in _API:
        import importlib

        mod = importlib.import_module(f".{_API[name]}", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
