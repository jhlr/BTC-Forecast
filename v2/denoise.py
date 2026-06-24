"""
Redução de ruído da série de preços (pré-processamento).

Em timeframe curto o preço é dominado por ruído de microestrutura. Suavizar
antes de prever faz o modelo mirar a tendência, não o tremor. Os filtros
trailing (EMA, mediana, SMA) são causais — não olham o futuro; o Savitzky-Golay
é centrado e serve sobretudo para leitura/visualização da janela histórica.
"""

from __future__ import annotations

import pandas as pd
from scipy.signal import savgol_filter

METODOS = ["nenhuma", "EMA", "Mediana", "SMA", "Savitzky-Golay"]


def denoise(close: pd.Series, metodo: str = "nenhuma", win: int = 9) -> pd.Series:
    """Aplica o filtro escolhido à série de fechamento. `win` = janela (velas)."""
    if metodo == "nenhuma" or win <= 1:
        return close
    if metodo == "EMA":
        return close.ewm(span=win, adjust=False).mean()
    if metodo == "Mediana":
        return close.rolling(win, min_periods=1).median()
    if metodo == "SMA":
        return close.rolling(win, min_periods=1).mean()
    if metodo == "Savitzky-Golay":
        win = win if win % 2 else win + 1  # savgol exige janela ímpar
        poly = min(3, win - 1)
        suave = savgol_filter(close.to_numpy(), window_length=win, polyorder=poly, mode="interp")
        return pd.Series(suave, index=close.index, name=close.name)
    raise ValueError(f"método de suavização inválido: {metodo}. Use {METODOS}")
