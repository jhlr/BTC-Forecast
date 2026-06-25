"""
Análise conjunta de vários ativos (BTC, ETH, BNB, SOL, Sonic...).

Alinha as séries de fechamento no mesmo delta e oferece as leituras cross-asset
clássicas: desempenho relativo (rebase 100), matriz de correlação dos retornos,
correlação móvel contra uma referência e lead–lag (quem puxa quem).

Pure pandas/numpy — lê os CSVs base de cada ativo (`data/<ativo>_5m_raw.csv`).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from v2 import data


def disponiveis() -> list[str]:
    """Ativos com CSV base presente (na ordem de `data.ASSETS`)."""
    return [a for a in data.ASSETS if os.path.exists(data.csv_path(a))]


def load_closes(assets: list[str], delta: str = "1h") -> pd.DataFrame:
    """Fechamentos alinhados (colunas = ativos) reamostrados ao `delta`.

    Junção interna no tempo: a janela comum fica limitada ao ativo mais novo
    (ex.: Sonic encurta o período compartilhado).
    """
    series = {}
    for a in assets:
        p = data.csv_path(a)
        if not os.path.exists(p):
            continue
        s = data.load_series(p)
        series[a] = s if delta == "5m" else data.resample_series(s, delta)
    if not series:
        return pd.DataFrame()
    return pd.DataFrame(series).dropna()


def relative_to(closes: pd.DataFrame, base: str = "BTC") -> pd.DataFrame:
    """Denomina cada ativo em `base` (ex.: ETH/BTC) e remove o próprio base.

    Tira o "beta comum" do base: a série passa a medir **força relativa** (subir
    = ganhando do BTC). As correlações caem, revelando o co-movimento que NÃO é
    só o mercado inteiro andando junto.
    """
    if base not in closes.columns:
        return closes
    outros = [c for c in closes.columns if c != base]
    return closes[outros].div(closes[base], axis=0)


def pair_close(alt_close: pd.Series, base_close: pd.Series) -> pd.Series:
    """Série da razão alt/base (ex.: ETH/BTC) alinhada no tempo."""
    df = pd.concat([alt_close, base_close], axis=1, keys=["a", "b"]).dropna()
    return (df["a"] / df["b"]).rename("ratio")


def pair_ohlcv(alt: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """OHLCV da razão alt/base. A máxima da razão é alt_high/base_low (e vice-versa)."""
    df = alt.join(base, lsuffix="_a", rsuffix="_b", how="inner").dropna()
    return pd.DataFrame(
        {
            "open": df["open_a"] / df["open_b"],
            "high": df["high_a"] / df["low_b"],
            "low": df["low_a"] / df["high_b"],
            "close": df["close_a"] / df["close_b"],
            "volume": df["volume_a"],  # volume do alt como proxy
        },
        index=df.index,
    )


def rebased(closes: pd.DataFrame) -> pd.DataFrame:
    """Cada série normalizada para 100 no início (compara desempenho relativo)."""
    return closes / closes.iloc[0] * 100


def returns(closes: pd.DataFrame) -> pd.DataFrame:
    """Log-retornos por ativo (base das correlações)."""
    return np.log(closes).diff().dropna()


def correlation(closes: pd.DataFrame) -> pd.DataFrame:
    """Matriz de correlação dos retornos (co-movimento entre os ativos)."""
    return returns(closes).corr()


def rolling_corr(closes: pd.DataFrame, base: str, window: int = 200) -> pd.DataFrame:
    """Correlação móvel de cada ativo contra `base` (como o co-movimento muda)."""
    r = returns(closes)
    return pd.DataFrame({a: r[a].rolling(window).corr(r[base]) for a in r.columns if a != base})


def lead_lag(closes: pd.DataFrame, base: str, max_lag: int = 12) -> pd.DataFrame:
    """Correlação cruzada retorno(base, t) × retorno(outro, t+k).

    k>0 com pico => `base` ANTECIPA o outro (lidera); k<0 => o outro lidera.
    Retorna uma tabela ativo × defasagem.
    """
    r = returns(closes)
    lags = range(-max_lag, max_lag + 1)
    out = {}
    for a in r.columns:
        if a == base:
            continue
        out[a] = {k: r[base].corr(r[a].shift(-k)) for k in lags}
    return pd.DataFrame(out).T  # linhas=ativos, colunas=defasagens
