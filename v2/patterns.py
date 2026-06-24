"""
Reconhecimento de padrões de análise técnica (day-trade).

Indicadores clássicos (RSI, MACD, médias, Bollinger, ATR), padrões de
candlestick (martelo, estrela cadente, engolfo, doji, estrela da manhã/noite)
e suporte/resistência. Tudo em pandas/numpy — não carrega torch/chronos.

A leitura final vira um "placar" de viés (alta x baixa) que o app exibe.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Indicadores
# --------------------------------------------------------------------------- #
def ema(s: pd.Series, n: int) -> pd.Series:
    """Média móvel exponencial de período `n`."""
    return s.ewm(span=n, adjust=False).mean()


def sma(s: pd.Series, n: int) -> pd.Series:
    """Média móvel simples de período `n`."""
    return s.rolling(n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Índice de Força Relativa (Wilder). >70 sobrecomprado, <30 sobrevendido."""
    delta = close.diff()
    ganho = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    perda = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = ganho / perda.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9) -> pd.DataFrame:
    """MACD = EMA(fast) − EMA(slow), sua linha de sinal e o histograma."""
    linha = ema(close, fast) - ema(close, slow)
    sinal = ema(linha, sig)
    return pd.DataFrame({"macd": linha, "sinal": sinal, "hist": linha - sinal})


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    """Bandas de Bollinger: média ± k desvios-padrão (período `n`)."""
    meio = sma(close, n)
    desv = close.rolling(n).std()
    return pd.DataFrame({"meio": meio, "alta": meio + k * desv, "baixa": meio - k * desv})


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Average True Range: medida de volatilidade (amplitude real média)."""
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


# --------------------------------------------------------------------------- #
# Padrões de candlestick (vetorizados; alta=reversão p/ cima, baixa=p/ baixo)
# --------------------------------------------------------------------------- #
def detect_candles(df: pd.DataFrame) -> pd.DataFrame:
    """Detecta padrões de candle vela a vela. Retorna (timestamp, nome, vies)."""
    o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
    corpo = (c - o).abs()
    faixa = (h - l).replace(0, np.nan)
    sup = h - c.where(c >= o, o)  # sombra superior
    inf = c.where(c <= o, o) - l  # sombra inferior
    alta_vela, baixa_vela = c > o, c < o
    pc, po = c.shift(), o.shift()
    tendencia = c - c.shift(3)  # contexto curto p/ reversões

    regras = {
        "Doji": (corpo <= 0.1 * faixa, "neutro"),
        "Martelo": ((inf >= 2 * corpo) & (sup <= corpo) & (tendencia < 0), "alta"),
        "Estrela cadente": ((sup >= 2 * corpo) & (inf <= corpo) & (tendencia > 0), "baixa"),
        "Engolfo de alta": (
            baixa_vela.shift().astype(bool)
            & alta_vela
            & (c >= po)
            & (o <= pc)
            & (corpo > corpo.shift()),
            "alta",
        ),
        "Engolfo de baixa": (
            alta_vela.shift().astype(bool)
            & baixa_vela
            & (o >= pc)
            & (c <= po)
            & (corpo > corpo.shift()),
            "baixa",
        ),
        "Estrela da manhã": (
            (c.shift(2) < o.shift(2))
            & (corpo.shift() <= 0.3 * corpo.shift(2))
            & alta_vela
            & (c > (o.shift(2) + c.shift(2)) / 2),
            "alta",
        ),
        "Estrela da noite": (
            (c.shift(2) > o.shift(2))
            & (corpo.shift() <= 0.3 * corpo.shift(2))
            & baixa_vela
            & (c < (o.shift(2) + c.shift(2)) / 2),
            "baixa",
        ),
    }

    linhas = []
    for nome, (cond, vies) in regras.items():
        for ts in df.index[cond.fillna(False).to_numpy()]:
            linhas.append({"timestamp": ts, "nome": nome, "vies": vies})
    if not linhas:
        return pd.DataFrame(columns=["nome", "vies"], index=pd.DatetimeIndex([], name="timestamp"))
    return pd.DataFrame(linhas).set_index("timestamp").sort_index()


# --------------------------------------------------------------------------- #
# Suporte / resistência (pivôs recentes)
# --------------------------------------------------------------------------- #
def support_resistance(df: pd.DataFrame, janela: int = 20) -> dict:
    """Suporte/resistência pelos pivôs (fractais) das últimas velas."""
    h, l = df["high"], df["low"]
    pivo_alta = h[(h == h.rolling(janela, center=True).max())]
    pivo_baixa = l[(l == l.rolling(janela, center=True).min())]
    preco = df["close"].iloc[-1]
    resist = pivo_alta[pivo_alta > preco]
    suporte = pivo_baixa[pivo_baixa < preco]
    return {
        "resistencia": float(resist.iloc[-1]) if len(resist) else float(h.max()),
        "suporte": float(suporte.iloc[-1]) if len(suporte) else float(l.min()),
        "preco": float(preco),
    }


# --------------------------------------------------------------------------- #
# Leitura consolidada (placar de viés)
# --------------------------------------------------------------------------- #
@dataclass
class Sinal:
    nome: str
    leitura: str
    vies: str  # alta / baixa / neutro


def _vies(cond_alta: bool, cond_baixa: bool) -> str:
    return "alta" if cond_alta else "baixa" if cond_baixa else "neutro"


def read_signals(df: pd.DataFrame, fast: int = 9, slow: int = 21) -> list[Sinal]:
    """Lê os indicadores na última vela e classifica cada um em alta/baixa/neutro."""
    close = df["close"]
    r = rsi(close).iloc[-1]
    m = macd(close)
    bb = bollinger(close)
    ef, es = ema(close, fast), ema(close, slow)
    preco = close.iloc[-1]
    velas = detect_candles(df)
    ultimo_pad = velas.iloc[-1] if len(velas) else None

    sinais = [
        Sinal("RSI (14)", f"{r:.0f}", _vies(r < 30, r > 70)),
        Sinal(
            f"MACD ({m['hist'].iloc[-1]:+.0f})",
            "hist > 0" if m["hist"].iloc[-1] > 0 else "hist < 0",
            _vies(m["hist"].iloc[-1] > 0, m["hist"].iloc[-1] < 0),
        ),
        Sinal(
            f"Cruz. EMA {fast}/{slow}",
            "rápida acima" if ef.iloc[-1] > es.iloc[-1] else "rápida abaixo",
            _vies(ef.iloc[-1] > es.iloc[-1], ef.iloc[-1] < es.iloc[-1]),
        ),
        Sinal(
            "Bollinger (20,2)",
            (
                "abaixo da banda"
                if preco < bb["baixa"].iloc[-1]
                else "acima da banda" if preco > bb["alta"].iloc[-1] else "dentro"
            ),
            _vies(preco < bb["baixa"].iloc[-1], preco > bb["alta"].iloc[-1]),
        ),
    ]
    if ultimo_pad is not None:
        sinais.append(Sinal("Candle", ultimo_pad["nome"], ultimo_pad["vies"]))
    return sinais


def verdict(sinais: list[Sinal]) -> dict:
    """Agrega os sinais num placar alta x baixa e devolve o viés dominante."""
    alta = sum(s.vies == "alta" for s in sinais)
    baixa = sum(s.vies == "baixa" for s in sinais)
    if alta > baixa:
        vies, cor = "ALTA", "#26a69a"
    elif baixa > alta:
        vies, cor = "BAIXA", "#ef5350"
    else:
        vies, cor = "NEUTRO", "#9e9e9e"
    return {"alta": alta, "baixa": baixa, "vies": vies, "cor": cor}
