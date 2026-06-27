"""
Métodos clássicos de série temporal (diagnóstico, baselines e avaliação).

Tudo em pandas/numpy/scipy — não carrega torch/chronos. Complementa a leitura
técnica de `patterns`: antes de confiar num padrão, vale saber se o mercado
está em tendência (momentum) ou revertendo à média, e quanto uma estratégia
renderia depois da taxa.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from v2 import patterns


def log_returns(close: pd.Series) -> pd.Series:
    """Retornos logarítmicos (aditivos no tempo, base das estatísticas)."""
    return np.log(close).diff().dropna()


# --------------------------------------------------------------------------- #
# C — Diagnóstico de previsibilidade
# --------------------------------------------------------------------------- #
@dataclass
class VR:
    k: int
    vr: float
    z: float
    p: float
    leitura: str  # tendência / reversão / passeio aleatório


def variance_ratio(close: pd.Series, k: int = 8) -> VR:
    """Teste de razão de variâncias (Lo–MacKinlay, homoscedástico).

    VR>1 => retornos com autocorrelação positiva (tendência/momentum).
    VR<1 => reversão à média. VR≈1 (p alto) => indistinguível de passeio aleatório.
    """
    r = log_returns(close).to_numpy()
    n = len(r)
    if n < 2 * k:
        return VR(k, float("nan"), float("nan"), float("nan"), "dados insuficientes")
    mu = r.mean()
    var1 = np.sum((r - mu) ** 2) / (n - 1)
    rk = np.convolve(r, np.ones(k), "valid")  # somas de k retornos consecutivos
    vark = np.sum((rk - k * mu) ** 2) / (k * (n - k + 1) * (1 - k / n))
    vr = vark / var1
    phi = 2 * (2 * k - 1) * (k - 1) / (3 * k * n)
    z = (vr - 1) / np.sqrt(phi)
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    if p > 0.05:
        leitura = "passeio aleatório"
    elif vr > 1:
        leitura = "tendência (momentum)"
    else:
        leitura = "reversão à média"
    return VR(k, float(vr), float(z), float(p), leitura)


def acf(close: pd.Series, lags: int = 20) -> pd.Series:
    """Autocorrelação dos retornos nos primeiros `lags` atrasos."""
    r = log_returns(close)
    return pd.Series([r.autocorr(lag=i) for i in range(1, lags + 1)], index=range(1, lags + 1))


def acf_conf(close: pd.Series) -> float:
    """Banda de confiança ~95% da ACF sob hipótese de ruído branco (±1.96/√n)."""
    n = len(close) - 1
    return 1.96 / np.sqrt(n) if n > 0 else float("nan")


# --------------------------------------------------------------------------- #
# E — Estratégias + avaliação (PnL / Sharpe após taxa), junto aos padrões
# --------------------------------------------------------------------------- #
def candle_bias(df: pd.DataFrame) -> pd.Series:
    """Viés do padrão de candle por vela (+1 alta, −1 baixa, 0 neutro)."""
    velas = patterns.detect_candles(df)
    mapa = {"alta": 1, "baixa": -1, "neutro": 0}
    s = pd.Series(0, index=df.index, dtype=float)
    if len(velas):
        # mais de um padrão na mesma vela: soma os vieses
        b = velas["vies"].map(mapa).groupby(level=0).sum()
        s.loc[b.index] = np.sign(b.to_numpy())
    return s


def tech_position(df: pd.DataFrame) -> pd.Series:
    """Posição da estratégia técnica: sinal do placar de indicadores + padrões.

    Cada componente vota −1/0/+1 com base SÓ no passado (sem olhar o futuro);
    a posição é o sinal da soma. +1 comprado, −1 vendido, 0 fora.
    """
    close = df["close"]
    r = patterns.rsi(close)
    m = patterns.macd(close)
    bb = patterns.bollinger(close)
    ef, es = patterns.ema(close, 9), patterns.ema(close, 21)
    score = (
        ((r < 30).astype(int) - (r > 70).astype(int))
        + np.sign(m["hist"]).fillna(0)
        + np.sign(ef - es).fillna(0)
        + ((close < bb["baixa"]).astype(int) - (close > bb["alta"]).astype(int))
        + candle_bias(df)
    )
    return pd.Series(np.sign(score.to_numpy()), index=df.index)


def tech_score(df: pd.DataFrame, fast: int = 9, slow: int = 21) -> float:
    """Placar direcional da análise técnica na última vela, em [-1, 1].

    Combina os indicadores de fechamento (RSI, MACD, cruzamento de EMAs,
    Bollinger) com o viés do padrão de candle (precisa de OHLC). +1 = alta plena,
    −1 = baixa plena, 0 = neutro/lateral.
    """
    close = df["close"]
    r = patterns.rsi(close).iloc[-1]
    hist = patterns.macd(close)["hist"].iloc[-1]
    ef, es = patterns.ema(close, fast).iloc[-1], patterns.ema(close, slow).iloc[-1]
    bb = patterns.bollinger(close)
    preco = float(close.iloc[-1])
    votos = [
        float(r < 30) - float(r > 70),  # RSI sobrevendido/sobrecomprado
        float(np.sign(hist)),  # MACD: histograma
        float(np.sign(ef - es)),  # cruzamento de EMAs
        float(preco < bb["baixa"].iloc[-1]) - float(preco > bb["alta"].iloc[-1]),  # Bollinger
        float(candle_bias(df).iloc[-1]),  # viés do padrão de candle (OHLC)
    ]
    return float(np.clip(np.nansum(votos) / len(votos), -1.0, 1.0))


def tech_forecast(
    df: pd.DataFrame,
    context: int = 256,
    horizon: int = 12,
    back: int = 0,
    passo=None,
    fast: int = 9,
    slow: int = 21,
) -> pd.DataFrame:
    """O analisador day-trade (AT) como modelo: projeta um caminho de preço.

    Mesma saída de `models.forecast` (low/mid/high + `real`), p/ entrar no overlay
    e no ensemble. Lê o placar técnico (`tech_score`, com candles via OHLC) na
    janela que termina `back` velas antes do fim, deriva o log-preço na direção do
    placar e dimensiona a banda 10–90% pela volatilidade ATR (passeio aleatório).
    """
    split = len(df) - back
    win = df.iloc[max(0, split - context) : split]
    preco = float(win["close"].iloc[-1])
    score = tech_score(win, fast, slow)

    sigma = float(patterns.atr(win).iloc[-1]) / preco  # vol relativa por vela
    steps = np.arange(1, horizon + 1)
    z90 = stats.norm.ppf(0.9)  # banda 10–90% sob normal
    # deriva CONCAVA (∝ √t, igual à banda): o sinal técnico decai com o horizonte,
    # então a mediana curva e achata dentro do cone — não vira uma rampa linear que
    # extrapola o sinal indefinidamente. Fica sempre dentro da banda (|score|<z90).
    drift = score * sigma * np.sqrt(steps)
    half = sigma * np.sqrt(steps) * z90  # incerteza ~ passeio aleatório
    mid = preco * np.exp(drift)

    if passo is None:
        passo = df.index[-1] - df.index[-2]
    ult = df.index[split - 1]
    idx = pd.DatetimeIndex([ult + passo * (i + 1) for i in range(horizon)], name="timestamp")
    out = pd.DataFrame(
        {"low": preco * np.exp(drift - half), "mid": mid, "high": preco * np.exp(drift + half)},
        index=idx,
    )
    out["real"] = df["close"].reindex(idx).to_numpy()
    return out


def _bars_por_ano(idx: pd.DatetimeIndex) -> float:
    """Quantas velas cabem num ano (p/ anualizar o Sharpe)."""
    passo = idx[-1] - idx[-2]
    return pd.Timedelta("365.25D") / passo


@dataclass
class Estrategia:
    nome: str
    retorno: float  # retorno total líquido (após taxa)
    retorno_bruto: float  # antes da taxa (mede o "edge" do sinal)
    sharpe: float  # anualizado, líquido
    sortino: float  # anualizado, só pune a volatilidade de baixa
    max_dd: float  # rebaixamento máximo (drawdown), negativo
    acerto: float  # % de acerto direcional bruto (entre as posicionadas)
    trades: int  # nº de mudanças de posição (cada uma paga taxa)
    equity: pd.Series  # curva de capital líquida (base 1.0)


def _avalia(nome: str, pos: pd.Series, ret: pd.Series, fee: float, ppa: float) -> Estrategia:
    """Aplica uma posição aos retornos, desconta a taxa no giro e mede o resultado."""
    bruto = pos.shift(1).fillna(0) * ret
    giro = pos.diff().abs().fillna(0)
    liq = bruto - fee * giro
    equity = (1 + liq).cumprod()
    pos_bruto = bruto[pos.shift(1).fillna(0) != 0]
    sharpe = (liq.mean() / liq.std() * np.sqrt(ppa)) if liq.std() > 0 else 0.0
    downside = liq[liq < 0].std()
    sortino = (liq.mean() / downside * np.sqrt(ppa)) if downside > 0 else 0.0
    max_dd = float((equity / equity.cummax() - 1).min())
    return Estrategia(
        nome=nome,
        retorno=float(equity.iloc[-1] - 1),
        retorno_bruto=float((1 + bruto).cumprod().iloc[-1] - 1),
        sharpe=float(sharpe),
        sortino=float(sortino),
        max_dd=max_dd,
        acerto=float((pos_bruto > 0).mean()) if len(pos_bruto) else float("nan"),
        trades=int((giro > 0).sum()),
        equity=equity,
    )


def realized_vol(close: pd.Series, lookback: int = 100) -> pd.Series:
    """Volatilidade realizada (desvio-padrão dos log-retornos numa janela)."""
    return log_returns(close).rolling(lookback).std()


def vol_target_scale(
    close: pd.Series, target_annual: float = 0.6, lookback: int = 100, max_lev: float = 1.0
) -> pd.Series:
    """Fator de posição por *volatility targeting* (Sharpe ↑): mira uma vol
    constante. Posição ∝ vol-alvo / vol-realizada, limitada a [0, max_lev].

    Em calmaria aumenta a exposição; em turbulência reduz — mantém o risco em
    dólar estável. `target_annual` é a vol anual desejada (cripto ~0.6 = 60%).
    """
    bars = _bars_por_ano(close.index)
    alvo_bar = target_annual / np.sqrt(bars)
    rv = realized_vol(close, lookback)
    return (alvo_bar / rv).clip(0, max_lev).fillna(0.0)


def backtest_estrategias(df: pd.DataFrame, fee: float = 0.001) -> list[Estrategia]:
    """Compara a estratégia técnica com baselines (comprar/segurar, reversão).

    `fee` é a taxa por operação (fração). Reversão = aposta contra a última vela
    (baseline natural quando o diagnóstico aponta reversão à média).
    """
    close = df["close"]
    ret = close.pct_change().fillna(0)
    ppa = _bars_por_ano(df.index)
    sinal_rev = -np.sign(ret)  # contra o último movimento
    return [
        _avalia("Técnica (padrões)", tech_position(df), ret, fee, ppa),
        _avalia("Comprar e segurar", pd.Series(1.0, index=df.index), ret, 0.0, ppa),
        _avalia("Reversão (1 vela)", pd.Series(sinal_rev, index=df.index), ret, fee, ppa),
    ]
