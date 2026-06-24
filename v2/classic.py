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
