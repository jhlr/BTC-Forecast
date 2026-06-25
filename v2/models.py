"""
Modelo Chronos (foundation zero-shot da Amazon) + previsão e backtest.

Zero-shot: por padrão não treinamos nada. O modelo recebe uma janela de preços
(contexto) e prevê os próximos `horizon` candles em quantis (10/50/90%).
Carrega torch/chronos — importe este módulo só quando for usar o modelo.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline

# cap de threads do torch (evita oversubscription de CPU -> máquina lenta)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", max(1, (os.cpu_count() or 4) // 2))))

MODELO = "amazon/chronos-bolt-small"  # base (zero-shot)
FINETUNED = "models/chronos-btc"  # ajustado por finetune (se existir)

# variantes foundation ZERO-SHOT (nenhuma treina do zero; comparáveis no gráfico)
MODELOS_ZS = {
    "bolt-tiny": "amazon/chronos-bolt-tiny",
    "bolt-mini": "amazon/chronos-bolt-mini",
    "bolt-small": "amazon/chronos-bolt-small",
    "bolt-base": "amazon/chronos-bolt-base",
}


def pick_device() -> str:
    """Escolhe o melhor device disponível: MPS (Apple), CUDA ou CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


DEVICE = pick_device()


def load_pipeline(model: str | None = None) -> BaseChronosPipeline:
    """Carrega o Chronos. Usa o ajustado (FINETUNED) se existir; senão o base.
    Repos `amazon/chronos-*` resolvem p/ a cópia local `models/<nome>` se houver."""
    if model is None:
        model = FINETUNED if os.path.isdir(FINETUNED) else MODELO
    if model.startswith("amazon/"):
        local = os.path.join("models", model.split("/", 1)[1])
        if os.path.isdir(local):
            model = local
    print(f"Modelo: {model} (device={DEVICE})")
    return BaseChronosPipeline.from_pretrained(model, device_map=DEVICE, dtype=torch.float32)


# --------------------------------------------------------------------------- #
# Previsão (quantis)
# --------------------------------------------------------------------------- #
def forecast(
    pipe: BaseChronosPipeline,
    close: pd.Series,
    context: int = 256,
    horizon: int = 12,
    back: int = 0,
    passo=None,
    log: bool = False,
) -> pd.DataFrame:
    """Prevê `horizon` candles. Retorna low/mid/high + coluna `real`.
    `back>0` começa a previsão `back` candles antes do fim (essas caem sobre
    dados conhecidos -> autovalidação; o resto é futuro, `real`=NaN).
    `passo` define o espaçamento dos timestamps futuros; se None, infere.
    `log=True` prevê em log-preço (exp na volta; quantis seguem monótonos).
    """
    split = len(close) - back
    vals = close.to_numpy()[split - context : split]
    ctx = torch.tensor(np.log(vals) if log else vals, dtype=torch.float32)
    q, _ = pipe.predict_quantiles(ctx, prediction_length=horizon, quantile_levels=[0.1, 0.5, 0.9])
    q = q[0].cpu().numpy()  # (.cpu() p/ MPS/CUDA)
    if log:
        q = np.exp(q)
    if passo is None:
        passo = close.index[-1] - close.index[-2]
    ult = close.index[split - 1]
    idx = pd.DatetimeIndex([ult + passo * (i + 1) for i in range(horizon)], name="timestamp")
    df = pd.DataFrame({"low": q[:, 0], "mid": q[:, 1], "high": q[:, 2]}, index=idx)
    df["real"] = close.reindex(idx).to_numpy()  # conhecido onde sobrepõe; senão NaN
    return df


def forecast_holdout(
    pipe: BaseChronosPipeline,
    close: pd.Series,
    context: int = 256,
    horizon: int = 12,
    log: bool = False,
) -> pd.DataFrame:
    """Prevê as últimas `horizon` velas (que já temos) p/ comparar previsto x real."""
    split = len(close) - horizon
    vals = close.to_numpy()[split - context : split]
    ctx = torch.tensor(np.log(vals) if log else vals, dtype=torch.float32)
    q, _ = pipe.predict_quantiles(ctx, prediction_length=horizon, quantile_levels=[0.1, 0.5, 0.9])
    q = q[0].cpu().numpy()
    if log:
        q = np.exp(q)
    return pd.DataFrame(
        {"low": q[:, 0], "mid": q[:, 1], "high": q[:, 2], "real": close.to_numpy()[split:]},
        index=close.index[split:],
    )


def forecast_at(
    pipe: BaseChronosPipeline,
    vals: np.ndarray,
    ends: np.ndarray,
    context: int = 256,
    horizon: int = 12,
    batch: int = 64,
) -> np.ndarray:
    """Para cada posição `end` (última vela de contexto, inclusive), prevê o preço
    (mediana) em end+horizon. Retorna array alinhado a `ends`."""
    ends = np.asarray(ends)
    out = []
    for i in range(0, len(ends), batch):
        lote = ends[i : i + batch]
        ctx = [torch.tensor(vals[e - context + 1 : e + 1], dtype=torch.float32) for e in lote]
        q, _ = pipe.predict_quantiles(ctx, prediction_length=horizon, quantile_levels=[0.5])
        out.extend(q[:, horizon - 1, 0].cpu().numpy())
    return np.asarray(out)


# --------------------------------------------------------------------------- #
# Conformal prediction (calibração empírica da banda)
# --------------------------------------------------------------------------- #
def _conformal_residuals(
    pipe: BaseChronosPipeline,
    close: pd.Series,
    context: int,
    horizon: int,
    n_cal: int,
    batch: int,
) -> np.ndarray:
    """Resíduos |real − mediana| por passo em `n_cal` janelas recentes,
    em ordem temporal. Retorna (n_cal, horizon)."""
    vals = close.to_numpy()
    fim = len(vals) - horizon
    inicio = max(context, fim - n_cal)
    anchors = np.arange(inicio, fim)
    res = np.empty((len(anchors), horizon))
    for i in range(0, len(anchors), batch):
        lote = anchors[i : i + batch]
        ctx = [torch.tensor(vals[a - context : a], dtype=torch.float32) for a in lote]
        q, _ = pipe.predict_quantiles(ctx, prediction_length=horizon, quantile_levels=[0.5])
        mid = q[:, :, 0].cpu().numpy()  # (lote, horizon)
        real = np.stack([vals[a : a + horizon] for a in lote])
        res[i : i + len(lote)] = np.abs(real - mid)
    return res


def conformal_half(
    pipe: BaseChronosPipeline,
    close: pd.Series,
    context: int = 256,
    horizon: int = 12,
    n_cal: int = 200,
    level: float = 0.8,
    batch: int = 64,
) -> np.ndarray:
    """Meia-largura conformal por passo do horizonte (split conformal).

    Para `n_cal` janelas recentes, mede o resíduo |real − mediana| em cada passo
    e devolve o quantil `level` por passo. A banda `mediana ± half` passa a ter
    cobertura empírica ~`level` (em vez de confiar nos quantis nominais).
    """
    res = _conformal_residuals(pipe, close, context, horizon, n_cal, batch)
    return np.quantile(res, level, axis=0)  # (horizon,)


def conformal_half_aci(
    pipe: BaseChronosPipeline,
    close: pd.Series,
    context: int = 256,
    horizon: int = 12,
    n_cal: int = 200,
    level: float = 0.8,
    gamma: float = 0.03,
    batch: int = 64,
) -> np.ndarray:
    """Meia-largura por *Adaptive Conformal Inference* (Gibbs–Candès 2021).

    Em vez de um quantil fixo, ajusta online o nível de cobertura conforme erra:
    αₜ₊₁ = αₜ + γ(α − errₜ). Mantém a cobertura de longo prazo mesmo sob mudança
    de distribuição (regime) — banda alarga quando vinha sub-cobrindo e vice-versa.
    """
    res = _conformal_residuals(pipe, close, context, horizon, n_cal, batch)
    alpha = 1 - level
    halves = np.empty(horizon)
    for h in range(horizon):
        scores = res[:, h]
        a = alpha
        for t in range(1, len(scores)):
            q = np.quantile(scores[:t], np.clip(1 - a, 0.0, 1.0))
            a = a + gamma * (alpha - (1.0 if scores[t] > q else 0.0))
        halves[h] = np.quantile(scores, np.clip(1 - a, 0.01, 0.999))
    return halves


# --------------------------------------------------------------------------- #
# Backtest direcional (janelas deslizantes)
# --------------------------------------------------------------------------- #
def backtest(
    pipe: BaseChronosPipeline,
    close: pd.Series,
    context: int = 256,
    horizon: int = 12,
    n_windows: int = 1000,
    batch: int = 64,
    progress=None,
) -> dict:
    """Janelas deslizantes no fim da série; mede a acurácia direcional."""
    vals = close.to_numpy()
    inicio = max(context, len(vals) - horizon - n_windows)
    anchors = np.arange(inicio, len(vals) - horizon)

    preds, atuais, ultimos = [], [], []
    for i in range(0, len(anchors), batch):
        lote = anchors[i : i + batch]
        ctx = [torch.tensor(vals[a - context : a], dtype=torch.float32) for a in lote]
        q, _ = pipe.predict_quantiles(ctx, prediction_length=horizon, quantile_levels=[0.5])
        preds.extend(q[:, horizon - 1, 0].cpu().numpy())  # preço previsto em t+H
        ultimos.extend(vals[lote - 1])  # último preço do contexto
        atuais.extend(vals[lote + horizon - 1])  # preço real em t+H
        if progress:
            progress(min(i + batch, len(anchors)) / len(anchors))

    preds, atuais, ultimos = map(np.array, (preds, atuais, ultimos))
    dir_pred = np.sign(preds - ultimos)
    dir_real = np.sign(atuais - ultimos)
    return {
        "n": len(anchors),
        "subiu": float(np.mean(dir_real > 0)),
        "acuracia": float(np.mean(dir_pred == dir_real)),
        "baseline": float(max(np.mean(dir_real > 0), np.mean(dir_real < 0))),
        "mape": float(np.mean(np.abs(preds - atuais) / atuais)),
        "mape_naive": float(np.mean(np.abs(ultimos - atuais) / atuais)),
    }
