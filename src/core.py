"""
Núcleo da biblioteca: dados + modelo Chronos (foundation pré-treinado da Amazon).

O Chronos é ZERO-SHOT: não treinamos nada por padrão. Ele recebe uma janela de
preços (contexto) e prevê os próximos `horizon` candles.

Funções reutilizáveis (usadas pelo app Streamlit, finetune, etc.):
	load_series      -> série de preços indexada por tempo
	load_pipeline    -> carrega o modelo Chronos (ajustado, se existir)
	forecast         -> previsão (quantis) dos próximos candles
	forecast_holdout -> previsão das últimas velas reais (previsto x real)
	backtest         -> acurácia direcional em janelas deslizantes
	fetch_recent     -> candles mais recentes ao vivo (Binance)

Modelo base: amazon/chronos-bolt-small (baixado na 1ª execução, ~50 MB).
"""

from __future__ import annotations

import os, re, sys

import numpy as np
import pandas as pd
import requests
import torch
from chronos import BaseChronosPipeline

MODELO = "amazon/chronos-bolt-small"   # base (zero-shot)
FINETUNED = "models/chronos-btc"        # ajustado por finetune (se existir)
TRACKING = "sqlite:///mlflow.db"        # store único do MLflow (finetune/base/undo)


def pick_device() -> str:
	"""Escolhe o melhor device disponível: MPS (Apple), CUDA ou CPU."""
	if torch.backends.mps.is_available():
		return "mps"
	if torch.cuda.is_available():
		return "cuda"
	return "cpu"


DEVICE = pick_device()


# --------------------------------------------------------------------------- #
# 1. Dados e modelo
# --------------------------------------------------------------------------- #
def load_series(path: str) -> pd.Series:
	"""Lê o CSV e devolve a série de preços de fechamento (indexada por tempo)."""
	df = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
	return df["close"]


def load_pipeline(model: str | None = None) -> BaseChronosPipeline:
	"""Carrega o Chronos. Usa o modelo ajustado (FINETUNED) se existir; senão o base."""
	if model is None:
		model = FINETUNED if os.path.isdir(FINETUNED) else MODELO
	print(f"Modelo: {model} (device={DEVICE})")
	return BaseChronosPipeline.from_pretrained(model, device_map=DEVICE,
											   dtype=torch.float32)


def interval_from_path(path: str) -> str:
	"""Extrai o intervalo do nome do arquivo (btc_5m_raw.csv -> '5m')."""
	m = re.search(r"btc_([0-9]+[mhd])_", path)
	return m.group(1) if m else "1h"


def freq_from_interval(s: str) -> str:
	"""Alias de frequência do pandas ('5m' -> '5min', '1h' -> '1h', '1d' -> '1D')."""
	return f"{s[:-1]}{ {'m': 'min', 'h': 'h', 'd': 'D'}[s[-1]] }"


def step_from_interval(s: str) -> pd.Timedelta:
	"""Converte um intervalo da Binance em Timedelta ('5m' -> 5 min, '1h' -> 1 h)."""
	return pd.Timedelta(freq_from_interval(s))


def resample_series(close: pd.Series, interval: str) -> pd.Series:
	"""Reamostra a série de fechamento para o `interval` (delta) escolhido.

	Mantém o nº de velas por janela, mas com espaçamento maior/menor -> cobre um
	período total maior/menor. Reamostrar p/ granularidade MAIS FINA que a série
	não cria dados novos; só faz sentido p/ intervalos >= o nativo.
	"""
	return close.resample(freq_from_interval(interval)).last().dropna()


def fetch_recent(interval: str = "1h", limit: int = 300) -> pd.Series:
	"""Busca os candles mais recentes (fechamento) ao vivo na Binance."""
	r = requests.get("https://api.binance.com/api/v3/klines",
					 params={"symbol": "BTCUSDT", "interval": interval,
							 "limit": min(limit, 1000)}, timeout=10)
	r.raise_for_status()
	klines = r.json()
	idx = pd.to_datetime([k[0] for k in klines], unit="ms")
	return pd.Series([float(k[4]) for k in klines], index=idx, name="close")


def append_live(close: pd.Series, path: str) -> int:
	"""Acrescenta (append) ao CSV só os candles novos. Retorna quantos salvou."""
	novos = close
	if os.path.exists(path):
		ultimo = pd.Timestamp(pd.read_csv(path, usecols=["timestamp"])
							  ["timestamp"].iloc[-1])
		novos = close[close.index > ultimo]
	if len(novos) == 0:
		return 0
	os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
	novos.rename_axis("timestamp").reset_index().to_csv(
		path, mode="a", header=not os.path.exists(path), index=False)
	return len(novos)


# --------------------------------------------------------------------------- #
# 2. Previsão (quantis) dos próximos candles a partir do fim da série
# --------------------------------------------------------------------------- #
def forecast(pipe: BaseChronosPipeline, close: pd.Series, context: int = 256,
			 horizon: int = 12, back: int = 0, passo=None) -> pd.DataFrame:
	"""Prevê `horizon` candles. Retorna low/mid/high + coluna `real`.

	Se back>0, a previsão COMEÇA `back` candles antes do fim da série — essas
	primeiras `back` velas caem sobre dados conhecidos (coluna `real` preenchida),
	servindo de autovalidação; o resto é futuro de verdade (`real` = NaN).
	`passo` define o intervalo entre velas (delta); se None, infere da série.
	"""
	split = len(close) - back                  # ponto de partida da previsão
	ctx = torch.tensor(close.to_numpy()[split - context:split], dtype=torch.float32)
	q, _ = pipe.predict_quantiles(ctx, prediction_length=horizon,
								  quantile_levels=[0.1, 0.5, 0.9])
	q = q[0].cpu().numpy()  # shape (horizon, 3)  (.cpu() p/ MPS/CUDA)

	if passo is None:
		passo = close.index[-1] - close.index[-2]  # frequência inferida
	ult = close.index[split - 1]               # último real antes da previsão
	idx = pd.DatetimeIndex([ult + passo * (i + 1) for i in range(horizon)],
						   name="timestamp")
	df = pd.DataFrame({"low": q[:, 0], "mid": q[:, 1], "high": q[:, 2]}, index=idx)
	df["real"] = close.reindex(idx).to_numpy()  # conhecido onde sobrepõe; senão NaN
	return df


def forecast_holdout(pipe: BaseChronosPipeline, close: pd.Series, context: int = 256,
					 horizon: int = 12) -> pd.DataFrame:
	"""Prevê as últimas `horizon` velas (que já temos) p/ comparar previsto x real."""
	split = len(close) - horizon
	ctx = torch.tensor(close.to_numpy()[split - context:split], dtype=torch.float32)
	q, _ = pipe.predict_quantiles(ctx, prediction_length=horizon,
								  quantile_levels=[0.1, 0.5, 0.9])
	q = q[0].cpu().numpy()
	return pd.DataFrame(
		{"low": q[:, 0], "mid": q[:, 1], "high": q[:, 2],
		 "real": close.to_numpy()[split:]},
		index=close.index[split:],
	)


def forecast_at(pipe: BaseChronosPipeline, vals: np.ndarray, ends: np.ndarray,
				context: int = 256, horizon: int = 12, batch: int = 64) -> np.ndarray:
	"""Para cada posição `end` (índice da última vela de contexto, inclusive),
	prevê o preço (mediana) em end+horizon. Retorna array alinhado a `ends`.
	Usado para extrair a direção do Chronos por âncora (comparar/unir com outros
	modelos)."""
	ends = np.asarray(ends)
	out = []
	for i in range(0, len(ends), batch):
		lote = ends[i:i + batch]
		ctx = [torch.tensor(vals[e - context + 1:e + 1], dtype=torch.float32) for e in lote]
		q, _ = pipe.predict_quantiles(ctx, prediction_length=horizon,
									  quantile_levels=[0.5])
		out.extend(q[:, horizon - 1, 0].cpu().numpy())
	return np.asarray(out)


# --------------------------------------------------------------------------- #
# 3. Backtest zero-shot: acurácia direcional em janelas deslizantes
# --------------------------------------------------------------------------- #
def backtest(pipe: BaseChronosPipeline, close: pd.Series, context: int = 256,
			 horizon: int = 12, n_windows: int = 1000, batch: int = 64,
			 progress=None) -> dict:
	"""Janelas deslizantes no fim da série; mede a acurácia direcional."""
	vals = close.to_numpy()
	inicio = max(context, len(vals) - horizon - n_windows)
	anchors = np.arange(inicio, len(vals) - horizon)

	preds, atuais, ultimos = [], [], []
	for i in range(0, len(anchors), batch):
		lote = anchors[i:i + batch]
		ctx = [torch.tensor(vals[a - context:a], dtype=torch.float32) for a in lote]
		q, _ = pipe.predict_quantiles(ctx, prediction_length=horizon,
									  quantile_levels=[0.5])
		preds.extend(q[:, horizon - 1, 0].cpu().numpy())   # preço previsto em t+H
		ultimos.extend(vals[lote - 1])               # último preço do contexto
		atuais.extend(vals[lote + horizon - 1])      # preço real em t+H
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
		"mape": float(np.mean(np.abs(preds - atuais) / atuais)),       # erro % Chronos
		"mape_naive": float(np.mean(np.abs(ultimos - atuais) / atuais)),  # erro % naive
	}


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:
	"""CLI de backtest do modelo ativo (operação `bt`)."""
	import argparse

	parser = argparse.ArgumentParser(description="Backtest direcional do Chronos.")
	parser.add_argument("--csv", default="data/btc_5m_raw.csv")
	parser.add_argument("--context", type=int, default=256)
	parser.add_argument("--horizon", type=int, default=12)
	parser.add_argument("--windows", type=int, default=1000)
	args = parser.parse_args(argv)

	close = load_series(args.csv)
	print(f"Carregado: {len(close):,} candles de {close.index[0]} a {close.index[-1]}")
	pipe = load_pipeline()
	print(f"Backtest com {args.windows} janelas (contexto={args.context}, "
		  f"horizon={args.horizon})...")
	m = backtest(pipe, close, context=args.context, horizon=args.horizon,
				 n_windows=args.windows,
				 progress=lambda p: print(f"  {p:.0%}", end="\r"))

	print(f"\n\nJanelas            : {m['n']:,}")
	print(f"Direção real subiu : {m['subiu']:.2%}")
	print(f"Acurácia direcional: {m['acuracia']:.2%}")
	print(f"Acurácia baseline  : {m['baseline']:.2%}  (classe majoritária)")
	print(f"MAPE Chronos       : {m['mape']:.2%}")
	print(f"MAPE naive         : {m['mape_naive']:.2%}  (preço não muda)")

if __name__ == "__main__": main(sys.argv[1:])