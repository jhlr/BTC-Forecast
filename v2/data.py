"""
Dados: leitura de CSV, reamostragem (delta) e download da Binance.

Não depende do modelo — só pandas/requests. Quem só baixa/transforma dados
(`download`, `load_series`, `resample_series`) não precisa carregar torch/chronos.
"""

from __future__ import annotations

import os
import re
import time

import pandas as pd
import requests

# ativos suportados: nome amigável -> símbolo da Binance (Sonic = token "S")
ASSETS = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "BNB": "BNBUSDT",
    "SOL": "SOLUSDT",
    "Sonic": "SUSDT",
}


def csv_path(asset: str, interval: str = "5m") -> str:
    """Caminho do CSV base de um ativo (`data/btc_5m_raw.csv`, `data/eth_5m_raw.csv`...)."""
    return f"data/{asset.lower()}_{interval}_raw.csv"


# duração de cada candle em milissegundos, por intervalo da Binance
_INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}


# --------------------------------------------------------------------------- #
# Leitura / transformação
# --------------------------------------------------------------------------- #
def load_series(path: str) -> pd.Series:
    """Lê o CSV e devolve a série de preços de fechamento (indexada por tempo)."""
    df = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    return df["close"]


def load_ohlcv(path: str) -> pd.DataFrame:
    """Lê o CSV completo (OHLCV) indexado por tempo."""
    return pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()


def interval_from_path(path: str) -> str:
    """Extrai o intervalo do nome do arquivo (eth_5m_raw.csv -> '5m')."""
    m = re.search(r"_([0-9]+[mhd])_raw", path)
    return m.group(1) if m else "1h"


def freq_from_interval(s: str) -> str:
    """Alias de frequência do pandas ('5m' -> '5min', '1h' -> '1h', '1d' -> '1D')."""
    return f"{s[:-1]}{ {'m': 'min', 'h': 'h', 'd': 'D'}[s[-1]] }"


def step_from_interval(s: str) -> pd.Timedelta:
    """Converte um intervalo da Binance em Timedelta ('5m' -> 5 min)."""
    return pd.Timedelta(freq_from_interval(s))


def resample_series(close: pd.Series, interval: str) -> pd.Series:
    """Reamostra a série de fechamento para o `interval` (delta).

    Mantém o nº de velas por janela com espaçamento maior -> cobre mais tempo.
    Granularidade mais fina que a série não cria dados; só faz sentido p/ >= nativo.
    """
    return close.resample(freq_from_interval(interval)).last().dropna()


def resample_ohlcv(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Reamostra OHLCV (open=first, high=max, low=min, close=last, volume=sum)."""
    freq = freq_from_interval(interval)
    return pd.DataFrame(
        {
            "open": df["open"].resample(freq).first(),
            "high": df["high"].resample(freq).max(),
            "low": df["low"].resample(freq).min(),
            "close": df["close"].resample(freq).last(),
            "volume": df["volume"].resample(freq).sum(),
        }
    ).dropna()


# --------------------------------------------------------------------------- #
# Tempo real / download (Binance)
# --------------------------------------------------------------------------- #
def fetch_recent(interval: str = "1h", limit: int = 300, symbol: str = "BTCUSDT") -> pd.Series:
    """Busca os candles mais recentes (fechamento) ao vivo na Binance."""
    r = requests.get(
        "https://api.binance.com/api/v3/klines",
        params={"symbol": symbol, "interval": interval, "limit": min(limit, 1000)},
        timeout=10,
    )
    r.raise_for_status()
    klines = r.json()
    idx = pd.to_datetime([k[0] for k in klines], unit="ms")
    return pd.Series([float(k[4]) for k in klines], index=idx, name="close")


def append_live(close: pd.Series, path: str) -> int:
    """Acrescenta (append) ao CSV só os candles novos. Retorna quantos salvou."""
    novos = close
    if os.path.exists(path):
        ultimo = pd.Timestamp(pd.read_csv(path, usecols=["timestamp"])["timestamp"].iloc[-1])
        novos = close[close.index > ultimo]
    if len(novos) == 0:
        return 0
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    novos.rename_axis("timestamp").reset_index().to_csv(
        path, mode="a", header=not os.path.exists(path), index=False
    )
    return len(novos)


def fetch_binance_klines(
    symbol: str = "BTCUSDT", interval: str = "5m", days: int | None = 30, start: str | None = None
) -> pd.DataFrame:
    """Baixa candles OHLCV da API pública da Binance (paginando por tempo).

    BTC/USDT tem dados desde ~17/08/2017. `start` 'YYYY-MM-DD' ignora `days`.
    """
    if interval not in _INTERVAL_MS:
        raise ValueError(f"interval inválido: {interval}. Use {list(_INTERVAL_MS)}")
    url = "https://api.binance.com/api/v3/klines"
    step_ms = _INTERVAL_MS[interval]
    end_ms = int(time.time() * 1000)
    days = max(days, 1) if days is not None else 30

    if start:
        start_ms = int(pd.Timestamp(start).timestamp() * 1000)
        label = f"desde {start}"
    else:
        start_ms = end_ms - days * 86_400_000
        label = f"~{days} dias"

    rows: list[list] = []
    cursor = start_ms
    print(f"Baixando {label} de {symbol} {interval} da Binance...")
    while cursor < end_ms:
        resp = requests.get(
            url,
            params={"symbol": symbol, "interval": interval, "startTime": cursor, "limit": 1000},
            timeout=30,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        cursor = batch[-1][0] + step_ms  # abertura do último + 1 passo
        if len(rows) % 50000 < 1000:
            print(
                f"  ... {len(rows):,} candles " f"(até {pd.to_datetime(cursor, unit='ms').date()})"
            )
        time.sleep(0.1)  # gentileza com o rate limit

    cols = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "qav",
        "trades",
        "tbav",
        "tqav",
        "ignore",
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
    df = df.set_index("timestamp")[["open", "high", "low", "close", "volume"]].astype(float)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    print(f"  -> {len(df):,} candles de {df.index.min()} a {df.index.max()}")
    return df


def download(
    interval: str = "5m", days: int | None = 30, start: str | None = None, out: str | None = None
) -> str:
    """Baixa candles do BTC/USDT e salva em CSV. Retorna o caminho do arquivo."""
    df = fetch_binance_klines(interval=interval, days=days, start=start)
    out = out or f"data/btc_{interval}_raw.csv"
    df.to_csv(out, index=True, index_label="timestamp")
    print(f"CSV raw salvo em: {out}  ({len(df):,} linhas)")
    return out
