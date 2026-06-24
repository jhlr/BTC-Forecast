"""
Geração do dataset raw de preço do Bitcoin via API pública da Binance (op `make`).

Este módulo SÓ baixa e salva os candles OHLCV em CSV (em data/). A análise e a
predição ficam no core, que consome o CSV gerado aqui.

Obs.: NÃO existe preço por minuto desde 2010 — em 2010 o BTC quase não era
negociado. Na Binance, BTC/USDT tem dados desde ~17/08/2017.
"""

from __future__ import annotations

import argparse, time, sys, requests
import pandas as pd

# duração de cada candle em milissegundos, por intervalo da Binance
_INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000,
    "12h": 43_200_000, "1d": 86_400_000,
}


def fetch_binance_klines(symbol: str = "BTCUSDT", interval: str = "5m",
                         days: int | None = 30, start: str | None = None) -> pd.DataFrame:
    """Baixa candles da API pública da Binance na granularidade `interval`.

    A Binance limita 1000 candles por requisição, então paginamos por tempo.
    BTC/USDT tem dados desde ~17/08/2017.

    - interval: '1m', '5m', '15m', '1h', '4h', '1d', etc.
    - start:    data inicial 'YYYY-MM-DD' (ex.: '2017-08-17' = desde o início).
    - days:     usado apenas se start não for informado (últimos N dias).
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
        resp = requests.get(url, params={
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor,
            "limit": 1000,
        }, timeout=30)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        # próximo cursor = abertura do último candle + 1 passo da granularidade
        cursor = batch[-1][0] + step_ms
        if len(rows) % 50000 < 1000:  # progresso a cada ~50k candles
            print(f"  ... {len(rows):,} candles "
                  f"(até {pd.to_datetime(cursor, unit='ms').date()})")
        time.sleep(0.1)  # gentileza com o rate limit

    cols = ["open_time", "open", "high", "low", "close", "volume",
            "close_time", "qav", "trades", "tbav", "tqav", "ignore"]
    df = pd.DataFrame(rows, columns=cols)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
    df = df.set_index("timestamp")
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    print(f"  -> {len(df):,} candles de {df.index.min()} a {df.index.max()}")
    return df


def save_raw_csv(df: pd.DataFrame, path: str) -> None:
    """Salva os dados raw (OHLCV) em CSV, com a coluna de tempo explícita."""
    df.to_csv(path, index=True, index_label="timestamp")
    print(f"CSV raw salvo em: {path}  ({len(df):,} linhas)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Baixa candles OHLCV do BTC/USDT da Binance e salva em CSV.")
    parser.add_argument("--interval", default="5m",
                        help="granularidade: 1m, 5m, 15m, 1h, 4h, 1d (padrão: 5m)")
    parser.add_argument("--start",
                        help="data inicial YYYY-MM-DD (ex.: 2017-08-17 = desde o "
                             "início da Binance). Ignora --days")
    parser.add_argument("--days", type=int, default=30,
                        help="dias de histórico se --start não for usado (padrão: 30)")
    parser.add_argument("--out",
                        help="caminho do CSV (padrão: data/btc_<interval>_raw.csv)")
    args = parser.parse_args(argv)

    df = fetch_binance_klines(interval=args.interval, days=args.days, start=args.start)
    out = args.out or f"data/btc_{args.interval}_raw.csv"
    save_raw_csv(df, out)

if __name__ == "__main__": main(sys.argv[1:])