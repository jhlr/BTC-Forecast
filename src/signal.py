"""
Análise direcional leve com features de mercado (operação `signal`).

Compara — na MESMA régua — duas abordagens e depois as UNE:
  1. Chronos: modelo de preço univariado (zero-shot/ativo), direção = sinal da
     previsão vs último preço.
  2. Classificador (HistGradientBoosting do sklearn) sobre features de
     retorno + volatilidade + VOLUME + CALENDÁRIO (hora, dia da semana, fim de
     semana, mês).

União: ensemble por média de probabilidade e "operar só quando os dois
concordam" (maior precisão, menos operações).

Sem dependência nova: usa o HistGradientBoosting já presente no scikit-learn.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from . import core


def load_ohlcv(path: str) -> pd.DataFrame:
    """Lê o CSV completo (OHLCV) indexado por tempo."""
    return pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()


def resample_ohlcv(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Reamostra OHLCV para o `interval` (open=first, high=max, low=min,
    close=last, volume=sum)."""
    freq = core.freq_from_interval(interval)
    out = pd.DataFrame({
        "open": df["open"].resample(freq).first(),
        "high": df["high"].resample(freq).max(),
        "low": df["low"].resample(freq).min(),
        "close": df["close"].resample(freq).last(),
        "volume": df["volume"].resample(freq).sum(),
    }).dropna()
    return out


def make_features(df: pd.DataFrame, lags: int, horizon: int):
    """Monta X (features conhecidas em t) e y (direção `horizon` velas à frente).

    Todas as features usam só informação até t (sem vazar futuro)."""
    close, vol = df["close"], df["volume"]
    ret = close.pct_change()
    X = pd.DataFrame(index=df.index)
    for k in range(1, lags + 1):                 # retornos defasados
        X[f"ret{k}"] = ret.shift(k - 1)
    for w in (3, 7, 14):                          # volatilidade e momento rolantes
        X[f"vol{w}"] = ret.rolling(w).std()
        X[f"mom{w}"] = ret.rolling(w).mean()
    X["hl_range"] = (df["high"] - df["low"]) / close   # amplitude intra-vela
    lv = np.log1p(vol)                           # volume
    X["logvol"] = lv
    X["vol_chg"] = vol.pct_change()
    X["vol_z"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std()
    idx = df.index                               # calendário
    X["dow"] = idx.dayofweek
    X["hour"] = idx.hour
    X["weekend"] = (idx.dayofweek >= 5).astype(int)
    X["month"] = idx.month

    y = (close.shift(-horizon) > close).astype(int)   # 1 = subiu em +horizon
    data = X.assign(_y=y).replace([np.inf, -np.inf], np.nan).dropna()
    return data.drop(columns="_y"), data["_y"]


def run_neural(df: pd.DataFrame, X: pd.DataFrame, interval: str, input_size: int,
               horizon: int, windows: int, steps: int) -> dict:
    """Treina TiDE, NBEATSx e TFT (NeuralForecast) com as MESMAS features como
    exógenas e devolve {modelo: Series de direção indexada pelo cutoff}."""
    import warnings
    warnings.filterwarnings("ignore")
    from neuralforecast import NeuralForecast
    from neuralforecast.models import TiDE, NBEATSx, TFT

    feat = list(X.columns)
    Y = pd.DataFrame({"unique_id": "btc", "ds": X.index,
                      "y": df["close"].reindex(X.index).to_numpy()})
    for c in feat:
        Y[c] = X[c].to_numpy()
    tk = dict(accelerator="cpu", enable_progress_bar=False, logger=False)
    common = dict(h=horizon, input_size=input_size, hist_exog_list=feat,
                  max_steps=steps, scaler_type="robust", **tk)
    # NBEATSx: stacks de trend/seasonality exigem h>1; com h=1 usa só `identity`
    nbeatsx = NBEATSx(stack_types=["identity", "identity"], n_blocks=[1, 1], **common)
    nf = NeuralForecast(models=[TiDE(**common), nbeatsx, TFT(**common)],
                        freq=core.freq_from_interval(interval))
    cv = nf.cross_validation(df=Y, n_windows=windows, step_size=1, refit=False)
    cv = cv.sort_values("ds").groupby("cutoff", as_index=False).last()  # passo horizon
    base = df["close"].reindex(X.index).reindex(cv["cutoff"]).to_numpy()
    return {m: pd.Series((cv[m].to_numpy() > base).astype(int),
                         index=pd.DatetimeIndex(cv["cutoff"]))
            for m in ("TiDE", "NBEATSx", "TFT")}


def _acc(dir_s: pd.Series, real: pd.Series):
    """Acurácia direcional na interseção dos índices."""
    j = dir_s.index.intersection(real.index)
    return (dir_s.loc[j].to_numpy() == real.loc[j].to_numpy()).mean(), len(j)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Comparação direcional (features + Chronos + redes).")
    p.add_argument("--csv", default="data/btc_5m_raw.csv")
    p.add_argument("--delta", default="1h", help="reamostra a base p/ este intervalo")
    p.add_argument("--horizon", type=int, default=1, help="velas à frente p/ a direção")
    p.add_argument("--lags", type=int, default=6, help="nº de retornos defasados")
    p.add_argument("--windows", type=int, default=500, help="velas de teste (out-of-sample)")
    p.add_argument("--context", type=int, default=256, help="contexto do Chronos")
    p.add_argument("--no-chronos", action="store_true", help="pula o Chronos")
    p.add_argument("--neural", action="store_true",
                   help="também compara TiDE/NBEATSx/TFT (pesado: treina 3 redes)")
    p.add_argument("--nn-input", type=int, default=128, help="lookback das redes")
    p.add_argument("--nn-steps", type=int, default=300, help="passos de treino das redes")
    args = p.parse_args(argv)

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance

    # --- dados + features ------------------------------------------------- #
    df = load_ohlcv(args.csv)
    if args.delta != core.interval_from_path(args.csv):
        df = resample_ohlcv(df, args.delta)
    X, y = make_features(df, args.lags, args.horizon)
    n_test = min(args.windows, len(X) // 5)
    Xtr, ytr = X.iloc[:-n_test], y.iloc[:-n_test]
    Xte, yte = X.iloc[-n_test:], y.iloc[-n_test:]
    real = yte                                              # rótulos do teste (por timestamp)
    base = max(yte.mean(), 1 - yte.mean())
    print(f"Δ {args.delta} · horizon {args.horizon} · {len(X):,} velas com feature "
          f"({len(Xtr):,} treino / {n_test:,} teste) · baseline(maj)={base:.2%}")

    preds = {}      # nome -> Series de direção (0/1) indexada por timestamp

    # --- classificador (volume + calendário + retornos) ------------------- #
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                         l2_regularization=1.0, random_state=0)
    clf.fit(Xtr, ytr)
    preds["Classificador"] = pd.Series((clf.predict_proba(Xte)[:, 1] >= 0.5).astype(int),
                                       index=Xte.index)
    imp = permutation_importance(clf, Xte, yte, n_repeats=5, random_state=0, n_jobs=-1)
    print("\ntop features do classificador (importância por permutação):")
    for j in imp.importances_mean.argsort()[::-1][:8]:
        print(f"  {X.columns[j]:10} {imp.importances_mean[j]:+.4f}")

    # --- Chronos na mesma régua ------------------------------------------- #
    if not args.no_chronos:
        vals = df["close"].to_numpy()
        pos = df["close"].index.get_indexer(Xte.index)
        ok = (pos - args.context + 1 >= 0) & (pos + args.horizon < len(vals))
        t = pos[ok]
        pipe = core.load_pipeline()
        cp = core.forecast_at(pipe, vals, t, args.context, args.horizon)
        preds["Chronos"] = pd.Series((cp > vals[t]).astype(int), index=Xte.index[ok])

    # --- redes (TiDE / NBEATSx / TFT) ------------------------------------- #
    if args.neural:
        print("\ntreinando TiDE/NBEATSx/TFT (pode demorar alguns minutos)...")
        preds.update(run_neural(df, X, args.delta, args.nn_input, args.horizon,
                                n_test, args.nn_steps))

    # --- comparação ------------------------------------------------------- #
    print("\n=== Acurácia direcional (out-of-sample) ===")
    for nome, s in preds.items():
        a, n = _acc(s, real)
        print(f"  {nome:14} {a:.2%}  ({n} velas)")

    # --- união (voto da maioria na interseção) ---------------------------- #
    idx = real.index
    for s in preds.values():
        idx = idx.intersection(s.index)
    if len(idx) and len(preds) > 1:
        M = pd.DataFrame({k: s.loc[idx] for k, s in preds.items()})
        voto = (M.mean(axis=1) >= 0.5).astype(int)
        r = real.loc[idx].to_numpy()
        print("\n=== União ===")
        print(f"  voto da maioria   {(voto.to_numpy() == r).mean():.2%}  ({len(idx)} velas)")
        unanime = M.nunique(axis=1) == 1                   # todos concordam
        if unanime.any():
            acc_u = (M[unanime].iloc[:, 0].to_numpy() == r[unanime.to_numpy()]).mean()
            print(f"  todos concordam   {acc_u:.2%}  (opera em {unanime.mean():.0%} das velas)")


if __name__ == "__main__": main(sys.argv[1:])
