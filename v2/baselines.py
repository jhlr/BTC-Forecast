"""
Painel de baselines clássicos de regressão (sklearn) — o "piso" honesto.

Porta a metodologia do Projeto 2 do mestrado para o v2: a partir de uma janela
deslizante sobre o passado, prevê o **log-retorno** das próximas `horizon` velas
com quatro algoritmos lineares e de árvore, separa treino/validação/teste no
tempo (sem embaralhar) e mede tudo em **MAPE**, sempre contra o passeio aleatório
(preço não muda). Serve de referência para o Chronos: se um Ridge empata com o
random walk, o foundation model precisa superar esse mesmo piso para valer a pena.

Lição central do Projeto 2: prever o **nível** de preço (não-estacionário) faz as
árvores falharem ao não extrapolar; prever o **log-retorno** (estacionário) e
reconstruir o preço com `exp` põe todos os modelos no mesmo páreo do baseline.

Pure pandas/numpy/sklearn — não carrega torch/chronos. As features de engenharia
(retorno, amplitude, volatilidade, distância da média, volume) vêm do Projeto 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Engenharia de atributos (Projeto 1) + alvo log-retorno (Projeto 2)
# --------------------------------------------------------------------------- #
N_LAGS = 6  # quantos log-retornos passados entram como atributo
VOL_WIN = 24  # janela da volatilidade realizada (desvio dos retornos)
MM_WIN = 24  # janela da média móvel (distância preço↔média)
VOLUME_WIN = 96  # janela do z-score do volume (mantém o atributo estacionário)


def mape(real, prev) -> float:
    """Erro percentual absoluto médio (fração, não %). Escala-livre, como no
    Projeto: apropriado a preços de magnitudes diferentes (BTC, alts em BTC)."""
    real = np.asarray(real, dtype=float)
    prev = np.asarray(prev, dtype=float)
    return float(np.mean(np.abs((real - prev) / real)))


def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Só os atributos (sem alvo), com SÓ o passado. Mantém os NaN das bordas das
    janelas — o caller decide o que descartar (treino descarta também a cauda sem
    alvo; a predição mantém a última linha, que tem atributos mas ainda não tem
    futuro)."""
    close, high, low, op = df["close"], df["high"], df["low"], df["open"]
    ret = np.log(close).diff()

    feat = pd.DataFrame(index=df.index)
    for k in range(1, N_LAGS + 1):
        feat[f"ret_lag{k}"] = ret.shift(k)  # momentum/reversão recentes
    feat["amplitude"] = (high - low) / op  # range relativo da vela
    feat["volatilidade"] = ret.rolling(VOL_WIN).std()
    feat["mm_gap"] = np.log(close) - np.log(close.rolling(MM_WIN).mean())  # dist. da média
    if "volume" in df:
        lv = np.log1p(df["volume"])  # z-score móvel: nível do volume deriva no tempo
        feat["vol_z"] = (lv - lv.rolling(VOLUME_WIN).mean()) / lv.rolling(VOLUME_WIN).std()
    feat["hora"] = df.index.hour
    feat["dia_semana"] = df.index.dayofweek
    return feat


def build_features(df: pd.DataFrame, horizon: int = 12) -> pd.DataFrame:
    """Matriz de atributos + alvo a partir de um OHLCV indexado no tempo.

    O alvo é o log-retorno acumulado até `horizon` velas à frente — estacionário,
    ao contrário do nível de preço. Retorna sem NaN (bordas das janelas e cauda
    sem futuro descartadas). Para o painel (`run_panel`).
    """
    feat = _engineer(df)
    feat["close"] = df["close"]
    feat["alvo_ret"] = np.log(df["close"].shift(-horizon)) - np.log(df["close"])
    return feat.dropna()


# --------------------------------------------------------------------------- #
# Separação temporal (Projeto 2): 70 / 15 / 15, sem embaralhar
# --------------------------------------------------------------------------- #
@dataclass
class Split:
    Xtr: pd.DataFrame
    Xva: pd.DataFrame
    Xte: pd.DataFrame
    ytr: pd.Series
    yva: pd.Series
    yte: pd.Series
    close_va: pd.Series  # preço base p/ reconstruir cada conjunto
    close_te: pd.Series
    real_va: pd.Series  # preço real em t+horizon (alvo em nível)
    real_te: pd.Series


def temporal_split(feat: pd.DataFrame, horizon: int, tr: float = 0.70, va: float = 0.15) -> Split:
    """Corte cronológico 70/15/15 (padrão). Sem shuffle: validação e teste são
    sempre o futuro do treino, como manda a avaliação honesta de série temporal."""
    cols = [c for c in feat.columns if c not in ("close", "alvo_ret")]
    n = len(feat)
    i_tr, i_va = int(n * tr), int(n * (tr + va))
    bloco = lambda a, b: (
        feat.iloc[a:b][cols],
        feat.iloc[a:b]["alvo_ret"],
        feat.iloc[a:b]["close"],
    )
    Xtr, ytr, _ = bloco(0, i_tr)
    Xva, yva, c_va = bloco(i_tr, i_va)
    Xte, yte, c_te = bloco(i_va, n)
    return Split(
        Xtr,
        Xva,
        Xte,
        ytr,
        yva,
        yte,
        c_va,
        c_te,
        c_va * np.exp(yva),
        c_te * np.exp(yte),  # preço real em t+H
    )


# --------------------------------------------------------------------------- #
# Grade de modelos (Projeto 2): 2 lineares + 2 de árvore, ≤3 combos cada
# --------------------------------------------------------------------------- #
def _grade():
    """Importa o sklearn só aqui (mantém o módulo leve até rodar o painel)."""
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import ElasticNet, Ridge

    return {
        "Ridge": (Ridge, [{"alpha": a} for a in (0.1, 1.0, 10.0)]),
        "ElasticNet": (
            ElasticNet,
            [{"alpha": a, "l1_ratio": 0.5, "max_iter": 5000} for a in (1e-4, 1e-3, 1e-2)],
        ),
        "RandomForest": (
            RandomForestRegressor,
            [
                {"n_estimators": 200, "max_depth": d, "random_state": 42, "n_jobs": -1}
                for d in (6, 12, None)
            ],
        ),
        "GradientBoosting": (
            GradientBoostingRegressor,
            [
                {"n_estimators": 200, "learning_rate": lr, "max_depth": 3, "random_state": 42}
                for lr in (0.05, 0.1)
            ],
        ),
    }


def _treina(Cls, params, Xtr, ytr):
    """Modelo = StandardScaler + estimador (Projeto 2). Escalar ajuda os lineares
    e não atrapalha as árvores; o scaler é ajustado SÓ no treino."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    modelo = make_pipeline(StandardScaler(), Cls(**params))
    modelo.fit(Xtr, ytr)
    return modelo


@dataclass
class Resultado:
    algoritmo: str
    params: dict
    val_mape: float
    test_mape: float


# --------------------------------------------------------------------------- #
# Painel completo
# --------------------------------------------------------------------------- #
def run_panel(
    df: pd.DataFrame,
    horizon: int = 12,
    mlflow_uri: str | None = "sqlite:///mlflow.db",
    experiment: str = "baselines-classicos",
    progress=None,
) -> dict:
    """Treina os 4 algoritmos, escolhe o melhor combo de cada na VALIDAÇÃO e o
    avalia no TESTE, tudo em MAPE contra o random walk. Registra no MLflow se
    `mlflow_uri` for dado. Retorna {resultados, baseline_val, baseline_test,
    melhor, horizon, n}.

    `df` é um OHLCV (use `data.load_ohlcv`); reamostre antes se quiser outra escala.
    """
    feat = build_features(df, horizon=horizon)
    if len(feat) < 200:
        raise SystemExit(f"Poucos dados após a engenharia ({len(feat)} linhas).")
    sp = temporal_split(feat, horizon=horizon)

    # baseline random walk: log-retorno previsto = 0 -> preço previsto = close atual
    base_val = mape(sp.real_va, sp.close_va)
    base_test = mape(sp.real_te, sp.close_te)

    mlf = None
    if mlflow_uri:
        import mlflow

        mlflow.set_tracking_uri(mlflow_uri)
        mlflow.set_experiment(experiment)
        mlf = mlflow

    grade = _grade()
    resultados: list[Resultado] = []
    feito = 0
    total = sum(len(c) for _, c in grade.values())
    for algo, (Cls, combos) in grade.items():
        melhor = None
        for params in combos:
            modelo = _treina(Cls, params, sp.Xtr, sp.ytr)
            prev_val = sp.close_va.to_numpy() * np.exp(modelo.predict(sp.Xva))
            m_val = mape(sp.real_va, prev_val)
            if melhor is None or m_val < melhor[0]:
                melhor = (m_val, params, modelo)
            feito += 1
            if progress:
                progress(feito / total)
        m_val, params, modelo = melhor
        prev_te = sp.close_te.to_numpy() * np.exp(modelo.predict(sp.Xte))
        m_test = mape(sp.real_te, prev_te)
        resultados.append(Resultado(algo, params, m_val, m_test))

        if mlf:
            with mlf.start_run(run_name=algo):
                mlf.log_params(
                    {"algoritmo": algo, "horizon": horizon, "alvo": "log-retorno", **params}
                )
                mlf.log_metrics({"val_mape": m_val, "test_mape": m_test, "mape_naive": base_test})

    resultados.sort(key=lambda r: r.test_mape)
    return {
        "resultados": resultados,
        "baseline_val": base_val,
        "baseline_test": base_test,
        "melhor": resultados[0].algoritmo,
        "horizon": horizon,
        "n": len(feat),
    }


# --------------------------------------------------------------------------- #
# Forecast pontual (1 modelo, rápido) — para entrar no ensemble do pipeline
# --------------------------------------------------------------------------- #
# config enxuta por modelo (sem grade: o pipeline precisa de velocidade, não de
# seleção). Alpha pequeno no Ridge -> ajuste flexível na janela recente.
_SOLO = {
    "ridge": ("Ridge", {"alpha": 1.0}),
    "elasticnet": ("ElasticNet", {"alpha": 1e-3, "l1_ratio": 0.5, "max_iter": 5000}),
    "rf": (
        "RandomForest",
        {"n_estimators": 200, "max_depth": 12, "random_state": 42, "n_jobs": -1},
    ),
    "gb": (
        "GradientBoosting",
        {"n_estimators": 200, "learning_rate": 0.1, "max_depth": 3, "random_state": 42},
    ),
}


def forecast_point(
    df: pd.DataFrame, horizon: int = 12, context: int | None = 5000, model: str = "ridge"
) -> float:
    """Preço previsto em t+`horizon` por UM baseline clássico (rápido, sem grade).

    Treina o modelo no log-retorno futuro sobre a janela recente (`context` velas,
    None = tudo) e prevê a partir da última vela conhecida; reconstrói o preço com
    `close·exp(ret)`. Pensado para entrar como mais um voto no ensemble do pipeline.
    """
    nome, params = _SOLO.get(model, _SOLO["ridge"])
    feat = _engineer(df).dropna()  # tira o aquecimento; mantém a última vela
    close = df["close"]
    alvo = (np.log(close.shift(-horizon)) - np.log(close)).reindex(feat.index)
    tem = alvo.notna()
    Xtr, ytr = feat[tem], alvo[tem]
    if context:
        Xtr, ytr = Xtr.iloc[-context:], ytr.iloc[-context:]
    Cls = _grade()[nome][0]  # reusa o mapeamento nome -> classe sklearn
    est = _treina(Cls, params, Xtr, ytr)
    pred_ret = float(est.predict(feat.iloc[[-1]])[0])
    return float(close.iloc[-1] * np.exp(pred_ret))


def format_panel(res: dict) -> str:
    """Tabela legível do resultado de `run_panel` (para CLI/print)."""
    linhas = [
        f"Painel de baselines clássicos (horizon={res['horizon']}, {res['n']:,} amostras)",
        f"{'modelo':18} {'val MAPE':>10} {'test MAPE':>10}",
    ]
    for r in res["resultados"]:
        linhas.append(f"{r.algoritmo:18} {r.val_mape:>10.3%} {r.test_mape:>10.3%}")
    linhas.append(f"{'Random walk':18} {res['baseline_val']:>10.3%} {res['baseline_test']:>10.3%}")
    melhor = next(r for r in res["resultados"] if r.algoritmo == res["melhor"])
    venceu = "supera" if melhor.test_mape < res["baseline_test"] else "empata/perde p/"
    linhas.append(f"\nMelhor: {res['melhor']} ({melhor.test_mape:.3%}) — {venceu} o random walk.")
    return "\n".join(linhas)
