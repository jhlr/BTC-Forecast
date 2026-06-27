"""
Outros foundation models zero-shot, com a MESMA interface do Chronos.

Cada adaptador expõe `predict_quantiles(context, prediction_length, quantile_levels)`
devolvendo um tensor (1, horizon, n_quantis) — então entra direto em
`models.forecast`, no overlay e no ensemble do app, sem tratar caso a caso.

Nenhum foundation treina do zero: todos são pré-treinados (TimesFM/Google,
Moirai/Salesforce, Lag-Llama, TTM/IBM). Rodam em CPU (overlay não é crítico em
latência e o suporte a MPS varia entre eles).

Também mora aqui o ARIMA (statsmodels) — um baseline estatístico clássico que,
ao contrário dos foundation, reajusta na própria janela a cada previsão. Expõe a
mesma interface, então entra no overlay/ensemble do mesmo jeito.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys

import numpy as np
import torch

DEVICE = "cpu"


@contextlib.contextmanager
def _logging_at(level: str):
    """Eleva o nível do root logger no bloco (alguns modelos logam INFO de
    download/load no root). Só afeta verbosidade — não esconde avisos/erros."""
    root = logging.getLogger()
    antes = root.level
    root.setLevel(getattr(logging, level))
    try:
        yield
    finally:
        root.setLevel(antes)


CTX_CAP = 512  # contexto máx. p/ estes modelos (suficiente p/ comparar no gráfico)

# nome público -> identificador no HuggingFace
FOUND_REPOS = {
    "timesfm": "google/timesfm-2.5-200m-pytorch",
    "moirai": "Salesforce/moirai-1.1-R-small",
    "lag-llama": "time-series-foundation-models/Lag-Llama",
    "ttm": "ibm-granite/granite-timeseries-ttm-r2",
}

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def _src(nome: str) -> str:
    """Caminho local `models/<nome>` se existir; senão o repo do HuggingFace.
    Permite rodar offline a partir da cópia local dos modelos baixados."""
    local = os.path.join(MODELS_DIR, nome)
    return local if os.path.isdir(local) else FOUND_REPOS[nome]


def _fit_context(vals: np.ndarray, n: int) -> np.ndarray:
    """Últimos `n` pontos (preenche à esquerda com o 1º se faltar histórico)."""
    v = np.asarray(vals, dtype=np.float32).ravel()
    if len(v) >= n:
        return v[-n:]
    return np.concatenate([np.full(n - len(v), v[0], dtype=np.float32), v])


def _as_out(q_hxq: np.ndarray):
    """(horizon, n_quantis) -> (quantis, média) como `Chronos.predict_quantiles`.

    Os chamadores fazem `q, _ = predict_quantiles(...)`; devolvemos a 2ª posição
    (média) como None pois não é usada.
    """
    out = torch.tensor(np.asarray(q_hxq, dtype=np.float32)).unsqueeze(0)
    return out, None


# --------------------------------------------------------------------------- #
# TimesFM 2.5 (Google) — quantis nativos (deciles)
# --------------------------------------------------------------------------- #
class _TimesFM:
    PATCH = 128  # output patch do TimesFM 2.5: max_horizon precisa ser múltiplo disto

    def __init__(self, max_context: int, max_horizon: int):
        import timesfm

        self.h_max = max_horizon  # cap real das previsões (ex.: 64)
        # compila com um múltiplo de 128 p/ não cair no override interno (que loga
        # INFO); previsões <= h_max seguem válidas.
        comp_h = -(-max_horizon // self.PATCH) * self.PATCH
        with _logging_at("WARNING"):  # evita o INFO de download/load no console
            self.m = timesfm.TimesFM_2p5_200M_torch.from_pretrained(_src("timesfm"))
            self.m.compile(
                timesfm.ForecastConfig(
                    max_context=max_context,
                    max_horizon=comp_h,
                    normalize_inputs=True,
                    use_continuous_quantile_head=True,
                    fix_quantile_crossing=True,
                )
            )

    def predict_quantiles(self, context, prediction_length, quantile_levels):
        h = min(prediction_length, self.h_max)
        ctx = _fit_context(_to_np(context), CTX_CAP)
        _, quant = self.m.forecast(horizon=h, inputs=[ctx])  # (1, h, 10): col0=média
        quant = np.asarray(quant)[0]  # (h, 10)
        cols = [int(np.clip(round(q * 10), 1, 9)) for q in quantile_levels]
        return _as_out(quant[:, cols])


# --------------------------------------------------------------------------- #
# Moirai 1.1-R (Salesforce) — probabilístico por amostragem
# --------------------------------------------------------------------------- #
class _Moirai:
    def __init__(self, context_length: int, prediction_length: int):
        from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

        self.c = min(context_length, CTX_CAP)
        self.h = prediction_length
        module = MoiraiModule.from_pretrained(_src("moirai"))
        self.m = MoiraiForecast(
            module=module,
            prediction_length=prediction_length,
            context_length=self.c,
            patch_size=32,
            num_samples=100,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        )

    def predict_quantiles(self, context, prediction_length, quantile_levels):
        ctx = _fit_context(_to_np(context), self.c)
        pt = torch.tensor(ctx).reshape(1, self.c, 1)
        obs = torch.ones(1, self.c, 1, dtype=torch.bool)
        pad = torch.zeros(1, self.c, dtype=torch.bool)
        with torch.no_grad():
            samples = self.m(past_target=pt, past_observed_target=obs, past_is_pad=pad)
        arr = samples[0].numpy()  # (num_samples, h)
        q = np.quantile(arr, quantile_levels, axis=0)  # (n_q, h)
        return _as_out(q.T[:prediction_length])


# --------------------------------------------------------------------------- #
# Lag-Llama — probabilístico via gluonts
# --------------------------------------------------------------------------- #
class _no_shadow:
    """O Lag-Llama faz `from data.augmentations...` (import absoluto) e conta com o
    pacote `data` do site-packages. Mas o Streamlit põe a pasta `v2/` no sys.path,
    então `import data` acha o nosso `v2/data.py` (e a pasta `data/` de CSVs) e
    quebra. Remove temporariamente do sys.path os caminhos que ofuscam o `data`
    do site-packages durante o import do Lag-Llama.
    """

    def __enter__(self):
        v2dir = os.path.dirname(os.path.abspath(__file__))
        root = os.path.dirname(v2dir)
        ofusca = {v2dir, root, "", os.getcwd()}
        self.saved = list(sys.path)
        sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") not in ofusca]

    def __exit__(self, *exc):
        sys.path[:] = self.saved


class _full_load:
    """torch>=2.6 usa weights_only=True por padrão; o checkpoint do Lag-Llama
    (oficial, do HF) guarda hiperparâmetros não-tensores. Restaura o load
    completo só dentro deste bloco."""

    def __enter__(self):
        self.orig = torch.load
        torch.load = lambda *a, **k: self.orig(*a, **{**k, "weights_only": False})

    def __exit__(self, *exc):
        torch.load = self.orig


def _patch_gluonts_freq():
    """Compat gluonts 0.14 × pandas 2: o pandas passou a nomear os offsets de
    hora/minuto/segundo como 'h'/'min'/'s'; o gluonts ainda compara com os nomes
    antigos 'H'/'T'/'S'. Normaliza a saída de `norm_freq_str` para os antigos.
    """
    import gluonts.time_feature.lag as lag

    if getattr(lag, "_btc_freq_patched", False):
        return
    orig = lag.norm_freq_str
    # pandas 2.2 renomeou os offsets; mapeia de volta aos nomes que o gluonts espera
    antigos = {"h": "H", "min": "T", "s": "S", "ME": "M", "QE": "Q", "YE": "A"}
    lag.norm_freq_str = lambda f: antigos.get(orig(f), orig(f))
    lag._btc_freq_patched = True


# lags do Lag-Llama com os aliases ATUAIS do pandas (mesmos lags do default
# ["Q","M","W","D","H","T","S"], sem disparar a depreciação de 'S'/'H'/'T')
LAGS_SEQ = ["QE", "ME", "W", "D", "h", "min", "s"]


def _patch_gluonts_indexing():
    """Corrige `slice_along_dim` do gluonts.torch.util: ele indexa o tensor com uma
    LISTA (`a[idx]`), depreciado no torch (vira erro no 2.9). Troca por `a[tuple(idx)]`.
    Só é chamado internamente no util.py (pela global do módulo), então o patch pega.
    """
    import gluonts.torch.util as gu

    if getattr(gu, "_btc_idx_patched", False):
        return

    def slice_along_dim(a, dim, slice_):
        idx = [slice(None)] * len(a.shape)
        idx[dim] = slice_
        return a[tuple(idx)]

    gu.slice_along_dim = slice_along_dim
    gu._btc_idx_patched = True


# aliases de offset depreciados no pandas 2.2 -> atuais (mesma classe de offset)
_OFFSET_ATUAL = {"H": "h", "T": "min", "S": "s", "L": "ms", "U": "us", "N": "ns"}


def _patch_lagllama_timefeat():
    """O Lag-Llama chama `time_features_from_frequency_str("S")` (alias depreciado),
    disparando o FutureWarning de 'S'. Traduz o alias p/ o atual ('s') antes da
    chamada — mesma classe de offset (Second), mesmas features, sem aviso.
    """
    import re

    import lag_llama.gluon.estimator as est

    if getattr(est, "_btc_tf_patched", False):
        return
    orig = est.time_features_from_frequency_str

    def modern(freq):
        m = re.match(r"^(\d*)([A-Za-z]+)$", str(freq))
        if not m:
            return orig(freq)
        n, unit = m.groups()
        return orig(n + _OFFSET_ATUAL.get(unit, unit))

    est.time_features_from_frequency_str = modern
    est._btc_tf_patched = True


class _LagLlama:
    def __init__(self, context_length: int, prediction_length: int, freq: str):
        from huggingface_hub import hf_hub_download

        with _no_shadow():  # resolve `from data.augmentations` p/ o site-packages
            from lag_llama.gluon.estimator import LagLlamaEstimator

        _patch_gluonts_freq()
        _patch_gluonts_indexing()
        _patch_lagllama_timefeat()
        self.c = min(context_length, CTX_CAP)
        self.h = prediction_length
        self.freq = freq
        local_ckpt = os.path.join(MODELS_DIR, "lag-llama", "lag-llama.ckpt")
        ckpt = (
            local_ckpt
            if os.path.exists(local_ckpt)
            else hf_hub_download(FOUND_REPOS["lag-llama"], "lag-llama.ckpt")
        )
        with _full_load():
            ea = torch.load(ckpt, map_location=DEVICE)["hyper_parameters"]["model_kwargs"]
            est = LagLlamaEstimator(
                ckpt_path=ckpt,
                prediction_length=prediction_length,
                context_length=self.c,
                input_size=ea["input_size"],
                n_layer=ea["n_layer"],
                n_embd_per_head=ea["n_embd_per_head"],
                n_head=ea["n_head"],
                scaling=ea["scaling"],
                time_feat=ea["time_feat"],
                lags_seq=LAGS_SEQ,
                nonnegative_pred_samples=True,
                num_parallel_samples=100,
                batch_size=1,
                device=torch.device(DEVICE),
            )
            self.predictor = est.create_predictor(
                est.create_transformation(), est.create_lightning_module()
            )

    def predict_quantiles(self, context, prediction_length, quantile_levels):
        import pandas as pd
        from gluonts.dataset.pandas import PandasDataset

        ctx = _fit_context(_to_np(context), self.c)
        idx = pd.date_range("2020-01-01", periods=len(ctx), freq=self.freq)
        ds = PandasDataset(pd.DataFrame({"target": ctx}, index=idx), target="target")
        fc = next(iter(self.predictor.predict(ds, num_samples=100)))
        q = np.quantile(fc.samples, quantile_levels, axis=0)  # (n_q, h)
        return _as_out(q.T[:prediction_length])


# --------------------------------------------------------------------------- #
# TTM r2 (IBM) — ponto determinístico (banda degenerada)
# --------------------------------------------------------------------------- #
class _TTM:
    def __init__(self):
        from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction

        self.m = TinyTimeMixerForPrediction.from_pretrained(_src("ttm")).to(DEVICE)
        self.c = self.m.config.context_length  # 512
        self.h = self.m.config.prediction_length  # 96

    def predict_quantiles(self, context, prediction_length, quantile_levels):
        ctx = _fit_context(_to_np(context), self.c)
        x = torch.tensor(ctx).reshape(1, self.c, 1).to(DEVICE)
        with torch.no_grad():
            pred = self.m(past_values=x).prediction_outputs[0, :, 0].cpu().numpy()
        pred = pred[:prediction_length]  # determinístico: banda = mesmo valor
        return _as_out(np.repeat(pred[:, None], len(quantile_levels), axis=1))


def _to_np(context) -> np.ndarray:
    """Aceita tensor/array/lista 1D e devolve numpy float32."""
    if isinstance(context, torch.Tensor):
        return context.detach().cpu().numpy()
    return np.asarray(context, dtype=np.float32)


# --------------------------------------------------------------------------- #
# ARIMA (statsmodels) — baseline estatístico clássico (não é foundation)
# --------------------------------------------------------------------------- #
ARIMA_CTX = 128  # janela própria do ARIMA: não é rede neural, não usa contexto longo
ARIMA_PQ = range(0, 3)  # grade de p e q testada na seleção por AIC (d=1 p/ preço)

# modelos clássicos (não-foundation) sobreponíveis no gráfico — leem/ajustam
# na própria janela de contexto a cada previsão (não baixam checkpoint).
CLASSICOS = ["arima", "tecnico"]


ARIMA_VOL_WIN = 14  # janela da volatilidade realizada (desvio-padrão dos retornos)


def _best_arima_order(y, d_opts=(0, 1)):
    """Box-Jenkins canônico: escolhe (p,d,q) + trend por menor AIC (auto.arima enxuto).

    Para cada d testa o trend adequado: d=0 (série estacionária) com/sem constante
    ('c'/'n'); d≥1 com/sem drift ('t'/'n'). Devolve `(order, trend)`.
    """
    from statsmodels.tsa.arima.model import ARIMA

    melhor = None
    for d in d_opts:
        trends = ("c", "n") if d == 0 else ("n", "t")
        for p in ARIMA_PQ:
            for q in ARIMA_PQ:
                for trend in trends:
                    try:
                        res = ARIMA(y, order=(p, d, q), trend=trend).fit()
                    except Exception:
                        continue
                    if melhor is None or res.aic < melhor[0]:
                        melhor = (res.aic, (p, d, q), trend)
    return (melhor[1], melhor[2]) if melhor else ((0, 1, 0), "n")


def arima_vol_forecast(
    close,
    context: int = ARIMA_CTX,
    horizon: int = 12,
    back: int = 0,
    passo=None,
    vol_win: int = ARIMA_VOL_WIN,
) -> "object":
    """ARIMA reposto para prever **VOLATILIDADE**, não direção.

    O preço do BTC ≈ passeio aleatório (ARIMA não acha direção → reta). Mas a
    volatilidade tem estrutura — clusteriza e reverte à média — e aí o ARIMA prevê
    de verdade. Modela a vol realizada (desvio-padrão móvel dos log-retornos) com
    Box-Jenkins (order por AIC, d∈{0,1}) e faz o forecast recursivo de H passos:
    uma curva que reverte à média (NÃO uma reta).

    Devolve isso como um **cone de preço** p/ entrar no gráfico: `mid` = último
    preço (vol não dá direção), `low/high` = preço · exp(∓ z · vol acumulada
    prevista). O cone alarga/estreita conforme a vol prevista — não é banda de vol
    constante. `real` = preço real (p/ ver se ficou dentro do cone). Também carrega
    a vol prevista/realizada por passo nas colunas `vol`/`vol_real`.
    """
    import warnings

    import pandas as pd
    from scipy.stats import norm
    from statsmodels.tsa.arima.model import ARIMA

    vals = np.asarray(close.to_numpy(), dtype=float)
    split = len(vals) - back
    ret = pd.Series(np.log(np.clip(vals, 1e-9, None))).diff()  # log-retornos
    vol_full = ret.rolling(vol_win).std().to_numpy()  # vol realizada por candle
    train = vol_full[:split]
    train = train[~np.isnan(train)][-context:]

    with warnings.catch_warnings():  # cala avisos de convergência
        warnings.simplefilter("ignore")
        try:
            order, trend = _best_arima_order(train, d_opts=(0, 1))
            res = ARIMA(train, order=order, trend=trend).fit()
            vol_pred = np.asarray(res.get_forecast(horizon).predicted_mean)
        except Exception:
            vol_pred = np.full(horizon, train[-1])  # fallback: vol atual constante
    vol_pred = np.clip(vol_pred, 1e-9, None)  # vol não é negativa

    z = norm.ppf(0.9)  # banda 10–90%
    cumstd = np.sqrt(np.cumsum(vol_pred**2))  # vol acumulada (variâncias somam)
    p0 = float(vals[split - 1])
    mid = np.full(horizon, p0)

    if passo is None:
        passo = close.index[-1] - close.index[-2]
    ult = close.index[split - 1]
    idx = pd.DatetimeIndex([ult + passo * (i + 1) for i in range(horizon)], name="timestamp")
    out = pd.DataFrame(
        {
            "low": p0 * np.exp(-z * cumstd),
            "mid": mid,
            "high": p0 * np.exp(z * cumstd),
            "vol": vol_pred,
        },
        index=idx,
    )
    out["real"] = close.reindex(idx).to_numpy()
    out["vol_real"] = pd.Series(vol_full, index=close.index).reindex(idx).to_numpy()
    return out


def load(nome: str, context: int, horizon: int, freq: str = "h"):
    """Carrega o adaptador do modelo `nome` (mesma interface do Chronos)."""
    if nome == "timesfm":
        return _TimesFM(max_context=min(context, CTX_CAP), max_horizon=horizon)
    if nome == "moirai":
        return _Moirai(context_length=context, prediction_length=horizon)
    if nome == "lag-llama":
        return _LagLlama(context_length=context, prediction_length=horizon, freq=freq)
    if nome == "ttm":
        return _TTM()
    # "arima" e "tecnico" não passam por aqui: têm caminho próprio no app
    # (arima_vol_forecast cone de volatilidade / classic.tech_forecast com OHLC),
    # não a interface close-only de previsão de H passos.
    raise ValueError(f"modelo desconhecido: {nome}. Use {list(FOUND_REPOS) + CLASSICOS}")
