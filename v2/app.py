"""
App Streamlit + Plotly: visualização do BTC e previsão multi-modelo
(Chronos/Bolt como base, foundation models, ARIMA e análise técnica).

Rode com `python -m v2 run` (a CLI lança via `streamlit run`, porta 8500).
Organizado em funções pequenas; o `main` só orquestra.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# streamlit roda este arquivo pelo caminho: adiciona a raiz do projeto ao path
# para `import v2` funcionar, então importa os módulos do pacote.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from v2 import (  # noqa: E402
    classic,
    data,
    denoise,
    foundation,
    models,
    multiasset,
    patterns,
    pipeline,
)

PALETA = ["#ab47bc", "#26c6da", "#ec407a", "#66bb6a", "#ffa726"]


# --------------------------------------------------------------------------- #
# Recursos cacheados (modelo + dados + previsão). Mudar widget barato não
# recalcula o Chronos; repetir combinação é instantâneo. Ao vivo NÃO usa cache.
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Carregando modelo principal...")
def get_pipeline(asset: str = "BTC"):
    # o finetune é específico do BTC; outros ativos usam o base zero-shot
    return models.load_pipeline() if asset == "BTC" else models.load_pipeline(models.MODELO)


@st.cache_resource(show_spinner="Carregando modelo zero-shot...")
def get_pipeline_id(model_id: str):
    return models.load_pipeline(model_id)


@st.cache_resource(show_spinner="Carregando foundation model (1ª vez baixa)...")
def get_foundation(nome: str, context: int, horizon: int, freq: str):
    return foundation.load(nome, context, horizon, freq)


# outros modelos sobreponíveis: foundation models + clássicos. Só UM Bolt no app
# (o base/ativo, bolt-small) — as outras variantes Bolt não entram como overlay.
OUTROS_MODELOS = list(foundation.FOUND_REPOS) + foundation.CLASSICOS

FEE_PADRAO = 0.001  # taxa por operação usada nos backtests (UI de custo foi removida)
MAX_5M = 6000  # teto de velas 5m exibidas ao fundo (mantém o gráfico responsivo)


def pipeline_de(nome: str, context: int, horizon: int, delta: str):
    """Devolve o pipeline/adaptador do modelo `nome` (Chronos ou foundation)."""
    if nome in models.MODELOS_ZS:
        return get_pipeline_id(models.MODELOS_ZS[nome])
    return get_foundation(nome, context, horizon, data.freq_from_interval(delta))


@st.cache_data(show_spinner="Lendo CSV...")
def get_series(path: str):
    return data.load_series(path)


@st.cache_data(show_spinner="Lendo OHLCV...")
def get_ohlcv(path: str):
    return data.load_ohlcv(path)


@st.cache_data(show_spinner=False)
def serie(asset: str, delta: str):
    if "/" in asset:  # par relativo (ex.: ETH/BTC): razão das duas séries
        alt, base = asset.split("/")
        return multiasset.pair_close(serie(alt, delta), serie(base, delta))
    s = get_series(data.csv_path(asset))
    return s if delta == "5m" else data.resample_series(s, delta)


@st.cache_data(show_spinner=False)
def serie_proc(asset: str, delta: str, metodo: str, win: int):
    """Série do delta com redução de ruído aplicada (ou crua se 'nenhuma')."""
    return denoise.denoise(serie(asset, delta), metodo, win)


@st.cache_data(show_spinner=False)
def ohlcv_proc(asset: str, delta: str, metodo: str, win: int):
    """OHLCV com a mesma suavização da série de fechamento, aplicada por coluna
    (open/high/low/close). Volume fica cru. Usado pelos modelos que leem OHLC."""
    df = ohlcv(asset, delta).copy()
    for col in ("open", "high", "low", "close"):
        if col in df:
            df[col] = denoise.denoise(df[col], metodo, win)
    return df


@st.cache_data(show_spinner=False)
def ohlcv(asset: str, delta: str):
    if "/" in asset:  # OHLCV da razão alt/base
        alt, base = asset.split("/")
        return multiasset.pair_ohlcv(ohlcv(alt, delta), ohlcv(base, delta))
    df = get_ohlcv(data.csv_path(asset))
    return df if delta == "5m" else data.resample_ohlcv(df, delta)


def faz_forecast(asset, close, modo, context, horizon, passo, log=False):
    """Previsão do modelo ativo + nº de velas conhecidas (back)."""
    pipe = get_pipeline(asset)
    if modo == "Prever futuro":
        back = max(1, round(horizon / 3))  # 1/3 cai sobre dados conhecidos
        fc = models.forecast(
            pipe, close, context=context, horizon=horizon, back=back, passo=passo, log=log
        )
    else:
        back = horizon
        fc = models.forecast_holdout(pipe, close, context=context, horizon=horizon, log=log)
    return fc, back


@st.cache_data(show_spinner="Prevendo...")
def prever(asset, modo, delta, context, horizon, log, metodo, win):
    close = serie_proc(asset, delta, metodo, win)
    return faz_forecast(
        asset, close, modo, context, horizon, data.step_from_interval(delta), log=log
    )


@st.cache_data(show_spinner="Calibrando banda (conformal adaptativo)...")
def conformal(asset, delta, context, horizon, metodo, win):
    """Meia-largura por Adaptive Conformal Inference (ajusta a cobertura online;
    corrige a sub-cobertura perigosa melhor que o split conformal estático).
    Calibra sobre a série suavizada (tratada como o real)."""
    return models.conformal_half_aci(
        get_pipeline(asset), serie_proc(asset, delta, metodo, win), context=context, horizon=horizon
    )


def aplica_conformal(fc, half):
    """Substitui a banda nominal pela calibrada: mediana ± half (por passo)."""
    fc = fc.copy()
    fc["low"] = fc["mid"].to_numpy() - half
    fc["high"] = fc["mid"].to_numpy() + half
    return fc


@st.cache_data(show_spinner="Prevendo variante...")
def prever_variante(asset, nome, modo, delta, context, horizon, back, metodo, win):
    passo = data.step_from_interval(delta)
    return models.forecast(
        pipeline_de(nome, context, horizon, delta),
        serie_proc(asset, delta, metodo, win),  # mesma série suavizada dos modelos
        context=context,
        horizon=horizon,
        back=back,
        passo=passo,
    )["mid"]


@st.cache_data(show_spinner="Prevendo (análise técnica)...")
def prever_tecnico(asset, delta, context, horizon, back, metodo, win):
    """Previsão do analisador day-trade (AT) sobre OHLC suavizado — candles + ATR."""
    return classic.tech_forecast(
        ohlcv_proc(asset, delta, metodo, win),
        context=context,
        horizon=horizon,
        back=back,
        passo=data.step_from_interval(delta),
    )["mid"]


@st.cache_data(show_spinner="Prevendo volatilidade (ARIMA)...")
def prever_arima_vol(asset, delta, context, horizon, back, metodo, win):
    """ARIMA reposto p/ prever VOLATILIDADE → cone de preço (low/mid/high + vol)."""
    return foundation.arima_vol_forecast(
        serie_proc(asset, delta, metodo, win),
        context=foundation.ARIMA_CTX,
        horizon=horizon,
        back=back,
        passo=data.step_from_interval(delta),
    )


# --------------------------------------------------------------------------- #
# Config (widgets) e estatísticas derivadas
# --------------------------------------------------------------------------- #
@dataclass
class Cfg:
    asset: str
    modo: str
    context: int
    horizon: int
    n_hist: int
    delta: str
    log: bool
    suave: str
    suave_win: int
    zs_extra: list
    ensemble: bool
    conformal: bool
    painel: str


@dataclass
class Stats:
    base: float
    lo: float
    mid: float
    hi: float
    larg: float  # incerteza: largura relativa da banda
    mov: float  # movimento previsto (mediana)
    direcao: str
    certeza: str  # ALTA / MÉDIA / BAIXA
    cor: str  # cor da banda


CTX_MAX, HOR_MAX = 2048, 64  # limites do Chronos-Bolt


PAINEIS = ["Previsão", "Técnica", "Decisão", "Conjunto", "Backtest"]


def build_sidebar() -> Cfg:
    """Form na sidebar (1 rerun ao aplicar). Seções em expanders; preset máximo."""
    with st.sidebar:
        painel = st.radio("Painel", PAINEIS, help="só o painel escolhido é calculado")
        st.divider()
        st.header("Configuração")
        with st.form("config"):
            ativos = multiasset.disponiveis() or ["BTC"]
            num = st.selectbox("Ativo", ativos, help="o que analisar/prever")
            den = st.selectbox(
                "Denominador (par relativo)",
                ["—"] + ativos,
                help="opcional: razão Ativo/Denominador (ex.: ETH/SOL). "
                "COMPRAR = sobreponderar o Ativo vs o Denominador (pairs trade, mercado-neutro)",
            )
            asset = f"{num}/{den}" if den not in ("—", num) else num
            modo = st.radio("Modo do gráfico", ["Comparar com real (holdout)", "Prever futuro"])
            delta = st.selectbox(
                "Intervalo entre velas (delta)",
                ["5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d"],
                help="base 5m reamostrada; maior = janela cobre mais tempo",
            )

            # janela sempre no máximo dos modelos (contexto/horizonte não são mais
            # ajustáveis); cada modelo usa internamente o que sua arquitetura aceita.
            context, horizon = CTX_MAX, HOR_MAX
            with st.expander("Exibição"):
                n_hist = st.slider("Velas exibidas no gráfico", 100, 2000, 500, 50)

            with st.expander("Sinal & representação"):
                log = st.toggle(
                    "Prever em log-preço",
                    help="comprime extremos; compare o MAPE do holdout",
                )
                suave = st.selectbox(
                    "Redução de ruído (suavização)",
                    denoise.METODOS,
                    help="suaviza o sinal antes de prever (mira a tendência, não o ruído)",
                )
                suave_win = st.slider("Janela da suavização (velas)", 3, 51, 9, 2)

            with st.expander("Modelos & banda"):
                zs_extra = st.multiselect(
                    "Sobrepor outros modelos",
                    OUTROS_MODELOS,
                    max_selections=3,
                    help="máx. 3 — foundation models (timesfm/moirai/lag-llama/ttm; "
                    "baixam na 1ª vez, rodam em CPU), análise técnica (linha de direção) "
                    "e ARIMA (cone de volatilidade prevista, não direção)",
                )
                ensemble = st.toggle(
                    "Combinar modelos (ensemble)",
                    help="linha = mediana do base + variantes (forecast combination)",
                )
                conformal_on = st.toggle(
                    "Banda calibrada (conformal)",
                    help="ajusta a faixa pelo erro recente do modelo (cobertura ~80% real)",
                )

            st.form_submit_button("Aplicar", width="stretch")
    return Cfg(
        asset,
        modo,
        context,
        horizon,
        n_hist,
        delta,
        log,
        suave,
        suave_win,
        zs_extra,
        ensemble,
        conformal_on,
        painel,
    )


def compute_stats(fc, base: float) -> Stats:
    """Direção, magnitude e grau de certeza a partir da banda 10–90%."""
    lo, mid, hi = (fc[c].iloc[-1] for c in ("low", "mid", "high"))
    mov = mid / base - 1
    if lo > base or hi < base:  # banda inteira de um lado do preço atual
        certeza, cor = "ALTA", "rgba(76,175,80,0.20)"
    elif mid > base or mid < base:  # mediana aponta direção, banda cruza o preço
        certeza, cor = "MÉDIA", "rgba(255,193,7,0.20)"
    else:  # mediana sobre o preço atual (sem direção)
        certeza, cor = "BAIXA", "rgba(158,158,158,0.18)"
    direcao = "↑ ALTA" if mov >= 0 else "↓ BAIXA"
    return Stats(base, lo, mid, hi, (hi - lo) / mid, mov, direcao, certeza, cor)


# --------------------------------------------------------------------------- #
# Renderização
# --------------------------------------------------------------------------- #
def carrega_close(cfg: Cfg):
    """Devolve (close, fc, back) a partir do CSV (cacheado)."""
    passo = data.step_from_interval(cfg.delta)
    close = serie_proc(cfg.asset, cfg.delta, cfg.suave, cfg.suave_win)
    st.caption(
        f"{cfg.asset} · {len(close):,} velas · Δ {cfg.delta} · contexto cobre "
        f"{cfg.context * passo} · {close.index[0]:%d/%m %H:%M} → "
        f"{close.index[-1]:%d/%m %H:%M}"
    )
    fc, back = prever(
        cfg.asset,
        cfg.modo,
        cfg.delta,
        cfg.context,
        cfg.horizon,
        cfg.log,
        cfg.suave,
        cfg.suave_win,
    )
    return close, fc, back


def draw_chart(cfg: Cfg, close, fc, back: int, futuro: bool, s: Stats):
    """Real + banda (cor da certeza) + previsão + variantes + break-even."""
    hist = close.iloc[-cfg.n_hist :] if futuro else close.iloc[-(cfg.n_hist + cfg.horizon) :]
    fig = go.Figure()
    # O modelo prevê no delta requisitado, mas o histórico é mostrado em 5m (fino),
    # cobrindo a mesma janela de tempo. Em 5m nativo, usa a própria série.
    if cfg.delta != "5m":
        ini = hist.index[0]
        cru = serie(cfg.asset, "5m")
        cru = cru[cru.index >= ini].iloc[-MAX_5M:]
        real_line = serie_proc(cfg.asset, "5m", cfg.suave, cfg.suave_win)
        real_line = real_line[real_line.index >= ini].iloc[-MAX_5M:]
        nome_real = "Real (5m)"
    else:
        cru = serie(cfg.asset, cfg.delta).reindex(hist.index)
        real_line = hist
        nome_real = "Real"
    if cfg.suave != "nenhuma":  # série original (crua) ao fundo, só p/ visualização
        fig.add_trace(
            go.Scatter(
                x=cru.index,
                y=cru.values,
                name="Original (cru)",
                line=dict(color="rgba(247,147,26,0.30)", width=1),
            )
        )
    # a série suavizada é tratada como "o real" (previsão/holdout/banda comparam com ela)
    fig.add_trace(
        go.Scatter(
            x=real_line.index, y=real_line.values, name=nome_real,
            line=dict(color="#f7931a", width=1.5),
        )
    )

    split = len(close) - back  # ponto de junção (último real)
    ax, ay = close.index[split - 1], close.iloc[split - 1]
    fx = [ax] + list(fc.index)
    f_hi, f_lo = ([ay] + list(fc[c]) for c in ("high", "low"))
    fig.add_trace(
        go.Scatter(
            x=fx + fx[::-1],
            y=f_hi + f_lo[::-1],
            fill="toself",
            fillcolor=s.cor,
            line=dict(width=0),
            name=f"Faixa 10–90% · certeza {s.certeza}",
            hoverinfo="skip",
        )
    )

    if futuro:
        kx = [ax] + list(fc.index[:back])
        ky = [ay] + list(fc["mid"].iloc[:back])
        fig.add_trace(
            go.Scatter(
                x=kx,
                y=ky,
                name="Previsto (parte conhecida)",
                line=dict(color="#4caf50", width=2, dash="dot"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=list(fc.index[back - 1 :]),
                y=list(fc["mid"].iloc[back - 1 :]),
                name="Previsão (futuro)",
                line=dict(color="#2196f3", width=2.5, dash="dash"),
            )
        )
        fig.add_vline(
            x=close.index[-1],
            line=dict(color="#9e9e9e", width=1, dash="dot"),
            annotation_text="agora",
            annotation_position="top",
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=fx,
                y=[ay] + list(fc["mid"]),
                name="Previsão (mediana)",
                line=dict(color="#2196f3", width=2.5, dash="dash"),
            )
        )

    mids = [fc["mid"]]  # base + variantes, p/ o ensemble (mediana)
    for i, nome in enumerate(cfg.zs_extra):  # outros modelos (uma linha cada)
        if nome == "arima":  # ARIMA prevê VOLATILIDADE → cone, não linha de direção
            cone = prever_arima_vol(
                cfg.asset, cfg.delta, cfg.context, cfg.horizon, back, cfg.suave, cfg.suave_win
            )
            cx = [ax] + list(cone.index)
            chi, clo = [ay] + list(cone["high"]), [ay] + list(cone["low"])
            fig.add_trace(
                go.Scatter(
                    x=cx + cx[::-1],
                    y=chi + clo[::-1],
                    fill="toself",
                    fillcolor="rgba(186,104,200,0.12)",
                    line=dict(width=0),
                    name="ARIMA · cone de volatilidade (10–90%)",
                    hoverinfo="skip",
                )
            )
            continue  # vol não dá direção: não entra no ensemble nem vira linha
        if nome == "tecnico":  # análise técnica usa OHLC (candles/ATR), não só close
            mid = prever_tecnico(
                cfg.asset, cfg.delta, cfg.context, cfg.horizon, back, cfg.suave, cfg.suave_win
            )
        else:
            mid = prever_variante(
                cfg.asset, nome, cfg.modo, cfg.delta, cfg.context, cfg.horizon, back,
                cfg.suave, cfg.suave_win,
            )
        mids.append(mid)
        fig.add_trace(
            go.Scatter(
                x=[ax] + list(mid.index),
                y=[ay] + list(mid.values),
                name=nome,
                line=dict(color=PALETA[i % len(PALETA)], width=2, dash="dot"),
            )
        )

    if cfg.ensemble and len(mids) > 1:  # combinação de previsões (mediana dos modelos)
        combo = pd.concat(mids, axis=1).median(axis=1)
        fig.add_trace(
            go.Scatter(
                x=[ax] + list(combo.index),
                y=[ay] + list(combo.values),
                name=f"Ensemble (mediana de {len(mids)})",
                line=dict(color="#ffffff", width=3),
            )
        )

    fig.update_layout(
        height=480,
        margin=dict(t=30, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.02, x=0),
        yaxis_title="Preço (USD)",
        uirevision="btc",
    )
    st.plotly_chart(fig, width="stretch", key="chart")


def draw_metrics(cfg: Cfg, close, fc, back: int, futuro: bool, s: Stats):
    """Métricas de preço/erro + veredito (direção · magnitude · certeza)."""
    c1, c2, c3 = st.columns(3)
    if futuro:
        conhec = fc.iloc[:back]
        mape_k = ((conhec["mid"] - conhec["real"]).abs() / conhec["real"]).mean()
        c1.metric("Último preço (agora)", f"${close.iloc[-1]:,.0f}")
        c2.metric(
            f"Previsto em +{cfg.horizon - back} velas",
            f"${fc['mid'].iloc[-1]:,.0f}",
            f"{s.mov:+.2%}",
        )
        c3.metric(
            f"MAPE na parte conhecida ({back} velas)",
            f"{mape_k:.2%}",
            help="erro do modelo no 1/3 inicial (verde), sobre velas reais",
        )
    else:
        mape = ((fc["mid"] - fc["real"]).abs() / fc["real"]).mean()
        c1.metric("Real (fim)", f"${fc['real'].iloc[-1]:,.0f}")
        c2.metric(
            "Previsto (fim)",
            f"${fc['mid'].iloc[-1]:,.0f}",
            f"{fc['mid'].iloc[-1] / fc['real'].iloc[-1] - 1:+.2%} vs real",
        )
        c3.metric("MAPE na janela", f"{mape:.2%}")

    pior = (s.lo / s.base - 1) if s.mov >= 0 else (s.hi / s.base - 1)
    veredito = f"{s.direcao} · {s.mov:+.2%} · certeza {s.certeza}"
    if s.certeza == "ALTA":
        st.success(f"{veredito} — banda 10–90% inteira de um lado do preço atual")
    elif s.certeza == "MÉDIA":
        st.warning(f"{veredito} — a mediana aponta direção, mas a banda cruza o preço atual")
    else:
        st.info(f"{veredito} — banda muito larga; sem direção definida")

    d1, d2, d3 = st.columns(3)
    d1.metric(
        "Movimento previsto",
        f"{s.mov:+.2%}",
        help=f"mediana, da base (${s.base:,.0f}) ao fim da previsão",
    )
    d2.metric(
        "Incerteza (banda 10–90%)",
        f"{s.larg:.2%}",
        help="largura relativa da banda; menor = mais certo",
    )
    d3.metric(
        "Movimento no pior caso",
        f"{pior:+.2%}",
        delta_color="off",
        help="extremo da banda no lado da aposta (10% se alta, 90% se baixa)",
    )


def draw_ta_chart(cfg: Cfg, df, velas):
    """Candlestick + EMAs/Bollinger + marcadores de padrões, RSI e MACD."""
    close = df["close"]
    bb = patterns.bollinger(close)
    m = patterns.macd(close)
    r = patterns.rsi(close)
    ef, es = patterns.ema(close, 9), patterns.ema(close, 21)

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.6, 0.2, 0.2],
        vertical_spacing=0.03,
        subplot_titles=("Preço · candles + médias + Bollinger", "RSI (14)", "MACD"),
    )
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=close,
            name="OHLC",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=ef, name="EMA 9", line=dict(color="#42a5f5", width=1)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=es, name="EMA 21", line=dict(color="#ab47bc", width=1)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index, y=bb["alta"], name="Bollinger", line=dict(color="#90a4ae", width=0.7)
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=bb["baixa"],
            name="Bollinger",
            line=dict(color="#90a4ae", width=0.7),
            fill="tonexty",
            fillcolor="rgba(144,164,174,0.08)",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    for vies, cor, simbolo, lado in (
        ("alta", "#26a69a", "triangle-up", "low"),
        ("baixa", "#ef5350", "triangle-down", "high"),
    ):
        marc = velas[velas["vies"] == vies]
        if len(marc):
            y = df[lado].reindex(marc.index) * (0.999 if lado == "low" else 1.001)
            fig.add_trace(
                go.Scatter(
                    x=marc.index,
                    y=y,
                    mode="markers",
                    name=f"Padrão {vies}",
                    marker=dict(symbol=simbolo, size=11, color=cor),
                    text=marc["nome"],
                    hovertemplate="%{text}<extra></extra>",
                ),
                row=1,
                col=1,
            )

    fig.add_trace(
        go.Scatter(x=df.index, y=r, name="RSI", line=dict(color="#ffa726", width=1)), row=2, col=1
    )
    fig.add_hline(y=70, line=dict(color="#ef5350", width=0.7, dash="dot"), row=2, col=1)
    fig.add_hline(y=30, line=dict(color="#26a69a", width=0.7, dash="dot"), row=2, col=1)

    fig.add_trace(
        go.Bar(
            x=df.index,
            y=m["hist"],
            name="Histograma",
            marker_color=["#26a69a" if v >= 0 else "#ef5350" for v in m["hist"]],
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=m["macd"], name="MACD", line=dict(color="#42a5f5", width=1)),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=m["sinal"], name="Sinal", line=dict(color="#ab47bc", width=1)),
        row=3,
        col=1,
    )
    fig.update_layout(
        height=620,
        margin=dict(t=30, b=10),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.04, x=0),
        uirevision="ta",
    )
    st.plotly_chart(fig, width="stretch", key="ta_chart")


@st.cache_data(show_spinner=False)
def diagnostico(asset: str, delta: str, k: int):
    """VR + ACF da série inteira do delta (cacheado: estatística é cara)."""
    s = serie(asset, delta)
    return classic.variance_ratio(s, k=k), classic.acf(s), classic.acf_conf(s)


def draw_acf(a, conf: float):
    """Correlograma dos retornos com a banda de ruído branco (±1.96/√n)."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(a.index), y=list(a.values), marker_color="#42a5f5", name="ACF"))
    for y in (conf, -conf):
        fig.add_hline(y=y, line=dict(color="#ef5350", width=0.7, dash="dot"))
    fig.update_layout(
        height=220,
        margin=dict(t=10, b=10),
        xaxis_title="atraso (velas)",
        yaxis_title="autocorr. dos retornos",
        showlegend=False,
        uirevision="acf",
    )
    st.plotly_chart(fig, width="stretch", key="acf_chart")


def render_diagnostico(cfg: Cfg):
    """C — diagnóstico de previsibilidade: tendência x reversão x passeio aleatório."""
    st.markdown("**Diagnóstico de previsibilidade** (Lo–MacKinlay + ACF)")
    vr, a, conf = diagnostico(cfg.asset, cfg.delta, k=8)
    c1, c2, c3 = st.columns(3)
    c1.metric("Razão de variâncias (k=8)", f"{vr.vr:.3f}", help="VR>1 tendência · VR<1 reversão")
    c2.metric("Significância (p)", f"{vr.p:.3f}", "significativo" if vr.p < 0.05 else "não signif.")
    c3.metric("Regime", vr.leitura, delta_color="off")
    if vr.leitura == "reversão à média":
        st.caption(
            "Curto prazo reverte: padrões de **reversão** (martelo/engolfo no suporte, "
            "RSI<30, preço fora da Bollinger) tendem a valer mais que seguir tendência."
        )
    elif vr.leitura == "tendência (momentum)":
        st.caption(
            "Há momentum: padrões de **continuação** (cruz. de EMA, MACD, rompimento) "
            "tendem a valer mais que apostar em reversão."
        )
    else:
        st.caption(
            "Indistinguível de passeio aleatório neste delta — os padrões têm pouca "
            "vantagem estatística; trate os sinais com ceticismo."
        )
    draw_acf(a, conf)


@st.cache_data(show_spinner="Avaliando estratégias...")
def estrategias(asset: str, delta: str, n: int, fee: float):
    return classic.backtest_estrategias(ohlcv(asset, delta).iloc[-n:], fee=fee)


def draw_equity(ests):
    """Curvas de capital líquidas das estratégias (base 1.0)."""
    fig = go.Figure()
    cores = {"Técnica (padrões)": "#42a5f5", "Comprar e segurar": "#f7931a"}
    for e in ests:
        eq = e.equity
        fig.add_trace(
            go.Scatter(
                x=eq.index,
                y=eq.values,
                name=e.nome,
                line=dict(color=cores.get(e.nome, "#9e9e9e"), width=1.5),
            )
        )
    fig.add_hline(y=1.0, line=dict(color="#9e9e9e", width=0.7, dash="dot"))
    fig.update_layout(
        height=300,
        margin=dict(t=10, b=10),
        yaxis_title="capital (base 1.0)",
        legend=dict(orientation="h", y=1.06, x=0),
        uirevision="equity",
    )
    st.plotly_chart(fig, width="stretch", key="equity_chart")


def render_estrategias(cfg: Cfg):
    """E — backtest das estratégias (PnL/Sharpe após taxa) usando os padrões."""
    st.markdown("**Estratégia técnica vs. baselines** (PnL/Sharpe após taxa)")
    n = min(len(ohlcv(cfg.asset, cfg.delta)), 20000)
    ests = estrategias(cfg.asset, cfg.delta, n, FEE_PADRAO)
    tabela = pd.DataFrame(
        [
            {
                "Estratégia": e.nome,
                "Retorno líquido": f"{e.retorno:+.1%}",
                "Retorno bruto": f"{e.retorno_bruto:+.1%}",
                "Sharpe (líq.)": f"{e.sharpe:+.2f}",
                "Max DD": f"{e.max_dd:.1%}",
                "Acerto direc.": f"{e.acerto:.1%}",
                "Trades": f"{e.trades:,}",
            }
            for e in ests
        ]
    )
    st.dataframe(tabela, hide_index=True, width="stretch")
    draw_equity(ests)
    st.caption(
        f"Janela: últimas {n:,} velas Δ{cfg.delta} · taxa {FEE_PADRAO:.2%}/operação. "
        "**Bruto** mede o edge do sinal; **líquido** desconta a taxa em cada giro — "
        "no curto prazo o giro alto costuma comer o edge."
    )


def render_ta(cfg: Cfg):
    """Seção de análise técnica: gráfico, sinais e placar de viés (day-trade)."""
    st.subheader("Análise técnica (day-trade)")
    df = ohlcv(cfg.asset, cfg.delta).iloc[-cfg.n_hist :]
    velas = patterns.detect_candles(df)
    sinais = patterns.read_signals(df)
    v = patterns.verdict(sinais)
    sr = patterns.support_resistance(df)

    draw_ta_chart(cfg, df, velas)

    cor = {"ALTA": "#26a69a", "BAIXA": "#ef5350", "NEUTRO": "#9e9e9e"}[v["vies"]]
    st.markdown(
        f"#### Viés técnico: <span style='color:{cor}'>{v['vies']}</span>"
        f"<span style='font-size:0.6em;color:#888'> &nbsp; {v['alta']} de alta · "
        f"{v['baixa']} de baixa</span>",
        unsafe_allow_html=True,
    )
    setas = {"alta": "alta", "baixa": "baixa", "neutro": "neutro"}
    tabela = pd.DataFrame(
        [{"Indicador": s.nome, "Leitura": s.leitura, "Viés": setas[s.vies]} for s in sinais]
    )
    g1, g2 = st.columns([3, 2])
    g1.dataframe(tabela, hide_index=True, width="stretch")
    g2.metric("Resistência próxima", f"${sr['resistencia']:,.0f}")
    g2.metric("Preço atual", f"${sr['preco']:,.0f}")
    g2.metric("Suporte próximo", f"${sr['suporte']:,.0f}")

    st.divider()
    render_diagnostico(cfg)
    st.divider()
    render_estrategias(cfg)

    ult = velas.iloc[-8:][::-1] if len(velas) else velas
    if len(ult):
        st.caption("Últimos padrões de candle detectados (mais recente primeiro):")
        st.dataframe(
            ult.assign(quando=ult.index.strftime("%d/%m %H:%M"))[["quando", "nome", "vies"]],
            hide_index=True,
            width="stretch",
        )


@st.cache_data(show_spinner="Rodando o funil de decisão (todos os modelos)...")
def decisao_cached(asset, delta, horizon, context, fee, suave, suave_win):
    """Roda o pipeline com Chronos ativo + os 4 foundation models (cacheado)."""
    close = serie_proc(asset, delta, suave, suave_win)
    freq = data.freq_from_interval(delta)
    fcs = {"chronos": get_pipeline(asset)}
    for nome in foundation.FOUND_REPOS:
        fcs[nome] = get_foundation(nome, context, horizon, freq)
    half = conformal(asset, delta, context, horizon, suave, suave_win)
    return pipeline.decide(
        close,
        ohlcv(asset, delta),
        fcs,
        horizon=horizon,
        context=context,
        fee=fee or 0.001,
        conformal_half=half,
        close_raw=serie(asset, delta),
    )


@st.cache_data(show_spinner="Validando o funil (walk-forward)...")
def validacao_cached(asset, delta, context, horizon, fee, suave, suave_win):
    close = serie_proc(asset, delta, suave, suave_win)
    return pipeline.backtest_pipeline(
        get_pipeline(asset),
        close,
        ohlcv(asset, delta),
        context=context,
        horizon=horizon,
        n_windows=2000,  # janela maior (a 5m, 800 velas = só ~3 dias)
        fee=fee or 0.001,
    )


@st.cache_data(show_spinner="Rodando o backtest (walk-forward)...")
def lab_backtest(asset, delta, horizon, min_hold, n_windows, n_periods, fee):
    """Funil vs segurar em N períodos históricos consecutivos (robustez)."""
    close_full, df_full = serie(asset, delta), ohlcv(asset, delta)
    pipe = get_pipeline(asset)
    res = []
    for i in range(n_periods):
        back = i * n_windows
        n = len(close_full) - back
        if n < n_windows + 600:
            break
        c, d = close_full.iloc[:n], df_full.iloc[:n]
        r = pipeline.backtest_pipeline(
            pipe,
            c,
            d,
            context=512,
            horizon=horizon,
            n_windows=n_windows,
            fee=fee or 0.001,
            min_hold=min_hold,
        )
        g, bh = r["estrategias"]
        res.append(
            {
                "período (fim)": f"{c.index[-1]:%d/%m/%y}",
                "funil": g.retorno,
                "segurar": bh.retorno,
                "maxDD funil": g.max_dd,
                "exposto": r["exposto"],
                "trades": g.trades,
                "eq_funil": g.equity,
                "eq_seg": bh.equity,
            }
        )
    return res


DELTAS = ["5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d"]


def render_lab(cfg: Cfg):
    """Laboratório: testa o funil variando timeframe/horizonte/holding ao vivo."""
    st.subheader("Laboratório de backtest (funil vs segurar)")
    st.caption(
        f"Ativo/par: **{cfg.asset}**. Ajuste e clique em Rodar — cada período é uma "
        "janela histórica consecutiva (robustez). Pesado: roda o modelo em N janelas."
    )
    with st.form("lab"):
        a, b, c = st.columns(3)
        delta = a.selectbox("Timeframe", DELTAS, index=DELTAS.index(cfg.delta))
        horizon = b.slider("Horizonte (velas)", 8, 64, min(cfg.horizon, 64), 4)
        min_hold = c.slider("Holding mín. (velas)", 0, 144, max(2, horizon // 5), 1)
        d, e, f = st.columns(3)
        n_windows = d.slider("Janelas/período", 600, 6000, 2400, 200)
        n_periods = e.slider("Períodos históricos", 1, 4, 3)
        f.metric("Taxa/operação", f"{FEE_PADRAO:.2%}")
        rodar = st.form_submit_button("▶Rodar backtest", width="stretch")
    if rodar:
        st.session_state["lab"] = (delta, horizon, min_hold, n_windows, n_periods)
    p = st.session_state.get("lab")
    if not p:
        st.info("Ajuste os parâmetros e clique em **Rodar backtest**.")
        return
    res = lab_backtest(cfg.asset, *p, FEE_PADRAO)
    if not res:
        st.warning("Dados insuficientes p/ esses parâmetros.")
        return

    # barras funil vs segurar por período
    fig = go.Figure()
    fig.add_bar(
        x=[r["período (fim)"] for r in res],
        y=[r["funil"] for r in res],
        name="Funil (gated)",
        marker_color="#42a5f5",
    )
    fig.add_bar(
        x=[r["período (fim)"] for r in res],
        y=[r["segurar"] for r in res],
        name="Segurar (buy&hold)",
        marker_color="#f7931a",
    )
    fig.add_hline(y=0, line=dict(color="#9e9e9e", width=0.7))
    fig.update_layout(
        height=300,
        margin=dict(t=30, b=10),
        barmode="group",
        yaxis_title="retorno líquido",
        yaxis_tickformat=".0%",
        legend=dict(orientation="h", y=1.1, x=0),
        title=f"{cfg.asset} · Δ{p[0]} · h={p[1]} · holding≥{p[2]} velas",
    )
    st.plotly_chart(fig, width="stretch", key="lab_bars")

    tab = pd.DataFrame(
        [
            {
                "período (fim)": r["período (fim)"],
                "funil": f"{r['funil']:+.1%}",
                "segurar": f"{r['segurar']:+.1%}",
                "maxDD funil": f"{r['maxDD funil']:.1%}",
                "exposto": f"{r['exposto']:.0%}",
                "trades": r["trades"],
            }
            for r in res
        ]
    )
    st.dataframe(tab, hide_index=True, width="stretch")

    # curva de capital do período mais recente
    r0 = res[0]
    eqf, eqs = r0["eq_funil"], r0["eq_seg"]
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=eqf.index, y=eqf.values, name="Funil", line=dict(color="#42a5f5")))
    fig2.add_trace(
        go.Scatter(x=eqs.index, y=eqs.values, name="Segurar", line=dict(color="#f7931a"))
    )
    fig2.add_hline(y=1.0, line=dict(color="#9e9e9e", width=0.7, dash="dot"))
    fig2.update_layout(
        height=280,
        margin=dict(t=30, b=10),
        title="Capital no período mais recente (base 1.0)",
        legend=dict(orientation="h", y=1.12, x=0),
    )
    st.plotly_chart(fig2, width="stretch", key="lab_eq")

    venceu = sum(r["funil"] > r["segurar"] for r in res)
    st.caption(
        f"Funil venceu segurar em **{venceu}/{len(res)}** períodos · "
        "no curto prazo (5m/15m) costuma perder; 1h com horizonte alto é onde teve edge."
    )


def render_decisao(cfg: Cfg):
    """Decisão: veredito único + as 4 portas + dispersão dos modelos."""
    st.subheader("Decisão (funil: todos os modelos + otimizações)")
    d = decisao_cached(
        cfg.asset, cfg.delta, cfg.horizon, cfg.context, FEE_PADRAO, cfg.suave, cfg.suave_win
    )
    cores = {"COMPRAR": "#26a69a", "VENDER": "#ef5350", "FICAR FORA": "#9e9e9e"}
    if "/" in cfg.asset:  # par relativo: traduz a ação p/ rotação
        alt, base = cfg.asset.split("/")
        rotulo = {
            "COMPRAR": f"SOBREPONDERAR {alt} (trocar {base} → {alt})",
            "VENDER": f"PREFERIR {base} (trocar {alt} → {base})",
            "FICAR FORA": "SEM PREFERÊNCIA (manter)",
        }[d.acao]
    else:
        rotulo = d.acao
    st.markdown(
        f"<h2 style='color:{cores[d.acao]};margin:0'>{rotulo}"
        f"<span style='font-size:0.5em;color:#888'> · {d.regime}</span></h2>",
        unsafe_allow_html=True,
    )
    if "/" in cfg.asset:
        st.caption(
            "Pairs trade: a previsão é sobre a **razão** — mercado-neutro (não depende "
            "do BTC subir/cair, só de quem rende mais). Reversão à média no diagnóstico "
            "= setup clássico de pairs (comprar a razão baixa, vender a alta)."
        )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Movimento esperado", f"{d.move_esp:+.2%}", help="mediana do ensemble")
    c2.metric("Tamanho (por vol.)", f"{d.tamanho:.0%}", help="∝ folga sobre a taxa / incerteza")
    c3.metric("Confiança", f"{d.confianca:.0%}", f"{d.concordancia:.0%} dos modelos")
    c4.metric("Banda (incerteza)", f"{d.banda:.2%}", help="meia-largura conformal relativa")

    st.markdown("**Portas do funil** (todas precisam passar):")
    portas = pd.DataFrame(
        [
            {"Porta": p.nome, "Status": "passou" if p.passou else "barrou", "Detalhe": p.detalhe}
            for p in d.portas
        ]
    )
    st.dataframe(portas, hide_index=True, width="stretch")

    if d.acao != "FICAR FORA":
        plano = pd.DataFrame(
            [
                {"": "Entrada", "preço": f"${d.preco:,.0f}", "vs agora": "—"},
                {
                    "": "Alvo",
                    "preço": f"${d.alvo:,.0f}",
                    "vs agora": f"{d.alvo / d.preco - 1:+.2%}",
                },
                {
                    "": "Stop",
                    "preço": f"${d.stop:,.0f}",
                    "vs agora": f"{d.stop / d.preco - 1:+.2%}",
                },
            ]
        )
        st.dataframe(plano, hide_index=True, width="stretch")

    disp = pd.DataFrame(
        {"modelo": list(d.forecasts), "preço previsto": [round(v) for v in d.forecasts.values()]}
    )
    disp["vs agora"] = [f"{v / d.preco - 1:+.2%}" for v in d.forecasts.values()]
    st.caption("Previsão de cada modelo (H passos à frente):")
    st.dataframe(disp, hide_index=True, width="stretch")

    with st.expander("Validação walk-forward (o funil bate comprar-e-segurar líquido?)"):
        r = validacao_cached(
            cfg.asset, cfg.delta, cfg.context, cfg.horizon, FEE_PADRAO, cfg.suave, cfg.suave_win
        )
        tab = pd.DataFrame(
            [
                {
                    "Estratégia": e.nome,
                    "Retorno líquido": f"{e.retorno:+.2%}",
                    "Max DD": f"{e.max_dd:.1%}",
                    "Sortino": f"{e.sortino:+.2f}",
                    "Trades": e.trades,
                }
                for e in r["estrategias"]
            ]
        )
        st.dataframe(tab, hide_index=True, width="stretch")
        st.caption(
            f"Janela: {r['n']:,} velas Δ{cfg.delta} · funil exposto {r['exposto']:.0%} do "
            f"tempo · holding mín. ~{max(2, cfg.horizon // 5)} velas (corta giro/taxa). "
            "O valor do funil é **preservar capital + cortar turnover**; o `min_hold` "
            "específico é in-sample a esta janela, mas reduzir giro ajuda de forma robusta."
        )


@st.cache_data(show_spinner="Analisando os ativos em conjunto...")
def conjunto_cached(ativos, delta, base, moeda):
    closes = multiasset.load_closes(ativos, delta)
    if closes.empty:
        return None
    frame = closes if moeda == "USD" else multiasset.relative_to(closes, "BTC")
    if frame.empty or frame.shape[1] < 2:
        return None
    b = base if base in frame.columns else frame.columns[0]  # em BTC, base=alt válido
    return {
        "rebased": multiasset.rebased(frame),
        "corr": multiasset.correlation(frame),
        "rcorr": multiasset.rolling_corr(frame, b, window=200),
        "leadlag": multiasset.lead_lag(frame, b, max_lag=6),
        "base": b,
        "moeda": moeda,
    }


def render_conjunto(cfg: Cfg):
    """Cross-asset: desempenho relativo, correlação, correlação móvel, lead-lag."""
    st.subheader("Análise conjunta (cross-asset)")
    ativos = multiasset.disponiveis()
    if len(ativos) < 2:
        st.info("Baixe mais ativos (ETH/BNB/SOL/Sonic) para a análise conjunta.")
        return
    moeda = st.radio(
        "Denominação",
        ["USD", "BTC"],
        horizontal=True,
        help="BTC = preço em BTC (ETH/BTC...): tira o beta do mercado e mostra força relativa",
    )
    r = conjunto_cached(ativos, cfg.delta, cfg.asset, moeda)
    if r is None:
        return
    reb = r["rebased"]
    em_btc = moeda == "BTC"
    st.caption(
        f"Janela comum: {reb.index[0]:%d/%m/%y} → {reb.index[-1]:%d/%m/%y} · "
        f"Δ{cfg.delta} · {len(reb):,} velas (limitada pelo ativo mais novo)."
        + (" · **em BTC**: subir = ganhando do BTC; o BTC some (vira a régua)." if em_btc else "")
    )

    # desempenho relativo (rebase 100)
    fig = go.Figure()
    for i, a in enumerate(reb.columns):
        cor = "#f7931a" if a == "BTC" else PALETA[i % len(PALETA)]
        largura = 2.5 if a == cfg.asset else 1.3
        fig.add_trace(
            go.Scatter(x=reb.index, y=reb[a], name=a, line=dict(color=cor, width=largura))
        )
    fig.add_hline(y=100, line=dict(color="#9e9e9e", width=0.7, dash="dot"))
    titulo = "Força relativa vs BTC (base 100)" if em_btc else "Desempenho relativo (base 100)"
    fig.update_layout(
        height=340,
        margin=dict(t=30, b=10),
        title=titulo,
        yaxis_title="índice",
        legend=dict(orientation="h", y=1.08, x=0),
        uirevision="conj",
    )
    st.plotly_chart(fig, width="stretch", key="conj_perf")

    col_ret = "retorno vs BTC" if em_btc else "retorno no período"
    desemp = pd.DataFrame(
        {
            "ativo": list(reb.columns),
            col_ret: [f"{reb[a].iloc[-1] - 100:+.0f}%" for a in reb.columns],
        }
    )
    st.dataframe(desemp, hide_index=True, width="stretch")

    # correlação (heatmap) + correlação móvel vs a referência
    g1, g2 = st.columns(2)
    corr = r["corr"]
    titulo_corr = "Correlação dos retornos" + (" (em BTC: sem o beta do mercado)" if em_btc else "")
    hm = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=list(corr.columns),
            y=list(corr.index),
            colorscale="RdBu",
            zmid=0,
            zmin=-1,
            zmax=1,
            text=corr.round(2).values,
            texttemplate="%{text}",
        )
    )
    hm.update_layout(height=300, margin=dict(t=30, b=10), title=titulo_corr)
    g1.plotly_chart(hm, width="stretch", key="conj_corr")

    rc = r["rcorr"]
    fig2 = go.Figure()
    for i, a in enumerate(rc.columns):
        fig2.add_trace(
            go.Scatter(
                x=rc.index, y=rc[a], name=a, line=dict(color=PALETA[i % len(PALETA)], width=1)
            )
        )
    base = r["base"]
    fig2.update_layout(
        height=300,
        margin=dict(t=30, b=10),
        title=f"Correlação móvel vs {base} (janela 200)",
        yaxis_title="correlação",
        legend=dict(orientation="h", y=1.12, x=0),
        uirevision="conj",
    )
    g2.plotly_chart(fig2, width="stretch", key="conj_rcorr")

    # lead-lag: quem antecipa quem (pico da correlação cruzada)
    ll = r["leadlag"]
    linhas = []
    for a in ll.index:
        k = int(ll.loc[a].idxmax())
        quem = f"{base} lidera" if k > 0 else (f"{a} lidera" if k < 0 else "sincronizados")
        linhas.append({"par": f"{base} × {a}", "defasagem (velas)": k, "leitura": quem})
    st.caption("Lead–lag (quem antecipa quem, pelo pico da correlação cruzada):")
    st.dataframe(pd.DataFrame(linhas), hide_index=True, width="stretch")


def render_previsao(cfg: Cfg):
    """Painel de previsão: gráfico + banda + variantes + métricas/veredito."""
    close, fc, back = carrega_close(cfg)
    if cfg.conformal:
        fc = aplica_conformal(
            fc, conformal(cfg.asset, cfg.delta, cfg.context, cfg.horizon, cfg.suave, cfg.suave_win)
        )
        st.caption("Banda calibrada por conformal prediction (cobertura empírica ~80%).")
    futuro = cfg.modo == "Prever futuro"
    base = close.iloc[-1] if futuro else close.iloc[-(cfg.horizon + 1)]
    s = compute_stats(fc, base)
    draw_chart(cfg, close, fc, back, futuro, s)
    draw_metrics(cfg, close, fc, back, futuro, s)


EXPLICACOES = {
    "Previsão": """
**O que este painel mostra:** a previsão de preço do ativo nas próximas velas.

**Gráfico**
- **Real** (linha laranja): o preço observado. Com delta > 5m o histórico é
  mostrado em 5m (granularidade fina), mas a previsão é feita no delta escolhido —
  por isso a previsão tem passos mais largos que a linha do real.
- **Previsão (mediana)** (linha azul tracejada): o cenário central do modelo.
- **Faixa 10–90%**: banda de incerteza — em 8 de cada 10 vezes o preço deve cair
  dentro dela. A **cor** indica a certeza: verde (ALTA, a banda inteira está de um
  lado do preço atual), amarelo (MÉDIA, a mediana aponta mas a banda cruza o
  preço), cinza (BAIXA, banda muito larga).
- **Outras linhas**: foundation models e a análise técnica (linha de direção) e,
  se ligado, o **ensemble** (mediana de todos).
- **Cone de volatilidade (ARIMA)**: faixa roxa = volatilidade PREVISTA pelo ARIMA
  (que prevê vol, não direção). Largura ∝ vol esperada; alarga/estreita conforme
  o ARIMA projeta mercado mais/menos agitado.

**Métricas**
- **Movimento previsto**: variação % da mediana, do agora ao fim da previsão.
- **Incerteza (banda 10–90%)**: largura relativa da banda; menor = mais confiança.
- **Movimento no pior caso**: extremo adverso da banda (10% se alta, 90% se baixa).
- **Certeza ALTA/MÉDIA/BAIXA**: resume se a banda fica de um lado do preço atual.

**Modo**: "holdout" compara a previsão com o real já conhecido (mede o erro);
"prever futuro" projeta à frente, com 1/3 caindo sobre dados conhecidos.
""",
    "Técnica": """
**O que este painel mostra:** análise técnica clássica (indicadores e padrões).

**Gráfico de preço**
- **Candles**: cada vela = abertura/máxima/mínima/fechamento do período.
- **EMA 9 / EMA 21**: médias móveis rápida e lenta; a rápida acima da lenta = alta.
- **Bollinger**: faixa de ±2 desvios; preço fora dela = movimento esticado.
- **Marcadores**: padrões de candle detectados (triângulo p/ cima = reversão de
  alta; p/ baixo = de baixa).

**Sub-gráficos**
- **RSI (14)**: força relativa, 0–100. Acima de 70 = sobrecomprado; abaixo de 30 =
  sobrevendido.
- **MACD**: diferença entre médias; histograma positivo = momentum de alta.

**Viés técnico**: placar que conta quantos indicadores apontam alta vs baixa.

**Suporte/Resistência**: preços de referência abaixo/acima do atual (pivôs recentes).

**Diagnóstico de previsibilidade** (variance ratio): diz se o ativo tende a
**reverter à média**, **seguir tendência** ou ser **passeio aleatório** (sem sinal).
O correlograma (ACF) mostra a autocorrelação dos retornos; barras dentro das
linhas pontilhadas = indistinguível de ruído.

**Estratégia vs baselines**: backtest de uma estratégia montada com os indicadores
contra comprar-e-segurar. "Bruto" mede o sinal; "líquido" desconta a taxa em cada
operação. **Max DD** = maior queda acumulada; **Sortino** = retorno por unidade de
risco de baixa.
""",
    "Decisão": """
**O que este painel mostra:** um veredito único (COMPRAR / VENDER / FICAR FORA)
combinando todos os modelos e filtros.

**O funil (4 portas, todas precisam passar)**
1. **Regime**: só opera se houver previsibilidade (não for passeio aleatório).
2. **Concordância dos modelos**: os modelos têm que apontar o mesmo lado.
3. **Confluência técnica**: os indicadores confirmam a direção.
4. **Cobre a taxa**: o movimento esperado supera o custo de operar.

**Métricas**
- **Movimento esperado**: mediana do conjunto de modelos.
- **Tamanho (por volatilidade)**: quanto da banca arriscar — menor quando a
  volatilidade ou a incerteza é alta.
- **Confiança**: combina concordância dos modelos e confirmação técnica.
- **Banda (incerteza)**: a maior entre o erro recente calibrado e a discordância
  entre modelos.

**Em pares relativos (ex.: ETH/BTC)**: COMPRAR = trocar o denominador pelo ativo
(apostar que ele rende mais); é mercado-neutro (não depende do mercado subir).

**Validação walk-forward**: testa o funil no passado, período a período, contra
comprar-e-segurar. O valor do sistema costuma ser **preservar capital** (ficar de
fora quando não há sinal), não acertar a direção.
""",
    "Conjunto": """
**O que este painel mostra:** os ativos comparados entre si.

- **Desempenho relativo (base 100)**: todos começam em 100; a linha acima de 100
  subiu, abaixo caiu. Compara quem rendeu mais no mesmo período.
- **Correlação dos retornos**: de −1 a +1. Perto de +1 = andam juntos; perto de 0 =
  independentes. Útil p/ diversificar (combinar ativos pouco correlacionados).
- **Correlação móvel**: como a correlação com a referência muda ao longo do tempo.
- **Lead–lag**: quem antecipa quem (pelo pico da correlação cruzada). Defasagem
  positiva = a referência costuma se mover antes.

**Denominação USD vs BTC**: em **BTC**, cada alt vira a razão alt/BTC — tira o
"efeito mercado" (tudo seguindo o BTC) e mostra a **força relativa**: subir =
está ganhando do BTC. As correlações caem porque some o fator comum.
""",
    "Backtest": """
**O que este painel mostra:** um laboratório para testar o funil de decisão no
histórico, variando os parâmetros.

**Controles**
- **Timeframe / Horizonte**: a vela e quantas velas à frente prever.
- **Holding mínimo**: por quantas velas segurar a posição (reduz o giro e a taxa).
- **Janelas/período** e **Períodos históricos**: tamanho e quantidade de janelas de
  teste consecutivas (mais períodos = mais robusto).

**Resultados**
- **Barras**: retorno líquido do funil vs comprar-e-segurar, por período.
- **Tabela**: retorno, **Max DD** (maior queda), **exposto** (fração do tempo
  posicionado) e **trades**.
- **Curva de capital**: evolução de R$1 no período mais recente.

Regra geral observada: no curto prazo (5m/15m) a taxa e a fraqueza direcional
costumam fazer o funil perder; em 1h com horizonte alto é onde apareceu vantagem.
""",
}


def render_panel(cfg: Cfg):
    """Corpo do fragment: renderiza só o painel escolhido (cálculo sob demanda)."""
    {
        "Previsão": render_previsao,
        "Técnica": render_ta,
        "Decisão": render_decisao,
        "Conjunto": render_conjunto,
        "Backtest": render_lab,
    }[cfg.painel](cfg)
    st.divider()
    with st.expander("Como ler este painel — termos e gráficos"):
        st.markdown(EXPLICACOES[cfg.painel])


def main():
    st.set_page_config(page_title="Cripto · previsão & decisão", layout="wide")
    st.markdown(
        "<style>.stDeployButton, .stAppDeployButton{display:none}</style>",
        unsafe_allow_html=True,
    )
    cfg = build_sidebar()
    st.title(f"{cfg.asset} — previsão multi-modelo")
    render_panel(cfg)


if __name__ == "__main__":
    main()
