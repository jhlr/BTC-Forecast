"""
App Streamlit + Plotly: visualização do BTC e previsão com Chronos.

Rode com `python -m v2 run` (a CLI lança via `streamlit run`, porta 8500).
Organizado em funções pequenas; o `main` só orquestra.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from datetime import datetime

import plotly.graph_objects as go
import streamlit as st

# streamlit roda este arquivo pelo caminho: adiciona a raiz do projeto ao path
# para `import v2` funcionar, então importa os módulos do pacote.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from v2 import data, models  # noqa: E402

CSV = "data/btc_5m_raw.csv"  # base única; deltas saem por reamostragem
PALETA = ["#ab47bc", "#26c6da", "#ec407a", "#66bb6a", "#ffa726"]


# --------------------------------------------------------------------------- #
# Recursos cacheados (modelo + dados + previsão). Mudar widget barato não
# recalcula o Chronos; repetir combinação é instantâneo. Ao vivo NÃO usa cache.
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Carregando modelo Chronos...")
def get_pipeline():
    return models.load_pipeline()


@st.cache_resource(show_spinner="Carregando modelo zero-shot...")
def get_pipeline_id(model_id: str):
    return models.load_pipeline(model_id)


@st.cache_data(show_spinner="Lendo CSV...")
def get_series(path: str):
    return data.load_series(path)


@st.cache_data(show_spinner=False)
def serie(delta: str):
    s = get_series(CSV)
    return s if delta == "5m" else data.resample_series(s, delta)


def faz_forecast(close, modo, context, horizon, passo):
    """Previsão do modelo ativo + nº de velas conhecidas (back)."""
    if modo == "Prever futuro":
        back = max(1, round(horizon / 3))  # 1/3 cai sobre dados conhecidos
        fc = models.forecast(
            get_pipeline(), close, context=context, horizon=horizon, back=back, passo=passo
        )
    else:
        back = horizon
        fc = models.forecast_holdout(get_pipeline(), close, context=context, horizon=horizon)
    return fc, back


@st.cache_data(show_spinner="Prevendo...")
def prever(modo, delta, context, horizon):
    return faz_forecast(serie(delta), modo, context, horizon, data.step_from_interval(delta))


@st.cache_data(show_spinner=False)
def prever_variante(nome, modo, delta, context, horizon, back):
    passo = data.step_from_interval(delta)
    return models.forecast(
        get_pipeline_id(models.MODELOS_ZS[nome]),
        serie(delta),
        context=context,
        horizon=horizon,
        back=back,
        passo=passo,
    )["mid"]


# --------------------------------------------------------------------------- #
# Config (widgets) e estatísticas derivadas
# --------------------------------------------------------------------------- #
@dataclass
class Cfg:
    modo: str
    context: int
    horizon: int
    n_hist: int
    delta: str
    zs_extra: list
    custo: float
    live: bool
    every: int
    n_windows: int
    rodar_bt: bool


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


def build_sidebar() -> Cfg:
    """Form na sidebar: aplica tudo de uma vez (1 rerun). Backtest é ação à parte."""
    with st.sidebar:
        st.header("Configuração")
        with st.form("config"):
            modo = st.radio("Modo do gráfico", ["Comparar com real (holdout)", "Prever futuro"])
            context = st.slider(
                "Contexto (velas de histórico)",
                64,
                2048,
                256,
                32,
                help="janela que o modelo olha; máx. 2048 (limite do Chronos)",
            )
            horizon = st.slider("Horizonte (velas à frente)", 1, 48, 12, 1)
            n_hist = st.slider("Velas exibidas no gráfico", 100, 2000, 500, 50)
            delta = st.selectbox(
                "Intervalo entre velas (delta)",
                ["5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d"],
                help="base 5m reamostrada; maior = janela cobre mais tempo",
            )
            zs_extra = st.multiselect(
                "Sobrepor outros Chronos zero-shot",
                [m for m in models.MODELOS_ZS if m != "bolt-small"],
                max_selections=2,
                help="máx. 2 — cada uma carrega um modelo na memória",
            )
            custo = (
                st.slider(
                    "Taxa de conversão por operação (%)",
                    0.0,
                    2.0,
                    1.0,
                    0.1,
                    help="custo (fee) aplicado ao operar a previsão",
                )
                / 100
            )
            live = st.toggle("🔴 Tempo real (Binance)")
            every = st.slider("Atualizar a cada (s)", 5, 60, 15, 5)
            st.form_submit_button("Aplicar", width="stretch")
        st.divider()
        n_windows = st.slider("Janelas do backtest", 100, 2000, 500, 100)
        rodar_bt = st.button("Rodar backtest", width="stretch")
    return Cfg(
        modo, context, horizon, n_hist, delta, zs_extra, custo, live, every, n_windows, rodar_bt
    )


def compute_stats(fc, base: float, custo: float) -> Stats:
    """Direção, magnitude e grau de certeza a partir da banda 10–90%."""
    lo, mid, hi = (fc[c].iloc[-1] for c in ("low", "mid", "high"))
    up_be, dn_be = base * (1 + custo), base * (1 - custo)
    mov = mid / base - 1
    if lo > up_be or hi < dn_be:  # banda inteira além da taxa
        certeza, cor = "ALTA", "rgba(76,175,80,0.20)"
    elif mid > up_be or mid < dn_be:  # mediana cobre, banda cruza a zona
        certeza, cor = "MÉDIA", "rgba(255,193,7,0.20)"
    else:  # mediana dentro da zona morta
        certeza, cor = "BAIXA", "rgba(158,158,158,0.18)"
    direcao = "↑ ALTA" if mov >= 0 else "↓ BAIXA"
    return Stats(base, lo, mid, hi, (hi - lo) / mid, mov, direcao, certeza, cor)


# --------------------------------------------------------------------------- #
# Renderização
# --------------------------------------------------------------------------- #
def carrega_close(cfg: Cfg):
    """Devolve (close, fc, back). Ao vivo busca dado fresco; CSV usa cache."""
    passo = data.step_from_interval(cfg.delta)
    if cfg.live:
        need = max(cfg.n_hist + cfg.horizon, cfg.context + cfg.horizon) + 5
        try:
            close = data.fetch_recent(cfg.delta, limit=need)
            salvos = data.append_live(close, f"data/btc_{cfg.delta}_live.csv")
            st.caption(
                f"🔴 AO VIVO ({cfg.delta}) · {len(close):,} candles · "
                f"atualizado {datetime.now():%H:%M:%S} · "
                f"+{salvos} salvos em data/btc_{cfg.delta}_live.csv"
            )
        except Exception as e:
            close = serie(cfg.delta)
            st.warning(f"Falha ao buscar ao vivo ({e}); usando o CSV.")
        fc, back = faz_forecast(close, cfg.modo, cfg.context, cfg.horizon, passo)
    else:
        close = serie(cfg.delta)
        st.caption(
            f"{len(close):,} velas · Δ {cfg.delta} · contexto cobre "
            f"{cfg.context * passo} · {close.index[0]:%d/%m %H:%M} → "
            f"{close.index[-1]:%d/%m %H:%M}"
        )
        fc, back = prever(cfg.modo, cfg.delta, cfg.context, cfg.horizon)
    return close, fc, back


def draw_chart(cfg: Cfg, close, fc, back: int, futuro: bool, s: Stats):
    """Real + banda (cor da certeza) + previsão + variantes + break-even."""
    hist = close.iloc[-cfg.n_hist :] if futuro else close.iloc[-(cfg.n_hist + cfg.horizon) :]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=hist.index, y=hist.values, name="Real", line=dict(color="#f7931a", width=1.5))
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

    for i, nome in enumerate(cfg.zs_extra):  # variantes zero-shot (uma linha cada)
        if cfg.live:
            mid = models.forecast(
                get_pipeline_id(models.MODELOS_ZS[nome]),
                close,
                context=cfg.context,
                horizon=cfg.horizon,
                back=back,
                passo=data.step_from_interval(cfg.delta),
            )["mid"]
        else:
            mid = prever_variante(nome, cfg.modo, cfg.delta, cfg.context, cfg.horizon, back)
        fig.add_trace(
            go.Scatter(
                x=[ax] + list(mid.index),
                y=[ay] + list(mid.values),
                name=f"Chronos {nome}",
                line=dict(color=PALETA[i % len(PALETA)], width=2, dash="dot"),
            )
        )

    if cfg.custo > 0:  # zona morta do break-even
        fig.add_hrect(
            y0=s.base * (1 - cfg.custo),
            y1=s.base * (1 + cfg.custo),
            fillcolor="rgba(244,67,54,0.10)",
            line_width=0,
            layer="below",
            annotation_text=f"não cobre a taxa (±{cfg.custo:.1%})",
            annotation_position="top left",
            annotation_font=dict(size=11, color="#c62828"),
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

    liquido = abs(s.mov) - cfg.custo
    liq_pior = ((s.lo / s.base - 1) if s.mov >= 0 else -(s.hi / s.base - 1)) - cfg.custo
    veredito = f"{s.direcao} · {s.mov:+.2%} · certeza {s.certeza}"
    if s.certeza == "ALTA":
        st.success(f"✅ {veredito} — banda 10–90% inteira além da taxa de {cfg.custo:.1%}")
    elif s.certeza == "MÉDIA":
        st.warning(f"⚠️ {veredito} — a mediana cobre a taxa, mas a banda cruza a zona morta")
    else:
        st.info(f"⏸️ {veredito} — o movimento previsto não cobre a taxa de {cfg.custo:.1%}")

    d1, d2, d3, d4 = st.columns(4)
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
        "Retorno líquido (mediana)",
        f"{liquido:+.2%}",
        "cobre a taxa" if liquido > 0 else "não cobre",
        delta_color="normal" if liquido > 0 else "inverse",
    )
    d4.metric(
        "Retorno líquido (pior caso)",
        f"{liq_pior:+.2%}",
        delta_color="off",
        help="extremo da banda no lado da aposta (10% se alta, 90% se baixa) − taxa",
    )


def render_panel(cfg: Cfg):
    """Corpo do fragment: carrega dados, prevê e desenha gráfico + métricas."""
    close, fc, back = carrega_close(cfg)
    futuro = cfg.modo == "Prever futuro"
    base = close.iloc[-1] if futuro else close.iloc[-(cfg.horizon + 1)]
    s = compute_stats(fc, base, cfg.custo)
    draw_chart(cfg, close, fc, back, futuro, s)
    draw_metrics(cfg, close, fc, back, futuro, s)


def render_backtest(cfg: Cfg):
    """Backtest direcional sob demanda (respeita o delta)."""
    st.divider()
    st.subheader("Backtest direcional (out-of-sample)")
    if not cfg.rodar_bt:
        st.info("Ajuste os parâmetros na barra lateral e clique em **Rodar backtest**.")
        return
    close = serie(cfg.delta)
    barra = st.progress(0.0, f"Rodando backtest (Δ {cfg.delta})...")
    m = models.backtest(
        get_pipeline(),
        close,
        context=cfg.context,
        horizon=cfg.horizon,
        n_windows=cfg.n_windows,
        progress=lambda p: barra.progress(p),
    )
    barra.empty()
    c = st.columns(4)
    c[0].metric(
        "Acurácia direcional",
        f"{m['acuracia']:.2%}",
        f"{m['acuracia'] - m['baseline']:+.2%} vs baseline",
    )
    c[1].metric("Baseline (maj.)", f"{m['baseline']:.2%}")
    c[2].metric(
        "MAPE Chronos",
        f"{m['mape']:.2%}",
        f"{m['mape'] - m['mape_naive']:+.2%} vs naive",
        delta_color="inverse",
    )
    c[3].metric("MAPE naive", f"{m['mape_naive']:.2%}")
    st.caption(f"{m['n']:,} janelas avaliadas · direção real subiu em {m['subiu']:.1%} dos casos")


def main():
    st.set_page_config(page_title="Bitcoin · Chronos", page_icon="₿", layout="wide")
    st.markdown(
        "<style>.stDeployButton, .stAppDeployButton{display:none}</style>",
        unsafe_allow_html=True,
    )
    st.title("₿ Bitcoin — previsão com Chronos (zero-shot)")

    cfg = build_sidebar()
    # fragment com run_every dinâmico: no tempo real só o painel re-roda no timer
    st.fragment(run_every=cfg.every if cfg.live else None)(render_panel)(cfg)
    render_backtest(cfg)


if __name__ == "__main__":
    main()
