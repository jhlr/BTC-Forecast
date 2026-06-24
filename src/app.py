"""
Visualização do Bitcoin + previsão Chronos (Streamlit + Plotly).

Rode com a operação `run` do pacote ->  `python -m src run`
(ou direto: `python src/app.py` — o st_init relança no Streamlit).
"""

from __future__ import annotations

import os
import sys
from datetime import datetime

import plotly.graph_objects as go
import streamlit as st

PORT = 8500

# streamlit executa este arquivo como script solto: garante que o pacote `src`
# seja importável adicionando a raiz do projeto ao sys.path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv: list[str] | None = None):
    # fora de um runtime do Streamlit (ex.: chamado por `python -m src run`),
    # relança este arquivo via CLI do Streamlit e encerra. A 2ª passada (já
    # dentro do runtime) cai no render abaixo. Assim a passada de bootstrap não
    # paga o load do torch/chronos.

    if not st.runtime.exists():
        import streamlit.web.cli as stcli
        sys.argv = [
            "streamlit", "run", os.path.abspath(__file__),
            "--server.runOnSave", "true",
            "--server.headless", "true",
            "--server.port", str(PORT),
            *(argv or []),
        ]
        sys.exit(stcli.main())

    from src import core as bitcoin

    st.set_page_config(page_title="Bitcoin · Chronos", page_icon="₿", layout="wide")
    st.markdown("<style>.stDeployButton, .stAppDeployButton{display:none}</style>",
                unsafe_allow_html=True)
    st.title("₿ Bitcoin — previsão com Chronos (zero-shot)")

    # --- carregamentos pesados ficam em cache ----------------------------- #
    @st.cache_resource(show_spinner="Carregando modelo Chronos...")
    def get_pipeline():
        return bitcoin.load_pipeline()

    @st.cache_data(show_spinner="Lendo CSV...")
    def get_series(path: str):
        return bitcoin.load_series(path)

    pipe = get_pipeline()

    # --- barra lateral ---------------------------------------------------- #
    # base única: 5m. Granularidades maiores saem por reamostragem (delta).
    csv = "data/btc_5m_raw.csv"
    with st.sidebar:
        st.header("Configuração")
        modo = st.radio("Modo do gráfico",
                        ["Comparar com real (holdout)", "Prever futuro"])
        context = st.slider("Contexto (velas de histórico)", 64, 2048, 256, 32,
                            help="janela que o modelo olha; máx. 2048 (limite do Chronos)")
        horizon = st.slider("Horizonte (velas à frente)", 1, 48, 12, 1)
        n_hist = st.slider("Velas exibidas no gráfico", 100, 2000, 500, 50)
        delta = st.selectbox("Intervalo entre velas (delta)",
                             ["5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d"],
                             help="base 5m reamostrada; maior = janela cobre mais tempo")
        custo = st.slider("Taxa de conversão por operação (%)", 0.0, 2.0, 1.0, 0.1,
                          help="custo (fee) aplicado ao operar a previsão") / 100
        st.divider()
        live = st.toggle("🔴 Tempo real (Binance)")
        every = st.slider("Atualizar a cada (s)", 5, 60, 15, 5, disabled=not live)
        st.divider()
        n_windows = st.slider("Janelas do backtest", 100, 2000, 500, 100)
        rodar_bt = st.button("Rodar backtest", width="stretch")

    # --- painel de previsão (atualiza sozinho em tempo real) -------------- #
    @st.fragment(run_every=every if live else None)
    def painel():
        interval = delta                       # delta escolhido no form (base 5m)
        passo = bitcoin.step_from_interval(interval)

        def carrega_csv():
            s = get_series(csv)                 # base 5m
            # reamostra p/ o delta -> mesmas velas, espaçamento maior (só se ≠ 5m)
            return s if interval == "5m" else bitcoin.resample_series(s, interval)

        if live:
            need = max(n_hist + horizon, context + horizon) + 5
            try:
                # ao vivo a Binance já entrega no intervalo pedido (sem reamostrar)
                close = bitcoin.fetch_recent(interval, limit=need)
                salvos = bitcoin.append_live(close, f"data/btc_{interval}_live.csv")
                st.caption(f"🔴 AO VIVO ({interval}) · {len(close):,} candles · "
                           f"atualizado {datetime.now():%H:%M:%S} · "
                           f"+{salvos} salvos em data/btc_{interval}_live.csv")
            except Exception as e:  # falha de rede -> cai pro CSV
                close = carrega_csv()
                st.warning(f"Falha ao buscar ao vivo ({e}); usando o CSV.")
        else:
            close = carrega_csv()
            st.caption(f"{len(close):,} velas · Δ {interval} · contexto cobre "
                       f"{context * passo} · {close.index[0]:%d/%m %H:%M} → "
                       f"{close.index[-1]:%d/%m %H:%M}")

        # previsão futura: 1/3 do horizonte começa SOBRE dados conhecidos
        # (tratados como desconhecidos) -> autovalida e retrata a segurança.
        futuro = modo == "Prever futuro"
        if futuro:
            back = max(1, round(horizon / 3))   # nº de velas conhecidas no início
            fc = bitcoin.forecast(pipe, close, context=context, horizon=horizon,
                                  back=back, passo=passo)
            hist = close.iloc[-n_hist:]
        else:
            back = horizon                      # holdout: tudo sobre dados conhecidos
            fc = bitcoin.forecast_holdout(pipe, close, context=context, horizon=horizon)
            hist = close.iloc[-(n_hist + horizon):]

        # --- direção, magnitude e grau de certeza (da banda 10–90%) ------- #
        base = close.iloc[-1] if futuro else close.iloc[-(horizon + 1)]
        lo, mid_fim, hi = (fc[col].iloc[-1] for col in ("low", "mid", "high"))
        up_be, dn_be = base * (1 + custo), base * (1 - custo)  # limites do break-even
        larg = (hi - lo) / mid_fim          # incerteza: largura relativa da banda
        mov = mid_fim / base - 1            # movimento previsto (mediana)
        direcao = "↑ ALTA" if mov >= 0 else "↓ BAIXA"
        # certeza = quanto da banda fica do lado certo do break-even
        if lo > up_be or hi < dn_be:        # banda INTEIRA além da taxa -> aposta clara
            certeza, cor = "ALTA", "rgba(76,175,80,0.20)"      # verde
        elif mid_fim > up_be or mid_fim < dn_be:  # mediana cobre a taxa, banda cruza a zona
            certeza, cor = "MÉDIA", "rgba(255,193,7,0.20)"     # âmbar
        else:                               # mediana dentro da zona morta
            certeza, cor = "BAIXA", "rgba(158,158,158,0.18)"   # cinza

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Real",
                                 line=dict(color="#f7931a", width=1.5)))

        # ponto de junção = último real ANTES da previsão; liga tudo à laranja.
        split = len(close) - back
        ax, ay = close.index[split - 1], close.iloc[split - 1]

        # banda 10–90% ancorada no ponto de junção (emana como um ponto)
        fx = [ax] + list(fc.index)
        f_hi, f_lo = ([ay] + list(fc[c]) for c in ("high", "low"))
        fig.add_trace(go.Scatter(x=fx + fx[::-1], y=f_hi + f_lo[::-1],
                                 fill="toself", fillcolor=cor, line=dict(width=0),
                                 name=f"Faixa 10–90% · certeza {certeza}", hoverinfo="skip"))

        if futuro:
            # linha única e contínua: 1/3 conhecido (verde, comparável ao real)
            # emendando em 2/3 futuro (azul). Vline marca o "agora".
            kx = [ax] + list(fc.index[:back])
            ky = [ay] + list(fc["mid"].iloc[:back])
            fig.add_trace(go.Scatter(x=kx, y=ky, name="Previsto (parte conhecida)",
                                     line=dict(color="#4caf50", width=2, dash="dot")))
            fig.add_trace(go.Scatter(x=list(fc.index[back - 1:]),
                                     y=list(fc["mid"].iloc[back - 1:]),
                                     name="Previsão (futuro)",
                                     line=dict(color="#2196f3", width=2.5, dash="dash")))
            fig.add_vline(x=close.index[-1], line=dict(color="#9e9e9e", width=1, dash="dot"),
                          annotation_text="agora", annotation_position="top")
        else:
            fig.add_trace(go.Scatter(x=fx, y=[ay] + list(fc["mid"]), name="Previsão (mediana)",
                                     line=dict(color="#2196f3", width=2.5, dash="dash")))

        # faixa de break-even: "zona morta" em ±custo a partir do preço-base
        # (dentro dela o movimento não cobre a taxa; fora, vale operar).
        if custo > 0:
            fig.add_hrect(y0=base * (1 - custo), y1=base * (1 + custo),
                          fillcolor="rgba(244,67,54,0.10)", line_width=0, layer="below",
                          annotation_text=f"não cobre a taxa (±{custo:.1%})",
                          annotation_position="top left",
                          annotation_font=dict(size=11, color="#c62828"))
        fig.update_layout(height=480, margin=dict(t=30, b=10), hovermode="x unified",
                          legend=dict(orientation="h", y=1.02, x=0),
                          yaxis_title="Preço (USD)",
                          uirevision="btc")  # preserva zoom/pan entre atualizações
        st.plotly_chart(fig, width="stretch", key="chart")

        c1, c2, c3 = st.columns(3)
        if futuro:
            conhec = fc.iloc[:back]              # parte sobre dados conhecidos (1/3)
            mape_k = ((conhec["mid"] - conhec["real"]).abs() / conhec["real"]).mean()
            c1.metric("Último preço (agora)", f"${close.iloc[-1]:,.0f}")
            c2.metric(f"Previsto em +{horizon - back} velas", f"${fc['mid'].iloc[-1]:,.0f}",
                      f"{mov:+.2%}")
            c3.metric(f"MAPE na parte conhecida ({back} velas)", f"{mape_k:.2%}",
                      help="erro do modelo no 1/3 inicial (verde), sobre velas reais")
        else:
            mape = ((fc["mid"] - fc["real"]).abs() / fc["real"]).mean()
            c1.metric("Real (fim)", f"${fc['real'].iloc[-1]:,.0f}")
            c2.metric("Previsto (fim)", f"${fc['mid'].iloc[-1]:,.0f}",
                      f"{fc['mid'].iloc[-1] / fc['real'].iloc[-1] - 1:+.2%} vs real")
            c3.metric("MAPE na janela", f"{mape:.2%}")

        # --- veredito: direção + magnitude + grau de certeza -------------- #
        liquido = abs(mov) - custo                       # retorno líq. pela mediana
        # pior caso da banda no lado da aposta (lo se comprado; hi se vendido)
        liq_pior = ((lo / base - 1) if mov >= 0 else -(hi / base - 1)) - custo

        veredito = f"{direcao} · {mov:+.2%} · certeza {certeza}"
        if certeza == "ALTA":
            st.success(f"✅ {veredito} — banda 10–90% inteira além da taxa de {custo:.1%}")
        elif certeza == "MÉDIA":
            st.warning(f"⚠️ {veredito} — a mediana cobre a taxa, mas a banda cruza a zona morta")
        else:
            st.info(f"⏸️ {veredito} — o movimento previsto não cobre a taxa de {custo:.1%}")

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Movimento previsto", f"{mov:+.2%}",
                  help=f"mediana, da base (${base:,.0f}) ao fim da previsão")
        d2.metric("Incerteza (banda 10–90%)", f"{larg:.2%}",
                  help="largura relativa da banda; menor = mais certo")
        d3.metric("Retorno líquido (mediana)", f"{liquido:+.2%}",
                  "cobre a taxa" if liquido > 0 else "não cobre",
                  delta_color="normal" if liquido > 0 else "inverse")
        d4.metric("Retorno líquido (pior caso)", f"{liq_pior:+.2%}",
                  delta_color="off",
                  help="extremo da banda no lado da aposta (10% se alta, 90% se baixa) − taxa")

    painel()

    # --- backtest sob demanda (usa o CSV, não o tempo real) --------------- #
    st.divider()
    st.subheader("Backtest direcional (out-of-sample)")
    if rodar_bt:
        close = get_series(csv)             # base 5m, reamostrada p/ o delta
        if delta != "5m":
            close = bitcoin.resample_series(close, delta)
        barra = st.progress(0.0, f"Rodando backtest (Δ {delta})...")
        m = bitcoin.backtest(pipe, close, context=context, horizon=horizon,
                             n_windows=n_windows, progress=lambda p: barra.progress(p))
        barra.empty()

        c = st.columns(4)
        c[0].metric("Acurácia direcional", f"{m['acuracia']:.2%}",
                    f"{m['acuracia'] - m['baseline']:+.2%} vs baseline")
        c[1].metric("Baseline (maj.)", f"{m['baseline']:.2%}")
        c[2].metric("MAPE Chronos", f"{m['mape']:.2%}",
                    f"{m['mape'] - m['mape_naive']:+.2%} vs naive", delta_color="inverse")
        c[3].metric("MAPE naive", f"{m['mape_naive']:.2%}")
        st.caption(f"{m['n']:,} janelas avaliadas · direção real subiu em "
                   f"{m['subiu']:.1%} dos casos")
    else:
        st.info("Ajuste os parâmetros na barra lateral e clique em **Rodar backtest**.")

if __name__ == "__main__": main(sys.argv[1:])