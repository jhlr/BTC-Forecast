---
name: modelos-classicos-overlay
description: "No projeto btc, ARIMA e o analisador técnico (day-trade) viram modelos de overlay via predict_quantiles em v2/foundation.py; app deixou de ser 'só Chronos'"
metadata:
  node_type: memory
  type: project
---

Em [[bitcoin-chronos-workflow]] o overlay/ensemble não é mais só Chronos +
foundation: foram adicionados 2 modelos **clássicos** em `v2/foundation.py`,
listados em `foundation.CLASSICOS = ["arima", "tecnico"]`. Eles entram pela MESMA
interface `predict_quantiles(context, prediction_length, quantile_levels)` →
`(tensor (1,H,Q), None)` via `_as_out`, então funcionam direto em
`models.forecast`/overlay/ensemble. Wiring no app: `OUTROS_MODELOS` soma
`foundation.CLASSICOS`; `pipeline_de` cai em `foundation.load` (já despacha
"arima"/"tecnico"); rótulo da linha = `nome` (não "Bolt {nome}"). NÃO entram no
funil `decisao_cached`/`pipeline.decide` (esse itera só `FOUND_REPOS`), porque
reajustam por janela e o funil faz backtest em lote.

- **ARIMA** (`foundation.arima_vol_forecast`, statsmodels): REPOSTO p/ prever
  **VOLATILIDADE**, não direção. Histórico da decisão: ARIMA em preço dava reta —
  preço BTC ≈ passeio aleatório, o forecast honesto recursivo é ~plano (testado: nem
  suavização cria direção); e o walk-forward que realimenta o REAL (gráfico do
  professor em `time_series.ipynb`) "não prevê nada" (lag-1, cópia do passado).
  Usuário pediu repropor p/ volatilidade — vol clusteriza e reverte à média, aí o
  ARIMA prevê de verdade. Implementação: modela a vol realizada (desv-pad móvel dos
  log-retornos, `ARIMA_VOL_WIN=14`), `_best_arima_order(d_opts=(0,1))` por AIC
  (d=0 com 'c'/'n', d=1 com 'n'/'t'), `get_forecast(H)` recursivo (curva que reverte
  à média, NÃO reta). Devolve um **cone de preço**: mid=último preço, low/high =
  preço·exp(∓z·√cumsum(vol²)). No app o overlay desenha o cone (banda roxa), NÃO
  uma linha, e NÃO entra no ensemble (vol≠direção). ~2s/chamada, cacheado
  (`prever_arima_vol`). Janela própria `ARIMA_CTX=128`. `statsmodels` no requirements. Tem caminho próprio no app (`prever_arima`), NÃO
  passa por `foundation.load` nem `predict_quantiles`. `statsmodels` no requirements.
  [[feedback-sem-treino-do-zero]]: seleção+ajuste clássico ≠ treino do zero.
  Não viola [[feedback-sem-treino-do-zero]]: "ajuste" clássico na janela ≠ treinar
  rede do zero. (Usuário disse "vou treinar arima" — ARIMA não tem pré-treino
  separado; o fit por janela já é todo o "treino".)
- **tecnico**: usa o analisador de padrões day-trade COMO modelo, com **OHLC**
  completo (`classic.tech_score` + `classic.tech_forecast` em `v2/classic.py`).
  Placar em [-1,1] = RSI + MACD + cruz-EMA + Bollinger + viés de candle
  (`candle_bias`, precisa de OHLC). Projeção: mid = preço·exp(placar·σ·**√t**),
  banda 10–90% via ATR (σ·√t·z90). A deriva é CONCAVA (√t, não linear t): o sinal
  técnico decai com o horizonte, então a mediana curva/achata DENTRO da banda.
  Deriva linear (versão antiga) virava rampa reta que escapava do cone — bug
  visual "tecnico estranho". NÃO passa por `foundation.load` (interface é
  close-only) — é roteado à parte no app: `prever_tecnico` chama `tech_forecast`
  sobre `ohlcv(asset, delta)`, e o loop de overlay tem `if nome == "tecnico"`.
  `tech_forecast` devolve o MESMO shape de `models.forecast` (low/mid/high/real).

**Gotcha de cache (importante):** `prever`/`prever_variante`/`prever_tecnico` são
`@st.cache_data`. Mudar a LÓGICA em `classic.py`/`foundation.py` (módulos
importados) NÃO invalida o cache se os args forem os mesmos — o app serve a linha
ANTIGA. Ao mexer nesses modelos, limpar o cache ("C" no app / menu → Clear cache)
ou reiniciar, senão parece que a mudança "não pegou".

**Pivot de texto:** o app agora é multi-modelo; removidas as menções a "Chronos"
nos textos visíveis do Streamlit (título → "previsão multi-modelo", spinner →
"Carregando modelo principal...", labels/help/markdown). Chronos-Bolt segue como
modelo base/ativo, só não é mais o enquadramento da UI.
