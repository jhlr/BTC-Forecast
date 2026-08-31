---
name: streamlit-pivot-simplificacao
description: "No app btc (v2/app.py): janela sempre no máximo, suavização alimenta todos os modelos, tempo-real e análise-custo removidos, só um Bolt"
metadata:
  node_type: memory
  type: project
---

Decisões de simplificação do app Streamlit ([[modelos-classicos-overlay]],
[[bitcoin-chronos-workflow]]), tomadas em 2026-06-27:

- **Janela sempre no máximo**: removidos os sliders de contexto/horizonte do form.
  `context, horizon = CTX_MAX, HOR_MAX` (2048/64) fixos. Cada modelo capa
  internamente (foundation 512, ARIMA 128, TTM 512). `models.forecast` fatia
  `[split-context:split]` — com context>dados o slice clampa em 0 sozinho (sem
  crash); só `conformal` pode quebrar com série curta + context enorme (edge raro).
- **Suavização alimenta os modelos E é tratada como o "real"**: ao escolher denoise,
  TODOS os modelos usam a série SUAVIZADA. `prever`/`prever_variante` e o conformal
  usam `serie_proc`; `prever_tecnico` usa `ohlcv_proc` (aplica `denoise` por coluna
  O/H/L/C). No gráfico a suavizada VIRA o real: a linha laranja "Real" é a
  suavizada, e holdout/MAPE/base/conformal comparam contra ela. A série crua volta
  ao fundo só como referência VISUAL (linha fina translúcida "Original (cru)"), sem
  entrar em nenhum cálculo dos modelos.
- **Tempo-real REMOVIDO**: sem toggle live, sem `fetch_recent`/`append_live`, sem
  `st.fragment(run_every=...)` (agora `render_panel(cfg)` direto). Campos `live`/
  `every` saíram do `Cfg`. Usuário pode readicionar depois.
- **Análise-custo REMOVIDA**: sem slider de taxa %, sem zona-morta/break-even no
  gráfico, sem métricas de retorno líquido. `compute_stats(fc, base)` perdeu o
  param custo (certeza = banda de um lado do preço atual). Backtests/estratégias/
  funil usam `FEE_PADRAO = 0.001` (constante). Campo `custo` saiu do `Cfg`.
- **Gráfico em 5m, previsão no delta**: com delta > 5m, `draw_chart` mostra o
  histórico na série 5m (fina), cobrindo a mesma janela de tempo, mas a previsão
  segue calculada no delta (passos mais largos). Teto `MAX_5M=6000` velas 5m ao
  fundo (responsividade). Em 5m nativo, comportamento inalterado.
- **Só UM Bolt**: `OUTROS_MODELOS = list(FOUND_REPOS) + CLASSICOS` (sem as variantes
  bolt-tiny/mini/base). O único Bolt é o base/ativo (bolt-small). Rótulo da linha
  de overlay = `nome` direto.

Imports removidos de app.py: `datetime`, `dataclasses.replace` (só serviam ao live).
