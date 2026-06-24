---
name: feedback-resultados-no-streamlit
description: "No projeto btc, preferir expor análises/comparações de modelos no app Streamlit em vez de rodar testes por CLI"
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 5e49a620-4008-4391-a5a4-6bdfaefc4ef1
---

No projeto [[bitcoin-chronos-workflow]], o usuário prefere que as análises e
comparações de modelos (ex.: Chronos × classificador × TiDE/NBEATSx/TFT,
ensemble, leave-one-out, importância de features) fiquem **visualizáveis no app
Streamlit**, não rodadas como testes avulsos por CLI/background.

**Why:** ele quer interagir e ver os resultados na interface, não ler saída de
terminal.

**How to apply:** ao construir um experimento/comparação, integre numa seção do
`src/app.py` (com botão para disparar e cache para o que é pesado) em vez de
criar/rodar um script CLI. A op `signal` (em `src/signal.py`) tem as funções
reutilizáveis (`make_features`, `run_neural`, `load_ohlcv`, `resample_ohlcv`) —
importe delas no app. Reds neurais são pesadas: gate atrás de checkbox + cache.
