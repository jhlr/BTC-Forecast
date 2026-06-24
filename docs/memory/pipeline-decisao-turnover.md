---
name: pipeline-decisao-turnover
description: "No projeto btc, o valor do pipeline vem de controle de turnover + risco, não de prever direção; min_hold é a alavanca"
metadata:
  node_type: memory
  type: project
  originSessionId: 5e49a620-4008-4391-a5a4-6bdfaefc4ef1
---

Achado central do projeto [[bitcoin-chronos-workflow]] (medido, não opinião):
prever a **direção** do BTC ≈ passeio aleatório e o Chronos não bate o baseline
direcional. MAS o **funil de decisão** (`v2/pipeline.py`, `decide()` +
`backtest_pipeline()`) agrega valor quando se controla o **turnover**.

A alavanca é o **`min_hold`** (segurar a posição ≥ ~horizonte/5 velas): o edge de
reversão é real no bruto, mas a taxa o comia via giro alto. Sweep + validação em
4 janelas históricas (1h/h64): o throttled vence o sem-throttle nas 4 e bate o
buy&hold em 3 de 4, sempre com drawdown pequeno (~−3 a −10% vs −27% do b&h).

O sistema = portas (regime via variance ratio → concordância dos modelos →
confluência técnica ponderada pelo regime → break-even) + sizing por
**volatility targeting** e por incerteza (banda = max(conformal ACI,
discordância dos modelos via Vincentization)) + `min_hold`.

**Why:** o usuário quer um sistema acionável honesto; a verdade é que o ganho
está em **exposição seletiva + gestão de risco**, não em adivinhar o lado.

**How to apply:** ao mexer no pipeline, NÃO vender "previsão de direção";
preservar o controle de turnover e o sizing por risco. O valor exato do
`min_hold` é in-sample — "menos giro = melhor" é que é robusto. Ver
[[venv311-foundation-models]] (ambiente/modelos).
