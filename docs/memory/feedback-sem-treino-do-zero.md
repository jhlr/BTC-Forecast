---
name: feedback-sem-treino-do-zero
description: "No projeto btc, NUNCA treinar modelo do zero; no máximo finetuning de um zero-shot"
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 5e49a620-4008-4391-a5a4-6bdfaefc4ef1
---

Ordem permanente no projeto [[bitcoin-chronos-workflow]]: **não treinar nenhum
modelo do zero**. No máximo, **finetuning de um modelo zero-shot/foundation**
(ex.: Chronos via op `tune`).

**Why:** o usuário quer reaproveitar o conhecimento pré-treinado dos foundation
models; treinar do zero (TiDE/NBEATSx/TFT, classificadores supervisionados como
HistGradientBoosting, etc.) foi explicitamente cancelado.

**How to apply:** ao comparar/adicionar modelos, use só **foundation zero-shot**
(família Chronos — bolt-tiny/mini/small/base; e, se viáveis no ambiente,
TimesFM/Moirai/Lag-Llama) ou o Chronos finetunado. NÃO propor nem criar modelos
treinados do zero. Removidos por essa ordem: TiDE/NBEATSx/TFT (NeuralForecast) e
o classificador HistGradientBoosting de features.
