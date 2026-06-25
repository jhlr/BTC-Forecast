---
name: venv311-foundation-models
description: "No projeto btc o ambiente é o .venv (Python 3.11); integra TimesFM/Moirai/Lag-Llama/TTM com shims de compat"
metadata:
  node_type: memory
  type: project
  originSessionId: 5e49a620-4008-4391-a5a4-6bdfaefc4ef1
---

O ambiente do projeto [[bitcoin-chronos-workflow]] é o **`.venv` (Python 3.11)**
— o venv antigo de Python 3.14 foi apagado (os foundation models não têm wheels
p/ 3.14). Era `.venv311` e foi renomeado p/ `.venv`. Criado com
`uv venv --python 3.11 .venv`; instala com
`VIRTUAL_ENV=.venv uv pip install -r requirements.txt` (o venv não tem `pip`;
use `uv pip`). Black instalado nele.

Além do Chronos, o `v2/foundation.py` integra 4 foundation models zero-shot com a
MESMA interface (`predict_quantiles`) p/ entrar em `models.forecast`/overlay/ensemble:
**TimesFM** (google/timesfm-2.5-200m-pytorch, API nova `TimesFM_2p5_200M_torch`
+ `ForecastConfig`, quantis em deciles col0=média), **Moirai**
(Salesforce/moirai-1.1-R-small, forward direto com past_target/observed/is_pad,
quantis por amostragem), **Lag-Llama** (via gluonts) e **TTM** (IBM
granite-timeseries-ttm-r2, ponto determinístico → banda degenerada, contexto fixo
512/horizonte 96). Rodam em CPU; baixam checkpoint na 1ª seleção.

**Why / gotchas não-óbvios (foram horas de debug):**
- `setuptools==80.0.0` — lightning 2.1.x (travado <2.2 pelo gluonts) usa
  `pkg_resources`; o 81 removeu e o 80.10.x emite UserWarning visível. O 80.0.0
  ainda tem `pkg_resources` e só emite DeprecationWarning (oculto por padrão).
- gluonts 0.14 × pandas 2.2: `get_lags_for_frequency` compara com nomes de offset
  antigos (`H`/`T`/`S`); pandas passou a usar `h`/`min`/`s` e `ME`/`QE`/`YE`.
  `_patch_gluonts_freq()` normaliza `norm_freq_str` de volta (não dá p/ mudar o
  `lags_seq`: é do checkpoint pré-treinado).
- torch>=2.6 usa `weights_only=True`; o checkpoint do Lag-Llama tem hiperparâmetros
  não-tensores → carregar dentro do context manager `_full_load`.

**How to apply:** rodar tudo com `.venv`; ao mexer nesses modelos, manter os
adaptadores devolvendo `(tensor (1,H,Q), None)`. Respeita [[feedback-sem-treino-do-zero]]
(todos são pré-treinados).
