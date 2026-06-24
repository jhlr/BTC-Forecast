---
name: bitcoin-chronos-workflow
description: "Projeto de predição de preço do Bitcoin com Chronos (HuggingFace) + MLflow, em /Users/joaorietra/Developer/btc"
metadata: 
  node_type: memory
  type: project
  originSessionId: 92f41be0-4683-418f-bba2-0054d5984a65
---

Projeto de previsão de série temporal do preço do Bitcoin em `/Users/joaorietra/Developer/btc` (montado entre abril e 15/06/2026; a pasta foi renomeada de `AVIDA` para `btc` em 15/06/2026). Arquivos não-relacionados (ENEM/INEP, Loan_Default, easy.py, etc.) foram movidos para `/Users/joaorietra/Developer/old-avida`.

**Dados**: candles OHLCV do BTC/USDT baixados da API pública da Binance (1m desde ~17/08/2017; não existe dado por minuto desde 2010). CSVs ficam em `data/btc_<interval>_raw.csv` (ex.: `btc_1h_raw.csv`, `btc_5m_raw.csv` com ~927k linhas). Modo tempo real grava append em `data/btc_<interval>_live.csv`.

**Estrutura** (refatorado p/ biblioteca em 24/06/2026; pacote renomeado `src`→**`v2`**): CLI única em `v2/cli.py` com subcomandos argparse (não há mais `main()` espalhado por módulo); `v2/__main__.py` só chama `cli.main()`. `python -m v2 <op>` (1º arg = operação). `v2/__init__.py` é MÍNIMO (sem lazy `__getattr__` — usuário rejeitou lazy imports como feios); API por submódulo: `from v2.models import forecast`, `from v2.data import load_series`. O decoupling (make sem torch) vem de cli importar só o submódulo do subcomando e de `import v2.data` não puxar `v2.models`.
- Operações: `run`→Streamlit, `tune`→finetune, `make`→download Binance, `bt`→backtest, `base`→registra base, `undo [base|best|temp] [--list] [--run-name]`→restaura, `save [best|base|temp]`→snapshot.
- App (`v2/app.py`): script Streamlit NORMAL (sem auto-relaunch `st.runtime.exists()`); `cli run` chama `stcli.main(["run", app_path, ...])` pelo CAMINHO, sem importar `app`. O bootstrap antigo (`from . import app` + relaunch) duplicava o módulo e gerava o aviso "No runtime found, using MemoryCacheStorageManager" do cache — resolvido. Imports no topo; Black (line-length 100, pyproject.toml) impõe hanging indent. Veja [[feedback-resultados-no-streamlit]].
- Módulos coesos: `v2/data.py` (IO/Binance/reamostragem: load_series, load_ohlcv, resample_series, fetch_recent, append_live, download, freq/step_from_interval), `v2/models.py` (Chronos: DEVICE/pick_device, MODELO, FINETUNED, MODELOS_ZS, load_pipeline, forecast, forecast_holdout, forecast_at, backtest), `v2/training.py` (finetune() — parte SEMPRE do zero-shot, head-only por padrão, `--strides` multi-escala), `v2/registry.py` (TRACKING, EXPERIMENTO, save_snapshot/restore_snapshot/restore_run/log_base/list_runs), `v2/app.py` (Streamlit+Plotly; relança via `st_init` na porta 8500; usa `from v2 import data, models`).
- Removidos por ordem do usuário: TiDE/NBEATSx/TFT (NeuralForecast) e o classificador HistGradientBoosting — treinavam do zero. Ver [[feedback-sem-treino-do-zero]]. App tem multiselect p/ sobrepor variantes Chronos zero-shot (bolt-tiny/mini/base) como linhas no gráfico; delta reamostra o 5m; previsão "futuro" começa 1/3 atrás (autovalidação) com banda colorida por certeza.

**MLflow**: backend `sqlite:///mlflow.db` (constante `core.TRACKING`), experimento `bitcoin-chronos`. UI: `mlflow ui --port 5000`. Correção 15/06: o `finetune.py` antigo NÃO setava `tracking_uri`, gravava em `./mlruns` — então `undo` não via os fine-tunes; agora todos usam `core.TRACKING`. `requirements.txt` antigo não listava as deps reais (faltavam chronos-forecasting/torch/streamlit/plotly/mlflow/requests) — corrigido.

**Conclusão técnica chave**: prever direção do BTC em horizonte curto (~12 candles) é essencialmente passeio aleatório (~50% em avaliação justa com muitas janelas). O fine-tuning da head NÃO superou o base zero-shot de forma robusta — números altos (61–65%) vinham de janelas de teste pequenas/recentes que não generalizam. O melhor modelo é o **base-zeroshot**. Avaliar sempre com `--windows` grande (300 janelas em 5min = só ~25h, enviesado).

**Melhor receita de tune encontrada (15/06, PRELIMINAR)**: `python -m src tune --csv data/btc_5m_raw.csv --steps 1000 --batch 32 --context 2048 --lr 1e-4 --wd 0.005 --cut 1.0` (só a head). Deu ft dir=50,00% MAPE=0,27% vs base dir=46,33% MAPE=0,28% — primeira vez que o ft bate o base nas duas métricas. Alavanca principal: `--context 2048` = o `context_length` nativo do chronos-bolt-small (ver `models/config_base.json`), 4× o 512 anterior; + lr baixo (1e-4) estabiliza. RESSALVA: 50% ainda é cara-ou-coroa e a aval foi só 300 janelas no 5m (~25h, enviesado); NÃO validado em janela grande (`bt --windows 3000`). Não derruba a conclusão acima até validar.

**Preferências do usuário** (ver [[user-prefere-codigo-simples]]): código simples, funções enxutas, responde em português.
