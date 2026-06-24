# BTC · Previsão de preço com Chronos

Predição de série temporal do preço do Bitcoin usando o **Chronos** (modelo
foundation pré-treinado da Amazon, em PyTorch), com visualização em Streamlit,
fine-tuning opcional e versionamento de modelos via MLflow.

> Resumo honesto: prever a **direção** do BTC em horizonte curto é
> essencialmente passeio aleatório (~50% em avaliação justa). Ver
> [Conclusões técnicas](#conclusões-técnicas).

---

## 1. O modelo

- Base: **`amazon/chronos-bolt-small`** (~50 MB, baixado do HuggingFace na 1ª execução).
- É **zero-shot**: por padrão não treinamos nada. Recebe uma janela de preços
  (contexto) e prevê os próximos `horizon` candles, devolvendo **quantis**
  (10% / 50% / 90%) — daí a "faixa de incerteza".
- Arquitetura (de `models/*/config.json`): T5 encoder-decoder, `d_model=512`,
  6+6 camadas, 8 heads. **`context_length=2048`** (janela máxima) e
  **`prediction_length=64`** (fixo).
- Chronos **normaliza o contexto** (tira média/escala) antes de prever — ele não
  enxerga o preço absoluto, só o formato da janela. Por isso lida razoavelmente
  com escalas/valores diferentes sem retreino.
- Device: escolhido automaticamente em `models.pick_device()` → **MPS** (Apple
  Silicon) > CUDA > CPU. Constante `models.DEVICE`.

---

## 2. Estrutura — pacote `v2/`

Biblioteca importável com **CLI única**: `python -m v2 <op> [args]`. Não há mais
`main()` espalhado por módulo — o parsing vive todo em `cli.py`; cada operação é
uma **função de biblioteca**.

| Arquivo | Papel |
|---|---|
| `v2/cli.py` | **Único** ponto de CLI: argparse com subcomandos → chamam as funções. |
| `v2/__main__.py` | `python -m v2` → `cli.main()`. |
| `v2/__init__.py` | API pública **lazy** via `__getattr__` (`from v2 import forecast, finetune…` sem puxar torch). |
| `v2/data.py` | IO de dados, reamostragem (delta) e download da Binance. |
| `v2/models.py` | Chronos: device, `load_pipeline`, `forecast`, `forecast_holdout`, `forecast_at`, `backtest`, `MODELO/FINETUNED/MODELOS_ZS`. |
| `v2/training.py` | `finetune()` — parte SEMPRE do zero-shot; head-only; `--strides` multi-escala. |
| `v2/registry.py` | Snapshots locais + MLflow num lugar só (`save_snapshot`, `restore_snapshot`, `restore_run`, `log_base`, `list_runs`, `TRACKING`, `EXPERIMENTO`). |
| `v2/app.py` | App Streamlit + Plotly. |

`import v2` é leve: só carrega torch/chronos ao acessar um nome de `models`/`training`.

### Operações (CLI)

```
python -m v2 run                 # app Streamlit (sobe via st_init na porta 8500)
python -m v2 tune [args]         # fine-tuning -> models/chronos-btc
python -m v2 make [args]         # baixa candles da Binance -> data/
python -m v2 bt [args]           # backtest direcional do modelo ativo
python -m v2 base [args]         # registra o Chronos base no MLflow
python -m v2 undo                # restaura a melhor run do MLflow (por ft_dir)
python -m v2 undo base|best|temp # restaura snapshot local models/chronos-<nome>
python -m v2 undo --list         # só mostra o ranking do MLflow
python -m v2 save best|base|temp # salva o ativo (chronos-btc) -> models/chronos-<nome>
```

### Funções principais (`v2/data.py` + `v2/models.py`)

- `load_series(path)` → série de fechamento indexada por tempo.
- `load_pipeline(model=None)` → carrega o Chronos (usa `models/chronos-btc` se
  existir, senão o base) no `DEVICE`.
- `forecast(pipe, close, context, horizon, back=0, passo=None)` → DataFrame com
  `low/mid/high` + coluna `real`. **`back>0`** começa a previsão `back` candles
  antes do fim (essa parte cai sobre dados conhecidos → autovalidação). `passo`
  define o espaçamento dos timestamps futuros (delta).
- `forecast_holdout(pipe, close, context, horizon)` → prevê as últimas `horizon`
  velas reais (compara previsto × real).
- `backtest(pipe, close, context, horizon, n_windows, batch, progress)` → dict
  com acurácia direcional, baseline (classe majoritária), MAPE Chronos e MAPE
  naive (preço não muda), em janelas deslizantes.
- `fetch_recent(interval, limit)` / `append_live(close, path)` → candles ao vivo
  da Binance (modo tempo real do app).
- `interval_from_path(path)` → `'btc_5m_raw.csv' → '5m'`.
- `freq_from_interval('5m') → '5min'` / `step_from_interval('5m') → Timedelta`.
- `resample_series(close, interval)` → reamostra pegando o último fechamento de
  cada bin (`resample(freq).last().dropna()`).

---

## 3. Dados

- Candles OHLCV do **BTC/USDT** da API pública da Binance. BTC/USDT existe desde
  ~17/08/2017 (não há preço por minuto desde 2010).
- O app usa o **5m como base única** (`data/btc_5m_raw.csv`, ~927k velas);
  granularidades maiores saem por **reamostragem** (delta). Ver
  [Delta / reamostragem](#5-delta--reamostragem).
- `data/btc_1h_raw.csv` (~77k velas) ainda existe e é o default de alguns
  scripts CLI (`tune`, `base`), mas o app não depende dele.
- Modo tempo real grava append em `data/btc_<interval>_live.csv`.

Gerar dados:
```
python -m v2 make --interval 5m --start 2017-08-17    # desde o início, em 5m
python -m v2 make --interval 1h --days 365            # último ano em 1h
```

---

## 4. App Streamlit (`v2/app.py`)

- Subida: a operação `run` chama `app.main()`. O `main` detecta se está fora de
  um runtime Streamlit (`st.runtime.exists()`) e **se relança** via
  `streamlit run` na **porta 8500** (headless, runOnSave). Na 2ª passada
  renderiza. Esconde o botão de Deploy.
- Layout: formulário na **sidebar**; gráfico + métricas + backtest no corpo.
- Dois modos de gráfico:
  - **Comparar com real (holdout)**: prevê as últimas `horizon` velas reais.
  - **Prever futuro**: a previsão começa **1/3 do horizonte atrás**, sobre dados
    conhecidos (tratados como desconhecidos) → autovalida. Desenhada como
    **uma linha contínua**: verde pontilhada (parte conhecida, comparável ao
    real) emendando na azul tracejada (futuro de verdade), com linha vertical
    marcando o "agora".
- **Faixa 10–90%**: banda de incerteza colorida conforme a certeza (ver abaixo).
- **Taxa de conversão (fee)**: slider (default 1%). Desenha a "zona morta" de
  break-even (±custo) no gráfico; dentro dela o movimento não cobre a taxa.
- **Grau de certeza** (do tamanho da banda × break-even):
  - 🟢 **ALTA** — banda 10–90% inteira além do break-even (até o pior caso paga a taxa).
  - 🟡 **MÉDIA** — a mediana cobre a taxa, mas a banda cruza a zona morta.
  - ⚪ **BAIXA** — a mediana está dentro da zona morta (nem o cenário central paga).
  - Veredito: `↑ ALTA · +1,4% · certeza ALTA`. Métricas incluem movimento
    previsto, incerteza (largura da banda), retorno líquido pela mediana e
    **pelo pior caso** (extremo da banda no lado da aposta − taxa).
- **Backtest** sob demanda (respeita o delta selecionado).

---

## 5. Delta / reamostragem

Ideia: manter o **mesmo número de velas** (contexto e predição), mas com
**espaçamento maior**, para ler um período total maior/menor.

- No app, o seletor **"Intervalo entre velas (delta)"** (5m…1d) reamostra o 5m
  base via `resample_series`. Mesma contagem de velas, mais tempo coberto:

  | delta | velas (de 927k) | contexto de 256 velas cobre |
  |---|---|---|
  | 5m (nativo) | 926.797 | ~21 h |
  | 1h | 77.248 | ~10,7 dias |
  | 1d | 3.225 | 256 dias |

- Só faz sentido para delta **≥** o nativo (não dá pra criar velas mais finas).
- O contexto vai até **2048** (limite do Chronos).

---

## 6. Fine-tuning (`v2/training.py`, op `tune`)

- Treina **apenas a head** (`output_patch_embedding`) e **congela o backbone**
  (encoder/decoder) — preserva o pré-treino e evita esquecimento catastrófico.
  `--full` treina o modelo inteiro (caro, sobretudo em CPU).
- Janelas vêm só do trecho de treino (**80% inicial**, sem vazar futuro).
- Salva em `models/chronos-btc`; o models/app passam a usá-lo automaticamente.
- Avalia ft × base ao final e registra tudo no MLflow.

**Treino multi-escala (`--strides`)**: por janela, sorteia um *stride* `k` e pega
1 vela a cada `k` (espaçamento `k×` = reamostrar). Misturar strides treina o
modelo em várias resoluções de tempo. `k` são múltiplos da vela do `--csv`.
Strides grandes demais pro tamanho do treino são descartados automaticamente.

Argumentos: `--csv --steps --batch --context --lr --wd --cut --strides --full --out`.

```
# melhor receita encontrada (PRELIMINAR) — só a head, contexto máximo:
python -m v2 tune --csv data/btc_5m_raw.csv --steps 1000 --batch 32 \
  --context 2048 --lr 1e-4 --wd 0.005 --cut 1.0
# -> ft dir=50,00% MAPE=0,27% vs base dir=46,33% MAPE=0,28%

# multi-escala (5m, 15m, 1h, 4h misturados sobre base 5m):
python -m v2 tune --csv data/btc_5m_raw.csv --strides 1 3 12 48 \
  --context 512 --steps 1000 --lr 1e-4 --wd 0.005 --cut 1.0
```

`--wd` = weight decay (AdamW); `--cut` = clip da norma do gradiente (`0` desliga).

---

## 7. MLflow e versionamento de modelos

- Backend: **`sqlite:///mlflow.db`** (constante `core.TRACKING`), experimento
  **`bitcoin-chronos`**. UI: `mlflow ui --port 5000`.
- `tune` e `base` registram runs com métricas `ft_dir` (acurácia direcional) e
  `ft_mape`. `undo` rankeia por `ft_dir` e restaura o artefato `model/`.

### Snapshots locais (`models/`)

| pasta | conteúdo |
|---|---|
| `chronos-btc` | **modelo ativo** (o que core/app carregam) |
| `chronos-base` | base zero-shot |
| `chronos-best` | melhor fine-tune |
| `chronos-temp` | rascunho/volátil |

- `save best|base|temp` copia o ativo → snapshot. `undo base|best|temp` restaura
  o snapshot → ativo (cópia de pasta local, sem MLflow).
- Fluxo típico: `tune` → gostou? `save best`. Vai testar algo arriscado?
  `save temp` antes, pra voltar com `undo temp`.

---

## 8. Conclusões técnicas

- **Direção em horizonte curto ≈ passeio aleatório** (~50% em avaliação justa
  com muitas janelas). Números altos (61–65%) vinham de janelas de teste
  pequenas/recentes que **não generalizam**.
- O **fine-tuning da head NÃO supera o base de forma robusta**. A melhor receita
  (contexto 2048, lr 1e-4) chegou a ft 50% × base 46% no 5m/300 janelas — mas
  50% é cara-ou-coroa e a janela é curta (~25 h). **Não validado** em janela
  grande.
- **Sempre avaliar com `--windows` grande.** 300 janelas em 5m = só ~25 h,
  enviesado.
- Próximo experimento sugerido: medir a acurácia direcional do **base por
  delta** (5m, 15m, 1h, 4h, 1d) na mesma régua, pra descobrir se há sinal em
  alguma resolução antes de pensar em modelos especializados.
- Sobre **modelos por delta**: provavelmente não vale agora — Chronos já é
  multi-escala/normalizado, deltas grossos têm pouco dado (overfit), e os ganhos
  estão dentro do ruído. Preferir um modelo multi-escala (`--strides`).

---

## 9. Ambiente e armadilhas

- **`.venv311`** (Python 3.11) — único ambiente. O `.venv` (3.14) foi apagado
  porque os foundation models novos não têm wheels p/ 3.14. Criado com
  `uv venv --python 3.11 .venv311`; instala com
  `VIRTUAL_ENV=.venv311 uv pip install -r requirements.txt` (o venv não tem
  `pip`; use `uv pip`).
- **Compat dos foundation models** (ver `v2/foundation.py`):
  - `setuptools<81` — lightning/gluonts ainda usam `pkg_resources`.
  - gluonts 0.14 × pandas 2.2: `get_lags_for_frequency` espera nomes de offset
    antigos (`H`/`T`/`S`); shim `_patch_gluonts_freq` normaliza.
  - torch≥2.6 `weights_only=True` quebra o checkpoint do Lag-Llama → context
    manager `_full_load`.
- **MPS**: Chronos roda em MPS; os foundation models rodam em CPU (suporte a MPS
  varia). Saídas voltam no device, então o core faz `.cpu().numpy()`.
- **Histórico de caminho**: a pasta já se chamou `AVIDA` e foi renomeada para
  `btc`. O MLflow havia gravado `artifact_location` absoluto apontando para
  `AVIDA`, o que quebrava o `undo`. Corrigido reescrevendo os caminhos no
  `mlflow.db` (`AVIDA`→`btc`) e consolidando os artefatos em `btc/mlruns/`. O
  `revert.py` tem fallback: se o download do MLflow falhar, copia do
  `mlruns/1/<run_id>/artifacts/model` local.

---

## 10. Como rodar (resumo)

```bash
source .venv311/bin/activate           # ou use .venv311/bin/python direto
VIRTUAL_ENV=.venv311 uv pip install -r requirements.txt

.venv311/bin/python -m v2 run          # app na porta 8500
.venv311/bin/python -m v2 bt --csv data/btc_5m_raw.csv --windows 3000
.venv311/bin/python -m v2 tune --csv data/btc_5m_raw.csv --context 2048 --lr 1e-4
.venv311/bin/python -m v2 base --csv data/btc_5m_raw.csv --windows 300
.venv311/bin/python -m v2 undo --list
```

---

## 11. Foundation models + pipeline de decisão

### Modelos (7 comparáveis no app)
- **Chronos-Bolt** (Amazon): ativo = `models/chronos-btc` (finetune da head);
  zero-shot tiny/mini/small/base. Roda em **MPS**.
- **Outros foundation** (`v2/foundation.py`, mesma interface `predict_quantiles`,
  CPU): **TimesFM** (Google 2.5-200m), **Moirai** (Salesforce 1.1-R-small),
  **Lag-Llama** (via gluonts), **TTM** (IBM granite-r2, ponto determinístico).
- O app sobrepõe até 3 no gráfico e o **ensemble** combina pela mediana.

### Otimizações aplicadas
- **Representação**: opção log-preço (`models.forecast(log=True)`).
- **Redução de ruído** (`v2/denoise.py`): EMA/mediana/SMA causais + Savitzky-Golay.
- **Diagnóstico** (`v2/classic.py`): variance ratio (Lo–MacKinlay) + ACF → regime.
- **Ensemble**: mediana de todos os modelos (combinação de previsões).
- **Conformal adaptativo (ACI)**: `models.conformal_half_aci` ajusta a cobertura
  online (Gibbs–Candès) — corrige a sub-cobertura perigosa do 5m.
- **Volatility targeting** (`classic.vol_target_scale`): sizing ∝ vol-alvo/vol-real.
- **Risco**: max drawdown e Sortino além do Sharpe.

### Pipeline de decisão (`v2/pipeline.py`)
Funil `decide()` → COMPRAR / VENDER / FICAR FORA, com 4 portas:
1. **Regime** — só opera se não for passeio aleatório.
2. **Concordância dos modelos** — ensemble tem que concordar no lado.
3. **Confluência técnica** — padrões (ponderados pelo regime) confirmam.
4. **Break-even** — movimento esperado cobre a taxa.
Passando tudo: sizing por volatility targeting, stop no suporte/resistência.
`backtest_pipeline()` valida walk-forward o funil vs comprar-e-segurar.

### Estatísticas medidas (junho/2026, base 5m completa)
**Diagnóstico (variance ratio, k=8):** 5m/15m/1h = reversão à média
(p<0.001); 4h/1d = passeio aleatório. Sinal só no curto prazo.

**Chronos ativo — backtest direcional (500 janelas):** edge **negativo** em
tudo (não bate o baseline de direção dominante): 5m/h12 48.8% vs base 57.0%;
1h/h64 57.4% vs base 60.6%. MAPE ≈ ingênuo (repetir o último preço).

**Estratégia técnica (20k velas, fee 0.1%):** edge de reversão é **real no
bruto** (reversão pura +20.6% em 5m, +195.9% em 1h) mas o giro alto (6–10k
trades) vira **−100% líquido**. Buy&hold maxDD ~−53%.

**Pipeline gated + controle de turnover (`min_hold`~horizonte/5):** a alavanca
decisiva. Sem throttle o funil perde (giro alto come o edge via taxa); com
throttle **vira positivo e robusto**. Validado em 4 janelas históricas
distintas (1h/h64, 600 janelas):

| fim | min_hold=0 | throttled (maxDD) | buy&hold |
|-----|-----------|-------------------|----------|
| −0    | −9.9% | **+10.5%** (−3.5%) | −15.4% |
| −800  | −5.8% | +1.3% (−3.3%)      | +4.8%  |
| −1600 | −9.2% | −2.6% (−10.4%)     | −0.9%  |
| −2400 | −8.5% | **+9.7%** (−7.2%)  | −2.9%  |

O throttled **vence o sem-throttle nas 4** e bate o buy&hold em **3 de 4**
(perde só em alta forte), sempre com drawdown pequeno.

**Conclusão (refinada):** prever **direção** continua ≈ passeio aleatório, mas
o **sistema completo agrega valor** — não adivinhando o lado, e sim por
**exposição seletiva (portas) + controle de turnover + gestão de risco
(vol targeting, sizing por incerteza)**. O `min_hold` exato é in-sample, mas
"menos giro = melhor" é robusto. Direção pura: não opere. Sistema gated: o
drawdown despenca (~−3 a −10% vs −27% do buy&hold) e o líquido fica competitivo.
