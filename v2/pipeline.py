"""
Pipeline de decisão: funil que aplica TODOS os modelos e otimizações do projeto
numa única recomendação acionável (comprar / vender / ficar fora).

Funil (cada porta barra antes de gastar a próxima):
  0. denoise          -> sinal limpo (feito pelo caller)
  1. diagnóstico      -> PORTA 1: há previsibilidade? (variance ratio)
  2. ensemble         -> ponto robusto + (des)concordância (foundation + baseline clássico)
  3. conformal        -> incerteza calibrada -> vira o tamanho da posição
  4. confluência téc. -> PORTA 2/3: padrões concordam (ponderado pelo regime)
  5. custo/break-even -> PORTA 4: o movimento esperado cobre a taxa?
  6. sizing por vol   -> tamanho ∝ 1/incerteza; stop no suporte/resistência

Lógica pura (numpy/pandas + módulos do projeto). O caller injeta os modelos já
carregados em `forecasters` (nome -> objeto com predict_quantiles), então isto
não carrega torch e é testável isolado.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from v2 import baselines, classic, models, patterns

# pesos da confluência técnica por regime: no curto prazo (reversão) confiamos
# em sinais de reversão; em tendência, nos de continuação.
PESOS_REGIME = {
    "reversão à média": {"RSI": 1.5, "Bollinger": 1.5, "Candle": 1.5, "MACD": 0.5, "EMA": 0.5},
    "tendência (momentum)": {"RSI": 0.5, "Bollinger": 0.5, "Candle": 1.0, "MACD": 1.5, "EMA": 1.5},
}


@dataclass
class Porta:
    nome: str
    passou: bool
    detalhe: str


@dataclass
class Decisao:
    acao: str  # COMPRAR / VENDER / FICAR FORA
    lado: str  # alta / baixa / -
    tamanho: float  # fração do capital (0..1), por volatilidade
    confianca: float  # 0..1
    preco: float
    alvo: float
    stop: float
    move_esp: float  # movimento esperado (mediana do ensemble)
    banda: float  # largura relativa da banda conformal
    regime: str
    portas: list[Porta]
    forecasts: dict = field(default_factory=dict)  # nome -> preço previsto (H passos)
    concordancia: float = 0.0  # fração de modelos no lado dominante


def _tech_bias(df: pd.DataFrame, regime: str) -> tuple[float, str]:
    """Viés técnico ponderado pelo regime. Retorna (score, leitura)."""
    pesos = PESOS_REGIME.get(regime, {})
    sinais = patterns.read_signals(df)
    sign = {"alta": 1, "baixa": -1, "neutro": 0}
    score = 0.0
    for s in sinais:
        chave = next((k for k in pesos if s.nome.startswith(k)), None)
        score += pesos.get(chave, 1.0) * sign[s.vies]
    leitura = "alta" if score > 0 else "baixa" if score < 0 else "neutro"
    return score, leitura


def decide(
    close: pd.Series,
    ohlcv_df: pd.DataFrame,
    forecasters: dict,
    *,
    horizon: int = 64,
    context: int = 512,
    fee: float = 0.001,
    conformal_half=None,
    vr_k: int = 8,
    min_concordancia: float = 0.6,
    close_raw: pd.Series | None = None,
    baseline: str | None = "ridge",
) -> Decisao:
    """Roda o funil completo e devolve a decisão. `forecasters`: nome -> modelo
    com `predict_quantiles` (Chronos ou foundation). `conformal_half`: array por
    passo da meia-largura calibrada do modelo ativo (opcional). `close_raw`: série
    SEM suavização p/ o diagnóstico (denoise infla a autocorrelação -> falso
    'tendência'); se None, usa `close`. `baseline`: se não-None, treina um baseline
    clássico (Projeto 2; 'ridge'/'elasticnet'/'rf'/'gb') sobre o OHLCV e adiciona
    seu voto de ponto ao ensemble — referência não-neural no mesmo páreo."""
    preco = float(close.iloc[-1])
    portas: list[Porta] = []

    # 1. DIAGNÓSTICO — há previsibilidade? (nos retornos crus, não suavizados)
    vr = classic.variance_ratio(close if close_raw is None else close_raw, k=vr_k)
    tem_sinal = vr.leitura != "passeio aleatório"
    portas.append(Porta("Regime", tem_sinal, f"{vr.leitura} (VR={vr.vr:.3f}, p={vr.p:.3f})"))

    # 2. ENSEMBLE — todos os modelos (mediana do ponto + banda por Vincentization)
    finais: dict[str, float] = {}
    los, his = [], []
    for nome, fc in forecasters.items():
        prev = models.forecast(fc, close, context=context, horizon=horizon)
        finais[nome] = float(prev["mid"].iloc[-1])
        los.append(float(prev["low"].iloc[-1]))
        his.append(float(prev["high"].iloc[-1]))
    if baseline:
        # voto de ponto do baseline clássico (sem banda: só entra na direção/mediana)
        try:
            finais["Clássico"] = baselines.forecast_point(ohlcv_df, horizon=horizon, model=baseline)
        except Exception:
            pass  # série curta/sem OHLCV: segue só com os foundation
    vals = np.array(list(finais.values()))
    ens = float(np.median(vals))
    move = ens / preco - 1
    lado = "alta" if move >= 0 else "baixa"
    sinal_lado = np.sign(vals - preco)
    dom = np.sign(move) if move != 0 else 1
    concord = float(np.mean(sinal_lado == dom)) if len(vals) else 0.0
    portas.append(
        Porta(
            f"Concordância dos modelos ({len(finais)})",
            concord >= min_concordancia,
            f"{concord:.0%} no lado {lado}",
        )
    )

    # 3. INCERTEZA — a MAIOR entre a banda conformal (calibrada) e a discordância
    #    entre modelos (banda combinada por Vincentization). Modelos divergindo
    #    -> banda larga -> posição menor.
    ens_half = (np.mean(his) - np.mean(los)) / 2 if los else 0.0
    if conformal_half is not None and len(conformal_half):
        conf_half = float(conformal_half[min(horizon, len(conformal_half)) - 1])
    else:
        conf_half = float(np.std(vals)) if len(vals) > 1 else preco * 0.01
    banda_rel = max(conf_half, ens_half) / preco

    # 4. CONFLUÊNCIA TÉCNICA — ponderada pelo regime
    _, tbias = _tech_bias(ohlcv_df, vr.leitura)
    tec_ok = tbias == lado
    portas.append(Porta("Confluência técnica", tec_ok, f"viés técnico {tbias}"))

    # 5. CUSTO / BREAK-EVEN — o movimento cobre a taxa e a banda está do lado certo?
    pior = abs(move) - banda_rel  # extremo da banda contra a aposta
    cobre = abs(move) > fee
    portas.append(
        Porta(
            f"Cobre a taxa ({fee:.2%})",
            cobre,
            f"move {move:+.2%} vs taxa {fee:.2%} (pior caso {pior:+.2%})",
        )
    )

    # 6. SIZING por volatility targeting (Sharpe ↑) modulado pela concordância,
    #    + stop no suporte/resistência
    sr = patterns.support_resistance(ohlcv_df)
    passou_tudo = all(p.passou for p in portas)
    if passou_tudo:
        acao = "COMPRAR" if lado == "alta" else "VENDER"
        vts = float(classic.vol_target_scale(close if close_raw is None else close_raw).iloc[-1])
        # incerteza encolhe a posição: quanto o movimento domina a banda
        domina = float(np.clip(abs(move) / max(banda_rel, 1e-6), 0, 1))
        tamanho = float(np.clip(vts * concord * domina, 0, 1))
        stop = sr["suporte"] if lado == "alta" else sr["resistencia"]
    else:
        acao, tamanho, stop = "FICAR FORA", 0.0, preco
    confianca = float(np.clip(concord * (1 if tem_sinal else 0) * (1 if tec_ok else 0.3), 0, 1))

    return Decisao(
        acao=acao,
        lado=lado if passou_tudo else "-",
        tamanho=tamanho,
        confianca=confianca,
        preco=preco,
        alvo=ens,
        stop=float(stop),
        move_esp=move,
        banda=banda_rel,
        regime=vr.leitura,
        portas=portas,
        forecasts=finais,
        concordancia=concord,
    )


def _aplica_min_hold(side: np.ndarray, m: int) -> np.ndarray:
    """Mantém a posição por >= m velas após entrar (reduz giro/taxa)."""
    out = side.copy()
    cur, desde = 0.0, -(10**9)
    for i in range(len(side)):
        if np.sign(side[i]) == np.sign(cur) or (i - desde) >= m:
            if np.sign(side[i]) != np.sign(cur):
                cur, desde = side[i], i
            else:
                cur = side[i]  # mesmo lado: atualiza magnitude (vol target)
        out[i] = cur
    return out


def _no_trade_band(pos: np.ndarray, band: float) -> np.ndarray:
    """Só rebalanceia quando a posição-alvo muda mais que `band` (corta o
    micro-giro do vol targeting, que mexe na magnitude toda vela)."""
    out = np.empty_like(pos)
    cur = 0.0
    for i, p in enumerate(pos):
        if abs(p - cur) >= band or (p == 0.0 and cur != 0.0):
            cur = p
        out[i] = cur
    return out


def backtest_pipeline(
    pipe,
    close: pd.Series,
    ohlcv_df: pd.DataFrame,
    *,
    context: int = 512,
    horizon: int = 12,
    n_windows: int = 800,
    fee: float = 0.001,
    vr_k: int = 8,
    vol_target: bool = True,
    min_hold: int | None = None,
    no_trade_band: float = 0.1,
) -> dict:
    """Walk-forward do funil: o gated bate comprar-e-segurar líquido?

    Proxy de velocidade: usa o modelo ativo (não o ensemble inteiro) p/ a direção
    em cada vela, aplicando as MESMAS portas (regime, confluência técnica, custo).
    Posição = lado do modelo só quando todas as portas passam; senão fica fora.
    `vol_target` escala a posição por volatility targeting (Sharpe ↑).
    `min_hold` segura a posição por ≥N velas p/ cortar giro (taxa). Default
    ~horizonte/5: medido, reduzir o giro vira o líquido de negativo p/ positivo
    e derruba o drawdown (o edge existia no bruto, a taxa que comia).
    """
    if min_hold is None:
        min_hold = max(2, horizon // 5)
    vals = close.to_numpy()
    fim = len(vals) - 1  # precisa de t+1 p/ o retorno realizado
    inicio = max(context, fim - n_windows)
    ends = np.arange(inicio, fim)

    preds = models.forecast_at(pipe, vals, ends, context=context, horizon=horizon)
    move = preds / vals[ends] - 1
    model_side = np.sign(move)
    gate_cost = np.abs(move) > fee

    tech = classic.tech_position(ohlcv_df).to_numpy()[ends]  # -1/0/1 por vela
    regime_ok = classic.variance_ratio(close, k=vr_k).leitura != "passeio aleatório"
    concorda = (model_side == tech) & (tech != 0)
    side = np.where(gate_cost & concorda & regime_ok, model_side, 0.0)
    if min_hold > 0:
        side = _aplica_min_hold(side, min_hold)  # reduz giro de troca de lado
    if vol_target:
        side = side * classic.vol_target_scale(close).to_numpy()[ends]
    if no_trade_band > 0:
        side = _no_trade_band(side, no_trade_band)  # corta micro-rebalanceamento

    # avalia SÓ na janela testada (senão o buy-and-hold soma anos e fica injusto)
    pos_full = pd.Series(0.0, index=close.index)
    pos_full.iloc[ends] = side
    janela = close.iloc[inicio - 1 : fim + 1]
    pos = pos_full.loc[janela.index]
    ret = janela.pct_change().fillna(0)
    ppa = classic._bars_por_ano(close.index)
    gated = classic._avalia("Pipeline (gated)", pos, ret, fee, ppa)
    bh = classic._avalia("Comprar e segurar", pd.Series(1.0, index=janela.index), ret, 0.0, ppa)
    return {
        "estrategias": [gated, bh],
        "exposto": float(np.mean(side != 0)),  # fração do tempo posicionado
        "regime_ok": regime_ok,
        "n": len(ends),
    }
