"""
Fine-tuning do Chronos-Bolt no BTC (operação `tune`).

NUNCA treina do zero: parte sempre do modelo zero-shot. Por padrão treina só a
head (output_patch_embedding) e congela o backbone — preserva o pré-treino. As
janelas vêm só do trecho de treino (80% inicial, sem vazar futuro). `--strides`
faz treino multi-escala (sorteia um delta por janela).
"""

from __future__ import annotations

import mlflow
import numpy as np
import torch
from torch.optim import AdamW

from . import data, models
from .registry import EXPERIMENTO, TRACKING

SAIDA = "models/chronos-btc"


def sample_batch(vals: np.ndarray, context: int, pred: int, batch: int, strides=(1,)):
    """Sorteia `batch` janelas (contexto, alvo). Cada janela usa um `stride`
    sorteado de `strides` (k pega 1 vela a cada k = delta k×)."""
    ctxs, tgts = [], []
    for _ in range(batch):
        k = int(np.random.choice(strides))
        span = (context + pred) * k
        s = np.random.randint(0, len(vals) - span)
        win = vals[s : s + span : k]  # len = context + pred
        ctxs.append(torch.tensor(win[:context], dtype=torch.float32))
        tgts.append(torch.tensor(win[context : context + pred], dtype=torch.float32))
    return torch.stack(ctxs), torch.stack(tgts)


def finetune(
    csv: str = "data/btc_1h_raw.csv",
    steps: int = 300,
    batch: int = 16,
    context: int = 512,
    lr: float = 1e-3,
    wd: float = 1e-2,
    cut: float = 1.0,
    strides=(1,),
    full: bool = False,
    out: str = SAIDA,
) -> dict:
    """Faz o fine-tuning e registra no MLflow. Retorna as métricas finais (ft/base)."""
    close = data.load_series(csv)
    split = int(len(close) * 0.8)  # treina só no passado
    vals = close.to_numpy()[:split]
    pred_max = 64
    strides = [k for k in strides if (context + pred_max) * k < len(vals)] or [1]

    mlflow.set_tracking_uri(TRACKING)
    mlflow.set_experiment(EXPERIMENTO)
    mlflow.start_run()
    mlflow.log_params(
        {
            "csv": csv,
            "steps": steps,
            "batch": batch,
            "context": context,
            "lr": lr,
            "wd": wd,
            "cut": cut,
            "strides": " ".join(map(str, strides)),
            "alvo": "full" if full else "head",
            "base": models.MODELO,
        }
    )
    print(f"Treino em {len(vals):,} candles (80% inicial de {csv}) · strides {strides}")

    pipe = models.load_pipeline(models.MODELO)  # parte SEMPRE do zero-shot
    model = pipe.inner_model.train()
    pred = model.config.chronos_config["prediction_length"]

    if full:
        params, alvo = list(model.parameters()), "modelo inteiro"
    else:
        for p_ in model.parameters():
            p_.requires_grad_(False)
        for p_ in model.output_patch_embedding.parameters():
            p_.requires_grad_(True)
        params = [p_ for p_ in model.parameters() if p_.requires_grad]
        alvo = "só a head (output_patch_embedding)"
    opt = AdamW(params, lr=lr, weight_decay=wd)
    print(
        f"Fine-tuning [{alvo}]: {sum(p_.numel() for p_ in params):,} params | "
        f"{steps} passos, batch {batch}, contexto {context}, lr {lr}, wd {wd}, cut {cut}"
    )

    media = 0.0
    for step in range(1, steps + 1):
        ctx, tgt = sample_batch(vals, context, pred, batch, strides)
        ctx, tgt = ctx.to(models.DEVICE), tgt.to(models.DEVICE)
        loss = model(context=ctx, target=tgt).loss
        loss.backward()
        if cut > 0:
            torch.nn.utils.clip_grad_norm_(params, cut)
        opt.step()
        opt.zero_grad()
        media += loss.item()
        if step % 10 == 0:
            mlflow.log_metric("loss", media / 10, step=step)
            print(f"  passo {step:>4}/{steps}  loss {media / 10:.4f}")
            media = 0.0

    model.save_pretrained(out)
    print(f"\nModelo ajustado salvo em: {out}")

    print("Avaliando (backtest ajustado vs base)...")
    metrics, m = {}, None
    for nome, modelo in [("ft", out), ("base", models.MODELO)]:
        p_ = models.load_pipeline(modelo)
        m = models.backtest(p_, close, context=256, horizon=12, n_windows=300)
        mlflow.log_metrics({f"{nome}_dir": m["acuracia"], f"{nome}_mape": m["mape"]})
        metrics[nome] = m
        print(f"  {nome:5} dir={m['acuracia']:.2%} MAPE={m['mape']:.2%}")

    mlflow.log_metric("mape_naive", m["mape_naive"])  # type: ignore
    mlflow.log_artifacts(out, artifact_path="model")
    mlflow.end_run()
    print("\nMLflow: rode 'mlflow ui'. O core/app usam o ajustado automaticamente.")
    return metrics
