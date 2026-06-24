"""
Fine-tuning rápido do Chronos-Bolt nos dados de Bitcoin (operação `tune`).

Treinamos APENAS a head (output_patch_embedding) e congelamos o backbone
(encoder/decoder) — assim o conhecimento pré-treinado do Chronos é preservado e
evita-se o esquecimento catastrófico. As janelas (contexto -> próximos 64
candles) vêm só do trecho de treino (primeiros 80% da série, sem vazar futuro).
O modelo é salvo em models/chronos-btc; o core passa a usá-lo.
"""

from __future__ import annotations

import argparse
import sys

import mlflow
import numpy as np
import torch
from torch.optim import AdamW

from . import core

SAIDA = "models/chronos-btc"
EXPERIMENTO = "bitcoin-chronos"


def sample_batch(vals: np.ndarray, context: int, pred: int, batch: int,
                 strides=(1,)):
    """Sorteia `batch` janelas (contexto, alvo) do array de preços.

    Cada janela usa um `stride` (delta) sorteado de `strides`: stride=k pega 1
    vela a cada k (espaçamento k× maior), igual a reamostrar a série. Mistura de
    strides = treino multi-escala (vários horizontes de tempo).
    """
    ctxs, tgts = [], []
    for _ in range(batch):
        k = int(np.random.choice(strides))
        span = (context + pred) * k                  # velas nativas consumidas
        s = np.random.randint(0, len(vals) - span)
        win = vals[s:s + span:k]                      # len = context + pred
        ctxs.append(torch.tensor(win[:context], dtype=torch.float32))
        tgts.append(torch.tensor(win[context:context + pred], dtype=torch.float32))
    return torch.stack(ctxs), torch.stack(tgts)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Fine-tuning do Chronos no BTC.")
    p.add_argument("--csv", default="data/btc_1h_raw.csv")
    p.add_argument("--steps", type=int, default=300, help="passos de treino")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--context", type=int, default=512, help="velas de contexto")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2, help="weight decay (AdamW)")
    p.add_argument("--cut", type=float, default=1.0,
                   help="clip da norma do gradiente (0 = sem clip)")
    p.add_argument("--strides", type=int, nargs="+", default=[1],
                   help="deltas (em múltiplos da vela) sorteados por janela; "
                        "ex.: 1 3 12 = treino multi-escala (5m/15m/1h sobre base 5m)")
    p.add_argument("--full", action="store_true",
                   help="treina o modelo inteiro (padrão: só a head)")
    p.add_argument("--out", default=SAIDA)
    args = p.parse_args(argv)

    close = core.load_series(args.csv)
    split = int(len(close) * 0.8)          # treina só no passado (sem vazar futuro)
    vals = close.to_numpy()[:split]
    # descarta strides grandes demais p/ o tamanho do treino (precisa caber 1 janela)
    pred_max = 64
    strides = [k for k in args.strides if (args.context + pred_max) * k < len(vals)]
    if not strides:
        strides = [1]
    if strides != args.strides:
        print(f"strides ajustados p/ caber nos dados: {args.strides} -> {strides}")

    mlflow.set_tracking_uri(core.TRACKING)
    mlflow.set_experiment(EXPERIMENTO)
    mlflow.start_run()
    mlflow.log_params({"csv": args.csv, "steps": args.steps, "batch": args.batch,
                       "context": args.context, "lr": args.lr, "wd": args.wd,
                       "cut": args.cut, "strides": " ".join(map(str, strides)),
                       "alvo": "full" if args.full else "head", "base": core.MODELO})
    print(f"Treino em {len(vals):,} candles (80% inicial de {args.csv}) · "
          f"strides {strides}")

    pipe = core.load_pipeline(core.MODELO)  # parte do modelo base
    model = pipe.inner_model.train()        # já no device escolhido (MPS/CUDA/CPU)
    pred = model.config.chronos_config["prediction_length"]  # 64

    # por padrão treina só a head; congela o backbone (preserva o pré-treino)
    if args.full:
        params = list(model.parameters())
        alvo = "modelo inteiro"
    else:
        for p_ in model.parameters():
            p_.requires_grad_(False)
        for p_ in model.output_patch_embedding.parameters():
            p_.requires_grad_(True)
        params = [p_ for p_ in model.parameters() if p_.requires_grad]
        alvo = "só a head (output_patch_embedding)"
    n_treina = sum(p_.numel() for p_ in params)
    opt = AdamW(params, lr=args.lr, weight_decay=args.wd)

    print(f"Fine-tuning [{alvo}]: {n_treina:,} params treináveis | "
          f"{args.steps} passos, batch {args.batch}, contexto {args.context}, "
          f"lr {args.lr}, wd {args.wd}, cut {args.cut}")
    media = 0.0
    for step in range(1, args.steps + 1):
        ctx, tgt = sample_batch(vals, args.context, pred, args.batch, strides)
        ctx, tgt = ctx.to(core.DEVICE), tgt.to(core.DEVICE)
        loss = model(context=ctx, target=tgt).loss
        loss.backward()
        if args.cut > 0:                       # clipa a norma do gradiente
            torch.nn.utils.clip_grad_norm_(params, args.cut)
        opt.step()
        opt.zero_grad()
        media += loss.item()
        if step % 10 == 0:
            mlflow.log_metric("loss", media / 10, step=step)
            print(f"  passo {step:>4}/{args.steps}  loss {media / 10:.4f}")
            media = 0.0

    model.save_pretrained(args.out)
    print(f"\nModelo ajustado salvo em: {args.out}")

    # avalia ajustado vs base e registra no MLflow
    print("Avaliando (backtest ajustado vs base)...")
    for nome, modelo in [("ft", args.out), ("base", core.MODELO)]:
        p_ = core.load_pipeline(modelo)
        m = core.backtest(p_, close, context=256, horizon=12, n_windows=300)
        mlflow.log_metrics({f"{nome}_dir": m["acuracia"], f"{nome}_mape": m["mape"]})
        print(f"  {nome:5} dir={m['acuracia']:.2%} MAPE={m['mape']:.2%}")
    mlflow.log_metric("mape_naive", m["mape_naive"])  # type: ignore
    mlflow.log_artifacts(args.out, artifact_path="model")
    mlflow.end_run()
    print("\nMLflow: rode 'mlflow ui' e abra http://localhost:5000")
    print("O core e o app vão usar o modelo ajustado automaticamente.")

if __name__ == "__main__": main(sys.argv[1:])