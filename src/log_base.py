"""
Registra o Chronos base (zero-shot) como uma run no MLflow (operação `base`).

Assim o "reverter para o melhor" (undo) pode escolher o base também — ele é
salvo como artefato e pode ser restaurado igual aos modelos ajustados.
"""

from __future__ import annotations

import argparse
import sys
import tempfile

import mlflow

from . import core
from .finetune import EXPERIMENTO


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Registra o Chronos base no MLflow.")
    p.add_argument("--csv", default="data/btc_1h_raw.csv")
    p.add_argument("--context", type=int, default=256)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--windows", type=int, default=300)
    args = p.parse_args(argv)

    close = core.load_series(args.csv)
    pipe = core.load_pipeline(core.MODELO)  # força o base, não o ajustado

    print(f"Backtest do base em {args.windows} janelas...")
    m = core.backtest(pipe, close, context=args.context, horizon=args.horizon,
                      n_windows=args.windows)
    print(f"  base dir={m['acuracia']:.2%}  MAPE={m['mape']:.3%}")

    mlflow.set_tracking_uri(core.TRACKING)
    mlflow.set_experiment(EXPERIMENTO)
    with mlflow.start_run(run_name="base-zeroshot"):
        mlflow.log_params({"csv": args.csv, "alvo": "base", "steps": 0,
                           "context": args.context, "horizon": args.horizon,
                           "base": core.MODELO})
        # usa o prefixo ft_ para ficar na mesma coluna das runs de fine-tuning
        mlflow.log_metrics({"ft_dir": m["acuracia"], "ft_mape": m["mape"],
                            "mape_naive": m["mape_naive"]})
        # salva o base como artefato (permite restaurá-lo pelo MLflow)
        with tempfile.TemporaryDirectory() as tmp:
            pipe.inner_model.save_pretrained(tmp)
            mlflow.log_artifacts(tmp, artifact_path="model")

    print("Base registrado no MLflow (run 'base-zeroshot').")

if __name__ == "__main__": main(sys.argv[1:])