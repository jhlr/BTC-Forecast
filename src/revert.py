"""
Restaura (reverte) um modelo Chronos (operação `undo`).

    undo base | best   -> restaura o snapshot local models/chronos-<nome>
    undo               -> melhor run do MLflow (por ft_dir)
    undo --run-name X  -> uma run específica do MLflow
    undo --list        -> só mostra o ranking

Em todos os casos copia o modelo para models/chronos-btc — o que core / app usam.
"""

from __future__ import annotations

import argparse, os, shutil, sys

import mlflow
import mlflow.artifacts

from . import core
from .finetune import EXPERIMENTO


def runs_df():
    mlflow.set_tracking_uri(core.TRACKING)
    df = mlflow.search_runs(experiment_names=[EXPERIMENTO])
    if df.empty:
        raise SystemExit("Nenhuma run no MLflow. Rode `tune` / `base` antes.")
    return df.sort_values("metrics.ft_dir", ascending=False)


def show(df) -> None:
    print(f"{'run':22} {'ft_dir':>8} {'ft_mape':>9} {'alvo':>6}  csv")
    for _, r in df.iterrows():
        print(f"{str(r['tags.mlflow.runName']):22} {r['metrics.ft_dir']:>8.2%} "
              f"{r['metrics.ft_mape']:>9.3%} {str(r['params.alvo']):>6}  {r['params.csv']}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Reverte o modelo ativo (snapshot local ou MLflow).")
    p.add_argument("snapshot", nargs="?", choices=["base", "best", "temp"],
                   help="restaura o snapshot local models/chronos-<nome> (sem isso, usa o MLflow)")
    p.add_argument("--run-name", help="restaura uma run específica do MLflow (padrão: a melhor)")
    p.add_argument("--list", action="store_true", help="só lista o ranking do MLflow")
    p.add_argument("--out", default=core.FINETUNED)
    args = p.parse_args(argv)

    # atalho local: copia models/chronos-<base|best> -> modelo ativo (sem MLflow)
    if args.snapshot:
        src = f"models/chronos-{args.snapshot}"
        if not os.path.isdir(src):
            raise SystemExit(f"Snapshot não encontrado: {src}")
        shutil.rmtree(args.out, ignore_errors=True)
        shutil.copytree(src, args.out)
        print(f"Modelo ativo agora: {args.out} (cópia de {src}).")
        return

    df = runs_df()
    show(df)
    if args.list:
        return

    if args.run_name:
        sel = df[df["tags.mlflow.runName"] == args.run_name]
        if sel.empty:
            raise SystemExit(f"Run '{args.run_name}' não encontrada.")
        run = sel.iloc[0]
    else:
        run = df.iloc[0]

    print(f"\nRestaurando '{run['tags.mlflow.runName']}' "
          f"(ft_dir={run['metrics.ft_dir']:.2%})...")
    try:
        local = mlflow.artifacts.download_artifacts(run_id=run["run_id"],
                                                    artifact_path="model")
    except Exception as e:
        # fallback: artifact_uri pode apontar p/ caminho antigo (ex.: pasta
        # renomeada). Procura o model/ no mlruns local pelo run_id.
        cand = os.path.join("mlruns", "1", run["run_id"], "artifacts", "model")
        if not os.path.isdir(cand):
            raise SystemExit(f"Artefato não encontrado ({e}); também não há {cand}.")
        print(f"  (download falhou; usando cópia local em {cand})")
        local = cand
    shutil.rmtree(args.out, ignore_errors=True)
    shutil.copytree(local, args.out)
    print(f"Modelo ativo agora: {args.out} (reinicie o app para carregá-lo).")

if __name__ == "__main__": main(sys.argv[1:])