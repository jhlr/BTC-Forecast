"""
Versionamento de modelos: snapshots locais + MLflow num lugar só.

- `save_snapshot` / `restore_snapshot`: cópias locais em models/chronos-<nome>.
- `log_base`: registra o Chronos base (zero-shot) no MLflow (operação `base`).
- `restore_best` / `restore_run` / `list_runs`: restauram do MLflow (operação `undo`).
"""

from __future__ import annotations

import os
import shutil
import tempfile

import mlflow
import mlflow.artifacts

from . import data, models

TRACKING = "sqlite:///mlflow.db"  # store único do MLflow
EXPERIMENTO = "bitcoin-chronos"
ATIVO = models.FINETUNED  # models/chronos-btc (modelo em uso)


# --------------------------------------------------------------------------- #
# Snapshots locais
# --------------------------------------------------------------------------- #
def save_snapshot(nome: str = "best") -> str:
    """Copia o modelo ativo (models/chronos-btc) -> models/chronos-<nome>."""
    if not os.path.isdir(ATIVO):
        raise SystemExit(f"Nada para salvar: {ATIVO} não existe (rode `tune` antes).")
    dst = f"models/chronos-{nome}"
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(ATIVO, dst)
    print(f"Snapshot salvo: {dst} (cópia de {ATIVO}).")
    return dst


def restore_snapshot(nome: str) -> str:
    """Restaura models/chronos-<nome> -> modelo ativo (sem MLflow)."""
    src = f"models/chronos-{nome}"
    if not os.path.isdir(src):
        raise SystemExit(f"Snapshot não encontrado: {src}")
    shutil.rmtree(ATIVO, ignore_errors=True)
    shutil.copytree(src, ATIVO)
    print(f"Modelo ativo agora: {ATIVO} (cópia de {src}).")
    return ATIVO


# --------------------------------------------------------------------------- #
# MLflow
# --------------------------------------------------------------------------- #
def log_base(
    csv: str = "data/btc_1h_raw.csv", context: int = 256, horizon: int = 12, windows: int = 300
) -> dict:
    """Avalia o Chronos base e registra como run 'base-zeroshot' no MLflow."""
    close = data.load_series(csv)
    pipe = models.load_pipeline(models.MODELO)  # força o base, não o ajustado
    print(f"Backtest do base em {windows} janelas...")
    m = models.backtest(pipe, close, context=context, horizon=horizon, n_windows=windows)
    print(f"  base dir={m['acuracia']:.2%}  MAPE={m['mape']:.3%}")

    mlflow.set_tracking_uri(TRACKING)
    mlflow.set_experiment(EXPERIMENTO)
    with mlflow.start_run(run_name="base-zeroshot"):
        mlflow.log_params(
            {
                "csv": csv,
                "alvo": "base",
                "steps": 0,
                "context": context,
                "horizon": horizon,
                "base": models.MODELO,
            }
        )
        mlflow.log_metrics(
            {"ft_dir": m["acuracia"], "ft_mape": m["mape"], "mape_naive": m["mape_naive"]}
        )
        with tempfile.TemporaryDirectory() as tmp:
            pipe.inner_model.save_pretrained(tmp)
            mlflow.log_artifacts(tmp, artifact_path="model")
    print("Base registrado no MLflow (run 'base-zeroshot').")
    return m


def list_runs():
    """DataFrame das runs do experimento, ordenado por acurácia direcional (ft_dir)."""
    mlflow.set_tracking_uri(TRACKING)
    df = mlflow.search_runs(experiment_names=[EXPERIMENTO])
    if df.empty:
        raise SystemExit("Nenhuma run no MLflow. Rode `tune` / `base` antes.")
    return df.sort_values("metrics.ft_dir", ascending=False)


def show_runs(df) -> None:
    print(f"{'run':22} {'ft_dir':>8} {'ft_mape':>9} {'alvo':>6}  csv")
    for _, r in df.iterrows():
        print(
            f"{str(r['tags.mlflow.runName']):22} {r['metrics.ft_dir']:>8.2%} "
            f"{r['metrics.ft_mape']:>9.3%} {str(r['params.alvo']):>6}  {r['params.csv']}"
        )


def restore_run(run_name: str | None = None) -> str:
    """Restaura uma run do MLflow (a melhor por ft_dir se run_name=None) -> ativo."""
    df = list_runs()
    show_runs(df)
    if run_name:
        sel = df[df["tags.mlflow.runName"] == run_name]
        if sel.empty:
            raise SystemExit(f"Run '{run_name}' não encontrada.")
        run = sel.iloc[0]
    else:
        run = df.iloc[0]

    print(f"\nRestaurando '{run['tags.mlflow.runName']}' (ft_dir={run['metrics.ft_dir']:.2%})...")
    try:
        local = mlflow.artifacts.download_artifacts(run_id=run["run_id"], artifact_path="model")
    except Exception as e:
        # fallback: artifact_uri pode apontar p/ caminho antigo (pasta renomeada)
        cand = os.path.join("mlruns", "1", run["run_id"], "artifacts", "model")
        if not os.path.isdir(cand):
            raise SystemExit(f"Artefato não encontrado ({e}); também não há {cand}.")
        print(f"  (download falhou; usando cópia local em {cand})")
        local = cand
    shutil.rmtree(ATIVO, ignore_errors=True)
    shutil.copytree(local, ATIVO)
    print(f"Modelo ativo agora: {ATIVO} (reinicie o app para carregá-lo).")
    return ATIVO
