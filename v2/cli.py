"""
CLI única do pacote. O 1º argumento é a operação; o resto são seus argumentos.

    python -m v2 run                         app Streamlit (porta 8500)
    python -m v2 make  --interval 5m --start 2017-08-17
    python -m v2 tune  --csv ... --context 2048 --lr 1e-4 [--strides 1 3 12] [--full]
    python -m v2 bt    --csv ... --windows 3000
    python -m v2 panel --csv ... --horizon 12   baselines clássicos (Projeto 2)
    python -m v2 base  --csv ... --windows 300
    python -m v2 undo  [base|best|temp] [--run-name X] [--list]
    python -m v2 save  [best|base|temp]

Cada subcomando importa só o que precisa (ex.: `make` não carrega torch/chronos).
"""

from __future__ import annotations

import argparse
import os
import sys


def _add_tune(sp):
    p = sp.add_parser("tune", help="fine-tuning do Chronos (parte sempre do zero-shot)")
    p.add_argument("--csv", default="data/btc_1h_raw.csv")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2, help="weight decay (AdamW)")
    p.add_argument("--cut", type=float, default=1.0, help="clip da norma do gradiente")
    p.add_argument(
        "--strides",
        type=int,
        nargs="+",
        default=[1],
        help="deltas sorteados por janela (treino multi-escala)",
    )
    p.add_argument("--full", action="store_true", help="treina o modelo inteiro")
    p.add_argument("--out", default="models/chronos-btc")


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="v2", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sp = parser.add_subparsers(dest="op", required=True)

    sp.add_parser("run", help="app Streamlit").add_argument(
        "extra", nargs=argparse.REMAINDER, help="args extras p/ o streamlit"
    )

    pm = sp.add_parser("make", help="baixa candles da Binance")
    pm.add_argument("--asset", default="BTC", help="BTC, ETH, BNB, SOL, Sonic")
    pm.add_argument("--interval", default="5m")
    pm.add_argument("--start", help="YYYY-MM-DD (ignora --days)")
    pm.add_argument("--days", type=int, default=30)
    pm.add_argument("--out")

    _add_tune(sp)

    pb = sp.add_parser("bt", help="backtest direcional do modelo ativo")
    pb.add_argument("--csv", default="data/btc_5m_raw.csv")
    pb.add_argument("--context", type=int, default=256)
    pb.add_argument("--horizon", type=int, default=12)
    pb.add_argument("--windows", type=int, default=1000)

    pp = sp.add_parser("panel", help="painel de baselines clássicos (Ridge/ElasticNet/RF/GB)")
    pp.add_argument("--csv", default="data/btc_5m_raw.csv")
    pp.add_argument("--interval", default="1h", help="reamostra o OHLCV antes (Projeto usa 1h)")
    pp.add_argument("--horizon", type=int, default=12)
    pp.add_argument("--no-mlflow", action="store_true", help="não registra no MLflow")

    pba = sp.add_parser("base", help="registra o Chronos base no MLflow")
    pba.add_argument("--csv", default="data/btc_1h_raw.csv")
    pba.add_argument("--context", type=int, default=256)
    pba.add_argument("--horizon", type=int, default=12)
    pba.add_argument("--windows", type=int, default=300)

    pu = sp.add_parser("undo", help="restaura modelo (snapshot local ou MLflow)")
    pu.add_argument("snapshot", nargs="?", choices=["base", "best", "temp"])
    pu.add_argument("--run-name")
    pu.add_argument("--list", action="store_true")

    ps = sp.add_parser("save", help="salva o modelo ativo como snapshot local")
    ps.add_argument("snapshot", nargs="?", default="best", choices=["base", "best", "temp"])

    args = parser.parse_args(argv)

    if args.op == "run":
        # roda o Streamlit pelo CAMINHO do app (sem importar `app`): é o mesmo
        # caminho do `streamlit run`, então não há duplo-import nem auto-relaunch.
        from streamlit.web import cli as stcli

        app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
        stcli.main(
            [
                "run",
                app_path,
                "--server.port=8500",
                "--server.headless=true",
                "--server.runOnSave=true",
                *args.extra,
            ]
        )

    elif args.op == "make":
        from . import data

        symbol = data.ASSETS.get(args.asset, args.asset)
        out = args.out or data.csv_path(args.asset, args.interval)
        df = data.fetch_binance_klines(
            symbol=symbol, interval=args.interval, days=args.days, start=args.start
        )
        df.to_csv(out, index=True, index_label="timestamp")
        print(f"CSV salvo: {out} ({len(df):,} linhas)")

    elif args.op == "tune":
        from .training import finetune

        finetune(
            csv=args.csv,
            steps=args.steps,
            batch=args.batch,
            context=args.context,
            lr=args.lr,
            wd=args.wd,
            cut=args.cut,
            strides=args.strides,
            full=args.full,
            out=args.out,
        )

    elif args.op == "bt":
        from . import data, models

        close = data.load_series(args.csv)
        print(f"Carregado: {len(close):,} candles de {close.index[0]} a {close.index[-1]}")
        pipe = models.load_pipeline()
        print(
            f"Backtest com {args.windows} janelas (contexto={args.context}, "
            f"horizon={args.horizon})..."
        )
        m = models.backtest(
            pipe,
            close,
            context=args.context,
            horizon=args.horizon,
            n_windows=args.windows,
            progress=lambda p: print(f"  {p:.0%}", end="\r"),
        )
        print(f"\n\nJanelas            : {m['n']:,}")
        print(f"Direção real subiu : {m['subiu']:.2%}")
        print(f"Acurácia direcional: {m['acuracia']:.2%}")
        print(f"Acurácia baseline  : {m['baseline']:.2%}  (classe majoritária)")
        print(f"MAPE Chronos       : {m['mape']:.2%}")
        print(f"MAPE naive         : {m['mape_naive']:.2%}  (preço não muda)")

    elif args.op == "panel":
        from . import baselines, data

        df = data.load_ohlcv(args.csv)
        if args.interval and args.interval != data.interval_from_path(args.csv):
            df = data.resample_ohlcv(df, args.interval)
        print(f"Carregado: {len(df):,} velas ({args.interval}) de {df.index[0]} a {df.index[-1]}")
        res = baselines.run_panel(
            df,
            horizon=args.horizon,
            mlflow_uri=None if args.no_mlflow else "sqlite:///mlflow.db",
            progress=lambda p: print(f"  treinando {p:.0%}", end="\r"),
        )
        print("\n" + baselines.format_panel(res))

    elif args.op == "base":
        from .registry import log_base

        log_base(csv=args.csv, context=args.context, horizon=args.horizon, windows=args.windows)

    elif args.op == "undo":
        from . import registry

        if args.snapshot:
            registry.restore_snapshot(args.snapshot)
        elif args.list:
            registry.show_runs(registry.list_runs())
        else:
            registry.restore_run(args.run_name)

    elif args.op == "save":
        from .registry import save_snapshot

        save_snapshot(args.snapshot)
