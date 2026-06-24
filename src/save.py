"""
Salva o modelo ativo como um snapshot local (operação `save`).

    save best   -> copia models/chronos-btc -> models/chronos-best (padrão)
    save base   -> copia models/chronos-btc -> models/chronos-base
    save temp   -> copia models/chronos-btc -> models/chronos-temp (rascunho)

Útil para congelar o modelo atual antes que o próximo `tune` sobrescreva
models/chronos-btc. O `undo base|best|temp` restaura o snapshot depois.
"""

from __future__ import annotations

import argparse, os, shutil, sys

from . import core


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Salva o modelo ativo como snapshot local.")
    p.add_argument("snapshot", nargs="?", default="best", choices=["base", "best", "temp"],
                   help="nome do snapshot: models/chronos-<nome> (padrão: best)")
    args = p.parse_args(argv)

    src = core.FINETUNED                       # models/chronos-btc (modelo ativo)
    dst = f"models/chronos-{args.snapshot}"
    if not os.path.isdir(src):
        raise SystemExit(f"Nada para salvar: {src} não existe (rode `tune` antes).")
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    print(f"Snapshot salvo: {dst} (cópia de {src}).")


if __name__ == "__main__": main(sys.argv[1:])
