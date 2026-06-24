"""
Ponto de entrada por operação. O 1º argumento é sempre a operação:

	run         -> app Streamlit (visualização + previsão ao vivo)
	tune        -> fine-tuning do Chronos (salva em models/chronos-btc)
	make        -> baixa candles do BTC na Binance e salva em data/
	undo        -> reverte para o melhor modelo do MLflow
	undo base|best|temp -> restaura o snapshot local models/chronos-<nome>
	save best|base|temp -> salva o modelo ativo em models/chronos-<nome>
	base        -> registra o Chronos base (zero-shot) no MLflow
	bt          -> backtest direcional do modelo ativo

Os demais argumentos são repassados para a operação, ex.:

	python -m src make --interval 1h --days 365
	python -m src tune --csv data/btc_5m_raw.csv --steps 500
	python -m src undo best
	python -m src save best
"""

from __future__ import annotations

import sys


def main() -> None:
	if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
		print(__doc__)
		raise SystemExit(0 if len(sys.argv) >= 2 else 2)

	op, resto = sys.argv[1], sys.argv[2:]

	# cada operação importa seu stack só quando é de fato chamada
	match op:
		case "run":
			from .app import main as fn
		case "tune":
			from .finetune import main as fn
		case "make":
			from .make_data import main as fn
		case "undo":
			from .revert import main as fn
		case "save":
			from .save import main as fn
		case "base":
			from .log_base import main as fn
		case "bt", "backtest":
			from .core import main as fn
		case "signal":
			from .signal import main as fn
		case _:
			print(f"Operação desconhecida: {op!r}\n")
			print(__doc__)
			raise SystemExit(2)
	fn(resto)


if __name__ == "__main__": main()
