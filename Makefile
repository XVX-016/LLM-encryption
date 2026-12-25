# CipherLM. Targets are TODO until M1 fills in the real commands (do not guess).

.PHONY: build test bench reproduce

## build: compile client/server/eval code (TODO: fill in during M1)
build:
	@echo "TODO: build command not set yet (fill in during M1)"

## test: run tests/ against NumPy / PyTorch / library reference
test:
	@echo "TODO: test command not set yet (fill in during M1)"

## bench: run the latency benchmark and write results/raw/<date>.jsonl
bench:
	@echo "TODO: bench command not set yet (fill in during M1)"

## reproduce: rebuild every table and plot from results/raw/
reproduce:
	python3 scripts/stop_report.py
	python3 scripts/return2.py
	python3 scripts/return3.py
	python3 scripts/return4.py
	python3 scripts/return5.py
