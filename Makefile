# CipherLM

.PHONY: build test bench reproduce

## build: compile client/server/eval code (TODO: fill in during M1)
build:
	@echo "TODO: build command not set yet (fill in during M1)"

## test: CPU checks with Python, NumPy, PyTorch and a C++17 compiler
test:
	python fhe/packing/t3_0_slot_sim.py --out fhe/build/test_slots.jsonl
	python fhe/packing/t3_0_slot_sim.py --t3-0b --out fhe/build/test_hoisted.jsonl
	python fhe/packing/t3_0_slot_sim.py --t3-0c --out fhe/build/test_cache.jsonl
	python tests/test_heads.py
	python tests/test_numpy.py
	python tests/test_session.py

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
