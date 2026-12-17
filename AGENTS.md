# CipherLM: agent rules (short on purpose; every line costs tokens)

**What:** encrypted (CKKS, GPU) inference of a small open-weight transformer. The server never sees plaintext.
**Where:** status → docs/STATUS.md · goals, threat model → docs/SPEC.md · tasks → docs/TASKS.md · papers → docs/related_work.md

## Session protocol
1. Read docs/STATUS.md only. Read just the current block of docs/TASKS.md (grep "## M<n>").
2. Do ONE task, then stop. Never start the next task or milestone on your own.
3. Test first (against NumPy / PyTorch / library reference), then implement, then run the test.
4. End: update docs/STATUS.md (max 10 lines) and commit as `M<n>: <what>`.

## Save tokens
- Search before reading: grep or line ranges. Never read whole large files, build/, results/, third_party/.
- Don't re-read files already in context. Don't restate the task. No recaps of unchanged work.
- Show diffs or changed functions, not whole files. For logs show the last 20 lines or the error line.
- Don't create extra docs, READMEs, or scripts unless the task says so.
- If a task needs more than ~5 files, stop and propose a split.

## No guessing (anti-hallucination)
- Never invent an API, flag, parameter, function, or paper. Verify first: grep headers/source, run `--help`, read the installed version. Cannot verify → write UNVERIFIED and ask.
- Facts about papers and others' numbers: only from docs/related_work.md. Otherwise say "unknown".
- Every result number must be printed by a command you ran this session, or read from results/raw/. Never estimate, round up, or recall from memory.
- Unsure about math or packing? Write a NumPy check before the code.
- Report real output. If a test fails or something is slower than baseline, say so.

## Crypto and security (hard rules)
- Never write your own RNG, noise sampling, parameter selection, or encryption. Use the library's 128-bit presets. Toy parameters must be named INSECURE_TOY in code, logs, and plots.
- Never commit keys, .env files, or model checkpoints. Generate test keys at test time.
- Custom code = server-side evaluation (kernels, packing, model plumbing) only.

## Ask the human first
New dependency or library switch · changing CKKS parameters, model, dataset, or tolerances · editing eval/ or tests/reference/ · starting M6 · anything that costs money.

## Commands (filled in M1)
build: wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/c/Computing/LLM-encryption/fhe && cmake --build build -j4'
test: wsl.exe -d Ubuntu-22.04 -- bash -lc 'mkdir -p /tmp/opencode && cd /mnt/c/Computing/LLM-encryption/third_party/FIDESlib/build && ./fideslib-test'
bench: wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /mnt/c/Computing/LLM-encryption && ./fhe/build/t1_3_toy && ./fhe/build/t1_4_probe'
