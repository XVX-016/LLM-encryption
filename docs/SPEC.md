# SPEC (read only when you need goals, threat model, or layout)

## Goal
Client encrypts input with CKKS. Server runs a small open-weight transformer (BERT-tiny/mini class) on ciphertexts on GPU. Client decrypts.
Contribution (fixed at M0, human approves): "Existing work does A but not B. We do B on hardware H vs baseline X."

## Success criteria (values marked (p) are proposals; human confirms in M2)
- G1 Correctness: encrypted logits within max abs error 1e-2 (p) of the plaintext FHE-friendly model on 100 inputs; same predicted class on >= 99% (p).
- G2 Model quality: FHE-friendly model loses <= 2 accuracy points (p) vs original.
- G3 Baseline: reproducible latency of the stock GPU CKKS library on this model, on named hardware.
- G4 Contribution: one custom kernel/fused op beating the stock baseline op, with ablations.
- G5 Reproducibility: `make reproduce` rebuilds every table and plot from results/raw/.

## Non-goals
No new crypto scheme or proof. No 7B-class model. No multi-party or verifiable inference. No production-security claims.

## Threat model
Semi-honest server. Client holds the secret key; server holds ciphertexts, public evaluation keys, and plaintext (open) weights. Side channels and malicious servers are out of scope; state this in the paper.

## Stack (UNVERIFIED until M0 and M1 confirm it builds)
- Client CKKS + CPU reference: OpenFHE
- Server GPU CKKS: FIDESlib (primary candidate); baselines: Phantom, Cheddar (check Cheddar's code availability first)
- Model: PyTorch + Hugging Face. Kernels: CUDA C++. Profiling: Nsight Systems / Compute.

## Layout
model/ (train, fhe_friendly, export) · fhe/ (client, server, packing, nonlinear, params) · kernels/ (M6 only)
eval/ and tests/reference/ (human-approved edits only) · tests/ · results/raw/*.jsonl · docs/

## Result log (one JSON line per run in results/raw/<date>.jsonl)
Fields: git_commit, milestone, task, gpu, cuda, library+commit, params (N, levels, scale_bits, security), input_shape, metric, value, std, n_runs (>=20 after warmup), max_abs_err, notes.
