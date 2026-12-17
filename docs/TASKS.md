# TASKS (one task per session; each block has an acceptance check. Do not start block N+1 until the human says go.)

## M0 Literature and gap check (human-led)
- T0.1 Fill docs/related_work.md for the seed papers using fetched pages only (what is encrypted, model size, hardware, latency with units, stated limitations; "not stated" if absent).
- T0.2 Check which GPU CKKS libraries build today (license, CUDA version, OpenFHE interop). Report facts from repos, not memory.
- T0.3 HUMAN: write the one-sentence delta; pick backend and hardware.
Accept: delta sentence approved.

## M1 Environment and toy computation
- T1.1 [GPU] Provision GPU box; record versions in docs/ENV.md.
- T1.2 [GPU] Build OpenFHE + chosen GPU backend; their own tests pass. Fill the Commands section of AGENTS.md.
- T1.3 [GPU] Encrypt a vector, compute dot product + a polynomial on GPU, decrypt; compare with NumPy; log error and latency.
- T1.4 [GPU] Memory probe: measure peak GPU memory and time for context init, keygen with relinearization key, N rotation keys, one HMult, one HRotate, at FIDESlib's default parameter set. Accept: table of measured values in results/raw/, no estimates.
Accept: CPU and GPU paths match NumPy within tolerance; one JSONL record each.

## M2 Plaintext model and FHE-friendly variant
- T2.1 [CPU-OK] Pick model + dataset with the human; train; log baseline accuracy.
- T2.2 [CPU-OK] Replace GELU, softmax, LayerNorm with polynomial/iterative approximations in plain PyTorch.
- T2.3 [CPU-OK] Fine-tune; record per-layer activation ranges (needed for approximation intervals).
- T2.4 [CPU-OK] Export weights.
Accept: G2 holds; range table saved.

## M3 Encrypted linear algebra
- T3.1 [CPU-OK] Document the packing scheme (e.g. diagonal / baby-step giant-step) in fhe/packing/.
- T3.2 [GPU] Plaintext-weight x ciphertext matmul on GPU; manage rotation keys.
- T3.3 [GPU] Tests vs NumPy on the model's real shapes; log latency, rotation count, memory.
Accept: error within tolerance on all shapes.

## M4 Encrypted nonlinear layers
- T4.1 [GPU] Softmax, GELU, LayerNorm on ciphertexts using M2 intervals.
- T4.2 [CPU-OK] Depth budget table; error vs input range (at, near, beyond interval ends).
- T4.3 [GPU] Decide whether bootstrapping is needed; log its cost separately.
Accept: per-op error curves and depth table saved.

## M5 End-to-end inference
- T5.1 [GPU] One encrypted transformer block vs plaintext block.
- T5.2 [GPU] Full model + classification head; run G1 on 100 inputs; latency breakdown by op.
Accept: G1 passes; breakdown shows dominant ops.

## M6 Contribution kernel (BLOCKED until the M0 delta is approved)
Candidates (suggestions, unverified as gaps): fused rotate-multiply-accumulate in matmul; fused polynomial-evaluation kernel for softmax/GELU; hoisted or batched rotations.
- T6.1 [GPU] Nsight profile; list top 3 bottlenecks.
- T6.2 [GPU] Reference test from the stock op, then the kernel.
- T6.3 [GPU] Roofline / memory-throughput before and after.
Accept: results match reference; speedup measured on the same machine vs baseline; profile explains it.

## M7 Benchmarks and ablations
- T7.1 [GPU] eval/run_bench.py: baseline vs contribution across sizes.
- T7.2 [GPU] Ablations.
- T7.3 [GPU] `make reproduce` from a clean clone.
Accept: G3, G4, G5.

## M8 Paper and release
- T8.1 [CPU-OK] Human writes claims; agent drafts structure and formats tables from results/raw/.
- T8.2 [CPU-OK] README + pinned env.
Accept: a stranger reproduces the headline table.
