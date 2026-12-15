# TASKS (one task per session; each block has an acceptance check. Do not start block N+1 until the human says go.)

## M0 Literature and gap check (human-led)
- T0.1 Fill docs/related_work.md for the seed papers using fetched pages only (what is encrypted, model size, hardware, latency with units, stated limitations; "not stated" if absent).
- T0.2 Check which GPU CKKS libraries build today (license, CUDA version, OpenFHE interop). Report facts from repos, not memory.
- T0.3 HUMAN: write the one-sentence delta; pick backend and hardware.
Accept: delta sentence approved.

## M1 Environment and toy computation
- T1.1 Provision GPU box; record versions in docs/ENV.md.
- T1.2 Build OpenFHE + chosen GPU backend; their own tests pass. Fill the Commands section of AGENTS.md.
- T1.3 Encrypt a vector, compute dot product + a polynomial on GPU, decrypt; compare with NumPy; log error and latency.
Accept: CPU and GPU paths match NumPy within tolerance; one JSONL record each.

## M2 Plaintext model and FHE-friendly variant
- T2.1 Pick model + dataset with the human; train; log baseline accuracy.
- T2.2 Replace GELU, softmax, LayerNorm with polynomial/iterative approximations in plain PyTorch.
- T2.3 Fine-tune; record per-layer activation ranges (needed for approximation intervals).
- T2.4 Export weights.
Accept: G2 holds; range table saved.

## M3 Encrypted linear algebra
- T3.1 Document the packing scheme (e.g. diagonal / baby-step giant-step) in fhe/packing/.
- T3.2 Plaintext-weight x ciphertext matmul on GPU; manage rotation keys.
- T3.3 Tests vs NumPy on the model's real shapes; log latency, rotation count, memory.
Accept: error within tolerance on all shapes.

## M4 Encrypted nonlinear layers
- T4.1 Softmax, GELU, LayerNorm on ciphertexts using M2 intervals.
- T4.2 Depth budget table; error vs input range (at, near, beyond interval ends).
- T4.3 Decide whether bootstrapping is needed; log its cost separately.
Accept: per-op error curves and depth table saved.

## M5 End-to-end inference
- T5.1 One encrypted transformer block vs plaintext block.
- T5.2 Full model + classification head; run G1 on 100 inputs; latency breakdown by op.
Accept: G1 passes; breakdown shows dominant ops.

## M6 Contribution kernel (BLOCKED until the M0 delta is approved)
Candidates (suggestions, unverified as gaps): fused rotate-multiply-accumulate in matmul; fused polynomial-evaluation kernel for softmax/GELU; hoisted or batched rotations.
- T6.1 Nsight profile; list top 3 bottlenecks.
- T6.2 Reference test from the stock op, then the kernel.
- T6.3 Roofline / memory-throughput before and after.
Accept: results match reference; speedup measured on the same machine vs baseline; profile explains it.

## M7 Benchmarks and ablations
- T7.1 eval/run_bench.py: baseline vs contribution across sizes. T7.2 Ablations. T7.3 `make reproduce` from a clean clone.
Accept: G3, G4, G5.

## M8 Paper and release
- T8.1 Human writes claims; agent drafts structure and formats tables from results/raw/. T8.2 README + pinned env.
Accept: a stranger reproduces the headline table.
