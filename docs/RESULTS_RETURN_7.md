# CipherLM return 7

## P28b · Hoisted attention rotations

G1 passed. Hoisting was slower on the paired sample. The default remains upload and the conditional end-to-end timing is omitted.

| Mode | Examples | Matches | Max-absolute-logit-error |
| --- | --- | --- | --- |
| scalar | 20 | 20 | 7.140954494389007e-12 |
| hoist | 44 | 44 | 9.598222217022112e-11 |
| hoist | 100 | 100 | 9.598222217022112e-11 |

The first hoisted subset is the original prefix from b951d04. The remaining 56 examples used a new session with fresh keys. The prefix and continuation match p19_upload in sample order, seed, checkpoint, labels and plaintext logits. The pipeline uses NumPy seed 42 without replacement. G1 requires absolute error below 0.01 and at least 99% agreement.

### MEASURED GPU medians

Each observation sums the indicated rounds across both layers before taking the median. Same first examples in each mode, separate sessions. Clock and temperature are per-example samples. These runs do not isolate the effect of clock variation.

| Mode | N | R1-ms | R2-ms | Combined-ms | Min-MHz | Max-MHz | Peak-C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scalar | 20 | 1032.5950075 | 475.7763625 | 1502.2791175 | 2250 | 2565 | 70.2 |
| hoist | 20 | 1880.2577535 | 712.138434 | 2636.6994179999997 | 210 | 2550 | 74.4 |

### Rotation counts per layer from source

| Mode | Round | Rotations | Baby-rotations | Explicit-precomputations |
| --- | --- | --- | --- | --- |
| scalar | R1 | 1086 | 9 | 0 |
| scalar | R2 | 525 | 9 | 0 |
| hoist | R1 | 1086 | 9 | 1 |
| hoist | R2 | 525 | 9 | 1 |

Counts include packing, folding and expansion. Each shift counts once, including batched shifts. Explicit precomputations count calls to EvalFastRotationPrecompute. Internal work in EvalRotate is unmeasured. See fhe/r1.cpp make_baby, evaluate, evaluate_r2, run_proj, fold_scores and the transport loop. FIDESlib api/CryptoContext.cpp implements the precompute and vector EvalFastRotation overload.

### Interruption

Original exit status, stdout tail and native crash status are unknown. The retained WSL journal shows shutdown near the end of the session. No OOM or segfault match was found. See [diagnostics](BLOCKERS.md#p28b). No causal attribution.

Regenerate with python scripts/return7.py using results/raw/p28_scalar.jsonl, p28_hoist.jsonl and p19_upload.jsonl.
