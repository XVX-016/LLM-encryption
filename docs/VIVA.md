# CipherLM viva notes

### 1. Which adversary does this protect against?

The server follows the protocol and sees ciphertexts, public weights, evaluation material, shapes and traffic. A malicious host, a corrupted client and side channels are outside the [threat model](SPEC.md).

### 2. How do we know the server did not load a secret key?

The [P9 trace](../results/raw/p9.jsonl) on index 203 observed 28 server tasks with setup reads context, context.dev, mult, public, rot. The [audit](RESULTS_RETURN_2.md) checked fork order and paths. This was a historical sample under one OS account. Isolation against a hostile host is UNVERIFIED.

### 3. Is this end-to-end server-only encrypted inference?

No. Across 8 exchanges the client sees intermediate outputs and applies softmax, GELU, residuals and normalization. It also runs embeddings and the classifier. See [execution plan](SPEC.md) and [timings](paper/latency.md).

### 4. Can the client identify the expansion weights?

With public bias, four examples gave relative errors L0 2.732e-10, L1 3.559e-11. Fitting the intercept at 80 gave L0 0.1108, L1 0.09365 with rank 128/129. Low prediction error alone does not identify unique coefficients. [P16](paper/weights.md)

### 5. What about contraction weights?

The fitted design reached rank 513/513 at 17 examples in both layers, versus 512 at 16. Relative errors at 17 were L0 4.351e-10, L1 3.033e-11. This is a tested prefix of public data, not a universal sample bound. [P16](paper/weights.md)

### 6. Were the same weights and inputs used for the two accuracy numbers?

Each record pairs reference and hybrid logits. The logged SHA-256 is `56fc3c8000ff4056f583680afe5379ce084b3ff6e3759127bc170dde39508f01`. All 872 indices matched the [earlier run](../results/raw/p19_full.jsonl) in checkpoint, labels and reference logits. [Current log](../results/raw/p19_memory.jsonl)

### 7. Could equal accuracy hide disagreements?

The [paired run](../results/raw/p19_memory.jsonl) had 706 correct on each path, zero class changes and maximum absolute logit difference 1.4926426761263656e-10. Generalization beyond SST-2 development data is UNVERIFIED.

### 8. Where did the byte reduction come from?

On paired inputs, packing and level reduction, score folding and probability packing moved total MB through 346.55 → 175.94 → 143.29 → 13.13. [Chart](paper/traffic.svg), [P13](RESULTS_RETURN_3.md), [P19](RESULTS_RETURN_4.md).

### 9. What does a single fresh request really transfer?

Setup plus one payload is 370,279,685 B. Rotation keys alone cost 352,426,515 B. Payload overtakes setup at 28 requests with session reuse. [P19](../results/raw/p19_memory.jsonl)

### 10. Why not run locally?

On fixed inputs median CPU and GPU times were 0.980075 and 1.59425 ms. P19 took 2472.870 ms before network delay. No local speed advantage was measured. [Cost](paper/cost.md)

### 11. Does smaller traffic imply a faster server?

The [paired P20 table](RESULTS_RETURN_4.md) records higher mean GPU evaluation for P19 than P13 despite lower traffic. The server expands probability diagonals. Real network latency is UNVERIFIED.

### 12. Does this fit below 6 GiB?

The [full trace](paper/vram.svg) reached 8187.5 MiB device-wide. The [quiet-start replay](../results/raw/p24.csv) reached 3615.5 MiB. The pool excludes other allocations. A guaranteed device ceiling is UNVERIFIED.

### 13. Did the stability workaround resolve the native crash?

The [full run](../results/raw/p19_memory.jsonl) used one process pair with one server OpenMP worker and synchronization after serialization. The earlier crash cause and a permanent fix are UNVERIFIED. The unused vendor NTT discrepancy remains open. [Blockers](BLOCKERS.md)

### 14. Is the result faster than EncFormer?

NOT COMPARABLE. [EncFormer Table VIII](related_work.md) covers BERT-base at 128 tokens on A100 with network estimates and MPC nonlinearities. Here the client runs plaintext nonlinearities at 32 tokens. [Systems table](paper/comparison.md)

### 15. Does THE-X establish an accuracy or performance advantage?

NOT COMPARABLE. [THE-X Table 1](related_work.md) reports 82.45% baseline and 82.11% HE SST-2 with approximations. Here both paths use the same saved classifier with client nonlinearities. Matched checkpoints, traffic and latency are UNVERIFIED.
