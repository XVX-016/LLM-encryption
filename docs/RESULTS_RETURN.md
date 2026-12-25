# CipherLM results return

<!-- current -->
> **Current default · P19 on RTX 4060 Laptop**
> 706/872 correct (80.963303%) on both paths, 872/872 matches, maximum logit error 1.49264e-10. Median local latency 2610.534 ms including embedding and classification. Device peak 8187.5 MiB.
> Setup 357,149,725 B once (357,148,547 B keys), then 10,496,890 B up + 2,633,070 B down = 13,129,960 B per inference. Cumulative payload covers setup at request 28. Source `results/raw/p19_memory.jsonl`.
> Earlier experiments below retain their original layouts and sample sizes. See [current results](RESULTS_RETURN_5.md).
<!-- /current -->

## 1. Summary

<!-- summary -->
CipherLM ran both BERT-Tiny layers on the laptop RTX 4060 with an OpenFHE CPU client and FIDESlib GPU server.
G1 and G2 passed. G3 passed for the measured processes. G4 passed as a conditional model. G5 passed from the archived logs.

- All 872 predictions matched. Both paths scored 706/872 (80.9633%). The fixed 100 had maximum logit error 2.236918983378189e-12.
- Each inference transferred 140,658,326 B up and 205,894,676 B down before setup overhead. Attention dominated traffic.
- One encrypted LayerNorm took 36.0629 ms median. Its refresh needed two tensors, so the one-tensor H1 estimate omits traffic.
<!-- /summary -->

### Single-session follow-up

The independent audit (p9.jsonl, scripts/audit9.py) checked the saved checkpoint SHA-256 `56fc3c8000ff4056f583680afe5379ce084b3ff6e3759127bc170dde39508f01` across the fixed and full runs. One process pair completed 872 inputs with 872 matching classes and maximum logit error 2.8752555891742304e-12. This supplements the original multi-session measurements below. Server peak RSS rose from 2363.203125 to 2638.328125 MiB. A leak is possible. The crash was avoided with one server OpenMP worker and a synchronization after serialization. A race is possible but unconfirmed. The original binary also passed a short retry. The vendor NTT failure remains unresolved on an unused ring.

## 2. Task status

Evidence names without extensions refer to results/raw/*.jsonl. P0.3 completed the investigation. The vendor failure remains unresolved. P8 identifies this report to avoid a self-referential hash.

<!-- tasks -->
| Task | Status | Local commit | Evidence |
| --- | --- | --- | --- |
| P0.1 | DONE | ca2e085 | docs/verification.md |
| P0.2 | DONE | e8592b9 | docs/verification.md |
| P0.3 | DONE | fe2b825, b774876 | p03,p03_vendor |
| P0.4 | DONE | fa9ba66 | p04 |
| P1.1 | DONE | 67c20f1 | docs/related_work.md |
| P1.2 | DONE | 694a61f | docs/related_work.md |
| P1.3 | DONE | 5aa6c7c | docs/DELTA_OPTIONS.md |
| P2.1 | DONE | fa076b8 | docs/SPEC.md |
| P2.2 | DONE | 9f8b267 | docs/TASKS.md |
| P3.1 | DONE | 6726a1b | r1,qk_heads |
| P3.2 | DONE | 3de2c24 | r2 |
| P3.3 | DONE | e05494b | r3 |
| P3.4 | DONE | b2b0284 | r4 |
| P3.5 | DONE | a4ef191 | layer1 |
| P4.1 | DONE | d2395f7 | p4_1 |
| P4.2 | DONE | f67e133 | p4_2 |
| P4.3 | DONE | decc25e | p4_3 |
| P4.4 | DONE | d89d80c | p4_4 |
| P5.1 | DONE | 2e771a3, 63f0ecd | p5_ln,p5_ranges |
| P5.2 | DONE | bf5fb91 | eval/cost_model.py |
| P6.1 | DONE | 4a3d1b6 | p6_1 |
| P6.2 | DONE | 900a55a | p6_2 |
| P7.1 | DONE | 7d31144 | scripts/stop_report.py |
| P7.2 | DONE | bf93a12 | README.md |
| P7.3 | DONE | d5088d0 | p7_3 |
| P8 | DONE | this report | docs/RESULTS_RETURN.md |
<!-- /tasks -->

## 3. Measured results

Standalone P3 values use the median across length-stratified inputs of each input's median after three warmups and twenty runs. Error and GPU memory are maxima. Layout lists rotations and levels charged inside the round. Client repacking uses no HE levels. R1 includes both heads and returns scores only. R2 retains V, so its chain spans three levels. Width denotes the FFN channels per ciphertext. Layer 1 uses its own weights and verified wide layer 0 outputs. Both layers pass the same thresholds. Wide FFN uses fewer rotations and less GPU time in each layer, with greater combined traffic.

The integrated profile uses mean per-input times on the P3 selection with fine-tuned weights. Local client I/O is the residual of combined read/decrypt and encrypt/write timers after crypto. GPU wall time includes synchronized evaluation. Local wall also includes waits and server serialization. Directional traffic counts serialized objects, excluding control signals. Network estimates add a 20 ms RTT per exchange to total bits divided by link rate. These are alternative link models. Published rows come from p6_2 and [the literature ledger](related_work.md). Unknown means no selected latency here.

<!-- measurements -->
| Layer | R | Width | Ring | dnum | Depth | Rot | Relin | Layout | Median-ms | MaxError | GPU-MiB | Up-B | Down-B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | - | 16384 | 1 | 2 | 961 | 126 | 124/0 | 386.254007 | 4.12612e-11 | 2175.5 | 787423 | 66217158 |
| 0 | 2 | - | 16384 | 2 | 2 | 84 | 63 | 1/0 | 84.162043 | 4.77141e-12 | 3199.5 | 66130407 | 525589 |
| 0 | 3 | 256 | 16384 | 1 | 1 | 33 | 0 | 0/0 | 33.762912 | 1.76303e-12 | 2173.5 | 525157 | 1050714 |
| 0 | 3 | 512 | 32768 | 1 | 1 | 21 | 0 | 0/0 | 19.484998 | 2.81224e-12 | 2181.5 | 1049445 | 1049645 |
| 0 | 4 | 256 | 16384 | 1 | 1 | 43 | 0 | 0/0 | 33.256494 | 2.49689e-12 | 2173.5 | 1050314 | 525357 |
| 0 | 4 | 512 | 32768 | 1 | 1 | 23 | 0 | 0/0 | 19.121499 | 2.69273e-12 | 2181.5 | 1049445 | 1049645 |
| 1 | 1 | - | 16384 | 1 | 2 | 961 | 126 | 124/0 | 390.115371 | 5.57137e-11 | 2175.5 | 787423 | 66217158 |
| 1 | 2 | - | 16384 | 2 | 2 | 84 | 63 | 1/0 | 81.204798 | 4.79045e-12 | 3199.5 | 66130407 | 525589 |
| 1 | 3 | 256 | 16384 | 1 | 1 | 33 | 0 | 0/0 | 34.781846 | 5.10259e-12 | 2173.5 | 525157 | 1050714 |
| 1 | 3 | 512 | 32768 | 1 | 1 | 21 | 0 | 0/0 | 20.359457 | 5.46607e-12 | 2181.5 | 1049445 | 1049645 |
| 1 | 4 | 256 | 16384 | 1 | 1 | 43 | 0 | 0/0 | 37.252017 | 4.94427e-12 | 2173.5 | 1050314 | 525357 |
| 1 | 4 | 512 | 32768 | 1 | 1 | 23 | 0 | 0/0 | 23.499466 | 4.52527e-12 | 2181.5 | 1049445 | 1049645 |

| Split | N | Same class | Max logit error | Torch correct | Hybrid correct | Accuracy each | Mean encoder ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed | 100 | 100 | 2.236918983378189e-12 | 84 | 84 | 84.000000% | 6454.498 |
| Full dev | 872 | 872 | 2.4056104330760775e-12 | 706 | 706 | 80.963303% | 7164.513 |

| Layer.round | Encrypt ms | Up B | GPU ms | Down B | Decrypt ms | Plain ms | Client I/O ms | MODELED 100 Mb/s ms | MODELED 1 Gb/s ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 4.984 | 1049689 | 691.160 | 99271746 | 485.269 | 0.815 | 849.821 | 8045.715 | 822.571 |
| 0.2 | 319.374 | 66130407 | 179.410 | 525589 | 3.654 | 7.784 | 46.682 | 5352.480 | 553.248 |
| 0.3 | 4.994 | 1049689 | 94.306 | 2100002 | 9.220 | 0.243 | 22.133 | 271.975 | 45.198 |
| 0.4 | 10.349 | 2099378 | 98.859 | 1050001 | 4.794 | 10.125 | 9.064 | 271.950 | 45.195 |
| 1.1 | 5.138 | 1049689 | 732.057 | 99271746 | 452.082 | 0.727 | 829.348 | 8045.715 | 822.571 |
| 1.2 | 313.134 | 66130407 | 191.599 | 525589 | 3.480 | 11.583 | 46.659 | 5352.480 | 553.248 |
| 1.3 | 5.092 | 1049689 | 95.070 | 2100002 | 8.687 | 0.206 | 20.930 | 271.975 | 45.198 |
| 1.4 | 10.063 | 2099378 | 100.038 | 1050001 | 8.802 | 8.607 | 8.837 | 271.950 | 45.195 |
| Total | 673.128 | 140658326 | 2182.498 | 205894676 | 975.989 | 40.089 | 1833.472 | 27884.240 | 2932.424 |

P4.4 mean encoder wall 6962.735 ms. Embeddings 0.193 ms and head 0.204 ms add to 6963.132 ms locally. Session setup transfers 357149725 B separately. Peak client/server RSS 380.000/2367.078 MiB. GPU peak 4255.5 MiB. Per-input GPU samples span 615 to 2250 MHz and reach 64.6 C.

P6.1 PyTorch torch.float32 forward latency was 1.59425 ms (median of batch-one medians, same fixed sample). Maximum difference from CPU float64 was 2.3319814090316804e-06. Inputs were GPU-resident. Synchronization included, tokenization excluded.

Independent square checks (p03) gave ring 16384 error 6.36435e-13, ring 32768 error 7.60281e-13. P0.4 measured 97.7236 ms for encoding and 23.7192 ms median for projection, with error 3.23297e-13.

| System | Hardware | Workload | Reported latency | Comparison |
| --- | --- | --- | --- | --- |
| [FIDESlib](https://arxiv.org/abs/2507.04775) | GPUs: NVIDIA RTX 4090 for main results | CKKS primitive | HMult 1.084 ms | NOT COMPARABLE: different hardware/workload |
| [Cheddar](https://arxiv.org/abs/2407.13055) | RTX 5090 | ResNet-20 | 0.72 s | NOT COMPARABLE: different hardware/workload |
| [Sylph](https://arxiv.org/abs/2601.18511) | 8 NVIDIA RTX PRO 6000 GPUs | Llama-3-8B | decode 18 s per output token | NOT COMPARABLE: different hardware/workload |
| [Perseus](https://eprint.iacr.org/2026/2735) | all Perseus measurements: one NVIDIA RTX PRO 6000 | Llama-3-8B | decode 7.8 s/token | NOT COMPARABLE: different hardware/workload |
| [Private and Verifiable Outsourcing](https://eprint.iacr.org/2026/1849) | two GCP VMs, each with 2× NVIDIA A100-80GB GPUs | Llama 2-70B | 5.21 s/token | NOT COMPARABLE: different hardware/workload |
| [POLARIS](https://eprint.iacr.org/2026/935) | 1× NVIDIA A100 GPU for all latency figures | BERT-Tiny | BERT-Tiny 18 s (24-token sequences) | NOT COMPARABLE: different hardware/workload |
| [Phantom](https://eprint.iacr.org/2023/049) | GPU with CUDA | GPU CKKS | unknown here | NOT COMPARABLE: different hardware/workload |
| [Terrazzo](https://eprint.iacr.org/2026/1870) | RTX 5090 |  BERT-base 128 tokens, one 256-input pass | 273.7 s | NOT COMPARABLE: different hardware/workload |
| [KeyMemRT](https://arxiv.org/abs/2601.18445) | CPU server: Intel Xeon Gold 6154, 72 cores, 512 GB RAM | memory study | unknown here | NOT COMPARABLE: different hardware/workload |
| [BXT](https://arxiv.org/abs/2609.04769) | simulated NVIDIA RTX A6000 | Logistic Regression and CNN | unknown here | NOT COMPARABLE: different hardware/workload |
| [Safhire](https://arxiv.org/abs/2509.01253) | CPU servers: (1) two AMD EPYC 7K62 CPUs | ResNet-20, assumed network, 1.25 MB/s, l=0 | Safhire 8-bit 175.2 s | NOT COMPARABLE: different hardware/workload |
| [THE-X](https://arxiv.org/pdf/2206.00216) | not stated | BERT-tiny | unknown here | NOT COMPARABLE: different hardware/workload |
| [THEMIS](https://opencryptology.org/2026/2264.pdf) | Intel Xeon Platinum 8473C, 52 cores, 104 threads | BERT-base, 12 layers, batch 256, length 128 | 400.06 s per input amortized | NOT COMPARABLE: different hardware/workload |
<!-- /measurements -->

## 4. Cost model

<!-- cost -->
|Variant|Rounds|Up B|Down B|GPU ms|Client ms|Peak GPU MiB|Accuracy|
|---|---|---|---|---|---|---|---|
|H0|8 M|140658326 M|205894676 M|2182.498 M|1689.602 M|4255.5 M|706/872 M|
|H1|13 E|54537249 E|13118497 E|1481.032 E|323.176 E|unknown|unknown|
|N single bootstrap|n/a|unknown|unknown|2577.53 M|unknown|8187.5 M|unknown|

M = MEASURED. E = MODELED. H0 uses P4.4 means including embedding and head on the client, excluding IPC, serialization and setup. Accuracy uses P4.3.

H1 uses T2.5's 13 segments and 12 refreshes. LayerNorm costs 9 levels and GELU 9. The P3 wide FFN and original attention medians sum to 1024.202 ms. Added work costs 456.831 ms using T1.9 depth-seven HMult 0.933208 ms and HRotate 0.726931 ms. Each of 5 normalizations uses 25 products and 14 rotations. Each layer adds 29 GELU products and 126 attention squares. This assumes one packed FFN tensor and fixed-shift square attention. Coefficient operations, additions, changes in packing and depth, setup and head costs are omitted.

The separate balanced Chebyshev LayerNorm probe measured 36.0629 ms versus 33.5072 ms for the BSGS proxy. Same polynomial, different evaluation schedule and dnum. The probe includes bias encoding and excludes refreshing two live tensors. Maximum errors were 3.0890845437170356e-12 against NumPy and 6.206558742505308e-07 against exact normalization (p5_ln).

Traffic uses T2.5 limb counts plus 869 B per object inferred from R3. One object per boundary ignores live state. Client crypto scales P4.4 times by directional bytes. Both estimates are optimistic. No H1 end-to-end execution or accuracy claim.

N uses T1.8, 4096 slots and [3, 3] budget, one bootstrap only, **lower bound, memory-pressure artifacts possible**. No inference total inferred.
<!-- /cost -->

## 5. Observations

### Logged facts

<!-- facts -->
- The two attention rounds per layer account for 96.3647% of traffic (p4_4.jsonl).
- 73 of 1280 module-token variances fell outside calibration intervals on pretrained inputs, including padding (p5_ranges.jsonl).
- There were 0 dev prediction disagreements (p4_3.jsonl).
<!-- /facts -->

### Interpretations

- Hypothesis. Packing fewer score diagonals into separate messages could improve end-to-end time on limited links.
- Hypothesis. A schedule that preserves several live tensors may erase part of H1's modeled traffic benefit.
- Hypothesis. Recalibrating approximations for the deployed checkpoint may reduce errors outside the fitted intervals.

## 6. Deviations and audit

- Literature and specification work followed the initial GPU milestones. The original attention stop was superseded after the user requested continuation. The fix scaled projections before the product and restored the reference scale. The unscaled control failed even though Q and K individually agreed. The exact low-level cause remains open.
- P3 uses pretrained inputs. P4 uses a regenerated best SST-2 checkpoint, selected on dev. Accuracy describes that validation set only. The CPU reference uses float64 and the GPU baseline uses FP32. The input limit remained 32. No model weights or keys were added to Git.
- T1.10 and slot capacity motivate small standalone rings for shallow circuits, a larger ring for single-object FFN and dnum two for retained V. Integration uses a single depth-three ring-16384 context and split FFN throughout to avoid context changes. Standalone timings cannot be summed to predict it.
- During part of P4.3 a low-priority CPU vendor build ran concurrently. P4.4 ran separately. GPU memory is sampled device usage. RSS is the process high-water mark for each native WSL process and excludes Windows Python. These are elapsed times, not CPU utilization. Clocks vary. No claim of thermal throttling.
- Local client and server use file-backed ciphertext IPC and socket notifications under one account. Setup includes public evaluation material. This experiment provides no operating-system isolation. Standalone numerical probes use local keys inside a test harness. Only the integrated path enforces the process split.
- H1 uses T2.5 approximations and omits unpriced work. The optional probe ran one in-range case with a balanced recurrence and a local refresh. I initially reused historical dnum four outside the approved range. That exploratory record is preserved and excluded from probe results. The corrected probe uses three. Historical T1.9 and T1.8 inputs retain their recorded parameters.
- Reviewed additions since the pre-handoff commit for thresholds, dependencies and crypto. No relaxed acceptance threshold, new project dependency or custom encryption, RNG, noise sampling or parameter selector identified. The vendor build fetched its existing test dependency. Model sampling uses NumPy. Result tables derive from logs. Literature, task metadata and design assumptions have separate provenance. No rental, push or license decision.

### Export review

<!-- audit -->
Archive bf93a12 contained 96 files. Pattern matches by category follow.
- home had 1 matches in docs/HANDOFF.md.
- mount had 13 matches in docs/HANDOFF.md, results/raw/t1_10.jsonl, results/raw/t1_10_stdout.txt, results/raw/t1_6.jsonl, results/raw/t1_9.jsonl, results/raw/t1_9_stdout.txt.
- user had 0 matches.
- names had 0 matches.
- credential had 0 matches.
<!-- /audit -->

The checks covered home and mount paths, Windows user paths, local account and author names, and common credential patterns. Findings only. This is a scoped scan, not a guarantee of absence. Review raw logs before publication.

## 7. Blockers and failures

See [commands and diagnostics](BLOCKERS.md). The initial vendor command failed with `bash: line 1: cd: third_party/FIDESlib/build: No such file or directory`. Offline configuration reported `Could not find a package configuration file provided by "OpenFHE" (requested version 1.6.1)`. Supplying the installed prefix and rebuilding reproduced `NTTtests.cu:1702: Failure` on params64_16, logN 16, L 29, dnum four. The independent checks cover different rings.

The earlier T3.2 log reported `failed_stage=correctness` with an empty error. The later scaled QK checks passed. P4.1 hit `TypeError: 'list_iterator' object is not callable` during conversion. Explicit tensor construction worked. P4.3 reported `*** stack smashing detected ***: terminated`, `R1 failure: IPC peer closed` and `RuntimeError: Pipeline stopped after 16 of 872 examples`. A rebuild hit `std_function.h:288:7: internal compiler error: Segmentation fault` and succeeded unchanged on retry. Validated prefix recovery with short sessions completed the split. The process abort remains a reliability issue.

## 8. Open decisions

- Choose the contribution framing from [the three options](DELTA_OPTIONS.md) covering consumer GPU measurements, cut points or packing.
- Select a project license and publication venue.
- GPU rental is ruled out. A larger-device comparison would require access at no cost.

## 9. UNVERIFIED

Root causes of the vendor mismatch, process abort, compiler crash and initial score failure. Exact invocation of the earlier local T3.2 run. Novelty relative to the search leads in related_work.md. H1 full feasibility, memory and accuracy. N full inference cost. Real network behavior, power mode, memory between samples, machine isolation and fresh installation on another host.

## 10. Suggested next steps

1. Diagnose the native process abort and reproduce long sessions under instrumentation.
2. Reduce attention message count and measure serialized bytes again.
3. Track all live ciphertexts across H1 boundaries and test the resulting schedule.
4. Validate approximation ranges on the fine-tuned checkpoint before measuring H1 accuracy.
5. Review the closest interactive GPU work before selecting a contribution sentence.
