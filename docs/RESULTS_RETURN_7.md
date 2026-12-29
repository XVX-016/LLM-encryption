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

| Mode | Round | Rotations | Baby-rotations | Precompute-API-calls | Baby-ModUp | Total-rotation-ModUp |
| --- | --- | --- | --- | --- | --- | --- |
| scalar | R1 | 1086 | 9 | 0 | 9 | 1086 |
| scalar | R2 | 525 | 9 | 0 | 9 | 525 |
| hoist | R1 | 1086 | 9 | 1 | 1 | 1078 |
| hoist | R2 | 525 | 9 | 1 | 1 | 517 |

Counts include packing, folding and expansion. Each shift counts once. See fhe/r1.cpp make_baby, evaluate, evaluate_r2, run_proj, fold_scores and the transport loop. In pinned FIDESlib api/CryptoContext.cpp, EvalFastRotationPrecompute returns nullptr on GPU. The vector EvalFastRotation calls rotate_hoisted. In src/CKKS/Ciphertext.cpp, rotate performs modup per shift while rotate_hoisted on one GPU performs modupInto once for the batch. ModUp counts are source-derived rotation precomputations, not kernel measurements.

### Interruption

Original exit status, stdout tail and native crash status are unknown. The retained WSL journal shows shutdown near the end of the session. No OOM or segfault match was found. See [diagnostics](BLOCKERS.md#p28b). No causal attribution.

Regenerate with python scripts/return7.py using results/raw/p28_scalar.jsonl, p28_hoist.jsonl and p19_upload.jsonl.

## P29 · Fresh Ubuntu installation

**README alone blocked.** In a new ubuntu:22.04 container with git archive b951d04, make, python, python3 and cmake were missing. Installing Make and Python was sufficient for make reproduce. The compiler, CUDA toolkit, vendor source, patched OpenFHE, FIDESlib, client packages, cached inputs and trained checkpoint were absent. GPU access requires container passthrough. The README does not give a phase replay command. The archived replay files occupy its output paths. The old Python launcher requires wsl.exe even inside Linux. See [diagnostics](BLOCKERS.md#p29).

**After provisioning.** Both the historical and patched r1 targets built. The full installer exited successfully. The make reproduce target and patched phase replay passed. The clean GPU image was nvidia/cuda:12.4.1-devel-ubuntu22.04 (sha256:da6791294b0b04d7e65d87b7451d6f2390b4d36225ab0701ee7dfec5769829f5) with --gpus all. Run bash scripts/install.sh from an LF archive at its root as container root. The tables argument runs only reproduction. The script installs build-essential, git, certificates and pip, checks out the pinned FIDESlib and OpenFHE sources including submodules, applies the FIDESlib reference patch, builds static OpenFHE and the SM 89 vendor and project targets, and installs the CPU test dependencies. The Linux launcher now invokes the binary directly. Windows retains WSL.

For bash scripts/install.sh replay, provide the README caches for BERT-Tiny and GLUE SST-2, dereferencing Windows links. Preserve the model refs/main file and config.json, vocab.txt and pytorch_model.bin under its snapshot. Set HF_HUB_CACHE for a custom Hub directory. The script trains offline if best.pt is absent and runs python model/pipeline.py --transport phase from a new working directory. This test used a fresh output directory and a checkpoint trained inside the clean container.

Ubuntu 22.04.4 LTS, driver 621.47, Cuda compilation tools, release 12.4, V12.4.131, GCC 11.4.0, Python 3.10.12. cmake 4.4.0, torch 2.6.0+cu124, numpy 2.2.6, datasets 5.0.1, transformers 5.15.0, huggingface_hub 1.33.0. FIDESlib ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad, OpenFHE b59e1f291965f14fbee5172cd83a20f5b856204f. See [versions](../results/raw/p29.jsonl) for apt versions, dataset and model revisions. The log records the installed Python package set. Apt and transitive dependencies may drift.

The test used a Git archive plus installer and launcher changes. The build and training stages ran partly in parallel. The patched executable built in a separate directory within the same clean container. CPU packing and masked attention tests passed. The phase replay checked a newly trained checkpoint (d1028bef710db44e7c36f78b7313fd0ab698184405b591a1166c4d3ff9f2590a) against its own PyTorch reference. Its digest differs from P19. Vendor compilation ran concurrently, so this replay is for correctness only.

| Run | N | Matches | Max-abs-error | Min-MHz | Max-MHz | Peak-C |
| --- | --- | --- | --- | --- | --- | --- |
| p29_replay | 40 | 40 | 1.1790345089135457e-10 | 210 | 2550 | 74.9 |

## P30 · MODELED network latency

![P19 latency by link and session length](paper/network.svg)

All times below are milliseconds per inference. Warm includes the measured local median of 2610.533524 ms across 872 p19_memory examples (embedding, encoder IPC and classifier), plus 8 sequential RTTs and 13,129,960 B of bidirectional payload. The N columns add one setup RTT and 357,149,725 B divided across N requests.

| Mbit/s | RTT-ms | Warm | N=1 | N=28 | N=872 |
| --- | --- | --- | --- | --- | --- |
| 10 | 10 | 13194.502 | 298924.282 | 23399.137 | 13522.173 |
| 10 | 50 | 13514.502 | 299284.282 | 23720.565 | 13842.219 |
| 10 | 100 | 13914.502 | 299734.282 | 24122.351 | 14242.277 |
| 100 | 10 | 3740.930 | 32322.908 | 4761.715 | 3773.708 |
| 100 | 50 | 4060.930 | 32682.908 | 5083.144 | 4093.754 |
| 100 | 100 | 4460.930 | 33132.908 | 5484.930 | 4493.811 |
| 1000 | 10 | 2795.573 | 5662.771 | 2897.973 | 2798.861 |
| 1000 | 50 | 3115.573 | 6022.771 | 3219.402 | 3118.907 |
| 1000 | 100 | 3515.573 | 6472.771 | 3621.187 | 3518.964 |

For rate R in decimal Mbit/s, B bytes take 8B/(1000R) ms. Assume symmetric links, serialized transfers and no overlap. The extra setup RTT is an assumption. Local file IPC remains included. Tokenization, setup computation including key generation, framing, retransmissions and queueing are excluded. No remote link was measured.

## P31 · Claims audit

[Sentence and table inventory](claims.csv) lists 1024 SUPPORTED and 218 UNVERIFIED entries. File and line locate each statement. The inventory includes prose fragments, directions and complete data rows for context, so the totals are entries rather than distinct research claims. Evidence means a supporting source, log or calculation was identified. UNVERIFIED also covers hypotheses, historical process details and instructions without supporting records. The audit covers README, the local return reports through this report's technical sections, and docs/paper/CAPTIONS.md. Commands in fenced blocks and the audit itself are excluded. Re-run python scripts/claims.py with the local sixth report and the FIDESlib checkout including its OpenFHE submodule to reproduce the full inventory.

The follow-up review covered all 216 entries marked `needs source review` in commit a679f79. It found support for 113 and left 103 unverified, including 20 recommendations or pending decisions. The `review` column gives the scope of each finding or the missing evidence. Historical incident notes document what was reported at the time. They do not establish the cause.

- **Memory drift.** Return 4 attributes part of the drift to two defects. The combined patch changed several things at once, so the measurements cannot isolate their effects.
- **Profiling.** The local kernel trace reproduced the P21 counts and durations for all 16 symbols. The recorded summary does not establish why the earlier Nsight export failed.

- **Corrected comparison.** Return 4 line 101 now distinguishes plaintext and hybrid logits. Against p10_base, the plaintext logits match on all 100 inputs for each of p10_both, p13_fold and p19_upload. None of the corresponding hybrid logit pairs is exactly equal across those comparisons. All class and error checks pass.
- Speedup mentions disclaim comparisons. Uses of “first” describe ordering. No first-of-kind or blanket 8 GB fit claim was found. The device-wide high of 8187.5 MiB is a sampled observation. Memory attribution and portability remain open.
- The clean reproduction matched the README, first five returns and paper captions after line-ending normalization. Original claims were left intact.

## P32 · Local release review

The source ZIP uses git -c core.autocrlf=false archive with the CipherLM/ prefix. The public candidate strips the absolute workspace prefix from diagnostic strings in results/raw/t1_10.jsonl, t1_10_stdout.txt, t1_6.jsonl, t1_9.jsonl and t1_9_stdout.txt. Only exported copies change. Retain t1_9.jsonl because eval/cost_model.py reads it. The path scan covers WSL mounts, user home paths and Windows workspace paths. It cannot establish absence of sensitive content.

The original P32 archive included viva notes, which have since been removed. Other review material includes docs/DELTA_OPTIONS.md, BLOCKERS.md, verification.md, claims.csv and the return reports with historical commit references. These are linked evidence or review records. AGENTS.md, status, prompts, handoff, task list, local environment notes and the unfinished sixth report are outside the archive. The audit retains excerpts of the sixth report.

The original archive predates the [MIT License](../LICENSE) for CipherLM. Vendor code, caches, model checkpoints and keys are outside the export. No publication command is part of the export.
