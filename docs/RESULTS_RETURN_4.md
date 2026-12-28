# CipherLM return 4 | Memory and probability uploads

<!-- current -->
> **Current default · P19 on RTX 4060 Laptop**
> 706/872 correct (80.963303%) on both paths, 872/872 matches, maximum logit error 1.49264e-10. Median local latency 2610.534 ms including embedding and classification. Device peak 8187.5 MiB.
> Setup 357,149,725 B once (357,148,547 B keys), then 10,496,890 B up + 2,633,070 B down = 13,129,960 B per inference. Cumulative payload covers setup at request 28. Source `results/raw/p19_memory.jsonl`.
> Earlier experiments below retain their original layouts and sample sizes. See [current results](RESULTS_RETURN_5.md).
<!-- /current -->

## 1. Summary

P19 is now the default for ordinary inference. On the RTX 4060 Laptop it matched all 872 plaintext predictions in one session. Both paths scored 706/872 (80.963303%).
The earlier P18 folded path matched all 872 SST-2 predictions across two sessions. Both paths scored 706/872.
Server RSS growth flattened. The P18 device peak was 6238.14453125 MiB, above the 6 GiB target.
The probability upload variant passed G1 with 100 matches. Traffic fell from 143,291,396 to 13,129,960 B per inference (90.84% less).
CUPTI provided kernel times after Nsight Systems failed to export kernel records. DRAM throughput remains unavailable.

## 2. Task status

|Phase|Status|Commit|Evidence under results/raw|
|---|---|---|---|
|P18|DONE, peak goal missed|6e8c30e|p18_mem200 and p18_mem872|
|P19|DONE|d4c0447, f2ea6fd|p19_upload and p19_memory|
|P20|DONE|437b0d6|p10_base, p10_both, p13_fold and p19_upload|
|P21|PARTIAL|6964f8c|p21|
|P22|DONE|96723f3|[PDF ledger](related_work.md)|

## 3. Measured results

### Default P19 full validation | MEASURED

One native client and server pair processed the entire SST-2 validation split in order. Recomputed from results/raw/p19_memory.jsonl with checkpoint SHA-256 `56fc3c8000ff4056f583680afe5379ce084b3ff6e3759127bc170dde39508f01`.

| Examples | Torch-correct | P19-correct | Matches | Max-logit-error | Peak-MiB |
| --- | --- | --- | --- | --- | --- |
| 872 | 706 | 706 | 872 | 1.49264268e-10 | 8187.5 |

| Mean-ms | Median-ms | P95-ms | Upload-B | Download-B | Total-B | Setup-B |
| --- | --- | --- | --- | --- | --- | --- |
| 2969.92609 | 2610.53352 | 4781.2011 | 10496890 | 2633070 | 13129960 | 357149725 |

Per-example latency includes embedding, local encoder IPC and classification. It excludes tokenization, setup, reference checks and network delay. The fixed-sample table below reports encoder-only median latency. Setup is charged once. Device-wide peak exceeded 6 GiB by 2043.5 MiB.

Build the patched binary from the repository root in WSL with `python3 fhe/p18_build.py`. In Windows, `python model/pipeline.py`, `--stdin` and `--indices` use P19. Indexed runs write to ignored fhe/build/p4/p19_inference.jsonl. Historical benchmark flags retain their original layouts. To repeat full validation in a fresh output workspace with cached model and data, run `python model/pipeline.py --transport uploadmem`. Preserve the original log. To regenerate this report without a GPU use `make reproduce`.

### P18 memory

![Live device and native host memory](memory18.svg)

Original 200-example trace versus the first 200 patched examples, same dev order. The server samples cudaMemGetInfo after dropping the last batch and synchronizing. RSS comes from /proc/self/statm in the two native processes. The Windows Python harness is excluded. Pool metrics are CUDA default pool current allocations and reservations. Heap is glibc mallinfo2 allocated arena bytes. Slopes and ordinary least-squares R-squared use live MiB versus zero-based index, not cumulative peaks.

| Build | Metric | First | Last | Max | Slope-MiB/example | R-squared |
| --- | --- | --- | --- | --- | --- | --- |
| original | vram | 4255.5 | 4287.5 | 7255.5 | -0.15798995 | 0.0018589137 |
| original | rss | 2332.40625 | 2397.78125 | 2397.78125 | 0.324421173 | 0.999914599 |
| original | client_rss_mib | 372.25 | 372.5 | 372.5 | 0.00100268132 | 0.725123941 |
| original | pool_used | 3105.03461 | 3111.92139 | 3111.92139 | 0.0346069336 | 1 |
| original | pool_reserved | 3136 | 3168 | 3168 | 0.132267307 | 0.413335333 |
| original | heap_used | 2169.17084 | 2230.19193 | 2230.19193 | 0.305920768 | 0.999998936 |
| patched | vram | 3487.5 | 3743.5 | 3743.5 | 0.0760339008 | 0.0297007425 |
| patched | rss | 2331.83203 | 2332.83203 | 2332.83203 | 0.000204473862 | 0.0260812921 |
| patched | client_rss_mib | 372.125 | 372.5 | 372.5 | 0.00224724368 | 0.877946883 |
| patched | pool_used | 2337 | 2593 | 2593 | 0.0760339008 | 0.0297007425 |
| patched | pool_reserved | 2368 | 2624 | 2624 | 0.0760339008 | 0.0297007425 |
| patched | heap_used | 2168.51253 | 2168.7092 | 2168.7092 | 0.000269061536 | 0.405004778 |

Device-wide VRAM fluctuates in steps rather than linearly. Original server RSS and used pool bytes show near-linear growth. Patched usage settles after an early slab allocation. Between requests the ciphertext registry was empty and the original plaintext registry ranged from 2837 to 2837. The original pool gained 36288 bytes per request. No evidence of growing live ciphertext counts.

In FIDESlib src/CKKS/LimbPartitionMGPU.cu the non-graph path allocated a temporary digits array without releasing it. The patch frees it on its stream after use and preserves graph-owned arrays. In src/CudaUtils.cu stream initialization created two events into one handle. The historical P18 patch retains one creation and lowers the default cached slab size from 1024 to 256 MiB for eligible sizes. The changes were tested together. Individual causal shares are unknown. The original install is untouched.

Full run per-session peaks from the 2 ms sampler were 3743.5 and 6238.14453125 MiB. Overall excess above 6144 MiB was 94.145 MiB. Device-wide jumps cannot be attributed to this process from cudaMemGetInfo alone. The first session ended at server RSS 2332.83203125 MiB. Full max logit error 3.723243935382925e-12. Mean encoder wall 5622.164 ms. Accuracy 80.963303%.

### Upload layout

| Layer.round | Original-CT | New-CT | Up-limbs | Old-up-B | New-up-B | New-down-B | Mean-GPU-ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 1 | 1 | 4 | 1049689 | 1049689 | 263307 | 581.068672 |
| 0.2 | 63 | 1 | 4 | 66130407 | 1049689 | 263307 | 254.939638 |
| 0.3 | 1 | 1 | 4 | 1049689 | 1049689 | 526614 | 47.3543934 |
| 0.4 | 2 | 2 | 4 | 2099378 | 2099378 | 263307 | 52.0541516 |
| 1.1 | 1 | 1 | 4 | 1049689 | 1049689 | 263307 | 569.168379 |
| 1.2 | 63 | 1 | 4 | 66130407 | 1049689 | 263307 | 248.276119 |
| 1.3 | 1 | 1 | 4 | 1049689 | 1049689 | 526614 | 47.2612658 |
| 1.4 | 2 | 2 | 4 | 2099378 | 2099378 | 263307 | 51.074327 |

Original uploads per layer were one hidden ciphertext, 63 signed probability diagonals shared across heads, one FFN input and two contraction inputs. Each fresh object has four limbs per polynomial and 1,049,689 serialized bytes. Across both layers the original upload is 140,658,326 B. Setup of 357,149,725 B is separate.

P19 stores the two heads in opposite halves with 63 blocks each, one 32-row diagonal in each 64-lane block. A one-block rotation per offset aligns the selected pair to blocks 63 and 127. One plaintext mask selects both and six doubling rotations plus additions broadcast each to its 64 feature blocks. Per layer this adds 441 rotations, 63 mask products and 378 additions. One parallel mask level precedes the V product and dense projection, fitting the existing depth-three chain. No additional round or parameter change. R1 still folds both heads. The client still uses public-key encryption.

OpenFHE include/openfhe/pke/cryptocontext.h lines 1419 and 1445 and FIDESlib api/CryptoContext.cpp lines 644 and 664 provide Encrypt overloads with PrivateKey. Availability was checked in source only. Seeded serialization is UNVERIFIED. FIDESlib api/Serialize.hpp lists binary and JSON. OpenFHE Compress reduces limbs and is distinct from seeded representation.

### P20 | MEASURED

| Run | Up-B | Down-B | Total-B | Client-ms | GPU-ms | Median-wall-ms | Peak-MiB | Max-logit-error | Matches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p10_base | 140658326 | 205894676 | 346553002 | 3358.86445 | 2227.31667 | 6737.80717 | 4255.5 | 2.24523178e-12 | 100 |
| p10_both | 140658326 | 35283138 | 175941464 | 1622.24758 | 1445.59838 | 4107.64836 | 4255.5 | 2.28167485e-12 | 100 |
| p13_fold | 140658326 | 2633070 | 143291396 | 1425.31987 | 1618.03981 | 4141.46092 | 4255.5 | 2.49045229e-12 | 100 |
| p19_upload | 10496890 | 2633070 | 13129960 | 354.950959 | 1851.19695 | 2472.12598 | 3743.5 | 6.97294444e-11 | 100 |

All four runs used the same 100 inputs, checkpoint and eight exchanges. Plaintext logits matched across runs. Hybrid logits differed from p10_base on every input in each of the other runs, but all predicted classes agreed. Client is mean encrypt/write, read/decrypt, plain work, embedding and head. GPU is mean synchronized evaluation. Median wall covers the local encoder and IPC. Peak is device-wide. Runs differ in system load, capture overhead and allocator build. P19 used the patched build. P19 reduced local wall time but increased GPU evaluation time versus P13.

### P21 | MEASURED

First layer of one P19 request, including server R1 through R4. The trace contains 16 distinct symbols and 367.413266 ms summed kernel time. Percentages use summed durations, which can overlap. Boolean and mode distinguish compiled transform variants. Operation labels identify shared primitives, not exclusive attribution to a particular projection.

| Kernel | Launches | Total-ms | Percent | FIDESlib-operation |
| --- | --- | --- | --- | --- |
| INTT true mode 0 | 7950 | 65.001844 | 17.691752 | Polynomial transforms in key switching and rescaling |
| NTT false mode 0 | 4056 | 42.391965 | 11.5379517 | Polynomial transforms in key switching and rescaling |
| NTT false mode 3 | 3752 | 38.651704 | 10.5199533 | Polynomial transforms in key switching and rescaling |
| INTT false mode 0 | 7950 | 37.713918 | 10.2647132 | Polynomial transforms in key switching and rescaling |
| copy_ | 16056 | 34.307757 | 9.33764787 | Limb partition copy |
| hoistedRotateDotKSK_2_ | 1687 | 31.0236 | 8.44378874 | Rotation key-switch product |
| NTT true mode 3 | 3752 | 24.994021 | 6.80269966 | Polynomial transforms in key switching and rescaling |
| NTT true mode 0 | 4056 | 24.89761 | 6.77645918 | Polynomial transforms in key switching and rescaling |
| DecompAndModUpConv | 3678 | 17.784541 | 4.84047329 | Key-switch decomposition and basis extension |
| ModDown2 | 3752 | 15.90062 | 4.32772071 | Key-switch modulus reduction |

The initial nsys conversion reported “Wrong event order”. A retry with CPU context switching disabled generated a report but cuda_gpu_kern_sum reported no kernel data. The CUDA toolkit CUPTI concurrent kernel activity fallback captured names, counts and durations. No DRAM bandwidth counters or transfer throughput were measured. Build with TRACE_LAYER=ON against the patched prefix and set CIPHERLM_PROFILE=1 for one native upload input. The aggregation groups the fresh kernels21.tsv by mangled symbol and sums nanoseconds. Use a fresh trace output directory because callbacks append.

### P22 | REPORTED

[EncFormer](https://arxiv.org/pdf/2604.09975), [SoK](https://opencryptology.org/2026/491.pdf) and [Tricycle](https://opencryptology.org/2025/1200.pdf) are recorded in [related work](related_work.md). NOT COMPARABLE due to different hardware, protocols and workloads.

## 4. Cost model

| Variant | Measured-B | Modeled-100Mbps-ms | Modeled-1Gbps-ms |
| --- | --- | --- | --- |
| p10_base | 346553002 | 27884.2402 | 2932.42402 |
| p10_both | 175941464 | 14235.3171 | 1567.53171 |
| p13_fold | 143291396 | 11623.3117 | 1306.33117 |
| p19_upload | 13129960 | 1210.3968 | 265.03968 |

Network only, eight sequential 20 ms RTTs plus serialized bits divided by rate. Excludes setup and processing.

## 5. Observations

### Logged facts

- The patched server heap stayed within 0.2098 MiB over the uninterrupted prefix (p18_mem872).
- R2 now uploads one fresh ciphertext per layer (p19_upload).

### Hypotheses

- The missing release and duplicate event contributed to the original linear drift.
- External allocations may explain some transient device peaks.

## 6. Deviations and assumptions

The app update interrupted P18 after 793 examples. The validated prefix was retained and the remaining 79 ran with fresh keys. Part of the original memory run overlapped a low-priority vendor build. P19 subsequently completed a separate uninterrupted full validation. No changed tolerances or CKKS parameters. G1 and full paired accuracy passed. No new inference correctness failure occurred.

## 7. Blockers and failures

Nsight export limitations are detailed above. The earlier unused-ring NTT mismatch and historical native abort remain unresolved. See [blockers](BLOCKERS.md). Rebuild the isolated copy with WSL python3 fhe/p18_build.py. The mem200 mode uses the original binary. mem872 and upload use the isolated binary. Regenerate plots and tables with make reproduce.

## 8. Open decisions

Contribution framing, license and venue. Rental remains excluded.

## 9. UNVERIFIED

Seeded serialization, actual network delays, DRAM throughput, individual patch effects, cause of external VRAM fluctuations and stability beyond the measured session.

## 10. Suggested next steps

1. Investigate the P19 device peak above the memory target.
2. Separate device-wide and per-process allocations during a controlled replay.
3. Repeat the profile with hardware counter access.
