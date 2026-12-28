# CipherLM return 5 | Release checks, memory and costs

## 1. Summary

> **Current default · P19 on RTX 4060 Laptop**
> 706/872 correct (80.963303%) on both paths, 872/872 matches, maximum logit error 1.49264e-10. Median local latency 2610.534 ms including embedding and classification. Device peak 8187.5 MiB.
> Setup 357,149,725 B once (357,148,547 B keys), then 10,496,890 B up + 2,633,070 B down = 13,129,960 B per inference. Cumulative payload covers setup at request 28. Source `results/raw/p19_memory.jsonl`.

G1 and G2 passed. G3 covers instrumented local costs, with process VRAM only partially observable. G4 remains a conditional model. G5 passed for tagged tables with their templates.
The historical device peak first appeared in the report for index 26, layer 1, R1. Exact phase remains UNVERIFIED.
The quiet-start replay peaked at 3615.5 MiB. Setup exceeds the first 27 requests combined.

## 2. Task status

| Phase | Status | Commit | Evidence |
| --- | --- | --- | --- |
| P23 | DONE | 679e849 | [Archive check](../results/raw/p23.jsonl) |
| P24 | PARTIAL | fdf546b | [Samples](../results/raw/p24.csv), [validation](../results/raw/p24.jsonl), historical phase unresolved |
| P25 | DONE | a915ad4 | [Full P19](../results/raw/p19_memory.jsonl) |
| P26 | DONE | 4693c36 | [Figures and tables](paper/CAPTIONS.md) |
| P27 | DONE | c588425 | Internal review (archived in c588425) |

## 3. Measured results

### P23 · Tagged snapshot

Local tag `v0.1` points to `f2ea6fda72810ab10264724b3b66482d2481ba26` before these phases. From fresh WSL extracts of `git archive v0.1`, the README build `cmake -S fhe -B fhe/build && cmake --build fhe/build --target r1 -j4` returned `[100%] Built target r1` with preinstalled vendor libraries. The tagged Makefile build target is a placeholder. This tests compilation, not a clean dependency install or fresh training.

git archive v0.1 | tar -xC <fresh-dir>. Record sha256sum docs/RESULTS_RETURN*.md docs/memory18.svg, strip lines beginning with | from the reports and move the plot aside. make reproduce and sha256sum -c matched all five outputs. All four return reports and the P18 SVG matched exactly. This checks table generation with the tracked prose and markers intact. The [ledger](related_work.md) supplies literature context separately.

The smaller slabs require `python3 fhe/p18_build.py` in WSL and external vendor source. It uses `tempfile.mkdtemp` and copies `third_party/FIDESlib` before replacing a single matching initializer in the **copy** of `src/CudaUtils.cu`. In `GPUmalloc`, requests through 64 MiB select 64 MiB, above that through 256 MiB select 256 MiB, and larger requests select 1024 MiB. The existing below-64-KiB branch overrides that choice, rounds to a power of two starting at 1024 bytes and sets the MiB count to rounded bytes divided by 1024. Under MEMPOOL the cached power-of-two path allocates a slab when its free list is empty. This is not a GPU memory cap. The private install goes to `fhe/build/p18-install`. No vendor-tree edit or setup patch is required. The archive alone lacks that vendor source.

### P24 · Device and default CUDA pool

The earlier [full log](../results/raw/p19_memory.jsonl) recorded 8187.5 MiB with 2496 MiB reserved and 2465 MiB used. The previous round's cumulative high was 7573.5 MiB. The increase occurred after that read and by the next read, including intervening waits. Startup is excluded. The old run has no timestamp at the maximum.

For the replay, [nvidia-smi](../results/raw/p24_idle.txt) showed no GPU processes before launch. No user application was forcibly closed. Run `python model/pipeline.py --transport phase` on Windows after the private build with fresh output paths. The same first 40 examples passed in one session, maximum logit error 9.22529413971418e-11. The original spike did not repeat. GPU samples spanned 2250–2565 MHz and reached 71.8 °C.

| Phase | Samples | Unix-µs | Index | Device-MiB | Reserved-MiB | Used-MiB |
| --- | --- | --- | --- | --- | --- | --- |
| startup | 1353 | 1798018727109225 | — | 1533.5 | 416.0 | 393.0 |
| idle | 5522 | 1798018758051476 | — | 3615.5 | 2496.0 | 2465.0 |
| L0 R1 | 4868 | 1798018758461325 | 11 | 3615.5 | 2496.0 | 2465.0 |
| L0 R2 | 2248 | 1798018759067240 | 11 | 3615.5 | 2496.0 | 2465.0 |
| L0 R3 | 1002 | 1798018759377168 | 11 | 3615.5 | 2496.0 | 2465.0 |
| L0 R4 | 1296 | 1798018759488139 | 11 | 3615.5 | 2496.0 | 2465.0 |
| L1 R1 | 4848 | 1798018759599045 | 11 | 3615.5 | 2496.0 | 2465.0 |
| L1 R2 | 2447 | 1798018757813408 | 10 | 3615.5 | 2496.0 | 2465.0 |
| L1 R3 | 986 | 1798018758101746 | 10 | 3615.5 | 2496.0 | 2465.0 |
| L1 R4 | 1331 | 1798018758205509 | 10 | 3615.5 | 2496.0 | 2465.0 |

Each row shows the first maximum for that phase with nearby pool readings. Sampling starts after the server receives setup. A 2 ms sleep separates queries. CSV phase −2 means server initialization, −1 means waiting or bookkeeping, otherwise index × 8 + layer × 4 + round − 1. Active timing spans server input import through synchronized output serialization. Phase is read just before cudaMemGetInfo. Pool queries follow sequentially. The replay maximum first appeared during L1 R2 at index 10. Shorter spikes can escape sampling.

### P25 · Setup and local performance

| Setup-object | Bytes |
| --- | --- |
| public | 1049645 |
| rot | 352426515 |
| mult | 3672387 |
| context | 685 |
| context.dev | 493 |
| Keys only | 357148547 |
| Complete setup | 357149725 |

| Sample | N | Matches | Max-logit-error | Median-local-ms |
| --- | --- | --- | --- | --- |
| p19_upload | 100 | 100 | 6.972944444072482e-11 | 2472.869578 |
| p19_memory | 872 | 872 | 1.4926426761263656e-10 | 2610.533524 |
| p24 | 40 | 40 | 9.22529413971418e-11 | 2213.118724 |

| Round | Up-B | Down-B | Send-ms | GPU-ms | Write-ms | Receive+plain-ms |
| --- | --- | --- | --- | --- | --- | --- |
| L0 R1 | 1049689 | 263307 | 13.463 | 661.771 | 11.319 | 25.172 |
| L0 R2 | 1049689 | 263307 | 19.904 | 289.484 | 5.810 | 36.146 |
| L0 R3 | 1049689 | 526614 | 26.126 | 52.731 | 16.787 | 49.230 |
| L0 R4 | 2099378 | 263307 | 24.231 | 55.858 | 11.266 | 35.451 |
| L1 R1 | 1049689 | 263307 | 11.220 | 671.279 | 9.563 | 25.131 |
| L1 R2 | 1049689 | 263307 | 15.623 | 290.617 | 10.533 | 35.509 |
| L1 R3 | 1049689 | 526614 | 11.936 | 51.105 | 22.071 | 48.758 |
| L1 R4 | 2099378 | 263307 | 24.305 | 55.836 | 8.557 | 34.734 |

Full-run arithmetic means. Client/server peak host RSS 368.750/2274.949 MiB. Peak pool reservation 2496 MiB. Checkpoint SHA-256 `56fc3c8000ff4056f583680afe5379ce084b3ff6e3759127bc170dde39508f01`. [Transport and rotation details](RESULTS_RETURN_4.md) and [component definitions](paper/CAPTIONS.md).

## 4. Cost model

| Path | N | Median-ms | Input-bytes | Output-bytes | Source |
| --- | --- | --- | --- | --- | --- |
| CPU FP32 single thread | 100 | 0.980075 | 0 | 0 | p11_cpu |
| GPU FP32 | 100 | 1.59425 | 0 | 0 | p6_1 |
| P19 local IPC | 100 | 2472.869578 | 10496890 | 2633070 | p19_upload |
| P19 local IPC | 872 | 2610.533524 | 10496890 | 2633070 | p19_memory |

All latency rows are MEASURED. Local plaintext bytes denote inter-party payload only. MODELED session bytes for N requests equal 357,149,725 + 13,129,960 × N assuming key reuse and no network framing. The first request costs 370,279,685 B. The setup share falls below half at N = 28. At N = 872, average cost is 13,539,535.37 B per request.

Against [original traffic](../results/raw/p10_base.jsonl), P19 saves 333,423,042 B each time. Both pay identical setup, so savings begin with the first request. Charging only P19 for fresh setup versus an already initialized original session gives a crossover at 2 requests. No positive N makes remote traffic cheaper than local plaintext's zero inter-party bytes.

## 5. Observations

### Logged facts

- [P19](../results/raw/p19_memory.jsonl) exceeded the device target while peak default-pool reservation remained below it.
- [P24](../results/raw/p24.csv) captured startup, waiting and every active round in the replay.
- [P16](paper/weights.md) separates prediction error from coefficient recovery.

### Hypotheses

- Other GPU activity or accounting outside the sampled pool could explain the transient. No logged measurement identifies its owner.

## 6. Deviations and assumptions

The replay targets the historical spike window rather than another full split. The idle check is a launch snapshot. No continuous proof of exclusivity. No CKKS, model, dataset or tolerance change. Local time excludes tokenization, setup, reference checking and real network delay. Prior variants retain their measured results. The literature comparison supplements raw rows with the reviewed ledger. No paper text was generated.

## 7. Blockers and failures

A separate destructive-template test in a temporary extract returned `FileNotFoundError: [Errno 2] No such file or directory: 'docs/RESULTS_RETURN.md' when all Markdown templates were moved aside`. Retaining the tracked templates and clearing just table rows succeeded. No inference correctness failure occurred. The earlier native crash and unused vendor NTT failure remain unresolved. See [blockers](BLOCKERS.md).

## 8. Open decisions

Contribution framing and venue remain open. GPU rental is excluded.

## 9. UNVERIFIED

Exact historical phase, attribution to a process, continuous GPU exclusivity, a hard memory ceiling, fresh private installation on another machine and wide-area performance.

## 10. Suggested next steps

1. Capture concurrent host process counters and device timestamps over a full split.
2. Pin the external vendor source and test private installation on an independent host.
