# CipherLM verification and transport study

<!-- current -->
> **Current default · P19 on RTX 4060 Laptop**
> 706/872 correct (80.963303%) on both paths, 872/872 matches, maximum logit error 1.49264e-10. Median local latency 2610.534 ms including embedding and classification. Device peak 8187.5 MiB.
> Setup 357,149,725 B once (357,148,547 B keys), then 10,496,890 B up + 2,633,070 B down = 13,129,960 B per inference. Cumulative payload covers setup at request 28. Source `results/raw/p19_memory.jsonl`.
> Earlier experiments below retain their original layouts and sample sizes. See [current results](RESULTS_RETURN_5.md).
<!-- /current -->

## 1. Summary

Both independently checked dev runs matched all 872 plaintext predictions. Each path scored 706/872.
All transport variants passed G1 on the same 100 inputs. Setup is separate from the per-request totals.
Packing and one-limb downloads cut traffic from 346,553,002 to 175,941,464 bytes (49.23% less).
The single-thread local median was 0.980075 ms. No modeled case favored offloading.
The isolated vendor INTT case failed on the unused ring after P11. Experiments stopped there.

## 2. Task status

Evidence names denote results/raw/*.jsonl unless otherwise indicated. The P12 failure is the expected subject of the reproduction.

| Task | Status | Commit | Evidence |
| --- | --- | --- | --- |
| P9.1 | DONE | a2095b7 | p9, p7_3, qk4060 |
| P10.1 | DONE | 3c47525 | p10_base |
| P10.2 | DONE | 1961b02 | p10_compact, p10_minimum |
| P10.3 | DONE | 1ce00a9 | p10_packed |
| P10.4 | DONE | c44efec | p10_both |
| P11.1 | DONE | ab84de0 | p11_cpu |
| P11.2 | DONE | 08bb612 | p11_profile |
| P11.3 | DONE | 6e741f9 | scripts/scaling.py |
| P12.1 | DONE | fa1c5f4 | p12 |

## 3. Measured results

### Independent verification

| Log | N | Torch-correct | Hybrid-correct | Accuracy-each | Matches | Max-logit-error |
| --- | --- | --- | --- | --- | --- | --- |
| p4_2 | 100 | 84 | 84 | 0.84 | 100 | 2.23692e-12 |
| p4_3 | 872 | 706 | 706 | 0.809633 | 872 | 2.40561e-12 |
| p4_3_single_1797900809211028800 | 872 | 706 | 706 | 0.809633 | 872 | 2.87526e-12 |

The checkpoint SHA-256 is `56fc3c8000ff4056f583680afe5379ce084b3ff6e3759127bc170dde39508f01`. The saved best.pt hash matched all three logs. The P10 and P11 records use the same digest and ordered fixed inputs. The model loaded once per run supplies both the plaintext reference and exported weights. This verifies the paired runs. Identical accuracy alone cannot establish identity with an earlier T2.1 training artifact. The original [return report](RESULTS_RETURN.md) now includes the single-session follow-up.

Run `python scripts/audit9.py` with the local checkpoint to recompute from label and logit arrays. It checks the stored error and match flags after recomputation. The trace summary is stored separately in the last p9 row.

### Server boundary

Source inspection with `rg -n 'fork|KeyGen|secretKey|Deserialize|Decrypt|LoadContext' fhe/r1.cpp` places the integrated fork before client construction. Only the parent constructs Client, generates keys and decrypts. Wire::read_ct imports typed ciphertexts. The child calls server with a directory, socket, count and transport mode. It imports context, public key and evaluation keys. FIDESlib api/CryptoContext.cpp LoadContext accepts a PublicKey. Standalone benchmark paths in the same binary have their own local keys.

For input 203, strace -ff tracked open/openat and process creation through the server subtree. Client PID 344, server PID 345, 28 traced server tasks, 36 public weight paths, 134 ciphertext reads. Setup reads were context, context.dev, mult, public, rot. No secret-key, checkpoint or client-private file open was observed. The audit checks filenames, types in source and fork order. The shared OS account provides no host isolation. Trace files remain local. Reproduce with the CPU reference for index 203, then WSL `strace -ff -e trace=open,openat,clone,clone3,fork,vfork -o fhe/build/p4/audit9 ./fhe/build/r1_bench --pipeline-single 1` and the audit script with --trace in a fresh output workspace.

### Where the bytes go

Each row lists per-inference serialized bytes. Limbs are RNS towers per polynomial in a two-polynomial ciphertext. The exact file length includes headers. The first eight rows show both layers of the baseline. Named rows give each variant per layer, identical in both layers. Each direction was checked for constant sizes across the fixed inputs.

| Layer-or-mode | Round | Up-CT | Up-limbs | Up-B | Down-CT | Down-limbs | Down-B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 1 | 4 | 1049689 | 126 | 3 | 99271746 |
| 0 | 2 | 63 | 4 | 66130407 | 1 | 2 | 525589 |
| 0 | 3 | 1 | 4 | 1049689 | 2 | 4 | 2100002 |
| 0 | 4 | 2 | 4 | 2099378 | 1 | 4 | 1050001 |
| 1 | 1 | 1 | 4 | 1049689 | 126 | 3 | 99271746 |
| 1 | 2 | 63 | 4 | 66130407 | 1 | 2 | 525589 |
| 1 | 3 | 1 | 4 | 1049689 | 2 | 4 | 2100002 |
| 1 | 4 | 2 | 4 | 2099378 | 1 | 4 | 1050001 |
| compact | 1 | 1 | 4 | 1049689 | 126 | 2 | 66224214 |
| compact | 2 | 63 | 4 | 66130407 | 1 | 2 | 525589 |
| compact | 3 | 1 | 4 | 1049689 | 2 | 2 | 1051178 |
| compact | 4 | 2 | 4 | 2099378 | 1 | 2 | 525589 |
| minimum | 1 | 1 | 4 | 1049689 | 126 | 1 | 33176682 |
| minimum | 2 | 63 | 4 | 66130407 | 1 | 1 | 263307 |
| minimum | 3 | 1 | 4 | 1049689 | 2 | 1 | 526614 |
| minimum | 4 | 2 | 4 | 2099378 | 1 | 1 | 263307 |
| packed | 1 | 1 | 4 | 1049689 | 63 | 3 | 49635873 |
| packed | 2 | 63 | 4 | 66130407 | 1 | 2 | 525589 |
| packed | 3 | 1 | 4 | 1049689 | 2 | 4 | 2100002 |
| packed | 4 | 2 | 4 | 2099378 | 1 | 4 | 1050001 |
| both | 1 | 1 | 4 | 1049689 | 63 | 1 | 16588341 |
| both | 2 | 63 | 4 | 66130407 | 1 | 1 | 263307 |
| both | 3 | 1 | 4 | 1049689 | 2 | 1 | 526614 |
| both | 4 | 2 | 4 | 2099378 | 1 | 1 | 263307 |

With sequence length 32, offsets -31 through +31 give 63 signed diagonals. Baseline R1 sends both heads separately. Each three-limb score object contains 786,432 coefficient bytes plus 1,439 bytes overhead. The client reads the first block's row lanes. R2 already shares both heads in its uploaded probabilities. V stays on the server. The FFN uses two tiles. This is why a design estimate based on one message per tensor understates attention traffic.

### One-time client setup

| Object | Serialized-B |
| --- | --- |
| context | 685 |
| context.dev | 493 |
| public | 1049645 |
| rot | 352426515 |
| mult | 3672387 |
| Total | 357149725 |

These public materials are sent once per native session. The repeated metadata field is excluded from every inference total. Public model weights are prepositioned. Control notifications, file paths, transport framing and link overhead are excluded.

### Transport comparison on the RTX 4060 Laptop

| Mode | Up-B | Down-B | Total-B | Matches | Max-logit-error | Median-encoder-ms |
| --- | --- | --- | --- | --- | --- | --- |
| base | 140658326 | 205894676 | 346553002 | 100 | 2.24523e-12 | 6737.81 |
| compact | 140658326 | 136653140 | 277311466 | 100 | 3.92675e-12 | 6673.43 |
| minimum | 140658326 | 68459820 | 209118146 | 100 | 2.8158e-12 | 5168.56 |
| packed | 140658326 | 106622930 | 247281256 | 100 | 3.24865e-12 | 4508.34 |
| both | 140658326 | 35283138 | 175941464 | 100 | 2.28167e-12 | 4107.65 |
| profile | 140658326 | 205894676 | 346553002 | 100 | 2.74003e-12 | 7397.55 |

Run `python model/pipeline.py --transport MODE` in a fresh results workspace with p4_2.jsonl and the same checkpoint. The profile repeats base with extra timing. Compact requests two limbs. Minimum requests one. Packed rotates head one's scores by 32 slots and adds them to head zero using zero-padded lanes. Both combines packing and minimum. No parameter or tolerance change. Encoder wall includes local IPC and excludes setup, embeddings and final head.

OpenFHE `include/openfhe/pke/cryptocontext.h`, `CryptoContextImpl::Compress` reduces the modulus after reducing scale degree. It implements both the low-level download and the verified compressed option. See `fhe/r1.cpp` for_download and `third_party/FIDESlib/api/Serialize.cpp` Serial::SerializeToFile for materialization of the native object. Binary and JSON are listed in api/Serialize.hpp. Seeded ciphertext serialization is **UNVERIFIED**. No independent seeded result is claimed.

### Client cost

Mean milliseconds on the original layout, including the file I/O inside the library serialization calls. Encryption includes encoding and decryption includes decoding. Server write includes transfer to host. Setup, queue waits, embeddings and head are outside this table.

| Layer.round | Encrypt | Decrypt | Serialize | Deserialize | Plain | GPU | Server-write |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 6.29428 | 483.042 | 1.09374 | 841.87 | 0.803278 | 799.441 | 186.697 |
| 0.2 | 330.923 | 3.64969 | 203.136 | 6.56942 | 13.5509 | 215.787 | 9.76659 |
| 0.3 | 5.25318 | 9.13779 | 321.093 | 13.5616 | 0.260604 | 96.3607 | 5.15141 |
| 0.4 | 10.9645 | 4.65934 | 10.8603 | 6.62253 | 14.8068 | 105.747 | 10.5021 |
| 1.1 | 5.60083 | 478.057 | 1.04976 | 831.291 | 0.789501 | 768.562 | 179.605 |
| 1.2 | 329.534 | 3.77772 | 197.116 | 6.5484 | 14.4961 | 212.574 | 170.872 |
| 1.3 | 5.35105 | 9.22782 | 32.5245 | 13.5542 | 0.233704 | 97.7284 | 8.48663 |
| 1.4 | 11.2854 | 5.33296 | 12.9456 | 6.57983 | 17.1638 | 103.282 | 4.4838 |
| Total | 705.206 | 996.884 | 779.819 | 1726.6 | 62.1047 | 2399.48 | 575.565 |

Embedding and head means were 0.303211 and 0.321172 ms. Client crypto timings below pool P10 round observations by operation, ciphertext count and limbs. These are observational groups. Workload, temperature and object shape can vary with count.

| Operation | CT-count | Limbs | Observations | Mean-ms | ms-per-CT |
| --- | --- | --- | --- | --- | --- |
| decrypt | 1 | 1 | 800 | 0.997236 | 0.997236 |
| decrypt | 1 | 2 | 800 | 4.78771 | 4.78771 |
| decrypt | 1 | 4 | 400 | 4.44179 | 4.44179 |
| decrypt | 2 | 1 | 400 | 1.974 | 0.987001 |
| decrypt | 2 | 2 | 200 | 11.3769 | 5.68847 |
| decrypt | 2 | 4 | 400 | 8.46934 | 4.23467 |
| decrypt | 63 | 1 | 200 | 57.8338 | 0.917996 |
| decrypt | 63 | 3 | 200 | 217.294 | 3.44912 |
| decrypt | 126 | 1 | 200 | 115.668 | 0.917997 |
| decrypt | 126 | 2 | 200 | 394.241 | 3.1289 |
| decrypt | 126 | 3 | 200 | 435.213 | 3.45407 |
| encrypt | 1 | 4 | 2000 | 6.22634 | 6.22634 |
| encrypt | 2 | 4 | 1000 | 9.8422 | 4.9211 |
| encrypt | 63 | 4 | 1000 | 300.696 | 4.77295 |

PyTorch CPU FP32, batch one, one intra-op and one inter-op thread. Median of 100 input medians after 3 warmups and 20 repetitions was 0.980075 ms. Maximum absolute logit difference from the paired CPU float64 reference was 2.191487378511159e-06. Inputs were already tokenized. Source p11_cpu.jsonl.

### P7.3 archive scan output

The original git archive at bf93a12 contained 96 files. Counts below come from p7_3.jsonl. This historical scan does not certify later commits.

| Pattern | Matches | Files |
| --- | --- | --- |
| home | 1 | docs/HANDOFF.md (1) |
| mount | 13 | docs/HANDOFF.md (2), results/raw/t1_10.jsonl (2), results/raw/t1_10_stdout.txt (4), results/raw/t1_6.jsonl (2), results/raw/t1_9.jsonl (1), results/raw/t1_9_stdout.txt (2) |
| user | 0 | none |
| names | 0 | none |
| credential | 0 | none |

## 4. Cost model

MEASURED inputs are the P11 timing tables above. Every time and ratio below is **MODELED**, in ms except the ratio. Dimensions are scenarios. H is hidden width, L is sequence length. The last column is hybrid divided by local latency.

| H | L | Local | Client | Server | Network | Hybrid | Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 32 | 0.980075 | 4271.23 | 2975.05 | 2932.42 | 10178.7 | 10385.6 |
| 128 | 64 | 2.03856 | 15935.6 | 10675.4 | 10997.7 | 37608.7 | 18448.7 |
| 128 | 128 | 4.39074 | 61443.7 | 40252.2 | 43006.9 | 144703 | 32956.4 |
| 256 | 32 | 3.84189 | 8542.47 | 10749.1 | 5704.85 | 24996.4 | 6506.26 |
| 256 | 64 | 7.8406 | 31871.2 | 22963.3 | 21835.4 | 76669.9 | 9778.58 |
| 256 | 128 | 16.3084 | 122887 | 83729.3 | 85853.8 | 292470 | 17933.7 |
| 512 | 32 | 15.2108 | 17084.9 | 40694 | 11249.7 | 69028.6 | 4538.14 |
| 512 | 64 | 30.7352 | 63742.4 | 84318.4 | 43510.9 | 191572 | 6232.98 |
| 512 | 128 | 62.7248 | 245775 | 180358 | 171548 | 597681 | 9528.62 |
| 768 | 32 | 34.1066 | 25627.4 | 89834.7 | 16794.5 | 132257 | 3877.74 |
| 768 | 64 | 68.6837 | 95613.5 | 184065 | 65186.3 | 344865 | 5021.06 |
| 768 | 128 | 139.249 | 368662 | 385713 | 257241 | 1.01162e+06 | 7264.8 |

scripts/scaling.py uses h=H/128 and t=L/32. It scales regular ciphertext work by ht and score downloads and probability uploads by h times t squared. R1 and R2 GPU work scale by max(h squared times t, h times t squared). FFN work scales by h squared times t. Server write follows output count. Client edges scale by ht. Local cost scales with 12 L H^2 + 2 L^2 H relative to the reference tile. Network assumes 1 Gbit/s, eight sequential 20 ms RTTs and no overlap. This uses baseline traffic, omits setup and server input deserialization, and assumes no extra repacking, memory limits or scheduling penalties. Larger shapes are hypothetical. Their feasibility is unverified.

At the measured shape the nominal offload threshold is a local forward slower than 10178.705 ms if all remote and client costs stay fixed. The measured local median was 0.980075 ms. Across this grid the smallest modeled hybrid/local ratio is 3877.743. No link rate alone suffices because client work already exceeds local time. If weakening the CPU slows both client and local work proportionally, no positive slowdown factor makes offloading win in this model.

## 5. Observations

### Logged facts

- Attention accounts for 96.3647% of the original traffic (p10_base).
- The combined upload remains 140,658,326 bytes (p10_both). Rotation keys alone cost 352,426,515 bytes per session (p11_profile).
- Server high-water RSS rose from 2363.203125 to 2638.328125 MiB in the uninterrupted run (p9).

### Hypotheses

- Hypothesis. Reducing probability uploads would now help more than further score compression.
- Hypothesis. The RSS drift may reflect a leak or allocator retention. Peak RSS cannot distinguish them.
- Hypothesis. The earlier crash may involve a race. Small errors in completed runs do not rule out an intermittent race.

## 6. Deviations and assumptions

The original attention discrepancy involved scale and units. Dividing both Q and K projections, including biases, by 8 puts the dot product in units of 1/64 of raw QK. The client restores this factor before applying the separate attention normalization by sqrt(head dimension). Direct comparison in different units would be invalid. The unscaled control nevertheless showed a score error of 15.642 while separately recovered Q and K agreed to 2.32214e-12. The scaled run's score error was 3.9817e-12 (qk4060). The logs support the scaling remedy but do not establish that a missing conversion alone caused the original failure.

All new inference variants use the existing HEStd_128_classic context and the same fixed sample. The NumPy packing check covers all signed offsets. G1 uses the original 0.01 logit and 99% agreement thresholds. The new variants were not validated over the full split. No new dependency, secret material, custom crypto, or rental was added.

## 7. Blockers and failures

The earlier native abort reported `*** stack smashing detected ***: terminated` and `R1 failure: IPC peer closed`. One server OpenMP worker and a synchronization after serialization avoided the abort for the full run. The original binary passed a short replay. Cause unresolved.

The minimal vendor reproduction is `mkdir -p /tmp/opencode && ./fhe/build/p43_ntt_test --gtest_filter=NTTTests/NTTTest.LimbBatchTestINTTtiming/3` using the build in [verification](verification.md). It exited 1 at `NTTtests.cu:1702: Failure` on `ASSERT_EQ(res_cpu, res_gpu)` (p12). The case uses ring 2^16, L 29, dnum four. Inference used 2^14. The cause remains unexplained. Experiments stopped immediately. See [blockers](BLOCKERS.md).

## 8. Open decisions

- Select contribution framing, license and venue. See [options](DELTA_OPTIONS.md).
- Decide whether to promote packed one-limb transport after full-dev validation. The baseline remains available.
- Rental remains excluded. Review exported local paths before publication.

## 9. UNVERIFIED

Seeded transport availability, equivalence to an independent historical T2.1 checkpoint, crash and NTT causes, a memory leak, fresh-host isolation, network performance and generalization to larger models.

## 10. Suggested next steps

1. Resolve or isolate the vendor equality failure before more experiments.
2. Profile live allocations and concurrency over sustained inference.
3. Validate the combined transport on the full split.
4. Reduce the R2 probability upload and measure the resulting client work.
5. Repeat the archive review on the intended public commit.
