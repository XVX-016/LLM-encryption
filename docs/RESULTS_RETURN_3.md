# CipherLM return 3 | Folding attention scores

<!-- current -->
> **Current default · P19 on RTX 4060 Laptop**
> 706/872 correct (80.963303%) on both paths, 872/872 matches, maximum logit error 1.49264e-10. Median local latency 2610.534 ms including embedding and classification. Device peak 8187.5 MiB.
> Setup 357,149,725 B once (357,148,547 B keys), then 10,496,890 B up + 2,633,070 B down = 13,129,960 B per inference. Cumulative payload covers setup at request 28. Source `results/raw/p19_memory.jsonl`.
> Earlier experiments below retain their original layouts and sample sizes. See [current results](RESULTS_RETURN_5.md).
<!-- /current -->

## 1. Summary

The RTX 4060 Laptop completed all 872 SST-2 dev examples in one client/server session. G1 and G2 passed.
Both paths scored 706/872 (80.963303%) with 872 matching predictions and maximum logit error 2.73092659597296e-12.
One score ciphertext per layer cut inference traffic from 346,553,002 to 143,291,396 B (58.65% less). Fixed-sample median latency exceeded P10 both.
The wrapper and direct OpenFHE binary produced identical sizes. Direct calls were slower in these runs.
The client could identify the down projection with bias. Up weights were identifiable only in the known-bias control.
G3 costs are measured below. G4 link delays are modeled separately. G5 tables regenerate via make reproduce.

## 2. Task status

Evidence names refer to results/raw/*.jsonl. P17 identifies this report to avoid a self-referential commit hash.

| Task | Status | Commit | Evidence |
| --- | --- | --- | --- |
| P13 | DONE | c9e45d6 | p13_fold |
| P14 | DONE | f631881 | p14_direct |
| P15 | DONE | 7ed60d6 | p15_foldfull |
| P16 | DONE | 102bbf3 | p16 |
| P17 | DONE | this report | scripts/return3.py |

## 3. Measured results

### Before and after | MEASURED

Times in milliseconds per example. Client is mean local client work including encode, crypto, file reads and writes, plaintext operations, embedding and classifier. GPU is mean synchronized server evaluation. Peak is sampled device-wide MiB. Encoder is median local wall including IPC, excluding setup, embeddings and classifier. Do not add these overlapping scopes. Matches compare the two argmax predictions.

| Run | N | Rounds | Up-B | Down-B | Total-B | Client-ms | GPU-ms | Peak-MiB | Encoder-ms | Matches | Max-logit-error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p10_base | 100 | 8 | 140658326 | 205894676 | 346553002 | 3358.8644 | 2227.3167 | 4255.5 | 6737.8072 | 100 | 2.2452318e-12 |
| p10_compact | 100 | 8 | 140658326 | 136653140 | 277311466 | 3206.6316 | 2253.7291 | 4255.5 | 6673.4262 | 100 | 3.9267478e-12 |
| p10_minimum | 100 | 8 | 140658326 | 68459820 | 209118146 | 2355.9995 | 1605.4635 | 4255.5 | 5168.5618 | 100 | 2.8158031e-12 |
| p10_packed | 100 | 8 | 140658326 | 106622930 | 247281256 | 2086.4698 | 1480.4511 | 4255.5 | 4508.3419 | 100 | 3.2486513e-12 |
| p10_both | 100 | 8 | 140658326 | 35283138 | 175941464 | 1622.2476 | 1445.5984 | 4255.5 | 4107.6484 | 100 | 2.2816748e-12 |
| p11_profile | 100 | 8 | 140658326 | 205894676 | 346553002 | 4343.1353 | 2399.4818 | 4255.5 | 7397.5471 | 100 | 2.7400304e-12 |
| p13_fold | 100 | 8 | 140658326 | 2633070 | 143291396 | 1425.3199 | 1618.0398 | 4255.5 | 4141.4609 | 100 | 2.4904523e-12 |
| p14_direct | 100 | 8 | 140658326 | 2633070 | 143291396 | 1452.3136 | 2004.5377 | 4255.5 | 5791.6167 | 100 | 2.6799674e-12 |
| original-full | 872 | 8 | 140658326 | 205894676 | 346553002 | 3399.8803 | 2163.9622 | 4415.5 | 6578.8659 | 872 | 2.8752556e-12 |
| p15_foldfull | 872 | 8 | 140658326 | 2633070 | 143291396 | 1186.9056 | 2101.3927 | 7255.5 | 5581.7697 | 872 | 2.7309266e-12 |

The fixed sample is in p4_2 order. Original-full denotes p4_3_single_1797900809211028800. The fine-tuned checkpoint SHA-256 is `56fc3c8000ff4056f583680afe5379ce084b3ff6e3759127bc170dde39508f01`. Setup of 357,149,725 B is counted once per session and excluded above. The chosen variant minimizes bytes subject to G1, then uses the faster measured wrapper at equal size. P15 mean encoder time was 6000.341349 ms and mean including the client edges was 6000.738051 ms. Tokenization, reference checks and setup are excluded.

### P13 layout and score validation

The integrated baseline packs 8192 real slots as 128 blocks of 64. Each head uses 64 feature blocks. Lanes 0 through 31 hold token rows and the upper lanes are padding. For offset s from -31 through +31, rotate K to pair row r with r+s, multiply by Q and sum over feature blocks using six doubling rotations. Block zero holds the complete dot products. Other blocks may contain partial sums. Only 32 minus abs(s) lanes of block zero are valid. Signed offsets avoid interpreting wrapped pairs as valid rows.

Two heads times 63 offsets yield 126 objects per layer. Useful occupancy ranges from one slot on an extreme offset to 32 on the main diagonal. Across the objects it is 2048/(126 x 8192) = 0.198413%. All 2048 scores fit in ceil(2048/8192) = 1 ciphertext, at 25.00% useful occupancy. We keep diagonal padding rather than compact every value contiguously.

Rotate head one's score by 32 and add head zero. A plaintext mask keeps the first and final 32 slots of each pair. A binary tree aligns pairs by 64 times strides 1, 2, 4, 8, 16 and 32. For head h, row r and column j read slot (r - 32h - 64(j-r+31)) mod 8192. Multiply by 64 to undo the Q and K projection divisors before attention normalization. The probability upload is unchanged.

Operation counts derived from the loop bounds are 63 head rotations plus 62 tree rotations and the same number of adds. This adds 125 rotations to the baseline R1 count of 961, giving 1086, or 62 extra versus P10 both. The 63 parallel mask products add one multiplication level to R1 depth two, reaching three. Rotations and additions add no levels. R2 still uses retained V on its original branch. R3 and R4 each use one level. One-limb compression applies only to returned objects. No new rotation keys were required.

All raw score lanes in both layers were checked against PyTorch on the fixed sample. Maximum absolute errors were 5.74367220451677e-11 for fold and 5.4324766907143385e-11 for direct. Full-split maximum layer-output error was 6.382117057057712e-12. The full run checked hidden states and logits without the fixed-sample score export.

### Directional payloads and server time | MEASURED

Layer.round uses zero-based layers. Write includes CPU materialization, compression and binary file output. The direct client used the same folded payloads.

| Run | L.R | Up-CT | Limbs-up | Up-B | Down-CT | Limbs-down | Down-B | GPU-ms | Write-ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p13_fold | 0.1 | 1 | 4 | 1049689 | 1 | 1 | 263307 | 617.7774 | 2.5558893 |
| p13_fold | 0.2 | 63 | 4 | 66130407 | 1 | 1 | 263307 | 96.412846 | 2.1683337 |
| p13_fold | 0.3 | 1 | 4 | 1049689 | 2 | 1 | 526614 | 49.608023 | 9.2147946 |
| p13_fold | 0.4 | 2 | 4 | 2099378 | 1 | 1 | 263307 | 51.829004 | 5.9858665 |
| p13_fold | 1.1 | 1 | 4 | 1049689 | 1 | 1 | 263307 | 604.50355 | 2.024125 |
| p13_fold | 1.2 | 63 | 4 | 66130407 | 1 | 1 | 263307 | 97.81683 | 2.1046308 |
| p13_fold | 1.3 | 1 | 4 | 1049689 | 2 | 1 | 526614 | 50.139276 | 10.74665 |
| p13_fold | 1.4 | 2 | 4 | 2099378 | 1 | 1 | 263307 | 49.95288 | 5.0936856 |
| p15_foldfull | 0.1 | 1 | 4 | 1049689 | 1 | 1 | 263307 | 778.57114 | 5.0409991 |
| p15_foldfull | 0.2 | 63 | 4 | 66130407 | 1 | 1 | 263307 | 134.03914 | 4.3540409 |
| p15_foldfull | 0.3 | 1 | 4 | 1049689 | 2 | 1 | 526614 | 66.640029 | 11.920448 |
| p15_foldfull | 0.4 | 2 | 4 | 2099378 | 1 | 1 | 263307 | 70.219161 | 6.1194701 |
| p15_foldfull | 1.1 | 1 | 4 | 1049689 | 1 | 1 | 263307 | 783.81784 | 6.680315 |
| p15_foldfull | 1.2 | 63 | 4 | 66130407 | 1 | 1 | 263307 | 135.01462 | 4.5454895 |
| p15_foldfull | 1.3 | 1 | 4 | 1049689 | 2 | 1 | 526614 | 64.358667 | 12.081397 |
| p15_foldfull | 1.4 | 2 | 4 | 2099378 | 1 | 1 | 263307 | 68.732141 | 5.7673003 |

### P14 binary transport | MEASURED

FIDESlib api/Serialize.cpp SerializeToFile and DeserializeFromFile use OpenFHE lbcrypto::Serial and SerType::BINARY, with cereal registration. The direct client called those OpenFHE functions on the native ciphertext while the server used FIDESlib. This checks interoperability both ways. Files include object and context metadata. Overhead is observed bytes per object less two polynomials times ring dimension times limb count times eight bytes. It varies by serialized state. These are observed sizes in the sampled layouts, excluding file system allocation and socket notifications.

| Direction | Limbs | Payload-B | Overhead-B | Object-B |
| --- | --- | --- | --- | --- |
| down | 1 | 262144 | 1163 | 263307 |
| down | 2 | 524288 | 1301 | 525589 |
| down | 3 | 786432 | 1439 | 787871 |
| down | 4 | 1048576 | 1425 | 1050001 |
| up | 4 | 1048576 | 1113 | 1049689 |

Mean ms per example. Serialization and deserialization include file I/O in library calls. Encryption includes encoding and decryption includes decoding. Plain covers round-local work. Sums exclude client edges.

| Run | L.R | Serialize | Deserialize | Encrypt | Decrypt | Plain |
| --- | --- | --- | --- | --- | --- | --- |
| p13_fold | 0.1 | 0.90428727 | 7.2747263 | 22.083323 | 1.4011634 | 0.83491296 |
| p13_fold | 0.2 | 46.64386 | 7.228366 | 518.98358 | 1.2145763 | 9.8943311 |
| p13_fold | 0.3 | 0.75276582 | 14.430147 | 18.047615 | 2.5074923 | 0.26292929 |
| p13_fold | 0.4 | 1.4828894 | 7.3347272 | 34.744356 | 1.3185243 | 8.6694194 |
| p13_fold | 1.1 | 0.71196233 | 7.473289 | 16.539238 | 1.2049339 | 0.78787893 |
| p13_fold | 1.2 | 46.622565 | 7.2901463 | 532.83274 | 1.2257247 | 8.9101134 |
| p13_fold | 1.3 | 0.70407908 | 14.20273 | 19.823637 | 2.464933 | 0.24420249 |
| p13_fold | 1.4 | 1.6585813 | 7.368151 | 34.433504 | 1.3086188 | 10.390383 |
| p13_fold | Sum | 99.480991 | 72.602283 | 1197.488 | 12.645967 | 39.994171 |
| p14_direct | 0.1 | 0.8526308 | 19.543295 | 18.823119 | 1.3533578 | 0.734601 |
| p14_direct | 0.2 | 51.03013 | 19.053116 | 501.22662 | 1.3095911 | 6.6345066 |
| p14_direct | 0.3 | 0.77336248 | 38.152406 | 16.690714 | 2.5642131 | 0.22902949 |
| p14_direct | 0.4 | 1.4447912 | 19.043461 | 25.595046 | 1.2551873 | 6.2158551 |
| p14_direct | 1.1 | 0.87127681 | 19.36047 | 13.704347 | 1.3031372 | 0.72042582 |
| p14_direct | 1.2 | 43.928079 | 19.426674 | 496.49714 | 1.3351408 | 5.9001407 |
| p14_direct | 1.3 | 0.72125592 | 38.174864 | 16.518397 | 2.513601 | 0.21896172 |
| p14_direct | 1.4 | 1.5074867 | 19.526304 | 25.661246 | 1.2737145 | 7.7250003 |
| p14_direct | Sum | 101.12901 | 192.28059 | 1114.7166 | 12.907943 | 28.378521 |
| p15_foldfull | 0.1 | 0.73692627 | 19.049537 | 15.575515 | 1.3034561 | 0.70901193 |
| p15_foldfull | 0.2 | 39.879517 | 18.424108 | 401.5547 | 1.2628378 | 4.6203203 |
| p15_foldfull | 0.3 | 0.69042867 | 36.272161 | 12.865137 | 2.4394885 | 0.23375151 |
| p15_foldfull | 0.4 | 1.2667721 | 18.10148 | 15.010067 | 1.2347609 | 4.5834477 |
| p15_foldfull | 1.1 | 0.72689965 | 19.010577 | 7.1037532 | 1.3081364 | 0.69835298 |
| p15_foldfull | 1.2 | 39.925992 | 18.457249 | 401.70289 | 1.256088 | 4.7242675 |
| p15_foldfull | 1.3 | 0.6953628 | 36.38216 | 13.348835 | 2.4498842 | 0.21405165 |
| p15_foldfull | 1.4 | 1.2802696 | 18.088977 | 14.992058 | 1.2356597 | 4.9132589 |
| p15_foldfull | Sum | 85.202168 | 183.78625 | 882.15296 | 12.490312 | 20.696462 |

### P16 public FFN maps | MEASURED

Each prefix uses all 32 client rows per example, including padding, in fixed P14 order. scripts/ffn_fit.py reads the client inputs and decoded outputs before nonlinearities or residuals, restores the wire scale, and uses NumPy float64 least squares. The held-out column is maximum absolute prediction error on the final 20 examples withheld from fits of at most 80. Relative error is the Frobenius norm of the weight difference divided by that of the public weight. The given-bias control subtracts the public bias. Other fits use an intercept. Public forward consistency error was at most 1.3143930388537228e-12.

| Layer | Map | Bias | N | Rank/cols | Max-W | Rel-W | Max-b | Held-out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | up | fit | 4 | 128/129 | 0.038006247 | 0.11078711 | 0.2808207 | 3.0687546e-09 |
| 0 | up | fit | 5 | 128/129 | 0.038006247 | 0.11078711 | 0.2808207 | 1.3434587e-11 |
| 0 | up | fit | 80 | 128/129 | 0.038006247 | 0.11078711 | 0.2808207 | 6.9988459e-13 |
| 0 | up | fit | 100 | 128/129 | 0.038006247 | 0.11078711 | 0.2808207 | - |
| 0 | up | given | 4 | 128/128 | 3.0852304e-10 | 2.7324856e-10 | - | 3.1030867e-09 |
| 0 | up | given | 5 | 128/128 | 1.5727419e-12 | 2.8358424e-12 | - | 1.3518076e-11 |
| 0 | up | given | 80 | 128/128 | 5.1403326e-14 | 1.0278875e-13 | - | 7.1098682e-13 |
| 0 | up | given | 100 | 128/128 | 4.5852211e-14 | 8.9147564e-14 | - | - |
| 0 | down | fit | 16 | 512/513 | 0.17231637 | 0.058596279 | 0.0074616947 | 0.01231112 |
| 0 | down | fit | 17 | 513/513 | 1.0850784e-09 | 4.3508341e-10 | 4.9085888e-11 | 4.4046974e-11 |
| 0 | down | fit | 80 | 513/513 | 1.3833698e-11 | 6.2944832e-12 | 8.7962276e-13 | 1.1655121e-12 |
| 0 | down | fit | 100 | 513/513 | 1.1424958e-11 | 5.645067e-12 | 7.0468631e-13 | - |
| 1 | up | fit | 4 | 128/129 | 0.08407803 | 0.093652948 | 0.22573873 | 2.1209656e-10 |
| 1 | up | fit | 5 | 128/129 | 0.08407803 | 0.093652948 | 0.22573873 | 5.2828852e-12 |
| 1 | up | fit | 80 | 128/129 | 0.08407803 | 0.093652948 | 0.22573873 | 7.7760021e-13 |
| 1 | up | fit | 100 | 128/129 | 0.08407803 | 0.093652948 | 0.22573873 | - |
| 1 | up | given | 4 | 128/128 | 3.3426921e-11 | 3.5589055e-11 | - | 2.1170776e-10 |
| 1 | up | given | 5 | 128/128 | 1.0433321e-12 | 2.2860788e-12 | - | 5.2930993e-12 |
| 1 | up | given | 80 | 128/128 | 4.8162863e-14 | 1.0889057e-13 | - | 7.8159701e-13 |
| 1 | up | given | 100 | 128/128 | 4.799286e-14 | 9.6406541e-14 | - | - |
| 1 | down | fit | 16 | 512/513 | 0.10902699 | 0.059257514 | 0.029054142 | 0.11321342 |
| 1 | down | fit | 17 | 513/513 | 3.4135764e-11 | 3.0326782e-11 | 1.0910849e-11 | 3.9574344e-11 |
| 1 | down | fit | 80 | 513/513 | 1.2582296e-12 | 8.6804241e-13 | 5.3526975e-13 | 1.4988011e-12 |
| 1 | down | fit | 100 | 513/513 | 9.2446883e-13 | 7.3377353e-13 | 4.1787407e-13 | - |

Down with unknown bias needs 513 independent rows. Sixteen examples give only 512 rows. The first 17 examples achieved full rank in each layer. Up with given bias needs 128 rows and reached full rank at four examples. Up with fitted bias stayed at rank 128 of 129 even at 100. The normalized inputs satisfy an affine relation because the centered components sum to zero before the learned scale and shift. Moving weights along that relation while compensating the bias preserves predictions. A small held-out error is therefore compatible with nonunique weights. These results concern public model maps and plaintext client observations only.

### Published comparisons | REPORTED

Selected figures from p6_2 and [the literature ledger](related_work.md). Each row has a different or incompletely specified workload or platform. No relative speedup is inferred.

| Source | Hardware | Workload | Reported-latency | Flag |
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

## 4. Cost model

MEASURED volume and round counts feed MODELED network-only delay. Each column adds one 20 ms RTT per round to eight times total bytes divided by link rate. Setup, compute, congestion and overlap are excluded.

| Variant | Bytes-MEASURED | Rounds-MEASURED | 100Mb/s-ms-MODELED | 1Gb/s-ms-MODELED |
| --- | --- | --- | --- | --- |
| p10_base | 346553002 | 8 | 27884.24 | 2932.424 |
| p10_both | 175941464 | 8 | 14235.317 | 1567.5317 |
| p13_fold | 143291396 | 8 | 11623.312 | 1306.3312 |
| p15_foldfull | 143291396 | 8 | 11623.312 | 1306.3312 |

## 5. Observations

### Facts

- The fold saves 32,650,068 B versus p10_both, but median local encoder time rose from 4107.648 to 4141.461 ms (p13_fold).
- Uploads account for 98.1624% of P15 traffic. R2 alone uploads 132,260,814 B (p15_foldfull).
- Server high-water RSS rose from 2332.46875 to 2607.96875 MiB (p15_foldfull).

### Interpretations

- Hypothesis. The extra rotations and masks offset some local serialization savings.
- Hypothesis. Allocation retention or a leak may contribute to rising RSS. Device-wide usage includes other workloads.
- Hypothesis. File caching and scheduling may explain some timing differences between binary paths.

## 6. Deviations and assumptions

Separate runs were not randomized or concurrent. P13 and P14 include local client activation capture in encoder wall time. P15 disables capture. The full run uses a single process pair and the earlier stability precautions. Model, length, checkpoint, thresholds and HEStd_128_classic context are unchanged. Client tensors stay under ignored build storage. P16 raw summaries regenerate tables without releasing tensors. No new dependency, custom encryption or rental.

## 7. Blockers and failures

No new correctness failure in P13-P17. The separate unused-ring vendor case still has `NTTtests.cu:1702: Failure` at `ASSERT_EQ(res_cpu, res_gpu)`. The historical `*** stack smashing detected ***: terminated` and `R1 failure: IPC peer closed` remain unexplained. One OpenMP server worker and a synchronization after serialization avoided the abort. See [blockers](BLOCKERS.md).

## 8. Open decisions

- Choose whether to prioritize measured local latency or traffic when selecting a default.
- Select the contribution framing, venue and license. Rental remains excluded.

## 9. UNVERIFIED

Real link performance, generalization beyond these samples, the causes of memory drift and the earlier failures, and performance on other hardware.

## 10. Suggested next steps

1. Measure probability upload costs under a real link.
2. Repeat the timing comparison with interleaved runs.
3. Investigate memory drift and the outstanding vendor mismatch independently.
