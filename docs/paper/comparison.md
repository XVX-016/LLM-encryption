| System | Hardware | Workload | Reported-result | Status |
| --- | --- | --- | --- | --- |
| CipherLM | RTX 4060 Laptop | BERT-Tiny SST-2 length 32 | 2610.534 ms median local, 13129960 B | MEASURED |
| [FIDESlib](https://arxiv.org/abs/2507.04775) | GPUs: NVIDIA RTX 4090 for main results | CKKS primitive | HMult 1.084 ms | NOT COMPARABLE |
| [Cheddar](https://arxiv.org/abs/2407.13055) | RTX 5090 | ResNet-20 | 0.72 s | NOT COMPARABLE |
| [Sylph](https://arxiv.org/abs/2601.18511) | 8 NVIDIA RTX PRO 6000 GPUs | Llama-3-8B | decode 18 s per output token | NOT COMPARABLE |
| [Perseus](https://eprint.iacr.org/2026/2735) | all Perseus measurements: one NVIDIA RTX PRO 6000 | Llama-3-8B | decode 7.8 s/token | NOT COMPARABLE |
| [Private and Verifiable Outsourcing](https://eprint.iacr.org/2026/1849) | two GCP VMs, each with 2× NVIDIA A100-80GB GPUs | Llama 2-70B | 5.21 s/token | NOT COMPARABLE |
| [POLARIS](https://eprint.iacr.org/2026/935) | 1× NVIDIA A100 GPU for all latency figures | BERT-Tiny | BERT-Tiny 18 s (24-token sequences) | NOT COMPARABLE |
| [Phantom](https://eprint.iacr.org/2023/049) | GPU with CUDA | GPU CKKS | unknown here | NOT COMPARABLE |
| [Terrazzo](https://eprint.iacr.org/2026/1870) | RTX 5090 |  BERT-base 128 tokens, one 256-input pass | 273.7 s | NOT COMPARABLE |
| [KeyMemRT](https://arxiv.org/abs/2601.18445) | CPU server: Intel Xeon Gold 6154, 72 cores, 512 GB RAM | memory study | unknown here | NOT COMPARABLE |
| [BXT](https://arxiv.org/abs/2609.04769) | simulated NVIDIA RTX A6000 | Logistic Regression and CNN | unknown here | NOT COMPARABLE |
| [Safhire](https://arxiv.org/abs/2509.01253) | CPU servers: (1) two AMD EPYC 7K62 CPUs | ResNet-20, assumed network, 1.25 MB/s, l=0 | Safhire 8-bit 175.2 s | NOT COMPARABLE |
| [THEMIS](https://opencryptology.org/2026/2264.pdf) | Intel Xeon Platinum 8473C, 52 cores, 104 threads | BERT-base, 12 layers, batch 256, length 128 | 400.06 s per input amortized | NOT COMPARABLE |
| [THE-X (arXiv 2206.00216)](https://arxiv.org/pdf/2206.00216) | not stated | BERT-tiny, 2 layers, hidden size 128. GLUE dev tasks and CoNLL2003 (§4.1 Evaluation Tasks, Tables 1 and 2). | End-to-end latency, traffic and round count not stated. SST-2 accuracy 82.45% baseline and 82.11% HE (Table 1, §4.3 Approximation Results). | NOT COMPARABLE |
| [EncFormer (2604.09975)](https://arxiv.org/pdf/2604.09975) | Single NVIDIA A100 for compute | BERT-base, 128 tokens | Table VIII, 2.1 min LAN and 8.9 min WAN3, 2.2 GB | NOT COMPARABLE |
| [SoK Private Transformer-Based Model Inference (2026/491)](https://opencryptology.org/2026/491.pdf) | Reproduction platform Xeon Gold 6238R and NVIDIA A10 | Powerformer BERT-Base, 128 tokens | Table 7 reports 900 s for reproduced GPU Powerformer | NOT COMPARABLE |
| [Tricycle (2025/1200)](https://opencryptology.org/2025/1200.pdf) | A100 80 GB, HEaaN generation 1 v0.3.0 | BERT-Tiny and BERT-Base, 128 tokens | Table 6, Tiny 4.39 s and Base 100.55 s | NOT COMPARABLE |
