# STATUS (agent: keep to 10 lines, overwrite each session)
Milestone/task: M0 / check 2601.18511 PDF tables and 935 row (done)
Done: Confirmed Table 1 (20 s prefill, 18 s decode on 8 RP6000) and Table 5 (13.0 -> 52.0/58.0 GiB). 3.55 -> 0.55 s is per-layer prefill, 1 GPU vs 8 GPUs. Weight memory is converted plaintext projection weights. Updated 935 row from PDF.
Broken / blocked: none.
Next: T0.1b for FIDESlib (arXiv 2507.04775) with extra lines: transformer ops (matmul, rotations, polynomial evaluation) + memory figures; parameter sets (N, log Q, dnum) + key and ciphertext memory if reported; then Perseus (2026/2735), 2026/1849, one per session. Later check HEaaN openness. Then human writes the delta sentence.
Decisions made by human: backend = FIDESlib; hardware = RTX 4060 laptop GPU (VRAM to confirm with nvidia-smi); Cheddar repo states a 16 GB GPU minimum, so it cannot run on this GPU: citation-only, use published numbers, flag different hardware; seed label renamed.
Open questions: delta sentence, VRAM, model + dataset (M2).
