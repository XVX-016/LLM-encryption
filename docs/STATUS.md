Milestone/task: M1 / T1.1-T1.4 done
Done: T1.2 built FIDESlib 2.2.0 (ba79c3c) + patched OpenFHE 1.6.1 in WSL; library tests pass (4 fixed by /tmp/opencode).
T1.3: dot product 1.739 ms, polynomial 1.186 ms (median, 20 runs); max abs err 1.83e-12 / 4.07e-12; results/raw/t1_3.jsonl.
T1.4: context 1091.5 MB, keygen 1091.5 MB; 438 BERT-Tiny rotation keys OOM-killed; HMult 5.747 ms / 2371.5 MB, HRotate 5.308 ms / 2371.5 MB; bootstrap keygen fits.
Params: default paper set [2^16,29,59,4] is INSECURE_TOY (HEStd_NotSet), not a 128-bit preset.
GPU: RTX 4060 Laptop, driver 616.64, CUDA 12.4, clock 2025 MHz, temp 73 C.
Next: M2 planning (model + dataset) needs human decision.
Open questions: model + dataset (M2).