Milestone/task: M1 / T1.4 probe fixed (host RAM vs GPU VRAM separated)
Done: T1.4 probe logs GPU VRAM and host RSS separately; rotation_keys_peak_mb removed.
438-key run: killed by host RAM during EvalRotateKeyGen (host RSS 11326 MB, avail 41.7 MB; GPU VRAM 1091.5/8188 MB).
Max verified subset: 68/438 BERT-Tiny shifts complete; K=70 stopped at LoadContext >4 min; K=80 killed at LoadContext.
With 68 keys: HMult 120.024 ms (host RSS 11361.6 MB, GPU 8187.5 MB); HRotate 100.604 ms (host RSS 11274.4 MB, GPU 8187.5 MB); bootstrap keygen fit.
Params: default paper set [2^16,29,59,4] is INSECURE_TOY (HEStd_NotSet).
Results: results/raw/t1_4.jsonl, shifts: results/raw/t1_4_shifts.txt.
Next: M2 planning (model + dataset) needs human decision.