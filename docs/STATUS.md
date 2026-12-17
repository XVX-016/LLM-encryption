# STATUS (agent: keep to 10 lines, overwrite each session)
Milestone/task: M0 / T0.1b PDF rows done (FIDESlib, Perseus, 2026/1849, Cheddar) + HEaaN openness check
Done: Filled FIDESlib row + notes (transformer ops, [N,L,Δ,dnum], key sizes), Perseus from ePrint PDF, 2026/1849 from ePrint PDF, Cheddar from arXiv v2; checked HEaaN not open (GPU version on request, non-commercial).
Broken / blocked: none.
Next: Human: run nvidia-smi to confirm RTX 4060 laptop VRAM, note laptop RAM, and spot-check new rows against PDFs; then draft and approve the one-sentence delta (T0.3). M0 is accepted after that.
Decisions made by human: backend = FIDESlib; hardware = RTX 4060 laptop GPU (VRAM to confirm with nvidia-smi); Cheddar repo states a 16 GB GPU minimum, so it cannot run on this GPU: citation-only, use published numbers, flag different hardware; seed label renamed.
Open questions: VRAM, delta sentence, model + dataset (M2).
