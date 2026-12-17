# STATUS (agent: keep to 10 lines, overwrite each session)
Milestone/task: M1 / T1.1 skipped on this CPU-only machine; remaining tasks tagged [CPU-OK]/[GPU]
Done: Added [CPU-OK]/[GPU] tags to each remaining task in docs/TASKS.md, and added T1.4 (GPU memory/time probe at FIDESlib default params, [GPU]).
Broken / blocked: this Windows box has no NVIDIA GPU; T1.1 and all [GPU] tasks are blocked here; no CUDA installed here.
Next: Run [GPU] tasks on the RTX 4060 laptop after pulling from GitHub; this machine can run only [CPU-OK] tasks.
Machine: this Windows box = CPU-only (Intel UHD 770, 32 GB RAM, no NVIDIA GPU); RTX 4060 laptop = separate GPU machine. [GPU] tasks run there; [CPU-OK] tasks can run here.
Decisions made by human: backend = FIDESlib; hardware = RTX 4060 laptop GPU (VRAM to confirm on that machine); Cheddar citation-only (16 GB GPU minimum, cannot run on RTX 4060); GPU work only on laptop; seed label renamed.
Open questions: VRAM (on laptop), delta sentence (not recorded here), model + dataset (M2).
