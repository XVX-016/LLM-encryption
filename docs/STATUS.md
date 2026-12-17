Milestone/task: M1 / T1.2b environment and test re-check
ENV: docs/ENV.md labels Windows values and adds WSL Ubuntu 22.04.5, gcc 11.4.0, cmake 4.4.0, nvcc 12.4.131, uname 6.6.87.2-microsoft-standard-WSL2.
FIDESlib OpenFHECompatTests.*: 75 passed, 0 failed with /tmp/opencode; 71 passed, 4 failed without it.
4 failures need /tmp/opencode because tests read/write /tmp/opencode/*.bin and do not create the directory.
Core fideslib-test (filtered, 396 tests): 391 passed, 4 skipped, 1 failed (NTT LimbBatchTestINTTtiming/3); 5 multi-GPU/NCCL tests excluded; full suite stopped during bootstrap/timing suites (24/88 bootstrap passed).
T1.3 GPU path confirmed: nvidia-smi listed t1_3_toy PIDs and up to 1175 MiB VRAM during 5 runs.
Next: investigate NTT LimbBatchTestINTTtiming/3 failure; finish remaining FIDESlib bootstrap/timing suites.
