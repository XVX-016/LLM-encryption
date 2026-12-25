T1.10 depth 5, dnum 1 reports 3 MiB in results/raw/t1_10.jsonl. Fresh payload check gives 3 MiB. Serialization overhead excluded.
T1.4c stdout-only records in results/raw/t1_4c_stdout.txt follow. Exclude from JSONL aggregates.
T14C tag=toy32_shared sec=INSECURE_TOY (HEStd_NotSet) depth=29 nkeys=32 gpu_mb=6451.5 smi_mb=5453 rss_mb=6760.1 hmult_median_ms=7.7544 hrotate_median_ms=5.45691 rot_shift=1 hr_ok=1
T14C tag=128_16_shared sec=HEStd_128_classic depth=24 nkeys=16 gpu_mb=6583.5 smi_mb=5585 rss_mb=7117.75 hmult_median_ms=9.84244 hrotate_median_ms=9.02184 rot_shift=1 hr_ok=1

## Isolated rerun
`cmake -S third_party/FIDESlib -B /tmp/cipherlm-p43-ntt -DFIDESLIB_ARCH=89-real -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda -DOPENFHE_INSTALL_PREFIX=$HOME/openfhe-install -DFIDESLIB_COMPILE_TESTS=ON -DFIDESLIB_COMPILE_BENCHMARKS=OFF`
`cmake --build /tmp/cipherlm-p43-ntt --target fideslib-test -j2`
Created /tmp/opencode and ran a copy of the built binary with `--gtest_filter=NTTTests/NTTTest.LimbBatchTestINTTtiming/3`.
`NTTtests.cu:1702: Failure` at the res_cpu and res_gpu equality assertion. See results/raw/p03_vendor.jsonl. Root cause UNVERIFIED. This case uses a different ring from both inference configurations.
