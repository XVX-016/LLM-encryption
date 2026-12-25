# Verification
P0.3 WSL Ubuntu-22.04, from repo root
`cd third_party/FIDESlib/build && ./fideslib-test --gtest_filter=NTTTests/NTTTest.LimbBatchTestINTTtiming/3`
failed with `bash: line 1: cd: third_party/FIDESlib/build: No such file or directory`.
No binary found in home. Offline configure with
`cmake -S third_party/FIDESlib -B /tmp/cipherlm-ntt -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DFIDESLIB_COMPILE_TESTS=ON -DFETCHCONTENT_FULLY_DISCONNECTED=ON`
failed at CMakeLists.txt:208 with `Could not find a package configuration file provided by "OpenFHE" (requested version 1.6.1)`.
NTTtests.cu:1751 maps /3 to params64_16 (ParametrizedTest.cuh:274, logN 16, L 29, dnum 4). Both lines 1702 and 1745 assert ASSERT_EQ(res_cpu, res_gpu). See rerun below. Neither tested ring matches this case. Standalone tests use the installed libraries and compare independently decrypted squares only.

## Historical attention correctness stop
Pre-existing local results/raw/t3_2.jsonl has no passing row. The last row reports failed_stage=correctness and an empty error string. See generated values below. Exact invocation UNVERIFIED. Source usage is `./fhe/build/t3_2_qk <data_dir>`. Inspected JSONL and the matching T32_ERR and T32_RESULT lines in t3_2_stdout.txt. Subsequently corrected score scaling and validated both heads. See results/raw/qk4060.jsonl. The standalone square and projection checks do not validate the combined attention computation. No evidence establishes a common cause with the NTT failure.

## Pipeline
P4.1 tokenizer conversion raised `TypeError: 'list_iterator' object is not callable`. Explicit PyTorch tensor construction fixed it.
P4.3 `python model/pipeline.py --p43` stopped with `*** stack smashing detected ***: terminated`, `R1 failure: IPC peer closed`, `RuntimeError: Pipeline stopped after 16 of 872 examples`. Retained completed rows, validated the prefix and resumed with fresh sessions of at most twelve. Cause unresolved. During rebuild `cmake --build fhe/build --target r1 -j4` reported `std_function.h:288:7: internal compiler error: Segmentation fault`. Unchanged retry built successfully.

## Isolated rerun
`cmake -S third_party/FIDESlib -B /tmp/cipherlm-p43-ntt -DFIDESLIB_ARCH=89-real -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda -DOPENFHE_INSTALL_PREFIX=$HOME/openfhe-install -DFIDESLIB_COMPILE_TESTS=ON -DFIDESLIB_COMPILE_BENCHMARKS=OFF`
`cmake --build /tmp/cipherlm-p43-ntt --target fideslib-test -j2`
Created /tmp/opencode and ran a copy of the built binary with `--gtest_filter=NTTTests/NTTTest.LimbBatchTestINTTtiming/3`.
`NTTtests.cu:1702: Failure` at the res_cpu and res_gpu equality assertion. See results/raw/p03_vendor.jsonl. Root cause UNVERIFIED. This case uses a different ring from both inference configurations.

## P12 isolated reproduction
After P11, WSL `mkdir -p /tmp/opencode && ./fhe/build/p43_ntt_test --gtest_filter=NTTTests/NTTTest.LimbBatchTestINTTtiming/3` returned exit code 1 with `NTTtests.cu:1702: Failure` at `ASSERT_EQ(res_cpu, res_gpu)`. Same vendor build as P0.3. Experiments stopped here. See results/raw/p12.jsonl. Cause UNVERIFIED.
