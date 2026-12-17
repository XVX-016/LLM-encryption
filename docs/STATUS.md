# STATUS (agent: keep to 10 lines, overwrite each session)
Milestone/task: M1 / T1.2 blocked: FIDESlib configure fails, CUDA toolkit missing in WSL Ubuntu-22.04
Done: Cloned FIDESlib 2.2.0 (ba79c3c) to third_party/FIDESlib; verified README flag FIDESLIB_INSTALL_OPENFHE=ON; cmake configure failed.
First error: "CMake Error at CMakeLists.txt:84 (message): CUDA not found at /usr/local/cuda. Please install CUDA."
WSL env: Ubuntu-22.04, gcc 11.4.0, cmake 4.4.0, make, git present; nvcc missing; libgomp1 present; nvidia-smi works in WSL (driver 615.65.07, RTX 4060, 8188 MiB).
Command tried: cmake -S . -B build/fideslib -DFIDESLIB_INSTALL_OPENFHE=ON -DFIDESLIB_ARCH=89-real -DOPENFHE_INSTALL_PREFIX=$HOME/openfhe-install
Proposed fixes: 1) install CUDA Toolkit 12.x (12.4 matches laptop) in WSL so /usr/local/cuda exists; 2) rerun same configure command, then cmake --build build/fideslib -j4.
Next: T1.2 retry after CUDA install; then library tests.
Open questions: delta sentence, model + dataset (M2).
