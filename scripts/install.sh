#!/usr/bin/env bash
# Run with bash as root in a fresh Ubuntu 22.04 container at the archive root.
# Native base nvidia/cuda:12.4.1-devel-ubuntu22.04 with --gpus all
# sha256:da6791294b0b04d7e65d87b7451d6f2390b4d36225ab0701ee7dfec5769829f5
set -euo pipefail
test -f fhe/p18_build.py
if [[ ${1:-} == replay ]]; then
    # Supply the README model and dataset caches in the container first.
    export HF_HUB_OFFLINE=1
    # Windows users should dereference snapshot symlinks before docker cp.
    # Preserve refs/main and snapshots/<revision>/{config.json,vocab.txt,pytorch_model.bin}.
    if [[ ! -f fhe/build/p4/best.pt ]]; then
        python3 model/t2_1_baseline.py --save-best --no-record
    fi
    run=$(mktemp -d)
    echo "Replay output $run/results/raw"
    mkdir -p "$run/results/raw"
    ln -s "$PWD/fhe" "$PWD/model" "$run/"
    cd "$run"
    python3 model/pipeline.py --transport phase
    exit 0
fi
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends make python3 python-is-python3
make reproduce
if [[ ${1:-} == tables ]]; then exit 0; fi
test -x /usr/local/cuda/bin/nvcc
apt-get install -y --no-install-recommends git ca-certificates build-essential python3-pip
python3 -m pip install cmake==4.4.0
f=third_party/FIDESlib
git clone https://github.com/CAPS-UMU/FIDESlib.git "$f"
git -C "$f" checkout --detach ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad
o="$f/deps/openfhe-src"
git clone --branch v1.6.1 --recursive https://github.com/openfheorg/openfhe-development.git "$o"
test "$(git -C "$o" rev-parse HEAD)" = b59e1f291965f14fbee5172cd83a20f5b856204f
git -C "$o" apply ../fideslib-1.6.1-compile.patch
cmake -S "$o" -B "$o/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_STATIC=ON -DCMAKE_INSTALL_PREFIX="$HOME/openfhe-install"
cmake --build "$o/build" -j2
cmake --install "$o/build"
cmake -S "$f" -B "$f/build" -DFIDESLIB_ARCH=89-real \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda \
  -DOPENFHE_INSTALL_PREFIX="$HOME/openfhe-install" -DFIDESLIB_INSTALL_PREFIX="$HOME/fideslib-install" \
  -DFIDESLIB_COMPILE_TESTS=OFF -DFIDESLIB_COMPILE_BENCHMARKS=OFF
cmake --build "$f/build" --target fideslib -j2
cmake --install "$f/build"
cmake -S fhe -B fhe/build
cmake --build fhe/build --target r1 -j4
python3 fhe/p18_build.py
python3 -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
python3 -m pip install numpy==2.2.6 transformers==5.15.0 datasets==5.0.1 huggingface_hub==1.33.0
python3 tests/test_numpy.py
