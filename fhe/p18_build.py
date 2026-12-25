"""Build a private FIDESlib copy in WSL. Run from the repository root."""
from pathlib import Path
import shutil
import subprocess
import tempfile

root=Path(tempfile.mkdtemp(prefix="cipherlm-p18-"))
src=root/"src"
build=root/"build"
prefix=Path("fhe/build/p18-install").resolve()
print(root,flush=True)
shutil.copytree("third_party/FIDESlib",src,ignore=shutil.ignore_patterns(".git","build","cmake-build-*"))


def replace(path,old,new):
    p=src/"src"/path
    text=p.read_text()
    assert text.count(old)==1,(path,old)
    p.write_text(text.replace(old,new))


# Graph executions retain their own digit arrays. Only uncaptured work
# allocates a temporary every time. The computation streams join s above.
replace("CKKS/LimbPartitionMGPU.cu","    // digits.free(s);\n    cudaEventDestroy(ev);",
        "    if (!GRAPH_CAPTURE) cudaFreeAsync(digits, s.ptr());\n    cudaEventDestroy(ev);")
# Both calls assign the same handle. Keep the explicit flags API.
replace("CudaUtils.cu","    cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);\n    cudaEventCreate(&ev, cudaEventDisableTiming);",
        "    cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);")
# Use smaller slabs for cached power-of-two requests up to 256 MiB.
replace("CudaUtils.cu","    uint64_t MBs = 1024;",
        "    uint64_t MBs = bytes <= 64 * 1024 * 1024 ? 64 : (bytes <= 256 * 1024 * 1024 ? 256 : 1024);")


def run(*args):
    subprocess.run(args,check=True)


run("cmake","-S",src,"-B",build,"-DFIDESLIB_ARCH=89-real",
    "-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc","-DCUDAToolkit_ROOT=/usr/local/cuda",
    f"-DOPENFHE_INSTALL_PREFIX={Path.home()}/openfhe-install",f"-DFIDESLIB_INSTALL_PREFIX={prefix}",
    "-DFIDESLIB_COMPILE_TESTS=OFF","-DFIDESLIB_COMPILE_BENCHMARKS=OFF")
run("cmake","--build",build,"--target","fideslib","-j2")
run("cmake","--install",build)
run("cmake","-S","fhe","-B","fhe/build/p18",f"-DFIDESLIB_PREFIX={prefix}")
run("cmake","--build","fhe/build/p18","--target","r1","-j2")
