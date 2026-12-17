# ENV (measured versions, one section per machine)

## Laptop (RTX 4060)

Measured on 2026-12-17 with the commands shown.

### Windows (Git Bash)

#### `nvidia-smi`

```
Thu Dec 17 19:02:00 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 616.64                 KMD Version: 616.64        CUDA UMD Version: 13.4     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                  Driver-Model | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 4060 ...  WDDM  |   00000000:01:00.0 Off |                  N/A |
| N/A   59C    P0             14W /   76W |       0MiB /   8188MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
```

- Driver: 616.64 (KMD 616.64, CUDA UMD 13.4)
- VRAM: 8188 MiB total
- Baseline VRAM in use (idle, no processes): 0 MiB

#### `nvidia-smi --query-gpu=compute_cap --format=csv`

```
compute_cap
8.9
```

#### `nvcc --version`

```
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2024 NVIDIA Corporation
Built on Tue_Feb_27_16:28:36_Pacific_Standard_Time_2024
Cuda compilation tools, release 12.4, V12.4.99
Build cuda_12.4.r12.4/compiler.33961263_0
```

#### `gcc --version`

```
gcc.exe (Rev8, Built by MSYS2 project) 15.2.0
```

#### `cmake --version`

Not available: `cmake: command not found`.

#### `free -h`

Not available: `free: command not found`.

#### `lsb_release -a`

Not available: `lsb_release: command not found`.

#### `uname -r`

```
3.6.10-5a1665c8.x86_64
```

### WSL (Ubuntu 22.04)

Measured on 2026-12-17 inside `wsl.exe -d Ubuntu-22.04 -- bash -lc ...`.

#### Ubuntu version

```
PRETTY_NAME="Ubuntu 22.04.5 LTS"
VERSION_ID="22.04"
VERSION="22.04.5 LTS (Jammy Jellyfish)"
```

#### `gcc --version`

```
gcc (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0
```

#### `cmake --version`

```
cmake version 4.4.0
```

#### `nvcc --version`

```
Cuda compilation tools, release 12.4, V12.4.131
```

#### `uname -r`

```
6.6.87.2-microsoft-standard-WSL2
```
