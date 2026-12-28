"""Check the native signed-diagonal packing simulation against dense NumPy."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def check():
    with TemporaryDirectory() as tmp:
        binary = Path(tmp) / ("packing.exe" if os.name == "nt" else "packing")
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2",
                        str(Path(__file__).with_suffix(".cpp")), "-o", str(binary)], check=True)
        output = subprocess.check_output([str(binary)], text=True)

    q, k = np.sin(np.arange(2 * 2 * 32 * 64).reshape(2, 2, 32, 64) * .231)
    expected = q @ k.transpose(0, 2, 1)
    actual = np.asarray(output.split(), dtype=float).reshape(expected.shape)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)
    print("PASS signed diagonals and folded heads", actual.size, np.max(abs(actual - expected)))


if __name__ == "__main__":
    check()
