"""T3.0 plaintext C++17 packing simulation with independent NumPy checks."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def project(binary, mode, x, weights, step):
    n, m = weights.shape
    values = np.concatenate((x, weights.ravel()))
    output = subprocess.check_output(
        [binary, "project", mode, str(n), str(m), str(step)],
        input=" ".join(map(repr, values.tolist())), text=True)
    y, shifts = output.splitlines()
    return np.asarray(y.split(), dtype=float), list(map(int, shifts.split()))


def check_projections(binary, hoisted):
    rng = np.random.default_rng(43 if hoisted else 42)
    worst = 0.0
    for n, m in [(128, 128), (128, 512), (512, 128), (64, 32), (32, 64),
                 (7, 17), (1, 1)]:
        x = rng.standard_normal(n)
        weights = rng.standard_normal((n, m))
        reference = x @ weights
        # Check the native plan independently, including the tie break.
        step = min(range(1, n + 1), key=lambda b: b - 1 + (n - 1) // b)
        baby = list(range(1, step))
        giant = list(range(step, n, step))
        chunks = (m + n - 1) // n
        expected = {"hoisted": baby + giant * chunks} if hoisted else {
            "naive": list(range(1, n)) * chunks,
            "blocked": (baby + giant) * chunks,
        }
        for mode, shifts in expected.items():
            actual, trace = project(binary, mode, x, weights, step)
            if trace != shifts or actual.shape != reference.shape:
                raise AssertionError((mode, n, m, trace))
            error = np.max(np.abs(actual - reference))
            if not error < 1e-9:
                raise AssertionError((mode, n, m, error))
            worst = max(worst, error)
    print(f"PASS projections, max_abs_err={worst:.3e}")


def reference_loads(sequence, capacity):
    cache = []
    loads = 0
    for shift in sequence:
        if shift in cache:
            cache.remove(shift)
        else:
            loads += 1
            if len(cache) == capacity:
                cache.pop(0)
        cache.append(shift)
    return loads


def check_cache(records, revised):
    layer = next(r for r in records if r["metric"] == "hoisted_bsgs_layer_schedule")
    trace = layer["ordered_hr_sequence"]
    counts = Counter(trace)
    if {str(k): v for k, v in counts.items()} != layer["hr_counts_by_shift"]:
        raise AssertionError("wrong per-shift totals")
    previous = len(trace)
    for row in records:
        if row["metric"] != "lru_key_cache":
            continue
        k, loads = row["capacity_keys"], row["key_loads"]
        if loads != reference_loads(trace, k) or loads > previous:
            raise AssertionError((k, loads))
        if k >= len(counts) and loads != len(counts):
            raise AssertionError("unexpected evictions")
        previous = loads
    if revised:
        del layer["ordered_hr_sequence"]  # Preserve the archived T3.0c schema.
    print("PASS cache sweep")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--t3-0b", action="store_true")
    mode.add_argument("--t3-0c", action="store_true")
    parser.add_argument("--kmin", type=int, default=4)
    parser.add_argument("--kmax", type=int, default=60)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    suffix = "c" if args.t3_0c else "b" if args.t3_0b else ""
    if not 0 < args.kmin <= args.kmax:
        parser.error("expected 0 < kmin <= kmax")
    output = args.out or Path(f"results/raw/t3_0{suffix}.jsonl")
    with TemporaryDirectory() as tmp:
        binary = Path(tmp) / ("slots.exe" if os.name == "nt" else "slots")
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2",
                        str(Path(__file__).with_suffix(".cpp")), "-o", str(binary)], check=True)
        if not args.t3_0c:
            check_projections(binary, args.t3_0b)
        cmd = [binary, "report" + suffix, str(args.kmin), str(args.kmax)]
        records = [json.loads(line) for line in subprocess.check_output(cmd, text=True).splitlines()]
        if suffix:
            check_cache(records, args.t3_0c)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = ""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf8") as stream:
        for row in records:
            print(json.dumps({"git_commit": commit, **row}), file=stream)
    print("WROTE", output)


if __name__ == "__main__":
    main()
