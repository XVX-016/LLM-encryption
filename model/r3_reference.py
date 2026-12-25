"""Offline R3 reference, slot simulation and verification of both output layouts."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from qk_heads import check
from t2_2_approx import load_base_model
from t3_2_reference import B, Q, ROWS, IN_DIM

ROOT = Path("fhe/build/r1")
OUT = 512


def simulate(x, w, bias, width):
    # Each block contains all sequence rows. Repeat X across the output blocks.
    packed = np.tile(x.T, (width // IN_DIM, 1))
    babies = [np.roll(packed, -r, axis=0) for r in range(B)]
    parts = []
    for start in range(0, OUT, width):
        cols = np.arange(start, start+width)
        acc = np.zeros_like(packed)
        for g in range(Q):
            inner = np.zeros_like(packed)
            for r in range(B):
                k = g*B+r
                if k >= IN_DIM:
                    break
                diagonal = w[(cols+k) % IN_DIM, cols]/8
                inner += babies[r] * np.roll(diagonal, g*B)[:, None]
            acc += np.roll(inner, -g*B, axis=0)
        parts.append((acc.T + bias[cols]/8)*8)
    return np.concatenate(parts, axis=1)


@torch.no_grad()
def main(verify):
    model, _ = load_base_model()
    layer = model.eval().bert.encoder.layer[0].intermediate.double()
    w = layer.dense.weight.T.numpy()
    bias = layer.dense.bias.numpy()
    assert w.shape == (IN_DIM, OUT)
    indices = list(map(int, (ROOT/"indices.txt").read_text().split()))
    if not verify:
        w.tofile(ROOT/"up_w.bin")
        bias.tofile(ROOT/"up_b.bin")
    for width in (256, 512):
        if verify:
            rows = [json.loads(line) for line in Path("results/raw/r3.jsonl").read_text().splitlines()]
            rows = [r for r in rows if r["width"] == width][-len(indices):]
            assert [r["index"] for r in rows] == indices
        for i, idx in enumerate(indices):
            path = ROOT/f"{idx}_0"
            x = np.fromfile(path/"ln1.bin").reshape(ROWS, IN_DIM)
            t = torch.from_numpy(x)
            z = layer.dense(t).numpy()
            y = layer(t).numpy()
            check(x @ w + bias, z, 1e-9)
            check(simulate(x, w, bias, width), z, 1e-9)
            check(torch.nn.functional.gelu(torch.from_numpy(z), approximate="none").numpy(), y, 1e-9)
            for name, ref in (("up", z), ("gelu", y)):
                if not verify:
                    if width == 256:
                        ref.tofile(path/f"{name}_ref.bin")
                    continue
                got = np.fromfile(path/f"{name}{width}.bin").reshape(ROWS, OUT)
                err = check(got, ref, 1e-3)
                assert rows[i]["ok"] and rows[i]["runs"] == 20
                assert err == rows[i][name+"_error"]
        print("PASS", width, indices)
        if verify:
            for key in ("median_ms", "gelu_ms", "upload_bytes", "download_bytes",
                        "gpu_peak_mib", "rss_peak_mib", "up_error", "gelu_error", "rotations"):
                values = [r[key] for r in rows]
                print(key, "median", median(values), "max", max(values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    main(parser.parse_args().verify)
