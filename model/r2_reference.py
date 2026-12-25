"""Prepare R1 inputs and verify R2 against layer-zero BERT-Tiny on SST-2."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from datasets import load_dataset

from qk_heads import cases, check
from t2_2_approx import load_base_model
from t3_2_reference import B, BLK, HEAD_DIM, IN_DIM, Q, ROWS, SLOTS, rot

ROOT = Path("fhe/build/r1")


def packed_round(p, v, w, b):
    # Each V occupies the low 64 blocks. Rotate the second into the high half.
    halves = np.zeros((2, IN_DIM, BLK))
    halves[:, :HEAD_DIM, :ROWS] = v.transpose(0, 2, 1)
    both = halves[0].ravel() + rot(halves[1].ravel(), SLOTS//2)
    context = np.zeros(SLOTS)
    for s in range(1-ROWS, ROWS):
        lanes = np.zeros((2, HEAD_DIM, BLK))
        r = np.arange(max(0, -s), min(ROWS, ROWS-s))
        lanes[:, :, r] = p[:, r, r+s][:, None, :]
        context += rot(both, s) * lanes.ravel()
    # Full-width diagonal projection, with pre-rotated giant steps.
    dense = np.zeros(SLOTS)
    cols = np.arange(IN_DIM)
    for giant in range(Q):
        acc = np.zeros(SLOTS)
        for baby in range(B):
            k = giant*B + baby
            if k >= IN_DIM:
                break
            diag = np.zeros((IN_DIM, BLK))
            diag[:, :ROWS] = w[(cols+k) % IN_DIM, cols, None]/8
            acc += rot(context, BLK*baby) * rot(diag.ravel(), -BLK*B*giant)
        dense += rot(acc, BLK*B*giant)
    return (context.reshape(IN_DIM, BLK)[:, :ROWS].T,
            dense.reshape(IN_DIM, BLK)[:, :ROWS].T*8 + b)


@torch.no_grad()
def main(verify):
    if not verify:
        cases(False, True)
    model, tok = load_base_model()
    bert = model.eval().bert.double()
    layer = bert.encoder.layer[0].attention
    dense, ln = layer.output.dense, layer.output.LayerNorm
    w, b = dense.weight.T.numpy(), dense.bias.numpy()
    dev = load_dataset("nyu-mll/glue", "sst2", split="validation")
    indices = list(map(int, (ROOT/"indices.txt").read_text().split()))
    if verify:
        records = [json.loads(line) for line in Path("results/raw/r2.jsonl").read_text().splitlines()[-len(indices):]]
        assert [r["index"] for r in records] == indices
    else:
        w.tofile(ROOT/"wo.bin")
        b.tofile(ROOT/"bo.bin")
    errors = []
    for i, idx in enumerate(indices):
        batch = tok(dev[idx]["sentence"], padding="max_length", truncation=True,
                    max_length=ROWS, return_tensors="pt")
        x = bert.embeddings(batch["input_ids"])[0]
        q, k, v = [proj(x).reshape(ROWS, 2, HEAD_DIM).transpose(0, 1)
                   for proj in (layer.self.query, layer.self.key, layer.self.value)]
        mask = batch["attention_mask"].bool()
        scores = (q @ k.transpose(1, 2))/HEAD_DIM**0.5
        p = torch.softmax(scores.masked_fill(~mask, -torch.inf), dim=-1)
        context = (p @ v).transpose(0, 1).reshape(ROWS, IN_DIM)
        y = dense(context)
        norm = ln(y+x)
        a, z = packed_round(p.numpy(), v.numpy(), w, b)
        check(a, context.numpy(), 1e-9)
        check(z, y.numpy(), 1e-9)
        path = ROOT/f"{idx}_0"
        refs = dict(p=p.numpy(), a=context.numpy(), y=y.numpy())
        if not verify:
            for name, val in refs.items():
                val.tofile(path/f"{name}_ref.bin")
            continue
        got = {n: np.fromfile(path/f"{n}_got.bin").reshape(val.shape) for n,val in refs.items()}
        e = [check(got[n], refs[n], 1e-3) for n in refs]
        row = records[i]
        assert row["ok"] and row["runs"] == 20
        np.testing.assert_array_equal(row["errors_pay"], e)
        residual = got["y"] + x.numpy()
        centered = residual - residual.mean(axis=-1, keepdims=True)
        variance = np.mean(centered**2, axis=-1, keepdims=True)
        actual = centered / np.sqrt(variance + ln.eps) * ln.weight.numpy() + ln.bias.numpy()
        e.append(check(actual, norm.numpy(), 1e-3))
        actual.tofile(path/"ln1.bin")
        errors.append(e)
    print("PASS packed two-head R2", indices)
    if verify:
        print("max errors probability, context, dense, residual+LN", np.max(errors, axis=0).tolist())
        print("median of per-input medians ms", median(r["median_ms"] for r in records))
        for key in ("upload_bytes","download_bytes","gpu_peak_mib","rss_peak_mib"):
            print(key, min(r[key] for r in records), max(r[key] for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    main(parser.parse_args().verify)
