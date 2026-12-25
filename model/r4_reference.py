"""Offline R4 packing, local PyTorch oracle and full layer-zero comparison."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import BertConfig, BertModel, BertTokenizer

from t3_2_reference import B, Q, ROWS, IN_DIM

ROOT = Path("fhe/build/r1")
FFN = 512


def check(x, ref, limit):
    assert x.shape == ref.shape
    error = np.abs(x - ref).max()
    if not error < limit:
        raise AssertionError((error, limit))
    return float(error)


def simulate(x, w, b, width):
    # For output column j the blocks j+128*t jointly visit every input column.
    sums = np.zeros((width, ROWS))
    blocks = np.arange(width)
    for start in range(0, FFN, width):
        tile = x[:, start:start+width].T
        baby = [np.roll(tile, -r, axis=0) for r in range(B)]
        for g in range(Q):
            inner = np.zeros_like(sums)
            for r in range(B):
                k = g*B+r
                if k >= IN_DIM:
                    break
                diag = w[start+(blocks+k) % width, blocks % IN_DIM]/8
                inner += np.roll(diag, g*B)[:, None] * baby[r]
            sums += np.roll(inner, -g*B, axis=0)
    step = IN_DIM
    while step < width:
        sums += np.roll(sums, -step, axis=0)
        step *= 2
    return sums[:IN_DIM].T*8 + b


@torch.no_grad()
def main(verify):
    name = "prajjwal1/bert-tiny"
    tok = BertTokenizer.from_pretrained(name)
    model = BertModel(BertConfig.from_json_file(hf_hub_download(name, "config.json")))
    sd = torch.load(hf_hub_download(name, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    model.load_state_dict({k[5:].replace(".gamma", ".weight").replace(".beta", ".bias"): v
                           for k, v in sd.items() if k.startswith("bert.") and k != "bert.embeddings.position_ids"})
    model.eval().double()
    output = model.encoder.layer[0].output
    ln = output.LayerNorm
    w, b = output.dense.weight.T.numpy(), output.dense.bias.numpy()
    assert w.shape == (FFN, IN_DIM)
    indices = list(map(int, (ROOT/"indices.txt").read_text().split()))
    dev = load_dataset("nyu-mll/glue", "sst2", split="validation")
    if not verify:
        for n, a in dict(w=w, b=b, gamma=ln.weight.numpy(), beta=ln.bias.numpy(),
                         eps=np.array([ln.eps])).items():
            a.tofile(ROOT/f"down_{n}.bin")
    refs = {}
    for idx in indices:
        batch = tok(dev[idx]["sentence"], padding="max_length", truncation=True,
                    max_length=ROWS, return_tensors="pt")
        refs[idx] = model(**batch, output_hidden_states=True).hidden_states[1][0].numpy()
    for width in (256, 512):
        if verify:
            rows = [json.loads(line) for line in Path("results/raw/r4.jsonl").read_text().splitlines()]
            rows = [r for r in rows if r["width"] == width][-len(indices):]
            assert [r["index"] for r in rows] == indices
        for i, idx in enumerate(indices):
            path = ROOT/f"{idx}_0"
            x = np.fromfile(path/f"gelu{width}.bin").reshape(ROWS, FFN)
            skip = np.fromfile(path/"ln1.bin").reshape(ROWS, IN_DIM)
            z = output.dense(torch.from_numpy(x)).numpy()
            y = output(torch.from_numpy(x), torch.from_numpy(skip)).numpy()
            check(simulate(x, w, b, width), z, 1e-9)
            check(y, refs[idx], 1e-3)
            for key, ref in dict(down=z, ln2=y, layer=refs[idx]).items():
                if not verify:
                    ref.tofile(path/f"{key}{width}_ref.bin")
                else:
                    file = "down" if key == "down" else "ln2"
                    got = np.fromfile(path/f"{file}{width}.bin").reshape(ROWS, IN_DIM)
                    err = check(got, ref, 1e-3)
                    assert rows[i]["ok"] and rows[i]["runs"] == 20
                    assert err == rows[i][key+"_error"]
        print("PASS", width, indices)
        if verify:
            for key in ("median_ms", "residual_ln_ms", "upload_bytes", "download_bytes",
                        "gpu_peak_mib", "rss_peak_mib", "down_error", "ln2_error", "layer_error", "rotations"):
                vals = [r[key] for r in rows]
                print(key, "median", median(vals), "max", max(vals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    main(parser.parse_args().verify)
