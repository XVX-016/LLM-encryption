"""Layer-zero SST-2 reference and local validation for both BERT-Tiny heads."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from datasets import load_dataset
from t2_2_approx import load_base_model
from t3_2_reference import BLK, HEAD_DIM, ROWS, SLOTS, bsgs_proj, sim_qk, unpack_proj

ROOT = Path("fhe/build/qk_heads")


def check(actual, expected, limit):
    assert actual.shape == expected.shape
    error = float(np.abs(actual - expected).max())
    if not error < limit:
        raise AssertionError((error, limit))
    return error


def cases(verify, r1):
    model, tok = load_base_model()
    bert = model.eval().bert.double()
    attn = bert.encoder.layer[0].attention.self
    dev = load_dataset("nyu-mll/glue", "sst2", split="validation")
    lengths = np.array([len(ids) for ids in tok(list(dev["sentence"]))["input_ids"]])
    chosen = np.argsort(lengths, kind="stable")[np.linspace(0, len(dev)-1, 10, dtype=int)]
    worst = np.zeros(4 if r1 else 3)
    measured = {}
    softmax_error = 0.0
    root = Path("fhe/build/r1") if r1 else ROOT
    root.mkdir(exist_ok=True, parents=True)
    if r1 and not verify:
        (root / "indices.txt").write_text(" ".join(map(str, chosen)))
    for idx in chosen:
        batch = tok(dev[int(idx)]["sentence"], padding="max_length", truncation=True,
                    max_length=ROWS, return_tensors="pt")
        x = bert.embeddings(batch["input_ids"])[0]
        q, k = attn.query(x), attn.key(x)
        scores = torch.bmm(q.reshape(ROWS, 2, HEAD_DIM).transpose(0, 1),
                           k.reshape(ROWS, 2, HEAD_DIM).permute(1, 2, 0))
        for head in range(2):
            path = root / f"{idx}_{head}"
            path.mkdir(parents=True, exist_ok=True)
            sl = slice(head*HEAD_DIM, (head+1)*HEAD_DIM)
            arrays = {"x": x.numpy()}
            packed = []
            for name, layer, target in (("q", attn.query, q), ("k", attn.key, k)):
                w = layer.weight[sl].T.numpy()
                b = layer.bias[sl].numpy()
                ref = arrays["x"] @ w + b
                check(ref, target[:, sl].numpy(), 1e-9)
                bias = np.zeros(SLOTS)
                bias.reshape(-1, BLK)[:HEAD_DIM, :ROWS] = b[:, None]
                v = bsgs_proj(arrays["x"], w/8) + bias/8
                check(unpack_proj(v)*8, ref, 1e-9)
                packed.append(v)
                arrays.update({"w"+name: w, "b"+name: b, name+"_ref": ref})
            arrays["s_ref"] = arrays["q_ref"] @ arrays["k_ref"].T
            check(arrays["s_ref"], scores[head].numpy(), 1e-9)
            check(sim_qk(*packed)*64, arrays["s_ref"], 1e-9)
            if r1:
                wv = attn.value.weight[sl].T.numpy()
                bv = attn.value.bias[sl].numpy()
                v = arrays["x"] @ wv + bv
                check(v, attn.value(x)[:, sl].numpy(), 1e-9)
                check(unpack_proj(bsgs_proj(arrays["x"], wv)) + bv, v, 1e-9)
                arrays.update(wv=wv, bv=bv, v_ref=v)
                mask = batch["attention_mask"].bool()
                probs = torch.softmax((scores[head]/HEAD_DIM**0.5).masked_fill(~mask, -torch.inf), -1)
                if verify:
                    got = np.fromfile(path / "s_got.bin").reshape(ROWS, ROWS)
                    logits = got / np.sqrt(HEAD_DIM)
                    logits[:, ~mask.numpy()[0]] = -np.inf
                    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
                    actual = exp / exp.sum(axis=1, keepdims=True)
                    softmax_error = max(softmax_error, check(actual, probs.numpy(), 1e-3))
                    actual.tofile(path / "probs.bin")
            if verify:
                errors = []
                for name in ("qksv" if r1 else "qks"):
                    ref = arrays[name+"_ref"]
                    actual = np.fromfile(path / (name+"_got.bin")).reshape(ref.shape)
                    errors.append(check(actual, ref, 1e-3))
                worst = np.maximum(worst, errors)
                measured[int(idx), head] = errors
            else:
                for name, data in arrays.items():
                    data.tofile(path / (name+".bin"))
                (path / "case.txt").write_text(f"{idx} {head} {lengths[idx]}\n")
    print("indices", chosen, "tokens before truncation", lengths[chosen])
    print("PASS", len(chosen)*2, "head cases", ("GPU max Q K S V" if r1 else "GPU max Q K S") if verify else "NumPy/PyTorch",
          worst if verify else "")
    if verify and r1:
        logs = Path("results/raw/r1.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in logs[-len(chosen):]]
        assert {r["index"] for r in rows} == set(chosen)
        for row in rows:
            assert row["ok"] and row["runs"] == 20
            for h in range(2):
                np.testing.assert_array_equal(row["errors_qksv"][h], measured[row["index"], h])
        print("Median of R1 medians ms", median(r["median_ms"] for r in rows))
        for field in ("gpu_peak_mib", "rss_peak_mib", "upload_bytes", "download_bytes"):
            print(field, min(r[field] for r in rows), max(r[field] for r in rows))
        print("PASS masked softmax, max error", softmax_error)
        print("PASS saved outputs and log values")
    elif verify:
        report(measured)


def report(measured):
    """Match the most recent complete run to the independently decrypted arrays."""
    logs = Path("results/raw/qk_heads.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in logs[-len(measured):]]
    assert {(r["validation_index"], r["head"]) for r in rows} == set(measured)
    for r in rows:
        assert r["ok"] and r["bias"] and r["weight_divisor"] == 8 and r["n_runs"] == 20
        errors = measured[r["validation_index"], r["head"]]
        np.testing.assert_array_equal(errors, [r["max_abs_err_"+n] for n in "qks"])
    for head in (0, 1):
        group = [r for r in rows if r["head"] == head]
        print("head", head, "examples", len(group),
              "max score error", max(r["max_abs_err_s"] for r in group),
              "median of per-example medians (ms)", median(r["latency_median_ms"] for r in group),
              "peak GPU MB", max(r["gpu_vram_peak_mb"] for r in group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--r1", action="store_true")
    args = parser.parse_args()
    with torch.no_grad():
        cases(args.verify, args.r1)
