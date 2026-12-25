"""P3.5. Recheck saved wide layer-zero outputs and drive the second encoder layer."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import BertConfig, BertModel, BertTokenizer

from r2_reference import packed_round
from r3_reference import simulate as expand
from r4_reference import simulate as contract, check
from t3_2_reference import bsgs_proj, unpack_proj, sim_qk, ROWS, BLK, HEAD_DIM, IN_DIM

FIRST = Path("fhe/build/r1")
ROOT = Path("fhe/build/layer1")
RAW = Path("results/raw")
LIMIT = 1e-3


def rows(file):
    return [json.loads(line) for line in (RAW/file).read_text().splitlines()]


def load(path, shape):
    return np.fromfile(path).reshape(shape)


def report(indices):
    logs = rows("layer1.jsonl")
    for n in range(1, 5):
        for width in ([256, 512] if n >= 3 else [None]):
            def select(records, layer):
                batch = [r for r in records if r["layer"] == layer and r["task"] == f"P3.{n}"
                         and r.get("width") == width][-len(indices):]
                assert [r["index"] for r in batch] == indices
                assert all(r["ok"] and r["runs"] == 20 for r in batch)
                return batch
            base = select(rows(f"r{n}.jsonl"), 0)
            current = select(logs, 1)
            for a, b in zip(base, current):
                for key in ("security", "ring_dim", "dnum", "upload_bytes", "download_bytes",
                            "rotations", "relinearizations"):
                    assert a[key] == b[key], (key, a[key], b[key])
                if n == 2:
                    assert a["r1_score_bytes"] == b["r1_score_bytes"]
                path = ROOT/f"{b['index']}_0"

                def saved(folder, name, ref, got):
                    expected = np.fromfile(folder/f"{ref}_ref.bin")
                    assert expected.size, name
                    return check(np.fromfile(folder/f"{got}.bin"), expected, LIMIT)

                if n == 1:
                    for h in (0,1):
                        folder = ROOT/f"{b['index']}_{h}"
                        err = [saved(folder, k, k, k+"_got") for k in "qksv"]
                        np.testing.assert_array_equal(err, b["errors_qksv"][h])
                elif n == 2:
                    err = [saved(path, k, k, k+"_got") for k in "pay"]
                    np.testing.assert_array_equal(err, b["errors_pay"])
                elif n == 3:
                    for k in ("up", "gelu"):
                        assert saved(path, k, k, f"{k}{width}") == b[k+"_error"]
                else:
                    for k in ("down", "ln2", "layer"):
                        got = "down" if k == "down" else "ln2"
                        assert saved(path, k, f"{k}{width}", f"{got}{width}") == b[k+"_error"]
            times = [median(r["median_ms"] for r in batch) for batch in (base, current)]
            print("round", n, "width", width, "count", len(current), "ms layer0 layer1", *times,
                  "delta", times[1]-times[0], "peak MiB", max(r["gpu_peak_mib"] for r in current))


@torch.no_grad()
def main(stage):
    name = "prajjwal1/bert-tiny"
    tok = BertTokenizer.from_pretrained(name)
    model = BertModel(BertConfig.from_json_file(hf_hub_download(name, "config.json")))
    sd = torch.load(hf_hub_download(name, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    model.load_state_dict({k[5:].replace(".gamma", ".weight").replace(".beta", ".bias"): v
                           for k,v in sd.items() if k.startswith("bert.") and k != "bert.embeddings.position_ids"})
    model.eval().double()
    first, second = model.encoder.layer
    a = second.attention
    down = second.output
    up = second.intermediate.dense
    wo = a.output.dense
    ln = down.LayerNorm
    for k, v in second.named_parameters():
        if v.ndim == 2:
            assert not torch.equal(v, first.get_parameter(k)), k
    dev = load_dataset("nyu-mll/glue", "sst2", split="validation")
    indices = list(map(int, (FIRST/"indices.txt").read_text().split()))
    old = [r for r in rows("r4.jsonl") if r["width"] == 512][-len(indices):]
    assert [r["index"] for r in old] == indices
    prepare = stage == "prepare"
    verify = stage == "verify"
    if prepare:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT/"indices.txt").write_text(" ".join(map(str, indices)))
        for key, val in dict(wo=wo.weight.T, bo=wo.bias, up_w=up.weight.T, up_b=up.bias,
                             down_w=down.dense.weight.T, down_b=down.dense.bias,
                             down_gamma=ln.weight, down_beta=ln.bias).items():
            val.numpy().tofile(ROOT/f"{key}.bin")
        np.array([ln.eps]).tofile(ROOT/"down_eps.bin")
    maxima = {}
    def record(key, actual, ref):
        maxima[key] = max(maxima.get(key, 0), check(actual, ref, LIMIT))

    for i, idx in enumerate(indices):
        batch = tok(dev[idx]["sentence"], padding="max_length", truncation=True,
                    max_length=ROWS, return_tensors="pt")
        hidden = model(**batch, output_hidden_states=True).hidden_states
        x = load(FIRST/f"{idx}_0/ln2512.bin", (ROWS, IN_DIM))
        assert old[i]["ok"] and check(x, hidden[1][0].numpy(), LIMIT) == old[i]["layer_error"]
        t = torch.from_numpy(x)
        projs = [a.self.query, a.self.key, a.self.value]
        q,k,v = [f(t).reshape(ROWS,2,HEAD_DIM).transpose(0,1) for f in projs]
        scores = q @ k.transpose(1,2)
        mask = batch["attention_mask"].bool()
        prob = torch.softmax((scores / HEAD_DIM**0.5).masked_fill(~mask, -torch.inf), -1)
        ctx = (prob @ v).transpose(0,1).reshape(ROWS,IN_DIM)
        y = wo(ctx)
        skip = a.output.LayerNorm(t+y)
        z = up(skip)
        gelu = second.intermediate(skip)
        dense = down.dense(gelu)
        end = down(gelu, skip)
        check(end.numpy(), hidden[2][0].numpy(), LIMIT)
        path = ROOT/f"{idx}_0"
        for h in (0,1):
            folder = ROOT/f"{idx}_{h}"
            if prepare:
                folder.mkdir(exist_ok=True)
                x.tofile(folder/"x.bin")
                (folder/"case.txt").write_text(f"{idx} {h} {int(mask.sum())}\n")
            packed = []
            for key, proj, target in zip("qkv", projs, (q,k,v)):
                sl = slice(h*HEAD_DIM,(h+1)*HEAD_DIM)
                w, b = proj.weight[sl].T.numpy(), proj.bias[sl].numpy()
                if prepare:
                    w.tofile(folder/f"w{key}.bin")
                    b.tofile(folder/f"b{key}.bin")
                    lanes = bsgs_proj(x, w)
                    lanes.reshape(-1, BLK)[:HEAD_DIM,:ROWS] += b[:,None]
                    check(unpack_proj(lanes),target[h].numpy(),1e-9)
                    packed.append(lanes)
            if prepare:
                check(sim_qk(*packed[:2]),scores[h].numpy(),1e-9)
            for key, target in zip("qksv",(q,k,scores,v)):
                ref = target[h].numpy()
                if prepare:
                    ref.tofile(folder/f"{key}_ref.bin")
                elif verify:
                    record("R1 "+key, load(folder/f"{key}_got.bin",ref.shape),ref)

        if prepare:
            c, o = packed_round(prob.numpy(),v.numpy(),wo.weight.T.numpy(),wo.bias.numpy())
            check(c,ctx.numpy(),1e-9)
            check(o,y.numpy(),1e-9)
            for key, target in dict(p=prob,a=ctx,y=y,up=z,gelu=gelu).items():
                target.numpy().tofile(path/f"{key}_ref.bin")
            for width in (256,512):
                check(expand(skip.numpy(),up.weight.T.numpy(),up.bias.numpy(),width),z.numpy(),1e-9)
                check(contract(gelu.numpy(),down.dense.weight.T.numpy(),down.dense.bias.numpy(),width),
                      dense.numpy(),1e-9)
                for key, target in dict(down=dense,ln2=end,layer=hidden[2][0]).items():
                    target.numpy().tofile(path/f"{key}{width}_ref.bin")
            continue

        for key, target in dict(p=prob,a=ctx,y=y).items():
            record("R2 "+key, load(path/f"{key}_got.bin",target.shape),target.numpy())
        # Client residual uses only the actual decrypted R2 output and saved input.
        residual = x + load(path/"y_got.bin", x.shape)
        centered = residual - residual.mean(axis=1, keepdims=True)
        norm = a.output.LayerNorm
        actual = centered / np.sqrt((centered**2).mean(axis=1, keepdims=True)+norm.eps)
        actual = actual * norm.weight.numpy() + norm.bias.numpy()
        record("R2 ln1", actual, skip.numpy())
        if not verify:
            actual.tofile(path/"ln1.bin")
            continue
        np.testing.assert_array_equal(actual,load(path/"ln1.bin",x.shape))
        for width in (256,512):
            for key, ref in dict(up=z,gelu=gelu,down=dense,ln2=end).items():
                record(f"{key}{width}",load(path/f"{key}{width}.bin",ref.shape),ref.numpy())
            record(f"two layers {width}",load(path/f"ln2{width}.bin",x.shape),hidden[2][0].numpy())
    if verify:
        report(indices)
    print("PASS",stage,indices)
    if maxima:
        print(maxima)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare","after-r2","verify"])
    main(parser.parse_args().stage)
