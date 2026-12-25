"""P4.1 CPU client and paired PyTorch test. Run from the repository root on Windows."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

ROOT = Path("fhe/build/p4")
PRIVATE = ROOT/"client"
PUBLIC = ROOT/"public"
NAME = "prajjwal1/bert-tiny"


def put(folder, name, tensor):
    folder.mkdir(exist_ok=True, parents=True)
    tensor.contiguous().numpy().tofile(folder/(name+".bin"))


def export_weights(bert):
    for i, layer in enumerate(bert.encoder.layer):
        server = PUBLIC/str(i)
        client = PRIVATE/str(i)
        a = layer.attention
        for h in range(2):
            sl = slice(h*64, (h+1)*64)
            for name, proj in zip("qkv", (a.self.query, a.self.key, a.self.value)):
                folder = server/f"0_{h}"
                put(folder, "w"+name, proj.weight[sl].T)
                put(folder, "b"+name, proj.bias[sl])
        for name, proj in (("o", a.output.dense), ("up", layer.intermediate.dense),
                           ("down", layer.output.dense)):
            put(server, "wo" if name == "o" else name+"_w", proj.weight.T)
            put(server, "bo" if name == "o" else name+"_b", proj.bias)
        for prefix, ln in (("attn", a.output.LayerNorm), ("ffn", layer.output.LayerNorm)):
            put(client, prefix+"_gamma", ln.weight)
            put(client, prefix+"_beta", ln.bias)
            put(client, prefix+"_eps", torch.tensor([ln.eps], dtype=torch.double))


def classify(model, hidden):
    return model.classifier(model.dropout(model.bert.pooler(hidden)))


def compare(x, ref, limit):
    err = (x-ref).abs().max().item()
    if x.shape != ref.shape or not err < limit:
        raise AssertionError((x.shape, ref.shape, err, limit))
    return err


FULL = Path("results/raw/p4_3.jsonl")


def full_results(dev, checkpoint, path=FULL):
    records = []
    if path.exists():
        with path.open() as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                if (row["index"] != i or row["checkpoint_sha256"] != checkpoint
                        or row["label"] != dev[i]["label"] or row["task"] != "P4.3"
                        or row["split"] != "validation" or row["max_len"] != 32
                        or len(row["rounds"]) != 8):
                    raise ValueError(f"Invalid validation record at position {i}")
                records.append(row)
    return records


def accuracy(records):
    labels = np.array([r["label"] for r in records])
    a, b = [np.asarray([r[key] for r in records]) for key in ("plaintext_logits", "hybrid_logits")]
    if a.shape != (872, 2) or b.shape != a.shape or not np.isfinite([a, b]).all():
        raise ValueError("Expected 872 finite pairs of binary classification logits")
    plain, hybrid = a.argmax(axis=1), b.argmax(axis=1)
    for name, pred in (("PyTorch", plain), ("encrypted", hybrid)):
        print(name, "correct", int((pred == labels).sum()), "of", len(labels),
              "accuracy", float((pred == labels).mean()))
    print("class matches", int((plain == hybrid).sum()), "max logit error", np.abs(a-b).max())
    print("disagreement indices", np.flatnonzero(plain != hybrid).tolist())


def stream_metrics(count, full=False, single=False):
    # A bounded lifetime keeps each full-split session independent.
    size = 12 if full and not single else count
    identity = None
    for offset in range(0, count, size):
        session = run_session(count, 0, single=True) if single else run_session(min(size, count-offset), offset)
        for row in session:
            if single:
                pair = row["client_pid"], row["server_pid"]
                if identity is None:
                    identity = pair
                if identity != pair or pair[0] == pair[1]:
                    raise RuntimeError("Native process identity changed")
            if full:
                row["session_start"] = offset
            yield row


def run_session(count, offset, single=False, transport=None):
    launcher = [] if sys.platform == "linux" else ["wsl.exe", "-d", "Ubuntu-22.04", "--"]
    cmd = launcher + ["./fhe/build/r1_bench"]
    if transport in ("mem872","upload","uploadmem","phase","scalar","hoist"):
        cmd[-1]="./fhe/build/p18/r1_bench"
    if transport:
        cmd += ["--transport", str(count), transport]
    else:
        cmd += ["--pipeline-single", str(count)] if single else ["--pipeline", str(count), str(offset)]
    seen = 0
    cursor = 0
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            if not line.startswith("P4_COMPLETE "):
                print(line.rstrip(), flush=True)
                continue
            if int(line.split()[1]) != seen:
                raise RuntimeError("Out-of-order encoder completion")
            # C++ flushes the metric after writing both hidden-state files.
            with (ROOT/"metrics.jsonl").open() as f:
                f.seek(cursor)
                line = f.readline()
                cursor = f.tell()
            yield json.loads(line)
            seen += 1
        if proc.wait() or seen != count:
            raise RuntimeError(f"Pipeline stopped after {seen} of {count} examples")


def inference_transport(transport, p42, p43, p44):
    # Preserve the named historical benchmarks and their original logs.
    return transport if transport or p42 or p43 or p44 else "upload"


@torch.no_grad()
def main(indices, reference_only, stdin, p42=False, p43=False, p44=False, single=False, transport=None):
    full_upload = transport in ("uploadfull","uploadmem","phase")
    if transport == "uploadfull":
        transport = "upload"
    if transport:
        p43 = full_upload or transport in ("foldfull","directfull","mem200","mem872")
        p42 = not p43
        output = Path(f"results/raw/p10_{transport}.jsonl")
        if transport=="profile":
            output=Path("results/raw/p11_profile.jsonl")
        if transport=="fold":
            output=Path("results/raw/p13_fold.jsonl")
        if transport=="direct":
            output=Path("results/raw/p14_direct.jsonl")
        if p43:
            output=Path(f"results/raw/p15_{transport}.jsonl")
        if transport.startswith("mem"):
            output=Path(f"results/raw/p18_{transport}.jsonl")
        if transport=="upload":
            output=Path("results/raw/p19_upload.jsonl")
        if transport in ("scalar","hoist"):
            output=Path(f"results/raw/p28_{transport}.jsonl")
        if full_upload:
            output = Path("results/raw/p19_memory.jsonl" if transport=="uploadmem" else "results/raw/p19_full.jsonl")
        if transport=='phase':
            output=Path('results/raw/p24.jsonl')
            if output.with_suffix('.csv').exists():
                raise FileExistsError(output.with_suffix('.csv'))
        if output.exists() and transport not in ("mem872","hoist"):
            raise FileExistsError(output)
    if single:
        p43 = True
        from time import time_ns
        result = FULL.with_name(f"p4_3_single_{time_ns()}.jsonl")
        print("Fresh single-session output", result, flush=True)
    else:
        result = output if transport and p43 else FULL
    tok = BertTokenizer.from_pretrained(NAME)
    config = BertConfig.from_json_file(hf_hub_download(NAME, "config.json"))
    model = BertForSequenceClassification(config)
    model.load_state_dict(torch.load(ROOT/"best.pt", map_location="cpu", weights_only=True))
    model.eval().double()
    dev = None if stdin else load_dataset("nyu-mll/glue", "sst2", split="validation")
    if p42 or p43 or p44:
        if len(dev) != 872:
            raise ValueError("Unexpected SST-2 validation split")
        checkpoint = hashlib.sha256((ROOT/"best.pt").read_bytes()).hexdigest()
    if p43:
        completed = full_results(dev, checkpoint, result)
        indices = list(range(len(completed), 40 if transport=="phase" else 200 if transport=="mem200" else len(dev)))
        if not indices:
            return accuracy(completed)
        print("Validation indices", indices[0], "through", indices[-1], flush=True)
    prefix = []
    if p42:
        indices = np.random.default_rng(42).choice(len(dev), 100, replace=False).tolist()
        if transport=="hoist" and output.exists():
            saved = output.read_bytes()
            if saved and not saved.endswith(b"\n"):
                raise ValueError("Incomplete final record")
            prefix = [json.loads(line) for line in saved.splitlines()]
            for i, row in enumerate(prefix):
                if (row["ordinal"],row["index"],row["seed"],row["transport"],row["checkpoint_sha256"],row["label"]) != (
                        i, indices[i], 42, transport, checkpoint, dev[indices[i]]["label"]):
                    raise ValueError(f"Unexpected hoist prefix at {i}")
                p,h = row["plaintext_logits"],row["hybrid_logits"]
                if not (max(abs(u-v) for u,v in zip(p,h,strict=True)) == row["logit_error"] < .01
                        and row["same_class"] and np.argmax(p)==np.argmax(h)):
                    raise AssertionError(f"Invalid saved prediction at {i}")
            indices = indices[len(prefix):]
            if not indices:
                print("Complete hoist sample",len(prefix))
                return
        if transport=="scalar":
            indices=indices[:20]
        print("P4.2 fixed SST-2 validation indices", indices, flush=True)
    if p44:
        sample = [json.loads(line) for line in Path("results/raw/r1.jsonl").read_text().splitlines()]
        indices = list(dict.fromkeys(r["index"] for r in sample))
        assert len(indices) == 10
    if stdin:
        indices = [None]
    export_weights(model.bert)
    refs = []
    for ordinal, idx in enumerate(indices):
        sentence = input() if stdin else dev[idx]["sentence"]
        data = tok(sentence, padding="max_length", truncation=True,
                   max_length=32, return_tensors="pt")
        ref = None if stdin else model(**data, output_hidden_states=True)
        start = perf_counter()
        x = model.bert.embeddings(data["input_ids"], token_type_ids=data["token_type_ids"])
        embed_ms = (perf_counter()-start)*1000
        if ref is not None:
            compare(x, ref.hidden_states[0], 1e-9)
            compare(classify(model, ref.hidden_states[-1]), ref.logits, 1e-9)
        # Client input stays outside the server's public weight and wire directories.
        put(PRIVATE, f"x{ordinal}", x)
        (PRIVATE/f"valid{ordinal}").write_text(str(int(data["attention_mask"].sum())))
        refs.append((ref, embed_ms))
    if not stdin:
        print("PASS CPU embedding and classifier boundaries", len(indices), flush=True)
    if reference_only:
        return
    metrics = []
    wire = inference_transport(transport, p42, p43, p44)
    stream = (run_session(len(indices),0,transport=wire) if wire
              else stream_metrics(len(indices), p43, single))
    for ordinal, rec in enumerate(stream):
        idx = indices[ordinal]
        ref, embed_ms = refs[ordinal]
        errors = []
        for layer in (0, 1):
            hidden = torch.from_numpy(np.fromfile(PRIVATE/f"hidden{ordinal}_{layer}.bin").reshape(1,32,128))
            if ref is not None:
                errors.append(compare(hidden, ref.hidden_states[layer+1], 1e-3))
        start = perf_counter()
        logits = classify(model, hidden)
        classify_ms = (perf_counter()-start)*1000
        assert rec["server_pid"] != rec["client_pid"]
        assert [(r["layer"], r["round"]) for r in rec["rounds"]] == [
            (layer, r) for layer in range(2) for r in range(1, 5)]
        assert all(r["upload"] > 0 and r["download"] > 0 for r in rec["rounds"])
        if wire in ("upload","uploadmem","phase","scalar","hoist"):
            assert all(v["up_ct"]==1 for v in rec["rounds"] if v["round"]==2)
        if ref is None:
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite classifier logits")
            print(json.dumps(dict(logits=logits[0].tolist(), predicted_class=logits.argmax().item(),
                                  upload_bytes=sum(r["upload"] for r in rec["rounds"]),
                                  download_bytes=sum(r["download"] for r in rec["rounds"]))))
            return
        error = compare(logits, ref.logits, 1e-2)
        rec.update(task="P4.2" if p42 else "P4.1", model=NAME, dataset="sst2", index=idx, label=dev[idx]["label"],
                   embedding_ms=embed_ms, classifier_ms=classify_ms, hidden_errors=errors,
                   plaintext_logits=ref.logits[0].tolist(), hybrid_logits=logits[0].tolist(),
                   logit_error=error, same_class=bool(logits.argmax()==ref.logits.argmax()))
        if p42 or p43 or p44:
            rec.update(ordinal=ordinal+len(prefix), split="validation", max_len=32,
                       checkpoint_sha256=checkpoint, reference_dtype="float64",
                       gpu="RTX 4060 Laptop", valid_tokens=int((PRIVATE/f"valid{ordinal}").read_text()))
        if p42:
            rec.update(seed=42, selection="numpy.default_rng.choice without replacement")
        if full_upload and not rec["same_class"]:
            raise AssertionError(f"P19 prediction disagreement at validation index {idx}")
        if transport in ("scalar","hoist") and not rec["same_class"]:
            raise AssertionError(f"P28 disagreement at validation index {idx}")
        if transport and p43:
            rec["session_start"]=0
            if metrics and any(rec[k]!=metrics[0][k] for k in ("client_pid","server_pid")):
                raise RuntimeError("P15 process change")
        if p43:
            rec.update(task="P4.3", selection="full validation split in index order", ordinal=idx, session_start=indices[rec["session_start"]])
        if transport:
            rec["transport"]=transport
            if not p43:
                rec["task"]="P19" if transport=="upload" else "P11" if transport=="profile" else "P10"
                if transport in ("scalar","hoist"):
                    rec["task"]="P28"
            if transport in ("fold","direct"):
                rec.update(task="P13" if transport=="fold" else "P14",score_errors=[])
                head,r,j=np.indices((2,32,32))
                lane=(r-32*head-64*(j-r+31))%8192
                for h,layer in enumerate(model.bert.encoder.layer):
                    att=layer.attention.self
                    x=ref.hidden_states[h]
                    q,k=[f(x).reshape(32,2,64).transpose(0,1) for f in (att.query,att.key)]
                    raw=np.fromfile(PRIVATE/f"audit{ordinal}_{h}_scores.bin")
                    got=torch.from_numpy(raw[lane]*64)
                    rec["score_errors"].append(compare(got,q@k.transpose(1,2),1e-3))
            for timing,value in zip(rec["rounds"],rec.pop("client_plain_ms"),strict=True):
                timing["client_plain_ms"]=value
        if p44:
            rec.update(task="P4.4", selection="P3.1 length-stratified indices")
            plain = rec.pop("client_plain_ms")
            assert len(plain) == len(rec["rounds"]) == 8
            for timing, value in zip(rec["rounds"], plain):
                timing["client_plain_ms"] = value
                assert all(timing[k] > 0 for k in ("encrypt_ms","decrypt_ms","client_plain_ms",
                                                   "gpu_peak_mib","server_rss_peak_mib","gpu_ms"))
        if wire and not transport:
            rec.update(task="P19", transport=wire)
        metrics.append(rec)
        path = result if p43 else Path("results/raw/p4_2.jsonl" if p42 else "results/raw/p4_1.jsonl")
        if p44:
            path = Path("results/raw/p4_4.jsonl")
        if transport:
            path = output
        elif wire:
            path = ROOT/"p19_inference.jsonl"
        with path.open("a") as f:
            f.write(json.dumps(rec, allow_nan=False)+"\n")
        if p43 and (idx+1) % 10 == 0:
            print("Validated", idx+1, "of", 40 if transport=="phase" else 200 if transport=="mem200" else len(dev), flush=True)
        if not p42 and not p43:
            print("PASS", idx, "layer errors", errors, "logit error", error, "same class", rec["same_class"])
    if p43:
        if transport in ("mem200","phase"):
            assert len(metrics)==len(indices)
            print("PASS memory sample",len(metrics))
            return
        return accuracy(full_results(dev, checkpoint, result))
    if p42:
        metrics = prefix + metrics
        indices = [r["index"] for r in prefix] + indices
        worst = max(metrics, key=lambda r: r["logit_error"])
        if transport=="scalar":
            assert len(metrics)==20 and worst["logit_error"]<1e-2
            print("PASS scalar timing prefix",len(metrics),worst["logit_error"])
            return
        matches = sum(r["same_class"] for r in metrics)
        print("G1 max abs logit error", worst["logit_error"], "index", worst["index"],
              "class matches", matches, "of", len(metrics))
        print("Median encoder ms", median(r["encoder_wall_ms"] for r in metrics))
        if len(set(indices)) != 100 or len(metrics) != 100 or matches < 99 or worst["logit_error"] >= 1e-2:
            raise AssertionError("G1 failed")
        print("PASS G1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Default inference uses P19 upload. Explicit transport modes run benchmarks.")
    parser.add_argument("--indices", type=int, nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--transport",choices=["base","compact","minimum","packed","both","profile","fold","direct","foldfull","directfull","mem200","mem872","upload","uploadfull","uploadmem","phase","scalar","hoist"])
    mode.add_argument("--p44", action="store_true", help="Profile the P3 length-stratified sample.")
    mode.add_argument("--p43-single", action="store_true", help="Run all validation inputs with one native process pair and fresh output.")
    mode.add_argument("--p43", action="store_true", help="Resume or report the complete SST-2 validation run.")
    mode.add_argument("--p42", action="store_true", help="Run the fixed 100-example G1 validation.")
    mode.add_argument("--reference-only", action="store_true")
    mode.add_argument("--stdin", action="store_true",
                      help="Infer one line without a plaintext encoder pass. Local activations remain in fhe/build/p4/client.")
    args = parser.parse_args()
    if (args.p42 or args.p43 or args.p44 or args.p43_single or args.transport) and args.indices:
        parser.error("The validation mode selects its own inputs")
    main(args.indices or [203, 104], args.reference_only, args.stdin, args.p42, args.p43, args.p44, args.p43_single, args.transport)
