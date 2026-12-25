"""Batch-one, resident inputs, single-thread CPU forward latency."""
import hashlib
import json
from pathlib import Path
from statistics import median
import platform
from time import perf_counter_ns

from pipeline import (NAME, ROOT, BertTokenizer, BertConfig, BertForSequenceClassification,
                      torch, load_dataset, hf_hub_download, np)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.get_num_threads()==torch.get_num_interop_threads()==1
    sample = [json.loads(line) for line in Path("results/raw/p4_2.jsonl").read_text().splitlines()]
    assert len(sample)==len({r["index"] for r in sample})==100
    ckpt = ROOT/"best.pt"
    digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    dev = load_dataset("nyu-mll/glue","sst2",split="validation")
    tok = BertTokenizer.from_pretrained(NAME)
    model = BertForSequenceClassification(BertConfig.from_json_file(hf_hub_download(NAME,"config.json")))
    model.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True))
    model.eval()
    results = []
    for r in sample:
        assert digest==r["checkpoint_sha256"]
        data = tok(dev[r["index"]]["sentence"],padding="max_length",max_length=32,
                   truncation=True,return_tensors="pt")
        assert data["attention_mask"].sum().item()==r["valid_tokens"]
        times = []
        for i in range(-3,20):
            start = perf_counter_ns()
            logits = model(**data).logits
            if i>=0:
                times.append((perf_counter_ns()-start)/1e6)
        out = logits[0].cpu().numpy()
        error = float(np.max(abs(out-r["plaintext_logits"])))
        assert error<1e-2 and out.argmax()==np.argmax(r["plaintext_logits"])
        results.append(dict(task="P11",cpu=platform.processor(),threads=torch.get_num_threads(),
                            index=r["index"],checkpoint_sha256=digest,torch=torch.__version__,
                            dtype=str(logits.dtype),runs=len(times),warmups=3,median_ms=median(times),
                            logits=out.tolist(),logit_error=error))
    print(len(results),median(x["median_ms"] for x in results),max(x["logit_error"] for x in results))
    with Path("results/raw/p11_cpu.jsonl").open("x") as f:
        for r in results:
            print(json.dumps(r,allow_nan=False),file=f)


if __name__=="__main__":
    main()
