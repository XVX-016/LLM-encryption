"""Batch-one, resident inputs, synchronized forward latency."""
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter_ns

from pipeline import (NAME, ROOT, BertTokenizer, BertConfig, BertForSequenceClassification,
                      torch, load_dataset, hf_hub_download, np)


@torch.inference_mode()
def main():
    sample = [json.loads(line) for line in Path("results/raw/p4_2.jsonl").read_text().splitlines()]
    assert len(sample)==len({r["index"] for r in sample})==100
    ckpt = ROOT/"best.pt"
    digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    dev = load_dataset("nyu-mll/glue","sst2",split="validation")
    tok = BertTokenizer.from_pretrained(NAME)
    model = BertForSequenceClassification(BertConfig.from_json_file(hf_hub_download(NAME,"config.json")))
    model.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True))
    model.eval().cuda()
    gpu = torch.cuda.get_device_name()
    assert "4060" in gpu
    results = []
    for r in sample:
        assert digest==r["checkpoint_sha256"]
        data = tok(dev[r["index"]]["sentence"],padding="max_length",max_length=32,
                   truncation=True,return_tensors="pt").to("cuda")
        assert data["attention_mask"].sum().item()==r["valid_tokens"]
        clock,temp = subprocess.check_output(["nvidia-smi","--query-gpu=clocks.sm,temperature.gpu",
                                              "--format=csv,noheader,nounits"],text=True).strip().split(",")
        times = []
        for i in range(-3,20):
            torch.cuda.synchronize()
            start = perf_counter_ns()
            logits = model(**data).logits
            torch.cuda.synchronize()
            if i>=0:
                times.append((perf_counter_ns()-start)/1e6)
        out = logits[0].cpu().numpy()
        error = float(np.max(abs(out-r["plaintext_logits"])))
        assert error<1e-2 and out.argmax()==np.argmax(r["plaintext_logits"])
        results.append(dict(task="P6.1",gpu=gpu,gpu_clock_mhz=int(clock),gpu_temp_c=float(temp),
                            index=r["index"],checkpoint_sha256=digest,torch=torch.__version__,
                            dtype=str(logits.dtype),runs=len(times),warmups=3,median_ms=median(times),
                            logits=out.tolist(),logit_error=error))
    print(len(results),median(x["median_ms"] for x in results),max(x["logit_error"] for x in results))
    with Path("results/raw/p6_1.jsonl").open("a") as f:
        for r in results:
            print(json.dumps(r,allow_nan=False),file=f)


if __name__=="__main__":
    main()
