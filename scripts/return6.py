"""Validate P28 against paired P19 logs and generate release evidence."""
import json
from pathlib import Path
from statistics import mean, median

raw = Path("results/raw")
docs = Path("docs")


def rows(name):
    return [json.loads(line) for line in (raw / (name+".jsonl")).read_text().splitlines()]


def write(path, text):
    path.write_bytes((text.strip()+"\n").encode())


def table(header, data):
    def line(values):
        assert len(header.split()) == len(values)
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(header.split()), line(["---"]*len(header.split())), *map(line,data)])


def check(a, reference):
    assert len({x["index"] for x in a}) == len(reference)
    for x,b in zip(a,reference,strict=True):
        assert all(x[k]==b[k] for k in ("checkpoint_sha256","index","plaintext_logits","label","setup_bytes"))
        assert max(x["hidden_errors"])<.001 and len(x["rounds"])==8
        assert all(r[k]==s[k] for r,s in zip(x["rounds"],b["rounds"]) for k in ("layer","round","upload","download"))
        p,h = x["plaintext_logits"], x["hybrid_logits"]
        assert max(abs(i-j) for i,j in zip(p,h)) == x["logit_error"] < .01
        assert x["same_class"] and (p[1]>p[0])==(h[1]>h[0])
        assert x["gpu_temp_c"] and x["gpu_clock_mhz"]


reference = rows("p19_upload")
scalar = rows("p28_scalar")
check(scalar,reference[:20])
assert len(reference)==100
hoist = rows("p28_hoist")
check(hoist,reference)


def timing(a):
    def layer(i):
        return mean(x["rounds"][i]["gpu_ms"] for x in a)
    return [a[0]["transport"],len(a),*(f"{layer(i):.4f}" for i in (0,4)),
            f"{layer(0)+layer(4):.4f}",f"{layer(1)+layer(5):.4f}",
            max(x["logit_error"] for x in a),min(x["gpu_clock_mhz"] for x in a),
            max(x["gpu_clock_mhz"] for x in a),max(x["gpu_temp_c"] for x in a)]


timed = table("Path N R1-L0-ms R1-L1-ms R1-sum-ms R2-sum-ms Max-logit-error Min-MHz Max-MHz Max-°C",
              [timing(scalar),timing(hoist[:20])])
# Source counts per layer, including P19 packing and expansion.
b = 10
q = (128+b-1)//b
d = 2*32-1
r1 = b-1+6*(q-1)+2*(d-1)+2*d*6+d+d-1
r2 = d*7+1+d-1+b-1+q-1
print(timed, r1, r2, max(x["logit_error"] for x in hoist))
