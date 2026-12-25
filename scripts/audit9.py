"""Independent paired-log and optional local trace audit. No pipeline imports."""
import hashlib
import json
from pathlib import Path
import re
import sys

raw = Path("results/raw")
local = Path("fhe/build/p4")


def audit(name, count, digest, reference):
    logs = [json.loads(s) for s in (raw/(name+".jsonl")).read_text().splitlines()]
    ids = [x["index"] for x in logs]
    assert len(logs)==len(set(ids))==count
    if count==872:
        assert ids==list(range(count))
    hits = [0,0]
    matches = 0
    worst = 0
    for row in logs:
        i = row["index"]
        assert row["checkpoint_sha256"]==digest and row["split"]=="validation"
        a,b = row["plaintext_logits"],row["hybrid_logits"]
        assert len(a)==len(b)==2 and row["label"] in (0,1)
        assert (a,row["label"])==reference.setdefault(i,(a,row["label"]))
        assert all(abs(z)<float("inf") for z in a+b)
        pred = [v.index(max(v)) for v in (a,b)]
        matches += pred[0]==pred[1]
        for j in (0,1):
            hits[j] += pred[j]==row["label"]
        err = max(abs(x-y) for x,y in zip(a,b))
        assert err==row["logit_error"] and (pred[0]==pred[1])==row["same_class"]
        worst=max(worst,err)
    assert worst<1e-2 and matches/count>=.99
    result = dict(source=name,examples=count,correct=hits,accuracy=[n/count for n in hits],
                  matches=matches,max_error=worst,checkpoint_sha256=digest)
    if "single" in name:
        assert len({(x["server_pid"],x["client_pid"]) for x in logs})==1
        result["server_peak_mib"]=[x["rounds"][-1]["server_rss_peak_mib"] for x in (logs[0],logs[-1])]
    return result


def trace():
    row=json.loads((local/"metrics.jsonl").read_text())
    server,client=row["server_pid"],row["client_pid"]
    assert server!=client and len(row["rounds"])==8
    todo=[server]
    seen=set()
    setup=set()
    reads=0
    weights=set()
    while todo:
        tid=todo.pop()
        if tid in seen:
            continue
        seen.add(tid)
        for line in (local/f"audit9.{tid}").read_text().splitlines():
            child=re.search(r"^(?:clone3?|v?fork)\(.*\)\s+= (\d+)$",line)
            if child:
                todo.append(int(child[1]))
            opened=re.search(r'^open(?:at)?\([^"]*"([^"]+)"',line)
            if not opened:
                continue
            path=opened[1]
            assert not re.search(r"secret|privatekey|best\.pt|/client/",path,re.I),path
            if "/tmp/cipherlm-p4-" in path:
                name=Path(path).name
                if re.fullmatch(r"\d+\.ct",name):
                    reads += "O_RDONLY" in line
                else:
                    assert name in {"public","context","context.dev","rot","mult"}
                    setup.add(name)
            elif "fhe/build/" in path:
                assert "/public/" in path
                weights.add(path)
    assert {"context","public","rot","mult"}<=setup and reads==2*(1+63+1+2) and weights
    return dict(server=server,client=client,threads=len(seen),setup=sorted(setup),
                weight_files=len(weights),cipher_reads=reads,gpu_clock_mhz=row["gpu_clock_mhz"],
                gpu_temp_c=row["gpu_temp_c"],index=203)


if __name__=="__main__":
    digest=hashlib.sha256((local/"best.pt").read_bytes()).hexdigest()
    reference={}
    data=[audit(f,n,digest,reference) for f,n in [
        ("p4_2",100),("p4_3",872),("p4_3_single_1797900809211028800",872)]]
    if "--trace" in sys.argv:
        data.append(trace())
    for result in data:
        print(json.dumps(result))
    if "--trace" in sys.argv:
        with (raw/"p9.jsonl").open("x") as log:
            for result in data:
                print(json.dumps(result),file=log)
