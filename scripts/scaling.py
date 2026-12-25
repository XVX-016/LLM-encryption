"""MODELED tile-based scaling. Build tables from the measured reference only."""
import json
from pathlib import Path
from statistics import mean,median


def rows(name):
    return [json.loads(l) for l in Path("results/raw",name+".jsonl").read_text().splitlines()]


timers="encrypt_ms decrypt_ms serialize_ms deserialize_ms client_plain_ms".split()


def estimate(profile,cpu,hidden,length):
    assert hidden%128==length%32==0 and hidden>0 and length>0
    h,t=hidden//128,length//32
    tile=h*t
    pairs=h*t*t
    dense=h*h*t
    # Dense and attention multiply counts for a 4H FFN. Calibrate to the
    # local median. Ignore fixed overhead and bandwidth changes at larger sizes.
    def work(H,L):
        return 12*L*H*H+2*L*L*H
    local=median(r["median_ms"] for r in cpu)*work(hidden,length)/work(128,32)
    client=mean(r["embedding_ms"]+r["classifier_ms"] for r in profile)*tile
    server=wire=0
    for i,group in enumerate(zip(*(r["rounds"] for r in profile),strict=True)):
        n=i%4
        up=pairs if n==1 else tile
        down=pairs if n==0 else tile
        def avg(k):
            return mean(v[k] for v in group)
        client+=(avg("encrypt_ms")+avg("serialize_ms"))*up
        client+=(avg("decrypt_ms")+avg("deserialize_ms"))*down
        client+=avg("client_plain_ms")*down
        # Approximate joint R1/R2 time by scaling the whole fused round with
        # the larger of dense projection work and attention pair work.
        server+=avg("gpu_ms")*(max(dense,pairs) if n<2 else dense)
        server+=avg("server_write_ms")*down
        wire+=avg("upload")*up+avg("download")*down
    link=8*wire/1e6+8*20
    return [hidden,length,local,client,server,link,client+server+link,(client+server+link)/local]


def scenarios():
    profile=rows("p11_profile")
    cpu=rows("p11_cpu")
    assert len(profile)==len(cpu)==100
    assert all(r["index"]==c["index"] and r["checkpoint_sha256"]==c["checkpoint_sha256"]
               and c["threads"]==1 for r,c in zip(profile,cpu))
    for h in (128,256,512,768):
        for t in (32,64,128):
            yield estimate(profile,cpu,h,t)


if __name__=="__main__":
    for scenario in scenarios():
        print(*scenario)
