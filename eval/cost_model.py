import json
from pathlib import Path
def rows(f):return [json.loads(x) for x in Path('results/raw/'+f+'.jsonl').read_text().splitlines()]

from statistics import mean, median


def stages():
    records = sum((rows(f) for f in ("r1","r2","r3","r4","layer1")), [])
    for layer in (0,1):
        for n in range(1,5):
            for width in ([None] if n<3 else [256,512]):
                group = [r for r in records if r["layer"]==layer and r["task"]==f"P3.{n}"
                         and r.get("width")==width]
                assert len(group)==10 and all(r["ok"] for r in group)
                yield n,group


def profile():
    data = rows("p4_4")
    assert len(data)==10
    keys = "encrypt_ms upload gpu_ms download decrypt_ms client_plain_ms".split()
    for i,rs in enumerate(zip(*(r["rounds"] for r in data))):
        assert all((v["layer"],v["round"])==divmod_round(i) for v in rs)
        values = [mean(v[k] for v in rs) for k in keys]
        traffic = values[1]+values[3]
        io = mean(v["encrypt_and_write_ms"]+v["read_and_decrypt_ms"]-
                  v["encrypt_ms"]-v["decrypt_ms"] for v in rs)
        yield values+[io]+[20+8*traffic/(1000*rate) for rate in (100,1000)]


def divmod_round(i):
    return i//4,i%4+1


def products(m,j):
    # T2.4 fixed.py dense BSGS, no cross-term reuse. T2..6, U2..6, T7.
    assert m==7 and j>=2
    baby = 5+sum([1,1,2,2,2])+1
    # Skip leading zero products. ST has a terminal multiply. SU has none.
    return baby+(j-1)+1+(j-2)+3  # last three for factor and factor*SU


def cost():
    p = rows("p4_4")
    e,up,gpu,down,d,plain = [sum(col) for col in zip(*profile())][:6]
    edges = mean(r["embedding_ms"]+r["classifier_ms"] for r in p)
    peak = max(v["gpu_peak_mib"] for r in p for v in r["rounds"])
    dev = rows("p4_3")
    correct = sum((x["hybrid_logits"][1]>x["hybrid_logits"][0])==x["label"] for x in dev)
    plan = rows("t2_5")[0]
    schedule = plan["refresh_design"]
    count = schedule["refresh_round_trips"]+1
    assert count==schedule["total_segments"]==len(schedule["schedule"])
    assert max(s["levels"] for s in schedule["schedule"])<=schedule["level_cap"]==7
    ops = {o["op"]:o["levels"] for o in plan["encoder_layer_table"]}
    cfg = rows("t2_4")[0]
    ln,act = cfg["layernorm"],cfg["gelu"]
    assert ops["LN_1"]==ops["LN_2"]==ln["depth"] and act["depth"]==ops["GELU"]
    bench, = [r for r in rows("t1_9") if r["ok"] and r["params"]["depth"]==7
              and r["security"]=="HEStd_128_classic"]
    mul,rot = bench["hmult_median_ms"],bench["hrotate_median_ms"]
    norm_count = products(ln["inv_sqrt_bsgs_m"],ln["inv_sqrt_bsgs_J"])+2
    norm = norm_count*mul+2*7*rot  # variance square, final product and two reductions
    gelu_count = products(act["bsgs_m"],act["bsgs_J"])
    groups = [rs for n,rs in stages() if rs[0].get("width",512)==512]
    base = sum(median(r["median_ms"] for r in rs) for rs in groups)
    scores = rows("r1")[0]["score_ciphertexts"]
    layers = plan["n_layers"]
    extra = (1+2*layers)*norm+layers*(gelu_count+scores*ops["square"])*mul
    b = plan["bytes_ring_2_15"]
    wide = next(rs[0] for rs in groups if rs[0].get("width")==512 and "up_error" in rs[0])
    header = wide["upload_bytes"]-b["ciphertext_limb_bytes"]*(wide["depth_used"]+1)
    assert header>0 and wide["ring_dim"]==b["ring_dim"]==bench["params"]["ring_dim"]
    u,v = [b[k+"_bytes_total"]+count*header for k in ("client_to_server","server_to_client")]
    # Optimistic client crypto proxy, linear in serialized size.
    client = e*u/up+d*v/down
    boot, = [r for r in rows("t1_8") if r["ok"] and r["security"]=="HEStd_128_classic"
             and r["params"]["slots"]==4096 and r["params"]["level_budget"]==[3,3]]
    probe = [r for r in rows("p5_ln") if r["dnum"]==3][-1]
    assert probe["he_error"]<1e-3
    return f"""|Variant|Rounds|Up B|Down B|GPU ms|Client ms|Peak GPU MiB|Accuracy|
|---|---|---|---|---|---|---|---|
|H0|{len(p[0]['rounds'])} M|{up} M|{down} M|{gpu:.3f} M|{e+d+plain+edges:.3f} M|{peak} M|{correct}/{len(dev)} M|
|H1|{count} E|{u} E|{v} E|{base+extra:.3f} E|{client:.3f} E|unknown|unknown|
|N single bootstrap|n/a|unknown|unknown|{boot['median_ms']} M|unknown|{boot['gpu_vram_peak_mb']} M|unknown|

M = MEASURED. E = MODELED. H0 uses P4.4 means including embedding and head on the client, excluding IPC, serialization and setup. Accuracy uses P4.3.

H1 uses T2.5's {count} segments and {count-1} refreshes. LayerNorm costs {ops['LN_1']} levels and GELU {ops['GELU']}. The P3 wide FFN and original attention medians sum to {base:.3f} ms. Added work costs {extra:.3f} ms using T1.9 depth-seven HMult {mul} ms and HRotate {rot} ms. Each of {1+2*layers} normalizations uses {norm_count} products and 14 rotations. Each layer adds {gelu_count} GELU products and {scores} attention squares. This assumes one packed FFN tensor and fixed-shift square attention. Coefficient operations, additions, changes in packing and depth, setup and head costs are omitted.

The separate balanced Chebyshev LayerNorm probe measured {probe['median_ms']} ms versus {norm:.4f} ms for the BSGS proxy. Same polynomial, different evaluation schedule and dnum. The probe includes bias encoding and excludes refreshing two live tensors. Maximum errors were {probe['he_error']} against NumPy and {probe['total_error']} against exact normalization (p5_ln).

Traffic uses T2.5 limb counts plus {header} B per object inferred from R3. One object per boundary ignores live state. Client crypto scales P4.4 times by directional bytes. Both estimates are optimistic. No H1 end-to-end execution or accuracy claim.

N uses T1.8, {boot['params']['slots']} slots and {boot['params']['level_budget']} budget, one bootstrap only, **lower bound, memory-pressure artifacts possible**. No inference total inferred."""


if __name__=="__main__":
    print(cost())
