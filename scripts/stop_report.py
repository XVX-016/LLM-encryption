"""Regenerate the report's data sections using only tracked JSONL inputs."""
import sys
from pathlib import Path
from statistics import mean, median
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"eval"))
from cost_model import rows, stages, profile, cost


def table(header,records):
    def line(values):
        assert len(values)==len(header)
        return "| "+" | ".join(map(str,values))+" |"
    return "\n".join(map(line,[header,["---"]*len(header),*records]))


def error(n,r):
    if n==1:
        return max(map(max,r["errors_qksv"]))
    if n==2:
        return max(r["errors_pay"])
    if n==3:
        return max(r["up_error"],r["gelu_error"])
    return max(r["down_error"],r["ln2_error"],r["layer_error"])


def validate():
    fixed,dev,p,base = map(rows,("p4_2","p4_3","p4_4","p6_1"))
    assert len({r["checkpoint_sha256"] for r in fixed+dev+p+base})==1
    assert [r["index"] for r in dev]==list(range(872))
    assert [r["index"] for r in fixed]==[r["index"] for r in base]
    for data,size in ((fixed,100),(p,10),(base,100)):
        assert len(data)==len({r["index"] for r in data})==size
    for r in fixed+dev+p:
        assert r["security"]=="HEStd_128_classic" and r["client_pid"]!=r["server_pid"]
        assert [(v["layer"],v["round"]) for v in r["rounds"]]==[(i//4,i%4+1) for i in range(8)]
        a,b = r["plaintext_logits"],r["hybrid_logits"]
        assert a==dev[r["index"]]["plaintext_logits"] and r["label"]==dev[r["index"]]["label"]
        assert len(a)==len(b)==2 and max(abs(x-y) for x,y in zip(a,b))==r["logit_error"]<1e-2
        assert r["same_class"] and (a[1]>a[0])==(b[1]>b[0])
    return fixed,dev,p,base


def measured():
    fixed,dev,p,base = validate()
    records=[]
    for n,g in stages():
        r = g[0]
        worst = max(error(n,v) for v in g)
        assert worst<1e-3 and all(v["runs"]==20 and v["warmups"]==3 for v in g)
        records.append([r["layer"],n,r.get("width","-"),r["ring_dim"],r["dnum"],
                        r.get("depth_used",r.get("r2_depth")),r["rotations"],r["relinearizations"],
                        str(r["layout_rotations"])+"/"+str(r["layout_levels"]),
                        f'{median(x["median_ms"] for x in g):.6f}',f"{worst:.6g}",
                        max(x["gpu_peak_mib"] for x in g),r["upload_bytes"],r["download_bytes"]])
    output = [table("Layer R Width Ring dnum Depth Rot Relin Layout Median-ms MaxError GPU-MiB Up-B Down-B".split(),records)]
    def hits(data,k):
        return sum((r[k][1]>r[k][0])==r["label"] for r in data)
    output.append(table(["Split","N","Same class","Max logit error","Torch correct","Hybrid correct","Accuracy each","Mean encoder ms"],
        [[name,len(a),sum(r["same_class"] for r in a),max(r["logit_error"] for r in a),
          hits(a,"plaintext_logits"),hits(a,"hybrid_logits"),f'{hits(a,"hybrid_logits")/len(a):.6%}',
          f'{mean(r["encoder_wall_ms"] for r in a):.3f}'] for name,a in (("Fixed",fixed),("Full dev",dev))]))
    data=list(profile())
    totals=list(map(sum,zip(*data)))
    def fmt(v):
        return [f"{x:.3f}" if type(x)==float else x for x in v]
    output.append(table(["Layer.round","Encrypt ms","Up B","GPU ms","Down B","Decrypt ms","Plain ms","Client I/O ms",
                         "MODELED 100 Mb/s ms","MODELED 1 Gb/s ms"],
        [[f"{i//4}.{i%4+1}",*fmt(v)] for i,v in enumerate(data)]+[["Total",*fmt(totals)]]))
    rr=[v for r in p for v in r["rounds"]]
    emb,head,wall=[mean(x[k] for x in p) for k in ("embedding_ms","classifier_ms","encoder_wall_ms")]
    assert len({x["setup_bytes"] for x in p})==1
    output.append(f"""P4.4 mean encoder wall {wall:.3f} ms. Embeddings {emb:.3f} ms and head {head:.3f} ms add to {wall+emb+head:.3f} ms locally. Session setup transfers {p[0]['setup_bytes']} B separately. Peak client/server RSS {max(x['client_rss_peak_mib'] for x in p):.3f}/{max(v['server_rss_peak_mib'] for v in rr):.3f} MiB. GPU peak {max(v['gpu_peak_mib'] for v in rr)} MiB. Per-input GPU samples span {min(r['gpu_clock_mhz'] for r in p)} to {max(r['gpu_clock_mhz'] for r in p)} MHz and reach {max(r['gpu_temp_c'] for r in p)} C.

P6.1 PyTorch {base[0]['dtype']} forward latency was {median(x['median_ms'] for x in base)} ms (median of batch-one medians, same fixed sample). Maximum difference from CPU float64 was {max(x['logit_error'] for x in base)}. Inputs were GPU-resident. Synchronization included, tokenization excluded.""")
    q=rows("p04")[0]
    checks=", ".join(f"ring {r['ring']} error {r['max_abs_err']}" for r in rows("p03"))
    output.append(f"Independent square checks (p03) gave {checks}. P0.4 measured {q['encode_ms']} ms for encoding and {q['matmul_median_ms']} ms median for projection, with error {q['max_abs_err']}.")
    output.append(table(["System","Hardware","Workload","Reported latency","Comparison"],
        [[f"[{r['name']}]({r['url']})",r["hardware"],r["workload"],r["latency"],
          "NOT COMPARABLE: different hardware/workload"] for r in rows("p6_2")]))
    return "\n\n".join(output)


def observations():
    p=rows("p4_4")
    data=list(profile())
    ranges=rows("p5_ranges")
    share=sum(r[1]+r[3] for r in data[:2]+data[4:6])/sum(r[1]+r[3] for r in data)
    return f"""- The two attention rounds per layer account for {share:.4%} of traffic (p4_4.jsonl).
- {sum(x['outside'] for x in ranges)} of {sum(x['tokens'] for x in ranges)} module-token variances fell outside calibration intervals on pretrained inputs, including padding (p5_ranges.jsonl).
- There were {sum(not r['same_class'] for r in rows('p4_3'))} dev prediction disagreements (p4_3.jsonl)."""


def summary():
    fixed,dev,p,base=validate()
    correct=sum((r["hybrid_logits"][1]>r["hybrid_logits"][0])==r["label"] for r in dev)
    up,down=[sum(col) for col in list(zip(*profile()))[1:4:2]]
    probe=[r for r in rows("p5_ln") if r["dnum"]==3][-1]
    return f"""CipherLM ran both BERT-Tiny layers on the laptop RTX 4060 with an OpenFHE CPU client and FIDESlib GPU server.
G1 and G2 passed. G3 passed for the measured processes. G4 passed as a conditional model. G5 passed from the archived logs.

- All {len(dev)} predictions matched. Both paths scored {correct}/{len(dev)} ({correct/len(dev):.4%}). The fixed {len(fixed)} had maximum logit error {max(r['logit_error'] for r in fixed)}.
- Each inference transferred {up:,} B up and {down:,} B down before setup overhead. Attention dominated traffic.
- One encrypted LayerNorm took {probe['median_ms']} ms median. Its refresh needed two tensors, so the one-tensor H1 estimate omits traffic."""


def audit():
    a=rows("p7_3")[-1]
    lines=[f"Archive {a['commit']} contained {a['files']} files. Pattern matches by category follow."]
    for key,paths in a["matches"].items():
        lines.append(f"- {key} had {sum(paths.values())} matches"+(" in "+", ".join(paths) if paths else "")+".")
    return "\n".join(lines)


def tasks():
    return table(["Task","Status","Local commit","Evidence"],[
        [r["task"],r["status"],", ".join(r["commits"]),r["source"]] for r in rows("p8")])


def main():
    path=Path("docs/RESULTS_RETURN.md")
    text=path.read_text(encoding="utf8")
    blocks=dict(summary=summary(),tasks=tasks(),audit=audit(),measurements=measured(),cost=cost(),facts=observations())
    for key,value in blocks.items():
        start,end = f"<!-- {key} -->", f"<!-- /{key} -->"
        if start not in text:
            print(value)
            continue
        assert text.count(start)==text.count(end)==1
        text=text.split(start)[0]+start+"\n"+value+"\n"+end+text.split(end)[1]
    if "<!-- measurements -->" in text:
        raw = path.read_bytes()
        newline = b"\r\n" if b"\r\n" in raw else b"\n"
        path.write_bytes(text.encode("utf8").replace(b"\n", newline))


if __name__=="__main__":
    main()
