from statistics import mean,median
from pathlib import Path
import json


def rows(name):
    return [json.loads(s) for s in Path("results/raw",name+".jsonl").read_text().splitlines()]


def table(header,data):
    labels=header.split()
    return "\n".join("| "+" | ".join(f"{v:.9g}" if isinstance(v,float) else str(v) for v in line)+" |"
                     for line in [labels,["---"]*len(labels),*data])


def stats(name):
    a=rows(name)
    assert len(a)==100
    for r,b in zip(a,rows("p4_2")):
        assert all(r[k]==b[k] for k in ("index","checkpoint_sha256","plaintext_logits"))
        assert max(abs(x-y) for x,y in zip(r["plaintext_logits"],r["hybrid_logits"]))==r["logit_error"]<.01
        assert len(r["rounds"])==8 and max(r["hidden_errors"])<.001
    def total(x,*keys):
        return sum(v[k] for v in x["rounds"] for k in keys)
    u,d={(total(x,"upload"),total(x,"download")) for x in a}.pop()
    matches=sum(x["same_class"] for x in a)
    assert matches>=99
    return [name,u,d,u+d,mean(total(x,"encrypt_and_write_ms","read_and_decrypt_ms","client_plain_ms")+x["embedding_ms"]+x["classifier_ms"] for x in a),
            mean(total(x,"gpu_ms") for x in a),median(x["encoder_wall_ms"] for x in a),
            max(v["gpu_peak_mib"] for x in a for v in x["rounds"]),max(x["logit_error"] for x in a),matches]


variants=[stats(n) for n in ("p10_base","p10_both","p13_fold","p19_upload")]
comparison=table("Run Up-B Down-B Total-B Client-ms GPU-ms Median-wall-ms Peak-MiB Max-logit-error Matches",variants)

old=rows("p18_mem200")
full=rows("p18_mem872")
assert len(old)==200 and len(full)==872
for a in (old,full):
    assert all(x["index"]==i and x["same_class"] and x["logit_error"]<.01 for i,x in enumerate(a))
    assert all(x["live_ct"]==0 for x in a)
assert [x["index"] for x in full if x["session_start"]==x["index"]]==[0,793]
new=full[:200]


def fit(a,k):
    y=[x[k] for x in a]
    mid=(len(y)-1)/2
    mu=mean(y)
    xx=sum((i-mid)**2 for i in range(len(y)))
    slope=sum((i-mid)*(v-mu) for i,v in enumerate(y))/xx
    yy=sum((v-mu)**2 for v in y)
    return [y[0],y[-1],max(y),slope,slope*slope*xx/yy if yy else "-"]


def plot():
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 660"><rect width="940" height="660" fill="white"/><g font-family="sans-serif" fill="#193650" font-size="15">',
         '<text x="32" y="36" font-size="22">Folded inference | memory after each example (MiB)</text>',
         '<text x="105" y="69" fill="#b24723">Original</text><text x="240" y="69" fill="#007766">Patched</text>']
    for j,(k,label,lo,hi) in enumerate([("vram","Device VRAM",3200,7600),("rss","Server RSS",2320,2410),("client_rss_mib","Client RSS",371,374)]):
        top=113+178*j
        svg.append(f'<text x="104" y="{top-13}" font-weight="bold">{label}</text>')
        for t in range(3):
            y=top+60*t
            svg.append(f'<path d="M100 {y}H900" stroke="#dae2eb"/><text x="87" y="{y+5}" text-anchor="end">{hi-(hi-lo)*t/2:g}</text>')
        for a,color in [(old,"#b24723"),(new,"#007766")]:
            pts=" ".join(f"{100+800*i/199:.2f},{top+120*(hi-r[k])/(hi-lo):.2f}" for i,r in enumerate(a))
            assert all(lo<=x[k]<=hi for x in a)
            svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>')
    for i in (0,50,100,150,199):
        svg.append(f'<text x="{100+800*i/199}" y="616" text-anchor="middle">{i}</text>')
    svg.append('<text x="500" y="647" text-anchor="middle">SST-2 validation index</text></g></svg>')
    Path("docs/memory18.svg").write_text("\n".join(svg))


plot()
memory=table("Build Metric First Last Max Slope-MiB/example R-squared",
    [[name,k,*fit(a,k)] for name,a in (("original",old),("patched",new))
     for k in ("vram","rss","client_rss_mib","pool_used","pool_reserved","heap_used")])
def peak(a):
    return max(v["gpu_peak_mib"] for x in a for v in x["rounds"])


def kernel(r):
    s=r["symbol"]
    if "NTT_" in s:
        label=("INTT" if "INTT_" in s else "NTT")+(" true" if "Lb1" in s else " false")+" mode "+s.split("MODEE")[1][0]
        op="Polynomial transforms in key switching and rescaling"
    else:
        label,op=next((name,role) for name,role in [
            ("copy_","Limb partition copy"),("hoistedRotateDotKSK_2_","Rotation key-switch product"),
            ("DecompAndModUpConv","Key-switch decomposition and basis extension"),
            ("ModDown2","Key-switch modulus reduction")] if name in s)
    return [label,r["calls"],r["ns"]/1e6,100*r["ns"]/ns,op]


kernels=rows("p21")
ns=sum(x["ns"] for x in kernels)
top=table("Kernel Launches Total-ms Percent FIDESlib-operation",[kernel(x) for x in kernels[:10]])
up=rows("p19_upload")
w=up[0]["rounds"]
payload=table("Layer.round Original-CT New-CT Up-limbs Old-up-B New-up-B New-down-B Mean-GPU-ms",
 [[f"{i//4}.{i%4+1}",b["up_ct"],x["up_ct"],x["up_limbs"],b["upload"],x["upload"],x["download"],
   mean(r["rounds"][i]["gpu_ms"] for r in up)] for i,(b,x) in enumerate(zip(rows("p13_fold")[0]["rounds"],w))])
correct=[sum((x[k][1]>x[k][0])==x["label"] for x in full) for k in ("plaintext_logits","hybrid_logits")]
# Independent replay of the uninterrupted P19 validation.
p19=rows("p19_memory")
assert len(p19)==872 and len({(x["client_pid"],x["server_pid"]) for x in p19})==1
for i,(x,b) in enumerate(zip(p19,full)):
    assert x["index"]==i and x["transport"]=="uploadmem" and x["session_start"]==0
    assert x["client_pid"]!=x["server_pid"] and x["security"]=="HEStd_128_classic"
    assert all(x[k]==b[k] for k in ("label","plaintext_logits","checkpoint_sha256"))
    assert [(v["layer"],v["round"]) for v in x["rounds"]]==[(j//4,j%4+1) for j in range(8)]
    assert all(v["up_ct"]==1 for v in x["rounds"] if v["round"]==2)
    assert max(x["hidden_errors"])<.001
    assert max(abs(a-b) for a,b in zip(x["plaintext_logits"],x["hybrid_logits"]))==x["logit_error"]<.01
    assert x["same_class"]
    assert (x["plaintext_logits"][1]>x["plaintext_logits"][0])==(x["hybrid_logits"][1]>x["hybrid_logits"][0])
hits=[sum((x[k][1]>x[k][0])==x["label"] for x in p19) for k in ("plaintext_logits","hybrid_logits")]
traffic,={tuple(sum(v[k] for v in x["rounds"]) for k in ("upload","download")) for x in p19}
setup,={x["setup_bytes"] for x in p19}
times=sorted(x["encoder_wall_ms"]+x["embedding_ms"]+x["classifier_ms"] for x in p19)
i,rem=divmod(95*(len(times)-1),100)
p95=times[i]+rem/100*(times[i+1]-times[i])
worst=max(x["logit_error"] for x in p19)
result=f"""# CipherLM return 4 | Memory and probability uploads

## 1. Summary

P19 is now the default for ordinary inference. On the RTX 4060 Laptop it matched all {len(p19)} plaintext predictions in one session. Both paths scored {hits[0]}/{len(p19)} ({hits[0]/len(p19):.6%}).
The earlier P18 folded path matched all {len(full)} SST-2 predictions across two sessions. Both paths scored {correct[0]}/{len(full)}.
Server RSS growth flattened. The P18 device peak was {peak(full)} MiB, above the 6 GiB target.
The probability upload variant passed G1 with {variants[-1][-1]} matches. Traffic fell from {variants[-2][3]:,} to {variants[-1][3]:,} B per inference ({1-variants[-1][3]/variants[-2][3]:.2%} less).
CUPTI provided kernel times after Nsight Systems failed to export kernel records. DRAM throughput remains unavailable.

## 2. Task status

|Phase|Status|Commit|Evidence under results/raw|
|---|---|---|---|
|P18|DONE, peak goal missed|6e8c30e|p18_mem200 and p18_mem872|
|P19|DONE|d4c0447, f2ea6fd|p19_upload and p19_memory|
|P20|DONE|437b0d6|p10_base, p10_both, p13_fold and p19_upload|
|P21|PARTIAL|6964f8c|p21|
|P22|DONE|96723f3|[PDF ledger](related_work.md)|

## 3. Measured results

### Default P19 full validation | MEASURED

One native client and server pair processed the entire SST-2 validation split in order. Recomputed from results/raw/p19_memory.jsonl with checkpoint SHA-256 `{p19[0]["checkpoint_sha256"]}`.

{table("Examples Torch-correct P19-correct Matches Max-logit-error Peak-MiB",[[len(p19),*hits,sum(x["same_class"] for x in p19),worst,peak(p19)]])}

{table("Mean-ms Median-ms P95-ms Upload-B Download-B Total-B Setup-B",[[mean(times),median(times),p95,*traffic,sum(traffic),setup]])}

Per-example latency includes embedding, local encoder IPC and classification. It excludes tokenization, setup, reference checks and network delay. The fixed-sample table below reports encoder-only median latency. Setup is charged once. Device-wide peak exceeded 6 GiB by {peak(p19)-6144} MiB.

Build the patched binary from the repository root in WSL with `python3 fhe/p18_build.py`. In Windows, `python model/pipeline.py`, `--stdin` and `--indices` use P19. Indexed runs write to ignored fhe/build/p4/p19_inference.jsonl. Historical benchmark flags retain their original layouts. To repeat full validation in a fresh output workspace with cached model and data, run `python model/pipeline.py --transport uploadmem`. Preserve the original log. To regenerate this report without a GPU use `make reproduce`.

### P18 memory

![Live device and native host memory](memory18.svg)

Original 200-example trace versus the first 200 patched examples, same dev order. The server samples cudaMemGetInfo after dropping the last batch and synchronizing. RSS comes from /proc/self/statm in the two native processes. The Windows Python harness is excluded. Pool metrics are CUDA default pool current allocations and reservations. Heap is glibc mallinfo2 allocated arena bytes. Slopes and ordinary least-squares R-squared use live MiB versus zero-based index, not cumulative peaks.

{memory}

Device-wide VRAM fluctuates in steps rather than linearly. Original server RSS and used pool bytes show near-linear growth. Patched usage settles after an early slab allocation. Between requests the ciphertext registry was empty and the original plaintext registry ranged from {min(x['live_pt'] for x in old)} to {max(x['live_pt'] for x in old)}. The original pool gained {(old[-1]['pool_used']-old[0]['pool_used'])*1048576/199:g} bytes per request. No evidence of growing live ciphertext counts.

In FIDESlib src/CKKS/LimbPartitionMGPU.cu the non-graph path allocated a temporary digits array without releasing it. The patch frees it on its stream after use and preserves graph-owned arrays. In src/CudaUtils.cu stream initialization created two events into one handle. The historical P18 patch retains one creation and lowers the default cached slab size from 1024 to 256 MiB for eligible sizes. The changes were tested together. Individual causal shares are unknown. The original install is untouched.

Full run per-session peaks from the 2 ms sampler were {peak(full[:793])} and {peak(full[793:])} MiB. Overall excess above 6144 MiB was {peak(full)-6144:.3f} MiB. Device-wide jumps cannot be attributed to this process from cudaMemGetInfo alone. The first session ended at server RSS {full[792]['rss']} MiB. Full max logit error {max(x['logit_error'] for x in full)}. Mean encoder wall {mean(x['encoder_wall_ms'] for x in full):.3f} ms. Accuracy {correct[0]/len(full):.6%}.

### Upload layout

{payload}

Original uploads per layer were one hidden ciphertext, 63 signed probability diagonals shared across heads, one FFN input and two contraction inputs. Each fresh object has four limbs per polynomial and {w[0]['upload']:,} serialized bytes. Across both layers the original upload is {variants[2][1]:,} B. Setup of {up[0]['setup_bytes']:,} B is separate.

P19 stores the two heads in opposite halves with 63 blocks each, one 32-row diagonal in each 64-lane block. A one-block rotation per offset aligns the selected pair to blocks 63 and 127. One plaintext mask selects both and six doubling rotations plus additions broadcast each to its 64 feature blocks. Per layer this adds 441 rotations, 63 mask products and 378 additions. One parallel mask level precedes the V product and dense projection, fitting the existing depth-three chain. No additional round or parameter change. R1 still folds both heads. The client still uses public-key encryption.

OpenFHE include/openfhe/pke/cryptocontext.h lines 1419 and 1445 and FIDESlib api/CryptoContext.cpp lines 644 and 664 provide Encrypt overloads with PrivateKey. Availability was checked in source only. Seeded serialization is UNVERIFIED. FIDESlib api/Serialize.hpp lists binary and JSON. OpenFHE Compress reduces limbs and is distinct from seeded representation.

### P20 | MEASURED

{comparison}

All four runs used the same 100 inputs, checkpoint and eight exchanges. Plaintext logits matched across runs. Hybrid logits differed from p10_base on every input in each of the other runs, but all predicted classes agreed. Client is mean encrypt/write, read/decrypt, plain work, embedding and head. GPU is mean synchronized evaluation. Median wall covers the local encoder and IPC. Peak is device-wide. Runs differ in system load, capture overhead and allocator build. P19 used the patched build. P19 reduced local wall time but increased GPU evaluation time versus P13.

### P21 | MEASURED

First layer of one P19 request, including server R1 through R4. The trace contains {len(kernels)} distinct symbols and {ns/1e6:.6f} ms summed kernel time. Percentages use summed durations, which can overlap. Boolean and mode distinguish compiled transform variants. Operation labels identify shared primitives, not exclusive attribution to a particular projection.

{top}

The initial nsys conversion reported “Wrong event order”. A retry with CPU context switching disabled generated a report but cuda_gpu_kern_sum reported no kernel data. The CUDA toolkit CUPTI concurrent kernel activity fallback captured names, counts and durations. No DRAM bandwidth counters or transfer throughput were measured. Build with TRACE_LAYER=ON against the patched prefix and set CIPHERLM_PROFILE=1 for one native upload input. The aggregation groups the fresh kernels21.tsv by mangled symbol and sums nanoseconds. Use a fresh trace output directory because callbacks append.

### P22 | REPORTED

[EncFormer](https://arxiv.org/pdf/2604.09975), [SoK](https://opencryptology.org/2026/491.pdf) and [Tricycle](https://opencryptology.org/2025/1200.pdf) are recorded in [related work](related_work.md). NOT COMPARABLE due to different hardware, protocols and workloads.

## 4. Cost model

{table("Variant Measured-B Modeled-100Mbps-ms Modeled-1Gbps-ms",[[v[0],v[3],8*v[3]/100000+160,8*v[3]/1000000+160] for v in variants])}

Network only, eight sequential 20 ms RTTs plus serialized bits divided by rate. Excludes setup and processing.

## 5. Observations

### Logged facts

- The patched server heap stayed within {max(x['heap_used'] for x in full[:793])-min(x['heap_used'] for x in full[:793]):.4f} MiB over the uninterrupted prefix (p18_mem872).
- R2 now uploads one fresh ciphertext per layer (p19_upload).

### Hypotheses

- The missing release and duplicate event contributed to the original linear drift.
- External allocations may explain some transient device peaks.

## 6. Deviations and assumptions

The app update interrupted P18 after 793 examples. The validated prefix was retained and the remaining 79 ran with fresh keys. Part of the original memory run overlapped a low-priority vendor build. P19 subsequently completed a separate uninterrupted full validation. No changed tolerances or CKKS parameters. G1 and full paired accuracy passed. No new inference correctness failure occurred.

## 7. Blockers and failures

Nsight export limitations are detailed above. The earlier unused-ring NTT mismatch and historical native abort remain unresolved. See [blockers](BLOCKERS.md). Rebuild the isolated copy with WSL python3 fhe/p18_build.py. The mem200 mode uses the original binary. mem872 and upload use the isolated binary. Regenerate plots and tables with make reproduce.

## 8. Open decisions

Contribution framing, license and venue. Rental remains excluded.

## 9. UNVERIFIED

Seeded serialization, actual network delays, DRAM throughput, individual patch effects, cause of external VRAM fluctuations and stability beyond the measured session.

## 10. Suggested next steps

1. Investigate the P19 device peak above the memory target.
2. Separate device-wide and per-process allocations during a controlled replay.
3. Repeat the profile with hardware counter access.
"""
Path("docs/RESULTS_RETURN_4.md").write_bytes(result.encode())
