"""Generate P28b evidence from paired raw rows. Run from repository root."""
from pathlib import Path
from statistics import median
from return6 import rows, table, scalar, hoist, reference, r1, r2, b

for sample in (scalar, hoist):
    for i,(x,y) in enumerate(zip(sample,reference)):
        assert x["seed"]==y["seed"]==42 and x["ordinal"]==i
        assert x["selection"]==y["selection"]
        assert len(x["hybrid_logits"])==len(y["plaintext_logits"])==2
        assert x["same_class"] and x["logit_error"] < .01

def med(a, offsets):
    return median(sum(x["rounds"][i]["gpu_ms"] for i in offsets) for x in a)

def timing(a):
    return [a[0]["transport"],len(a),*(med(a,i) for i in [(0,4),(1,5),(0,1,4,5)]),
            min(x["gpu_clock_mhz"] for x in a),max(x["gpu_clock_mhz"] for x in a),
            max(x["gpu_temp_c"] for x in a)]

def accuracy(a):
    return [a[0]["transport"],len(a),sum(x["same_class"] for x in a),max(x["logit_error"] for x in a)]

paired=hoist[:len(scalar)]
assert med(paired,(0,1,4,5)) >= med(scalar,(0,1,4,5))
report=Path("docs/RESULTS_RETURN_7.md")
text=f"""# CipherLM return 7

## P28b · Hoisted attention rotations

G1 passed. Hoisting was slower on the paired sample. The default remains upload and the conditional end-to-end timing is omitted.

{table("Mode Examples Matches Max-absolute-logit-error",[accuracy(x) for x in (scalar,hoist[:44],hoist)])}

The first hoisted subset is the original prefix from b951d04. The remaining {len(hoist)-44} examples used a new session with fresh keys. The prefix and continuation match p19_upload in sample order, seed, checkpoint, labels and plaintext logits. The pipeline uses NumPy seed {hoist[0]['seed']} without replacement. G1 requires absolute error below 0.01 and at least 99% agreement.

### MEASURED GPU medians

Each observation sums the indicated rounds across both layers before taking the median. Same first examples in each mode, separate sessions. Clock and temperature are per-example samples. These runs do not isolate the effect of clock variation.

{table("Mode N R1-ms R2-ms Combined-ms Min-MHz Max-MHz Peak-C",[timing(x) for x in (scalar,paired)])}

### Rotation counts per layer from source

{table("Mode Round Rotations Baby-rotations Precompute-API-calls Baby-ModUp Total-rotation-ModUp",[[mode,rd,total,b-1,n,prep,total-(b-1)+prep] for mode,n,prep in (("scalar",0,b-1),("hoist",1,1)) for rd,total in (("R1",r1),("R2",r2))])}

Counts include packing, folding and expansion. Each shift counts once. See fhe/r1.cpp make_baby, evaluate, evaluate_r2, run_proj, fold_scores and the transport loop. In pinned FIDESlib api/CryptoContext.cpp, EvalFastRotationPrecompute returns nullptr on GPU. The vector EvalFastRotation calls rotate_hoisted. In src/CKKS/Ciphertext.cpp, rotate performs modup per shift while rotate_hoisted on one GPU performs modupInto once for the batch. ModUp counts are source-derived rotation precomputations, not kernel measurements.

### Interruption

Original exit status, stdout tail and native crash status are unknown. The retained WSL journal shows shutdown near the end of the session. No OOM or segfault match was found. See [diagnostics](BLOCKERS.md#p28b). No causal attribution.

Regenerate with python scripts/return7.py using results/raw/p28_scalar.jsonl, p28_hoist.jsonl and p19_upload.jsonl.
"""
# P30. MS per request, decimal rates, no overlap.
from math import log10, isclose
data = rows("p19_memory")
local = median(x["encoder_wall_ms"]+x["embedding_ms"]+x["classifier_ms"] for x in data)
(setup,payload,rounds), = {(x["setup_bytes"],sum(r["upload"]+r["download"] for r in x["rounds"]),len(x["rounds"])) for x in data}
grid=[]
for rate in (10,100,1000):
    for rtt in (10,50,100):
        warm=local+rounds*rtt+8*payload/(rate*1000)
        once=rtt+8*setup/(rate*1000)
        grid.append([rate,rtt,warm,*(warm+once/n for n in (1,28,872))])
for rate,rtt,warm,*times in grid:
    for n,result in zip((1,28,872),times):
        independent=median(x["encoder_wall_ms"]+x["embedding_ms"]+x["classifier_ms"]
            +sum(rtt+(r["upload"]+r["download"])*8/(rate*1000) for r in x["rounds"])
            +(rtt+x["setup_bytes"]*8/(rate*1000))/n for x in data)
        assert isclose(result,independent,abs_tol=1e-8)
assert all(warm<large<mid<cold for _,_,warm,cold,mid,large in grid)
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 630" font-family="Arial,sans-serif" fill="#162f41">',
     '<title>Modeled P19 latency in seconds per request</title><rect width="900" height="630" fill="#f5f8fa"/>']
def label(x,y,s,size=17,color="#162f41",anchor="middle"):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}">{s}</text>')
label(28,42,"P19   /   MODELED latency per request",27,anchor="start")
label(28,72,"Seconds including local processing and transport. Darker cells indicate longer delays.",17,anchor="start")
for i,h in enumerate(["Mbit/s","RTT (ms)","Warm","N = 1","N = 28","N = 872"]):
    label([70,175,300,460,620,780][i],115,h)
for j,(rate,rtt,*values) in enumerate(grid):
    y=130+48*j+8*(j//3)
    label(70,y+28,rate)
    label(175,y+28,rtt)
    for k,v in enumerate(values):
        x=300+160*k
        t=log10(v/min(row[2] for row in grid))/log10(max(row[3] for row in grid)/min(row[2] for row in grid))
        fill='rgb(%d,%d,%d)'%(222-205*t,241-174*t,240-132*t)
        svg.append(f'<rect x="{x-77}" y="{y}" rx="5" width="154" height="44" fill="{fill}"/>')
        label(x,y+28,f"{v/1000:.3f}",18,"white" if t>.57 else "#102a39")
label(28,606,"Warm excludes setup. N columns spread one setup transfer and one extra RTT across N requests.",16,anchor="start")
Path("docs/paper/network.svg").write_text("\n".join(svg+["</svg>"]),encoding="utf8")
text+=f"""
## P30 · MODELED network latency

![P19 latency by link and session length](paper/network.svg)

All times below are milliseconds per inference. Warm includes the measured local median of {local:.6f} ms across {len(data)} p19_memory examples (embedding, encoder IPC and classifier), plus {rounds} sequential RTTs and {payload:,} B of bidirectional payload. The N columns add one setup RTT and {setup:,} B divided across N requests.

{table("Mbit/s RTT-ms Warm N=1 N=28 N=872",[[r,t,*(f"{v:.3f}" for v in values)] for r,t,*values in grid])}

For rate R in decimal Mbit/s, B bytes take 8B/(1000R) ms. Assume symmetric links, serialized transfers and no overlap. The extra setup RTT is an assumption. Local file IPC remains included. Tokenization, setup computation including key generation, framing, retransmissions and queueing are excluded. No remote link was measured.
"""
report.write_text(text,encoding="utf8")
