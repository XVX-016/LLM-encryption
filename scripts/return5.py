"""Rebuild release checks, current totals and paper assets using only tracked evidence."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

raw = Path("results/raw")
docs = Path("docs")


def rows(name):
    return [json.loads(s) for s in (raw / (name + ".jsonl")).read_text().splitlines()]


def table(header, data):
    def line(row):
        assert len(row) == len(header.split())
        return "| " + " | ".join(map(str, row)) + " |"
    return "\n".join([line(header.split()), line(["---"] * len(header.split())), *map(line, data)])


def write(path, text):
    path.write_bytes((text.strip() + "\n").encode())


def verify(data, reference):
    assert len({(x["server_pid"], x["client_pid"]) for x in data}) == 1
    for x, y in zip(data, reference, strict=True):
        assert all(x[k] == y[k] for k in ("index", "label", "checkpoint_sha256", "plaintext_logits"))
        a, b = x["plaintext_logits"], x["hybrid_logits"]
        assert max(abs(i-j) for i,j in zip(a,b)) == x["logit_error"] < .01
        assert (a[1]>a[0]) == (b[1]>b[0]) and x["same_class"]
        assert max(x["hidden_errors"]) < .001 and len(x["rounds"]) == 8
        assert x["gpu_clock_mhz"] and x["gpu_temp_c"]


full = rows("p19_memory")
assert len(full) == 872 and [x["index"] for x in full] == list(range(len(full)))
verify(full, rows("p19_full"))
run = rows("p24")
assert len(run) == 40
verify(run, full[:len(run)])
with (raw/"p24.csv").open() as stream:
    reader = csv.reader(stream)
    next(reader)
    samples = [(int(t), int(p), float(d), float(r), float(u)) for t,p,d,r,u in reader]
assert all(x[0] < y[0] for x,y in zip(samples,samples[1:]))
assert set(x[1] for x in samples) == set(range(-2,8*len(run)))
assert "No running processes found" in (raw/"p24_idle.txt").read_text()
old_peak = max(x["device_high"] for x in full)
old, mark = next((x,r) for x in full for r in x["rounds"] if r["gpu_peak_mib"] == old_peak)
peak = max(samples, key=lambda s:s[2])


def phase(p):
    return "startup" if p == -2 else "idle" if p == -1 else f"L{p%8//4} R{p%4+1}"


def phase_table():
    for name in dict.fromkeys(phase(p) for _,p,*_ in samples):
        group = [s for s in samples if phase(s[1]) == name]
        t,p,d,r,u = max(group,key=lambda s:s[2])
        yield [name,len(group),t,p//8 if p>=0 else "—",d,r,u]


phases = table("Phase Samples Unix-µs Index Device-MiB Reserved-MiB Used-MiB", phase_table())
print(phases, peak, max(x["logit_error"] for x in run))

def payload(data):
    pair, = {tuple(sum(r[k] for r in x["rounds"]) for k in ("upload","download")) for x in data}
    return pair


up, down = payload(full)
total = up + down
first = full[0]
parts = ["public","rot","mult","context","context.dev"]
sizes = [first["setup_"+k] for k in parts]
keys = sum(sizes[:3])
setup = sum(sizes)
assert all(x["setup_bytes"] == setup for x in full)
base = rows("p10_base")
assert all(x["setup_bytes"] == setup for x in base)
saving = sum(payload(base))-total
crossover = math.ceil(setup/total)
hits = sum((x["hybrid_logits"][1]>x["hybrid_logits"][0]) == x["label"] for x in full)
wall = lambda x: x["encoder_wall_ms"] + x["embedding_ms"] + x["classifier_ms"]
error = max(x["logit_error"] for x in full)
headline = f"""> **Current default · P19 on RTX 4060 Laptop**
> {hits}/{len(full)} correct ({hits/len(full):.6%}) on both paths, {len(full)}/{len(full)} matches, maximum logit error {error:.6g}. Median local latency {median(map(wall,full)):.3f} ms including embedding and classification. Device peak {old_peak} MiB.
> Setup {setup:,} B once ({keys:,} B keys), then {up:,} B up + {down:,} B down = {total:,} B per inference. Cumulative payload covers setup at request {crossover}. Source `results/raw/p19_memory.jsonl`."""


def annotate(path, note):
    text = path.read_text(encoding="utf8")
    title, body = text.split("\n",1)
    if "<!-- current -->" in body:
        body = body.split("<!-- /current -->",1)[1]
    write(path, f"{title}\n\n<!-- current -->\n{headline}\n> {note}\n<!-- /current -->\n\n{body.lstrip()}")


for suffix in ("","_2","_3","_4"):
    annotate(docs/f"RESULTS_RETURN{suffix}.md",
             "Earlier experiments below retain their original layouts and sample sizes. See [current results](RESULTS_RETURN_5.md).")
annotate(Path("README.md"),"See [validation and setup accounting](docs/RESULTS_RETURN_5.md).")
print(headline, sizes, math.ceil(setup/saving))

paper = docs/"paper"
paper.mkdir(exist_ok=True)
stages = [base, rows("p10_both"), rows("p13_fold"), rows("p19_upload")]
gpu, cpu = rows("p6_1"), rows("p11_cpu")
for group in [*stages,gpu,cpu]:
    assert len(group) == 100
    assert all(x["index"] == y["index"] and x["checkpoint_sha256"] == first["checkpoint_sha256"]
               for x,y in zip(group,base))
assert payload(stages[-1]) == (up,down)
colors = ["#24476b","#008579","#bd572a","#765396"]


def chart(file,title,legend,bars):
    height = 132+54*len(bars)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" font-family="Arial,sans-serif" fill="#19324b" font-size="16">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="32" y="42" font-size="25" font-weight="bold">{title}</text>']
    for i,key in enumerate(legend):
        svg.append(f'<rect x="{32+235*i}" y="68" width="16" height="16" fill="{colors[i]}"/><text x="{56+235*i}" y="82">{key}</text>')
    scale = 600/max(sum(v) for _,v in bars)
    for i,(label,values) in enumerate(bars):
        x,y = 240,110+54*i
        svg.append(f'<text x="32" y="{y+20}">{label}</text>')
        for j,v in enumerate(values):
            svg.append(f'<rect x="{x:.3f}" y="{y}" width="{scale*v:.3f}" height="28" fill="{colors[j]}"/>')
            x += scale*v
        svg.append(f'<text x="{x+10:.2f}" y="{y+20}">{sum(values):.2f}</text>')
    write(paper/file,"\n".join(svg+["</svg>"]))


chart("traffic.svg","Serialized traffic per inference · MB",["Upload","Download"],
      [(f"{name} · n={len(data)}",[n/1e6 for n in payload(data)])
       for name,data in zip(["Original","P10 combined","P13 folded","P19 packed upload"],stages)])
labels = ["Client send","GPU evaluation","Server write","Client receive + plain"]
timings = []
details = []
for group in zip(*(x["rounds"] for x in full)):
    r = group[0]
    label = f'L{r["layer"]} R{r["round"]}'
    values = [mean(sum(v[k] for k in ks) for v in group) for ks in
              [("encrypt_and_write_ms",),("gpu_ms",),("server_write_ms",),("read_and_decrypt_ms","client_plain_ms")]]
    timings.append((label,values))
    details.append([label,r["upload"],r["download"],*(f"{v:.3f}" for v in values)])
chart("latency.svg",f"Mean measured components · ms per round · n={len(full)}",labels,timings)
rounds = table("Round Up-B Down-B Send-ms GPU-ms Write-ms Receive+plain-ms",details)
write(paper/"latency.md",rounds)

svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 480" font-family="Arial,sans-serif" font-size="16" fill="#19324b">',
       '<rect width="100%" height="100%" fill="white"/>',
       '<text x="32" y="38" font-size="24" font-weight="bold">P19 memory · MiB by validation index</text>']
for v in range(0,8193,2048):
    y = 410-v/26
    svg.append(f'<path d="M85 {y}H960" stroke="#ccd7de"/><text x="72" y="{y+5}" text-anchor="end">{v}</text>')
for j,(key,label) in enumerate([("device_high","Device high to date"),("vram","Device after input"),("pool_reserved","Pool reserved"),("pool_used","Pool used")]):
    pts = " ".join(f'{85+i*875/(len(full)-1):.2f},{410-x[key]/26:.2f}' for i,x in enumerate(full))
    svg.append(f'<text x="{85+j*220}" y="72" fill="{colors[j]}">{label}</text><polyline points="{pts}" fill="none" stroke="{colors[j]}" stroke-width="2"/>')
for i in [0,200,400,600,800,len(full)-1]:
    svg.append(f'<text x="{85+i*875/(len(full)-1)}" y="440" text-anchor="middle">{i}</text>')
write(paper/"vram.svg","\n".join(svg+["</svg>"]))
cost = table("Path N Median-ms Input-bytes Output-bytes Source",[
    ["CPU FP32 single thread",len(cpu),median(x["median_ms"] for x in cpu),0,0,"p11_cpu"],
    ["GPU FP32",len(gpu),median(x["median_ms"] for x in gpu),0,0,"p6_1"],
    *[["P19 local IPC",len(a),f"{median(map(wall,a)):.6f}",up,down,n] for a,n in
      [(stages[-1],"p19_upload"),(full,"p19_memory")]]])
write(paper/"cost.md",cost)
fit = rows("p16")
write(paper/"weights.md",table("Layer Map Bias N Rank/columns Relative-Frobenius Max-weight-error Held-out-max",[
    [x["layer"],x["op"],"known" if x["known_bias"] else "fitted",x["n"],f'{x["rank"]}/{x["columns"]}',
     x["relative_frobenius"],x["max_weight"],x.get("heldout") if x.get("heldout") is not None else "—"] for x in fit]))
comparison = [[f'[{x["name"]}]({x["url"]})',x["hardware"],x["workload"],x["latency"],"NOT COMPARABLE"]
              for x in rows("p6_2") if x["name"]!="THE-X"]
for line in (docs/"related_work.md").read_text(encoding="utf8").splitlines():
    if line.startswith(("| THE-X ","| EncFormer ","| SoK Private ","| Tricycle ")):
        name,_,work,hw,result,_,url = map(str.strip,line.strip("|").split("|"))
        comparison.append([f"[{name}]({url})",hw,work,result,"NOT COMPARABLE"])
write(paper/"comparison.md",table("System Hardware Workload Reported-result Status",[
    ["CipherLM","RTX 4060 Laptop","BERT-Tiny SST-2 length 32",f"{median(map(wall,full)):.3f} ms median local, {total} B","MEASURED"],
    *comparison]))
write(paper/"CAPTIONS.md",f"""# Figure and table captions

1. [Traffic](traffic.svg). Decimal MB in both directions on identical fixed examples. Each bar excludes setup. Logs in results/raw are p10_base, p10_both, p13_fold and p19_upload, respectively.
2. [Latency](latency.svg) and [values](latency.md). Arithmetic means across p19_memory. Send includes encryption and writing, receive includes reading, decryption and plaintext round work. Component sums exclude server import, scheduling, embedding and classification. They are not elapsed times.
3. [VRAM](vram.svg). Full p19_memory run. The cumulative high preserves short spikes between end-of-input samples. Reserved and used pool traces nearly overlap. Neither measures total process memory. See [phase replay](../RESULTS_RETURN_5.md).
4. [Cost](cost.md). MEASURED local latency without tokenization, setup or network. Plaintext uses the median of per-input medians over {cpu[0]['runs']} forwards. Hybrid uses one pass per example including embedding, IPC and classification. Only the fixed subset is paired. Bytes cover client/server transfer only.
5. [Weights](weights.md). P16 client-visible least squares, 32 rows per example including padding. Relative Frobenius error compares with public weights. Held-out maxima use the final 20 examples where available. Blank entries lack a holdout.
6. [Systems](comparison.md). Reported entries from p6_2 and the [reviewed ledger](../related_work.md). Hardware, model, security assumptions or timing boundaries differ or are unspecified. No speedup ratio is inferred.
""")

trace = rows("p9")[-1]
def recovery(op,known,n):
    return ", ".join(f'L{x["layer"]} {x["relative_frobenius"]:.4g}' for x in fit
                     if x["op"]==op and x["known_bias"]==known and x["n"]==n)


qa = [
("Which adversary does this protect against?",
 "The server follows the protocol and sees ciphertexts, public weights, evaluation material, shapes and traffic. A malicious host, a corrupted client and side channels are outside the [threat model](SPEC.md)."),
("How do we know the server did not load a secret key?",
 f"The [P9 trace](../results/raw/p9.jsonl) on index {trace['index']} observed {trace['threads']} server tasks with setup reads {', '.join(trace['setup'])}. The [audit](RESULTS_RETURN_2.md) checked fork order and paths. This was a historical sample under one OS account. Isolation against a hostile host is UNVERIFIED."),
("Is this end-to-end server-only encrypted inference?",
 f"No. Across {len(first['rounds'])} exchanges the client sees intermediate outputs and applies softmax, GELU, residuals and normalization. It also runs embeddings and the classifier. See [execution plan](SPEC.md) and [timings](paper/latency.md)."),
("Can the client identify the expansion weights?",
 f"With public bias, four examples gave relative errors {recovery('up',True,4)}. Fitting the intercept at 80 gave {recovery('up',False,80)} with rank 128/129. Low prediction error alone does not identify unique coefficients. [P16](paper/weights.md)"),
("What about contraction weights?",
 f"The fitted design reached rank 513/513 at 17 examples in both layers, versus 512 at 16. Relative errors at 17 were {recovery('down',False,17)}. This is a tested prefix of public data, not a universal sample bound. [P16](paper/weights.md)"),
("Were the same weights and inputs used for the two accuracy numbers?",
 f"Each record pairs reference and hybrid logits. The logged SHA-256 is `{first['checkpoint_sha256']}`. All {len(full)} indices matched the [earlier run](../results/raw/p19_full.jsonl) in checkpoint, labels and reference logits. [Current log](../results/raw/p19_memory.jsonl)"),
("Could equal accuracy hide disagreements?",
 f"The [paired run](../results/raw/p19_memory.jsonl) had {hits} correct on each path, zero class changes and maximum absolute logit difference {error}. Generalization beyond SST-2 development data is UNVERIFIED."),
("Where did the byte reduction come from?",
 f"On paired inputs, packing and level reduction, score folding and probability packing moved total MB through {' → '.join(f'{sum(payload(a))/1e6:.2f}' for a in stages)}. [Chart](paper/traffic.svg), [P13](RESULTS_RETURN_3.md), [P19](RESULTS_RETURN_4.md)."),
("What does a single fresh request really transfer?",
 f"Setup plus one payload is {setup+total:,} B. Rotation keys alone cost {sizes[1]:,} B. Payload overtakes setup at {crossover} requests with session reuse. [P19](../results/raw/p19_memory.jsonl)"),
("Why not run locally?",
 f"On fixed inputs median CPU and GPU times were {median(x['median_ms'] for x in cpu)} and {median(x['median_ms'] for x in gpu)} ms. P19 took {median(map(wall,stages[-1])):.3f} ms before network delay. No local speed advantage was measured. [Cost](paper/cost.md)"),
("Does smaller traffic imply a faster server?",
 "The [paired P20 table](RESULTS_RETURN_4.md) records higher mean GPU evaluation for P19 than P13 despite lower traffic. The server expands probability diagonals. Real network latency is UNVERIFIED."),
("Does this fit below 6 GiB?",
 f"The [full trace](paper/vram.svg) reached {old_peak} MiB device-wide. The [quiet-start replay](../results/raw/p24.csv) reached {peak[2]} MiB. The pool excludes other allocations. A guaranteed device ceiling is UNVERIFIED."),
("Did the stability workaround resolve the native crash?",
 "The [full run](../results/raw/p19_memory.jsonl) used one process pair with one server OpenMP worker and synchronization after serialization. The earlier crash cause and a permanent fix are UNVERIFIED. The unused vendor NTT discrepancy remains open. [Blockers](BLOCKERS.md)"),
("Is the result faster than EncFormer?",
 "NOT COMPARABLE. [EncFormer Table VIII](related_work.md) covers BERT-base at 128 tokens on A100 with network estimates and MPC nonlinearities. Here the client runs plaintext nonlinearities at 32 tokens. [Systems table](paper/comparison.md)"),
("Does THE-X establish an accuracy or performance advantage?",
 "NOT COMPARABLE. [THE-X Table 1](related_work.md) reports 82.45% baseline and 82.11% HE SST-2 with approximations. Here both paths use the same saved classifier with client nonlinearities. Matched checkpoints, traffic and latency are UNVERIFIED.")
]
assert len(qa)==15
write(docs/"VIVA.md","# CipherLM viva notes\n\n"+"\n\n".join(
    f"### {i}. {q}\n\n{a}" for i,(q,a) in enumerate(qa,1)))

release, = rows("p23")
fixed = stages[-1]
assert all(x["logit_error"]<.01 for x in fixed) and sum(x["same_class"] for x in fixed)>=99
report = f"""# CipherLM return 5 | Release checks, memory and costs

## 1. Summary

{headline}

G1 and G2 passed. G3 covers instrumented local costs, with process VRAM only partially observable. G4 remains a conditional model. G5 passed for tagged tables with their templates.
The historical device peak first appeared in the report for index {old['index']}, layer {mark['layer']}, R{mark['round']}. Exact phase remains UNVERIFIED.
The quiet-start replay peaked at {peak[2]} MiB. Setup exceeds the first {crossover-1} requests combined.

## 2. Task status

{table("Phase Status Commit Evidence",[
["P23","DONE","679e849","[Archive check](../results/raw/p23.jsonl)"],
["P24","PARTIAL","fdf546b","[Samples](../results/raw/p24.csv), [validation](../results/raw/p24.jsonl), historical phase unresolved"],
["P25","DONE","a915ad4","[Full P19](../results/raw/p19_memory.jsonl)"],
["P26","DONE","4693c36","[Figures and tables](paper/CAPTIONS.md)"],
["P27","DONE","c588425","[Viva notes](VIVA.md)"]])}

## 3. Measured results

### P23 · Tagged snapshot

Local tag `{release['tag']}` points to `{release['commit']}` before these phases. From fresh WSL extracts of `git archive v0.1`, the README build `cmake -S fhe -B fhe/build && cmake --build fhe/build --target r1 -j4` returned `{release['build']}` with preinstalled vendor libraries. The tagged Makefile build target is a placeholder. This tests compilation, not a clean dependency install or fresh training.

{release['test']} All four return reports and the P18 SVG matched exactly. This checks table generation with the tracked prose and markers intact. The [ledger](related_work.md) supplies literature context separately.

The smaller slabs require `python3 fhe/p18_build.py` in WSL and external vendor source. It uses `tempfile.mkdtemp` and copies `third_party/FIDESlib` before replacing a single matching initializer in the **copy** of `src/CudaUtils.cu`. In `GPUmalloc`, requests through 64 MiB select 64 MiB, above that through 256 MiB select 256 MiB, and larger requests select 1024 MiB. The existing below-64-KiB branch overrides that choice, rounds to a power of two starting at 1024 bytes and sets the MiB count to rounded bytes divided by 1024. Under MEMPOOL the cached power-of-two path allocates a slab when its free list is empty. This is not a GPU memory cap. The private install goes to `fhe/build/p18-install`. No vendor-tree edit or setup patch is required. The archive alone lacks that vendor source.

### P24 · Device and default CUDA pool

The earlier [full log](../results/raw/p19_memory.jsonl) recorded {old_peak} MiB with {old['reserved_at_peak']} MiB reserved and {old['used_at_peak']} MiB used. The previous round's cumulative high was {old['rounds'][3]['gpu_peak_mib']} MiB. The increase occurred after that read and by the next read, including intervening waits. Startup is excluded. The old run has no timestamp at the maximum.

For the replay, [nvidia-smi](../results/raw/p24_idle.txt) showed no GPU processes before launch. No user application was forcibly closed. Run `python model/pipeline.py --transport phase` on Windows after the private build with fresh output paths. The same first {len(run)} examples passed in one session, maximum logit error {max(x['logit_error'] for x in run)}. The original spike did not repeat. GPU samples spanned {min(x['gpu_clock_mhz'] for x in run)}–{max(x['gpu_clock_mhz'] for x in run)} MHz and reached {max(x['gpu_temp_c'] for x in run)} °C.

{phases}

Each row shows the first maximum for that phase with nearby pool readings. Sampling starts after the server receives setup. A 2 ms sleep separates queries. CSV phase −2 means server initialization, −1 means waiting or bookkeeping, otherwise index × 8 + layer × 4 + round − 1. Active timing spans server input import through synchronized output serialization. Phase is read just before cudaMemGetInfo. Pool queries follow sequentially. The replay maximum first appeared during {phase(peak[1])} at index {peak[1]//8}. Shorter spikes can escape sampling.

### P25 · Setup and local performance

{table("Setup-object Bytes",[*zip(parts,sizes),["Keys only",keys],["Complete setup",setup]])}

{table("Sample N Matches Max-logit-error Median-local-ms",[
    [name,len(a),sum(x['same_class'] for x in a),max(x['logit_error'] for x in a),f"{median(map(wall,a)):.6f}"]
    for name,a in [("p19_upload",fixed),("p19_memory",full),("p24",run)]])}

{rounds}

Full-run arithmetic means. Client/server peak host RSS {max(x['client_rss_peak_mib'] for x in full):.3f}/{max(r['server_rss_peak_mib'] for x in full for r in x['rounds']):.3f} MiB. Peak pool reservation {max(x['pool_reserved_high'] for x in full)} MiB. Checkpoint SHA-256 `{first['checkpoint_sha256']}`. [Transport and rotation details](RESULTS_RETURN_4.md) and [component definitions](paper/CAPTIONS.md).

## 4. Cost model

{cost}

All latency rows are MEASURED. Local plaintext bytes denote inter-party payload only. MODELED session bytes for N requests equal {setup:,} + {total:,} × N assuming key reuse and no network framing. The first request costs {setup+total:,} B. The setup share falls below half at N = {crossover}. At N = {len(full)}, average cost is {total+setup/len(full):,.2f} B per request.

Against [original traffic](../results/raw/p10_base.jsonl), P19 saves {saving:,} B each time. Both pay identical setup, so savings begin with the first request. Charging only P19 for fresh setup versus an already initialized original session gives a crossover at {math.ceil(setup/saving)} requests. No positive N makes remote traffic cheaper than local plaintext's zero inter-party bytes.

## 5. Observations

### Logged facts

- [P19](../results/raw/p19_memory.jsonl) exceeded the device target while peak default-pool reservation remained below it.
- [P24](../results/raw/p24.csv) captured startup, waiting and every active round in the replay.
- [P16](paper/weights.md) separates prediction error from coefficient recovery.

### Hypotheses

- Other GPU activity or accounting outside the sampled pool could explain the transient. No logged measurement identifies its owner.

## 6. Deviations and assumptions

The replay targets the historical spike window rather than another full split. The idle check is a launch snapshot. No continuous proof of exclusivity. No CKKS, model, dataset or tolerance change. Local time excludes tokenization, setup, reference checking and real network delay. Prior variants retain their measured results. The literature comparison supplements raw rows with the reviewed ledger. No paper text was generated.

## 7. Blockers and failures

A separate destructive-template test in a temporary extract returned `{release['template']}`. Retaining the tracked templates and clearing just table rows succeeded. No inference correctness failure occurred. The earlier native crash and unused vendor NTT failure remain unresolved. See [blockers](BLOCKERS.md).

## 8. Open decisions

Contribution framing, venue and license remain open. GPU rental is excluded.

## 9. UNVERIFIED

Exact historical phase, attribution to a process, continuous GPU exclusivity, a hard memory ceiling, fresh private installation on another machine and wide-area performance.

## 10. Suggested next steps

1. Capture concurrent host process counters and device timestamps over a full split.
2. Pin the external vendor source and test private installation on an independent host.
"""
write(docs/"RESULTS_RETURN_5.md", report)
