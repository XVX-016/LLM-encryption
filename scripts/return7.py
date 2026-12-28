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
env, = rows("p29")
replay=rows("p29_replay")
assert env["build_checks"].count("[100%] Built target r1")==2 and env["replay_check"]=="PASS memory sample 40"
assert len(replay)==40 and len({(x["client_pid"],x["server_pid"],x["checkpoint_sha256"]) for x in replay})==1
for i,x in enumerate(replay):
    h,p=x["hybrid_logits"],x["plaintext_logits"]
    assert x["index"]==i and len(x["rounds"])==8 and x["transport"]=="phase"
    assert x["same_class"] and (h[1]>h[0])==(p[1]>p[0])
    assert max(abs(u-v) for u,v in zip(h,p,strict=True))==x["logit_error"]<.01
    assert max(x["hidden_errors"])<.001 and x["gpu_clock_mhz"] and x["gpu_temp_c"]
assert replay[0]["checkpoint_sha256"]!=reference[0]["checkpoint_sha256"]
text+=f"""
## P29 · Fresh Ubuntu installation

**README alone blocked.** In a new ubuntu:22.04 container with git archive b951d04, make, python, python3 and cmake were missing. Installing Make and Python was sufficient for make reproduce. The compiler, CUDA toolkit, vendor source, patched OpenFHE, FIDESlib, client packages, cached inputs and trained checkpoint were absent. GPU access requires container passthrough. The README does not give a phase replay command. The archived replay files occupy its output paths. The old Python launcher requires wsl.exe even inside Linux. See [diagnostics](BLOCKERS.md#p29).

**After provisioning.** Both the historical and patched r1 targets built. The full installer exited successfully. The make reproduce target and patched phase replay passed. The clean GPU image was {env["image"]} ({env["image_digest"]}) with --gpus all. Run bash scripts/install.sh from an LF archive at its root as container root. The tables argument runs only reproduction. The script installs build-essential, git, certificates and pip, checks out the pinned FIDESlib and OpenFHE sources including submodules, applies the FIDESlib reference patch, builds static OpenFHE and the SM 89 vendor and project targets, and installs the CPU test dependencies. The Linux launcher now invokes the binary directly. Windows retains WSL.

For bash scripts/install.sh replay, provide the README caches for BERT-Tiny and GLUE SST-2, dereferencing Windows links. Preserve the model refs/main file and config.json, vocab.txt and pytorch_model.bin under its snapshot. Set HF_HUB_CACHE for a custom Hub directory. The script trains offline if best.pt is absent and runs python model/pipeline.py --transport phase from a new working directory. This test used a fresh output directory and a checkpoint trained inside the clean container.

{env["os"]}, driver {env["driver"]}, {env["nvcc"]}, GCC {env["gcc"]}, Python {env["python"]}. {", ".join(k+" "+v for k,v in env["packages"].items())}. FIDESlib {env["fides"]}, OpenFHE {env["openfhe"]}. See [versions](../results/raw/p29.jsonl) for apt versions, dataset and model revisions. The log records the installed Python package set. Apt and transitive dependencies may drift.

The test used a Git archive plus installer and launcher changes. The build and training stages ran partly in parallel. The patched executable built in a separate directory within the same clean container. CPU packing and masked attention tests passed. The phase replay checked a newly trained checkpoint ({replay[0]["checkpoint_sha256"]}) against its own PyTorch reference. Its digest differs from P19. Vendor compilation ran concurrently, so this replay is for correctness only.

{table("Run N Matches Max-abs-error Min-MHz Max-MHz Peak-C", [["p29_replay",len(replay),sum(x["same_class"] for x in replay),max(x["logit_error"] for x in replay),min(x["gpu_clock_mhz"] for x in replay),max(x["gpu_clock_mhz"] for x in replay),max(x["gpu_temp_c"] for x in replay)]])}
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
# Freeze the audit at the last technical section to avoid self-reference.
from collections import Counter
import csv
with Path("docs/claims.csv").open(encoding="utf8",newline="") as f:
    totals=Counter(row["status"] for row in csv.DictReader(f))
variants = [rows(n) for n in ("p10_base","p10_both","p13_fold","p19_upload")]
for other in variants[1:]:
    assert len(other)==len(variants[0])
    assert all(x["index"]==y["index"] and x["plaintext_logits"]==y["plaintext_logits"]
               and x["hybrid_logits"]!=y["hybrid_logits"] for x,y in zip(variants[0],other))
assert all(x["same_class"] and x["logit_error"]<.01 for group in variants for x in group)
text+=f"""
## P31 · Claims audit

[Sentence and table inventory](claims.csv) lists {totals['SUPPORTED']} SUPPORTED and {totals['UNVERIFIED']} UNVERIFIED entries. File and line locate each statement. The inventory includes prose fragments, directions and complete data rows for context, so the totals are entries rather than distinct research claims. Evidence means a supporting source, log or calculation was identified. UNVERIFIED also covers hypotheses, historical process details and instructions without supporting records. The audit covers README, the local return reports through this report's technical sections, and docs/paper/CAPTIONS.md. Commands in fenced blocks and the audit itself are excluded. Re-run python scripts/claims.py with the local sixth report and the FIDESlib checkout including its OpenFHE submodule to reproduce the full inventory.

The follow-up review covered all 216 entries marked `needs source review` in commit a679f79. It found support for 113 and left 103 unverified, including 20 recommendations or pending decisions. The `review` column gives the scope of each finding or the missing evidence. Historical incident notes document what was reported at the time. They do not establish the cause.

- **Memory drift.** Return 4 attributes part of the drift to two defects. The combined patch changed several things at once, so the measurements cannot isolate their effects.
- **Profiling.** The local kernel trace reproduced the P21 counts and durations for all 16 symbols. The recorded summary does not establish why the earlier Nsight export failed.

- **Corrected comparison.** Return 4 line 101 now distinguishes plaintext and hybrid logits. Against p10_base, the plaintext logits match on all {len(variants[0])} inputs for each of p10_both, p13_fold and p19_upload. None of the corresponding hybrid logit pairs is exactly equal across those comparisons. All class and error checks pass.
- Speedup mentions disclaim comparisons. Uses of “first” describe ordering. No first-of-kind or blanket 8 GB fit claim was found. The device-wide high of {max(x['device_high'] for x in data)} MiB is a sampled observation. Memory attribution and portability remain open.
- The clean reproduction matched the README, first five returns and paper captions after line-ending normalization. Original claims were left intact.

## P32 · Local release review

The source ZIP uses git -c core.autocrlf=false archive with the CipherLM/ prefix. The public candidate strips the absolute workspace prefix from diagnostic strings in results/raw/t1_10.jsonl, t1_10_stdout.txt, t1_6.jsonl, t1_9.jsonl and t1_9_stdout.txt. Only exported copies change. Retain t1_9.jsonl because eval/cost_model.py reads it. The path scan covers WSL mounts, user home paths and Windows workspace paths. It cannot establish absence of sensitive content.

The original P32 archive included viva notes, which have since been removed. Other review material includes docs/DELTA_OPTIONS.md, BLOCKERS.md, verification.md, claims.csv and the return reports with historical commit references. These are linked evidence or review records. AGENTS.md, status, prompts, handoff, task list, local environment notes and the unfinished sixth report are outside the archive. The audit retains excerpts of the sixth report.

The original archive predates the [MIT License](../LICENSE) for CipherLM. Vendor code, caches, model checkpoints and keys are outside the export. No publication command is part of the export.
"""
report.write_text(text,encoding="utf8")
