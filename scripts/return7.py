"""Generate P28b evidence from paired raw rows. Run from repository root."""
from pathlib import Path
from statistics import median
from return6 import rows, table, check, scalar, hoist, reference, r1, r2, b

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

{table("Mode Round Rotations Baby-rotations Explicit-precomputations",[[mode,rd,total,b-1,n] for mode,n in (("scalar",0),("hoist",1)) for rd,total in (("R1",r1),("R2",r2))])}

Counts include packing, folding and expansion. Each shift counts once, including batched shifts. Explicit precomputations count calls to EvalFastRotationPrecompute. Internal work in EvalRotate is unmeasured. See fhe/r1.cpp make_baby, evaluate, evaluate_r2, run_proj, fold_scores and the transport loop. FIDESlib api/CryptoContext.cpp implements the precompute and vector EvalFastRotation overload.

### Interruption

Original exit status, stdout tail and native crash status are unknown. The retained WSL journal shows shutdown near the end of the session. No OOM or segfault match was found. See [diagnostics](BLOCKERS.md#p28b). No causal attribution.

Regenerate with python scripts/return7.py using results/raw/p28_scalar.jsonl, p28_hoist.jsonl and p19_upload.jsonl.
"""
report.write_text(text,encoding="utf8")
print(text)
