"""Rebuild the follow-up report from raw logs without a GPU or checkpoint."""
from pathlib import Path
from statistics import mean, median
from collections import defaultdict
from scaling import rows, timers, scenarios


def table(head, data):
    def fmt(x):
        return f"{x:.6g}" if isinstance(x,float) else str(x)
    return "\n".join("| "+" | ".join(map(fmt,row))+" |" for row in
                     [head.split(),["---"]*len(head.split()),*data])


def total(r,key):
    return sum(v[key] for v in r["rounds"])


def score(r):
    a,b=r["plaintext_logits"],r["hybrid_logits"]
    return max(abs(x-y) for x,y in zip(a,b,strict=True)),a.index(max(a))==b.index(max(b))


fixed=rows("p4_2")
aud=rows("p9")
trace=aud[-1]
profile=rows("p11_profile")
cpu=rows("p11_cpu")
modes="base compact minimum packed both".split()
runs={m:rows("p10_"+m) for m in modes}
run_table=[]
wire=[]
for m,data in [*runs.items(),("profile",profile)]:
    assert len(data)==len(fixed)==100
    assert all(all(x[k]==y[k] for k in ("index","label","checkpoint_sha256","plaintext_logits"))
               for x,y in zip(data,fixed))
    assert all(len(r["rounds"])==8 and r["setup_bytes"]==profile[0]["setup_bytes"] for r in data)
    errors,same=zip(*map(score,data))
    assert sum(same)>=99 and max(errors)<.01
    up,down=(total(data[0],k) for k in ("upload","download"))
    run_table.append([m,up,down,up+down,sum(same),max(errors),median(x["encoder_wall_ms"] for x in data)])
    for group in zip(*(r["rounds"] for r in data),strict=True):
        keys="layer round up_ct up_limbs upload down_ct down_limbs download".split()
        values,={tuple(v[k] for k in keys) for v in group}
        if m!="base" and values[0]==1:
            assert tuple(wire[-4+values[1]-1][1:])==values[1:] if m!="profile" else wire[values[1]-1][1:]==values[1:]
        if m=="base":
            wire.append(values)
        elif m!="profile" and values[0]==0:
            wire.append((m,*values[1:]))
base=run_table[0]
both=run_table[4]
groups=list(zip(*(r["rounds"] for r in profile),strict=True))
keys=timers+["gpu_ms","server_write_ms"]
times=[[mean(x[k] for x in group) for k in keys] for group in groups]
totals=list(map(sum,zip(*times)))
rates=defaultdict(list)
for m,data in runs.items():
    for r in data:
        for x in r["rounds"]:
            for op,direction in [("encrypt","up"),("decrypt","down")]:
                rates[op,x[direction+"_ct"],x[direction+"_limbs"]].append(x[op+"_ms"])
rate_table=[[op,n,l,len(v),mean(v),mean(v)/n] for (op,n,l),v in sorted(rates.items())]
setup=profile[0]
parts=[(k[6:],v) for k,v in setup.items() if k.startswith("setup_") and k!="setup_bytes"]
assert sum(n for _,n in parts)==setup["setup_bytes"]
a=rows("p7_3")[-1]
export=table("Pattern Matches Files",[[k,sum(paths.values()),", ".join(f"{f} ({n})" for f,n in paths.items()) or "none"]
                                     for k,paths in a["matches"].items()])
qk=rows("qk4060")
control=next(r for r in qk if r["weight_divisor"]==1)
scaled=next(r for r in reversed(qk) if r["weight_divisor"]==8 and r["ok"])
p12=rows("p12")[0]
grid=list(scenarios())
assert all(x[3]>x[2] for x in grid)
anchor=grid[0]
rss=aud[2]["server_peak_mib"]
share=sum(r[4]+r[7] for r in wire[:8] if r[1]<=2)/base[3]
cpu_ms=median(r["median_ms"] for r in cpu)
assert len(cpu)==100 and all(x["index"]==y["index"] and x["checkpoint_sha256"]==y["checkpoint_sha256"]
                            for x,y in zip(cpu,fixed))
task=table("Task Status Commit Evidence",[[x["task"],x["status"],x["hash"],x["evidence"]] for x in rows("p12_tasks")])
text=f"""# CipherLM verification and transport study

## 1. Summary

Both independently checked dev runs matched all {aud[1]['examples']} plaintext predictions. Each path scored {aud[1]['correct'][0]}/{aud[1]['examples']}.
All transport variants passed G1 on the same {len(fixed)} inputs. Setup is separate from the per-request totals.
Packing and one-limb downloads cut traffic from {base[3]:,} to {both[3]:,} bytes ({1-both[3]/base[3]:.2%} less).
The single-thread local median was {cpu_ms} ms. No modeled case favored offloading.
The isolated vendor INTT case failed on the unused ring after P11. Experiments stopped there.

## 2. Task status

Evidence names denote results/raw/*.jsonl unless otherwise indicated. The P12 failure is the expected subject of the reproduction.

{task}

## 3. Measured results

### Independent verification

{table("Log N Torch-correct Hybrid-correct Accuracy-each Matches Max-logit-error",[[r["source"],r["examples"],*r["correct"],r["accuracy"][0],r["matches"],r["max_error"]] for r in aud[:-1]])}

The checkpoint SHA-256 is `{aud[0]['checkpoint_sha256']}`. The saved best.pt hash matched all three logs. The P10 and P11 records use the same digest and ordered fixed inputs. The model loaded once per run supplies both the plaintext reference and exported weights. This verifies the paired runs. Identical accuracy alone cannot establish identity with an earlier T2.1 training artifact. The original [return report](RESULTS_RETURN.md) now includes the single-session follow-up.

Run `python scripts/audit9.py` with the local checkpoint to recompute from label and logit arrays. It checks the stored error and match flags after recomputation. The trace summary is stored separately in the last p9 row.

### Server boundary

Source inspection with `rg -n 'fork|KeyGen|secretKey|Deserialize|Decrypt|LoadContext' fhe/r1.cpp` places the integrated fork before client construction. Only the parent constructs Client, generates keys and decrypts. Wire::read_ct imports typed ciphertexts. The child calls server with a directory, socket, count and transport mode. It imports context, public key and evaluation keys. FIDESlib api/CryptoContext.cpp LoadContext accepts a PublicKey. Standalone benchmark paths in the same binary have their own local keys.

For input {trace['index']}, strace -ff tracked open/openat and process creation through the server subtree. Client PID {trace['client']}, server PID {trace['server']}, {trace['threads']} traced server tasks, {trace['weight_files']} public weight paths, {trace['cipher_reads']} ciphertext reads. Setup reads were {", ".join(trace['setup'])}. No secret-key, checkpoint or client-private file open was observed. The audit checks filenames, types in source and fork order. The shared OS account provides no host isolation. Trace files remain local. Reproduce with the CPU reference for index 203, then WSL `strace -ff -e trace=open,openat,clone,clone3,fork,vfork -o fhe/build/p4/audit9 ./fhe/build/r1_bench --pipeline-single 1` and the audit script with --trace in a fresh output workspace.

### Where the bytes go

Each row lists per-inference serialized bytes. Limbs are RNS towers per polynomial in a two-polynomial ciphertext. The exact file length includes headers. The first eight rows show both layers of the baseline. Named rows give each variant per layer, identical in both layers. Each direction was checked for constant sizes across the fixed inputs.

{table("Layer-or-mode Round Up-CT Up-limbs Up-B Down-CT Down-limbs Down-B",wire)}

With sequence length 32, offsets -31 through +31 give 63 signed diagonals. Baseline R1 sends both heads separately. Each three-limb score object contains {2*setup['ring_dim']*3*8:,} coefficient bytes plus {wire[0][7]//wire[0][5]-2*setup['ring_dim']*3*8:,} bytes overhead. The client reads the first block's row lanes. R2 already shares both heads in its uploaded probabilities. V stays on the server. The FFN uses two tiles. This is why a design estimate based on one message per tensor understates attention traffic.

### One-time client setup

{table("Object Serialized-B",parts+[["Total",setup["setup_bytes"]]])}

These public materials are sent once per native session. The repeated metadata field is excluded from every inference total. Public model weights are prepositioned. Control notifications, file paths, transport framing and link overhead are excluded.

### Transport comparison on the RTX 4060 Laptop

{table("Mode Up-B Down-B Total-B Matches Max-logit-error Median-encoder-ms",run_table)}

Run `python model/pipeline.py --transport MODE` in a fresh results workspace with p4_2.jsonl and the same checkpoint. The profile repeats base with extra timing. Compact requests two limbs. Minimum requests one. Packed rotates head one's scores by 32 slots and adds them to head zero using zero-padded lanes. Both combines packing and minimum. No parameter or tolerance change. Encoder wall includes local IPC and excludes setup, embeddings and final head.

OpenFHE `include/openfhe/pke/cryptocontext.h`, `CryptoContextImpl::Compress` reduces the modulus after reducing scale degree. It implements both the low-level download and the verified compressed option. See `fhe/r1.cpp` for_download and `third_party/FIDESlib/api/Serialize.cpp` Serial::SerializeToFile for materialization of the native object. Binary and JSON are listed in api/Serialize.hpp. Seeded ciphertext serialization is **UNVERIFIED**. No independent seeded result is claimed.

### Client cost

Mean milliseconds on the original layout, including the file I/O inside the library serialization calls. Encryption includes encoding and decryption includes decoding. Server write includes transfer to host. Setup, queue waits, embeddings and head are outside this table.

{table("Layer.round Encrypt Decrypt Serialize Deserialize Plain GPU Server-write",[[f"{i//4}.{i%4+1}",*v] for i,v in enumerate(times)]+[["Total",*totals]])}

Embedding and head means were {mean(r['embedding_ms'] for r in profile):.6f} and {mean(r['classifier_ms'] for r in profile):.6f} ms. Client crypto timings below pool P10 round observations by operation, ciphertext count and limbs. These are observational groups. Workload, temperature and object shape can vary with count.

{table("Operation CT-count Limbs Observations Mean-ms ms-per-CT",rate_table)}

PyTorch CPU FP32, batch one, one intra-op and one inter-op thread. Median of {len(cpu)} input medians after {cpu[0]['warmups']} warmups and {cpu[0]['runs']} repetitions was {cpu_ms} ms. Maximum absolute logit difference from the paired CPU float64 reference was {max(r['logit_error'] for r in cpu)}. Inputs were already tokenized. Source p11_cpu.jsonl.

### P7.3 archive scan output

The original git archive at {a['commit']} contained {a['files']} files. Counts below come from p7_3.jsonl. This historical scan does not certify later commits.

{export}

## 4. Cost model

MEASURED inputs are the P11 timing tables above. Every time and ratio below is **MODELED**, in ms except the ratio. Dimensions are scenarios. H is hidden width, L is sequence length. The last column is hybrid divided by local latency.

{table("H L Local Client Server Network Hybrid Ratio",grid)}

scripts/scaling.py uses h=H/128 and t=L/32. It scales regular ciphertext work by ht and score downloads and probability uploads by h times t squared. R1 and R2 GPU work scale by max(h squared times t, h times t squared). FFN work scales by h squared times t. Server write follows output count. Client edges scale by ht. Local cost scales with 12 L H^2 + 2 L^2 H relative to the reference tile. Network assumes 1 Gbit/s, eight sequential 20 ms RTTs and no overlap. This uses baseline traffic, omits setup and server input deserialization, and assumes no extra repacking, memory limits or scheduling penalties. Larger shapes are hypothetical. Their feasibility is unverified.

At the measured shape the nominal offload threshold is a local forward slower than {anchor[6]:.3f} ms if all remote and client costs stay fixed. The measured local median was {cpu_ms} ms. Across this grid the smallest modeled hybrid/local ratio is {min(x[-1] for x in grid):.3f}. No link rate alone suffices because client work already exceeds local time. If weakening the CPU slows both client and local work proportionally, no positive slowdown factor makes offloading win in this model.

## 5. Observations

### Logged facts

- Attention accounts for {share:.4%} of the original traffic (p10_base).
- The combined upload remains {both[1]:,} bytes (p10_both). Rotation keys alone cost {setup['setup_rot']:,} bytes per session (p11_profile).
- Server high-water RSS rose from {rss[0]} to {rss[1]} MiB in the uninterrupted run (p9).

### Hypotheses

- Hypothesis. Reducing probability uploads would now help more than further score compression.
- Hypothesis. The RSS drift may reflect a leak or allocator retention. Peak RSS cannot distinguish them.
- Hypothesis. The earlier crash may involve a race. Small errors in completed runs do not rule out an intermittent race.

## 6. Deviations and assumptions

The original attention discrepancy involved scale and units. Dividing both Q and K projections, including biases, by {scaled['weight_divisor']} puts the dot product in units of 1/{scaled['weight_divisor']**2} of raw QK. The client restores this factor before applying the separate attention normalization by sqrt(head dimension). Direct comparison in different units would be invalid. The unscaled control nevertheless showed a score error of {control['max_abs_err_s']} while separately recovered Q and K agreed to {max(control['max_abs_err_q'],control['max_abs_err_k'])}. The scaled run's score error was {scaled['max_abs_err_s']} (qk4060). The logs support the scaling remedy but do not establish that a missing conversion alone caused the original failure.

All new inference variants use the existing HEStd_128_classic context and the same fixed sample. The NumPy packing check covers all signed offsets. G1 uses the original 0.01 logit and 99% agreement thresholds. The new variants were not validated over the full split. No new dependency, secret material, custom crypto, or rental was added.

## 7. Blockers and failures

The earlier native abort reported `*** stack smashing detected ***: terminated` and `R1 failure: IPC peer closed`. One server OpenMP worker and a synchronization after serialization avoided the abort for the full run. The original binary passed a short replay. Cause unresolved.

The minimal vendor reproduction is `mkdir -p /tmp/opencode && ./fhe/build/p43_ntt_test --gtest_filter={p12['test']}` using the build in [verification](verification.md). It exited {p12['exit_code']} at `{p12['failure']}` on `ASSERT_EQ(res_cpu, res_gpu)` (p12). The case uses ring 2^16, L 29, dnum four. Inference used 2^14. The cause remains unexplained. Experiments stopped immediately. See [blockers](BLOCKERS.md).

## 8. Open decisions

- Select contribution framing, license and venue. See [options](DELTA_OPTIONS.md).
- Decide whether to promote packed one-limb transport after full-dev validation. The baseline remains available.
- Rental remains excluded. Review exported local paths before publication.

## 9. UNVERIFIED

Seeded transport availability, equivalence to an independent historical T2.1 checkpoint, crash and NTT causes, a memory leak, fresh-host isolation, network performance and generalization to larger models.

## 10. Suggested next steps

1. Resolve or isolate the vendor equality failure before more experiments.
2. Profile live allocations and concurrency over sustained inference.
3. Validate the combined transport on the full split.
4. Reduce the R2 probability upload and measure the resulting client work.
5. Repeat the archive review on the intended public commit.
"""
path=Path("docs/RESULTS_RETURN_2.md")
path.write_bytes(text.encode("utf8"))
