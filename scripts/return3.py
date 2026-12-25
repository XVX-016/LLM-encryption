"""Regenerate the third handoff from tracked evidence, without model assets."""
from statistics import mean,median
from pathlib import Path
from scaling import rows


def table(header,data):
    def fmt(v):
        return f"{v:.8g}" if isinstance(v,float) else str(v)
    cols=header.split()
    result=[cols,["---"]*len(cols),*data]
    assert all(len(row)==len(cols) for row in result)
    return "\n".join("| "+" | ".join(map(fmt,row))+" |" for row in result)


def total(x,key):
    return sum(v[key] for v in x["rounds"])


def client(x):
    plain=sum(x["client_plain_ms"]) if "client_plain_ms" in x else total(x,"client_plain_ms")
    return plain+total(x,"encrypt_and_write_ms")+total(x,"read_and_decrypt_ms")+x["embedding_ms"]+x["classifier_ms"]


def truth(x,key):
    v=x[key]
    return v.index(max(v))


fixed=rows("p4_2")
dev=rows("p4_3")
modes=["p10_base","p10_compact","p10_minimum","p10_packed","p10_both","p11_profile",
       "p13_fold","p14_direct","p4_3_single_1797900809211028800","p15_foldfull"]
summary=[]
data={}
for name in modes:
    a=rows(name)
    ref=dev if name in modes[-2:] else fixed
    assert len(a)==len(ref) and len(a) in (100,872)
    assert len({r["index"] for r in a})==len(a)
    for x,y in zip(a,ref):
        assert all(x[k]==y[k] for k in ("index","label","plaintext_logits","checkpoint_sha256"))
        assert x["security"]=="HEStd_128_classic" and len(x["rounds"])==8
        err=max(abs(s-t) for s,t in zip(x["plaintext_logits"],x["hybrid_logits"]))
        assert err==x["logit_error"]<.01 and max(x["hidden_errors"])<.001
        assert x["same_class"]==(truth(x,"plaintext_logits")==truth(x,"hybrid_logits"))
    assert sum(x["same_class"] for x in a)/len(a)>=.99
    if name in modes[-2:]:
        assert len({(x["client_pid"],x["server_pid"]) for x in a})==1
    up,down=next(iter({(total(x,"upload"),total(x,"download")) for x in a}))
    assert all(total(x,"upload")==up and total(x,"download")==down for x in a)
    label="original-full" if name==modes[-2] else name
    summary.append([label,len(a),len(a[0]["rounds"]),up,down,up+down,mean(map(client,a)),
                    mean(total(x,"gpu_ms") for x in a),max(v["gpu_peak_mib"] for x in a for v in x["rounds"]),
                    median(x["encoder_wall_ms"] for x in a),sum(x["same_class"] for x in a),max(x["logit_error"] for x in a)])
    data[name]=a

fold,direct,full=[data[m] for m in ("p13_fold","p14_direct","p15_foldfull")]
before,packed,after=summary[0],summary[4],summary[-1]
folded=summary[6]
first=full[0]
length=first["max_len"]
diags=2*length-1
slots=first["ring_dim"]//2
n=length*length*2
old_count=data["p10_base"][0]["rounds"][0]["down_ct"]
assert old_count==diags*2
assert all(r["setup_bytes"]==first["setup_bytes"] for a in data.values() for r in a)
score_max=max(max(x["score_errors"]) for x in fold)
assert score_max<.001 and max(max(x["score_errors"]) for x in direct)<.001
meas=[]
latencies=[]
for name in ("p13_fold","p14_direct","p15_foldfull"):
    a=data[name]
    sub=[]
    for i,g in enumerate(zip(*(x["rounds"] for x in a))):
        r=g[0]
        tag=f"{i//4}.{i%4+1}"
        keys="up_ct up_limbs upload down_ct down_limbs download".split()
        vals,={tuple(x[k] for k in keys) for x in g}
        if name!="p14_direct":
            meas.append([name,tag,*vals,mean(v["gpu_ms"] for v in g),mean(v["server_write_ms"] for v in g)])
        else:
            assert list(vals)==[fold[0]["rounds"][i][k] for k in keys]
        times=[mean(x[k] for x in g) for k in ("serialize_ms","deserialize_ms","encrypt_ms","decrypt_ms","client_plain_ms")]
        sub.append(times)
        latencies.append([name,tag,*times])
    latencies.append([name,"Sum",*map(sum,zip(*sub))])

overhead=set()
for name in modes[:8]:
    for v in data[name][0]["rounds"]:
        for k,d in [("up","upload"),("down","download")]:
            ct=v[k+"_ct"]
            assert v[d]%ct==0
            size=v[d]//ct
            payload=2*first["ring_dim"]*8*v[k+"_limbs"]
            overhead.add((k,v[k+"_limbs"],payload,size-payload,size))

fit=rows("p16")
assert all(x["checkpoint_sha256"]==first["checkpoint_sha256"] for x in fit)
frows=[[x["layer"],x["op"],"given" if x["known_bias"] else "fit",x["n"],
        f"{x['rank']}/{x['columns']}",x["max_weight"],x["relative_frobenius"],
        x["max_bias"] if x["max_bias"] is not None else "-",x["heldout"] if x["heldout"] is not None else "-"]
       for x in fit if x["n"] in (4,5,16,17,80,100)]
for x in fit:
    if x["op"]=="up" and not x["known_bias"]:
        assert x["rank"]==128
    elif x["n"]>=(4 if x["known_bias"] else 17):
        assert x["rank"]==x["columns"]
correct=[sum(truth(x,k)==x["label"] for x in full) for k in ("plaintext_logits","hybrid_logits")]
assert correct[0]==correct[1] and after[-2]==len(full)
wall=mean(x["encoder_wall_ms"] for x in full)
local=mean(x["encoder_wall_ms"]+x["embedding_ms"]+x["classifier_ms"] for x in full)
base_rot=rows("r1")[0]["rotations"]
added=diags+diags-1
plan=rows("p17_tasks")
text=f"""# CipherLM return 3 | Folding attention scores

## 1. Summary

The RTX 4060 Laptop completed all {len(full)} SST-2 dev examples in one client/server session. G1 and G2 passed.
Both paths scored {correct[0]}/{len(full)} ({correct[0]/len(full):.6%}) with {after[-2]} matching predictions and maximum logit error {after[-1]}.
One score ciphertext per layer cut inference traffic from {before[5]:,} to {after[5]:,} B ({1-after[5]/before[5]:.2%} less). Fixed-sample median latency exceeded P10 both.
The wrapper and direct OpenFHE binary produced identical sizes. Direct calls were slower in these runs.
The client could identify the down projection with bias. Up weights were identifiable only in the known-bias control.
G3 costs are measured below. G4 link delays are modeled separately. G5 tables regenerate via make reproduce.

## 2. Task status

Evidence names refer to results/raw/*.jsonl. P17 identifies this report to avoid a self-referential commit hash.

{table("Task Status Commit Evidence",[[x["task"],"DONE",x["commit"],x["source"]] for x in plan])}

## 3. Measured results

### Before and after | MEASURED

Times in milliseconds per example. Client is mean local client work including encode, crypto, file reads and writes, plaintext operations, embedding and classifier. GPU is mean synchronized server evaluation. Peak is sampled device-wide MiB. Encoder is median local wall including IPC, excluding setup, embeddings and classifier. Do not add these overlapping scopes. Matches compare the two argmax predictions.

{table("Run N Rounds Up-B Down-B Total-B Client-ms GPU-ms Peak-MiB Encoder-ms Matches Max-logit-error",summary)}

The fixed sample is in p4_2 order. Original-full denotes {modes[-2]}. The fine-tuned checkpoint SHA-256 is `{first['checkpoint_sha256']}`. Setup of {first['setup_bytes']:,} B is counted once per session and excluded above. The chosen variant minimizes bytes subject to G1, then uses the faster measured wrapper at equal size. P15 mean encoder time was {wall:.6f} ms and mean including the client edges was {local:.6f} ms. Tokenization, reference checks and setup are excluded.

### P13 layout and score validation

The integrated baseline packs {slots} real slots as 128 blocks of 64. Each head uses 64 feature blocks. Lanes 0 through 31 hold token rows and the upper lanes are padding. For offset s from -31 through +31, rotate K to pair row r with r+s, multiply by Q and sum over feature blocks using six doubling rotations. Block zero holds the complete dot products. Other blocks may contain partial sums. Only {length} minus abs(s) lanes of block zero are valid. Signed offsets avoid interpreting wrapped pairs as valid rows.

Two heads times {diags} offsets yield {old_count} objects per layer. Useful occupancy ranges from one slot on an extreme offset to {length} on the main diagonal. Across the objects it is {n}/({old_count} x {slots}) = {n/(old_count*slots):.6%}. All {n} scores fit in ceil({n}/{slots}) = {(n+slots-1)//slots} ciphertext, at {n/slots:.2%} useful occupancy. We keep diagonal padding rather than compact every value contiguously.

Rotate head one's score by 32 and add head zero. A plaintext mask keeps the first and final 32 slots of each pair. A binary tree aligns pairs by 64 times strides 1, 2, 4, 8, 16 and 32. For head h, row r and column j read slot (r - 32h - 64(j-r+31)) mod {slots}. Multiply by 64 to undo the Q and K projection divisors before attention normalization. The probability upload is unchanged.

Operation counts derived from the loop bounds are {diags} head rotations plus {diags-1} tree rotations and the same number of adds. This adds {added} rotations to the baseline R1 count of {base_rot}, giving {base_rot+added}, or {diags-1} extra versus P10 both. The {diags} parallel mask products add one multiplication level to R1 depth two, reaching three. Rotations and additions add no levels. R2 still uses retained V on its original branch. R3 and R4 each use one level. One-limb compression applies only to returned objects. No new rotation keys were required.

All raw score lanes in both layers were checked against PyTorch on the fixed sample. Maximum absolute errors were {score_max} for fold and {max(max(x['score_errors']) for x in direct)} for direct. Full-split maximum layer-output error was {max(max(x['hidden_errors']) for x in full)}. The full run checked hidden states and logits without the fixed-sample score export.

### Directional payloads and server time | MEASURED

Layer.round uses zero-based layers. Write includes CPU materialization, compression and binary file output. The direct client used the same folded payloads.

{table("Run L.R Up-CT Limbs-up Up-B Down-CT Limbs-down Down-B GPU-ms Write-ms",meas)}

### P14 binary transport | MEASURED

FIDESlib api/Serialize.cpp SerializeToFile and DeserializeFromFile use OpenFHE lbcrypto::Serial and SerType::BINARY, with cereal registration. The direct client called those OpenFHE functions on the native ciphertext while the server used FIDESlib. This checks interoperability both ways. Files include object and context metadata. Overhead is observed bytes per object less two polynomials times ring dimension times limb count times eight bytes. It varies by serialized state. These are observed sizes in the sampled layouts, excluding file system allocation and socket notifications.

{table("Direction Limbs Payload-B Overhead-B Object-B",sorted(overhead))}

Mean ms per example. Serialization and deserialization include file I/O in library calls. Encryption includes encoding and decryption includes decoding. Plain covers round-local work. Sums exclude client edges.

{table("Run L.R Serialize Deserialize Encrypt Decrypt Plain",latencies)}

### P16 public FFN maps | MEASURED

Each prefix uses all 32 client rows per example, including padding, in fixed P14 order. scripts/ffn_fit.py reads the client inputs and decoded outputs before nonlinearities or residuals, restores the wire scale, and uses NumPy float64 least squares. The held-out column is maximum absolute prediction error on the final 20 examples withheld from fits of at most 80. Relative error is the Frobenius norm of the weight difference divided by that of the public weight. The given-bias control subtracts the public bias. Other fits use an intercept. Public forward consistency error was at most {max(x['max_forward'] for x in fit)}.

{table("Layer Map Bias N Rank/cols Max-W Rel-W Max-b Held-out",frows)}

Down with unknown bias needs 513 independent rows. Sixteen examples give only 512 rows. The first 17 examples achieved full rank in each layer. Up with given bias needs 128 rows and reached full rank at four examples. Up with fitted bias stayed at rank 128 of 129 even at 100. The normalized inputs satisfy an affine relation because the centered components sum to zero before the learned scale and shift. Moving weights along that relation while compensating the bias preserves predictions. A small held-out error is therefore compatible with nonunique weights. These results concern public model maps and plaintext client observations only.

### Published comparisons | REPORTED

Selected figures from p6_2 and [the literature ledger](related_work.md). Each row has a different or incompletely specified workload or platform. No relative speedup is inferred.

{table("Source Hardware Workload Reported-latency Flag",[[f"[{x['name']}]({x['url']})",x["hardware"],x["workload"],x["latency"],"NOT COMPARABLE: different hardware/workload"] for x in rows("p6_2")])}

## 4. Cost model

MEASURED volume and round counts feed MODELED network-only delay. Each column adds one 20 ms RTT per round to eight times total bytes divided by link rate. Setup, compute, congestion and overlap are excluded.

{table("Variant Bytes-MEASURED Rounds-MEASURED 100Mb/s-ms-MODELED 1Gb/s-ms-MODELED",[[x[0],x[5],x[2],*[20*x[2]+8*x[5]/(1000*rate) for rate in (100,1000)]] for x in (before,packed,folded,after)])}

## 5. Observations

### Facts

- The fold saves {packed[5]-after[5]:,} B versus p10_both, but median local encoder time rose from {packed[9]:.3f} to {folded[9]:.3f} ms (p13_fold).
- Uploads account for {after[3]/after[5]:.4%} of P15 traffic. R2 alone uploads {total(first,'upload')-sum(x['upload'] for x in first['rounds'] if x['round']!=2):,} B (p15_foldfull).
- Server high-water RSS rose from {first['rounds'][-1]['server_rss_peak_mib']} to {full[-1]['rounds'][-1]['server_rss_peak_mib']} MiB (p15_foldfull).

### Interpretations

- Hypothesis. The extra rotations and masks offset some local serialization savings.
- Hypothesis. Allocation retention or a leak may contribute to rising RSS. Device-wide usage includes other workloads.
- Hypothesis. File caching and scheduling may explain some timing differences between binary paths.

## 6. Deviations and assumptions

Separate runs were not randomized or concurrent. P13 and P14 include local client activation capture in encoder wall time. P15 disables capture. The full run uses a single process pair and the earlier stability precautions. Model, length, checkpoint, thresholds and HEStd_128_classic context are unchanged. Client tensors stay under ignored build storage. P16 raw summaries regenerate tables without releasing tensors. No new dependency, custom encryption or rental.

## 7. Blockers and failures

No new correctness failure in P13-P17. The separate unused-ring vendor case still has `NTTtests.cu:1702: Failure` at `ASSERT_EQ(res_cpu, res_gpu)`. The historical `*** stack smashing detected ***: terminated` and `R1 failure: IPC peer closed` remain unexplained. One OpenMP server worker and a synchronization after serialization avoided the abort. See [blockers](BLOCKERS.md).

## 8. Open decisions

- Choose whether to prioritize measured local latency or traffic when selecting a default.
- Select the contribution framing, venue and license. Rental remains excluded.

## 9. UNVERIFIED

Real link performance, generalization beyond these samples, the causes of memory drift and the earlier failures, and performance on other hardware.

## 10. Suggested next steps

1. Measure probability upload costs under a real link.
2. Repeat the timing comparison with interleaved runs.
3. Investigate memory drift and the outstanding vendor mismatch independently.
"""
Path("docs/RESULTS_RETURN_3.md").write_bytes(text.encode("utf8"))
