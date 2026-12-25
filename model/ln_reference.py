import json
from pathlib import Path
def rows(f):return [json.loads(x) for x in Path('results/raw/'+f+'.jsonl').read_text().splitlines()]
import numpy as np
import sys

root = Path("fhe/build/r1")
spec = rows("t2_4")[0]["layernorm"]["per_module_specs"]
read = lambda p: np.fromfile(p, dtype=np.float64)
ranges = []
for layer, folder in enumerate((root, root.parent/"layer1")):
    for kind, a, b in [("attention.", "x", "y_got"), ("", "ln1", "down512")]:
        key = f"bert.encoder.layer.{layer}.{kind}output.LayerNorm"
        cfg = spec[key]
        lo, hi = [cfg[f"var_{end}_interval"] for end in ("min","max")]
        for case in rows("r1"):
            d = folder/f"{case['index']}_0"
            x = sum(read(d/f"{v}.bin").reshape(32,128) for v in (a,b))
            var = x.var(1)
            ranges.append(dict(module=key, index=case["index"], low=lo, high=hi,
                               outside=int(((var<lo)|(var>hi)).sum()), tokens=len(var)))
            if layer or kind or case["index"] != 203:
                continue
            g,beta,eps = [read(root/f"down_{n}.bin") for n in ("gamma","beta","eps")]
            z = 2*(var+eps-lo)/(hi-lo)-1
            assert np.abs(z).max() <= 1
            c = cfg["inv_sqrt_coef"]
            t = [np.ones_like(z), z]
            for n in range(2,len(c)):
                t.append(2*t[n//2]*t[(n+1)//2]-t[n%2])
            inv = np.polynomial.chebyshev.chebval(z,c)
            np.testing.assert_allclose(inv, np.array(c)@t, atol=1e-12)
            y = (x-x.mean(1,keepdims=True))*g
            ref = y*inv[:,None]+beta
            exact = y/np.sqrt(var[:,None]+eps)+beta
            np.testing.assert_allclose(exact,read(d/"ln2512.bin").reshape(x.shape),atol=1e-9)
            if "--verify" in sys.argv:
                got = read(root/"probe.out").reshape(4,128,32).transpose(0,2,1)
                rec = json.loads((root/"probe.json").read_text())
                import re
                telemetry = re.findall(r"(\d+) MHz, ([\d.]+)", Path("fhe/build/probe.txt").read_text(encoding="utf-8"))
                clock,temp = telemetry[-1]
                rec.update(gpu_clock_mhz=int(clock),gpu_temp_c=float(temp),ring_dim=32768,depth=7,dnum=3,
                           security="HEStd_128_classic",index=case["index"],module=key,he_error=float(abs(got-ref).max()),
                           approximation_error=float(abs(ref-exact).max()),total_error=float(abs(got-exact).max()))
                print(rec)
                assert rec["he_error"] < 1e-3
                with Path("results/raw/p5_ln.jsonl").open("a") as log: log.write(json.dumps(rec)+"\n")
            else:
                np.concatenate([np.tile(x.T.flatten(),4),np.tile(g.repeat(32),4),
                                np.tile(beta.repeat(32),4),c,[2/(hi-lo)/128,2*(eps.item()-lo)/(hi-lo)-1]]).tofile(root/"probe.in")
print(len(ranges),sum(x["outside"] for x in ranges))
if "--verify" not in sys.argv:
    Path("results/raw/p5_ranges.jsonl").write_text("".join(json.dumps(x)+"\n" for x in ranges))
