"""P16. Least squares on decoded client tensors from the fixed direct run."""
import hashlib
import json
from pathlib import Path
import numpy as np

root = Path("fhe/build/p4")
raw = Path("results/raw")
sample = [json.loads(s) for s in (raw/"p14_direct.jsonl").read_text().splitlines()]
digest = hashlib.sha256((root/"best.pt").read_bytes()).hexdigest()
assert len(sample)==100 and all(r["checkpoint_sha256"]==digest for r in sample)


def activations(i,h):
    def read(name):
        return np.fromfile(root/f"client/audit{i}_{h}_{name}.bin")
    def tile(name):
        return np.vstack([read(name+str(t)).reshape(256,32) for t in range(2)]).T
    return (read("up_x").reshape(32,128),8*tile("up"),
            tile("gelu"),8*read("down").reshape(256,32)[:128].T)


def study(h):
    data = [activations(i,h) for i in range(len(sample))]
    for name,x,y in zip(("up","down"),(0,2),(1,3)):
        X,Y = [np.vstack([row[j] for row in data]) for j in (x,y)]
        d = X.shape[1]
        # Public parameters are used for scoring and for the labeled known-bias control.
        W = np.fromfile(root/f"public/{h}/{name}_w.bin").reshape(d,-1)
        b = np.fromfile(root/f"public/{h}/{name}_b.bin")
        residual = float(abs(X@W+b-Y).max())
        assert residual<1e-3
        for known in ([False,True] if name=="up" else [False]):
            A = X if known else np.column_stack((X,np.ones(len(X))))
            B = Y-b if known else Y
            first = d//32
            # No smaller prefix can be full rank, except d/32 with known bias.
            for n in [first,first+1,first+2,32,80,100]:
                stop=n*32
                fit,_,rank,s=np.linalg.lstsq(A[:stop],B[:stop],rcond=None)
                delta=fit[:d]-W
                row=dict(layer=h,op=name,known_bias=known,n=n,rank=int(rank),columns=A.shape[1],
                         max_weight=float(abs(delta).max()),relative_frobenius=float(np.linalg.norm(delta)/np.linalg.norm(W)),
                         max_bias=None if known else float(abs(fit[-1]-b).max()),
                         min_singular=float(s[-1]),max_singular=float(s[0]),
                         max_forward=residual,checkpoint_sha256=digest,
                         heldout=float(abs(A[80*32:]@fit-B[80*32:]).max()) if n<=80 else None)
                print(h,name,known,n,rank,row["max_weight"],row["relative_frobenius"])
                yield row


if __name__=="__main__":
    records=[row for h in (0,1) for row in study(h)]
    with (raw/"p16.jsonl").open("x") as out:
        for row in records:
            print(json.dumps(row,allow_nan=False),file=out)
