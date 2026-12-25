"""CPU checks for the same slot simulators used to prepare GPU cases."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"model"))
from t3_2_reference import BLK,SLOTS,bsgs_proj,unpack_proj,sim_qk,pack_x
from r2_reference import packed_round
from r3_reference import simulate as up
from r4_reference import simulate as down


def array(*shape):
    return np.sin(np.arange(np.prod(shape)).reshape(shape)*0.013)*0.1


def check(got,expected):
    np.testing.assert_allclose(got,expected,atol=1e-9,rtol=0)


def main():
    x = array(32,128)
    check(pack_x(x).reshape(-1,BLK)[:128,:32],x.T)
    w,b = array(128,128),array(128)
    q,k,v = x@w+b,x@w.T-b,x@(-w)+b
    probs = []
    for h in range(2):
        sl = slice(64*h,64*(h+1))
        proj = []
        for weight,bias,ref in ((w,b,q),(w.T,-b,k),(-w,b,v)):
            slots = np.zeros(SLOTS)
            slots.reshape(-1,BLK)[:64,:32] = bias[sl,None]
            z = bsgs_proj(x,weight[:,sl]/8)+slots/8
            check(unpack_proj(z)*8,ref[:,sl])
            proj.append(z)
        s = q[:,sl]@k[:,sl].T
        check(sim_qk(*proj[:2])*64,s)
        a = np.exp(s/8)
        a[:,23:] = 0
        probs.append(a/a.sum(1,keepdims=True))
    p = np.stack(probs)
    heads = v.reshape(32,2,64).transpose(1,0,2)
    context = (p@heads).transpose(1,0,2).reshape(32,128)
    c,out = packed_round(p,heads,w,b)
    check(c,context)
    check(out,context@w+b)
    u,d = array(128,512),array(512,128)
    z = x@u+array(512)
    for width in (256,512):
        check(up(x,u,array(512),width),z)
        check(down(z,d,b,width),z@d+b)
    print("PASS packing, both heads, masked R2 and both FFN widths")


if __name__=="__main__":
    main()
