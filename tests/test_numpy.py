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


def check_approximations():
    # Exercise the native calculator without downloading a checkpoint.
    import t2_3_depth as newton
    import t2_4_fixed as fixed

    assert newton.per_layer_depth(2) == (44, 88)
    assert fixed.per_layer_depth() == 28 and fixed.total_depth() == 56
    assert fixed.invsqrt_bsgs_depth() == 6
    ranges = {"gelu_layer0": [-13., 2.], "attention_logits_layer0": [-16., 16.],
              "layernorm_var_encoder": [1., 4.]}
    radius = newton.gelu_interval_A(ranges)
    assert radius == 18.
    specs = fixed.layernorm_specs(ranges)
    spec = specs["encoder"]
    assert (spec["var_min_interval"], spec["var_max_interval"]) == (0.75, 6.)
    assert newton.layernorm_specs(ranges)["encoder"]["init_guess"] == 1.57 / np.sqrt(6.)
    nodes = np.cos(np.pi * (np.arange(24) + 0.5) / 24)
    values = 1.0 / np.sqrt(3.375 + 2.625 * nodes)
    reference = np.polynomial.chebyshev.chebfit(nodes, values, 23)
    np.testing.assert_array_equal(spec["inv_sqrt_coef"], reference)

    outside = {"gelu_layer0": [-15., 2.], "attention_logits_layer0": [-16., 17.],
               "layernorm_var_encoder": [0.5, 6.]}
    checks = fixed.margin_check(ranges, outside, radius, specs)
    for name in ("attention_span_ok", "gelu_margin_ok", "layernorm_margin_ok"):
        assert checks["train_" + name] and not checks["val_" + name]
    assert checks["val_attention_spans"] == {"attention_logits_layer0": 33.}
    print("PASS approximation depths, coefficients and margin boundaries")


if __name__=="__main__":
    main()
    check_approximations()
