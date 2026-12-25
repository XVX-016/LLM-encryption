"""T3.0: CKKS slot-operation simulator and rotation-shift counts for one BERT-Tiny layer.

Plaintext NumPy only. No crypto claims.

Model constants (BERT-Tiny, from its config.json):
  hidden_size=128, num_attention_heads=2, head_dim=64, intermediate_size=512
  sequence length = 32 (M2 choice)

Packing convention used for the counts:
  A matmul contracts over dimension n.  Slots form a cyclic vector of length n
  (one block).  Naive diagonal packing uses rotations k=0..n-1 (k=0 needs no key).
  Baby-step giant-step (BSGS) with baby step b and Q=ceil(n/b) uses shifts
  {1..b-1} U {b, 2b, ..., (Q-1)b}.  For an output wider than n, the output is
  split into chunks of width n (same rotation set for every chunk).
"""

import json
import math
import os
import subprocess
import sys
from collections import Counter, OrderedDict

import numpy as np


class SlotSim:
    """Elementwise CKKS slot operations on a cyclic vector of length n."""

    def __init__(self, n):
        self.n = int(n)

    def rotate(self, x, shift):
        # rot(x, s)[j] = x[(j - s) mod n]
        return np.roll(x, int(shift) % self.n)

    def mul(self, a, b):
        return a * b

    def add(self, a, b):
        return a + b


def make_diagonal(W, n, k):
    """Plaintext diagonal for rotation k of a (n x m) weight, m <= n."""
    m = W.shape[1]
    D = np.zeros(n, dtype=W.dtype)
    for j in range(m):
        i = (j - k) % n
        D[j] = W[i, j]
    return D


def linear_chunk_naive(sim, x, W):
    """Compute x @ W (x length n, W n x m, m <= n) by naive diagonal packing."""
    n = sim.n
    m = W.shape[1]
    assert x.shape[0] == n and W.shape[0] == n and m <= n
    y = np.zeros(n, dtype=np.result_type(x, W))
    shifts = set()
    for k in range(n):
        D = make_diagonal(W, n, k)
        if np.any(D != 0):
            shifts.add(k)  # k=0 needs no rotation key
        y = sim.add(y, sim.mul(D, sim.rotate(x, k)))
    return y[:m], {s for s in shifts if s != 0}


def linear_chunk_bsgs(sim, x, W, b):
    """Same map as linear_chunk_naive, using baby-step giant-step rotations."""
    n = sim.n
    m = W.shape[1]
    assert x.shape[0] == n and W.shape[0] == n and m <= n
    Q = (n + b - 1) // b
    x_baby = [sim.rotate(x, r) for r in range(b)]
    y = np.zeros(n, dtype=np.result_type(x, W))
    for q in range(Q):
        inner = np.zeros(n, dtype=np.result_type(x, W))
        for r in range(b):
            k = q * b + r
            if k >= n:
                break
            D = make_diagonal(W, n, k)
            # rot(D', q*b) == D  =>  D' = rot(D, -q*b)
            Dp = sim.rotate(D, -(q * b))
            inner = sim.add(inner, sim.mul(Dp, x_baby[r]))
        if q > 0:
            y = sim.add(y, sim.rotate(inner, q * b))
        else:
            y = sim.add(y, inner)
    shifts = set(range(1, min(b, n)))
    shifts |= {q * b for q in range(1, Q) if q * b < n}
    return y[:m], shifts


def linear_naive(sim_n, x, W):
    """Output chunking for m > n.  Returns output and distinct nonzero shifts."""
    n = sim_n
    m = W.shape[1]
    sim = SlotSim(n)
    outs = []
    all_shifts = set()
    for start in range(0, m, n):
        Wc = W[:, start:min(start + n, m)]
        yc, sh = linear_chunk_naive(sim, x, Wc)
        outs.append(yc)
        all_shifts |= sh
    return np.concatenate(outs), all_shifts


def linear_bsgs(sim_n, x, W, b):
    n = sim_n
    m = W.shape[1]
    sim = SlotSim(n)
    outs = []
    all_shifts = set()
    for start in range(0, m, n):
        Wc = W[:, start:min(start + n, m)]
        yc, sh = linear_chunk_bsgs(sim, x, Wc, b)
        outs.append(yc)
        all_shifts |= sh
    return np.concatenate(outs), all_shifts


def bsgs_set(n, b):
    Q = (n + b - 1) // b
    s = set(range(1, min(b, n)))
    s |= {q * b for q in range(1, Q) if q * b < n}
    return s


def bsgs_best(n):
    """Pick b around sqrt(n) that minimizes the number of distinct shifts."""
    best = None
    for b in range(1, n + 1):
        c = len(bsgs_set(n, b))
        if best is None or c < best[1]:
            best = (b, c)
    return best[0]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return ""


def hoisted_rotation_sequence(n, m, b):
    """Ordered nonzero HRotate shifts for one BSGS instance with hoisted baby steps.

    Baby-step rotations (shifts 1..b-1) are computed once for the input ciphertext
    and reused across all output chunks.  Each output chunk of width n then emits
    its own giant-step rotations b, 2b, ..., (Q-1)b in ascending order.
    """
    Q = (n + b - 1) // b
    baby = list(range(1, min(b, n)))
    giants = [q * b for q in range(1, Q) if q * b < n]
    chunks = (m + n - 1) // n
    seq = list(baby)
    for _ in range(chunks):
        seq.extend(giants)
    return seq


def linear_bsgs_hoisted(sim_n, x, W, b):
    """Hoisted BSGS matmul: baby rotations once, giant rotations per output chunk."""
    n = sim_n
    m = W.shape[1]
    sim = SlotSim(n)
    Q = (n + b - 1) // b
    x_baby = [sim.rotate(x, r) for r in range(b)]
    seq = list(range(1, min(b, n)))
    outs = []
    for start in range(0, m, n):
        Wc = W[:, start:min(start + n, m)]
        width = min(n, m - start)
        y = np.zeros(n, dtype=np.result_type(x, W))
        for q in range(Q):
            inner = np.zeros(n, dtype=np.result_type(x, W))
            for r in range(b):
                k = q * b + r
                if k >= n:
                    break
                D = make_diagonal(Wc, n, k)
                Dp = sim.rotate(D, -(q * b))
                inner = sim.add(inner, sim.mul(Dp, x_baby[r]))
            if q > 0:
                y = sim.add(y, sim.rotate(inner, q * b))
                seq.append(q * b)
            else:
                y = sim.add(y, inner)
        outs.append(y[:width])
    return np.concatenate(outs), seq


def simulate_lru(sequence, capacity):
    """Cold-cache LRU simulation of resident rotation keys."""
    cache = OrderedDict()
    loads = 0
    hits = 0
    for shift in sequence:
        if shift in cache:
            cache.move_to_end(shift)
            hits += 1
        else:
            loads += 1
            if len(cache) >= capacity:
                cache.popitem(last=False)
            cache[shift] = True
    return {"loads": loads, "hits": hits, "final_cache_size": len(cache)}


def simulate_lru_reference(sequence, capacity):
    """Simple list-based LRU reference used only by the self-test."""
    cache = []
    loads = 0
    for shift in sequence:
        if shift in cache:
            cache.remove(shift)
            cache.append(shift)
        else:
            loads += 1
            if len(cache) >= capacity:
                cache.pop(0)
            cache.append(shift)
    return loads


def shared_bsgs_set(n, b):
    Q = (n + b - 1) // b
    s = set(range(1, min(b, n)))
    s |= {q * b for q in range(1, Q) if q * b < n}
    return s


def shared_bsgs_best(dims):
    best = None
    for b in range(1, max(dims) + 1):
        union = set()
        for n in dims:
            union |= shared_bsgs_set(n, b)
        if best is None or len(union) < len(best[1]):
            best = (b, union)
    return best


def main_t3_0b():
    rng = np.random.default_rng(43)

    # 1) Numeric + ordering self-test for hoisted BSGS, including chunked outputs.
    hoist_dims = [
        ("linear_128_to_128", 128, 128),
        ("linear_128_to_512", 128, 512),
        ("linear_512_to_128", 512, 128),
        ("qk_contraction_64_out_32", 64, 32),
        ("pv_contraction_32_out_64", 32, 64),
    ]
    max_err = 0.0
    for name, n, m in hoist_dims:
        x = rng.standard_normal(n)
        W = rng.standard_normal((n, m))
        ref = x @ W
        b = bsgs_best(n)
        y, seq = linear_bsgs_hoisted(n, x, W, b)
        expected_seq = hoisted_rotation_sequence(n, m, b)
        err = float(np.max(np.abs(y - ref)))
        max_err = max(max_err, err)
        ok = err < 1e-9 and seq == expected_seq
        print(f"SELFTEST_HOIST {name} n={n} m={m} b={b} max_err={err:.3e} "
              f"hr_rotates={len(seq)} ok={ok}")
        assert ok, (name, err, seq, expected_seq)
    print(f"SELFTEST_HOIST_ALL max_abs_err={max_err:.3e} PASS")

    # 2) LRU self-test against the list reference plus known boundary behavior.
    test_seq = [1, 2, 1, 3, 2, 1, 4, 5, 1, 4]
    for cap in range(1, 6):
        got = simulate_lru(test_seq, cap)["loads"]
        ref = simulate_lru_reference(test_seq, cap)
        assert got == ref, (cap, got, ref)
    assert simulate_lru(test_seq, 10)["loads"] == len(set(test_seq))
    print("SELFTEST_LRU PASS")

    # 3) BERT-Tiny encoder layer, same ops/dims as T3.0.
    S = 32
    d = 128
    heads = 2
    dh = 64
    dff = 512
    ops = [
        ("Q_proj", "linear", d, d, 1, "X[32x128] @ Wq[128x128]"),
        ("K_proj", "linear", d, d, 1, "X[32x128] @ Wk[128x128]"),
        ("V_proj", "linear", d, d, 1, "X[32x128] @ Wv[128x128]"),
        ("QK^T_scores", "attention", dh, S, heads, "per head Q_h[32x64] @ K_h^T[64x32]"),
        ("scores_x_V", "attention", S, dh, heads, "per head A_h[32x32] @ V_h[32x64]"),
        ("attn_out_dense", "linear", d, d, 1, "ctx[32x128] @ Wo[128x128]"),
        ("ffn_up", "linear", d, dff, 1, "X[32x128] @ W1[128x512]"),
        ("ffn_down", "linear", dff, d, 1, "H[32x512] @ W2[512x128]"),
    ]

    layer_sequence = []
    op_records = []
    op_shift_counts_total = {}
    for op, kind, n, m, mult, desc in ops:
        b = bsgs_best(n)
        seq_one = hoisted_rotation_sequence(n, m, b)
        seq_op = seq_one * mult
        layer_sequence.extend(seq_op)
        counts = Counter(seq_op)
        for sh, c in counts.items():
            op_shift_counts_total[sh] = op_shift_counts_total.get(sh, 0) + c
        chunks = (m + n - 1) // n
        print(f"OP_HOIST {op} contraction={n} out={m} chunks={chunks} heads_or_mult={mult} "
              f"b={b} hr_per_instance={len(seq_one)} hr_total={len(seq_op)}")
        rec = {
            "git_commit": git_commit(),
            "milestone": "M3",
            "task": "T3.0b",
            "metric": "hoisted_bsgs_op_schedule",
            "op": op,
            "kind": kind,
            "shape_note": desc,
            "contraction_dim": n,
            "output_dim": m,
            "instances": mult,
            "output_chunks_per_instance": chunks,
            "bsgs_baby_step": b,
            "hr_rotate_count_per_instance": len(seq_one),
            "hr_rotate_count_total": len(seq_op),
            "hr_counts_by_shift": {str(k): v for k, v in sorted(counts.items())},
            "ordered_hr_sequence_per_instance": seq_one,
            "notes": "plaintext schedule only; hoisted baby rotations once per instance, "
                     "reused across output chunks; giant rotations repeated per chunk in ascending q; "
                     "shift 0 needs no HRotate or key",
        }
        op_records.append(rec)

    layer_counts = Counter(layer_sequence)
    union_sequence = sorted(layer_counts)
    total_hr = len(layer_sequence)
    print(f"LAYER_HOIST total_hr_rotates={total_hr} unique_shifts={len(union_sequence)} "
          f"max_hrates_per_shift={max(layer_counts.values())}")
    assert total_hr == sum(layer_counts.values())
    union_bsgs_set = set().union(*[bsgs_set(n, bsgs_best(n)) for _, _, n, _, _, _ in ops])
    assert sorted(layer_counts) == sorted(union_bsgs_set)

    layer_rec = {
        "git_commit": git_commit(),
        "milestone": "M3",
        "task": "T3.0b",
        "metric": "hoisted_bsgs_layer_schedule",
        "model": "prajjwal1/bert-tiny",
        "seq_len": S,
        "hidden": d,
        "heads": heads,
        "head_dim": dh,
        "intermediate": dff,
        "ordered_ops": [op[0] for op in ops],
        "total_hr_rotates": total_hr,
        "unique_shift_count": len(union_sequence),
        "hr_counts_by_shift": {str(k): v for k, v in sorted(layer_counts.items())},
        "ordered_hr_sequence": layer_sequence,
        "notes": "plaintext only; T3.0 op abstraction and bsgs_best n; hoisted baby rotations "
                 "once per op instance across output chunks; attention heads run sequentially; "
                 "shift 0 needs no HRotate or key",
    }

    # 4) Cold-cache LRU of resident rotation keys for K=4..60.
    bytes_per_key = 256 * 1024 * 1024
    ms_per_load = 20.93
    lru_records = []
    prev_loads = None
    print("LRU_K load_count total_bytes total_gib total_ms")
    for K in range(4, 61):
        res = simulate_lru(layer_sequence, K)
        assert res["loads"] == simulate_lru_reference(layer_sequence, K)
        if prev_loads is not None:
            assert res["loads"] <= prev_loads, (K, res["loads"], prev_loads)
        prev_loads = res["loads"]
        total_bytes = res["loads"] * bytes_per_key
        total_ms = res["loads"] * ms_per_load
        if K >= len(union_sequence):
            assert res["loads"] == len(union_sequence), (K, res["loads"], len(union_sequence))
        print(f"LRU {K} {res['loads']} {total_bytes} {total_bytes / (1024**3):.6f} {total_ms:.2f}")
        lru_rec = {
            "git_commit": git_commit(),
            "milestone": "M3",
            "task": "T3.0b",
            "metric": "lru_key_cache",
            "capacity_keys": K,
            "sequence_length": len(layer_sequence),
            "key_loads": res["loads"],
            "cache_hits": res["hits"],
            "bytes_per_key_mib": 256,
            "total_bytes": total_bytes,
            "total_mib": total_bytes / (1024 * 1024),
            "total_gib": total_bytes / (1024 ** 3),
            "ms_per_load": ms_per_load,
            "total_ms": total_ms,
            "notes": "cold LRU cache over the ordered HRotate shift sequence; each miss loads "
                     "one 256 MiB key; cost=20.93 ms/load from T1.5 256 MiB pinned H2D median",
        }
        lru_records.append(lru_rec)

    # 5) One shared baby/giant step b for all unique contraction dimensions.
    dims = sorted({op[2] for op in ops})
    shared_b, shared_union = shared_bsgs_best(dims)
    per_dim_counts = {str(n): len(shared_bsgs_set(n, shared_b)) for n in dims}
    print(f"SHARED_BSGS b={shared_b} dims={dims} union_size={len(shared_union)} "
          f"per_dim_counts={per_dim_counts}")
    print(f"SHARED_UNION_SHIFTS {sorted(shared_union)}")
    shared_rec = {
        "git_commit": git_commit(),
        "milestone": "M3",
        "task": "T3.0b",
        "metric": "shared_bsgs_step_union",
        "contraction_dims": dims,
        "shared_baby_step": shared_b,
        "shared_giant_step": shared_b,
        "union_size": len(shared_union),
        "union_shifts": sorted(shared_union),
        "per_dim_shift_counts": per_dim_counts,
        "notes": "same baby-step b and giant-step b used for all contraction dims; "
                 "union of shifts over dims 32,64,128,512; b chosen to minimize union size",
    }

    os.makedirs("results/raw", exist_ok=True)
    records = op_records + [layer_rec] + lru_records + [shared_rec]
    with open("results/raw/t3_0b.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print("WROTE results/raw/t3_0b.jsonl")


def main():
    rng = np.random.default_rng(42)

    # 1) Numeric self-test of slot simulator on random matrices for all dims used.
    dims = [
        ("linear_128_to_128", 128, 128),
        ("linear_128_to_512", 128, 512),
        ("linear_512_to_128", 512, 128),
        ("qk_contraction_64_out_32", 64, 32),
        ("pv_contraction_32_out_64", 32, 64),
    ]
    max_err = 0.0
    for name, n, m in dims:
        x = rng.standard_normal(n)
        W = rng.standard_normal((n, m))
        ref = x @ W
        b = bsgs_best(n)
        y_naive, sh_naive = linear_naive(n, x, W)
        y_bsgs, sh_bsgs = linear_bsgs(n, x, W, b)
        err = max(np.max(np.abs(y_naive - ref)), np.max(np.abs(y_bsgs - ref)))
        max_err = max(max_err, err)
        expected_naive = set(range(1, n))
        expected_bsgs = bsgs_set(n, b)
        ok = (err < 1e-9) and (sh_naive == expected_naive) and (sh_bsgs == expected_bsgs)
        print(f"SELFTEST {name} n={n} m={m} b={b} max_err={err:.3e} "
              f"naive_shifts={len(sh_naive)} bsgs_shifts={len(sh_bsgs)} ok={ok}")
        assert ok, (name, err, len(sh_naive), len(sh_bsgs))
    print(f"SELFTEST_ALL max_abs_err={max_err:.3e} PASS")

    # 2) BERT-Tiny encoder layer operations.
    S = 32
    d = 128
    heads = 2
    dh = 64
    dff = 512

    ops = [
        # op, kind, contraction n, output width, count multiplier/number of heads
        ("Q_proj", "linear", d, d, 1, "X[32x128] @ Wq[128x128]"),
        ("K_proj", "linear", d, d, 1, "X[32x128] @ Wk[128x128]"),
        ("V_proj", "linear", d, d, 1, "X[32x128] @ Wv[128x128]"),
        ("QK^T_scores", "attention", dh, S, heads, "per head Q_h[32x64] @ K_h^T[64x32]"),
        ("scores_x_V", "attention", S, dh, heads, "per head A_h[32x32] @ V_h[32x64]"),
        ("attn_out_dense", "linear", d, d, 1, "ctx[32x128] @ Wo[128x128]"),
        ("ffn_up", "linear", d, dff, 1, "X[32x128] @ W1[128x512]"),
        ("ffn_down", "linear", dff, d, 1, "H[32x512] @ W2[512x128]"),
    ]

    records = []
    union_naive = set()
    union_bsgs = set()
    sum_naive = 0
    sum_bsgs = 0
    for op, kind, n, m, mult, desc in ops:
        b = bsgs_best(n)
        nset = set(range(1, n))
        bset = bsgs_set(n, b)
        naive_count = len(nset)
        bsgs_count = len(bset)
        sum_naive += naive_count * mult
        sum_bsgs += bsgs_count * mult
        union_naive |= nset
        union_bsgs |= bset
        print(f"OP {op} kind={kind} contraction={n} out={m} heads_or_mult={mult} "
              f"naive={naive_count} bsgs={bsgs_count} (b={b})")
        rec = {
            "git_commit": git_commit(),
            "milestone": "M3",
            "task": "T3.0",
            "metric": "rotation_shift_count",
            "op": op,
            "kind": kind,
            "shape_note": desc,
            "contraction_dim": n,
            "output_dim": m,
            "instances": mult,
            "naive_shift_count_per_instance": naive_count,
            "bsgs_shift_count_per_instance": bsgs_count,
            "naive_shift_count_total": naive_count * mult,
            "bsgs_shift_count_total": bsgs_count * mult,
            "bsgs_baby_step": b,
            "naive_shifts": sorted(nset),
            "bsgs_shifts": sorted(bset),
            "notes": "distinct nonzero rotation shifts; k=0 needs no key; "
                     "attention QK^T and scores*V are encrypted*encrypted in real use, "
                     "so only the rotation schedule is counted here",
        }
        records.append(rec)

    # Whole-layer union of shift indices (shared rotation keys across ops).
    layer_rec = {
        "git_commit": git_commit(),
        "milestone": "M3",
        "task": "T3.0",
        "metric": "layer_rotation_shift_union",
        "model": "prajjwal1/bert-tiny",
        "seq_len": S,
        "hidden": d,
        "heads": heads,
        "head_dim": dh,
        "intermediate": dff,
        "naive_union_shift_count": len(union_naive),
        "bsgs_union_shift_count": len(union_bsgs),
        "naive_per_op_sum": sum_naive,
        "bsgs_per_op_sum": sum_bsgs,
        "naive_union_shifts": sorted(union_naive),
        "bsgs_union_shifts": sorted(union_bsgs),
        "known_multiplicative_depth_without_nonlinearities": 6,
        "pending_depth_terms": ["softmax", "gelu", "layernorm_after_attention",
                                "layernorm_after_ffn"],
        "depth_notes": "Known matmul/projection levels: QKV projections 1; QK^T 1; "
                       "scores*V 1; out dense 1; FFN up 1; FFN down 1 = 6. "
                       "Nonlinear depth pending: M2 polynomial approximations (T2.2) not yet implemented. "
                       "Residual adds are free; attention scale 1/sqrt(64) assumed folded into Q weights.",
    }
    records.append(layer_rec)

    print(f"LAYER naive_union={len(union_naive)} bsgs_union={len(union_bsgs)} "
          f"naive_per_op_sum={sum_naive} bsgs_per_op_sum={sum_bsgs} "
          f"known_depth_excl_nonlinear=6")
    print(f"LAYER bsgs_union_shifts={sorted(union_bsgs)}")

    os.makedirs("results/raw", exist_ok=True)
    with open("results/raw/t3_0.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print("WROTE results/raw/t3_0.jsonl")


def _layer_sequence_for_t3_0c():
    S = 32
    d = 128
    heads = 2
    dh = 64
    dff = 512
    ops = [
        ("Q_proj", "linear", d, d, 1),
        ("K_proj", "linear", d, d, 1),
        ("V_proj", "linear", d, d, 1),
        ("QK^T_scores", "attention", dh, S, heads),
        ("scores_x_V", "attention", S, dh, heads),
        ("attn_out_dense", "linear", d, d, 1),
        ("ffn_up", "linear", d, dff, 1),
        ("ffn_down", "linear", dff, d, 1),
    ]
    seq = []
    for op, kind, n, m, mult in ops:
        b = bsgs_best(n)
        one = hoisted_rotation_sequence(n, m, b)
        seq.extend(one * mult)
    return seq


def _arg_value(name, default=None):
    if name in sys.argv[1:]:
        i = sys.argv.index(name)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def main_t3_0c():
    bytes_per_key = 116 * 1024 * 1024
    ms_per_load = 9.0
    kmin = int(_arg_value("--kmin", "4"))
    kmax = int(_arg_value("--kmax", "60"))
    out_path = _arg_value("--out", "results/raw/t3_0c.jsonl")
    layer_sequence = _layer_sequence_for_t3_0c()
    counts = Counter(layer_sequence)
    union_sequence = sorted(counts)
    total_hr = len(layer_sequence)
    print(f"T3.0c layer total_hr_rotates={total_hr} unique_shifts={len(union_sequence)} kmin={kmin} kmax={kmax}")

    lru_records = []
    prev_loads = None
    print("LRU_K load_count total_bytes total_mib total_ms cache_resident_mib")
    for K in range(kmin, kmax + 1):
        res = simulate_lru(layer_sequence, K)
        assert res["loads"] == simulate_lru_reference(layer_sequence, K)
        if prev_loads is not None:
            assert res["loads"] <= prev_loads, (K, res["loads"], prev_loads)
        prev_loads = res["loads"]
        total_bytes = res["loads"] * bytes_per_key
        total_ms = res["loads"] * ms_per_load
        if K >= len(union_sequence):
            assert res["loads"] == len(union_sequence), (K, res["loads"], len(union_sequence))
        resident_mib = K * bytes_per_key / (1024 ** 2)
        print(f"LRU {K} {res['loads']} {total_bytes} {total_bytes / (1024**2):.2f} {total_ms:.2f} {resident_mib:.2f}")
        lru_rec = {
            "git_commit": git_commit(),
            "milestone": "M3",
            "task": "T3.0c",
            "metric": "lru_key_cache",
            "capacity_keys": K,
            "sequence_length": len(layer_sequence),
            "unique_shift_count": len(union_sequence),
            "key_loads": res["loads"],
            "cache_hits": res["hits"],
            "bytes_per_key": bytes_per_key,
            "bytes_per_key_mib": bytes_per_key / (1024 * 1024),
            "total_bytes": total_bytes,
            "total_mib": total_bytes / (1024 * 1024),
            "ms_per_load": ms_per_load,
            "total_ms": total_ms,
            "resident_key_bytes": K * bytes_per_key,
            "resident_key_mib": resident_mib,
            "final_cache_size": res["final_cache_size"],
            "notes": "cold LRU cache over the ordered HRotate shift sequence; each miss loads "
                     "one 116 MiB key; cost=9 ms/load (T3.0c redo)",
        }
        lru_records.append(lru_rec)

    layer_rec = {
        "git_commit": git_commit(),
        "milestone": "M3",
        "task": "T3.0c",
        "metric": "hoisted_bsgs_layer_schedule",
        "model": "prajjwal1/bert-tiny",
        "seq_len": 32,
        "hidden": 128,
        "heads": 2,
        "head_dim": 64,
        "intermediate": 512,
        "total_hr_rotates": total_hr,
        "unique_shift_count": len(union_sequence),
        "hr_counts_by_shift": {str(k): v for k, v in sorted(counts.items())},
        "bytes_per_key": bytes_per_key,
        "ms_per_load": ms_per_load,
        "notes": "plaintext schedule only; redo of T3.0b with 116 MB keys and 9 ms/load",
    }

    os.makedirs("results/raw", exist_ok=True)
    records = [layer_rec] + lru_records
    with open(out_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"WROTE {out_path}")


if __name__ == "__main__":
    if "--t3-0b" in sys.argv[1:]:
        main_t3_0b()
    elif "--t3-0c" in sys.argv[1:]:
        main_t3_0c()
    else:
        main()
