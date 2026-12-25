"""T3.1 reference data and NumPy check for one encrypted Q-projection matmul.

X[32,128] @ Wq[128,128] where Wq is the real BERT-Tiny layer-0 query weight
(prajjwal1/bert-tiny, encoder.layer.0.attention.self.query.weight).

Packing (matches fhe/t3_1_matmul.cpp):
  ringDim 16384 -> 8192 slots.  Slot block index b = slot // 32, row r = slot % 32.
  X is replicated with period 128 blocks (4096 slots) into both halves:
      V[b*32 + r] = X[r, b mod 128]   for b = 0..255, r = 0..31.
  OpenFHE EvalRotate(ct, s)[j] = V[(j+s) mod 8192].
  For k = 0..127, diagonal plaintext
      P_k[b*32 + r] = Wq[(b + k) mod 128, b mod 128].
  Then Y[r,c] = sum_k P_k[c*32+r] * rot_{32k}(V)[c*32+r].
  BSGS with b=10 (bsgs_best(128) from fhe/packing/t3_0_slot_sim.py):
  baby rotations r=1..9 (shifts 32r), giant rotations q*10, q=1..12
  (shifts 32*q*10).  Total 21 distinct nonzero rotation shifts.
"""

import argparse
import os

import numpy as np

ROWS, IN_DIM, OUT_DIM = 32, 128, 128
RING_DIM = 16384
SLOTS = RING_DIM // 2
B = 10
Q = (IN_DIM + B - 1) // B
SHIFT_KS = list(range(1, B)) + [q * B for q in range(1, Q)]
assert len(SHIFT_KS) == 21 and max(SHIFT_KS) < IN_DIM


def load_wq():
    # Imported inside main usage; torch reads the HF checkpoint, no weights saved.
    import torch
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("prajjwal1/bert-tiny", "pytorch_model.bin")
    sd = torch.load(path, map_location="cpu")
    # PyTorch Linear stores weight as [out_features, in_features]; transpose so
    # that X @ W is the real Q projection (bias not included).
    w = sd["bert.encoder.layer.0.attention.self.query.weight"]
    return w.detach().cpu().numpy().astype(np.float64).T


def pack_x(x):
    v = np.zeros(SLOTS, dtype=np.float64)
    for blk in range(256):
        for r in range(ROWS):
            v[blk * 32 + r] = x[r, blk % IN_DIM]
    return v


def diagonal(w, k):
    d = np.zeros(SLOTS, dtype=np.float64)
    for blk in range(256):
        c = blk % OUT_DIM
        val = w[(c + k) % IN_DIM, c]
        for r in range(ROWS):
            d[blk * 32 + r] = val
    return d


def rho(v, shift):
    # OpenFHE rotation: result[j] = v[(j + shift) mod SLOTS].
    return np.roll(v, -shift)


def bsgs_matmul(x, w):
    v = pack_x(x)
    baby = [rho(v, r * 32) for r in range(B)]  # baby[0] = v
    y = np.zeros(SLOTS, dtype=np.float64)
    for q in range(Q):
        inner = np.zeros(SLOTS, dtype=np.float64)
        for r in range(B):
            k = q * B + r
            if k >= IN_DIM:
                break
            # Giant step absorbed into the plaintext: rho(-q*B*32) applied to P_k.
            d = rho(diagonal(w, k), -q * B * 32)
            inner += d * baby[r]
        if q > 0:
            y += rho(inner, q * B * 32)
        else:
            y += inner
    out = np.zeros((ROWS, OUT_DIM), dtype=np.float64)
    for c in range(OUT_DIM):
        for r in range(ROWS):
            out[r, c] = y[c * 32 + r]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.dir, exist_ok=True)

    w = load_wq()
    rng = np.random.default_rng(42)
    x = rng.standard_normal((ROWS, IN_DIM))
    ref = x @ w

    y = bsgs_matmul(x, w)
    err = float(np.max(np.abs(y - ref)))
    print(f"T31_NUMPY_MAX_ABS_ERR={err:.6e} (before CKKS)")
    assert err < 1e-9, err

    x.astype(np.float64).tofile(os.path.join(args.dir, "x.bin"))
    w.astype(np.float64).tofile(os.path.join(args.dir, "w.bin"))
    ref.astype(np.float64).tofile(os.path.join(args.dir, "y_ref.bin"))
    print(f"reference: x max={np.max(np.abs(x)):.3f}, y max={np.max(np.abs(ref)):.3f}, "
          f"y min={np.min(ref):.3f}, rows={ROWS}, in={IN_DIM}, out={OUT_DIM}")
    print("wrote x.bin w.bin y_ref.bin")

    if args.verify:
        got = np.fromfile(os.path.join(args.dir, "y_got.bin"), dtype=np.float64).reshape(ROWS, OUT_DIM)
        verr = float(np.max(np.abs(got - ref)))
        print(f"T31_NUMPY_VERIFY_MAX_ABS_ERR={verr:.6e}")
        assert verr < 1e-3, verr


if __name__ == "__main__":
    main()
