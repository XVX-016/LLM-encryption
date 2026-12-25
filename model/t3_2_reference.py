"""T3.2 reference data and NumPy check for encrypted Q/K projections and QK^T.

Real BERT-Tiny layer-0 weights (prajjwal1/bert-tiny, query.weight and
key.weight transposed to [in,out]) and a real SST-2 validation sentence passed
through the BERT-Tiny embedding layer to get the encoder-layer-0 input X[32,128].
Head 0 = first 64 columns. No bias, no 1/sqrt(head_dim) scaling.

Slot layout (ringDim 16384 -> 8192 slots, block size 64 slots, 128 blocks):
  slot = block*64 + lane.  Lanes 0..31 hold sequence rows; lanes 32..63 are
  guard lanes (zero).  Blocks 0..63 hold head dims d=0..63; blocks 64..127
  are zero in projection outputs.

Projection (plaintext weights) uses T3.1 BSGS diagonal packing adapted to
block size 64:  V[b*64+r] = X[r,b], b=0..127, r=0..31.
  P_k[b*64+r] = W[(b+k) mod 128, b] for b<64, else 0 and lanes 32..63 zero.
  B=10, Q=13, giant step absorbed into plaintext (pre-rotate diagonal by -q*B
  blocks); shifts 64*k for k in {1..9,10,20,...,120} (21 distinct shifts).
  Output at block c (<64), lane r is Y[r,c].

QK^T for head 0: with Q,K in the layout above, pointwise product of Q and
EvalRotate(K, s) pairs row r with row r+s for |s|<=31, with guard lanes making
the wrapped lanes zero (no masks needed). For each s=-31..31, sum over head
dims d=0..63 into block 0 with 6 doubling rotations by 64*{1,2,4,8,16,32}.
Block 0 lane r then holds S[r, r+s] when 0 <= r+s <= 31.
"""

import argparse
import os

import numpy as np

ROWS, IN_DIM = 32, 128
HEAD_DIM = 64
SLOTS = 8192
BLK = 64
NBLK = 128
B = 10
Q = (IN_DIM + B - 1) // B
BSGS_KS = list(range(1, B)) + [q * B for q in range(1, Q) if q * B < IN_DIM]
assert len(BSGS_KS) == 21
BLOCK_SUM_KS = [1, 2, 4, 8, 16, 32]


def rot(v, shift):
    # OpenFHE EvalRotate(index=shift): result[j] = v[(j + shift) mod SLOTS].
    return np.roll(v, -int(shift))


def load_model_and_input():
    import torch
    from transformers import BertTokenizer
    from huggingface_hub import hf_hub_download
    from t2_1_baseline import load_sst2
    from t2_2_approx import load_base_model

    model, tok = load_base_model("prajjwal1/bert-tiny")
    model.eval()
    sd = torch.load(hf_hub_download("prajjwal1/bert-tiny", "pytorch_model.bin"), map_location="cpu")
    wq = sd["bert.encoder.layer.0.attention.self.query.weight"].detach().cpu().numpy().astype(np.float64).T
    wk = sd["bert.encoder.layer.0.attention.self.key.weight"].detach().cpu().numpy().astype(np.float64).T
    wq = wq[:, :HEAD_DIM].copy()
    wk = wk[:, :HEAD_DIM].copy()

    _, val_ds, text_col = load_sst2()
    idx = 0
    text = val_ds[idx][text_col]
    enc = tok([text], truncation=True, max_length=ROWS, padding="max_length", return_tensors="pt")
    with torch.no_grad():
        x = model.bert.embeddings(input_ids=enc["input_ids"],
                                  token_type_ids=enc.get("token_type_ids")).squeeze(0)
    x = x.cpu().numpy().astype(np.float64)
    assert x.shape == (ROWS, IN_DIM), x.shape
    n_tokens = int(enc["attention_mask"].sum().item())
    return x, wq, wk, idx, n_tokens, text


def pack_x(x):
    v = np.zeros(SLOTS, dtype=np.float64)
    for b in range(NBLK):
        v[b * BLK: b * BLK + ROWS] = x[:, b]
    return v


def diagonal(w, k):
    d = np.zeros(SLOTS, dtype=np.float64)
    for b in range(HEAD_DIM):
        i = (b + k) % IN_DIM
        d[b * BLK: b * BLK + ROWS] = w[i, b]
    return d


def bsgs_proj(x, w):
    v = pack_x(x)
    baby = [rot(v, BLK * r) for r in range(B)]
    y = np.zeros(SLOTS, dtype=np.float64)
    for q in range(Q):
        inner = np.zeros(SLOTS, dtype=np.float64)
        for r in range(B):
            k = q * B + r
            if k >= IN_DIM:
                break
            d = rot(diagonal(w, k), -BLK * q * B)
            inner += d * baby[r]
        if q > 0:
            y += rot(inner, BLK * q * B)
        else:
            y += inner
    return y


def unpack_proj(v):
    out = np.zeros((ROWS, HEAD_DIM), dtype=np.float64)
    for b in range(HEAD_DIM):
        out[:, b] = v[b * BLK: b * BLK + ROWS]
    return out


def sim_qk(qv, kv):
    s_hat = np.zeros((ROWS, ROWS), dtype=np.float64)
    for s in range(-(ROWS - 1), ROWS):
        krot = rot(kv, s)
        xsum = qv * krot
        for k in BLOCK_SUM_KS:
            xsum = xsum + rot(xsum, BLK * k)
        for r in range(ROWS):
            c = r + s
            if 0 <= c < ROWS:
                s_hat[r, c] = xsum[r]
    return s_hat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.dir, exist_ok=True)

    x, wq, wk, idx, n_tokens, text = load_model_and_input()
    q_ref = x @ wq
    k_ref = x @ wk
    s_ref = q_ref @ k_ref.T

    qv = bsgs_proj(x, wq)
    kv = bsgs_proj(x, wk)
    q_sim = unpack_proj(qv)
    k_sim = unpack_proj(kv)
    s_sim = sim_qk(qv, kv)
    # Preserve the same unscaled reference for the GPU comparison.
    for shift in range(1-ROWS, ROWS):
        aligned = rot(kv / 8, shift)
        partial = (qv / 8) * aligned
        rows = np.arange(max(0, -shift), min(ROWS, ROWS-shift))
        np.testing.assert_allclose(aligned.reshape(NBLK, BLK)[:HEAD_DIM, rows].T * 8,
                                   k_ref[rows + shift], atol=1e-9, rtol=0)
        terms = q_ref[rows] * k_ref[rows + shift]
        np.testing.assert_allclose(partial.reshape(NBLK, BLK)[:HEAD_DIM, rows].T * 64,
                                   terms, atol=1e-9, rtol=0)
        for step in BLOCK_SUM_KS:
            partial += rot(partial, BLK * step)
            np.testing.assert_allclose(partial[rows] * 64, terms[:, :2*step].sum(axis=1),
                                       atol=1e-9, rtol=0)
    eq = float(np.max(np.abs(q_sim - q_ref)))
    ek = float(np.max(np.abs(k_sim - k_ref)))
    es = float(np.max(np.abs(s_sim - s_ref)))
    print(f"T32_NUMPY_MAX_ABS_ERR q={eq:.6e} k={ek:.6e} s={es:.6e} (before CKKS)")
    assert max(eq, ek, es) < 1e-9
    print(f"T32_INPUT sst2_val_idx={idx} tokens={n_tokens} text={text[:80]!r}")
    print(f"T32_RANGES x_max={np.max(np.abs(x)):.4f} q_max={np.max(np.abs(q_ref)):.4f} "
          f"k_max={np.max(np.abs(k_ref)):.4f} s_max={np.max(np.abs(s_ref)):.4f}")

    x.tofile(os.path.join(args.dir, "x.bin"))
    wq.tofile(os.path.join(args.dir, "wq.bin"))
    wk.tofile(os.path.join(args.dir, "wk.bin"))
    q_ref.tofile(os.path.join(args.dir, "q_ref.bin"))
    k_ref.tofile(os.path.join(args.dir, "k_ref.bin"))
    s_ref.tofile(os.path.join(args.dir, "s_ref.bin"))
    with open(os.path.join(args.dir, "meta.txt"), "w") as f:
        f.write(f"sst2_validation_index={idx}\ntokens={n_tokens}\ntext={text}\n")
    print("wrote x.bin wq.bin wk.bin q_ref.bin k_ref.bin s_ref.bin")

    if args.verify:
        qg = np.fromfile(os.path.join(args.dir, "q_got.bin"), dtype=np.float64).reshape(ROWS, HEAD_DIM)
        kg = np.fromfile(os.path.join(args.dir, "k_got.bin"), dtype=np.float64).reshape(ROWS, HEAD_DIM)
        sg = np.fromfile(os.path.join(args.dir, "s_got.bin"), dtype=np.float64).reshape(ROWS, ROWS)
        vq = float(np.max(np.abs(qg - q_ref)))
        vk = float(np.max(np.abs(kg - k_ref)))
        vs = float(np.max(np.abs(sg - s_ref)))
        print(f"T32_NUMPY_VERIFY_MAX_ABS_ERR q={vq:.6e} k={vk:.6e} s={vs:.6e}")
        assert max(vq, vk, vs) < 1e-3


if __name__ == "__main__":
    main()
