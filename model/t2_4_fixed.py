"""T2.4: fix two T2.3 assumptions (plaintext PyTorch).

(1) No row-max shift in attention: logits are clipped/regularized during
fine-tuning to a fixed range [S-R, S], then a FIXED (plaintext constant)
shift S is used: z = clamp(scores, S-R, S) - S.  No data-dependent row max.
(2) Depth accounting now counts every plaintext-constant multiplication as
one level unless it is folded into a weight matrix; fold where possible
(scaling folded into Q/K weights, 1/R^2 and 1/max_seq_len folded into the
output/value weights, LayerNorm weight folded into the next linear layer,
integer recurrence constants doubled by addition).

LayerNorm inverse square root is a single BSGS Chebyshev polynomial (degree
INV_SQRT_DEGREE) over the per-module variance interval, instead of Newton
iterations.

Depth:
  GELU: 9 (unchanged BSGS).
  attention: 1 (one ciphertext squaring).
  LayerNorm: 3 + INV_SQRT_DEPTH (mean scale + variance square + poly + normalise).
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import transformers.models.bert.modeling_bert as mb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t2_1_baseline import load_sst2, make_loader, evaluate, git_commit
import t2_2_approx as t22
import t2_3_depth as t23

# ---- constants ----
GELU_DEGREE = 48
GELU_BSGS_M = 7
GELU_BSGS_J = math.ceil((GELU_DEGREE + 1) / GELU_BSGS_M)
GELU_BSGS_BABY_DEPTH = 3

ATTN_R = 40.0
ATTN_FIXED_SHIFT = 16.0
ATTN_SCALE_DENOM = 32.0

INV_SQRT_DEGREE = 23
INV_SQRT_BSGS_M = 7
INV_SQRT_BSGS_J = math.ceil((INV_SQRT_DEGREE + 1) / INV_SQRT_BSGS_M)
INV_SQRT_BSGS_BABY_DEPTH = 3

LN_VAR_MIN_FACTOR = 0.75
LN_VAR_MAX_FACTOR = 1.5
LN_INIT_ALPHA = 1.57

N_LAYERS = 2


def gelu_bsgs_depth():
    return GELU_BSGS_BABY_DEPTH + (GELU_BSGS_J - 1)


def attn_fixed_depth():
    return 1


def invsqrt_bsgs_depth():
    return INV_SQRT_BSGS_BABY_DEPTH + (INV_SQRT_BSGS_J - 1)


def layernorm_depth():
    # mean scale (1) + variance square (1) + invsqrt poly + normalise (1)
    return 1 + 1 + invsqrt_bsgs_depth() + 1


def per_layer_depth():
    return 2 * layernorm_depth() + gelu_bsgs_depth() + attn_fixed_depth()


def total_depth():
    return N_LAYERS * per_layer_depth()


# ---- BSGS Chebyshev polynomial (generic, fixed m=7 baby steps) ----
class BSGSChebPoly(nn.Module):
    def __init__(self, coef_np, vmin, vmax, m=INV_SQRT_BSGS_M):
        super().__init__()
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.degree = int(len(coef_np) - 1)
        self.m = int(m)
        J = math.ceil((self.degree + 1) / self.m)
        self.J = J
        a_pad = np.zeros((J, self.m), dtype=np.float64)
        a_pad.reshape(-1)[: self.degree + 1] = coef_np
        self.register_buffer("a_pad", torch.tensor(a_pad, dtype=torch.float32))

    def forward(self, v):
        v = torch.clamp(v, self.vmin, self.vmax)
        u = 2.0 * (v - self.vmin) / (self.vmax - self.vmin) - 1.0
        T0 = torch.ones_like(u)
        T1 = u
        T2 = 2.0 * u * u - 1.0
        T3 = 2.0 * u * T2 - T1
        T4 = 2.0 * T2 * T2 - 1.0
        T5 = 2.0 * T2 * T3 - T1
        T6 = 2.0 * T3 * T3 - 1.0
        T = [T0, T1, T2, T3, T4, T5]
        if self.m > 6:
            T.append(T6)
        U0 = torch.ones_like(u)
        U1 = 2.0 * u
        U2 = 2.0 * u * U1 - U0
        U3 = 2.0 * u * U2 - U1
        U4 = U2 * U2 - U1 * U1
        U5 = U3 * U2 - U2 * U1
        U6 = U3 * U3 - U2 * U2
        U = [U0, U1, U2, U3, U4, U5, U6]
        # v_cheb = T_m(u)
        v_cheb = 2.0 * T3 * T4 - T1  # T_7

        A_blocks = []
        B_blocks = []
        for j in range(self.J):
            Aj = torch.zeros_like(u)
            Bj = torch.zeros_like(u)
            row = self.a_pad[j]
            for i in range(self.m):
                c = row[i]
                Aj = Aj + c * T[i]
                if i >= 1:
                    Bj = Bj + c * U[i - 1]
            A_blocks.append(Aj)
            B_blocks.append(Bj)

        b1 = torch.zeros_like(u)
        b2 = torch.zeros_like(u)
        for j in range(self.J - 1, -1, -1):
            b0 = A_blocks[j] + 2.0 * v_cheb * b1 - b2
            b2 = b1
            b1 = b0
        ST = b0 - v_cheb * b2

        b1 = torch.zeros_like(u)
        b2 = torch.zeros_like(u)
        for l in range(self.J - 2, -1, -1):
            b0 = B_blocks[l + 1] + 2.0 * v_cheb * b1 - b2
            b2 = b1
            b1 = b0
        SU = b0 if self.J >= 2 else torch.zeros_like(u)

        factor = (1.0 - u * u) * (U6 if self.m > 6 else U5)
        return ST - factor * SU


# ---- LayerNorm with BSGS invsqrt ----
class ApproxLayerNormBSGS(nn.Module):
    def __init__(self, orig, var_min, var_max, coef_np):
        super().__init__()
        self.weight = nn.Parameter(orig.weight.detach().clone())
        self.bias = nn.Parameter(orig.bias.detach().clone())
        self.eps = orig.eps
        self.var_min = float(var_min)
        self.var_max = float(var_max)
        self.poly = BSGSChebPoly(coef_np, var_min, var_max, INV_SQRT_BSGS_M)

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True) + self.eps
        invsqrt = self.poly(var)
        return (x - mean) * invsqrt * self.weight + self.bias


# ---- attention: fixed shift, no row max ----
TRACKER = None


def set_tracker(tracker):
    global TRACKER
    TRACKER = tracker


def t24_attention_forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    if scaling is None:
        scaling = query.size(-1) ** -0.5
    scores = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is None:
        valid_full = torch.ones_like(scores, dtype=torch.bool)
    else:
        valid_full = torch.broadcast_to(attention_mask > -1e4, scores.shape)
    if TRACKER is not None:
        TRACKER.update(f"attention_logits_layer{module.layer_idx}", scores, valid_full)
    if getattr(module, "_use_fixed_shift_attn", True):
        scores_c = torch.clamp(scores, ATTN_FIXED_SHIFT - ATTN_R, ATTN_FIXED_SHIFT)
        z = scores_c - ATTN_FIXED_SHIFT
        e = (1.0 + z / ATTN_R) ** 2
        probs = torch.where(valid_full, e, torch.zeros_like(e)) * (1.0 / ATTN_SCALE_DENOM)
    else:
        masked_scores = scores + attention_mask if attention_mask is not None else scores
        probs = nn.functional.softmax(masked_scores, dim=-1)
    probs = nn.functional.dropout(probs, p=dropout, training=module.training)
    out = torch.matmul(probs, value).transpose(1, 2).contiguous()
    return out, probs


mb.ALL_ATTENTION_FUNCTIONS.register("t24_eager", t24_attention_forward)


def load_base_model(model_name="prajjwal1/bert-tiny"):
    model, tok = t22.load_base_model(model_name)
    for mod in model.modules():
        if hasattr(mod, "config"):
            mod.config._attn_implementation = "t24_eager"
    for mod in model.modules():
        if isinstance(mod, mb.BertSelfAttention):
            mod._use_fixed_shift_attn = True
    return model, tok


# ---- calibration ----
def calibrate_ranges(model_name="prajjwal1/bert-tiny", max_len=32, val_batch=128):
    model, tok = load_base_model(model_name)
    _, val_ds, text_col = load_sst2()
    val_loader = make_loader(val_ds, tok, text_col, max_len, val_batch, False, 42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    tracker = t22.RangeTracker()
    t22.set_tracker(tracker)
    set_tracker(tracker)
    handles = t22.register_range_hooks(model, is_approx=False)
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            model(**batch)
    for h in handles:
        h.remove()
    t22.set_tracker(None)
    set_tracker(None)
    return dict(tracker.ranges), tok


def gelu_interval_A(cal_ranges):
    max_abs = max(max(abs(v[0]), abs(v[1])) for k, v in cal_ranges.items()
                  if k.startswith("gelu_layer"))
    return float(max(16.0, math.ceil(1.25 * max_abs / 2.0) * 2.0))


def layernorm_specs(cal_ranges):
    specs = {}
    for key, (vmin, vmax) in cal_ranges.items():
        if not key.startswith("layernorm_var_"):
            continue
        name = key[len("layernorm_var_"):]
        vmin_int = max(LN_VAR_MIN_FACTOR * vmin, 1e-8)
        vmax_int = LN_VAR_MAX_FACTOR * vmax
        init = LN_INIT_ALPHA / math.sqrt(vmax_int)
        # use chebyshev fit
        from numpy.polynomial import chebyshev as npcheb
        n = INV_SQRT_DEGREE + 1
        kk = np.arange(n)
        u_nodes = np.cos(np.pi * (kk + 0.5) / n)
        v_nodes = 0.5 * (vmin_int + vmax_int) + 0.5 * (vmax_int - vmin_int) * u_nodes
        y_nodes = 1.0 / np.sqrt(v_nodes)
        coef = npcheb.chebfit(u_nodes, y_nodes, INV_SQRT_DEGREE)
        specs[name] = {
            "var_min_cal": vmin,
            "var_max_cal": vmax,
            "var_min_interval": vmin_int,
            "var_max_interval": vmax_int,
            "init_guess": init,
            "inv_sqrt_coef": [float(x) for x in coef],
        }
    return specs


def replace_layernorms(module, specs, prefix=""):
    for child_name, child in list(module.named_children()):
        full_name = f"{prefix}.{child_name}" if prefix else child_name
        if isinstance(child, nn.LayerNorm):
            if full_name not in specs:
                raise KeyError(f"missing LayerNorm calibration spec for {full_name}")
            sp = specs[full_name]
            setattr(module, child_name,
                    ApproxLayerNormBSGS(child, sp["var_min_interval"], sp["var_max_interval"],
                                       np.array(sp["inv_sqrt_coef"], dtype=np.float64)))
        else:
            replace_layernorms(child, specs, full_name)


def build_model(cal_ranges, model_name, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model, tok = load_base_model(model_name)
    A = gelu_interval_A(cal_ranges)
    cheb = t22.fit_gelu_cheb(A)
    for layer in model.bert.encoder.layer:
        layer.intermediate.intermediate_act_fn = t23.PolyGELUBSGS(A, GELU_DEGREE, cheb, GELU_BSGS_M)
    specs = layernorm_specs(cal_ranges)
    replace_layernorms(model, specs)
    return model, tok, A, cheb, specs


def run_selftests(A, cheb, ln_specs):
    x = torch.linspace(-A, A, 4001)
    gelu_mod = t23.PolyGELUBSGS(A, GELU_DEGREE, cheb, GELU_BSGS_M)
    g_err = float((gelu_mod(x) - torch.nn.functional.gelu(x, approximate="none")).abs().max().item())

    # square attention fixed shift selftest
    torch.manual_seed(7)
    B, H, S, D = 2, 2, 5, 4
    q = torch.randn(B, H, S, D)
    k = torch.randn(B, H, S, D)
    v = torch.randn(B, H, S, D)
    mask = torch.zeros(B, 1, 1, S)
    mask[0, :, :, 3:] = -10000.0
    scores = torch.matmul(q, k.transpose(2, 3)) * (D ** -0.5)
    # clip to fixed range then shift
    sc = torch.clamp(scores, ATTN_FIXED_SHIFT - ATTN_R, ATTN_FIXED_SHIFT)
    z = sc - ATTN_FIXED_SHIFT
    ref_probs = torch.where(mask > -1e4, (1.0 + z / ATTN_R) ** 2, torch.zeros_like(scores)) * (1.0 / ATTN_SCALE_DENOM)
    # use forward
    class Dummy:
        layer_idx = 0
        _use_fixed_shift_attn = True
        training = False
    out, probs = t24_attention_forward(Dummy(), q, k, v, mask, scaling=D ** -0.5, dropout=0.0)
    # recompute expected out
    ref_out = torch.matmul(ref_probs, v).transpose(1, 2).contiguous()
    a_err = max(float((out - ref_out).abs().max().item()), float((probs - ref_probs).abs().max().item()))

    # LayerNorm BSGS invsqrt over intervals
    ln_err = 0.0
    worst = ""
    for name, sp in ln_specs.items():
        orig = nn.LayerNorm(128)
        mod = ApproxLayerNormBSGS(orig, sp["var_min_interval"], sp["var_max_interval"],
                                  np.array(sp["inv_sqrt_coef"], dtype=np.float64))
        for target_var in [sp["var_min_interval"],
                           0.5 * (sp["var_min_interval"] + sp["var_max_interval"]),
                           sp["var_max_interval"]]:
            torch.manual_seed(11)
            zt = torch.randn(2, 128)
            zt = zt - zt.mean(dim=-1, keepdim=True)
            zt = zt / zt.pow(2).mean(dim=-1, keepdim=True).sqrt() * math.sqrt(target_var)
            err = float((mod(zt) - orig(zt)).abs().max().item())
            if err > ln_err:
                ln_err = err
                worst = name
    print(f"T24_SELFTEST gelu_bsgs_max_abs_err={g_err:.3e} fixed_shift_attn_max_abs_err={a_err:.3e} "
          f"layernorm_bsgs_max_abs_err={ln_err:.3e} worst={worst}", flush=True)
    return g_err, a_err, ln_err, worst


def measure_ranges(model, loader, device, is_approx):
    tracker = t22.RangeTracker()
    t22.set_tracker(tracker)
    set_tracker(tracker)
    handles = t22.register_range_hooks(model, is_approx)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            model(**batch)
    for h in handles:
        h.remove()
    t22.set_tracker(None)
    set_tracker(None)
    return dict(tracker.ranges)


def calibrate_both_splits(model_name, max_len):
    """Return val calibration ranges plus train/val attention range check."""
    model, tok = load_base_model(model_name)
    train_ds, val_ds, text_col = load_sst2()
    train_loader = make_loader(train_ds, tok, text_col, max_len, 64, False, 42)
    val_loader = make_loader(val_ds, tok, text_col, max_len, 128, False, 42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    def run(loader):
        tracker = t22.RangeTracker()
        t22.set_tracker(tracker)
        set_tracker(tracker)
        handles = t22.register_range_hooks(model, is_approx=False)
        model.eval()
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                model(**batch)
        for h in handles:
            h.remove()
        t22.set_tracker(None)
        set_tracker(None)
        return dict(tracker.ranges)

    train_ranges = run(train_loader)
    val_ranges = run(val_loader)
    return train_ranges, val_ranges, tok


def margin_check(train_ranges, val_ranges, A, specs):
    # attention logits span <= 0.8 * R
    checks = {}
    for split, rng in (("train", train_ranges), ("val", val_ranges)):
        spans = {}
        for k, v in rng.items():
            if k.startswith("attention_logits_layer"):
                spans[k] = v[1] - v[0]
        checks[f"{split}_attention_span_ok"] = all(s <= 0.8 * ATTN_R for s in spans.values())
        checks[f"{split}_attention_spans"] = spans
        # gelu within 0.8*A
        gelu_ok = all(max(abs(v[0]), abs(v[1])) <= 0.8 * A for k, v in rng.items()
                      if k.startswith("gelu_layer"))
        checks[f"{split}_gelu_margin_ok"] = bool(gelu_ok)
        # ln variance within intervals with 20% headroom
        # multiplicative headroom from 0.75/1.5 factors gives >=25% margin
        ln_ok = True
        for name, sp in specs.items():
            k = f"layernorm_var_{name}"
            if k in rng:
                v = rng[k]
                if not (sp["var_min_interval"] <= v[0] and v[1] <= sp["var_max_interval"]):
                    ln_ok = False
        checks[f"{split}_layernorm_margin_ok"] = bool(ln_ok)
    return checks


def append_jsonl(rec, path="results/raw/t2_4.jsonl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def load_baseline_acc():
    try:
        with open("results/raw/t2_1.jsonl") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        for r in rows:
            if r.get("task") == "T2.1" and r.get("max_seq_len") == 32:
                return float(r["value"])
    except Exception:
        pass
    return None


def config_record(A, g_err, a_err, ln_err, worst_ln, specs, n_layers, cal_ranges,
                  train_ranges, val_ranges, margin_checks):
    one = per_layer_depth()
    total = total_depth()
    return {
        "git_commit": git_commit(),
        "milestone": "M2",
        "task": "T2.4",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cuda": torch.version.cuda,
        "library": f"PyTorch {torch.__version__}, transformers {__import__('transformers').__version__}",
        "model": "prajjwal1/bert-tiny",
        "metric": "fixed_shift_approx_config",
        "n_layers": n_layers,
        "gelu": {
            "method": "Chebyshev polynomial, baby-step giant-step (BSGS) in Chebyshev basis",
            "interval": [-A, A],
            "degree": GELU_DEGREE,
            "bsgs_m": GELU_BSGS_M,
            "bsgs_J": GELU_BSGS_J,
            "bsgs_baby_depth": GELU_BSGS_BABY_DEPTH,
            "depth": gelu_bsgs_depth(),
            "depth_formula": "ceil(log2(m)) + (J-1)",
            "selftest_max_abs_err": g_err,
        },
        "attention": {
            "method": "fixed-shift square attention: clip logits to [S-R,S], z = scores - S (constant), weights = (1+z/R)^2 / max_seq_len; no row-max, no exp, no reciprocal",
            "shift_S": ATTN_FIXED_SHIFT,
            "range_R": ATTN_R,
            "scale_denom": ATTN_SCALE_DENOM,
            "clip_during_training": True,
            "depth": attn_fixed_depth(),
            "depth_formula": "1 (one ciphertext squaring of (R+z)); constant scalings folded into weights",
            "selftest_max_abs_err": a_err,
        },
        "layernorm": {
            "method": "variance square + single BSGS Chebyshev polynomial for 1/sqrt(v) + normalise",
            "inv_sqrt_degree": INV_SQRT_DEGREE,
            "inv_sqrt_bsgs_m": INV_SQRT_BSGS_M,
            "inv_sqrt_bsgs_J": INV_SQRT_BSGS_J,
            "inv_sqrt_depth": invsqrt_bsgs_depth(),
            "depth": layernorm_depth(),
            "depth_formula": "1 (mean scale) + 1 (variance) + invsqrt_depth + 1 (normalise); weight multiply folded into next linear layer",
            "var_interval_rule": "per-module calibration variance scaled to [0.75*var_min, 1.5*var_max]",
            "per_module_specs": specs,
            "selftest_max_abs_err": ln_err,
            "selftest_worst_module": worst_ln,
        },
        "depth_per_layer": one,
        "total_depth": total,
        "depth_per_layer_formula": "2*layernorm_depth + gelu_depth + attention_depth",
        "calibration_source": "measured on SST-2 validation with fixed-shift attention active and exact GELU/LayerNorm",
        "calibration_ranges": cal_ranges,
        "train_ranges": train_ranges,
        "val_ranges": val_ranges,
        "margin_checks": margin_checks,
        "n_runs": 1,
        "notes": "plaintext PyTorch fixed-shift variant; calibration ranges measured on SST-2 train and validation",
    }


def train_one(args):
    train_ranges, val_ranges, tok = calibrate_both_splits(args.model, args.max_len)
    # use val ranges for calibration (consistent with prior tasks)
    cal_ranges = val_ranges
    # filter cal_ranges to include gelu/ln/attention (already all)
    model, tok2, A, cheb, specs = build_model(cal_ranges, args.model, args.seed)
    tok = tok2
    n_layers = len(model.bert.encoder.layer)
    g_err, a_err, ln_err, worst_ln = run_selftests(A, cheb, specs)

    margin_checks = margin_check(train_ranges, val_ranges, A, specs)

    if args.write_config:
        append_jsonl(config_record(A, g_err, a_err, ln_err, worst_ln, specs, n_layers,
                                   cal_ranges, train_ranges, val_ranges, margin_checks), args.out)

    if args.config_only:
        return

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_ds, val_ds, text_col = load_sst2()
    train_loader = make_loader(train_ds, tok, text_col, args.max_len, args.batch_size, True, args.seed)
    val_loader = make_loader(val_ds, tok, text_col, args.max_len, args.batch_size, False, args.seed)
    model = model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * args.epochs)
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.0, total_iters=total_steps)

    best_val = -1.0
    best_state = None
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        seen = 0
        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            out = model(**batch)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item() * batch["labels"].size(0)
            seen += batch["labels"].size(0)
            if step % 200 == 0:
                print(f"seed {args.seed} epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss {running/seen:.4f}", flush=True)
        val_acc, val_loss = evaluate(model, val_loader, device)
        print(f"seed {args.seed} epoch {epoch} done train_loss {running/seen:.4f} "
              f"val_acc {val_acc:.4f} val_loss {val_loss:.4f} elapsed_s {time.time()-t0:.1f}", flush=True)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    val_acc, val_loss = evaluate(model, val_loader, device)
    elapsed = time.time() - t0

    # post-train ranges
    final_ranges = measure_ranges(model, val_loader, device, is_approx=True)

    baseline_acc = load_baseline_acc()
    one_depth = per_layer_depth()
    total_d = total_depth()
    print(f"T24_RESULT model={args.model} max_len={args.max_len} seed={args.seed} epochs={args.epochs} "
          f"lr={args.lr} batch={args.batch_size} best_val_acc={val_acc:.4f} val_loss={val_loss:.4f} "
          f"elapsed_s={elapsed:.1f} depth_per_layer={one_depth} total_depth={total_d}", flush=True)

    cov_gelu = all(-A <= v[0] and v[1] <= A for k, v in final_ranges.items()
                   if k.startswith("gelu_layer"))
    cov_ln = True
    ln_coverage = {}
    for name, sp in specs.items():
        k = f"layernorm_var_{name}"
        if k in final_ranges:
            v = final_ranges[k]
            ok = sp["var_min_interval"] <= v[0] and v[1] <= sp["var_max_interval"]
            ln_coverage[name] = {"min": v[0], "max": v[1],
                                 "interval": [sp["var_min_interval"], sp["var_max_interval"]],
                                 "within": bool(ok)}
            cov_ln = cov_ln and ok
    cov_attn = all(v[1] - v[0] <= ATTN_R for k, v in final_ranges.items()
                   if k.startswith("attention_logits_layer"))

    rec = {
        "git_commit": git_commit(),
        "milestone": "M2",
        "task": "T2.4",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cuda": torch.version.cuda,
        "library": f"PyTorch {torch.__version__}, transformers {__import__('transformers').__version__}",
        "model": args.model,
        "dataset": "sst2",
        "max_seq_len": args.max_len,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "metric": "approx_val_accuracy",
        "value": val_acc,
        "val_loss": val_loss,
        "baseline_val_accuracy": baseline_acc,
        "delta_vs_baseline": (val_acc - baseline_acc) if baseline_acc is not None else None,
        "n_runs": 1,
        "elapsed_s": elapsed,
        "approx_params": {
            "gelu_interval_A": A,
            "gelu_degree": GELU_DEGREE,
            "gelu_bsgs_m": GELU_BSGS_M,
            "gelu_bsgs_J": GELU_BSGS_J,
            "gelu_depth": gelu_bsgs_depth(),
            "attention_method": "fixed_shift_square",
            "attention_shift_S": ATTN_FIXED_SHIFT,
            "attention_range_R": ATTN_R,
            "attention_scale_denom": ATTN_SCALE_DENOM,
            "attention_depth": attn_fixed_depth(),
            "layernorm_inv_sqrt_degree": INV_SQRT_DEGREE,
            "layernorm_inv_sqrt_bsgs_m": INV_SQRT_BSGS_M,
            "layernorm_inv_sqrt_bsgs_J": INV_SQRT_BSGS_J,
            "layernorm_inv_sqrt_depth": invsqrt_bsgs_depth(),
            "layernorm_var_min_factor": LN_VAR_MIN_FACTOR,
            "layernorm_var_max_factor": LN_VAR_MAX_FACTOR,
            "layernorm_init_alpha": LN_INIT_ALPHA,
            "layernorm_depth": layernorm_depth(),
            "depth_per_layer": one_depth,
            "total_depth": total_d,
        },
        "post_train_ranges": final_ranges,
        "range_coverage": {
            "gelu_within_interval": bool(cov_gelu),
            "layernorm_var_within_interval": bool(cov_ln),
            "layernorm_var_details": ln_coverage,
            "attention_logits_within_R": bool(cov_attn),
        },
        "notes": "fine-tuned with BSGS GELU, fixed-shift square attention and BSGS invsqrt LayerNorm active in forward pass; "
                 "best checkpoint by val accuracy; post_train_ranges measured on validation split",
    }
    append_jsonl(rec, args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="prajjwal1/bert-tiny")
    ap.add_argument("--max-len", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/raw/t2_4.jsonl")
    ap.add_argument("--write-config", action="store_true")
    ap.add_argument("--config-only", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    train_one(args)
