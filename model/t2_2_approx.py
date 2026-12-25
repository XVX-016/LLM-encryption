"""T2.2: FHE-friendly approximations for GELU, softmax, LayerNorm (plaintext PyTorch).

Depth formulas are shown in the helper functions below.  All depth numbers are
multiplicative-depth counts for the approximation circuit; additions, plaintext
scalings and rotations are free in this accounting.

  GELU: Chebyshev polynomial on [-A, A], degree 48, evaluated by Clenshaw.
        depth = degree (one ciphertext multiplication per recurrence step).

  Softmax: shifted logits z in [-R, 0]; exp(z) = P(z / 2^k)^(2^k), where P is
        a degree-6 polynomial in the normalised variable evaluated by
        Paterson-Stockmeyer (PS), then k=5 squarings.  The normalisation
        1/sum uses 7 Newton iterations starting from a plaintext constant.
        effective degree = 6 * 2^5 = 192.
        depth = ps_depth(6) + 5 + 2*(7-1) + 1 = 4 + 5 + 12 + 1 = 22.

  LayerNorm: mean and variance (one squaring), inverse square root by 8 Newton
        iterations (effective polynomial degree 2^8-1=255 in variance), then
        one multiply by the centred input.
        depth = 1 (variance) + 3*(8-1) (Newton steps) + 1 (normalise) = 23.
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from numpy.polynomial import chebyshev as npcheb
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer
from huggingface_hub import hf_hub_download
import transformers.models.bert.modeling_bert as mb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t2_1_baseline import load_sst2, make_loader, evaluate, git_commit

# ---- Approximation constants and depth formulas ----
GELU_DEGREE = 48
GELU_DEFAULT_A = 16.0
SOFTMAX_R = 40.0
EXP_BASE_DEGREE = 6
EXP_SQUARINGS = 5
SOFTMAX_RECIP_INIT = 0.06
SOFTMAX_RECIP_ITERS = 7
SOFTMAX_MAX_SUM = 32.0  # max sequence length used in this study
LN_INV_SQRT_ITERS = 8
LN_RMAX = 2.0
LN_VAR_MIN_FACTOR = 0.5
LN_VAR_MAX_FACTOR = 2.0

EXP_M = math.ceil(math.sqrt(EXP_BASE_DEGREE + 1))


def poly_depth_ps(deg):
    """Paterson-Stockmeyer depth: m-1 precompute + J-1 block Horner multiplies."""
    if deg <= 0:
        return 0
    m = math.ceil(math.sqrt(deg + 1))
    J = math.ceil((deg + 1) / m)
    return (m - 1) + (J - 1)


def gelu_depth():
    # Clenshaw recurrence: b_k = 2u*b_{k+1} - b_{k+2} + c_k; one mult by u per step.
    return GELU_DEGREE


def exp_poly_depth():
    return poly_depth_ps(EXP_BASE_DEGREE) + EXP_SQUARINGS


def exp_effective_degree():
    return EXP_BASE_DEGREE * (2 ** EXP_SQUARINGS)


def softmax_depth():
    # exp depth + linear Newton init + 2 per later reciprocal Newton step + final multiply
    return exp_poly_depth() + 2 * (SOFTMAX_RECIP_ITERS - 1) + 1


def layernorm_effective_degree():
    # Newton inverse-sqrt iterate starting from a constant has degree 2^n - 1 in variance.
    return (2 ** LN_INV_SQRT_ITERS) - 1


def layernorm_depth():
    # variance square + (n-1) later Newton iterations at 3 levels each + final normalise
    return 1 + 3 * (LN_INV_SQRT_ITERS - 1) + 1


# ---- Polynomial fitting (plaintext, NumPy) ----
def gelu_np(x):
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def fit_gelu_cheb(A):
    n = GELU_DEGREE + 1
    k = np.arange(n)
    u = np.cos(np.pi * (k + 0.5) / n)
    x = A * u
    y = gelu_np(x)
    return npcheb.chebfit(u, y, GELU_DEGREE)


def fit_exp_poly(R=SOFTMAX_R):
    # u in [-1,1] maps to z in [-R,0]; w = z / 2^EXP_SQUARINGS.
    n = EXP_BASE_DEGREE + 1
    k = np.arange(n)
    u = np.cos(np.pi * (k + 0.5) / n)
    w = (R / (2 ** (EXP_SQUARINGS + 1))) * (u - 1.0)
    y = np.exp(w)
    coef_c = npcheb.chebfit(u, y, EXP_BASE_DEGREE)
    return npcheb.cheb2poly(coef_c)


GELU_COEF_NP_DEFAULT = fit_gelu_cheb(GELU_DEFAULT_A)
EXP_COEF_NP = fit_exp_poly(SOFTMAX_R)
_EXP_COEF_TORCH_CACHE = {}


def exp_coef_torch(device, dtype):
    key = (str(device), str(dtype))
    if key not in _EXP_COEF_TORCH_CACHE:
        _EXP_COEF_TORCH_CACHE[key] = torch.tensor(EXP_COEF_NP, dtype=dtype, device=device)
    return _EXP_COEF_TORCH_CACHE[key]


# ---- Approximation building blocks ----
def eval_poly_ps(u, coeffs):
    """Evaluate sum coeffs[i] u^i with Paterson-Stockmeyer using m = EXP_M."""
    m = EXP_M
    powers = [torch.ones_like(u)]
    for _ in range(1, m):
        powers.append(powers[-1] * u)
    um = powers[-1] * u if m > 1 else u
    n = coeffs.shape[0]
    J = (n + m - 1) // m
    res = None
    for j in range(J - 1, -1, -1):
        block = torch.zeros_like(u)
        for i in range(m):
            idx = j * m + i
            if idx < n:
                block = block + coeffs[idx] * powers[i]
        res = block if res is None else res * um + block
    return res


def approx_exp_shifted(z):
    """exp(z) for z in [-SOFTMAX_R, 0] using range reduction and squaring."""
    u = 1.0 + (2.0 / SOFTMAX_R) * z
    coef = exp_coef_torch(z.device, z.dtype)
    p = eval_poly_ps(u, coef)
    for _ in range(EXP_SQUARINGS):
        p = p * p
    return p


def approx_reciprocal(s):
    y = torch.full_like(s, SOFTMAX_RECIP_INIT)
    for _ in range(SOFTMAX_RECIP_ITERS):
        y = y * (2.0 - s * y)
    return y


def approx_softmax_scores(scores, valid_full):
    masked_scores = scores.masked_fill(~valid_full, float("-inf"))
    row_max = masked_scores.max(dim=-1, keepdim=True).values
    z = scores - row_max
    z = torch.where(valid_full, z, torch.zeros_like(z))
    e = approx_exp_shifted(z)
    e = e * valid_full.to(e.dtype)
    denom = e.sum(dim=-1, keepdim=True)
    return e * approx_reciprocal(denom)


class PolyGELU(nn.Module):
    def __init__(self, A, degree, coef_np):
        super().__init__()
        self.A = float(A)
        self.degree = int(degree)
        self.register_buffer("coef", torch.tensor(coef_np, dtype=torch.float32))

    def forward(self, x):
        u = x / self.A
        c = self.coef
        b1 = torch.zeros_like(u)
        b2 = torch.zeros_like(u)
        for k in range(self.degree, 0, -1):
            b0 = 2.0 * u * b1 - b2 + c[k]
            b2 = b1
            b1 = b0
        return u * b1 - b2 + c[0]


class ApproxLayerNorm(nn.Module):
    def __init__(self, orig, var_min, var_max, init_guess, iters):
        super().__init__()
        self.weight = nn.Parameter(orig.weight.detach().clone())
        self.bias = nn.Parameter(orig.bias.detach().clone())
        self.eps = orig.eps
        self.var_min = float(var_min)
        self.var_max = float(var_max)
        self.init_guess = float(init_guess)
        self.iters = int(iters)

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True) + self.eps
        y = torch.full_like(var, self.init_guess)
        for _ in range(self.iters):
            y = 0.5 * y * (3.0 - var * y * y)
        return (x - mean) * y * self.weight + self.bias


# ---- Attention interface with exact/approx softmax and optional range tracking ----
class RangeTracker:
    def __init__(self):
        self.ranges = {}

    def update(self, key, tensor, mask=None):
        if mask is not None:
            vals = tensor[mask]
        else:
            vals = tensor
        if vals.numel() == 0:
            return
        v = vals.detach().float()
        mn = float(v.min().item())
        mx = float(v.max().item())
        if key not in self.ranges:
            self.ranges[key] = [mn, mx]
        else:
            self.ranges[key][0] = min(self.ranges[key][0], mn)
            self.ranges[key][1] = max(self.ranges[key][1], mx)


TRACKER = None


def set_tracker(tracker):
    global TRACKER
    TRACKER = tracker


def approx_attention_forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    if scaling is None:
        scaling = query.size(-1) ** -0.5
    scores = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is None:
        valid_full = torch.ones_like(scores, dtype=torch.bool)
    else:
        valid_full = torch.broadcast_to(attention_mask > -1e4, scores.shape)
    if TRACKER is not None:
        TRACKER.update(f"softmax_logits_layer{module.layer_idx}", scores, valid_full)
        masked_scores = scores.masked_fill(~valid_full, float("-inf"))
        row_max = masked_scores.max(dim=-1, keepdim=True).values
        TRACKER.update(f"softmax_shifted_layer{module.layer_idx}", scores - row_max, valid_full)
    if getattr(module, "_use_approx_softmax", False):
        probs = approx_softmax_scores(scores, valid_full)
    else:
        masked_scores = scores + attention_mask if attention_mask is not None else scores
        probs = nn.functional.softmax(masked_scores, dim=-1)
    probs = nn.functional.dropout(probs, p=dropout, training=module.training)
    out = torch.matmul(probs, value).transpose(1, 2).contiguous()
    return out, probs


mb.ALL_ATTENTION_FUNCTIONS.register("approx_eager", approx_attention_forward)


# ---- Model setup, range measurement and training ----
def load_base_model(model_name="prajjwal1/bert-tiny"):
    tok = BertTokenizer.from_pretrained(model_name)
    cfg_dict = json.load(open(hf_hub_download(model_name, "config.json")))
    cfg_dict["model_type"] = "bert"
    cfg_dict["num_labels"] = 2
    cfg = BertConfig.from_dict(cfg_dict)
    model = BertForSequenceClassification(cfg)
    sd = torch.load(hf_hub_download(model_name, "pytorch_model.bin"), map_location="cpu")
    model.load_state_dict(sd, strict=False)
    for mod in model.modules():
        if hasattr(mod, "config"):
            mod.config._attn_implementation = "approx_eager"
    return model, tok


def set_approx_softmax(model, flag):
    for mod in model.modules():
        if isinstance(mod, mb.BertSelfAttention):
            mod._use_approx_softmax = bool(flag)


def register_range_hooks(model, is_approx):
    handles = []
    for i, layer in enumerate(model.bert.encoder.layer):
        if is_approx:
            act = layer.intermediate.intermediate_act_fn

            def gelu_pre(m, inp, i=i):
                if TRACKER is not None:
                    TRACKER.update(f"gelu_layer{i}", inp[0])

            handles.append(act.register_forward_pre_hook(gelu_pre))
        else:
            def gelu_hook(m, inp, out, i=i):
                if TRACKER is not None:
                    TRACKER.update(f"gelu_layer{i}", out)

            handles.append(layer.intermediate.dense.register_forward_hook(gelu_hook))

    for name, mod in model.named_modules():
        if isinstance(mod, (nn.LayerNorm, ApproxLayerNorm)):
            def ln_pre(m, inp, name=name):
                if TRACKER is not None:
                    x = inp[0]
                    TRACKER.update(f"layernorm_input_{name}", x)
                    var = x.float().var(dim=-1, unbiased=False)
                    TRACKER.update(f"layernorm_var_{name}", var)

            handles.append(mod.register_forward_pre_hook(ln_pre))
    return handles


def measure_ranges(model, loader, device, is_approx):
    tracker = RangeTracker()
    set_tracker(tracker)
    handles = register_range_hooks(model, is_approx)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            model(**batch)
    for h in handles:
        h.remove()
    set_tracker(None)
    return tracker.ranges


def calibrate_ranges(model_name="prajjwal1/bert-tiny", max_len=32, val_batch=128):
    model, tok = load_base_model(model_name)
    set_approx_softmax(model, False)
    _, val_ds, text_col = load_sst2()
    val_loader = make_loader(val_ds, tok, text_col, max_len, val_batch, False, 42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    ranges = measure_ranges(model, val_loader, device, is_approx=False)
    return ranges


def gelu_interval_A(cal_ranges):
    max_abs = max(max(abs(v[0]), abs(v[1])) for k, v in cal_ranges.items() if k.startswith("gelu_layer"))
    A = max(GELU_DEFAULT_A, math.ceil(1.25 * max_abs / 2.0) * 2.0)
    return float(A)


def layernorm_specs(cal_ranges):
    specs = {}
    for key, (vmin, vmax) in cal_ranges.items():
        if not key.startswith("layernorm_var_"):
            continue
        name = key[len("layernorm_var_"):]
        vmin_int = max(LN_VAR_MIN_FACTOR * vmin, 1e-8)
        vmax_int = LN_VAR_MAX_FACTOR * vmax
        init = math.sqrt(LN_RMAX / vmax_int)
        specs[name] = {"var_min_cal": vmin, "var_max_cal": vmax,
                       "var_min_interval": vmin_int, "var_max_interval": vmax_int,
                       "init_guess": init}
    return specs


def replace_layernorms(module, specs, prefix=""):
    for child_name, child in list(module.named_children()):
        full_name = f"{prefix}.{child_name}" if prefix else child_name
        if isinstance(child, nn.LayerNorm):
            if full_name not in specs:
                raise KeyError(f"missing LayerNorm calibration spec for {full_name}")
            sp = specs[full_name]
            setattr(module, child_name,
                    ApproxLayerNorm(child, sp["var_min_interval"], sp["var_max_interval"],
                                    sp["init_guess"], LN_INV_SQRT_ITERS))
        else:
            replace_layernorms(child, specs, full_name)


def build_approx_model(cal_ranges, model_name, seed, max_len=32, val_batch=128):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model, tok = load_base_model(model_name)
    set_approx_softmax(model, True)
    A = gelu_interval_A(cal_ranges)
    coef = fit_gelu_cheb(A)
    for layer in model.bert.encoder.layer:
        layer.intermediate.intermediate_act_fn = PolyGELU(A, GELU_DEGREE, coef)
    specs = layernorm_specs(cal_ranges)
    replace_layernorms(model, specs)
    return model, tok, A, specs


def run_selftests(A, ln_specs):
    # GELU on dense grid over the approximation interval.
    x = torch.linspace(-A, A, 4001)
    gelu_mod = PolyGELU(A, GELU_DEGREE, fit_gelu_cheb(A))
    g_err = float((gelu_mod(x) - torch.nn.functional.gelu(x, approximate="none")).abs().max().item())

    # Softmax on realistic masked logits.
    torch.manual_seed(7)
    scores = torch.randn(2, 2, 4, 12, dtype=torch.float32) * 8.0
    valid = torch.ones(2, 1, 1, 12, dtype=torch.bool)
    valid[0, :, :, 9:] = False
    valid_full = torch.broadcast_to(valid, scores.shape)
    ref = torch.softmax(scores.masked_fill(~valid_full, float("-inf")), dim=-1)
    got = approx_softmax_scores(scores, valid_full.clone())
    s_err = float((got - ref).abs().max().item())

    # LayerNorm over all calibrated module intervals.
    ln_err = 0.0
    for name, sp in ln_specs.items():
        orig = nn.LayerNorm(128)
        mod = ApproxLayerNorm(orig, sp["var_min_interval"], sp["var_max_interval"],
                              sp["init_guess"], LN_INV_SQRT_ITERS)
        # test both interval ends plus the midpoint
        for target_var in [sp["var_min_interval"], 0.5 * (sp["var_min_interval"] + sp["var_max_interval"]),
                           sp["var_max_interval"]]:
            z = torch.randn(2, 128)
            z = z - z.mean(dim=-1, keepdim=True)
            z = z / z.pow(2).mean(dim=-1, keepdim=True).sqrt() * math.sqrt(target_var)
            ref_ln = orig(z)
            got_ln = mod(z)
            ln_err = max(ln_err, float((got_ln - ref_ln).abs().max().item()))
    print(f"SELFTEST gelu_max_abs_err={g_err:.3e} softmax_max_abs_err={s_err:.3e} "
          f"layernorm_max_abs_err={ln_err:.3e}", flush=True)
    return g_err, s_err, ln_err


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


def append_jsonl(rec, path="results/raw/t2_2.jsonl"):
    os.makedirs("results/raw", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def approx_config_record(A, g_err, s_err, ln_err, ln_specs):
    return {
        "git_commit": git_commit(),
        "milestone": "M2",
        "task": "T2.2",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cuda": torch.version.cuda,
        "library": f"PyTorch {torch.__version__}, transformers {__import__('transformers').__version__}",
        "model": "prajjwal1/bert-tiny",
        "metric": "approx_config",
        "gelu": {
            "method": "Chebyshev polynomial, Clenshaw evaluation",
            "interval": [-A, A],
            "degree": GELU_DEGREE,
            "depth": gelu_depth(),
            "depth_formula": "depth = degree (Clenshaw: one ciphertext multiply per recurrence step)",
            "selftest_max_abs_err": g_err,
        },
        "softmax": {
            "method": "range-reduced polynomial exp + Newton reciprocal",
            "shifted_logit_range": [-SOFTMAX_R, 0.0],
            "exp_base_degree": EXP_BASE_DEGREE,
            "exp_squarings": EXP_SQUARINGS,
            "exp_base_poly_depth_ps": poly_depth_ps(EXP_BASE_DEGREE),
            "exp_depth": exp_poly_depth(),
            "effective_degree": exp_effective_degree(),
            "recip_newton_iters": SOFTMAX_RECIP_ITERS,
            "recip_init": SOFTMAX_RECIP_INIT,
            "degree": exp_effective_degree(),
            "depth": softmax_depth(),
            "depth_formula": "ps_depth(exp_base_degree) + exp_squarings + 2*(recip_iters-1) + 1",
            "selftest_max_abs_err": s_err,
        },
        "layernorm": {
            "method": "variance square + Newton inverse-square-root iterations + normalise",
            "inv_sqrt_iters": LN_INV_SQRT_ITERS,
            "effective_degree_in_variance": layernorm_effective_degree(),
            "degree": layernorm_effective_degree(),
            "depth": layernorm_depth(),
            "depth_formula": "1 + 3*(inv_sqrt_iters-1) + 1",
            "var_interval_rule": "per-module calibration var range scaled to [0.5*var_min, 2.0*var_max]",
            "per_module_specs": ln_specs,
            "selftest_max_abs_err": ln_err,
        },
        "n_runs": 1,
        "notes": "plaintext PyTorch approximations; activation ranges measured on SST-2 validation split, max_len=32",
    }


def train_one(args):
    cal_ranges = calibrate_ranges(args.model, args.max_len)
    model, tok, A, ln_specs = build_approx_model(cal_ranges, args.model, args.seed,
                                                  args.max_len, 128)
    g_err, s_err, ln_err = run_selftests(A, ln_specs)
    if args.write_calibration:
        append_jsonl({
            "git_commit": git_commit(),
            "milestone": "M2",
            "task": "T2.2",
            "model": args.model,
            "dataset": "sst2",
            "max_seq_len": args.max_len,
            "metric": "activation_ranges_calibration",
            "split": "validation",
            "n_examples": 872,
            "ranges": cal_ranges,
            "n_runs": 1,
            "notes": "input ranges measured on pretrained BERT-Tiny before replacing activations; "
                     "layernorm_var_* is variance over hidden dimension; softmax ranges exclude masked keys",
        })
        append_jsonl(approx_config_record(A, g_err, s_err, ln_err, ln_specs))

    if args.calibrate_only:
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
    final_ranges = measure_ranges(model, val_loader, device, is_approx=True)
    baseline_acc = load_baseline_acc()
    print(f"RESULT model={args.model} max_len={args.max_len} seed={args.seed} epochs={args.epochs} "
          f"lr={args.lr} batch={args.batch_size} best_val_acc={val_acc:.4f} val_loss={val_loss:.4f} "
          f"elapsed_s={elapsed:.1f}", flush=True)

    rec = {
        "git_commit": git_commit(),
        "milestone": "M2",
        "task": "T2.2",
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
            "gelu_depth": gelu_depth(),
            "softmax_R": SOFTMAX_R,
            "softmax_exp_base_degree": EXP_BASE_DEGREE,
            "softmax_exp_squarings": EXP_SQUARINGS,
            "softmax_effective_degree": exp_effective_degree(),
            "softmax_recip_iters": SOFTMAX_RECIP_ITERS,
            "softmax_depth": softmax_depth(),
            "layernorm_inv_sqrt_iters": LN_INV_SQRT_ITERS,
            "layernorm_effective_degree": layernorm_effective_degree(),
            "layernorm_depth": layernorm_depth(),
        },
        "calibration_ranges": cal_ranges,
        "post_train_ranges": final_ranges,
        "range_coverage": {
            "gelu_within_interval": all(-A <= v[0] and v[1] <= A for k, v in final_ranges.items()
                                        if k.startswith("gelu_layer")),
            "softmax_shifted_within_R": all(v[0] >= -SOFTMAX_R for k, v in final_ranges.items()
                                            if k.startswith("softmax_shifted_layer")),
        },
        "notes": "fine-tuned with polynomial/iterative GELU, softmax and LayerNorm replacements; "
                 "best checkpoint by val accuracy; post_train_ranges measured on validation split",
    }
    append_jsonl(rec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="prajjwal1/bert-tiny")
    ap.add_argument("--max-len", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write-calibration", action="store_true")
    ap.add_argument("--calibrate-only", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    train_one(args)
