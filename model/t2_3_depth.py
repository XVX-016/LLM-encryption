"""T2.3: depth-efficient FHE-friendly BERT-Tiny (plaintext PyTorch).

Depth-efficient changes over T2.2:
  GELU: degree-48 Chebyshev polynomial evaluated with baby-step giant-step
        (BSGS) in the Chebyshev basis.  Blocks of m=7 coefficients use
        Chebyshev baby polynomials T_i, U_{i-1} (depth 3) and a Clenshaw
        giant step in v = T_7(u) over J=7 blocks (J-1=6 levels).
        depth = ceil(log2(m)) + (J-1) = 3 + 6 = 9.
        (T2.2 Clenshaw depth was 48.)
  Attention: square-based attention replaces softmax: for row-max-shifted
        logits z in [-R, 0], weights = (1 + z/R)^2 * valid / max_seq_len
        (one squaring; row-max shift, plaintext scaling and masking are free,
        same convention as T2.2 softmax).  It removes the exp polynomial and
        the reciprocal Newton iteration of T2.2 softmax.
        depth = 1.  (T2.2 softmax depth was 22.)
  LayerNorm: Newton inverse-square-root iterations reduced from 8 to 6 using
        the measured per-module variance ranges.  Per-module interval is
        [0.75*var_min_cal, 1.5*var_max_cal]; the initial guess is chosen as
        y0 = 1.57 / sqrt(var_max_interval), near the best balance over the
        measured interval.
        depth = 1 (variance) + 3*(iters-1) + 1 (normalise) = 1 + 15 + 1 = 17.
        (T2.2 8-iteration depth was 23.)

Per-layer depth = 2*LayerNorm + GELU + attention = 2*17 + 9 + 1 = 44.
Total depth = 2 encoder layers * 44 = 88.  (T2.2: per-layer 116, total 232.)
"""

import argparse
from functools import cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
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

# ---- T2.3 constants and depth formulas ----
GELU_DEGREE = 48
GELU_BSGS_M = 7
GELU_BSGS_J = math.ceil((GELU_DEGREE + 1) / GELU_BSGS_M)
GELU_BSGS_BABY_DEPTH = math.ceil(math.log2(GELU_BSGS_M))

ATTN_R = 32.0  # shifted logit range R; z = scores - row_max in [-R, 0]
ATTN_SCALE_DENOM = 32.0  # max_seq_len; plaintext constant scaling is free

LN_INV_SQRT_ITERS = 6
LN_VAR_MIN_FACTOR = 0.75
LN_VAR_MAX_FACTOR = 1.5
LN_INIT_ALPHA = 1.57


@cache
def _calculator():
    # Build lazily so importing the PyTorch modules needs no compiler.
    directory = TemporaryDirectory()
    binary = Path(directory.name) / ("approx.exe" if os.name == "nt" else "approx")
    source = Path(__file__).with_name("approximation.cpp")
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-ffp-contract=off",
                    str(source), "-o", str(binary)], check=True)
    return binary, directory


def calculate(command, header, rows=()):
    binary, _ = _calculator()
    data = "\n".join(" ".join(map(str, row)) for row in (header, *rows))
    output = subprocess.check_output([binary, command], input=data, text=True)
    return [json.loads(line) for line in output.splitlines()]


@cache
def _depth(layers=1):
    return calculate("depth", [layers, GELU_DEGREE, GELU_BSGS_M, 0, LN_INV_SQRT_ITERS])[0]


def gelu_bsgs_depth():
    return _depth()["gelu"]


def attn_square_depth():
    return _depth()["attention"]


def layernorm_depth():
    return _depth()["layernorm"]


def per_layer_depth(n_layers):
    depth = _depth(n_layers)
    return depth["layer"], depth["total"]


# ---- BSGS Chebyshev GELU ----
class PolyGELUBSGS(nn.Module):
    """Evaluate sum_k a_k T_k(u) with BSGS Chebyshev decomposition."""

    def __init__(self, A, degree, coef_np, m=GELU_BSGS_M):
        super().__init__()
        self.A = float(A)
        self.degree = int(degree)
        self.m = int(m)
        J = math.ceil((self.degree + 1) / self.m)
        a_pad = np.zeros((J, self.m), dtype=np.float64)
        a_pad.reshape(-1)[: self.degree + 1] = coef_np
        self.J = J
        self.register_buffer("a_pad", torch.tensor(a_pad, dtype=torch.float32))

    def forward(self, x):
        u = x / self.A
        return self.evaluate_normalized(u)

    def evaluate_normalized(self, u):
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
        # baby depth for m=7: T2/T4 depth 1, T3 depth 2, T5/T6 depth 3.
        U0 = torch.ones_like(u)
        U1 = 2.0 * u
        U2 = 2.0 * u * U1 - U0
        U3 = 2.0 * u * U2 - U1
        U4 = U2 * U2 - U1 * U1
        U5 = U3 * U2 - U2 * U1
        U6 = U3 * U3 - U2 * U2
        U = [U0, U1, U2, U3, U4, U5, U6]
        v = 2.0 * T3 * T4 - T1  # T_7(u), depth 3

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

        # S_T = sum_j A_j T_j(v) by Clenshaw in v (J-1 multiplications)
        b1 = torch.zeros_like(u)
        b2 = torch.zeros_like(u)
        for j in range(self.J - 1, -1, -1):
            b0 = A_blocks[j] + 2.0 * v * b1 - b2
            b2 = b1
            b1 = b0
        ST = b0 - v * b2

        # S_U = sum_{l=0}^{J-2} B_{l+1} U_l(v) by Clenshaw in v (J-2 multiplications)
        b1 = torch.zeros_like(u)
        b2 = torch.zeros_like(u)
        for l in range(self.J - 2, -1, -1):
            b0 = B_blocks[l + 1] + 2.0 * v * b1 - b2
            b2 = b1
            b1 = b0
        SU = b0 if self.J >= 2 else torch.zeros_like(u)

        factor = (1.0 - u * u) * U6  # U_{m-1}(u)
        return ST - factor * SU


# ---- Square-based attention ----
TRACKER = None


def set_tracker(tracker):
    global TRACKER
    TRACKER = tracker


def t23_attention_forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    if scaling is None:
        scaling = query.size(-1) ** -0.5
    scores = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is None:
        valid_full = torch.ones_like(scores, dtype=torch.bool)
    else:
        valid_full = torch.broadcast_to(attention_mask > -1e4, scores.shape)
    if TRACKER is not None:
        TRACKER.update(f"attention_logits_layer{module.layer_idx}", scores, valid_full)
    if getattr(module, "_use_square_attn", True):
        # square-based attention: shifted-linear squared; no exp, no reciprocal
        masked_scores = torch.where(valid_full, scores, torch.full_like(scores, float("-inf")))
        row_max = masked_scores.max(dim=-1, keepdim=True).values
        z = torch.where(valid_full, scores - row_max, torch.zeros_like(scores))
        e = (1.0 + z / ATTN_R) ** 2
        probs = torch.where(valid_full, e, torch.zeros_like(e)) * (1.0 / ATTN_SCALE_DENOM)
    else:
        masked_scores = scores + attention_mask if attention_mask is not None else scores
        probs = nn.functional.softmax(masked_scores, dim=-1)
    probs = nn.functional.dropout(probs, p=dropout, training=module.training)
    out = torch.matmul(probs, value).transpose(1, 2).contiguous()
    return out, probs


mb.ALL_ATTENTION_FUNCTIONS.register("t23_eager", t23_attention_forward)


def load_base_model(model_name="prajjwal1/bert-tiny"):
    model, tok = t22.load_base_model(model_name)
    for mod in model.modules():
        if hasattr(mod, "config"):
            mod.config._attn_implementation = "t23_eager"
    for mod in model.modules():
        if isinstance(mod, mb.BertSelfAttention):
            mod._use_square_attn = True
    return model, tok


# ---- Calibration ranges and approximation setup ----
def load_calibration_ranges(path="results/raw/t2_2.jsonl"):
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("metric") == "activation_ranges_calibration":
                return r["ranges"]
    raise RuntimeError(f"no activation_ranges_calibration record in {path}")


def gelu_interval_A(cal_ranges):
    bounds = [v for k, v in cal_ranges.items() if k.startswith("gelu_layer")]
    return float(calculate("gelu", [len(bounds)], bounds)[0])


def normalization_specs(cal_ranges, low, high, alpha, degree):
    layers = {k.removeprefix("layernorm_var_"): v for k, v in cal_ranges.items()
              if k.startswith("layernorm_var_")}
    count = degree + 1 if degree else 0
    nodes = np.cos(np.pi * (np.arange(count) + 0.5) / count) if count else []
    specs = calculate("norm", [low, high, alpha, count, len(layers), *nodes], layers.values())
    if degree:
        for spec in specs:
            samples = 1.0 / np.sqrt(spec.pop("variance_nodes"))
            spec["inv_sqrt_coef"] = np.polynomial.chebyshev.chebfit(nodes, samples, degree).tolist()
    return dict(zip(layers, specs, strict=True))


def layernorm_specs(cal_ranges):
    return normalization_specs(cal_ranges, LN_VAR_MIN_FACTOR, LN_VAR_MAX_FACTOR,
                               LN_INIT_ALPHA, 0)


def replace_layernorms(module, specs, prefix=""):
    for child_name, child in list(module.named_children()):
        full_name = f"{prefix}.{child_name}" if prefix else child_name
        if isinstance(child, nn.LayerNorm):
            if full_name not in specs:
                raise KeyError(f"missing LayerNorm calibration spec for {full_name}")
            sp = specs[full_name]
            setattr(module, child_name,
                    t22.ApproxLayerNorm(child, sp["var_min_interval"], sp["var_max_interval"],
                                        sp["init_guess"], LN_INV_SQRT_ITERS))
        else:
            replace_layernorms(child, specs, full_name)


def calibrate_ranges(model_name="prajjwal1/bert-tiny", max_len=32, val_batch=128):
    """Measure GELU-input and LayerNorm-input/var ranges on SST-2 validation
    with the square-based attention active and exact GELU/LayerNorm."""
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
    return dict(tracker.ranges)


def build_model(cal_ranges, model_name, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model, tok = load_base_model(model_name)
    A = gelu_interval_A(cal_ranges)
    cheb = t22.fit_gelu_cheb(A)  # degree GELU_DEGREE Chebyshev coefficients on u in [-1,1]
    for layer in model.bert.encoder.layer:
        layer.intermediate.intermediate_act_fn = PolyGELUBSGS(A, GELU_DEGREE, cheb, GELU_BSGS_M)
    specs = layernorm_specs(cal_ranges)
    replace_layernorms(model, specs)
    return model, tok, A, cheb, specs


def run_selftests(A, cheb, ln_specs):
    # GELU BSGS over [-A, A].
    x = torch.linspace(-A, A, 4001)
    gelu_mod = PolyGELUBSGS(A, GELU_DEGREE, cheb, GELU_BSGS_M)
    g_err = float((gelu_mod(x) - torch.nn.functional.gelu(x, approximate="none")).abs().max().item())

    # Square attention vs direct reference.
    torch.manual_seed(7)
    B, H, S, D = 2, 2, 5, 4
    q = torch.randn(B, H, S, D)
    k = torch.randn(B, H, S, D)
    v = torch.randn(B, H, S, D)
    mask = torch.zeros(B, 1, 1, S)
    mask[0, :, :, 3:] = -10000.0
    scores = torch.matmul(q, k.transpose(2, 3)) * (D ** -0.5)
    valid = mask > -1e4
    masked_scores = torch.where(valid, scores, torch.full_like(scores, float("-inf")))
    row_max = masked_scores.max(dim=-1, keepdim=True).values
    z = torch.where(valid, scores - row_max, torch.zeros_like(scores))
    ref_probs = torch.where(valid, (1.0 + z / ATTN_R) ** 2, torch.zeros_like(scores)) * (1.0 / ATTN_SCALE_DENOM)
    ref_out = torch.matmul(ref_probs, v).transpose(1, 2).contiguous()

    class Dummy:
        layer_idx = 0
        _use_square_attn = True
        training = False

    out, probs = t23_attention_forward(Dummy(), q, k, v, mask, scaling=D ** -0.5, dropout=0.0)
    a_err = max(float((out - ref_out).abs().max().item()), float((probs - ref_probs).abs().max().item()))

    # LayerNorm with 6 Newton iterations over every calibrated module interval.
    ln_err = 0.0
    worst_name = ""
    for name, sp in ln_specs.items():
        orig = nn.LayerNorm(128)
        mod = t22.ApproxLayerNorm(orig, sp["var_min_interval"], sp["var_max_interval"],
                                  sp["init_guess"], LN_INV_SQRT_ITERS)
        for target_var in [sp["var_min_interval"],
                           0.5 * (sp["var_min_interval"] + sp["var_max_interval"]),
                           sp["var_max_interval"]]:
            torch.manual_seed(11)
            z = torch.randn(2, 128)
            z = z - z.mean(dim=-1, keepdim=True)
            z = z / z.pow(2).mean(dim=-1, keepdim=True).sqrt() * math.sqrt(target_var)
            err = float((mod(z) - orig(z)).abs().max().item())
            if err > ln_err:
                ln_err = err
                worst_name = name
    print(f"T23_SELFTEST gelu_bsgs_max_abs_err={g_err:.3e} square_attn_max_abs_err={a_err:.3e} "
          f"layernorm_max_abs_err={ln_err:.3e} worst={worst_name}", flush=True)
    return g_err, a_err, ln_err, worst_name


def append_jsonl(rec, path="results/raw/t2_3.jsonl"):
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


def t22_depth_reference():
    return {
        "gelu_depth": t22.gelu_depth(),
        "softmax_depth": t22.softmax_depth(),
        "layernorm_depth": t22.layernorm_depth(),
        "depth_per_layer": 2 * t22.layernorm_depth() + t22.gelu_depth() + t22.softmax_depth(),
        "total_depth": 2 * (2 * t22.layernorm_depth() + t22.gelu_depth() + t22.softmax_depth()),
    }


def config_record(A, g_err, a_err, ln_err, worst_ln, ln_specs, n_layers, cal_source, cal_ranges):
    one, total = per_layer_depth(n_layers)
    return {
        "git_commit": git_commit(),
        "milestone": "M2",
        "task": "T2.3",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cuda": torch.version.cuda,
        "library": f"PyTorch {torch.__version__}, transformers {__import__('transformers').__version__}",
        "model": "prajjwal1/bert-tiny",
        "metric": "depth_efficient_approx_config",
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
        "softmax": {
            "method": "square-based attention on row-max-shifted logits: weights = (1 + z/R)^2 * valid / max_seq_len; no exp, no reciprocal",
            "shifted_range_R": ATTN_R,
            "scale_denom": ATTN_SCALE_DENOM,
            "depth": attn_square_depth(),
            "depth_formula": "1 (one ciphertext squaring of shifted logits)",
            "selftest_max_abs_err": a_err,
        },
        "layernorm": {
            "method": "variance square + Newton inverse-square-root iterations + normalise",
            "inv_sqrt_iters": LN_INV_SQRT_ITERS,
            "var_interval_rule": "per-module calibration variance scaled to [0.75*var_min, 1.5*var_max]",
            "init_guess_rule": "y0 = 1.57 / sqrt(var_max_interval)",
            "depth": layernorm_depth(),
            "depth_formula": "1 + 3*(inv_sqrt_iters-1) + 1",
            "per_module_specs": ln_specs,
            "selftest_max_abs_err": ln_err,
            "selftest_worst_module": worst_ln,
        },
        "depth_per_layer": one,
        "total_depth": total,
        "depth_per_layer_formula": "2*layernorm_depth + gelu_depth + attention_depth",
        "t2_2_reference_depth": t22_depth_reference(),
        "calibration_source": cal_source,
        "calibration_ranges": cal_ranges,
        "n_runs": 1,
        "notes": "plaintext PyTorch depth-efficient variant; calibration ranges measured on SST-2 validation with square-based attention active and exact GELU/LayerNorm",
    }


def train_one(args):
    cal_source = f"measured on SST-2 validation with square-based attention active (model={args.model}, max_len={args.max_len}, seed 42 loader)"
    cal_ranges = calibrate_ranges(args.model, args.max_len)
    model, tok, A, cheb, specs = build_model(cal_ranges, args.model, args.seed)
    n_layers = len(model.bert.encoder.layer)
    g_err, a_err, ln_err, worst_ln = run_selftests(A, cheb, specs)
    if args.write_config:
        append_jsonl(config_record(A, g_err, a_err, ln_err, worst_ln, specs, n_layers, cal_source, cal_ranges), args.out)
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

    # Measure post-training ranges with approximations active.
    t22.set_tracker(t22.RangeTracker())
    set_tracker(t22.TRACKER)
    handles = t22.register_range_hooks(model, is_approx=True)
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            model(**batch)
    for h in handles:
        h.remove()
    final_ranges = dict(t22.TRACKER.ranges)
    t22.set_tracker(None)
    set_tracker(None)

    baseline_acc = load_baseline_acc()
    one_depth, total_depth = per_layer_depth(n_layers)
    print(f"T23_RESULT model={args.model} max_len={args.max_len} seed={args.seed} epochs={args.epochs} "
          f"lr={args.lr} batch={args.batch_size} best_val_acc={val_acc:.4f} val_loss={val_loss:.4f} "
          f"elapsed_s={elapsed:.1f} depth_per_layer={one_depth} total_depth={total_depth}", flush=True)

    def interval_ok(key, lo_key, hi_key):
        return None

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

    rec = {
        "git_commit": git_commit(),
        "milestone": "M2",
        "task": "T2.3",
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
            "attention_method": "square",
            "attention_scale_denom": ATTN_SCALE_DENOM,
            "attention_depth": attn_square_depth(),
            "layernorm_inv_sqrt_iters": LN_INV_SQRT_ITERS,
            "layernorm_var_min_factor": LN_VAR_MIN_FACTOR,
            "layernorm_var_max_factor": LN_VAR_MAX_FACTOR,
            "layernorm_init_alpha": LN_INIT_ALPHA,
            "layernorm_depth": layernorm_depth(),
            "depth_per_layer": one_depth,
            "total_depth": total_depth,
        },
        "post_train_ranges": final_ranges,
        "range_coverage": {
            "gelu_within_interval": bool(cov_gelu),
            "layernorm_var_within_interval": bool(cov_ln),
            "layernorm_var_details": ln_coverage,
        },
        "notes": "fine-tuned with BSGS GELU, square-based attention and 6-iteration LayerNorm active in forward pass; "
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
    ap.add_argument("--out", default="results/raw/t2_3.jsonl")
    ap.add_argument("--write-config", action="store_true")
    ap.add_argument("--config-only", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    train_one(args)
