"""T2.1 baseline: fine-tune a small BERT on SST-2 and measure truncation cost."""

import argparse
import json
import os
import random
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer
from huggingface_hub import hf_hub_download


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return ""


def load_sst2():
    from datasets import load_dataset

    try:
        ds = load_dataset("nyu-mll/glue", "sst2")
        return ds["train"], ds["validation"], "sentence"
    except Exception as e:
        print("nyu-mll/glue failed:", e)
        ds = load_dataset("SetFit/sst2")
        val = ds["validation"].rename_column("text", "sentence")
        return ds["train"].rename_column("text", "sentence"), val, "sentence"


def token_lengths(ds, tok, text_col, limit=None):
    n = len(ds) if limit is None else min(limit, len(ds))
    lens = []
    for i in range(0, n, 1024):
        batch = ds[i:min(i + 1024, n)][text_col]
        enc = tok(batch, truncation=False, padding=False, add_special_tokens=True)
        lens.extend(len(x) for x in enc["input_ids"])
    return np.array(lens)


def make_loader(ds, tok, text_col, max_len, batch_size, shuffle, seed=42):
    texts = ds[text_col]
    labels = ds["label"]

    def collate(batch_idx):
        btexts = [texts[i] for i in batch_idx]
        blabels = [labels[i] for i in batch_idx]
        enc = tok(btexts, truncation=True, max_length=max_len, padding=True)
        enc = {k: torch.tensor(v, dtype=torch.long) for k, v in enc.items()}
        enc["labels"] = torch.tensor(blabels, dtype=torch.long)
        return enc

    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(range(len(ds)), batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=g)


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss_sum += out.loss.item() * batch["labels"].size(0)
            pred = out.logits.argmax(dim=-1)
            correct += (pred == batch["labels"]).sum().item()
            total += batch["labels"].size(0)
    return correct / total, loss_sum / total


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_ds, val_ds, text_col = load_sst2()
    tok = BertTokenizer.from_pretrained(args.model)
    cfg_path = hf_hub_download(args.model, "config.json")
    cfg_dict = json.load(open(cfg_path))
    cfg_dict["model_type"] = "bert"
    cfg_dict["num_labels"] = 2
    cfg = BertConfig.from_dict(cfg_dict)
    model = BertForSequenceClassification(cfg)
    if args.model.endswith("bert-tiny") or args.model.endswith("bert-mini"):
        sd_path = hf_hub_download(args.model, "pytorch_model.bin")
        sd = torch.load(sd_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print("LOAD missing:", missing, "unexpected:", unexpected, flush=True)
    model = model.to(device)

    tr_lens = token_lengths(train_ds, tok, text_col)
    va_lens = token_lengths(val_ds, tok, text_col)
    stats = {
        "train_n": int(len(train_ds)),
        "val_n": int(len(val_ds)),
        "train_max_tokens": int(tr_lens.max()),
        "val_max_tokens": int(va_lens.max()),
        "train_p50_tokens": float(np.percentile(tr_lens, 50)),
        "val_p50_tokens": float(np.percentile(va_lens, 50)),
        "train_p95_tokens": float(np.percentile(tr_lens, 95)),
        "val_p95_tokens": float(np.percentile(va_lens, 95)),
        "train_frac_gt_32": float((tr_lens > 32).mean()),
        "val_frac_gt_32": float((va_lens > 32).mean()),
        "train_frac_gt_64": float((tr_lens > 64).mean()),
        "val_frac_gt_64": float((va_lens > 64).mean()),
    }
    print("LENGTH_STATS", json.dumps(stats), flush=True)
    if args.stats_only:
        return

    train_loader = make_loader(train_ds, tok, text_col, args.max_len, args.batch_size, True, args.seed)
    val_loader = make_loader(val_ds, tok, text_col, args.max_len, args.batch_size, False, args.seed)

    if args.optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)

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
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {running/seen:.4f}", flush=True)
        val_acc, val_loss = evaluate(model, val_loader, device)
        print(f"epoch {epoch} done train_loss {running/seen:.4f} val_acc {val_acc:.4f} val_loss {val_loss:.4f} elapsed_s {time.time()-t0:.1f}", flush=True)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if getattr(args, "save_best", False):
                os.makedirs("fhe/build/p4", exist_ok=True)
                torch.save(best_state, "fhe/build/p4/best.pt")
    if best_state is not None:
        model.load_state_dict(best_state)
    val_acc, val_loss = evaluate(model, val_loader, device)
    elapsed = time.time() - t0
    print(f"RESULT model={args.model} max_len={args.max_len} epochs={args.epochs} lr={args.lr} "
          f"batch={args.batch_size} best_val_acc={val_acc:.4f} val_loss={val_loss:.4f} elapsed_s={elapsed:.1f}", flush=True)

    if not args.no_record:
        os.makedirs("results/raw", exist_ok=True)
        rec = {
            "git_commit": git_commit(),
            "milestone": "M2",
            "task": "T2.1",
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
            "metric": "val_accuracy",
            "value": val_acc,
            "val_loss": val_loss,
            "n_runs": 1,
            "elapsed_s": elapsed,
            "length_stats": stats,
            "notes": "fine-tuned baseline; best checkpoint by val accuracy; dev split 872 examples",
        }
        with open("results/raw/t2_1.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="prajjwal1/bert-tiny")
    ap.add_argument("--max-len", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--optimizer", choices=["adamw", "adam"], default="adamw")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--save-best", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    train(args)
