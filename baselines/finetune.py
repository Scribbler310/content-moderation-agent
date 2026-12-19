"""Baseline 2: fine-tune a small encoder (DeBERTa-v3-small by default) for the 4-label task.

Plain PyTorch loop (no Trainer) so every step is visible. Class-weighted cross-entropy for the
scarce spam class; best epoch picked on class-balanced dev macro F1; per-class decision weights
tuned on dev; the frozen eval_v1 is scored once at the end.

Usage (repo root, runs in .venv-train):
  .venv-train/Scripts/python.exe -m baselines.finetune --sanity            # CPU fp32 vs GPU fp32 vs GPU amp, 40 steps
  .venv-train/Scripts/python.exe -m baselines.finetune --model microsoft/deberta-v3-small --epochs 3
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from eval import LABELS
from eval.metrics import macro_f1, report
from eval.runs import load_eval, save_run
from eval.thresholds import apply_weights, tune_weights

SEED = 20261219
CKPT_DIR = Path("checkpoints")


def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def batches(tok, texts, labels, bs, max_len, shuffle, seed=SEED):
    idx = list(range(len(texts)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        enc = tok([texts[k] for k in j], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.tensor([labels[k] for k in j])
        yield enc


@torch.no_grad()
def predict(model, tok, texts, device, bs=128, max_len=128, amp=None):
    model.eval()
    out = []
    order = np.argsort([len(t) for t in texts])  # length-sorted batches: far less padding
    for i in range(0, len(texts), bs):
        j = order[i:i + bs]
        enc = tok([texts[k] for k in j], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
        with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
            logits = model(**enc).logits.float()
        out.append((j, torch.softmax(logits, -1).cpu().numpy()))
    probs = np.zeros((len(texts), len(LABELS)))
    for j, p in out:
        probs[j] = p
    return probs


def class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=len(LABELS)).astype(float)
    w = np.sqrt(counts.sum() / (len(LABELS) * counts))  # square-root inverse frequency: helps spam without wrecking precision
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def train_steps(model, tok, texts, y, device, steps_or_epochs, bs, lr, max_len, amp, weights, log_every=50, by_epoch=True, dev=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    per_epoch = math.ceil(len(texts) / bs)
    total = per_epoch * steps_or_epochs if by_epoch else steps_or_epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.amp.GradScaler(enabled=amp == torch.float16)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device))
    losses, history, step, t0 = [], [], 0, time.time()
    for epoch in range(steps_or_epochs if by_epoch else 1):
        model.train()
        for enc in batches(tok, texts, y, bs, max_len, shuffle=True, seed=SEED + epoch):
            enc = enc.to(device)
            labels = enc.pop("labels")
            with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
                logits = model(**enc).logits
            loss = loss_fn(logits.float(), labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            step += 1
            if step % log_every == 0:
                print(f"  step {step}/{total} loss {np.mean(losses[-log_every:]):.4f}  {step * bs / (time.time() - t0):.0f} samples/s", flush=True)
            if not by_epoch and step >= total:
                return losses, history
        if dev is not None:
            p = predict(model, tok, dev[0], device, max_len=max_len, amp=amp)
            f = macro_f1(dev[1], apply_weights(p, np.ones(4)), balanced=True)
            history.append({"epoch": epoch + 1, "dev_macro_f1_balanced": f, "train_loss": float(np.mean(losses[-per_epoch:]))})
            print(f"epoch {epoch + 1}: train loss {history[-1]['train_loss']:.4f}  dev balanced macro F1 {f:.4f}", flush=True)
            torch.save(model.state_dict(), CKPT_DIR / f"epoch{epoch + 1}.pt")
    return losses, history


def sanity(model_name: str) -> None:
    """Same 40 steps on the same 1,280 examples: CPU fp32, GPU fp32, GPU fp16 and bf16 autocast."""
    tr = pd.read_parquet("data/processed/train.parquet").sample(1280, random_state=SEED)
    texts, y = list(tr.text), tr.label.map(LABELS.index).to_numpy()
    tok = AutoTokenizer.from_pretrained(model_name)
    res = {}
    for name, device, amp in [("cpu_fp32", "cpu", None), ("gpu_fp32", "cuda", None), ("gpu_fp16", "cuda", torch.float16), ("gpu_bf16", "cuda", torch.bfloat16)]:
        set_seed(SEED)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=4, dtype=torch.float32).to(device)
        t = time.time()
        losses, _ = train_steps(model, tok, texts, y, torch.device(device), 40, 32, 3e-5, 128, amp, class_weights(y), log_every=10, by_epoch=False)
        res[name] = {"first10": float(np.mean(losses[:10])), "last10": float(np.mean(losses[-10:])), "seconds": round(time.time() - t, 1)}
        print(name, res[name], flush=True)
        del model
    Path("results").mkdir(exist_ok=True)
    Path(f"results/sanity_{model_name.split('/')[-1]}.json").write_text(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/deberta-v3-small")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--train-rows", type=int, default=0, help="0 = all of train")
    ap.add_argument("--amp", choices=["none", "fp16", "bf16"], default="none")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--ckpt-dir", default="checkpoints", help="where epoch checkpoints are written")
    ap.add_argument("--experiment", action="store_true", help="train and log only: do not save the model or score eval_v1")
    a = ap.parse_args()
    if a.sanity:
        return sanity(a.model)

    set_seed(SEED)
    device = torch.device(a.device)
    amp = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}[a.amp]
    tr = pd.read_parquet("data/processed/train.parquet")
    if a.train_rows:
        tr = tr.groupby("label", group_keys=False).sample(frac=min(1.0, a.train_rows / len(tr)), random_state=SEED)
    dv = pd.read_parquet("data/processed/dev.parquet")
    ev = load_eval()
    y = tr.label.map(LABELS.index).to_numpy()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=4, dtype=torch.float32,  # transformers 5 defaults to the checkpoint dtype
                                                              
                                                               id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}).to(device)
    global CKPT_DIR
    CKPT_DIR = Path(a.ckpt_dir)
    CKPT_DIR.mkdir(exist_ok=True)
    print(f"{a.model} on {device} amp={a.amp}: {len(tr):,} train rows, class weights {class_weights(y).numpy().round(2).tolist()}", flush=True)
    t0 = time.time()
    _, hist = train_steps(model, tok, list(tr.text), y, device, a.epochs, a.bs, a.lr, a.max_len, amp, class_weights(y),
                          log_every=500, dev=(list(dv.text), list(dv.label)))
    train_s = time.time() - t0
    best = max(hist, key=lambda h: h["dev_macro_f1_balanced"])
    if a.experiment:
        print(json.dumps({"epochs_history": hist, "best_epoch": best["epoch"], "train_seconds": round(train_s)}))
        return
    model.load_state_dict(torch.load(CKPT_DIR / f"epoch{best['epoch']}.pt"))
    p_dev = predict(model, tok, list(dv.text), device, max_len=a.max_len, amp=amp)
    w, f_dev_tuned = tune_weights(p_dev, list(dv.label))
    print(f"best epoch {best['epoch']}; dev balanced macro F1 {best['dev_macro_f1_balanced']:.4f} -> tuned {f_dev_tuned:.4f} weights {w.round(2).tolist()}")

    out = Path("models") / ("clf_" + a.model.split("/")[-1])
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "decision_weights.json").write_text(json.dumps(dict(zip(LABELS, w.round(4).tolist()))))

    texts = [r["text"] for r in ev]
    t1 = time.time()
    p_ev = predict(model, tok, texts, device, max_len=a.max_len, amp=amp)
    batch_ms = 1000 * (time.time() - t1) / len(ev)
    # single-post latency (what one API request would see), on the same device
    lat = []
    for t in texts[:200]:
        s = time.perf_counter()
        predict(model, tok, [t], device, bs=1, max_len=a.max_len, amp=amp)
        lat.append(1000 * (time.perf_counter() - s))
    settings = {**vars(a), "train_rows_used": len(tr), "train_seconds": round(train_s), "epochs_history": hist,
                "best_epoch": best["epoch"], "dev_macro_f1_balanced_tuned": f_dev_tuned,
                "class_weights_tuned_on_dev": dict(zip(LABELS, w.round(4).tolist())), "torch": torch.__version__}
    perf = {"p50_latency_ms": round(float(np.percentile(lat, 50)), 2), "p95_latency_ms": round(float(np.percentile(lat, 95)), 2),
            "batched_ms_per_post": round(batch_ms, 3), "device": str(device)}
    short = a.model.split("/")[-1]
    for name, preds in [(f"{short}_argmax", apply_weights(p_ev, np.ones(4))), (short, apply_weights(p_ev, w))]:
        m = report(ev, preds)
        extra = [{"probs": dict(zip(LABELS, np.round(p, 4).tolist()))} for p in p_ev]
        rid = save_run(name, a.model, ev, preds, m, settings, extra_pred=extra, perf=perf)
        print(f"{name:24} eval_v1 macro F1 {m['macro_f1']:.4f} [{m['macro_f1_ci95'][0]:.3f}, {m['macro_f1_ci95'][1]:.3f}]  "
              + "  ".join(f"{l} {m['per_label'][l]['f1']:.3f}" for l in LABELS) + f"  -> {rid}", flush=True)


if __name__ == "__main__":
    main()
