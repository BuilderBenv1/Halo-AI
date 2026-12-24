#!/usr/bin/env python3
"""Behaviour-cloning trainer with leave-one-match-out cross-validation."""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from dataset import BUTTONS, HaloSamples
from model import HaloNet


def _prf(pred, truth):
    tp = float((pred * truth).sum())
    fp = float((pred * (1 - truth)).sum())
    fn = float(((1 - pred) * truth).sum())
    prec = tp / max(tp + fp, 1e-9)
    rec = tp / max(tp + fn, 1e-9)
    return 2 * prec * rec / max(prec + rec, 1e-9)


@torch.no_grad()
def evaluate(model, loader, device, base_s, base_t, base_b):
    model.eval()
    n = 0
    l_err = r_err = trig_err = 0.0
    l_zero = r_zero = 0.0
    tp = fp = fn = 0
    base_stick = base_trig = 0.0
    base_f1 = 0.0
    bp_b = (base_b > 0.5).float()
    for x, s, t, b in loader:
        x, s, t, b = x.to(device), s.to(device), t.to(device), b.to(device)
        ps, pt, pb = model(x)
        n += x.size(0)
        l_err += F.l1_loss(ps[:, :2], s[:, :2], reduction="sum").item()
        r_err += F.l1_loss(ps[:, 2:], s[:, 2:], reduction="sum").item()
        l_zero += s[:, :2].abs().sum().item()
        r_zero += s[:, 2:].abs().sum().item()
        trig_err += F.l1_loss(torch.sigmoid(pt), t, reduction="sum").item()
        pred = (torch.sigmoid(pb) > 0.5).float()
        tp += (pred * b).sum().item()
        fp += (pred * (1 - b)).sum().item()
        fn += ((1 - pred) * b).sum().item()
        base_stick += F.l1_loss(base_s.expand_as(s), s, reduction="sum").item()
        base_trig += F.l1_loss(base_t.expand_as(t), t, reduction="sum").item()
        base_f1 += _prf(bp_b.expand_as(b), b)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {
        "stick_mae_l": l_err / max(n * 2, 1),
        "stick_mae_r": r_err / max(n * 2, 1),
        "zero_l": l_zero / max(n * 2, 1),
        "zero_r": r_zero / max(n * 2, 1),
        "stick_mae": (l_err + r_err) / max(n * 4, 1),
        "trig_mae": trig_err / max(n * 2, 1),
        "btn_f1": 2 * prec * rec / max(prec + rec, 1e-9),
        "base_stick_mae": base_stick / max(n * 4, 1),
        "base_trig_mae": base_trig / max(n * 2, 1),
        "base_btn_f1": base_f1 / max(len(loader), 1),
    }


def run_fold(full, train_idx, val_idx, args, device, run_dir, tag):
    dl_kw = dict(batch_size=args.batch, num_workers=args.workers,
                 pin_memory=(device == "cuda"), persistent_workers=args.workers > 0)
    train_dl = DataLoader(Subset(full, train_idx.tolist()), shuffle=True,
                          drop_last=False, **dl_kw)
    val_dl = DataLoader(Subset(full, val_idx.tolist()), shuffle=False, **dl_kw)

    sticks, triggers, buttons = full.actions()
    base_s = sticks[train_idx].mean(0).to(device)
    base_t = triggers[train_idx].mean(0).to(device)
    base_b = buttons[train_idx].mean(0).to(device)
    freq = buttons[train_idx].mean(0).clamp_min(1e-3)
    pos_weight = ((1 - freq) / freq).clamp(1.0, 10.0).to(device)

    model = HaloNet(in_ch=3 * full.stack).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

    log_p = os.path.join(run_dir, f"log_{tag}.csv")
    with open(log_p, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "part_s", "part_t", "part_b",
                                "stick_r", "zero_r", "trig_mae", "btn_f1"])

    last = {}
    best_stick = float("inf")
    best_epoch = 0
    best_path = os.path.join(run_dir, f"fold_{tag}.pt")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = run_s = run_t = run_b = 0.0
        for x, s, t, b in train_dl:
            x, s, t, b = x.to(device), s.to(device), t.to(device), b.to(device)
            opt.zero_grad(set_to_none=True)
            p_s, p_t, p_b = model(x)
            l_s = F.l1_loss(p_s, s)
            l_t = F.binary_cross_entropy_with_logits(p_t, t)
            l_b = F.binary_cross_entropy_with_logits(p_b, b, pos_weight=pos_weight)
            loss = l_s + 0.5 * l_t + 0.25 * l_b
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item()
            run_s += l_s.item()
            run_t += l_t.item()
            run_b += l_b.item()
        sched.step()

        nb = max(len(train_dl), 1)
        last = evaluate(model, val_dl, device, base_s, base_t, base_b)
        print(f"  {tag} ep {epoch}  R {last['stick_mae_r']:.3f} (zero {last['zero_r']:.3f})  "
              f"L {last['stick_mae_l']:.3f} (zero {last['zero_l']:.3f})  "
              f"trig {last['trig_mae']:.3f}  btn_f1 {last['btn_f1']:.3f}  "
              f"parts s {run_s / nb:.3f} t {run_t / nb:.3f} b {run_b / nb:.3f}")
        with open(log_p, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, f"{running / nb:.4f}", f"{run_s / nb:.4f}",
                                    f"{run_t / nb:.4f}", f"{run_b / nb:.4f}",
                                    f"{last['stick_mae_r']:.5f}", f"{last['zero_r']:.5f}",
                                    f"{last['trig_mae']:.5f}", f"{last['btn_f1']:.4f}"])
        if last["stick_mae_r"] < best_stick:
            best_stick = last["stick_mae_r"]
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "validation": last, "epoch": epoch}, best_path)

    torch.save({"model": model.state_dict(), "args": vars(args),
                "validation": last, "epoch": args.epochs},
               os.path.join(run_dir, f"last_{tag}.pt"))
    if not os.path.exists(best_path):
        torch.save({"model": model.state_dict(), "args": vars(args)}, best_path)
    print(f"  {tag} best R {best_stick:.3f} at epoch {best_epoch} "
          f"(zero {last['zero_r']:.3f}, "
          f"{'beats' if best_stick < last['zero_r'] else 'LOSES TO'} zero)")
    return last


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=r"D:\halo_data\_dataset")
    ap.add_argument("--frames", default=r"D:\halo_data\_frames")
    ap.add_argument("--out", default=r"C:\Projects\HaloAI\runs")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stack", type=int, default=4)
    ap.add_argument("--max-age-ms", type=float, default=0.0)
    ap.add_argument("--aim-only", type=float, default=0.0)
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cv", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    full = HaloSamples(args.dataset, args.frames, stack=args.stack,
                       ablate=args.ablate, max_age_ms=args.max_age_ms,
                       aim_only=args.aim_only)
    if args.limit:
        full.df = full.df.iloc[: args.limit].reset_index(drop=True)

    matches = sorted(full.df["match_id"].dropna().astype(str).unique())
    if len(matches) < 2 and not args.all:
        raise SystemExit("need samples from at least two matches for a holdout; "
                         "record more data or use --all for a final training-only model")
    run_dir = os.path.join(args.out, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)

    folds = matches if args.cv and not args.all else [None]
    results = []
    for fold in folds:
        ids = full.df["match_id"].astype(str)
        if fold is None:
            n_val = max(1, int(round(len(matches) * 0.15)))
            val_m = set(matches[:n_val])
            is_val = ids.isin(val_m).to_numpy()
            tag = "holdout"
        else:
            is_val = (ids == fold).to_numpy()
            tag = fold[:8]
        if args.all:
            train_idx = np.arange(len(full.df))
            val_idx = train_idx
        else:
            train_idx = np.flatnonzero(~is_val)
            val_idx = np.flatnonzero(is_val)
        if len(val_idx) == 0 or len(train_idx) == 0:
            continue
        print(f"fold {tag}  train {len(train_idx)}  val {len(val_idx)}")
        results.append(run_fold(full, train_idx, val_idx, args, device, run_dir, tag))

    if results:
        for k in ("stick_mae_r", "zero_r", "stick_mae_l", "zero_l", "trig_mae",
                  "btn_f1", "base_stick_mae"):
            vals = np.array([r[k] for r in results])
            print(f"{k:15s} {vals.mean():.4f} +/- {vals.std():.4f}")
    print(f"saved {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())