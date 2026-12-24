#!/usr/bin/env python3
"""Run a checkpoint on training samples and print prediction vs truth."""
import sys

import torch

from dataset import BUTTONS, HaloSamples
from model import HaloNet

ckpt_path = sys.argv[1]
indices = [int(v) for v in sys.argv[2:]] or [12345]

d = HaloSamples(r"D:\halo_data\_dataset", r"D:\halo_data\_frames")
m = HaloNet(3 * d.stack)
m.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model"])
m.eval()

for idx in indices:
    x, s, t, b = d[idx]
    with torch.no_grad():
        ps, pt, pb = m(x.unsqueeze(0))
    print(f"--- sample {idx}")
    print("  sticks true", [round(v, 2) for v in s.tolist()])
    print("  sticks pred", [round(v, 3) for v in ps[0].tolist()])
    print("  trig   true", [round(v, 2) for v in t.tolist()])
    print("  trig   pred", [round(v, 3) for v in torch.sigmoid(pt[0]).tolist()])
    print("  btns   true", [BUTTONS[i] for i, v in enumerate(b.tolist()) if v])
    print("  btns   pred", [(BUTTONS[i], round(v, 2))
                            for i, v in enumerate(torch.sigmoid(pb[0]).tolist()) if v > 0.3])