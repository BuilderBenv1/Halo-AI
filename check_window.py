#!/usr/bin/env python3
"""Run a checkpoint over the samples whose frame index falls in a range."""
import sys

import torch

from dataset import BUTTONS, HaloSamples
from model import HaloNet

ckpt, session = sys.argv[1], sys.argv[2]
lo, hi = int(sys.argv[3]), int(sys.argv[4])
step = int(sys.argv[5]) if len(sys.argv) > 5 else 1

d = HaloSamples(r"D:\halo_data\_dataset", r"D:\halo_data\_frames")
sel = d.df.index[(d.df["session"] == session)
                 & d.df["frame_index"].between(lo, hi)].tolist()[::step]
print(f"{len(sel)} samples in frames {lo}-{hi}")

m = HaloNet(3 * d.stack)
m.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
m.eval()

for i in sel:
    x, s, t, b = d[i]
    with torch.no_grad():
        ps, pt, pb = m(x.unsqueeze(0))
    print(f"--- frame {int(d.df.iloc[i]['frame_index'])}")
    print("  sticks true", [round(v, 2) for v in s.tolist()])
    print("  sticks pred", [round(v, 3) for v in ps[0].tolist()])
    print("  trig   pred", [round(v, 3) for v in torch.sigmoid(pt[0]).tolist()])
    print("  btns   true", [BUTTONS[i2] for i2, v in enumerate(b.tolist()) if v])
    print("  btns   pred", [(BUTTONS[i2], round(v, 2))
                            for i2, v in enumerate(torch.sigmoid(pb[0]).tolist()) if v > 0.3])