#!/usr/bin/env python3
"""Compare each session's armed duration against its match duration."""
import glob
import json
import os

import pandas as pd

m = pd.read_csv(r"C:\Projects\HaloAI\matches.csv").set_index("match_id")

for p in sorted(glob.glob(r"D:\halo_data\*\meta.json")):
    d = json.load(open(p))
    name = os.path.basename(os.path.dirname(p))
    armed = sum(b - a for a, b in json.load(open(os.path.join(os.path.dirname(p), "trim.json")))) / 1e9
    mid = d.get("match_id")
    if mid and mid in m.index:
        dur = m["duration_s"].get(mid)
        print(f"{name}  armed {armed:.0f}s  match {dur:.0f}s  extra {armed - dur:+.0f}s")
    else:
        print(f"{name}  armed {armed:.0f}s  unlinked")