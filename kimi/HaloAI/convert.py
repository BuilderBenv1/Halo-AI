"""Convert the logs to parquet, with frame times and trim windows."""
import json, struct, sys

import pandas as pd

REC = struct.Struct("<QBiiHH")
PAD = struct.Struct("<QBHHhhhhBB")
K_STATE, K_FRAME = 4, 7

src = sys.argv[1]
raw = open(src, "rb").read()
rows = [dict(zip(("t_ns", "kind", "a", "b", "c", "d"), REC.unpack_from(raw, off)))
        for off in range(0, len(raw) - REC.size + 1, REC.size)]

if not rows:
    sys.exit("inputs.bin is empty — nothing was recorded")

df = pd.DataFrame(rows)
df.to_parquet(src.replace("inputs.bin", "inputs.parquet"))

frames = df[df.kind == K_FRAME][["t_ns", "a"]].rename(columns={"a": "frame_index"})
if len(frames):
    frames["t_s"] = frames.t_ns / 1e9
    frames.to_parquet(src.replace("inputs.bin", "frames.parquet"))
    if len(frames) > 1:
        span = (frames.t_s.iloc[-1] - frames.t_s.iloc[0]) or 1.0
        rate = (len(frames) - 1) / span
        print(f"frames: {len(frames)} over {span:.1f}s = {rate:.1f} fps")
        if rate < 20:
            print(f"  ! {rate:.1f} fps — sparse; the video plays {60 / rate:.1f}x fast")
else:
    print("frames: none — nothing was captured")

state = df[df.kind == K_STATE]
windows, start = [], None
for _, r in state.iterrows():
    if r.a == 1 and start is None:
        start = r.t_ns
    elif r.a == 0 and start is not None:
        windows.append([int(start), int(r.t_ns)]); start = None
json.dump(windows, open(src.replace("inputs.bin", "trim.json"), "w"), indent=2)
print(f"kbm: {len(df)} records, {len(windows)} armed windows")

pad_path = src.replace("inputs.bin", "pad.bin")
try:
    praw = open(pad_path, "rb").read()
except FileNotFoundError:
    print("no pad.bin in that folder")
    sys.exit(0)

prows = [dict(zip(("t_ns", "kind", "packet", "buttons", "lx", "ly", "rx", "ry", "lt", "rt"),
                  PAD.unpack_from(praw, off)))
         for off in range(0, len(praw) - PAD.size + 1, PAD.size)]
if not prows:
    print("pad: 0 samples — never armed while Halo was focused")
    sys.exit(0)

pdf = pd.DataFrame(prows)
pdf.to_parquet(pad_path.replace("pad.bin", "pad.parquet"))

held = pdf[pdf.buttons > 0].shape[0]
print(f"pad: {len(pdf)} samples, {held} with buttons, "
      f"{pdf.packet.nunique()} distinct packets")
print(pdf[["lx", "ly", "rx", "ry", "lt", "rt"]].describe()
      .loc[["min", "max", "mean"]].to_string())
