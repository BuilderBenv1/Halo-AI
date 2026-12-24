r"""Write session labels into meta.json.

  python label.py D:\halo_data\2026-12-19_140000 --map "Live Fire" --mode "Ranked Arena" --result win
"""
import argparse, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("session")
ap.add_argument("--map")
ap.add_argument("--mode")
ap.add_argument("--result", choices=["win", "loss", "tie", "incomplete"])
ap.add_argument("--match-id")
ap.add_argument("--note")
a = ap.parse_args()

path = os.path.join(a.session, "meta.json")
if not os.path.exists(path):
    sys.exit(f"no meta.json in {a.session}")

meta = json.load(open(path))
for k in ("map", "mode", "result", "match_id", "note"):
    v = getattr(a, k)
    if v is not None:
        meta[k] = v
json.dump(meta, open(path, "w"), indent=2)

print(f"{path}")
for k in ("match_id", "map", "mode", "result", "note"):
    print(f"  {k}: {meta.get(k)}")
