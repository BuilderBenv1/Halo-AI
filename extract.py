#!/usr/bin/env python3
"""Decode every recorded frame into a JPEG cache for fast random access.

Training random-accesses frames by index; seeking an h264 mp4 per sample is
far too slow. This runs once per session and is idempotent.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

import pandas as pd


def count_jpgs(path: str) -> int:
    if not os.path.isdir(path):
        return 0
    return sum(1 for f in os.listdir(path) if f.endswith(".jpg"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", nargs="?", default=r"D:\halo_data")
    ap.add_argument("--out", default=r"D:\halo_data\_frames")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--quality", type=int, default=3, help="ffmpeg -q:v, 2 best .. 31 worst")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    out_root = os.path.abspath(args.out)
    os.makedirs(out_root, exist_ok=True)

    sessions = sorted(
        n for n in os.listdir(root)
        if os.path.exists(os.path.join(root, n, "frames.mp4"))
        and os.path.exists(os.path.join(root, n, "frames.parquet"))
    )
    if not sessions:
        print("no sessions with frames.mp4 and frames.parquet")
        return 1

    failures = 0
    for name in sessions:
        sess = os.path.join(root, name)
        dest = os.path.join(out_root, name)
        want = len(pd.read_parquet(os.path.join(sess, "frames.parquet")))

        if not args.force and count_jpgs(dest) == want:
            print(f"ok    {name}  {want} frames")
            continue

        if os.path.isdir(dest):
            shutil.rmtree(dest)
        os.makedirs(dest)

        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", os.path.join(sess, "frames.mp4"),
            "-vf", f"scale={args.width}:{args.height}",
            "-q:v", str(args.quality),
            "-start_number", "0",
            os.path.join(dest, "%07d.jpg"),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        got = count_jpgs(dest)

        if r.returncode != 0 or got != want:
            failures += 1
            print(f"FAIL  {name}  wanted {want}, got {got}")
            if r.stderr.strip():
                print("      " + r.stderr.strip().splitlines()[-1][:200])
            continue

        size_mb = sum(os.path.getsize(os.path.join(dest, f)) for f in os.listdir(dest)) / 1e6
        print(f"done  {name}  {got} frames  {size_mb:.0f} MB")

    total = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, fs in os.walk(out_root) for f in fs
    )
    print(f"cache total: {total / 1e9:.2f} GB in {out_root}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())