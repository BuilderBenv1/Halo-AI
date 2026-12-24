#!/usr/bin/env python3
"""Reconcile a play session into the dataset in one command.

Runs matches.py, then join.py, then re-samples only the sessions that just
got linked. Refresh Workshop's match list (Loose Match Search) first —
this cannot pull new matches from the API on its own.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def linked_sessions(root: str) -> set[str]:
    found = set()
    for name in os.listdir(root):
        meta_p = os.path.join(root, name, "meta.json")
        if not os.path.exists(meta_p):
            continue
        try:
            with open(meta_p, "r", encoding="utf-8") as f:
                if json.load(f).get("match_id"):
                    found.add(name)
        except Exception:
            pass
    return found


def run(script: str, *args: str) -> int:
    print(f"$ {script} {' '.join(args)}".rstrip())
    r = subprocess.run([PY, os.path.join(HERE, script), *args],
                       capture_output=True, text=True, cwd=HERE)
    if r.stdout.strip():
        print(r.stdout.strip())
    if r.stderr.strip():
        print(r.stderr.strip())
    return r.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", nargs="?", default=r"D:\halo_data")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--all", action="store_true",
                    help="re-sample every linked session, not only newly linked ones")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    dataset = args.dataset or os.path.join(root, "_dataset")

    before = linked_sessions(root)
    print(f"already linked: {len(before)} session(s)")

    if run("matches.py") != 0:
        print("matches.py failed — stopping")
        return 1

    join_args = [root] + (["--dry-run"] if args.dry_run else [])
    if run("join.py", *join_args) != 0:
        print("join.py failed — stopping")
        return 1

    if args.dry_run:
        print("dry run: nothing written, nothing re-sampled")
        return 0

    after = linked_sessions(root)
    new = sorted(after if args.all else after - before)
    if not new:
        print("no sessions to re-sample")
        return 0

    print(f"re-sampling {len(new)} session(s)")
    failed = False
    for name in new:
        sess = os.path.join(root, name)
        if not os.path.exists(os.path.join(sess, "frames.parquet")):
            print(f"  {name}: no frames.parquet — skipped")
            continue
        if run("sampler.py", sess, "--hz", str(args.hz), "--dataset", dataset) != 0:
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())