#!/usr/bin/env python3
"""Assemble (observation, action, label) samples from a converted session.

Frames are clipped to the real match window from matches.csv, so menus and
scoreboards never become samples. A session with no overlapping match is
sampled unclipped instead of failing, so the recorder's pipeline still works
before the match has been linked. Columns are extracted to numpy arrays up
front, so pandas Series-method names cannot shadow a column.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

BUTTON_BITS = {
    0x0001: "dup", 0x0002: "ddown", 0x0004: "dleft", 0x0008: "dright",
    0x0010: "start", 0x0020: "back", 0x0040: "lthumb", 0x0080: "rthumb",
    0x0100: "lb", 0x0200: "rb",
    0x1000: "a", 0x2000: "b", 0x4000: "x", 0x8000: "y",
}

PAD_COLS = ["t_ns", "buttons", "lx", "ly", "rx", "ry", "lt", "rt"]
LABEL_COLS = ["outcome_label", "playlist_name", "map_name", "variant_name",
              "is_ranked", "kd", "kda", "duration_s", "accuracy"]

HERE = os.path.dirname(os.path.abspath(__file__))


def load_labels(path: str | None) -> dict[str, dict]:
    if not path:
        return {}
    path = path if os.path.isabs(path) else os.path.join(HERE, path)
    if not os.path.exists(path):
        print(f"note: no labels file at {path} — samples will be unlabelled")
        return {}
    try:
        m = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        print(f"note: could not read labels ({exc}) — samples will be unlabelled")
        return {}
    if "match_id" not in m.columns:
        print("note: labels file has no match_id column — samples will be unlabelled")
        return {}

    out: dict[str, dict] = {}
    for row in m.drop_duplicates("match_id").itertuples(index=False):
        rec = {c: getattr(row, c, None) for c in LABEL_COLS if hasattr(row, c)}
        for key, src in (("start_ns", "start_utc"), ("end_ns", "end_utc")):
            raw = getattr(row, src, None)
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                rec[key] = None
                continue
            ts = pd.to_datetime(raw, utc=True, errors="coerce")
            rec[key] = None if ts is None or pd.isna(ts) else int(ts.value)
        out[str(getattr(row, "match_id"))] = rec
    return out


def windows_from(trim_path: str, lo: int, hi: int) -> list[tuple[int, int]]:
    fallback = [(lo, hi)]
    if not os.path.exists(trim_path):
        return fallback
    try:
        with open(trim_path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except Exception:
        return fallback

    raw = None
    if isinstance(doc, dict):
        for k in ("windows", "arms", "armed", "arm_windows", "spans"):
            if k in doc:
                raw = doc[k]
                break
        if raw is None:
            lists = [v for v in doc.values() if isinstance(v, list)]
            raw = lists[0] if lists else None
    elif isinstance(doc, list):
        raw = doc

    out = []
    for w in raw or []:
        if isinstance(w, dict):
            a, b = w.get("start_ns", w.get("start")), w.get("end_ns", w.get("end"))
        elif isinstance(w, (list, tuple)) and len(w) >= 2:
            a, b = w[0], w[1]
        else:
            continue
        try:
            a, b = int(a), int(b)
        except (TypeError, ValueError):
            continue
        a, b = max(a, lo), min(b, hi)
        if b > a:
            out.append((a, b))
    return out or fallback


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("session")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--dump", type=int, default=0)
    ap.add_argument("--matches", default="matches.csv")
    ap.add_argument("--drop-idle", action="store_true")
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--max-frame-age-ms", type=float, default=250.0)
    ap.add_argument("--max-pad-age-ms", type=float, default=60.0)
    args = ap.parse_args()

    sess = os.path.abspath(args.session)
    frames_p = os.path.join(sess, "frames.parquet")
    pad_p = os.path.join(sess, "pad.parquet")
    meta_p = os.path.join(sess, "meta.json")

    meta = {}
    if os.path.exists(meta_p):
        try:
            with open(meta_p, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}
    match_id = meta.get("match_id")
    if not match_id:
        print("warning: session has no match_id — run join.py first")

    for path, hint in ((frames_p, "convert.py"), (pad_p, "convert.py")):
        if not os.path.exists(path):
            print(f"missing {os.path.basename(path)} — run {hint} first")
            return 2

    frames = pd.read_parquet(frames_p)
    pad = pd.read_parquet(pad_p)
    if frames.empty or pad.empty:
        print("frames or pad parquet is empty — nothing to sample")
        return 2

    missing = [c for c in PAD_COLS if c not in pad.columns]
    if missing:
        print(f"pad.parquet missing columns: {', '.join(missing)}")
        return 2

    ft_all = frames["t_ns"].to_numpy(dtype=np.int64)
    fi_all = frames["frame_index"].to_numpy(dtype=np.int64)
    order = np.argsort(ft_all, kind="stable")
    ft = ft_all[order]
    fidx = fi_all[order]

    pad = pad.sort_values("t_ns", kind="stable").reset_index(drop=True)
    pt = pad["t_ns"].to_numpy(dtype=np.int64)
    p_lx = pad["lx"].to_numpy(dtype=np.int32)
    p_ly = pad["ly"].to_numpy(dtype=np.int32)
    p_rx = pad["rx"].to_numpy(dtype=np.int32)
    p_ry = pad["ry"].to_numpy(dtype=np.int32)
    p_lt = pad["lt"].to_numpy(dtype=np.int32)
    p_rt = pad["rt"].to_numpy(dtype=np.int32)
    p_bt = pad["buttons"].to_numpy(dtype=np.int32)

    lo = int(max(ft[0], pt[0]))
    hi = int(min(ft[-1], pt[-1]))
    if hi <= lo:
        print("frames and pad do not overlap in time")
        return 2

    windows = windows_from(os.path.join(sess, "trim.json"), lo, hi)

    labels = load_labels(args.matches)
    lab = labels.get(str(match_id), {}) if match_id else {}

    # Attach labels per sampling window, not per session: one recorder session
    # can contain several matches. t_ns is already relative to the session
    # start, so started_epoch_ns is the complete wall-clock offset.
    anchor = meta.get("started_epoch_ns")
    timed_windows = []
    if not args.no_clip and anchor and labels:
        seen = set()
        for mid, rec in labels.items():
            if not rec.get("start_ns") or not rec.get("end_ns"):
                continue
            m_lo, m_hi = rec["start_ns"] - int(anchor), rec["end_ns"] - int(anchor)
            for a, b in windows:
                a2, b2 = max(a, m_lo), min(b, m_hi)
                if b2 > a2 and (a2, b2) not in seen:
                    seen.add((a2, b2))
                    timed_windows.append((a2, b2, str(mid), rec))
        if timed_windows:
            timed_windows.sort(key=lambda w: w[0])
            print(f"clipped to {len({w[2] for w in timed_windows})} match window(s)")
        else:
            print("no armed window overlaps a match — sampling unclipped; "
                  "run sync.py once the match is in the database")
    if not timed_windows:
        mid = str(match_id) if match_id else None
        timed_windows = [(a, b, mid, lab) for a, b in windows]

    step = int(1e9 / args.hz) if args.hz > 0 else 100_000_000
    max_frame_age = args.max_frame_age_ms * 1e6
    max_pad_age = args.max_pad_age_ms * 1e6

    rows: list[tuple] = []
    row_labels: list[tuple[str | None, dict]] = []
    for w0, w1, window_match_id, window_label in timed_windows:
        for t in range(w0, w1, step):
            j = int(np.searchsorted(ft, t, side="right")) - 1
            if j < 0 or (t - ft[j]) > max_frame_age:
                continue
            k = int(np.searchsorted(pt, t, side="left"))
            k = min(k, len(pt) - 1)
            if k > 0 and (pt[k] - t) > (t - pt[k - 1]):
                k -= 1
            if abs(int(pt[k]) - t) > max_pad_age:
                continue
            rows.append((
                t, int(fidx[j]), int(ft[j]), int(t - ft[j]) / 1e6,
                int(pt[k]), abs(int(pt[k]) - t) / 1e6,
                int(p_lx[k]), int(p_ly[k]), int(p_rx[k]), int(p_ry[k]),
                int(p_lt[k]), int(p_rt[k]), int(p_bt[k]),
            ))
            row_labels.append((window_match_id, window_label))

    if not rows:
        print("no samples — check armed windows, frame age and pad age limits")
        return 2

    cols = ["sample_t_ns", "frame_index", "frame_t_ns", "frame_age_ms",
            "pad_t_ns", "pad_age_ms", "lx", "ly", "rx", "ry", "lt", "rt", "buttons"]
    df = pd.DataFrame(rows, columns=cols)
    df["match_id"] = [mid for mid, _ in row_labels]

    for bit, name in BUTTON_BITS.items():
        df[name] = ((df["buttons"] & bit) != 0).astype("int8")

    if args.drop_idle:
        idle = ((df["lx"] == 0) & (df["ly"] == 0) & (df["rx"] == 0) & (df["ry"] == 0)
                & (df["lt"] == 0) & (df["rt"] == 0) & (df["buttons"] == 0))
        print(f"dropped idle: {int(idle.sum())} of {len(df)}")
        keep = (~idle).tolist()
        row_labels = [pair for pair, keep_row in zip(row_labels, keep) if keep_row]
        df = df[~idle].reset_index(drop=True)
        if df.empty:
            print("no samples left after dropping idle rows")
            return 2

    for c in LABEL_COLS:
        df[c] = [rec.get(c) for _, rec in row_labels]

    df = df.sort_values("sample_t_ns", kind="stable").reset_index(drop=True)

    out_p = os.path.join(sess, "samples.parquet")
    df.to_parquet(out_p, index=False)

    print(f"samples: {len(df)} at {args.hz:g} Hz over {len(timed_windows)} window(s)")
    print(f"mean frame age: {df['frame_age_ms'].mean():.1f} ms  max: {df['frame_age_ms'].max():.1f} ms")
    print(f"mean pad age:   {df['pad_age_ms'].mean():.2f} ms  max: {df['pad_age_ms'].max():.2f} ms")
    if "outcome_label" in df.columns:
        n = int(df["outcome_label"].notna().sum())
        print(f"labelled: {n} / {len(df)}")
    print(f"wrote {out_p}")

    if args.dataset:
        os.makedirs(args.dataset, exist_ok=True)
        dest = os.path.join(args.dataset, os.path.basename(sess) + ".parquet")
        df.to_parquet(dest, index=False)
        print(f"wrote {dest}")

    if args.dump:
        n = max(0, min(args.dump, 12))
        picks = [int(v) for v in np.linspace(0, len(df) - 1, n).astype(int)] if n else []
        if picks:
            dump_dir = os.path.join(sess, "dump")
            os.makedirs(dump_dir, exist_ok=True)
            sel = "+".join(f"eq(n\\,{int(df['frame_index'].iloc[i])})" for i in picks)
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                   "-i", os.path.join(sess, "frames.mp4"),
                   "-vf", f"select='{sel}'", "-vsync", "0",
                   os.path.join(dump_dir, "%03d.png")]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                print(f"dumped {len(picks)} frames to {dump_dir}")
            else:
                print(f"dump failed: {r.stderr.strip()[:300]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())