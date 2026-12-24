r"""Link session folders to match rows by window overlap.

  python join.py D:\halo_data --dry-run
  python join.py D:\halo_data
"""
import argparse, json, os, sys

import pandas as pd

MIN_OVERLAP_S = 45
MARGIN_S = 180

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--csv", default="matches.csv")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

if not os.path.exists(a.csv):
    sys.exit(f"no {a.csv} — run matches.py first")
m = pd.read_csv(a.csv)
m["start_utc"] = pd.to_datetime(m.start_utc, utc=True)
m["end_utc"] = pd.to_datetime(m.end_utc, utc=True)
m = m[m.end_utc.notna()]

sessions = []
for name in sorted(os.listdir(a.root)):
    d = os.path.join(a.root, name)
    p = os.path.join(d, "meta.json")
    if os.path.isdir(d) and os.path.exists(p):
        sessions.append((d, p))
if not sessions:
    sys.exit(f"no sessions under {a.root}")

linked = skipped = 0
for d, p in sessions:
    meta = json.load(open(p))
    if meta.get("match_id"):
        continue
    s_ns, e_ns = meta.get("started_epoch_ns"), meta.get("ended_epoch_ns")
    if not s_ns:
        print(f"skip  {os.path.basename(d)}  no start timestamp")
        skipped += 1
        continue
    s = pd.Timestamp(s_ns, unit="ns", tz="UTC")
    e = (pd.Timestamp(e_ns, unit="ns", tz="UTC") if e_ns
         else pd.Timestamp(os.path.getmtime(d), unit="s", tz="UTC"))

    # Overlap, not start distance: arming mid-match must still link.
    lo = m.start_utc.where(m.start_utc > s, s)
    hi = m.end_utc.where(m.end_utc < e, e)
    overlap = (hi - lo).dt.total_seconds()
    cand = m[overlap >= MIN_OVERLAP_S]
    if cand.empty:
        print(f"skip  {os.path.basename(d)}  no match overlapping "
              f">= {MIN_OVERLAP_S}s")
        skipped += 1
        continue

    ov = overlap[cand.index].sort_values(ascending=False)
    # A session may span several matches. Keep the strongest match as the
    # session's primary label and retain every candidate for reconciliation;
    # sampler.py assigns exact per-sample labels from their wall-clock times.
    best = ov.index[0]
    r = m.loc[best]
    extra = f"  (+{len(ov) - 1} more match(es))" if len(ov) > 1 else ""
    print(f"link  {os.path.basename(d)}  {r.match_id}  {r.playlist_name} / "
          f"{r.map_name} / {r.outcome_label}  overlap={ov.iloc[0]:.0f}s{extra}")
    if not a.dry_run:
        match_ids = [str(m.loc[i, "match_id"]) for i in ov.index]
        meta.update(match_id=r.match_id, match_ids=match_ids,
                    map=r.map_name, mode=r.playlist_name,
                    result=r.outcome_label, overlap_s=float(ov.iloc[0]),
                    joined_utc=pd.Timestamp.now(tz="UTC").isoformat())
        json.dump(meta, open(p, "w"), indent=2)
    linked += 1

print(f"\nlinked {linked}  skipped {skipped}"
      + ("  (dry run, nothing written)" if a.dry_run else ""))
