#!/usr/bin/env python3
"""Show the newest matches in the Workshop database."""
import glob
import json
import sqlite3

db = glob.glob(r"C:\Users\theka\AppData\Local\OpenSpartan.Workshop\data\*.db")[0]
c = sqlite3.connect(db)
rows = c.execute(
    "select MatchId, json_extract(MatchInfo,'$.StartTime'), json_extract(MatchInfo,'$.Playlist.AssetId') "
    "from MatchStats order by rowid desc limit 5"
).fetchall()
for mid, start, pl in rows:
    print(mid, start, pl)
print("total", c.execute("select count(*) from MatchStats").fetchone()[0])