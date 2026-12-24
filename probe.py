"""List playlist ids by frequency, then names for those ids only."""
import json, os, shutil, sqlite3, sys, tempfile

src = sys.argv[1] if len(sys.argv) > 1 else os.path.expandvars(
    r"%LOCALAPPDATA%\OpenSpartan.Workshop\data\2533274858652882.db")

tmp = os.path.join(tempfile.gettempdir(), "osw_probe3_copy.db")
shutil.copy2(src, tmp)
con = sqlite3.connect(tmp)

print("-- playlist ids by frequency")
ids = []
for pid, n in con.execute(
        "select json_extract(MatchInfo, '$.Playlist.AssetId') as pid, count(*) as n "
        "from MatchStats group by pid order by n desc limit 30"):
    ids.append(pid)
    print(f"   {pid}  {n}")

print("\n-- names for those ids")
q = ",".join("?" * len(ids))
found = set()
for aid, name in con.execute(
        f"select AssetId, PublicName from Playlists where AssetId in ({q})", ids):
    found.add(aid)
    print(f"   {aid}  {name}")
for pid in ids:
    if pid not in found:
        print(f"   {pid}  <not in Playlists table>")

print("\n-- all playlist names containing ranked/arena/competitive")
for aid, name in con.execute(
        "select AssetId, PublicName from Playlists "
        "where lower(PublicName) like '%rank%' or lower(PublicName) like '%arena%'"):
    print(f"   {aid}  {name}")

print("\n-- PlaylistCSRSnapshots")
for row in con.execute("select PlaylistId, PlaylistVersion, SnapshotTimestamp, Value "
                       "from PlaylistCSRSnapshots"):
    print("  ", row)

print("\n-- player outcome code counts")
counts = {}
for (players,) in con.execute("select Players from MatchStats limit 500"):
    for p in json.loads(players or "[]"):
        o = p.get("Outcome")
        counts[o] = counts.get(o, 0) + 1
print("  ", counts)

con.close()
os.remove(tmp)
