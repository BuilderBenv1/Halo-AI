"""Build a per-match derived table for one player. Read-only on the source db."""
import os, shutil, sqlite3, sys, tempfile

import pandas as pd

DB = sys.argv[1] if len(sys.argv) > 1 else os.path.expandvars(
    r"%LOCALAPPDATA%\OpenSpartan.Workshop\data\2533274858652882.db")
OUT = sys.argv[2] if len(sys.argv) > 2 else "matches.csv"
XUID = os.path.basename(DB).split(".")[0]

RANKED = {
    "edfef3ac-9cbe-4fa2-b949-8f29deafd483", "f7f30787-f607-436b-bdec-44c65bc2ecef",
    "dcb2e24e-05fb-4390-8076-32a0cdb4326e", "fa5aa2a3-2428-4912-a023-e1eeea7b877c",
    "57e417dd-7366-4dda-9bdd-2802151d5e81", "7c60fb3e-656c-4ada-a085-293562642e50",
    "6233381c-fc96-40b9-b1ff-f6a4de72dd7a", "a883e7e1-9aca-4296-9009-3733a0ca8081",
    "28bfa5f4-89b0-47dc-86e8-1a7cc5b593fc", "6dc5f699-d6d9-41c4-bdf8-7ae11dec2d1b",
    "f3738fae-bd09-4fd1-9dea-e32f546bbbfd", "c94cb508-2fbd-450a-81db-bb74f7741d45",
    "a4a4453c-7a91-4b27-b952-2456c5ce3205", "71734db4-4b8e-4682-9206-62b6eff92582",
}
OUTCOME = {1: "tie", 2: "win", 3: "loss", 4: "incomplete"}

tmp = os.path.join(tempfile.gettempdir(), "osw_matches_copy.db")
shutil.copy2(DB, tmp)
con = sqlite3.connect(tmp)

SQL = """
with me as (
  select m.MatchId                                   as match_id,
         json_extract(m.MatchInfo,'$.StartTime')     as start_utc,
         json_extract(m.MatchInfo,'$.EndTime')       as end_utc,
         json_extract(m.MatchInfo,'$.Duration')      as duration_iso,
         json_extract(m.MatchInfo,'$.Playlist.AssetId')       as playlist_id,
         json_extract(m.MatchInfo,'$.MapVariant.AssetId')     as map_id,
         json_extract(m.MatchInfo,'$.UgcGameVariant.AssetId') as variant_id,
         p.value                                     as player
  from MatchStats m, json_each(m.Players) p
  where json_extract(p.value,'$.PlayerId') = ?
)
select me.match_id, me.start_utc, me.end_utc, me.duration_iso,
       me.playlist_id, pl.PublicName as playlist_name,
       me.map_id, mp.PublicName as map_name,
       me.variant_id, gv.PublicName as variant_name,
       json_extract(me.player,'$.Outcome')  as outcome,
       json_extract(me.player,'$.LastTeamId') as team_id,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.Kills')   as kills,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.Deaths')  as deaths,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.Assists') as assists,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.Accuracy') as accuracy,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.ShotsFired') as shots_fired,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.ShotsHit') as shots_hit,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.DamageDealt') as damage_dealt,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.DamageTaken') as damage_taken,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.HeadshotKills') as headshot_kills,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.MeleeKills') as melee_kills,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.GrenadeKills') as grenade_kills,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.PowerWeaponKills') as power_weapon_kills,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.CalloutAssists') as callout_assists,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.Suicides') as suicides,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.Betrayals') as betrayals,
       json_extract(me.player,'$.PlayerTeamStats[0].Stats.CoreStats.MaxKillingSpree') as max_killing_spree
from me
left join (select AssetId, min(PublicName) as PublicName from Playlists group by AssetId) pl
       on pl.AssetId = me.playlist_id
left join (select AssetId, min(PublicName) as PublicName from Maps group by AssetId) mp
       on mp.AssetId = me.map_id
left join (select AssetId, min(PublicName) as PublicName from GameVariants group by AssetId) gv
       on gv.AssetId = me.variant_id
"""

df = pd.read_sql_query(SQL, con, params=(f"xuid({XUID})",))
total = con.execute("select count(*) from MatchStats").fetchone()[0]
con.close()
os.remove(tmp)

print(f"source matches: {total}   extracted rows: {len(df)}")
if len(df) != total:
    sys.exit(f"row count mismatch — {len(df)} != {total}, a join is fanning out")
if df.match_id.duplicated().any():
    sys.exit("duplicate match ids present")

named = df.playlist_name.notna().sum()
print(f"playlist named: {named} / {len(df)}")
if named < len(df) * 0.95:
    sys.exit(f"only {named} rows named — lookup is dropping rows")

def iso_seconds(s):
    if not s or not s.startswith("PT"):
        return None
    t, num = 0.0, ""
    for ch in s[2:]:
        if ch.isdigit() or ch == ".":
            num += ch
        elif ch == "H":
            t += float(num) * 3600; num = ""
        elif ch == "M":
            t += float(num) * 60; num = ""
        elif ch == "S":
            t += float(num); num = ""
    return round(t, 2)

df["duration_s"] = df.duration_iso.map(iso_seconds)
df["start_utc"] = pd.to_datetime(df.start_utc, utc=True, errors="coerce")
df["end_utc"] = pd.to_datetime(df.end_utc, utc=True, errors="coerce")
df["is_ranked"] = df.playlist_id.isin(RANKED)
df["outcome_label"] = df.outcome.map(OUTCOME)
df["kd"] = df.kills / df.deaths.clip(lower=1)
df["kda"] = (df.kills + df.assists / 3) / df.deaths.clip(lower=1)

cols = ["match_id", "start_utc", "end_utc", "duration_s", "playlist_id",
        "playlist_name", "is_ranked", "map_name", "variant_name",
        "outcome", "outcome_label", "team_id", "kills", "deaths", "assists",
        "kd", "kda", "accuracy", "shots_fired", "shots_hit", "damage_dealt",
        "damage_taken", "headshot_kills", "melee_kills", "grenade_kills",
        "power_weapon_kills", "callout_assists", "suicides", "betrayals",
        "max_killing_spree"]
df[cols].sort_values("start_utc").to_csv(OUT, index=False)

r = df[df.is_ranked]
print(f"rows: {len(df)}  ranked: {len(r)}  ({len(df) - len(r)} non-ranked)")
print(f"wrote {OUT}\n")
print("-- outcome")
print(df.outcome_label.fillna("?").value_counts().to_string())
print("\n-- ranked kd by playlist")
print(r.groupby(r.playlist_name.fillna("<none>")).kd.agg(["count", "mean"]).round(3).to_string())
