"""Dump SQLite schema and row counts from a copy, leaving the original untouched."""
import glob, os, shutil, sqlite3, sys, tempfile

root = sys.argv[1] if len(sys.argv) > 1 else os.path.expandvars(
    r"%LOCALAPPDATA%\OpenSpartan.Workshop")

cands = []
for pat in ("*.db", "*.sqlite", "*.sqlite3", "*.db3"):
    cands += glob.glob(os.path.join(root, "**", pat), recursive=True)
if not cands:
    sys.exit(f"no database file found under {root}")

for src in cands:
    print(f"=== {src}  ({os.path.getsize(src) / 1e6:.1f} MB)")
    tmp = os.path.join(tempfile.gettempdir(), "osw_schema_copy.db")
    shutil.copy2(src, tmp)
    con = sqlite3.connect(tmp)
    print("-- schema")
    for name, sql in con.execute(
            "select name, sql from sqlite_master where sql is not null "
            "order by type, name"):
        print(sql.strip() + ";")
    print("-- row counts")
    for (name,) in con.execute(
            "select name from sqlite_master where type='table' order by name"):
        try:
            n = con.execute(f'select count(*) from "{name}"').fetchone()[0]
        except Exception as e:
            n = f"error: {e}"
        print(f"   {name}: {n}")
    con.close()
    os.remove(tmp)
    print()
