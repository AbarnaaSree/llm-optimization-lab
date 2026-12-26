import json, os, sqlite3
from contextlib import closing

def connect():
    path = os.environ.get("DATABASE_PATH", "results/lab.db")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE IF NOT EXISTS experiments(id TEXT PRIMARY KEY, technique TEXT, model TEXT, status TEXT, started_at TEXT, payload TEXT)")
    return c

def add(r):
    missing = {"id", "technique", "model", "status", "started_at", "variants", "hardware", "config"} - set(r)
    if missing: raise ValueError(f"Not a result file, missing: {sorted(missing)}")
    with closing(connect()) as c, c:
        c.execute("INSERT OR REPLACE INTO experiments VALUES(?,?,?,?,?,?)",
                  (r["id"], r["technique"], r["model"], r["status"], r["started_at"], json.dumps(r)))

def all_records():
    with closing(connect()) as c:
        return [json.loads(x[0]) for x in c.execute("SELECT payload FROM experiments ORDER BY started_at DESC")]

def delete(i):
    with closing(connect()) as c, c:
        return c.execute("DELETE FROM experiments WHERE id=?", (i,)).rowcount
