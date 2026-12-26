import csv, io, json, subprocess, sys, threading
from pathlib import Path
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field
from .catalog import TECHNIQUES
from .core import hardware
from .database import db

app = FastAPI(title="LLM Optimization Lab")
jobs, lock = {}, threading.Lock()

class Run(BaseModel):
    technique: str
    model: str | None = Field(None, pattern=r"^[\w.-]+(/[\w.-]+)?$")
    prompt: str = Field("Explain KV caching.", min_length=1, max_length=4000)
    tokens: int = Field(64, ge=2, le=512)
    repeats: int = Field(5, ge=1, le=20)

@app.get("/hardware")
def hw(): return hardware.collect()

@app.get("/techniques")
def techniques():
    return {k: dict(zip(("name", "engine", "model", "how", "limitation"), v)) for k, v in TECHNIQUES.items()}

def execute(job, r):
    out = Path("results/raw") / job
    cmd = [sys.executable, "-m", "app.worker", r.technique, "--out", str(out.resolve()), "--prompt=" + r.prompt,
           "--tokens", str(r.tokens), "--repeats", str(r.repeats)] + (["--model", r.model] if r.model else [])
    try:
        p = subprocess.run(cmd, cwd=Path(__file__).parents[1], capture_output=True, text=True, timeout=3600)
        files = list(out.glob("*.json"))
        for f in files: db.add(json.loads(f.read_text(encoding="utf-8")))
        jobs[job] = {"state": "done" if p.returncode == 0 and files else "failed", "log": (p.stdout + p.stderr)[-3000:]}
    except Exception as exc:
        jobs[job] = {"state": "failed", "log": str(exc)}
    finally:
        lock.release()

@app.post("/experiments", status_code=202)
def start(r: Run):
    if TECHNIQUES.get(r.technique, (0, ""))[1] != "hf":
        raise HTTPException(400, "Only Transformers experiments run here. Use the Colab notebook for vLLM.")
    if not lock.acquire(blocking=False): raise HTTPException(409, "Another experiment is running")
    job = str(len(jobs) + 1) + "_" + r.technique + "_" + str(threading.get_ident())
    jobs[job] = {"state": "running", "log": ""}
    threading.Thread(target=execute, args=(job, r), daemon=True).start()
    return {"job": job}

@app.get("/jobs/{job}")
def job_status(job: str):
    if job not in jobs: raise HTTPException(404)
    return jobs[job]

@app.get("/experiments")
def experiments(): return db.all_records()

@app.post("/import")
def import_result(record: dict):
    try: db.add(record)
    except ValueError as exc: raise HTTPException(422, str(exc))
    return {"id": record["id"]}

@app.delete("/experiments/{i}")
def remove(i: str):
    if not db.delete(i): raise HTTPException(404)
    return {"deleted": i}

def rows():
    return [{"id": r["id"], "date": r["started_at"], "technique": r["technique"], "model": r["model"], "variant": v["name"],
             "status": v["status"], "gpu": ", ".join(g["name"] for g in r["hardware"].get("torch", {}).get("gpus", [])) or "CPU",
             "tokens_cfg": r["config"].get("max_new_tokens"), "error": v.get("error"),
             **{k: x for k, x in v.get("metrics", {}).items() if k != "raw"}}
            for r in db.all_records() for v in r["variants"]]

@app.get("/results")
def results(): return rows()

@app.get("/export.csv")
def export():
    data, buf = rows(), io.StringIO()
    w = csv.DictWriter(buf, sorted({k for d in data for k in d}))
    w.writeheader(); w.writerows(data)
    return Response(buf.getvalue(), media_type="text/csv")
