"""Web app: upload an object STL, get the stitched PLY back, watch the run live.

    uvicorn web.app:app --host 0.0.0.0 --port 8000

POST /runs                    multipart: file=<STL>, seed=<int>   -> {"id": ...}
POST /runs/sample             form: name=<test object>, seed=<int> -> {"id": ...}
GET  /runs                    recent runs
GET  /runs/{id}               status, phase, progress, result
GET  /runs/{id}/scan.ply      the stitched point cloud (the deliverable)
GET  /runs/{id}/report        HTML report
GET  /runs/{id}/replay.jsonl  recorded events for the viewer
WS   /runs/{id}/live          replay events streamed as the run writes them

Runs go through one worker at a time (a 787 run needs most of the machine's memory).
The uploaded STL is handed to run.py, whose simulator side is the only code that opens it.
"""
import asyncio
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("HANGAR_RUNS_DIR", ROOT / "runs" / "web"))
STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD = 300 * 1024 * 1024
PHASE_PROGRESS = {"queued": 0.0, "start": 0.02, "search": 0.05, "patrol": 0.10, "plan": 0.35,
                  "trackers": 0.40, "scan": 0.45, "register": 0.80, "merge": 0.88, "report": 0.95,
                  "done": 1.0, "failed": 1.0}
SAMPLES = ("tilted_plate", "cavity_box", "pipe", "bracket")

app = FastAPI(title="Hangar scan")
jobs: "queue.Queue[str]" = queue.Queue()
state_lock = threading.Lock()
RUNS.mkdir(parents=True, exist_ok=True)


# --- run bookkeeping (a small JSON file per run, so a restart keeps the history) --------
def meta_path(rid):
    return RUNS / rid / "meta.json"


def read_meta(rid):
    p = meta_path(rid)
    if not re.fullmatch(r"[0-9a-f]{12}", rid) or not p.exists():
        raise HTTPException(404, "unknown run")
    return json.loads(p.read_text())


def write_meta(rid, **upd):
    with state_lock:
        p = meta_path(rid)
        m = json.loads(p.read_text()) if p.exists() else {}
        m.update(upd)
        p.write_text(json.dumps(m))
        return m


def last_phase(rid):
    """Latest phase and simulated time from replay.jsonl (cheap: reads the file tail)."""
    p = RUNS / rid / "replay.jsonl"
    if not p.exists():
        return None, 0.0
    with p.open("rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 200_000))
        lines = f.read().decode(errors="ignore").splitlines()
    phase, t = None, 0.0
    for ln in lines[1:] if len(lines) > 1 else lines:
        try:
            e = json.loads(ln)
        except ValueError:
            continue
        t = max(t, e.get("t", 0.0) or 0.0)
        if e.get("e") == "phase":
            phase = (e["name"], e["label"])
    return phase, t


def worker():
    while True:
        rid = jobs.get()
        d = RUNS / rid
        m = write_meta(rid, state="running", started=time.time())
        stl = d / "object.stl"
        cmd = [sys.executable, str(ROOT / "run.py"), "--object", str(stl), "--out", str(d / "scan.ply"),
               "--run-dir", str(d), "--seed", str(m.get("seed", 0)), "--replay"]
        with (d / "stdout.log").open("w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        if rc == 0:
            write_meta(rid, state="report")
            subprocess.call([sys.executable, "-m", "eval.report", str(d), str(stl)], cwd=ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            write_meta(rid, state="done", finished=time.time())
        else:
            with (d / "replay.jsonl").open("a") as f:
                f.write(json.dumps({"e": "phase", "name": "failed", "label": "Run failed (see the report log)"}) + "\n")
            (d / "report.html").write_text("<pre>" + (d / "stdout.log").read_text()[-20000:]
                                           .replace("<", "&lt;") + "</pre>")
            write_meta(rid, state="failed", finished=time.time())


@app.on_event("startup")
def startup():
    # runs that were in flight when the server stopped are marked failed; queued ones resume
    for d in sorted(RUNS.iterdir(), key=lambda p: p.stat().st_mtime):
        if (d / "meta.json").exists():
            m = json.loads((d / "meta.json").read_text())
            if m.get("state") in ("running", "report"):
                write_meta(d.name, state="failed")
            elif m.get("state") == "queued":
                jobs.put(d.name)
    threading.Thread(target=worker, daemon=True).start()


def new_run(name, seed):
    rid = uuid.uuid4().hex[:12]
    (RUNS / rid).mkdir(parents=True)
    write_meta(rid, id=rid, name=name, seed=seed, state="queued", created=time.time())
    return rid


# --- API ----------------------------------------------------------------------------------
@app.post("/runs")
async def create_run(file: UploadFile = File(...), seed: int = Form(0)):
    if not (file.filename or "").lower().endswith(".stl"):
        raise HTTPException(400, "please upload an .stl file")
    rid = new_run(Path(file.filename).name, seed)
    size = 0
    with (RUNS / rid / "object.stl").open("wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                raise HTTPException(413, "file too large (300 MB max)")
            f.write(chunk)
    jobs.put(rid)
    return {"id": rid}


@app.post("/runs/sample")
def create_sample(name: str = Form("tilted_plate"), seed: int = Form(3)):
    if name not in SAMPLES:
        raise HTTPException(400, f"sample must be one of {SAMPLES}")
    from eval.test_objects import make            # test objects live on the eval side
    rid = new_run(f"sample: {name} (seed {seed})", seed)
    src = make(name, RUNS / rid, seed=seed)
    Path(src).rename(RUNS / rid / "object.stl")
    jobs.put(rid)
    return {"id": rid}


def status(rid):
    m = read_meta(rid)
    phase, t = last_phase(rid)
    name = m["state"] if m["state"] in ("queued", "failed", "done", "report") else (phase[0] if phase else "start")
    label = {"queued": "Waiting for the runs ahead", "report": "Writing the report", "done": "Done"}.get(
        name, phase[1] if phase else "Starting")
    out = {**m, "phase": name, "label": label, "progress": PHASE_PROGRESS.get(name, 0.5), "sim_time_s": t}
    if m["state"] == "queued":
        out["queue_position"] = list(jobs.queue).index(rid) + 1 if rid in jobs.queue else None
    r = RUNS / rid / "result.json"
    if r.exists() and m["state"] in ("done", "report"):
        out["result"] = json.loads(r.read_text())
    return out


@app.get("/runs")
def list_runs():
    ds = sorted((d for d in RUNS.iterdir() if (d / "meta.json").exists()), key=lambda p: -p.stat().st_mtime)
    return [status(d.name) for d in ds[:30]]


@app.get("/runs/{rid}")
def get_run(rid: str):
    return status(rid)


def run_file(rid, name, media=None, download=None):
    read_meta(rid)
    p = RUNS / rid / name
    if not p.exists():
        raise HTTPException(404, f"{name} not ready")
    return FileResponse(p, media_type=media, filename=download)


@app.get("/runs/{rid}/scan.ply")
def get_ply(rid: str):
    return run_file(rid, "scan.ply", "application/octet-stream", f"scan_{rid}.ply")


@app.get("/runs/{rid}/report", response_class=HTMLResponse)
def get_report(rid: str):
    return run_file(rid, "report.html", "text/html")


@app.get("/runs/{rid}/object.stl")
def get_object(rid: str):
    """For the viewer only (draws the object so the scan can be seen on it)."""
    return run_file(rid, "object.stl", "model/stl")


@app.get("/runs/{rid}/replay.jsonl")
def get_replay(rid: str):
    return run_file(rid, "replay.jsonl", "application/x-ndjson")


@app.websocket("/runs/{rid}/live")
async def live(ws: WebSocket, rid: str):
    await ws.accept()
    try:
        read_meta(rid)
    except HTTPException:
        await ws.close(code=4404)
        return
    p = RUNS / rid / "replay.jsonl"
    pos, buf = 0, b""
    try:
        while True:
            if p.exists():
                with p.open("rb") as f:
                    f.seek(pos)
                    data = f.read(4 << 20)
                    pos += len(data)
                buf += data
                *lines, buf = buf.split(b"\n")
                if lines:
                    await ws.send_text("\n".join(ln.decode() for ln in lines if ln))
                if len(data) == 4 << 20:
                    continue
            st = read_meta(rid)["state"]
            if st in ("done", "failed") and (not p.exists() or pos >= p.stat().st_size):
                await ws.send_text(json.dumps({"e": "eof", "state": st}))
                break
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        return
    await ws.close()


@app.get("/hangar.stl")
def hangar():
    return FileResponse(ROOT / "assets" / "hangar.stl", media_type="model/stl")


@app.get("/healthz")
def health():
    return {"ok": True, "queued": jobs.qsize()}


@app.get("/")
def index():
    return RedirectResponse("/index.html")


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
