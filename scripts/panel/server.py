#!/usr/bin/env python3
"""Training panel server (CPU only, stdlib): serves index.html and a small JSON API.

    GET  /api/runs                      tape runs, newest first
    GET  /api/run?name=R                config, eval metrics, downsampled train log, checkpoints
    GET  /api/system                    RAM, swap, CPU, GPU, and the training process
    GET  /api/notes                     the change log
    POST /api/notes   {text}            add a note
    POST /api/render  {run, ckpt, kind, cycles, regs, bits, instrs}   queue a render for the worker
    GET  /runs/...                      panel files (sprite sheets, manifests) under runs/<run>/panel

    uv run python scripts/panel/server.py --host 192.168.0.143 --port 8770
"""

import argparse
import json
import shutil
import subprocess
import time
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import psutil

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
HERE = Path(__file__).resolve().parent
NOTES = RUNS / "panel_notes.jsonl"

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="192.168.0.143")
ap.add_argument("--port", type=int, default=8770)
opt = ap.parse_args()


def read_jsonl(p, every=1, keys=None):
    out = []
    if not p.exists():
        return out
    with p.open() as f:
        for i, line in enumerate(f):
            if i % every:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out.append({k: r.get(k) for k in keys} if keys else r)
    return out


def runs():
    rs = sorted((p for p in [*RUNS.glob("TAPE_*"), *RUNS.glob("STAMP_*")] if (p / "metrics.jsonl").exists() or (p / "train.jsonl").exists()),
                key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for p in rs[:40]:
        m = read_jsonl(p / "metrics.jsonl")
        tl = p / "train.jsonl"
        last = tl.stat().st_mtime if tl.exists() else p.stat().st_mtime
        step = m[-1]["step"] if m else 0
        if tl.exists():                                      # the train log is ahead of the evals
            with tl.open("rb") as f:
                f.seek(max(0, tl.stat().st_size - 4096))
                tail = [ln for ln in f.read().decode(errors="ignore").splitlines() if ln.startswith("{")]
            if tail:
                try:
                    step = max(step, json.loads(tail[-1])["step"])
                except (json.JSONDecodeError, KeyError):
                    pass
        out.append(dict(name=p.name, mtime=int(last), evals=len(m), step=step, live=time.time() - last < 300))
    return out


def parent_of(p):
    """The run this one was warm-started from (its --init-from lies in another run's folder)."""
    try:
        src = json.loads((p / "config.json").read_text()).get("init_from") or ""
    except Exception:
        return None
    parts = Path(src).parts
    if len(parts) >= 2 and parts[0] == "runs" and parts[1] != p.name and (RUNS / parts[1]).is_dir():
        par = RUNS / parts[1]
        try:                                              # only runs of the current trainer (they log --bits)
            if "bits" in json.loads((par / "config.json").read_text()):
                return par
        except Exception:
            pass
    return None
    return None


def lineage(p, depth=0):
    """train rows, eval rows and checkpoint evals of this run with its ancestors before it,
    steps continued across restarts (a run starts at the last eval step of its parent)."""
    train, metrics, evals, offset = [], [], [], 0
    par = parent_of(p) if depth < 30 else None
    if par:
        train, metrics, evals, _ = lineage(par, depth + 1)
        offset = max([r["step"] for r in metrics] + [0])
    tl = p / "train.jsonl"
    n = sum(1 for _ in tl.open()) if tl.exists() else 0
    keys = ["step", "t", "loss", "load", "mem", "tape", "grad_norm", "n", "nr", "wb", "nc", "batch_ok", "pool", "mean_depth"]
    own_t = [dict(r, step=r["step"] + offset, run=p.name) for r in read_jsonl(tl, every=max(1, n // 1500), keys=keys)]
    own_m = [dict(r, step=r["step"] + offset, run=p.name) for r in read_jsonl(p / "metrics.jsonl")]
    own_e = []
    for ev in sorted((p / "panel").glob("nca_0*/eval.json")) if (p / "panel").exists() else []:
        e = json.loads(ev.read_text())
        own_e.append(dict(e, step=e["step"] + offset, run=p.name))
    cut = own_m[0]["step"] if own_m else offset + 1
    return ([r for r in train if r["step"] < cut] + own_t, [r for r in metrics if r["step"] < cut] + own_m,
            [e for e in evals if e["step"] < cut] + own_e, offset)


def run_info(name):
    p = RUNS / name
    if not p.is_dir() or "/" in name:
        return None
    tl = p / "train.jsonl"
    n = sum(1 for _ in tl.open()) if tl.exists() else 0
    keys = ["step", "t", "loss", "load", "mem", "tape", "grad_norm", "n", "nr", "wb", "nc", "batch_ok", "pool", "mean_depth"]
    train = read_jsonl(tl, every=max(1, n // 1500), keys=keys)
    cks = []
    for c in sorted(p.glob("nca_*.pt")):
        if c.name in ("nca_latest.pt", "nca_last.pt"):     # the worker renders numbered checkpoints and best
            continue
        name_ = c.stem
        pdir = p / "panel" / name_
        ev = pdir / "eval.json"
        cks.append(dict(name=c.name, mtime=int(c.stat().st_mtime), size=c.stat().st_size,
                        rendered=(pdir / "long" / "manifest.json").exists(),
                        eval=json.loads(ev.read_text()) if ev.exists() else None))
    jobs = []
    jd = p / "panel" / "jobs"
    if jd.exists():
        for j in sorted(jd.iterdir(), key=lambda q: q.stat().st_mtime, reverse=True):
            for kind in j.iterdir():
                if (kind / "manifest.json").exists():
                    jobs.append(dict(id=j.name, kind=kind.name, path=f"/runs/{name}/panel/jobs/{j.name}/{kind.name}"))
    pending = [json.loads(q.read_text()) for q in (RUNS / "panel_jobs").glob("*.json")] if (RUNS / "panel_jobs").exists() else []
    train, metrics, evals, offset = lineage(p)
    renders, q, off_chain = [], p, []
    while q is not None and len(off_chain) < 30:
        off_chain.append(q)
        q = parent_of(q)
    for q in off_chain:                                   # this run first, then its parents
        for d in sorted((q / "panel").glob("nca_*"), reverse=True) if (q / "panel").exists() else []:
            kinds = [k for k in ("long", "fib", "steps") if (d / k / "manifest.json").exists()]
            if kinds:
                ev = d / "eval.json"
                e = json.loads(ev.read_text()) if ev.exists() else {}
                ck = q / f"{d.name}.pt"
                renders.append(dict(run=q.name, ckpt=d.name, kinds=kinds, step=e.get("step") or (json.loads((d / "done.json").read_text()).get("step") if (d / "done.json").exists() else None),
                                    saved=int((d / kinds[0] / "manifest.json").stat().st_mtime),
                                    acc_case=next(iter(e.get("cases") or {}), None),
                                    acc=next(iter((e.get("cases") or {}).values()), {}).get("curve", {}).get("1000"),
                                    programs=e.get("programs")))
    return dict(name=name, config=json.loads((p / "config.json").read_text()), offset=offset,
                metrics=metrics, train=train, evals=evals, ckpts=cks, jobs=jobs, renders=renders,
                pending=[j for j in pending if j.get("run") == name])


def gpu():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        u, t, util, temp, pw = [float(v) for v in q.strip().split(",")]
        return dict(mem_used=u, mem_total=t, util=util, temp=temp, power=pw)
    except Exception:
        return None


_du = {"t": 0, "gb": 0.0}


def runs_gb():
    if time.time() - _du["t"] > 300:                     # du of runs/ at most every 5 minutes
        try:
            out = subprocess.run(["du", "-sb", str(RUNS)], capture_output=True, text=True, timeout=60).stdout
            _du.update(t=time.time(), gb=round(int(out.split()[0]) / 2 ** 30, 1))
        except Exception:
            pass
    return _du["gb"]


def system():
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    du = shutil.disk_usage(RUNS)
    procs = []
    for pr in psutil.process_iter(["pid", "cmdline", "memory_info", "create_time"]):
        cl = " ".join(pr.info["cmdline"] or [])
        if ("train_tape.py" in cl or "panel/worker.py" in cl) and "uv run" not in cl and "python" in cl.split()[0]:
            procs.append(dict(pid=pr.info["pid"], what="train" if "train_tape" in cl else "worker",
                              rss_gb=round(pr.info["memory_info"].rss / 2 ** 30, 2),
                              up_h=round((time.time() - pr.info["create_time"]) / 3600, 2)))
    return dict(ram_used_gb=round((vm.total - vm.available) / 2 ** 30, 1), ram_total_gb=round(vm.total / 2 ** 30, 1),
                ram_avail_gb=round(vm.available / 2 ** 30, 1), swap_used_gb=round(sw.used / 2 ** 30, 1),
                cpu=psutil.cpu_percent(), gpu=gpu(), procs=procs, t=int(time.time()),
                disk_used_gb=round(du.used / 2 ** 30), disk_total_gb=round(du.total / 2 ** 30),
                disk_free_gb=round(du.free / 2 ** 30), runs_gb=runs_gb())


class H(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            return self.file(HERE / "index.html", "text/html")
        if u.path == "/api/runs":
            return self.send_json(runs())
        if u.path == "/api/run":
            r = run_info(q.get("name", [""])[0])
            return self.send_json(r) if r else self.send_json({"error": "no run"}, 404)
        if u.path == "/api/system":
            return self.send_json(system())
        if u.path == "/api/notes":
            return self.send_json(read_jsonl(NOTES))
        if u.path.startswith("/runs/"):
            p = (ROOT / u.path.lstrip("/")).resolve()
            if RUNS in p.parents and "/panel/" in str(p) and p.is_file():
                ct = {".png": "image/png", ".mp4": "video/mp4"}.get(p.suffix, "application/json")
                return self.file(p, ct, cache=p.suffix in (".png", ".mp4"))
        self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if u.path == "/api/notes":
            rec = dict(t=int(time.time()), text=str(body.get("text", ""))[:2000])
            with NOTES.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            return self.send_json(rec)
        if u.path == "/api/render":
            run, ck = str(body.get("run", "")), str(body.get("ckpt", ""))
            if "/" in run or "/" in ck or not (RUNS / run / ck).exists():
                return self.send_json({"error": "bad run/ckpt"}, 400)
            every = bool(body.get("every", True))
            job = dict(run=run, ckpt=ck, kind="long" if body.get("kind") == "long" else "steps", every=every,
                       cycles=max(1, min(int(body.get("cycles", 100)), 300 if every else 2000)),
                       regs=max(2, min(int(body.get("regs", 4)), 16)),
                       bits=max(2, min(int(body.get("bits", 4)), 8)),
                       instrs=max(2, min(int(body.get("instrs", 8)), 64)),
                       show=max(1, min(int(body.get("show", 4)), 8)), t=int(time.time()))
            (RUNS / "panel_jobs").mkdir(exist_ok=True)
            jid = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:4]
            (RUNS / "panel_jobs" / f"{jid}.json").write_text(json.dumps(job))
            return self.send_json(dict(job, id=jid))
        self.send_json({"error": "not found"}, 404)

    def file(self, p, ct, cache=False):
        """Serves a file; honours Range requests (phones stream video with them)."""
        size = p.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].split(",")[0].partition("-")
            if a:
                start, end = int(a), int(b) if b else size - 1
            else:
                start = size - int(b)
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ct)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
        self.end_headers()
        with p.open("rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)


if __name__ == "__main__":
    print(f"panel on http://{opt.host}:{opt.port}", flush=True)
    ThreadingHTTPServer((opt.host, opt.port), H).serve_forever()
