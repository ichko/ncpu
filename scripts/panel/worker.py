#!/usr/bin/env python3
"""Training panel worker (GPU): renders rollouts and long evals for tape-machine checkpoints.

Every --poll seconds it looks at the newest runs under runs/ (TAPE_*), and for every
checkpoint without a render it writes runs/<run>/panel/<ckpt>/:

    eval.json        1000-cycle survival per (registers, bits): fraction of programs whose
                     memory is still exactly right at cycles 1, 10, 100, 1000, and how many of
                     the survivors hold all-zero memory (random programs drift to zeros)
    steps/           one frame per NCA step for 3 instructions
    long/            one frame per NCA step for --long-cycles instructions (no frames skipped)

Frames are stored as small sprite strips (16 frames each) plus manifest.json with a label
per frame; the page plays them on a canvas (play, pause, step, scrub, speed). Each frame shows, per
program, the model (left) next to the true machine (right); a red border marks a program
whose memory has gone wrong. Requests from the page (runs/panel_jobs/*.json) are
rendered first.

    uv run python scripts/panel/worker.py
"""

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from ncpu.tape_programs import PROGRAMS, programs  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
JOBS = RUNS / "panel_jobs"

ap = argparse.ArgumentParser()
ap.add_argument("--poll", type=int, default=60)
ap.add_argument("--runs", type=int, default=1, help="newest runs to watch")
ap.add_argument("--long-cycles", type=int, default=100)
ap.add_argument("--eval-cycles", type=int, default=1000)
ap.add_argument("--eval-batch", type=int, default=64)
ap.add_argument("--eval-cases", default="", help="registers x bits (default: 4x4,8x4,4x6,2x4; 8-bit runs 4x8,8x8,16x8,32x8)")
ap.add_argument("--eval-instrs", type=int, default=8)
ap.add_argument("--scale", type=int, default=4)
ap.add_argument("--device", default="cuda")
opt = ap.parse_args()

_models = {}


def load(run_dir, ckpt):
    """(T, nca, K): the trainer's namespace built from the run's config, and the model."""
    ck = torch.load(run_dir / ckpt, map_location=opt.device, weights_only=False)
    cfg = ck["config"]
    src = (ROOT / "scripts/train_tape.py").read_text()
    src = src[:src.index("# ── model")]
    argv = sys.argv
    sys.argv = ["train_tape.py"] + [a for k, v in cfg.items() if v is not None and v != ""
                                    for a in (f"--{k.replace('_', '-')}", str(v))]
    sys.argv += ["--device", opt.device, "--ncc-frac", "0", "--live-frac", "0.9"]   # tests: 90% live, scored apart
    T = {"__file__": str(ROOT / "scripts/train_tape.py"), "__name__": "panel"}
    try:
        exec(compile(src, "train_tape.py", "exec"), T)
    finally:
        sys.argv = argv
    a = T["args"]
    nca = T["NeuralCA"](channels=a.channels, hidden_channels=a.hidden, fire_rate=a.fire_rate,
                        alive_threshold=0, zero_initialization=False, kernel_size=a.kernel,
                        perception="static_sobel", padding_type="circular", read_only_dims=[],
                        state_bound=10.0).to(opt.device)
    nca.load_state_dict(ck["nca"])
    T["apply_fire"](nca, cfg)
    nca.eval()
    return T, nca, T["K"], ck.get("step", 0)


def colors(T):
    return {k: np.array(v) for k, v in T["TileLayoutV8"].COLORS.items()}


def rgb(COL, ch0, ins):
    img = np.full(ch0.shape + (3,), 0.5)
    mem = np.abs(ch0) > 0.05
    img[mem] = np.clip((ch0[mem] + 1) / 2, 0, 1)[:, None]
    mag = np.clip(np.stack([ins[0], ins[1], ins[2], -ins[2]]), 0, 1)
    cols = np.stack([COL["A"], COL["B"], COL["R+"], COL["R-"]])
    tint = np.einsum("khw,kc->hwc", mag, cols) / np.maximum(mag.sum(0), 1e-6)[..., None]
    alpha = (mag.max(0) * np.where(mem, 0.5, 1.0))[..., None]
    return img * (1 - alpha) + tint * alpha


def compose(COL, model, truth, bad, label):
    """One frame: per program, model | truth, red border when wrong; a label strip on top."""
    S, pad, gap, top = opt.scale, 3, 12, 18
    h, w = model.shape[2] * S, model.shape[3] * S
    n = model.shape[0]
    W = n * (2 * w + pad + gap) + gap
    im = Image.new("RGB", (W, h + top + 2 * gap), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((gap, 3), label, fill=(0, 0, 0))
    for i in range(n):
        x0 = gap + i * (2 * w + pad + gap)
        for k, src in enumerate((model, truth)):
            tile = np.kron(rgb(COL, src[i, 0], src[i, 1:4]), np.ones((S, S, 1)))
            im.paste(Image.fromarray((np.clip(tile, 0, 1) * 255).astype(np.uint8)), (x0 + k * (w + pad), top + gap))
        if bad[i]:
            d.rectangle([x0 - 3, top + gap - 3, x0 + 2 * w + pad + 2, top + gap + h + 2], outline=(220, 0, 0), width=3)
    return im


class Sheets:
    """Writes frames as they come into small sprite strips (sheet_<k>.png: 16 frames stacked
    vertically, small enough for phones) plus manifest.json with a label per frame. Written to
    <out>.tmp and swapped in when done, so the page never sees a half-written render."""

    PER = 16

    def __init__(self, out):
        self.final = out
        out = out.with_name(out.name + ".tmp")
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        self.out, self.cur, self.n, self.sheets, self.labels = out, [], 0, 0, []

    def add(self, frame, label):
        if len(self.cur) == self.PER:
            self.flush()
        self.cur.append(frame)
        self.labels.append(label)
        self.n += 1

    def replace_last(self, frame):
        self.cur[-1] = frame

    def flush(self):
        if not self.cur:
            return
        self.fw, self.fh = self.cur[0].size
        sheet = Image.new("RGB", (self.fw, len(self.cur) * self.fh), (255, 255, 255))
        for j, f in enumerate(self.cur):
            sheet.paste(f, (0, j * self.fh))
        sheet.save(self.out / f"sheet_{self.sheets}.png", optimize=True)
        self.sheets += 1
        self.cur = []

    def close(self, meta):
        self.flush()
        (self.out / "manifest.json").write_text(json.dumps(dict(
            meta, frames=self.n, fw=self.fw, fh=self.fh, cols=1, per_sheet=self.PER,
            sheets=self.sheets, labels=self.labels)))
        if self.final.exists():
            shutil.rmtree(self.final)
        self.out.rename(self.final)


def named_runs(T, name):
    """The named program's start states: the last instruction is loaded (and done), instruction 0 is next."""
    wb = T["args"].word_bits
    tape, starts = programs(wb)[name]
    n = len(tape)
    g = T["geom"](n, n - 1 - min(T["args"].below, n - 1), wb)
    j = n - 1
    ring = {(j + m) % n: (g.head - (m - 1)) % g.N for m in range(1, n)}
    return [dict(g=g, nr=4, tape=list(tape), ring=ring, inmem=j, regs=tuple(r), dead=False) for r in starts]


@torch.no_grad()
def named_eval(T, nca, K, cycles=1000):
    """First wrong instruction per start state of every named program (None = right for all cycles)."""
    res = {}
    for name in PROGRAMS:
        runs = named_runs(T, name)
        x = T["start_state"](runs)
        fail = [None] * len(runs)
        for c in range(1, cycles + 1):
            runs, _, _, _ = T["cycle_targets"](runs)
            x = nca(x, K)[:, -1]
            ok = (T["decode"](runs, x[:, 0]) == T["want_bits"](runs)).flatten(1).all(1).tolist()
            for i, o in enumerate(ok):
                if not o and fail[i] is None:
                    fail[i] = c
            if all(f is not None for f in fail):
                break
        res[name] = fail
    return res


@torch.no_grad()
def render(T, nca, K, out, kind, cycles, nr, wb, n, show=4, seed=0, every=True, runs=None):
    """every: each NCA step is a frame (no skipping); else one frame per instruction. A program's border turns red at the end of
    the first instruction whose result is wrong."""
    COL = colors(T)
    rng = random.Random(seed)
    runs = runs or [T["fresh_run"](n, nr, rng, kind="random", wb=wb) for _ in range(show)]
    show = len(runs)
    x = T["start_state"](runs)
    truth0 = x[:, :4].cpu().numpy()
    bad = np.zeros(show, bool)
    sh = Sheets(out)
    sh.add(compose(COL, truth0, truth0, bad, "start"), "start")
    fail = [None] * show
    load = T["args"].load_steps
    for c in range(1, cycles + 1):
        runs, t_load, t_mem, t_tape = T["cycle_targets"](runs)
        truth = torch.cat([t_mem[:, None], t_tape], 1).cpu().numpy()
        if every:
            for s in range(K):
                x = nca(x, 1)[:, -1].clone()
                lab = f"instruction {c}/{cycles}  step {s + 1}/{K}  {'load' if s < load else 'execute'}  wrong: {int(bad.sum())}/{show}"
                sh.add(compose(COL, x[:, :4].cpu().numpy(), truth, bad, lab), lab)
        else:
            x = nca(x, K)[:, -1].clone()
            lab = f"instruction {c}/{cycles} (one frame per instruction)  wrong: {int(bad.sum())}/{show}"
            sh.add(compose(COL, x[:, :4].cpu().numpy(), truth, bad, lab), lab)
        ok = (T["decode"](runs, x[:, 0]) == T["want_bits"](runs)).flatten(1).all(1).cpu().numpy()
        for i in range(show):
            if not ok[i] and fail[i] is None:
                fail[i] = c
        bad = np.array([f is not None for f in fail])
        sh.replace_last(compose(COL, x[:, :4].cpu().numpy(), truth, bad, sh.labels[-1]))
    sh.close(dict(kind=kind, regs=nr, bits=wb, instrs=n, cycles=cycles, fail=fail, every=every, ms=40 if every else 80))


def last_frame(nca, x, K, chunk=16):
    """The state after K steps, run in chunks of programs (same result, less GPU memory)."""
    return torch.cat([nca(x[i:i + chunk], K)[:, -1] for i in range(0, len(x), chunk)])


@torch.no_grad()
def long_eval(T, nca, K):
    res = {}
    marks = [1, 10, 100, 1000]
    cases = opt.eval_cases or ("4x8,8x8,16x8,32x8" if T["args"].word_bits == 8 else "4x4,8x4,4x6,2x4")
    for case in cases.split(","):
        nr, wb = (int(v) for v in case.split("x"))
        rng = random.Random(7)
        runs = [T["fresh_run"](opt.eval_instrs, nr, rng, kind="random", wb=wb, horizon=opt.eval_cycles)
                for _ in range(opt.eval_batch)]
        dead = torch.tensor([bool(r.get("dead")) for r in runs], device=opt.device)
        x = T["start_state"](runs)
        alive = torch.ones(len(runs), dtype=torch.bool, device=opt.device)
        curve, dcurve = {}, {}
        for c in range(1, opt.eval_cycles + 1):
            runs, _, _, _ = T["cycle_targets"](runs)
            x = last_frame(nca, x, K)
            alive &= (T["decode"](runs, x[:, 0]) == T["want_bits"](runs)).flatten(1).all(1)
            if c in marks or c == opt.eval_cycles:          # live programs only; dead ones separately
                lv = alive[~dead] if dead.any() else alive
                curve[c] = round(float(lv.float().mean()), 4) if len(lv) else 0.0
                if dead.any():
                    dcurve[c] = round(float(alive[dead].float().mean()), 4)
            if not alive.any():
                for m in marks:
                    curve.setdefault(m, 0.0)
                break
        zeros = [all(v == 0 for v in r["regs"]) for r in runs]
        surv = alive.tolist()
        res[case] = dict(curve=curve, dead_curve=dcurve, n_dead=int(dead.sum()), survivors=int(sum(surv)),
                         survivors_all_zero=int(sum(z and s for z, s in zip(zeros, surv))))
    return res


def ckpts(run):
    cs = sorted(p.name for p in run.glob("nca_0*.pt"))
    return cs + [c for c in ("nca_best.pt",) if (run / c).exists()]


def stamp(run, ck):
    return int((run / ck).stat().st_mtime)


def process(run, ck, job=None):
    T, nca, K, step = load(run, ck)
    a = T["args"]
    if job:
        out = run / "panel" / "jobs" / job["id"]
        render(T, nca, K, out / job["kind"], job["cycles"], job["regs"], job["bits"], job["instrs"],
               show=job.get("show", 4), seed=job.get("seed", 0), every=job.get("every", True))
        return
    base = run / "panel" / ck.replace(".pt", "")
    base.mkdir(parents=True, exist_ok=True)
    render(T, nca, K, base / "steps", "steps", 3, a.eval_regs, a.word_bits, a.eval_instrs)     # quick, first
    render(T, nca, K, base / "long", "long", opt.long_cycles, a.eval_regs, a.word_bits, a.eval_instrs)
    render(T, nca, K, base / "fib", "fib", opt.long_cycles, 4, a.word_bits, len(PROGRAMS["fib"][0]),
           runs=named_runs(T, "fib"))
    t0 = time.time()
    ev = long_eval(T, nca, K)
    progs = named_eval(T, nca, K)
    (base / "eval.json").write_text(json.dumps(dict(step=step, cases=ev, programs=progs, seconds=round(time.time() - t0))))
    (base / "done.json").write_text(json.dumps(dict(mtime=stamp(run, ck), step=step)))
    prune(run)


def prune(run):
    """Keep rollout renders (the big part) for best, the newest 3 checkpoints and every 10th;
    older ones keep only their eval numbers."""
    cks = sorted(d for d in (run / "panel").glob("nca_0*") if d.is_dir())
    keep = set(cks[-3:]) | {d for d in cks if int(d.name[4:]) % (10 * int(json.loads((run / "config.json").read_text())["ckpt_every"] or 1)) == 0}
    for d in cks:
        if d not in keep:
            for sub in ("long", "steps", "fib"):
                if (d / sub).exists():
                    shutil.rmtree(d / sub)


def todo():
    runs = sorted((p for p in RUNS.glob("TAPE_*") if (p / "config.json").exists()),
                  key=lambda p: p.stat().st_mtime, reverse=True)[:opt.runs]
    for run in runs:
        for ck in reversed(ckpts(run)):                     # newest first
            done = run / "panel" / ck.replace(".pt", "") / "done.json"
            if not done.exists() or json.loads(done.read_text())["mtime"] != stamp(run, ck):
                return run, ck
    return None


def main():
    JOBS.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            jobs = sorted(JOBS.glob("*.json"))
            if jobs:
                job = json.loads(jobs[0].read_text())
                job["id"] = jobs[0].stem
                print("job", job, flush=True)
                try:
                    process(RUNS / job["run"], job["ckpt"], job)
                finally:
                    jobs[0].rename(jobs[0].with_suffix(".done"))
                continue
            t = todo()
            if t:
                print("render", t[0].name, t[1], flush=True)
                process(*t)
                continue
        except Exception:
            traceback.print_exc()
        torch.cuda.empty_cache()
        time.sleep(opt.poll)


if __name__ == "__main__":
    main()
