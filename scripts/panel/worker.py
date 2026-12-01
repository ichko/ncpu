#!/usr/bin/env python3
"""Training panel worker (GPU): renders rollouts and long evals for tape-machine checkpoints.

Every --poll seconds it looks at the newest runs under runs/ (TAPE_*), and for every
checkpoint without a render it writes runs/<run>/panel/<ckpt>/:

    eval.json        1000-cycle survival per (registers, bits): fraction of programs whose
                     memory is still exactly right at cycles 1, 10, 100, 1000, and how many of
                     the survivors hold all-zero memory (random programs drift to zeros)
    steps/           one frame per NCA step for 3 instructions (load / execute visible)
    long/            one frame per instruction cycle for --long-cycles cycles

Frames are stored as sprite sheets (sheet_<k>.png, --per-sheet frames each) plus
manifest.json, so the page can pause, step and change speed. Each frame shows, per
program, the model (left) next to the true machine (right); a red border marks a program
whose memory has gone wrong. Requests from the page (runs/panel_jobs/*.json) are
rendered first.

    uv run python scripts/panel/worker.py
"""

import argparse
import json
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
JOBS = RUNS / "panel_jobs"

ap = argparse.ArgumentParser()
ap.add_argument("--poll", type=int, default=60)
ap.add_argument("--runs", type=int, default=1, help="newest runs to watch")
ap.add_argument("--long-cycles", type=int, default=300)
ap.add_argument("--eval-cycles", type=int, default=1000)
ap.add_argument("--eval-batch", type=int, default=64)
ap.add_argument("--eval-cases", default="4x4,8x4,4x6,2x4", help="registers x bits")
ap.add_argument("--eval-instrs", type=int, default=8)
ap.add_argument("--per-sheet", type=int, default=64)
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
    sys.argv += ["--device", opt.device, "--ncc-frac", "0"]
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


def save_frames(out, frames, labels, meta):
    out.mkdir(parents=True, exist_ok=True)
    fw, fh = frames[0].size
    per = opt.per_sheet
    cols = 8
    sheets = 0
    for s in range(0, len(frames), per):
        chunk = frames[s:s + per]
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * fw, rows * fh), (255, 255, 255))
        for j, f in enumerate(chunk):
            sheet.paste(f, ((j % cols) * fw, (j // cols) * fh))
        sheet.save(out / f"sheet_{sheets}.png", optimize=True)
        sheets += 1
    (out / "manifest.json").write_text(json.dumps(dict(meta, frames=len(frames), fw=fw, fh=fh, cols=cols,
                                                       per_sheet=per, sheets=sheets, labels=labels)))


@torch.no_grad()
def render(T, nca, K, out, kind, cycles, nr, wb, n, show=4, seed=0):
    COL = colors(T)
    rng = random.Random(seed)
    runs = [T["fresh_run"](n, nr, rng, kind="random", wb=wb) for _ in range(show)]
    x = T["start_state"](runs)
    truth0 = x[:, :4].cpu().numpy()
    bad = np.zeros(show, bool)
    frames, labels = [compose(COL, truth0, truth0, bad, f"{kind}: start")], ["start"]
    fail = [None] * show
    for c in range(1, cycles + 1):
        runs, t_load, t_mem, t_tape = T["cycle_targets"](runs)
        truth = torch.cat([t_mem[:, None], t_tape], 1).cpu().numpy()
        if kind == "steps":
            for s in range(K):
                x = nca(x, 1)[:, -1].clone()
                ph = "load" if s < T["args"].load_steps else "execute"
                lab = f"instruction {c}  step {s + 1}/{K}  {ph}"
                frames.append(compose(COL, x[:, :4].cpu().numpy(), truth, bad, lab)); labels.append(lab)
        else:
            x = nca(x, K)[:, -1].clone()
        ok = (T["decode"](runs, x[:, 0]) == T["want_bits"](runs)).flatten(1).all(1).cpu().numpy()
        for i in range(show):
            if not ok[i] and fail[i] is None:
                fail[i] = c
        bad = np.array([f is not None for f in fail])
        if kind == "steps":
            frames[-1] = compose(COL, x[:, :4].cpu().numpy(), truth, bad, labels[-1])
        else:
            lab = f"cycle {c}/{cycles}   wrong: {int(bad.sum())}/{show}"
            frames.append(compose(COL, x[:, :4].cpu().numpy(), truth, bad, lab)); labels.append(lab)
    save_frames(out, frames, labels, dict(kind=kind, regs=nr, bits=wb, instrs=n, cycles=cycles,
                                          fail=fail, ms=80 if kind == "steps" else 60))


@torch.no_grad()
def long_eval(T, nca, K):
    res = {}
    marks = [1, 10, 100, 1000]
    for case in opt.eval_cases.split(","):
        nr, wb = (int(v) for v in case.split("x"))
        rng = random.Random(7)
        runs = [T["fresh_run"](opt.eval_instrs, nr, rng, kind="random", wb=wb) for _ in range(opt.eval_batch)]
        x = T["start_state"](runs)
        alive = torch.ones(len(runs), dtype=torch.bool, device=opt.device)
        curve = {}
        for c in range(1, opt.eval_cycles + 1):
            runs, _, _, _ = T["cycle_targets"](runs)
            x = nca(x, K)[:, -1]
            alive &= (T["decode"](runs, x[:, 0]) == T["want_bits"](runs)).flatten(1).all(1)
            if c in marks or c == opt.eval_cycles:
                curve[c] = round(float(alive.float().mean()), 4)
            if not alive.any():
                for m in marks:
                    curve.setdefault(m, 0.0)
                break
        zeros = [all(v == 0 for v in r["regs"]) for r in runs]
        surv = alive.tolist()
        res[case] = dict(curve=curve, survivors=int(sum(surv)),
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
               show=job.get("show", 4), seed=job.get("seed", 0))
        return
    base = run / "panel" / ck.replace(".pt", "")
    base.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ev = long_eval(T, nca, K)
    (base / "eval.json").write_text(json.dumps(dict(step=step, cases=ev, seconds=round(time.time() - t0))))
    render(T, nca, K, base / "steps", "steps", 3, a.eval_regs, a.word_bits, a.eval_instrs)
    render(T, nca, K, base / "long", "long", opt.long_cycles, a.eval_regs, a.word_bits, a.eval_instrs)
    (base / "done.json").write_text(json.dumps(dict(mtime=stamp(run, ck), step=step)))


def todo():
    runs = sorted((p for p in RUNS.glob("TAPE_*") if (p / "metrics.jsonl").exists()),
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
