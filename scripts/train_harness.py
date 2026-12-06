#!/usr/bin/env python3
"""v19 -- the HARNESS machine: no tape, the harness feeds instructions.

The world is a cylinder: it wraps left <-> right (registers form a ring) and has hard
edges top and bottom (zero outside). Everything is 1 px:

    row 0        the strip: the harness writes the current instruction here,
                 one pixel per register column (ch 1 = a, ch 2 = b, ch 3 = d:
                 +1 SUB, -1 SUBLEQ) and HOLDS it for the whole instruction
    rows 1..8    memory, ch 0: column = register, row 1 + b = bit b (bit 0 on
                 top, next to the strip, so the borrow runs down with the marks)

Every --steps-per-instr steps the harness writes the next instruction. Memory is
scored on the last --score-tail frames of each instruction (it must arrive early and
then hold still). a, b, d always lie within 3 neighbouring registers (wrapping).
Random fire, noise everywhere, a correctness-gated pool carries depth.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ncpu.nca_utils import make_sobel_kernels  # noqa: E402
from ncpu.program import BIT0, BIT1, apply_op  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="harness")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="cuda")
ap.add_argument("--steps", type=int, default=1_000_000)
ap.add_argument("--word-bits", type=int, default=8)
ap.add_argument("--regs-set", default="4,6,8,12,16,24,32")
ap.add_argument("--span", type=int, default=2, help="a, b, d lie in span + 1 neighbouring registers")
ap.add_argument("--allow-ab-equal", type=int, default=0, help="0: a != b (A - A = 0 drains memory to zero)")
ap.add_argument("--steps-per-instr", type=int, default=40)
ap.add_argument("--score-tail", type=int, default=20)
ap.add_argument("--instrs", default="1,20", help="instructions per rollout, drawn per step")
# model
ap.add_argument("--channels", type=int, default=32)
ap.add_argument("--hidden", type=int, default=768)
ap.add_argument("--fire-rate", type=float, default=0.9)
ap.add_argument("--zero-init", type=int, default=0)
ap.add_argument("--compile", type=int, default=1)
ap.add_argument("--grad-ckpt", type=int, default=0)
# optimisation
ap.add_argument("--batch-size", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--grad-clip", type=float, default=1.0)
ap.add_argument("--ema", type=float, default=0.999)
ap.add_argument("--topk", type=int, default=16)
# noise
ap.add_argument("--visible-noise", type=float, default=0.1, help="memory noise at rollout start (std, per sample U[0, std])")
ap.add_argument("--boundary-noise", type=float, default=0.02, help="hidden noise at rollout start")
ap.add_argument("--step-noise", type=float, default=0.02, help="all channels, before every step")
ap.add_argument("--speckle", default="0.002,0.4", help="p,a: sparse kicks before every step")
ap.add_argument("--mem-wear", type=float, default=0.3, help="fraction of samples with 1-4 bits faded (sign kept)")
# pool
ap.add_argument("--pool-size", type=int, default=4096, help="per register count")
ap.add_argument("--pool-frac", type=float, default=0.5)
ap.add_argument("--deep-every", type=int, default=50)
ap.add_argument("--deep-advance", default="10,100")
ap.add_argument("--deep-noise", type=int, default=1)
# eval / io
ap.add_argument("--eval-every", type=int, default=1000)
ap.add_argument("--eval-batch", type=int, default=64)
ap.add_argument("--eval-regs", type=int, default=8)
ap.add_argument("--eval-instrs", default="1,4,16,64,256,1000")
ap.add_argument("--ckpt-every", type=int, default=2500)
args = ap.parse_args()

torch.manual_seed(args.seed)
DEV = args.device
WB = args.word_bits
H = 1 + WB
C = args.channels
VIS = 4
K = args.steps_per_instr
REGS = [int(v) for v in args.regs_set.split(",")]
I_RANGE = tuple(int(v) for v in args.instrs.split(","))
DEEP = tuple(int(v) for v in args.deep_advance.split(","))
SPECKLE = tuple(float(v) for v in args.speckle.split(",")) if args.speckle else (0.0, 0.0)
EVAL_N = [int(v) for v in args.eval_instrs.split(",")]
OPS = ("SUB", "SUBLEQ")


# ── model: cylinder padding (wrap in x, zeros in y), Sobel 3x3, 1x1 MLP, random fire ──
class HarnessNCA(nn.Module):
    def __init__(self):
        super().__init__()
        i, sx, sy = make_sobel_kernels(3)
        self.register_buffer("filters", torch.stack((i, sx, sy)).repeat(C, 1, 1).unsqueeze(1))
        self.rule = nn.Sequential(nn.Conv2d(3 * C, args.hidden, 1), nn.ReLU(),
                                  nn.Conv2d(args.hidden, C, 1, bias=False))
        if args.zero_init:
            nn.init.zeros_(self.rule[2].weight)

    def perceive(self, x):
        x = F.pad(x, (1, 1, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, 1, 1))
        return F.conv2d(x, self.filters, groups=C)

    def step(self, x, strip, std, p, a):
        if std > 0:
            x = torch.clamp(x + torch.randn_like(x) * std, -10.0, 10.0)
        if p > 0:
            x = x + (torch.rand_like(x) < p) * (torch.rand_like(x) * 2 - 1) * a
        x = self.hold(x, strip)                                    # the harness holds the strip
        d = self.rule(self.perceive(x))
        d = d * (torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device) < args.fire_rate).to(x.dtype)
        return self.hold(torch.clamp(x + d, -10.0, 10.0), strip)

    @staticmethod
    def hold(x, strip):
        top = torch.cat([x[:, :1, :1], strip, x[:, VIS:, :1]], 1)
        return torch.cat([top, x[:, :, 1:]], 2)


nca = HarnessNCA().to(DEV)
_step = torch.compile(nca.step, dynamic=True) if args.compile else nca.step
NOISE = {"on": False}


def run_instr(x, strip):
    """K steps with the strip held; returns frames 1..K, (B, K, C, H, W)."""
    std = args.step_noise if NOISE["on"] else 0.0
    p, a = SPECKLE if NOISE["on"] else (0.0, 0.0)
    seq = []
    for _ in range(K):
        x = _step(x, strip, float(std), float(p), float(a))
        seq.append(x)
    return torch.stack(seq, 1)


# ── machine state on the CPU ──────────────────────────────────────────────
def sample_instr(rng, nr):
    s = rng.randrange(nr)
    win = [(s + k) % nr for k in range(args.span + 1)]
    while True:
        a, b, d = rng.choice(win), rng.choice(win), rng.choice(win)
        if args.allow_ab_equal or a != b:
            return rng.choice(OPS), a, b, d


def execute(regs, ins):
    op, a, b, d = ins
    regs = list(regs)
    regs[d] = apply_op(op, regs[a], regs[b], regs[d], WB)
    return regs


def mem_image(regs_batch, nr):
    out = np.zeros((len(regs_batch), H, nr), np.float32)
    for i, regs in enumerate(regs_batch):
        for c, v in enumerate(regs):
            for bit in range(WB):
                out[i, 1 + bit, c] = BIT1 if v >> bit & 1 else BIT0
    return torch.from_numpy(out).to(DEV)


def strip_image(instrs, nr):
    out = np.zeros((len(instrs), 3, nr), np.float32)
    for i, (op, a, b, d) in enumerate(instrs):
        out[i, 0, a] = 1.0
        out[i, 1, b] = 1.0
        out[i, 2, d] = 1.0 if op == "SUB" else -1.0
    return torch.from_numpy(out).to(DEV)[:, :, None, :]           # (B, 3, 1, nr)


def decode(ch0):
    """(B, H, nr) -> (B, nr, WB) bits."""
    return (ch0[:, 1:, :] > 0).permute(0, 2, 1)


def want(regs_batch):
    return torch.tensor([[[v >> b & 1 for b in range(WB)] for v in regs] for regs in regs_batch],
                        dtype=torch.bool, device=DEV)


def fresh_regs(rng, nr):
    while True:
        regs = [rng.randrange(1 << WB) for _ in range(nr)]
        if any(regs):
            return regs


def u_std(x, std):
    return torch.rand(x.shape[0], 1, 1, 1, device=DEV) * std


def start_noise(x, regs, rng):
    x = x.clone()
    x[:, :1] = x[:, :1] + torch.randn_like(x[:, :1]) * u_std(x, args.visible_noise)
    x[:, VIS:] = x[:, VIS:] + torch.randn_like(x[:, VIS:]) * u_std(x, args.boundary_noise)
    for i in range(len(regs)):
        if rng.random() < args.mem_wear:
            for _ in range(rng.randint(1, 4)):
                x[i, 0, 1 + rng.randrange(WB), rng.randrange(x.shape[3])] *= rng.uniform(0.3, 0.8)
    return x


def topk_err(a, b):
    e = ((a - b) ** 2).flatten(1)
    return e.topk(min(args.topk, e.shape[1]), dim=1).values.mean(1) if args.topk else 0.0


# ── pool: per register count, (state, regs, depth) ───────────────────────────
pool = {nr: [] for nr in REGS}


def pool_push(nr, x, regs, depth, keep):
    p = pool[nr]
    xs = x.detach().to("cpu", torch.float16)
    for i in range(len(regs)):
        if keep[i] and any(regs[i]):
            p.append((xs[i], regs[i], depth[i]))
    del p[:max(0, len(p) - args.pool_size)]


def pool_draw(nr, bs, rng):
    p = pool[nr]
    if len(p) < bs:
        return None
    pick = rng.sample(range(len(p)), bs)
    return (torch.stack([p[j][0] for j in pick]).to(DEV, torch.float32),
            [p[j][1] for j in pick], [p[j][2] for j in pick])


# ── training rollout ─────────────────────────────────────────────────────────
def rollout(x, regs, rng, n, nr, grad=True):
    """n instructions; returns loss, final state, final regs, per-sample all-correct, stats."""
    loss = 0.0
    ok = torch.ones(len(regs), dtype=torch.bool, device=DEV)
    st = {op: {"bit": [], "reg": []} for op in OPS}
    for _ in range(n):
        instrs = [sample_instr(rng, nr) for _ in regs]
        regs = [execute(r, ins) for r, ins in zip(regs, instrs)]
        strip = strip_image(instrs, nr)
        if grad and args.grad_ckpt:
            seq = torch.utils.checkpoint.checkpoint(run_instr, x, strip, use_reentrant=False)
        else:
            seq = run_instr(x, strip)
        tgt = mem_image(regs, nr)
        m = seq[:, -args.score_tail:, 0, 1:, :]
        t = tgt[:, None, 1:, :]
        if grad:
            loss = loss + (((m - t) ** 2).flatten(1).mean(1) + topk_err(m, t)).mean()
        x = seq[:, -1]
        hit = decode(x[:, 0].detach()) == want(regs)
        ok &= hit.flatten(1).all(1)
        for i, (op, a, b, d) in enumerate(instrs):
            st[op]["bit"].append(float(hit[i, d].float().mean()))
            st[op]["reg"].append(float(hit[i, d].all()))
    return loss / max(1, n), x, regs, ok, st


ema = {k: v.detach().clone() for k, v in nca.state_dict().items()} if args.ema else None


def ema_update():
    with torch.no_grad():
        for k, v in nca.state_dict().items():
            if v.dtype.is_floating_point:
                ema[k].mul_(args.ema).add_(v.detach(), alpha=1 - args.ema)


@torch.no_grad()
def evaluate():
    erng = random.Random(991)
    nr = args.eval_regs
    regs = [fresh_regs(erng, nr) for _ in range(args.eval_batch)]
    x = torch.zeros(len(regs), C, H, nr, device=DEV)
    x[:, :1] = mem_image(regs, nr)[:, None]
    ok = torch.ones(len(regs), dtype=torch.bool, device=DEV)
    out, done, zeros = {}, 0, 0.0
    for n in sorted(EVAL_N):
        _, x, regs, ok_n, _ = rollout(x, regs, erng, n - done, nr, grad=False)
        ok &= ok_n
        done = n
        out[f"prog{n}"] = round(float(ok.float().mean()), 4)
        out[f"zeros{n}"] = round(float(np.mean([v == 0 for r in regs for v in r])), 3)
    return out


def swap_ema():
    if ema is None:
        return None
    cur = {k: v.detach().clone() for k, v in nca.state_dict().items()}
    nca.load_state_dict(ema)
    return cur


opt = torch.optim.Adam(nca.parameters(), lr=args.lr)
root = Path(__file__).resolve().parent.parent
run_dir = root / "runs" / f"TAPE_{time.strftime('%Y%m%d_%H%M%S')}_{args.tag}_s{args.seed}"   # TAPE_ so the panel lists it
run_dir.mkdir(parents=True)
cfg = dict(vars(args), machine="harness")
(run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
tlog = (run_dir / "train.jsonl").open("a")
mlog = (run_dir / "metrics.jsonl").open("a")
print("run", run_dir.name, flush=True)
rng = random.Random(args.seed)
best = -1.0


def save(name, step):
    sd = ema if ema is not None else nca.state_dict()
    torch.save({"nca": sd, "nca_raw": nca.state_dict(), "step": step, "config": cfg}, run_dir / name)


for step in range(args.steps + 1):
    if step % args.eval_every == 0:
        cur = swap_ema()
        NOISE["on"] = False
        m = evaluate()
        if cur is not None:
            nca.load_state_dict(cur)
        m.update(step=step, t=round(time.time(), 1), pool=sum(len(p) for p in pool.values()))
        mlog.write(json.dumps(m) + "\n")
        mlog.flush()
        score = sum(m[f"prog{n}"] for n in EVAL_N)
        if score > best:
            best = score
            save("nca_best.pt", step)
        print(step, {k: v for k, v in m.items() if k.startswith("prog")}, flush=True)
    if step % args.ckpt_every == 0:
        save(f"nca_{step:07d}.pt", step)
        save("nca_latest.pt", step)
    if step == args.steps:
        break

    nr = rng.choice(REGS)
    bs = args.batch_size
    n = rng.randint(*I_RANGE)
    drawn = pool_draw(nr, bs, rng) if rng.random() < args.pool_frac else None
    if drawn:
        x, regs, depth = drawn
    else:
        regs = [fresh_regs(rng, nr) for _ in range(bs)]
        x = torch.zeros(bs, C, H, nr, device=DEV)
        x[:, :1] = mem_image(regs, nr)[:, None]
        depth = [0] * bs
    x = start_noise(x, regs, rng)
    NOISE["on"] = True
    opt.zero_grad(set_to_none=True)
    loss, x_end, regs, ok, st = rollout(x, regs, rng, n, nr)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(nca.parameters(), args.grad_clip).item()
    opt.step()
    if ema is not None:
        ema_update()
    pool_push(nr, x_end, regs, [d + n for d in depth], ok.tolist())

    deep = None
    if args.deep_every and step % args.deep_every == 0:
        keys = [k for k, p in pool.items() if len(p) >= bs]
        if keys:
            k = rng.choice(keys)
            xd, rd, dd = pool_draw(k, bs, rng)
            dn = rng.randint(*DEEP)
            NOISE["on"] = bool(args.deep_noise)
            with torch.no_grad():
                _, xd, rd, okd, _ = rollout(xd, rd, rng, dn, k, grad=False)
            pool_push(k, xd, rd, [d + dn for d in dd], okd.tolist())
            deep = int(okd.sum())
    NOISE["on"] = False

    rec = {"step": step, "t": round(time.time(), 1), "loss": round(float(loss), 6), "mem": round(float(loss), 6),
           "grad_norm": round(gn, 4), "nr": nr, "nc": n, "bs": bs, "from_pool": bool(drawn),
           "mean_depth": round(float(np.mean(depth)), 1), "batch_ok": round(float(ok.float().mean()), 3),
           "pool": sum(len(p) for p in pool.values()), "deep_kept": deep}
    for op in OPS:
        for k2, v in st[op].items():
            if v:
                rec[f"{k2}_{op.lower()}"] = round(float(np.mean(v)), 4)
    tlog.write(json.dumps(rec) + "\n")
    tlog.flush()
