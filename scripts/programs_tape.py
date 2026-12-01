#!/usr/bin/env python3
"""Run real programs on a v15 tape-machine checkpoint.

The machine: 4 registers x 4 bits, SUB d = a - b and SUBLEQ (d = a - b only if that is
<= 0, signed), the program a ring executed forever with no jumps. Each program runs
from several start states, closed loop, against the software reference; prints the
first wrong cycle per start state and writes <out>.png (decoded registers over time,
model next to the reference).

    uv run python scripts/programs_tape.py --run runs/TAPE_... --ckpt nca_best.pt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--ckpt", default="nca_best.pt")
ap.add_argument("--cycles", type=int, default=2000)
ap.add_argument("--device", default="cuda")
ap.add_argument("--out", default="v15_programs")
opt = ap.parse_args()

from ncpu.tape_programs import PROGRAMS  # noqa: E402

run = Path(opt.run)
ck = torch.load(run / opt.ckpt, map_location=opt.device, weights_only=False)
cfg = ck["config"]
src = (ROOT / "scripts/train_tape.py").read_text()
src = src[:src.index("# ── model")]
sys.argv = ["train_tape.py"] + [a for k, v in cfg.items() if v is not None and v != ""
                                for a in (f"--{k.replace('_', '-')}", str(v))]
sys.argv += ["--device", opt.device]
T = {"__file__": str(ROOT / "scripts/train_tape.py"), "__name__": "programs"}
exec(compile(src, "train_tape.py", "exec"), T)
args, K = T["args"], T["K"]
nca = T["NeuralCA"](channels=args.channels, hidden_channels=args.hidden, fire_rate=args.fire_rate,
                    alive_threshold=0, zero_initialization=False, kernel_size=args.kernel,
                    perception="static_sobel", padding_type="circular", read_only_dims=[],
                    state_bound=10.0).to(opt.device)
nca.load_state_dict(ck["nca"])
T["apply_fire"](nca, cfg)
nca.eval()


def start(tape, regs):
    """The last instruction is loaded (and done): instruction 0 loads next."""
    n = len(tape)
    g = T["geom"](n, n - 1 - min(args.below, n - 1))
    j = n - 1
    ring = {(j + m) % n: (g.head - (m - 1)) % g.N for m in range(1, n)}
    return dict(g=g, nr=4, tape=list(tape), ring=ring, inmem=j, regs=tuple(regs))


def bits_to_vals(b):                                  # (B, regs, bits) -> (B, regs)
    w = 2 ** torch.arange(args.word_bits - 1, -1, -1, device=b.device)
    return (b * w).sum(-1)


res = {}
print(f"{run.name}/{opt.ckpt} step {ck['step']:,}: {opt.cycles} cycles\n")
for name, (tape, starts) in PROGRAMS.items():
    runs = [start(tape, r) for r in starts]
    x = T["start_state"](runs)
    B = len(runs)
    fail = np.full(B, opt.cycles + 1)
    model_v, ref_v = [], []
    with torch.no_grad():
        for c in range(1, opt.cycles + 1):
            runs, _, _, _ = T["cycle_targets"](runs)
            for _ in range(K):
                x = nca(x, 1)[:, -1]
            got, want = T["decode"](runs, x[:, 0]), T["want_bits"](runs)
            bad = (got != want).flatten(1).any(1).cpu().numpy()
            fail[bad & (fail > opt.cycles)] = c
            model_v.append(bits_to_vals(got).cpu().numpy())
            ref_v.append(bits_to_vals(want).cpu().numpy())
    res[name] = (fail, np.stack(model_v, 1), np.stack(ref_v, 1))
    fs = " ".join(f"{f if f <= opt.cycles else 'never':>6}" for f in fail)
    print(f"{name:>8} ({len(tape)} instrs)  first wrong cycle per start state: {fs}", flush=True)

# figure: per program, register 0..3 values over the first cycles, model vs reference
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

show = min(opt.cycles, 120)
fig, ax = plt.subplots(len(res), 2, figsize=(24, 3.2 * len(res)), constrained_layout=True)
for i, (name, (fail, mv, rv)) in enumerate(res.items()):
    for j, (v, lab) in enumerate(((mv, "model"), (rv, "reference"))):
        a = ax[i, j]
        img = v[:, :show].transpose(0, 2, 1).reshape(-1, show)       # (starts*regs, cycles)
        a.imshow(img, aspect="auto", cmap="viridis", vmin=0, vmax=15, interpolation="nearest")
        for k in range(1, v.shape[0]):
            a.axhline(k * 4 - 0.5, color="white", lw=2)
        a.set_yticks([])
        a.set_title(f"{name} — {lab} (rows: 4 registers × {v.shape[0]} start states)", loc="left")
        if j == 0:
            for k, f in enumerate(fail):
                if f <= show:
                    a.plot([f - 1, f - 1], [k * 4 - 0.5, k * 4 + 3.5], color="#e34948", lw=3)
ax[-1, 0].set_xlabel("cycle"), ax[-1, 1].set_xlabel("cycle")
fig.savefig(ROOT / f"{opt.out}.png", dpi=70)
print(f"\nwrote {opt.out}.png")
