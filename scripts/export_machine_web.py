#!/usr/bin/env python3
"""Export the stamped machines for the browser demo (demo/machine.html).

Writes ``demo/data/machine.json``: for every model its hyper-parameters and
float32 weights (base64), plus the precompiled presets that are not written in
C (Game of Life). C presets are compiled in the browser by ``demo/js/cc.js``.

    --verify FILE   also run the programs in FILE (JSON from
                    ``node scripts/cc_presets.mjs``) on every model in PyTorch
                    at fire 1.0 and record which ones are exact.

Weight layout per model (all float32, little endian):
    k_id, k_sx, k_sy          the fixed perception kernels (k x k each)
    W1 (h1 x 3C), b1          first hidden layer
    [W2 (h2 x h1), b2]        second hidden layer, if any
    Wout (C x h_last)         output layer (no bias)
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ncpu.nca import NeuralCA  # noqa: E402
from ncpu.program import Instr, TileLayoutV8  # noqa: E402
import stamp_programs as sp  # noqa: E402

MODELS = [
    dict(id="v27", name="small layout", desc="1 px bits, no spacing, 3×3 kernel, 32 channels, 2 × 128 hidden",
         ckpt="runs/v27_life8_fire1_perfect_step710k.pt"),
    dict(id="v28", name="big layout", desc="5×5 px bits, 6 px pitch, 7×7 kernel, 16 channels, 256 hidden",
         ckpt="runs/v28_life8_fire1_perfect_step60k.pt"),
]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="demo/data/machine.json")
ap.add_argument("--verify", default="", help="JSON of compiled C presets to verify in PyTorch")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()


def load(m):
    ck = torch.load(ROOT / m["ckpt"], map_location="cpu", weights_only=False)
    return ck, ck["config"], ck["nca"]


def pack(cfg, sd):
    kk, C = cfg["kernel"], cfg["channels"]
    hidden = cfg["hidden"] if isinstance(cfg["hidden"], list) else [cfg["hidden"]]
    filt = sd["perception.all_filters_batch"].numpy().reshape(-1, kk, kk)
    kern = [filt[0], filt[1], filt[2]]
    for c in range(C):
        for j in range(3):
            assert np.allclose(filt[c * 3 + j], kern[j]), "perception filters are not tiled"
    parts = list(kern)
    li = 0
    for h in hidden:
        parts += [sd[f"rule.rule.{li}.weight"].numpy().reshape(h, -1), sd[f"rule.rule.{li}.bias"].numpy()]
        li += 2
    assert f"rule.rule.{li}.bias" not in sd
    parts.append(sd[f"rule.rule.{li}.weight"].numpy().reshape(C, hidden[-1]))
    blob = b"".join(a.astype("<f4").tobytes() for a in parts)
    return hidden, blob


def nca_for(cfg, sd, fire):
    nca = NeuralCA(channels=cfg["channels"], hidden_channels=cfg["hidden"], fire_rate=fire, alive_threshold=0,
                   zero_initialization=False, kernel_size=cfg["kernel"], perception="static_sobel",
                   padding_type="zeros", read_only_dims=[], state_bound=10.0).to(args.device)
    nca.load_state_dict(sd)
    return nca.eval()


@torch.no_grad()
def run(cfg, sd, prog, fire=1.0):
    """First instruction at which any register differs from the trace (None = exact)."""
    nr = len(prog["regs0"])
    L = TileLayoutV8(n_regs=nr, word_bits=8, r=cfg["radius"], pitch=cfg["pitch"], margin=cfg.get("margin"))
    nca = nca_for(cfg, sd, fire)
    ry = torch.tensor(L.row_y, device=args.device)
    cx = torch.tensor(L.col_x, device=args.device)
    R = cfg["radius"]
    pw = torch.tensor([1 << (7 - b) for b in range(8)], device=args.device)
    x = torch.zeros(1, cfg["channels"], L.H, L.W, device=args.device)
    x[:, 0] = torch.from_numpy(L.data_screen(prog["regs0"])).to(args.device)
    tr = prog["trace"]
    for c, ins in enumerate(prog["instrs"]):
        x[:, 1:4] = torch.from_numpy(L.mask_channels(Instr(ins["op"], ins["a"], ins["b"], ins["dst"]))).to(args.device)
        for _ in range(cfg["k_cycle"]):
            x = nca(x, 1)[:, -1]
        d = x[0, 0]
        if R:
            n = (2 * R + 1) ** 2
            s = torch.nn.functional.avg_pool2d(d[None, None], 2 * R + 1, stride=1, padding=R)[0, 0] * n
            d = (s - d) / (n - 1)
        px = d[ry][:, cx]
        got = ((px > 0).long() * pw[:, None]).sum(0)
        if (got != torch.tensor(tr[c + 1], device=args.device)).any():
            return c + 1
    return None


def life_preset():
    q = sp.life(sp.GLIDER, 8)
    q.word_bits = 8
    q.regs0 = [(v * 16) & 255 for v in q.regs0]
    scr = dict(q.screen)
    scr["alive"] = 240
    return {
        "id": "life", "name": "Game of Life", "kind": "asm",
        "desc": "Conway's Game of Life on a 5×5 board, 8 generations of a glider: 8,242 instructions on "
                "124 registers. Precompiled by a hand-written generator (scripts/stamp_programs.py), "
                "not by the C compiler. Values are the 4-bit program ×16 (alive = 240).",
        "labels": q.labels, "regs0": q.regs0, "source": q.source, "inputs": q.inputs,
        "outputs": q.outputs, "instrs": q.instrs, "trace": q.trace(), "n_regs": q.n_regs,
        "word_bits": 8, "screens": [scr],
    }


models = []
for m in MODELS:
    ck, cfg, sd = load(m)
    hidden, blob = pack(cfg, sd)
    models.append({
        "id": m["id"], "name": m["name"], "desc": m["desc"],
        "run": Path(m["ckpt"]).name, "step": int(ck["step"]),
        "channels": cfg["channels"], "hidden": hidden, "kernel": cfg["kernel"],
        "fire_rate": cfg["fire_rate"], "state_bound": 10.0, "k_cycle": cfg["k_cycle"],
        "word_bits": cfg["word_bits"], "radius": cfg["radius"], "pitch": cfg["pitch"],
        "margin": cfg["radius"] + 1 if cfg.get("margin") is None else cfg["margin"], "pad": 6,
        "weights": {"floats": len(blob) // 4, "b64": base64.b64encode(blob).decode("ascii")},
        "verified": {"life": "8242/8242 exact at fire 1.0 (PyTorch)"},
    })
    print(f"{m['id']}: {cfg['channels']}ch hidden {hidden} k{cfg['kernel']} K={cfg['k_cycle']} "
          f"{len(blob) // 4:,} floats", flush=True)

if args.verify:
    progs = json.loads(Path(args.verify).read_text())
    for m, meta in zip(MODELS, models):
        ck, cfg, sd = load(m)
        for p in progs:
            f = run(cfg, sd, p)
            meta["verified"][p["id"]] = ("exact" if f is None else f"first error at instruction {f}") + \
                f" ({len(p['instrs'])} instr, fire 1.0, PyTorch)"
            print(f"  {m['id']} {p['id']:<10} {len(p['instrs']):>5} instr  {meta['verified'][p['id']]}", flush=True)

out = ROOT / args.out
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"models": models, "presets": [life_preset()],
                           "colors": {k: list(v) for k, v in TileLayoutV8.COLORS.items()}}))
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
