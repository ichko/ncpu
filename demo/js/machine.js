// machine.js — the stamped NCA machines (v27 small layout, v28 big layout)
// running in the browser on WebGPU.
//
// One compute dispatch per NCA step: fixed identity/Sobel perception, the
// learned per-pixel MLP (one or two hidden layers), one fire decision per
// cell, then a clamp. Between instructions the harness ASSIGNS channels 1..3 --
// the three rectangles A, B and dst -- and nothing else: channel 0 is the
// memory and only the network touches it.
//
// Fire rate is a live setting: the models were trained with random fire 0.9;
// at 1.0 every cell updates every step and a run is deterministic.
//
// Programs run LIVE. The full state is checkpointed every few instructions so
// the timeline can be dragged backwards; anything earlier is re-simulated.

const PARAM_STRIDE = 256;          // minUniformBufferOffsetAlignment
export const HIST_CH = 4;          // channels read back per frame: memory + the 3 rectangles
export const UNKNOWN = 0xffffffff;

// ── models ──────────────────────────────────────────────────────────────────

function b64ToF32(b64) {
  const bin = atob(b64), bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export async function loadData(url = 'data/machine.json') {
  const d = await (await fetch(url)).json();
  for (const m of d.models) {
    m.w = b64ToF32(m.weights.b64);
    if (m.w.length !== m.weights.floats) throw new Error(`${m.id}: expected ${m.weights.floats} floats`);
    delete m.weights.b64;
  }
  return d;
}

// ── geometry: TileLayoutV8, rebuilt from its few inequalities ───────────────

export class Layout {
  constructor(m, nRegs, wordBits = 8) {
    const pad = m.pad ?? 6;
    this.r = m.radius; this.pitch = m.pitch; this.margin = m.margin;
    this.nRegs = nRegs; this.wordBits = wordBits;
    this.colX = Array.from({ length: nRegs }, (_, c) => pad + c * m.pitch);
    this.rowY = Array.from({ length: wordBits }, (_, b) => pad + b * m.pitch);
    this.W = this.colX[nRegs - 1] + pad + 1;
    this.H = this.rowY[wordBits - 1] + pad + 1;
  }

  columnRect(c) {
    const m = this.margin, cx = this.colX[c];
    const y0 = this.rowY[0] - m, y1 = this.rowY[this.rowY.length - 1] + m;
    const px = [];
    for (let y = Math.max(0, y0); y <= Math.min(this.H - 1, y1); y++)
      for (let x = Math.max(0, cx - m); x <= Math.min(this.W - 1, cx + m); x++) px.push(y * this.W + x);
    return px;
  }

  stamp(ins) {
    const n = this.H * this.W, s = new Float32Array(3 * n);
    if (!ins || ins.op === 'NOP') return s;
    for (const i of this.columnRect(ins.a)) s[i] = 1;
    for (const i of this.columnRect(ins.b)) s[n + i] = 1;
    const v = ins.op === 'SUBLEQ' ? -1 : 1;
    for (const i of this.columnRect(ins.dst)) s[2 * n + i] = v;
    return s;
  }

  dataScreen(regs) {
    const s = new Float32Array(this.H * this.W);
    for (let c = 0; c < this.nRegs; c++)
      for (let b = 0; b < this.wordBits; b++) {
        const on = (regs[c] >> (this.wordBits - 1 - b)) & 1;
        for (let y = this.rowY[b] - this.r; y <= this.rowY[b] + this.r; y++)
          for (let x = this.colX[c] - this.r; x <= this.colX[c] + this.r; x++) s[y * this.W + x] = on ? 1 : -1;
      }
    return s;
  }

  // a bit = the mean of its square without the centre pixel (the pixel itself for 1 px bits)
  bit(ch0, cx, cy) {
    if (this.r === 0) return ch0[cy * this.W + cx];
    let s = 0, n = 0;
    for (let y = cy - this.r; y <= cy + this.r; y++)
      for (let x = cx - this.r; x <= cx + this.r; x++) {
        if (x === cx && y === cy) continue;
        s += ch0[y * this.W + x]; n++;
      }
    return s / n;
  }

  // null for a register whose bits are too faint to call
  decode(ch0, tol = 0.25) {
    const out = [];
    for (let c = 0; c < this.nRegs; c++) {
      let v = 0, ok = true;
      for (let b = 0; b < this.wordBits; b++) {
        const m = this.bit(ch0, this.colX[c], this.rowY[b]);
        if (Math.abs(m) < tol) ok = false;
        v = (v << 1) | (m > 0 ? 1 : 0);
      }
      out.push(ok ? v : null);
    }
    return out;
  }
}

// ── WebGPU ──────────────────────────────────────────────────────────────────

// Weights in uniform buffers (every cell reads the same weight at the same
// moment, which is what the constant cache is for):
//   w1    (H1, 3C) row-major as vec4s
//   wmid  (H2, H1) row-major as vec4s          -- two hidden layers only
//   wout  (Hlast, C) transposed, then b1 [, b2]
function pack(m) {
  const f = m.w, kk = m.kernel ** 2, C = m.channels, hid = m.hidden, PERC = 3 * C;
  let o = 3 * kk;
  const take = (n) => { const a = f.slice(o, o + n); o += n; return a; };
  const w1 = take(hid[0] * PERC), b1 = take(hid[0]);
  let wmid = null, b2 = null;
  if (hid.length === 2) { wmid = take(hid[1] * hid[0]); b2 = take(hid[1]); }
  const HL = hid[hid.length - 1], wo = take(C * HL);
  if (o !== f.length) throw new Error(`${m.id}: weight size mismatch`);
  const wout = new Float32Array(HL * C + hid[0] + (b2 ? hid[1] : 0));
  for (let j = 0; j < HL; j++) for (let c = 0; c < C; c++) wout[j * C + c] = wo[c * HL + j];
  wout.set(b1, HL * C);
  if (b2) wout.set(b2, HL * C + hid[0]);
  return { w1, wmid, wout, sx: f.slice(kk, 2 * kk), sy: f.slice(2 * kk, 3 * kk) };
}

function wgsl(m, W, H, pk) {
  const n = H * W, k = m.kernel, pad = (k - 1) / 2, C = m.channels, PV = (3 * C) / 4, CV = C / 4;
  const [H1, H2] = m.hidden, HL = H2 ?? H1, two = !!H2;
  const lit = (x) => (Number.isInteger(x) ? x.toFixed(1) : String(x));
  const perc = [];
  for (let c = 0; c < C; c++) {
    for (let dy = 0; dy < k; dy++) for (let dx = 0; dx < k; dx++) {
      const a = pk.sx[dy * k + dx], b = pk.sy[dy * k + dx];
      if (a === 0 && b === 0) continue;
      perc.push(`  { let v = ld(${c}u, ${dx - pad}i, ${dy - pad}i);${a ? ` sx = sx + ${lit(a)} * v;` : ''}${b ? ` sy = sy + ${lit(b)} * v;` : ''} }`);
    }
    perc.push(`  pc[${3 * c}] = src[${c}u * N + idx]; pc[${3 * c + 1}] = sx; pc[${3 * c + 2}] = sy; sx = 0.0; sy = 0.0;`);
  }
  const body = perc.join('\n').replace(/pc\[(\d+)\]/g, (_, i) => `p${(i / 4) | 0}.${'xyzw'[i % 4]}`);
  const pdecl = Array.from({ length: PV }, (_, i) => `var p${i} = vec4<f32>();`).join(' ');
  const hdot = Array.from({ length: PV }, (_, i) => `dot(w1[b + ${i}u], p${i})`).join(' + ');
  const ddecl = Array.from({ length: CV }, (_, i) => `var d${i} = vec4<f32>();`).join(' ');
  const dacc = Array.from({ length: CV }, (_, i) => `d${i} = d${i} + h * wo[j * ${CV}u + ${i}u];`).join(' ');
  const outs = [];
  for (let c = 0; c < C; c++)
    outs.push(`  dst[${c}u * N + idx] = clamp(src[${c}u * N + idx] + fire * d${(c / 4) | 0}.${'xyzw'[c % 4]}, ${-m.state_bound}.0, ${m.state_bound}.0);`);
  const B1 = HL * CV, B2 = B1 + H1 / 4;            // bias offsets inside wo, in vec4s
  const mlp = two ? `
  var h1 : array<vec4<f32>, ${H1 / 4}>;
  for (var j = 0u; j < ${H1}u; j = j + 1u) {
    let b = j * ${PV}u;
    h1[j / 4u][j % 4u] = max(wo[${B1}u + j / 4u][j % 4u] + ${hdot}, 0.0);
  }
  for (var j = 0u; j < ${H2}u; j = j + 1u) {
    var a = wo[${B2}u + j / 4u][j % 4u];
    for (var q = 0u; q < ${H1 / 4}u; q = q + 1u) { a = a + dot(wm[j * ${H1 / 4}u + q], h1[q]); }
    let h = max(a, 0.0);
    ${dacc}
  }` : `
  for (var j = 0u; j < ${H1}u; j = j + 1u) {
    let b = j * ${PV}u;
    let h = max(wo[${B1}u + j / 4u][j % 4u] + ${hdot}, 0.0);
    ${dacc}
  }`;
  return /* wgsl */ `
struct P { seed: u32, fire: f32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read>       src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform>             w1  : array<vec4<f32>, ${H1 * PV}>;
@group(0) @binding(3) var<uniform>             p   : P;
@group(0) @binding(4) var<uniform>             wo  : array<vec4<f32>, ${(HL * C + H1 + (two ? H2 : 0)) / 4}>;
${two ? `@group(0) @binding(5) var<uniform>             wm  : array<vec4<f32>, ${(H2 * H1) / 4}>;` : ''}

const W = ${W}i; const H = ${H}i; const N = ${n}u;
var<private> X : i32; var<private> Y : i32;

fn ld(c: u32, dx: i32, dy: i32) -> f32 {           // ZERO padding
  let gx = X + dx; let gy = Y + dy;
  if (gx < 0i || gx >= W || gy < 0i || gy >= H) { return 0.0; }
  return src[c * N + u32(gy * W + gx)];
}

fn hash(x0: u32) -> u32 {
  var x = x0;
  x = x ^ (x >> 16u); x = x * 0x7feb352du;
  x = x ^ (x >> 15u); x = x * 0x846ca68bu;
  x = x ^ (x >> 16u);
  return x;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= N) { return; }
  X = i32(idx % u32(W)); Y = i32(idx / u32(W));
  ${pdecl}
  var sx = 0.0; var sy = 0.0;
${body}
  ${ddecl}
${mlp}
  // one fire decision per CELL, shared by all its channels
  let rnd = f32(hash((idx * 0x9e3779b9u) ^ hash(p.seed))) * 2.3283064365386963e-10;
  let fire = select(0.0, 1.0, rnd < p.fire);
${outs.join('\n')}
}`;
}

function wgslDecode(m, L) {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read>       st  : array<f32>;
@group(0) @binding(1) var<storage, read_write> out : array<u32>;
const W = ${L.W}i; const NR = ${L.nRegs}u; const WB = ${L.wordBits}u;
const R = ${m.radius}i; const PITCH = ${m.pitch}i; const X0 = ${L.colX[0]}i; const Y0 = ${L.rowY[0]}i;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  if (r >= NR) { return; }
  let cx = X0 + i32(r) * PITCH;
  var v = 0u; var ok = true;
  for (var b = 0i; b < i32(WB); b = b + 1i) {
    let cy = Y0 + b * PITCH;
    var m = 0.0;
    if (R == 0i) { m = st[u32(cy * W + cx)]; }
    else {
      var s = 0.0;
      for (var dy = -R; dy <= R; dy = dy + 1i) {
        for (var dx = -R; dx <= R; dx = dx + 1i) {
          if (dx != 0i || dy != 0i) { s = s + st[u32((cy + dy) * W + cx + dx)]; }
        }
      }
      m = s / f32((2i * R + 1i) * (2i * R + 1i) - 1i);
    }
    if (abs(m) < 0.25) { ok = false; }
    v = (v << 1u) | select(0u, 1u, m > 0.0);
  }
  out[r] = select(0xffffffffu, v, ok);
}`;
}

export async function gpuDevice() {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('no WebGPU adapter');
  const lim = adapter.limits;
  const device = await adapter.requestDevice({ requiredLimits: {
    maxUniformBufferBindingSize: Math.min(lim.maxUniformBufferBindingSize, 1 << 20) } });
  return { device, adapter };
}

/** One model on the GPU: weights, bind-group layout, and a pipeline per memory size. */
export class Engine {
  constructor({ device, adapter }, model) {
    Object.assign(this, { device, adapter, m: model });
    this.pk = pack(model);
    const ub = (a) => { const b = device.createBuffer({ size: Math.max(16, a.byteLength),
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(b, 0, a); return b; };
    this.bw1 = ub(this.pk.w1); this.bwo = ub(this.pk.wout);
    this.bwm = this.pk.wmid ? ub(this.pk.wmid) : null;
    const CS = GPUShaderStage.COMPUTE;
    const entries = [
      { binding: 0, visibility: CS, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: CS, buffer: { type: 'storage' } },
      { binding: 2, visibility: CS, buffer: { type: 'uniform' } },
      { binding: 3, visibility: CS, buffer: { type: 'uniform', hasDynamicOffset: true } },
      { binding: 4, visibility: CS, buffer: { type: 'uniform' } },
    ];
    if (this.bwm) entries.push({ binding: 5, visibility: CS, buffer: { type: 'uniform' } });
    this.bgl = device.createBindGroupLayout({ entries });
    this.plLayout = device.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
    this.geoms = new Map();
    this.decs = new Map();
  }

  async _geometry(W, H) {
    const key = `${W}x${H}`;
    if (this.geoms.has(key)) return this.geoms.get(key);
    const d = this.device, n = W * H;
    d.pushErrorScope('validation');
    const module = d.createShaderModule({ code: wgsl(this.m, W, H, this.pk) });
    const pipeline = d.createComputePipeline({ layout: this.plLayout, compute: { module, entryPoint: 'main' } });
    const S = GPUBufferUsage.STORAGE, C = GPUBufferUsage.COPY_SRC, D = GPUBufferUsage.COPY_DST;
    const stateBytes = this.m.channels * n * 4;
    const g = {
      W, H, n, pipeline, stateBytes,
      A: d.createBuffer({ size: stateBytes, usage: S | C | D }),
      B: d.createBuffer({ size: stateBytes, usage: S | C | D }),
      wg: Math.ceil(n / 64),
    };
    const info = await module.getCompilationInfo();
    const bad = info.messages.filter((x) => x.type === 'error');
    const err = await d.popErrorScope();
    if (bad.length) throw new Error('WGSL: ' + bad.map((x) => `${x.lineNum}:${x.linePos} ${x.message}`).join('; '));
    if (err) throw new Error('WebGPU: ' + err.message);
    this.geoms.set(key, g);
    return g;
  }

  _bind(src, dst, params) {
    const entries = [
      { binding: 0, resource: { buffer: src } },
      { binding: 1, resource: { buffer: dst } },
      { binding: 2, resource: { buffer: this.bw1 } },
      { binding: 3, resource: { buffer: params, offset: 0, size: 16 } },
      { binding: 4, resource: { buffer: this.bwo } },
    ];
    if (this.bwm) entries.push({ binding: 5, resource: { buffer: this.bwm } });
    return this.device.createBindGroup({ layout: this.bgl, entries });
  }

  async _decoder(L) {
    const key = `${L.W}x${L.H}:${L.nRegs}`;
    if (this.decs.has(key)) return this.decs.get(key);
    const d = this.device;
    d.pushErrorScope('validation');
    const module = d.createShaderModule({ code: wgslDecode(this.m, L) });
    const pipeline = d.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    const err = await d.popErrorScope();
    if (err) throw new Error('WebGPU (decoder): ' + err.message);
    this.decs.set(key, pipeline);
    return pipeline;
  }

  destroy() {
    for (const g of this.geoms.values()) { g.A.destroy(); g.B.destroy(); }
    for (const b of [this.bw1, this.bwo, this.bwm]) if (b) b.destroy();
  }
}

const CHUNK = 2048;                       // NCA steps per command buffer = param slots

/** One program running live on the GPU.
 *
 *  Frame f is (instruction c, step w) with f = c*(K+1) + w: w = 0 is the moment
 *  the rectangles have been stamped in, w = K is the end of that instruction.
 *  Seeking backwards restores the nearest checkpoint and re-simulates; that is
 *  exact because the fire mask of global step s is seeded by s alone. */
export class Machine {
  static async create(engine, prog, fire, seed = (Math.random() * 1e9) | 0) {
    const L = new Layout(engine.m, prog.n_regs, prog.word_bits ?? 8);
    const g = await engine._geometry(L.W, L.H);
    const dec = await engine._decoder(L);
    return new Machine(engine, g, dec, L, prog, fire, seed);
  }

  constructor(engine, g, dec, layout, prog, fire, seed) {
    const d = engine.device, U = GPUBufferUsage;
    Object.assign(this, { engine, g, d, layout, P: prog, K: engine.m.k_cycle, seed, fire });
    this.NI = prog.instrs.length;
    this.NR = prog.n_regs;
    this.total = this.NI * (this.K + 1);
    if (this.K % 2) throw new Error('k_cycle must be even: every instruction must end on buffer A');

    this.params = d.createBuffer({ size: CHUNK * PARAM_STRIDE, usage: U.UNIFORM | U.COPY_DST });
    this.seeds = new ArrayBuffer(CHUNK * PARAM_STRIDE);
    this.bgAB = engine._bind(g.A, g.B, this.params);
    this.bgBA = engine._bind(g.B, g.A, this.params);

    const maxCk = Math.max(2, Math.min(256, Math.floor(96e6 / g.stateBytes)));
    this.I = Math.max(1, Math.ceil(this.NI / maxCk));
    this.ckpt = d.createBuffer({ size: (Math.floor((this.NI - 1) / this.I) + 1) * g.stateBytes,
                                 usage: U.COPY_SRC | U.COPY_DST });

    this.decPipe = dec;
    this.decOut = d.createBuffer({ size: Math.max(16, this.NR * 4), usage: U.STORAGE | U.COPY_SRC });
    this.decHist = d.createBuffer({ size: this.NI * this.NR * 4, usage: U.COPY_SRC | U.COPY_DST });
    this.decBG = d.createBindGroup({ layout: dec.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: g.A } },
      { binding: 1, resource: { buffer: this.decOut } }] });

    this.dispBytes = HIST_CH * g.n * 4;
    this.stage = d.createBuffer({ size: this.dispBytes, usage: U.MAP_READ | U.COPY_DST });
    this.stageDec = d.createBuffer({ size: this.NI * this.NR * 4, usage: U.MAP_READ | U.COPY_DST });
    this.reset(seed);
  }

  reset(seed = this.seed) {
    const { d, g, layout, P } = this;
    this.seed = seed;
    const init = new Float32Array(this.engine.m.channels * g.n);
    init.set(layout.dataScreen(P.regs0), 0);
    init.set(layout.stamp(P.instrs[0]), g.n);
    d.queue.writeBuffer(g.A, 0, init);
    d.queue.writeBuffer(g.B, 0, init);
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(g.A, 0, this.ckpt, 0, g.stateBytes);
    d.queue.submit([enc.finish()]);
    this.cur = 0;
    this.completed = 0; this.decRead = 0; this.decoded = new Array(this.NI);
  }

  seek(f) {
    const { d, g, K } = this;
    f = Math.max(0, Math.min(this.total - 1, Math.round(f)));
    if (f < this.cur) {
      const ck = Math.floor(Math.floor(f / (K + 1)) / this.I);
      const enc = d.createCommandEncoder();
      enc.copyBufferToBuffer(this.ckpt, ck * g.stateBytes, g.A, 0, g.stateBytes);
      d.queue.submit([enc.finish()]);
      this.cur = ck * this.I * (K + 1);
    }
    this._advance(f);
  }

  _advance(target) {
    const { d, g, K, P } = this;
    let enc = d.createCommandEncoder(), slot = 0;
    const flush = () => {
      if (slot) d.queue.writeBuffer(this.params, 0, this.seeds, 0, slot * PARAM_STRIDE);
      d.queue.submit([enc.finish()]);
      enc = d.createCommandEncoder(); slot = 0;
    };
    while (this.cur < target) {
      const c = Math.floor(this.cur / (K + 1)), w = this.cur % (K + 1);
      if (w === K) {
        flush();
        d.queue.writeBuffer(g.A, g.n * 4, this.layout.stamp(P.instrs[c + 1]));
        this.cur++;
        if ((c + 1) % this.I === 0)
          enc.copyBufferToBuffer(g.A, 0, this.ckpt, ((c + 1) / this.I) * g.stateBytes, g.stateBytes);
        continue;
      }
      const dv = new DataView(this.seeds, slot * PARAM_STRIDE);
      dv.setUint32(0, (this.seed + (c * K + w) * 2654435761) >>> 0, true);
      dv.setFloat32(4, this.fire, true);
      const pass = enc.beginComputePass();
      pass.setPipeline(g.pipeline);
      pass.setBindGroup(0, w % 2 === 0 ? this.bgAB : this.bgBA, [slot * PARAM_STRIDE]);
      pass.dispatchWorkgroups(g.wg);
      pass.end();
      slot++; this.cur++;
      if (w + 1 === K) {
        const dp = enc.beginComputePass();
        dp.setPipeline(this.decPipe); dp.setBindGroup(0, this.decBG);
        dp.dispatchWorkgroups(Math.ceil(this.NR / 64));
        dp.end();
        enc.copyBufferToBuffer(this.decOut, 0, this.decHist, c * this.NR * 4, this.NR * 4);
        this.completed = Math.max(this.completed, c + 1);
      }
      if (slot === CHUNK) flush();
    }
    flush();
  }

  async read() {
    const { d, g, K } = this;
    const w = this.cur % (K + 1);
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(w % 2 === 0 ? g.A : g.B, 0, this.stage, 0, this.dispBytes);
    const lo = this.decRead, hi = this.completed;
    if (hi > lo) enc.copyBufferToBuffer(this.decHist, lo * this.NR * 4, this.stageDec, 0, (hi - lo) * this.NR * 4);
    d.queue.submit([enc.finish()]);
    const waits = [this.stage.mapAsync(GPUMapMode.READ)];
    if (hi > lo) waits.push(this.stageDec.mapAsync(GPUMapMode.READ, 0, (hi - lo) * this.NR * 4));
    await Promise.all(waits);
    const disp = new Float32Array(this.stage.getMappedRange().slice(0));
    this.stage.unmap();
    if (hi > lo) {
      const u = new Uint32Array(this.stageDec.getMappedRange(0, (hi - lo) * this.NR * 4).slice(0));
      this.stageDec.unmap();
      for (let c = lo; c < hi; c++) this.decoded[c] = Array.from(u.subarray((c - lo) * this.NR, (c - lo + 1) * this.NR));
      this.decRead = hi;
    }
    return disp;
  }

  destroy() {
    for (const b of [this.params, this.ckpt, this.decOut, this.decHist, this.stage, this.stageDec]) b.destroy();
  }
}
