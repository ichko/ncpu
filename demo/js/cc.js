// cc.js — a small C compiler for the stamped NCA machine.
//
// The machine has two instructions on 8-bit registers laid out in one line:
//
//     SUB    a b -> d     d = a - b
//     SUBLEQ a b -> d     d = a - b  only if  a - b <= 0  (signed)
//
// and two hard constraints:
//
//   * no jumps: the program is a straight line, run once, top to bottom;
//   * locality: the three registers of an instruction must lie within a
//     window of 3 (span <= 2) -- the network was trained on local instructions.
//
// So the compiler is a partial evaluator followed by a placer:
//
//   1. C subset -> straight-line IR on virtual registers. Loops are unrolled
//      at compile time (their bounds must be known), an `if` whose condition
//      is only known at run time is PREDICATED: both branches execute and
//      every assignment becomes  x = x + p * (v - x)  with p in {0, 1}.
//      Comparisons yield 0/1 like in C.
//   2. Placement: every virtual register gets a home in memory, two scratch
//      registers between neighbours (S S V S S V ... S S). An IR op whose
//      operands are far apart is executed by WALKING values through the
//      scratch lane -- each hop is "clear s'; s' = 0 - s", 2 instructions that
//      move a value up to 2 registers and flip its sign -- exactly how the
//      Game of Life program carries its constant.
//
// The language: int / char / unsigned (all 8-bit), globals are the inputs,
// fixed-size arrays with compile-time indices, + - * (by a constant)
// < <= > >= == != && || ! ?: = += -= ++ --, for/while with compile-time
// bounds, if/else (predicated when needed), small functions (inlined), and the
// builtins min, max, abs and frame(). Values should stay within -127..127 for
// comparisons and conditional assignments to be exact (signed overflow is
// undefined in C too).
//
// Display pragmas (for the page):
//     #pragma show x y        highlight these variables as the result
//     #pragma bars arr        bar chart of an array, live
//     #pragma grid arr W H    W x H board of an array (non-zero = alive), live
//     #pragma spacetime arr   one row per frame() call

export const WORD_BITS = 8;
const MASK = 255;
const sgn = (v) => (v & 128 ? (v & MASK) - 256 : v & MASK);

export class CompileError extends Error {
  constructor(msg, line) { super(line ? `line ${line}: ${msg}` : msg); this.line = line; }
}

// ── lexer ───────────────────────────────────────────────────────────────────

const KEYWORDS = new Set(['int', 'char', 'unsigned', 'signed', 'const', 'void', 'short', 'long',
  'uint8_t', 'int8_t', 'bool', 'if', 'else', 'for', 'while', 'return', 'break', 'continue']);
const TYPES = new Set(['int', 'char', 'unsigned', 'signed', 'const', 'void', 'short', 'long',
  'uint8_t', 'int8_t', 'bool']);
const PUNCT = ['<<=', '>>=', '++', '--', '+=', '-=', '*=', '/=', '%=', '<=', '>=', '==', '!=', '&&',
  '||', '<<', '>>', '+', '-', '*', '/', '%', '<', '>', '=', '!', '(', ')', '{', '}', '[', ']', ';',
  ',', '?', ':', '&', '|', '^', '~'];

function lex(src) {
  const toks = [], pragmas = [];
  let i = 0, line = 1;
  while (i < src.length) {
    const c = src[i];
    if (c === '\n') { line++; i++; continue; }
    if (/\s/.test(c)) { i++; continue; }
    if (src.startsWith('//', i)) { while (i < src.length && src[i] !== '\n') i++; continue; }
    if (src.startsWith('/*', i)) {
      const e = src.indexOf('*/', i + 2);
      if (e < 0) throw new CompileError('unterminated comment', line);
      for (let k = i; k < e; k++) if (src[k] === '\n') line++;
      i = e + 2; continue;
    }
    if (c === '#') {
      let e = src.indexOf('\n', i); if (e < 0) e = src.length;
      const text = src.slice(i, e).trim();
      const m = /^#\s*pragma\s+(.*)$/.exec(text);
      if (m) pragmas.push({ words: m[1].replace(/[(),]/g, ' ').split(/\s+/).filter(Boolean), line });
      else if (!/^#\s*include/.test(text)) throw new CompileError(`unsupported directive: ${text}`, line);
      i = e; continue;
    }
    if (/[0-9]/.test(c)) {
      const m = /^(0[xX][0-9a-fA-F]+|0[bB][01]+|[0-9]+)[uUlL]*/.exec(src.slice(i));
      let s = m[1], v = s.startsWith('0x') || s.startsWith('0X') ? parseInt(s.slice(2), 16)
        : s.startsWith('0b') || s.startsWith('0B') ? parseInt(s.slice(2), 2) : parseInt(s, 10);
      toks.push({ t: 'num', v, line }); i += m[0].length; continue;
    }
    if (c === "'") {
      const m = /^'(\\?.)'/.exec(src.slice(i));
      if (!m) throw new CompileError('bad character literal', line);
      const ch = m[1].length === 2 ? { n: 10, t: 9, 0: 0, '\\': 92, "'": 39 }[m[1][1]] ?? m[1].charCodeAt(1) : m[1].charCodeAt(0);
      toks.push({ t: 'num', v: ch, line }); i += m[0].length; continue;
    }
    if (/[A-Za-z_]/.test(c)) {
      const m = /^[A-Za-z_][A-Za-z0-9_]*/.exec(src.slice(i));
      toks.push({ t: KEYWORDS.has(m[0]) ? m[0] : 'id', v: m[0], line }); i += m[0].length; continue;
    }
    const p = PUNCT.find((q) => src.startsWith(q, i));
    if (!p) throw new CompileError(`unexpected character '${c}'`, line);
    toks.push({ t: p, line }); i += p.length;
  }
  toks.push({ t: 'eof', line });
  return { toks, pragmas };
}

// ── parser ──────────────────────────────────────────────────────────────────

function parse(toks) {
  let i = 0;
  const peek = (k = 0) => toks[i + k];
  const at = (t) => toks[i].t === t;
  const eat = (t) => { if (toks[i].t !== t) throw new CompileError(`expected '${t}' but found '${toks[i].v ?? toks[i].t}'`, toks[i].line); return toks[i++]; };
  const opt = (t) => (toks[i].t === t ? toks[i++] : null);

  function type() {
    let unsigned = false, any = false;
    while (TYPES.has(peek().t)) {
      const t = toks[i++].t;
      if (t === 'unsigned' || t === 'uint8_t') unsigned = true;
      any = true;
    }
    return any ? { unsigned } : null;
  }

  function declarators(ty, line) {
    const ds = [];
    do {
      const name = eat('id').v;
      let size = null, init = null;
      if (opt('[')) { size = at(']') ? -1 : expr(); eat(']'); }
      if (opt('=')) {
        if (opt('{')) {
          init = [];
          if (!at('}')) do { if (at('}')) break; init.push(assign()); } while (opt(','));
          eat('}');
        } else init = assign();
      }
      ds.push({ name, size, init, unsigned: ty.unsigned, line });
    } while (opt(','));
    return ds;
  }

  function program() {
    const items = [];
    while (!at('eof')) {
      const line = peek().line, ty = type();
      if (!ty) throw new CompileError(`expected a declaration, found '${peek().v ?? peek().t}'`, line);
      if (peek().t === 'id' && peek(1).t === '(') {
        const name = eat('id').v; eat('(');
        const params = [];
        if (!at(')')) do {
          if (at('void') && peek(1).t === ')') { i++; break; }
          const pt = type(); if (!pt) throw new CompileError('expected a parameter type', peek().line);
          params.push(eat('id').v);
        } while (opt(','));
        eat(')');
        if (opt(';')) continue;                     // prototype
        items.push({ k: 'func', name, params, body: block(), line });
      } else {
        items.push({ k: 'decl', ds: declarators(ty, line), line });
        eat(';');
      }
    }
    return items;
  }

  function block() {
    const line = eat('{').line, body = [];
    while (!at('}')) body.push(stmt());
    eat('}');
    return { k: 'block', body, line };
  }

  function stmt() {
    const line = peek().line;
    if (at('{')) return block();
    if (TYPES.has(peek().t)) { const ty = type(); const ds = declarators(ty, line); eat(';'); return { k: 'decl', ds, line }; }
    if (opt('if')) {
      eat('('); const cond = expr(); eat(')');
      const then = stmt(); const els = opt('else') ? stmt() : null;
      return { k: 'if', cond, then, els, line };
    }
    if (opt('for')) {
      eat('(');
      let init = null;
      if (TYPES.has(peek().t)) { const ty = type(); init = { k: 'decl', ds: declarators(ty, line), line }; }
      else if (!at(';')) init = { k: 'expr', e: expr(), line };
      eat(';');
      const cond = at(';') ? null : expr(); eat(';');
      const step = at(')') ? null : expr(); eat(')');
      return { k: 'for', init, cond, step, body: stmt(), line };
    }
    if (opt('while')) { eat('('); const cond = expr(); eat(')'); return { k: 'for', init: null, cond, step: null, body: stmt(), line }; }
    if (opt('return')) { const e = at(';') ? null : expr(); eat(';'); return { k: 'return', e, line }; }
    if (opt('break')) { eat(';'); return { k: 'break', line }; }
    if (opt('continue')) { eat(';'); return { k: 'continue', line }; }
    if (opt(';')) return { k: 'block', body: [], line };
    const e = expr(); eat(';');
    return { k: 'expr', e, line };
  }

  function expr() {
    let e = assign();
    while (at(',')) { const line = eat(',').line; e = { k: 'comma', a: e, b: assign(), line }; }
    return e;
  }
  function assign() {
    const lhs = ternary();
    const t = peek().t;
    if (['=', '+=', '-=', '*=', '/=', '%=', '<<=', '>>='].includes(t)) {
      const line = toks[i++].line;
      return { k: 'assign', op: t, lhs, rhs: assign(), line };
    }
    return lhs;
  }
  function ternary() {
    const c = binary(0);
    if (at('?')) {
      const line = eat('?').line; const a = assign(); eat(':');
      return { k: 'cond', c, a, b: ternary(), line };
    }
    return c;
  }
  const PREC = [['||'], ['&&'], ['|'], ['^'], ['&'], ['==', '!='], ['<', '<=', '>', '>='], ['<<', '>>'], ['+', '-'], ['*', '/', '%']];
  function binary(lv) {
    if (lv === PREC.length) return unary();
    let a = binary(lv + 1);
    while (PREC[lv].includes(peek().t)) {
      const tk = toks[i++];
      a = { k: 'bin', op: tk.t, a, b: binary(lv + 1), line: tk.line };
    }
    return a;
  }
  function unary() {
    const t = peek().t, line = peek().line;
    if (['-', '+', '!', '~'].includes(t)) { i++; return { k: 'un', op: t, a: unary(), line }; }
    if (t === '++' || t === '--') { i++; return { k: 'assign', op: t === '++' ? '+=' : '-=', lhs: unary(), rhs: { k: 'num', v: 1, line }, line }; }
    if (t === '(' && TYPES.has(peek(1).t)) { i++; type(); eat(')'); return unary(); }   // casts are no-ops
    return postfix();
  }
  function postfix() {
    let e = primary();
    for (;;) {
      const line = peek().line;
      if (opt('[')) { const ix = expr(); eat(']'); e = { k: 'index', a: e, ix, line }; }
      else if (at('++') || at('--')) { const op = toks[i++].t; e = { k: 'post', op, a: e, line }; }
      else break;
    }
    return e;
  }
  function primary() {
    const tk = peek();
    if (opt('(')) { const e = expr(); eat(')'); return e; }
    if (tk.t === 'num') { i++; return { k: 'num', v: tk.v, line: tk.line }; }
    if (tk.t === 'id') {
      i++;
      if (opt('(')) {
        const args = [];
        if (!at(')')) do args.push(assign()); while (opt(','));
        eat(')');
        return { k: 'call', name: tk.v, args, line: tk.line };
      }
      return { k: 'var', name: tk.v, line: tk.line };
    }
    throw new CompileError(`unexpected '${tk.v ?? tk.t}'`, tk.line);
  }

  return program();
}

// ── IR builder: partial evaluation into straight-line SUB/SUBLEQ ───────────
//
// A value is either {k} (known at compile time) or {r} (a virtual register).
// Virtual register 0 is the constant zero -- it never gets a home; the placer
// uses a cleared scratch register instead.

const Z = 0;

class Builder {
  constructor() {
    this.vregs = [{ name: '0', kind: 'zero', init: 0 }];
    this.ops = [];
    this.consts = new Map();
    this.tempFree = [];
    this.varFree = [];
    this.line = 0;
  }
  busy() { return new Set(this.vregs.map((v, i) => (v.busy ? i : -1)).filter((i) => i >= 0)); }
  freeNew(snap) { this.vregs.forEach((v, i) => { if (v.busy && v.kind === 'temp' && !snap.has(i)) { v.busy = false; this.tempFree.push(i); } }); }
  vreg(name, kind, init = 0) { this.vregs.push({ name, kind, init: init & MASK }); return this.vregs.length - 1; }
  konst(v) {
    v &= MASK;
    if (v === 0) return Z;
    if (!this.consts.has(v)) this.consts.set(v, this.vreg(`#${sgn(v)}`, 'const', v));
    return this.consts.get(v);
  }
  temp() {
    const r = this.tempFree.length ? this.tempFree.pop() : this.vreg(`t${this.vregs.filter((v) => v.kind === 'temp').length}`, 'temp');
    this.vregs[r].busy = true;
    return r;
  }
  free(v) { if (v && v.r !== undefined && v.temp) { const r = v.r; if (this.vregs[r].busy) { this.vregs[r].busy = false; this.tempFree.push(r); } } }
  emit(op, a, b, d, note) { this.ops.push({ op, a, b, d, note, line: this.line }); }
  reg(v) { return v.r !== undefined ? v.r : this.konst(v.k); }
}

export function compile(src) {
  const { toks, pragmas } = lex(src);
  const items = parse(toks);
  const B = new Builder();
  const funcs = new Map();
  const globals = [];                    // cells, in declaration order
  const scopes = [new Map()];
  const frames = [];                     // frame() positions: index into B.ops
  let predStack = [];                    // [{p: vreg, negG: vreg}]
  let predDepth = 0;                     // scopes.length at which the innermost predicate began
  let callDepth = 0;

  const lookup = (name, line) => {
    for (let s = scopes.length - 1; s >= 0; s--) if (scopes[s].has(name)) return scopes[s].get(name);
    throw new CompileError(`'${name}' is not declared`, line);
  };

  // a cell is one 8-bit variable (or one array element)
  function newCell(name, unsigned, global) {
    return { name, unsigned, global, depth: scopes.length, k: 0, r: null, mode: 'k', fresh: false };
  }
  function cellReg(c) {
    if (c.r !== null) return c.r;
    if (!c.global && B.varFree.length) { c.r = B.varFree.pop(); c.fresh = false; const v = B.vregs[c.r]; if (!v.name.split('/').includes(c.name)) v.name += '/' + c.name; }
    else { c.r = B.vreg(c.name, 'var', c.mode === 'k' ? c.k : 0); c.fresh = true; }
    return c.r;
  }
  function release(scope) {
    for (const sym of scope.values()) if (!sym.global) for (const c of sym.cells) if (c.r !== null) B.varFree.push(c.r);
  }
  // bring a cell into its register (unconditionally -- the value is the same
  // whatever the predicate)
  function materialize(c) {
    if (c.mode === 'r') return;
    const r = cellReg(c);
    if (!c.fresh || B.vregs[r].init !== (c.k & MASK)) {
      if ((c.k & MASK) === 0) B.emit('SUB', r, r, r, `${c.name} = 0`);
      else B.emit('SUB', B.konst(c.k), Z, r, `${c.name} = ${sgn(c.k)}`);
    }
    c.mode = 'r';
  }
  const read = (c) => (c.mode === 'k' ? { k: c.k & MASK } : { r: c.r });

  // ── arithmetic helpers on values ──
  const isK = (v) => v.k !== undefined;
  function sub(a, b, note) {
    if (isK(a) && isK(b)) return { k: (a.k - b.k) & MASK };
    if (isK(b) && (b.k & MASK) === 0) return a;
    const d = B.temp();
    B.emit('SUB', B.reg(a), B.reg(b), d, note); B.free(a); B.free(b);
    return { r: d, temp: true };
  }
  const neg = (a, note) => sub({ k: 0 }, a, note);
  function add(a, b, note) {
    if (isK(a) && isK(b)) return { k: (a.k + b.k) & MASK };
    if (isK(b)) return sub(a, { k: -b.k }, note);
    if (isK(a)) return sub(b, { k: -a.k }, note);
    return sub(a, neg(b, 'negate'), note);
  }
  function min0(y, note) {                 // min(y, 0) -- one SUBLEQ into a cleared register
    if (isK(y)) return { k: sgn(y.k) <= 0 ? y.k : 0 };
    const d = B.temp();
    B.emit('SUB', d, d, d, 'clear');
    B.emit('SUBLEQ', B.reg(y), Z, d, note); B.free(y);
    return { r: d, temp: true };
  }
  const keep = (v) => (v.temp ? { r: v.r } : v);            // a non-freeing alias
  function dup(v) {                       // a second, independent temp copy
    if (isK(v)) return v;
    const d = B.temp(); B.emit('SUB', v.r, Z, d, 'copy'); return { r: d, temp: true };
  }
  function minv(a, b) {                   // min(a, b) = b + min(a - b, 0)
    if (isK(a) && isK(b)) return { k: sgn(a.k) <= sgn(b.k) ? a.k : b.k };
    const m = min0(sub(a, keep(b), 'a − b'), 'min(a − b, 0)');
    return add(b, m, 'min');
  }
  function maxv(a, b) {                   // max(a, b) = a - min(a - b, 0)
    if (isK(a) && isK(b)) return { k: sgn(a.k) >= sgn(b.k) ? a.k : b.k };
    const m = min0(sub(keep(a), b, 'a − b'), 'min(a − b, 0)');
    return sub(a, m, 'max');
  }
  // [y <= 0] as 0/1:  1 - (min(max(y, 0) - 1, 0) + 1)
  function le0(y) {
    if (isK(y)) return { k: sgn(y.k) <= 0 ? 1 : 0, flag: true };
    const h = sub(keep(y), min0(keep(y), 'min(y, 0)'), 'max(y, 0)'); B.free(y);
    const m2 = min0(sub(h, { k: 1 }, '− 1'), '−[y > 0]');
    const s = neg(m2, '[y ≤ 0]');
    s.flag = true;
    return s;
  }
  const not = (s) => { const r = sub({ k: 1 }, s, 'not'); r.flag = true; return r; };
  function bool(v) {                       // C truthiness, as 0/1
    if (isK(v)) return { k: v.k & MASK ? 1 : 0, flag: true };
    if (v.flag) return v;
    const a = le0(keep(v)), b = le0(neg(v, '−x'));
    const eq = sub(a, sub({ k: 1 }, b), '== 0');
    return not(eq);
  }
  function cmp(op, a, b) {
    if (isK(a) && isK(b)) {
      const x = sgn(a.k), y = sgn(b.k);
      return { k: { '<': x < y, '<=': x <= y, '>': x > y, '>=': x >= y, '==': x === y, '!=': x !== y }[op] ? 1 : 0, flag: true };
    }
    if (op === '<=') return le0(sub(a, b, 'a − b'));
    if (op === '>=') return le0(sub(b, a, 'b − a'));
    if (op === '>') return not(le0(sub(a, b, 'a − b')));
    if (op === '<') return not(le0(sub(b, a, 'b − a')));
    const y = sub(a, b, 'a − b');
    const s1 = le0(keep(y)), s2 = le0(neg(y, '−y'));
    const eq = sub(s1, sub({ k: 1 }, s2), '==');
    eq.flag = true;
    return op === '==' ? eq : not(eq);
  }
  const and = (p, q) => { const r = minv(p, q); r.flag = true; return r; };
  const or = (p, q) => { const r = maxv(p, q); r.flag = true; return r; };
  function mulk(a, k) {                    // a * k for a constant k: shift and add
    k &= MASK;
    if (k === 0) { B.free(a); return { k: 0 }; }
    let acc = null, pw = a;
    for (let bit = 0; bit < 8; bit++) {
      if (k & (1 << bit)) acc = acc ? add(acc, keep(pw), 'add') : (k >> (bit + 1) ? dup(pw) : pw);
      if (!(k >> (bit + 1))) return acc;
      const nx = add(keep(pw), keep(pw), 'double'); B.free(pw); pw = nx;
    }
    return acc;
  }

  // ── predication ──
  // select needs negG = -127 if p == 0 else 0, so that  t = p ? d : 0  is
  // two masked SUBLEQs (the negative and the positive part of d).
  const predFree = [];
  function predReg(kind) {
    const j = predFree.findIndex((r) => B.vregs[r].name[0] === kind);
    if (j >= 0) return predFree.splice(j, 1)[0];
    return B.vreg(`${kind}${B.vregs.filter((v) => v.kind === 'pred' && v.name[0] === kind).length}`, 'pred');
  }
  function pushPred(p) {
    const P = predReg('p');
    B.emit('SUB', B.reg(p), Z, P, 'predicate'); B.free(p);
    // negG = -127 if p == 0 else 0.  With u = p - 1 in {-1, 0}:
    //   X = 0; SUBLEQ 127 u -> X   (127 - u is -128 <= 0 only when u = -1)
    //   negG = X - u               (-128 + 1 = -127, or 0)
    const u = sub({ r: P }, { k: 1 }, 'u = p − 1');
    const X = B.temp();
    B.emit('SUB', X, X, X, 'clear');
    B.emit('SUBLEQ', B.konst(127), u.r, X, '−128 if p = 0');
    const G = predReg('g');
    B.emit('SUB', X, u.r, G, 'mask bias = −127·(1 − p)');
    B.free(u); B.free({ r: X, temp: true });
    predStack.push({ p: P, negG: G });
  }
  function popPred() { const { p, negG } = predStack.pop(); predFree.push(p, negG); }
  function maskP(d) {                      // p ? d : 0
    const { negG } = predStack[predStack.length - 1];
    const dn = min0(keep(d), 'neg part');
    const dp = sub(d, keep(dn), 'pos part');
    const t1 = B.temp(); B.emit('SUB', t1, t1, t1, 'clear');
    B.emit('SUBLEQ', dn.r ?? B.reg(dn), negG, t1, 'if p: neg part'); B.free(dn);
    const ndp = neg(dp, '−pos part');
    const t2 = B.temp(); B.emit('SUB', t2, t2, t2, 'clear');
    B.emit('SUBLEQ', B.reg(ndp), negG, t2, 'if p: −pos part'); B.free(ndp);
    return sub({ r: t1, temp: true }, { r: t2, temp: true }, 'p ? d : 0');
  }

  // x = p ? v : x  on register x, under the innermost predicate
  function select(x, v, note) {
    const d = sub(v, { r: x }, 'new − old');
    const t = maskP(d);
    const nt = neg(t, 'negate');
    B.emit('SUB', x, nt.r, x, `if p: ${note}`); B.free(nt);
  }
  function assignCell(c, v, note) {
    const pred = predStack.length && c.depth <= predDepth;
    if (!pred) {
      if (isK(v) && !c.global) { c.k = v.k & MASK; c.mode = 'k'; return; }
      const r = cellReg(c);
      if (isK(v)) {
        if ((v.k & MASK) === 0) B.emit('SUB', r, r, r, note);
        else B.emit('SUB', B.konst(v.k), Z, r, note);
      } else if (v.r !== r) {
        // the temp was just produced by a plain SUB: write the cell directly
        const last = B.ops[B.ops.length - 1];
        if (v.temp && last && last.op === 'SUB' && last.d === v.r && last.a !== v.r && last.b !== v.r) {
          last.d = r; last.note = note; B.free(v);
        } else { B.emit('SUB', v.r, Z, r, note); B.free(v); }
      }
      c.mode = 'r';
      return;
    }
    materialize(c);
    select(c.r, v, note);
  }

  // ── lvalues ──
  function lvalue(e) {
    if (e.k === 'var') {
      const s = lookup(e.name, e.line);
      if (s.size !== null) throw new CompileError(`'${e.name}' is an array`, e.line);
      return s.cells[0];
    }
    if (e.k === 'index') {
      if (e.a.k !== 'var') throw new CompileError('only simple arrays are supported', e.line);
      const s = lookup(e.a.name, e.line);
      if (s.size === null) throw new CompileError(`'${e.a.name}' is not an array`, e.line);
      const ix = ev(e.ix);
      if (!isK(ix)) throw new CompileError(`index of '${e.a.name}' must be known at compile time (loops are unrolled, so a loop counter is fine)`, e.line);
      const i = sgn(ix.k);
      if (i < 0 || i >= s.size) throw new CompileError(`index ${i} is outside ${e.a.name}[${s.size}]`, e.line);
      return s.cells[i];
    }
    throw new CompileError('cannot assign to this', e.line);
  }

  // ── expressions ──
  function ev(e) {
    B.line = e.line ?? B.line;
    switch (e.k) {
      case 'num': return { k: e.v & MASK };
      case 'var': case 'index': return read(lvalue(e));
      case 'comma': { B.free(ev(e.a)); return ev(e.b); }
      case 'un': {
        const a = ev(e.a);
        if (e.op === '+') return a;
        if (e.op === '-') return neg(a, 'negate');
        if (e.op === '!') return not(bool(a));
        if (isK(a)) return { k: ~a.k & MASK };
        return sub({ k: -1 }, a, '~');                 // ~a = -1 - a
      }
      case 'bin': {
        const op = e.op;
        if (op === '&&' || op === '||') {
          const a = bool(ev(e.a));
          if (isK(a) && (op === '&&' ? !a.k : a.k)) return a;     // short-circuit on a known value
          const b = bool(ev(e.b));
          if (isK(a)) return b;
          return op === '&&' ? and(a, b) : or(a, b);
        }
        const a = ev(e.a), b = ev(e.b);
        if (['<', '<=', '>', '>=', '==', '!='].includes(op)) return cmp(op, a, b);
        if (op === '+') return add(a, b, 'add');
        if (op === '-') return sub(a, b, 'subtract');
        if (op === '*') {
          if (isK(a) && isK(b)) return { k: (a.k * b.k) & MASK };
          if (isK(b)) return mulk(a, b.k);
          if (isK(a)) return mulk(b, a.k);
          throw new CompileError('multiplying two run-time values is not supported (one side must be a constant)', e.line);
        }
        if (op === '<<') {
          if (!isK(b)) throw new CompileError('shift amount must be a constant', e.line);
          return isK(a) ? { k: (a.k << b.k) & MASK } : mulk(a, 1 << b.k);
        }
        if (isK(a) && isK(b)) {
          const x = sgn(a.k), y = sgn(b.k);
          if ((op === '/' || op === '%') && y === 0) throw new CompileError('division by zero', e.line);
          const r = { '/': Math.trunc(x / y), '%': x % y, '>>': x >> y, '&': x & y, '|': x | y, '^': x ^ y }[op];
          return { k: r & MASK };
        }
        throw new CompileError(`'${op}' needs compile-time operands (the machine only subtracts)`, e.line);
      }
      case 'cond': {
        const c = bool(ev(e.c));
        if (isK(c)) return c.k ? ev(e.a) : ev(e.b);
        // r = b; if (c) r = a
        const r = B.temp();
        const vb = ev(e.b);
        B.emit('SUB', B.reg(vb), Z, r, '?: else'); B.free(vb);
        pushPred(c);
        select(r, ev(e.a), '?: then');
        popPred();
        return { r, temp: true };
      }
      case 'assign': {
        const c = lvalue(e.lhs);
        let v;
        if (e.op === '=') v = ev(e.rhs);
        else {
          const bop = e.op.slice(0, -1);
          v = ev({ k: 'bin', op: bop, a: { k: '_v', v: read(c) }, b: e.rhs, line: e.line });
        }
        assignCell(c, v, `${c.name} ${e.op} …`);
        return read(c);
      }
      case '_v': return e.v;
      case 'post': {
        const c = lvalue(e.a), old = read(c);
        const before = isK(old) ? old : dup(old);
        assignCell(c, e.op === '++' ? add(read(c), { k: 1 }, 'inc') : sub(read(c), { k: 1 }, 'dec'), `${c.name}${e.op}`);
        return before;
      }
      case 'call': return call(e);
    }
    throw new CompileError(`unsupported expression '${e.k}'`, e.line);
  }

  function call(e) {
    const args = () => e.args.map(ev);
    if (e.name === 'min' || e.name === 'max') {
      const [a, b] = args(); if (!b) throw new CompileError(`${e.name} needs two arguments`, e.line);
      return e.name === 'min' ? minv(a, b) : maxv(a, b);
    }
    if (e.name === 'abs') {
      const [a] = args();
      if (isK(a)) return { k: Math.abs(sgn(a.k)) & MASK };
      return maxv(dup(a), neg(a, '−x'));
    }
    if (e.name === 'frame') { frames.push(B.ops.length); return { k: 0 }; }
    const f = funcs.get(e.name);
    if (!f) throw new CompileError(`unknown function '${e.name}'`, e.line);
    if (f.params.length !== e.args.length) throw new CompileError(`${e.name} takes ${f.params.length} arguments`, e.line);
    if (++callDepth > 16) throw new CompileError('recursion is not supported (functions are inlined)', e.line);
    const vals = args();
    scopes.push(new Map());
    f.params.forEach((p, j) => {
      const c = newCell(p, false, false);
      scopes[scopes.length - 1].set(p, { size: null, cells: [c] });
      assignCell(c, vals[j], `${p} = arg`);
    });
    let ret = { k: 0 };
    try { execBlock(f.body.body); }
    catch (x) { if (x.ret) ret = x.v; else throw x; }
    release(scopes.pop()); callDepth--;
    return ret;
  }

  // ── statements ──
  function declare(d, global) {
    const scope = scopes[scopes.length - 1];
    if (scope.has(d.name)) throw new CompileError(`'${d.name}' is declared twice`, d.line);
    let size = null;
    if (d.size !== null) {
      if (d.size === -1) size = Array.isArray(d.init) ? d.init.length : 0;
      else { const s = ev(d.size); if (!isK(s)) throw new CompileError('array size must be a constant', d.line); size = s.k; }
      if (size < 1 || size > 128) throw new CompileError('array size must be 1..128', d.line);
    }
    const n = size ?? 1;
    const cells = Array.from({ length: n }, (_, j) => newCell(size === null ? d.name : `${d.name}[${j}]`, d.unsigned, global));
    const sym = { size, cells, unsigned: d.unsigned, global };
    scope.set(d.name, sym);
    if (global) globals.push(...cells.map((c) => ({ c, sym: d.name })));
    const inits = d.init === null ? [] : Array.isArray(d.init) ? d.init : [d.init];
    if (inits.length > n) throw new CompileError('too many initializers', d.line);
    if (global) {
      cells.forEach((c, j) => {
        const v = j < inits.length ? ev(inits[j]) : { k: 0 };
        if (!isK(v)) throw new CompileError('global initializers must be constants', d.line);
        c.k = v.k; c.r = B.vreg(c.name, 'var', v.k); c.mode = 'r';
      });
    } else {
      cells.forEach((c, j) => {
        const v = j < inits.length ? ev(inits[j]) : { k: 0 };
        assignCell(c, v, `${c.name} = …`);
      });
    }
  }

  function execBlock(body) {
    scopes.push(new Map());
    try { for (const s of body) exec(s); }
    finally { release(scopes.pop()); }
  }

  let unrolled = 0;
  function exec(s) {
    B.line = s.line;
    switch (s.k) {
      case 'block': return execBlock(s.body);
      case 'decl': { const snap = B.busy(); for (const d of s.ds) declare(d, false); B.freeNew(snap); return; }
      case 'expr': { const snap = B.busy(); B.free(ev(s.e)); B.freeNew(snap); return; }
      case 'return': {
        if (predStack.length) throw new CompileError('return inside a run-time if is not supported', s.line);
        throw { ret: true, v: s.e ? ev(s.e) : { k: 0 } };
      }
      case 'break': case 'continue':
        if (predStack.length) throw new CompileError(`${s.k} inside a run-time if is not supported`, s.line);
        throw { [s.k]: true };
      case 'if': {
        const c = bool(ev(s.cond));
        if (isK(c)) { if (c.k) exec(s.then); else if (s.els) exec(s.els); return; }
        const outer = predStack.length ? { r: predStack[predStack.length - 1].p } : null;
        const pElse = s.els ? (outer ? and(outer, not(keep(c))) : not(keep(c))) : null;
        const pThen = outer ? and(outer, c) : c;
        const saveDepth = predDepth;
        predDepth = scopes.length;
        pushPred(pThen);
        exec(s.then);
        popPred();
        if (s.els) { pushPred(pElse); exec(s.els); popPred(); }
        predDepth = saveDepth;
        return;
      }
      case 'for': {
        scopes.push(new Map());
        try {
          if (s.init) exec(s.init);
          for (let n = 0; ; n++) {
            if (s.cond) {
              B.line = s.line;
              const c = bool(ev(s.cond));
              if (!isK(c)) throw new CompileError('loop condition must be known at compile time — the machine has no jumps, so loops are unrolled. Use a fixed bound and an if inside.', s.line);
              if (!c.k) break;
            }
            if (n >= 4096 || ++unrolled > 100000) throw new CompileError('loop does not terminate (unrolled 4096 times)', s.line);
            try { exec(s.body); }
            catch (x) { if (x.break) break; if (!x.continue) throw x; }
            if (s.step) { B.line = s.line; B.free(ev(s.step)); }
          }
        } finally { release(scopes.pop()); }
        return;
      }
    }
    throw new CompileError(`unsupported statement '${s.k}'`, s.line);
  }

  // ── top level ──
  for (const it of items) {
    if (it.k === 'func') funcs.set(it.name, it);
    else for (const d of it.ds) { B.line = d.line; declare(d, true); }
  }
  const main = funcs.get('main');
  if (!main) throw new CompileError('no main() function');
  try { execBlock(main.body.body); } catch (x) { if (!x.ret) throw x; }
  if (B.ops.length === 0) throw new CompileError('the program does nothing at run time (everything was computed by the compiler)');

  // ── displays ──
  const sym = (name, line) => {
    const s = scopes[0].get(name);
    if (!s) throw new CompileError(`#pragma: '${name}' is not a global`, line);
    return s;
  };
  const display = { show: [], screens: [] };
  for (const p of pragmas) {
    const [kind, name, ...rest] = p.words;
    if (kind === 'show') { for (const n of p.words.slice(1)) display.show.push(...sym(n, p.line).cells.map((c) => c.r)); continue; }
    if (!['bars', 'grid', 'spacetime'].includes(kind)) throw new CompileError(`unknown pragma '${kind}'`, p.line);
    const s = sym(name, p.line);
    const scr = { kind, name, vregs: s.cells.map((c) => c.r), signed: !s.unsigned };
    if (kind === 'grid') {
      scr.w = +rest[0]; scr.h = +rest[1];
      if (!(scr.w * scr.h === s.cells.length)) throw new CompileError(`grid ${name}: ${rest[0]}×${rest[1]} ≠ ${s.cells.length} cells`, p.line);
    }
    if (kind === 'spacetime') scr.frames = frames.slice();
    display.screens.push(scr);
  }

  return place(B, globals, display, src.split('\n'));
}

// ── placement: homes for virtual registers, walks through the scratch lane ──

function place(B, globals, display, srcLines) {
  const V = B.vregs, n = V.length;
  // order the registers so that the ones used together sit together: a greedy
  // chain on co-occurrence. Globals keep their declaration order (they are the
  // program's visible memory), and the chain grows around them.
  const w = new Map();
  const bump = (x, y, k) => { if (x === y || !x || !y) return; const key = x < y ? `${x},${y}` : `${y},${x}`; w.set(key, (w.get(key) || 0) + k); };
  for (const o of B.ops) { bump(o.a, o.b, 1); bump(o.a, o.d, 2); bump(o.b, o.d, 2); }
  const W_ = (x, y) => w.get(x < y ? `${x},${y}` : `${y},${x}`) || 0;
  const used = new Set();
  for (const o of B.ops) { used.add(o.a); used.add(o.b); used.add(o.d); }
  for (const g of globals) used.add(g.c.r);
  for (const s of display.show) used.add(s);
  used.delete(Z);
  // greedy chain: start from the first global, then always append the register
  // most attached to the last few placed (ties: declaration order)
  const order = [];
  const placed = new Set();
  const cand = [...used].sort((x, y) => x - y);
  const affinity = (r, tail) => tail.reduce((s, x, j) => s + W_(r, x) / (j + 1), 0);
  const gl = globals.map((g) => g.c.r).filter((r) => used.has(r));
  let cur = gl.length ? gl[0] : cand[0];
  while (cur !== undefined) {
    order.push(cur); placed.add(cur);
    const tail = order.slice(-4).reverse();
    let best, bs = -1;
    for (const r of cand) if (!placed.has(r)) {
      const s = affinity(r, tail);
      if (s > bs) { bs = s; best = r; }
    }
    cur = best;
  }
  const home = new Map();
  order.forEach((r, j) => home.set(r, 3 * j + 2));
  const NS = 3 * order.length + 2;
  const isVar = (s) => s >= 2 && (s - 2) % 3 === 0 && s < NS - 1;
  const labels = Array.from({ length: NS }, (_, i) => `·${i}`);
  const regs0 = new Array(NS).fill(0);
  for (const [r, s] of home) { labels[s] = V[r].name; regs0[s] = V[r].init; }

  const out = [];
  const zero = new Uint8Array(NS).fill(1);     // scratch known to hold 0
  let note = '', src = 0;
  const lab = (s) => labels[s];
  function put(op, a, b, d, nt) {
    out.push({ op, a, b, dst: d, note: nt ?? note, src,
      span: Math.max(a, b, d) - Math.min(a, b, d),
      text: `${op.padEnd(6)} ${lab(a)} ${lab(b)} -> ${lab(d)}` });
    if (!isVar(d)) zero[d] = 0;
  }
  function clear(s) { if (!zero[s]) { put('SUB', s, s, s, 'clear'); zero[s] = 1; } }
  const scratchNear = (s) => [s - 2, s - 1, s + 1, s + 2].filter((x) => x >= 0 && x < NS && !isVar(x));

  // shortest walk carrying +value from slot `from` (a var: first hop negates)
  // into one of `targets` (scratch slots), avoiding `avoid`
  function carry(from, fromIsVar, targets, avoid = []) {
    const goal = new Set(targets.filter((t) => !avoid.includes(t)));
    const start = fromIsVar ? -1 : 1;
    if (!fromIsVar && goal.has(from)) return from;
    // BFS over (slot, sign)
    const key = (s, g) => s * 2 + (g > 0 ? 1 : 0);
    const prev = new Map(), q = [];
    const first = fromIsVar ? scratchNear(from) : [from];
    for (const s of first) {
      if (avoid.includes(s)) continue;
      const g = fromIsVar ? -1 : 1, k = key(s, g);
      if (!prev.has(k)) { prev.set(k, null); q.push([s, g]); }
    }
    let end = null;
    for (let h = 0; h < q.length; h++) {
      const [s, g] = q[h];
      if (g > 0 && goal.has(s)) { end = [s, g]; break; }
      for (const t of scratchNear(s)) {
        if (avoid.includes(t)) continue;
        const k = key(t, -g);
        if (!prev.has(k)) { prev.set(k, [s, g]); q.push([t, -g]); }
      }
    }
    if (!end) throw new CompileError('internal: no walk found');
    const path = [];
    for (let cur = end; cur; cur = prev.get(key(cur[0], cur[1]))) path.unshift(cur[0]);
    let at = fromIsVar ? from : path.shift();
    for (const s of path) {
      clear(s);
      put('SUB', s, at, s, fromIsVar && at === from ? `carry −${lab(from)}` : 'carry');
      at = s;
    }
    void start;
    return at;
  }
  // a zero scratch Zs such that span(Q, Zs, D) <= 2
  function zeroFor(Q, D) {
    const c = scratchNear(D).filter((s) => s !== Q && Math.max(s, Q, D) - Math.min(s, Q, D) <= 2);
    const z = c.find((s) => zero[s]) ?? c[0];
    clear(z);
    return z;
  }

  const irStart = [];
  for (const o of B.ops) {
    irStart.push(out.length);
    note = o.note; src = Math.max(0, o.line - 1);
    const { op } = o;
    const A = o.a === Z ? null : home.get(o.a), Bp = o.b === Z ? null : home.get(o.b), D = home.get(o.d);
    if (o.a === o.b) { put('SUB', D, D, D); continue; }                     // d = 0
    if (Bp === null) {                                                         // d = a
      if (o.a === o.d) continue;
      const Q = carry(A, true, scratchNear(D));
      put(op, Q, zeroFor(Q, D), D);
      continue;
    }
    if (A === null) {                                                          // d = -b
      if (o.b === o.d) { const z = scratchNear(D).find((s) => zero[s]) ?? scratchNear(D)[0]; clear(z); put(op, z, D, D); continue; }
      const Q = carry(Bp, true, scratchNear(D));
      put(op, zeroFor(Q, D), Q, D);
      continue;
    }
    if (o.a === o.d) { const Q = carry(Bp, true, scratchNear(D)); put(op, D, Q, D); continue; }
    if (o.b === o.d) { const Q = carry(A, true, scratchNear(D)); put(op, Q, D, D); continue; }
    // general: r = a - b next to whichever operand is nearer d, then r -> d
    let P;
    if (Math.abs(A - D) < Math.abs(Bp - D)) {
      P = carry(Bp, true, scratchNear(A));
      put('SUB', A, P, P, 'a − b');
    } else {
      P = carry(A, true, scratchNear(Bp));
      put('SUB', P, Bp, P, 'a − b');
    }
    const Q = carry(P, false, scratchNear(D));
    put(op, Q, zeroFor(Q, D), D);
  }

  for (const i of out) if (i.span > 2) throw new CompileError(`internal: span ${i.span} at ${i.text}`);

  const slot = (r) => home.get(r);
  const screens = display.screens.map((s) => {
    const regs = s.vregs.map(slot);
    if (s.kind === 'spacetime') {
      // frame() after IR op k-1 = the state after machine instruction irStart[k] - 1
      const rows = s.frames.map((k) => ({ at: (k < irStart.length ? irStart[k] : out.length) - 1, regs }));
      return { kind: 'spacetime', w: regs.length, h: rows.length, rows, signed: s.signed };
    }
    return { kind: s.kind, regs, w: s.w, h: s.h, signed: s.signed, name: s.name };
  });

  return {
    labels, regs0, instrs: out, n_regs: NS, word_bits: WORD_BITS,
    inputs: globals.map((g) => slot(g.c.r)).filter((s) => s !== undefined),
    outputs: display.show.length ? display.show.map(slot) : globals.map((g) => slot(g.c.r)).filter((s) => s !== undefined),
    signedRegs: Object.fromEntries(globals.map((g) => [slot(g.c.r), !g.c.unsigned])),
    screens, irOps: B.ops.length, source: srcLines,
  };
}

// reference semantics, for the trace the page checks the network against
export function step(regs, ins) {
  const r = (regs[ins.a] - regs[ins.b]) & MASK;
  const out = regs.slice();
  if (ins.op === 'SUB' || sgn(r) <= 0) out[ins.dst] = r;
  return out;
}
export function trace(prog) {
  const t = [prog.regs0.slice()];
  for (const i of prog.instrs) t.push(step(t[t.length - 1], i));
  return t;
}
export { sgn as signed8 };
