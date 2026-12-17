// Compile the C presets of the browser demo and print them as JSON, for
// scripts/export_machine_web.py --verify.
//     node scripts/cc_presets.mjs > /tmp/presets.json
import { compile, trace } from '../demo/js/cc.js';
import { PRESETS } from '../demo/js/presets.js';

const out = [];
for (const p of PRESETS) {
  const prog = compile(p.src);
  out.push({ id: p.id, regs0: prog.regs0, instrs: prog.instrs.map(({ op, a, b, dst }) => ({ op, a, b, dst })),
             trace: trace(prog) });
  console.error(`${p.id.padEnd(8)} ${String(prog.instrs.length).padStart(5)} instr  ${prog.n_regs} regs`);
}
console.log(JSON.stringify(out));
