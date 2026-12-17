// C presets for demo/machine.html. Each one compiles live with cc.js; edit it
// in the page and it recompiles. Game of Life is not here: it is a precompiled
// program (demo/data/machine.json).

export const PRESETS = [
  {
    id: 'fib', name: 'Fibonacci',
    src: `// Fibonacci by repeated addition.
// The machine can only subtract: a + b compiles to a - (0 - b).
unsigned int a = 1, b = 1;
#pragma show b

int main() {
  for (int i = 0; i < 10; i++) {   // unrolled: the machine has no jumps
    unsigned int t = a + b;
    a = b;
    b = t;
  }
}
`,
  },
  {
    id: 'max3', name: 'max of three',
    src: `// An if whose condition is only known at run time is predicated:
// both outcomes are computed and SUBLEQ decides which one is written.
int a = 3, b = 9, c = 5, m;
#pragma show m

int main() {
  m = a;
  if (b > m) m = b;
  if (c > m) m = c;
}
`,
  },
  {
    id: 'gcd', name: 'gcd',
    src: `// Euclid by subtraction. The loop is unrolled 6 times;
// once a == b every remaining pass changes nothing.
int a = 48, b = 18;
#pragma show a

int main() {
  for (int i = 0; i < 6; i++) {
    if (a > b) a = a - b;
    else if (b > a) b = b - a;
  }
}
`,
  },
  {
    id: 'sort', name: 'sort',
    src: `// Bubble sort with branch-free compare-and-swap.
int v[6] = {50, 20, 60, 10, 40, 30};
#pragma bars v

int main() {
  for (int i = 0; i < 5; i++)
    for (int j = 0; j < 5 - i; j++) {
      int x = v[j], y = v[j + 1];
      v[j] = min(x, y);
      v[j + 1] = max(x, y);
    }
}
`,
  },
  {
    id: 'rule90', name: 'rule 90',
    src: `// The 1D cellular automaton rule 90: each cell becomes left XOR right.
// Alive is 128, which makes XOR a plain subtraction:
// 128 - 128 = 0 and 0 - 128 = 128 (mod 256).
unsigned char c[15] = {0, 0, 0, 0, 0, 0, 0, 128, 0, 0, 0, 0, 0, 0, 0};
unsigned char n[15];
#pragma spacetime c

int main() {
  frame();                          // one screen row per frame()
  for (int g = 0; g < 7; g++) {
    for (int k = 0; k < 15; k++)
      n[k] = (k > 0 ? c[k - 1] : 0) - (k < 14 ? c[k + 1] : 0);
    for (int k = 0; k < 15; k++)
      c[k] = n[k];
    frame();
  }
}
`,
  },
  {
    id: 'empty', name: 'your program',
    src: `// Write C here. It compiles as you type.
//   8-bit int / char / unsigned; globals are the machine's inputs
//   + - and * by a constant; < <= > >= == != && || ! ?:
//   for / while with bounds known at compile time (they are unrolled)
//   if / else on run-time values (predicated)
//   arrays with compile-time indices, small functions, min max abs
//   #pragma show x | bars arr | grid arr W H | spacetime arr + frame()
int x = 7, y;
#pragma show y

int main() {
  y = x * 3 - 1;
}
`,
  },
];
