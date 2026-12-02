"""Named programs for the v15 tape machine (4 registers, SUB / SUBLEQ).

programs(bits)[name] = (tape, start register values). The program is a ring executed forever.
Arithmetic is mod 2**bits; PROGRAMS = programs(4)."""


def programs(bits=4):
    # (op, a, b, d): d <- a - b   (SUBLEQ: only if a - b <= 0 as a signed value)
    NEG = lambda v: (-v) % (1 << bits)  # noqa: E731
    return {
        # r0 = x, r1 = 1, r2 = -1, r3 = 0:  x <- x - (-1)
        "counter": ([("SUB", 3, 3, 3), ("SUB", 3, 1, 2), ("SUB", 0, 2, 0)],
                    [(x, 1, 0, 0) for x in (0, 5, 9, 14)]),
        # r0, r1 = F(k), F(k+1); r2 temp; r3 = 0:  t = -F1; t = F0 - t; F0 = F1; F1 = t
        "fib": ([("SUB", 3, 1, 2), ("SUB", 0, 2, 2), ("SUB", 1, 3, 0), ("SUB", 2, 3, 1)],
                [(0, 1, 0, 0), (2, 7, 0, 0), (5, 3, 0, 0), (13, 11, 0, 0)]),
        # r0 = -a, r1 = -b (values kept negated so SUBLEQ can write them), r3 = 0:
        #   a > b: a -= b;  b >= a: b -= a.  Ends at a = 0, b = gcd.
        "gcd": ([("SUBLEQ", 0, 1, 0), ("SUBLEQ", 1, 0, 1), ("SUB", 3, 3, 3)],
                [(NEG(a), NEG(b), 0, 0) for a, b in ((6, 4), (7, 3), (5, 5), (6, 3))]),
        # r0 = x, r1 = 3, r2 / r3 temps:  x <- 5x + 3 mod 16 (full period 16)
        "lcg": ([("SUB", 2, 2, 2), ("SUB", 2, 0, 2), ("SUB", 0, 2, 3), ("SUB", 3, 2, 3),
                 ("SUB", 3, 2, 3), ("SUB", 3, 2, 3), ("SUB", 2, 2, 2), ("SUB", 2, 1, 2),
                 ("SUB", 3, 2, 0)],
                [(x, 3, 0, 0) for x in (0, 1, 7, 12)]),
    }


PROGRAMS = programs(4)
