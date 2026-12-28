"""Independent check of the extension claims. Written from the definitions, not from the supplied scripts."""
import itertools, sys, math
from fractions import Fraction
from functools import lru_cache
from collections import defaultdict

def des(p): return sum(p[i] > p[i+1] for i in range(len(p)-1))
def inv(p): return sum(p[i] > p[j] for i in range(len(p)) for j in range(i+1, len(p)))
def moves(p):
    for i in range(len(p)-1):
        if p[i] > p[i+1]:
            q = list(p); q[i], q[i+1] = q[i+1], q[i]; yield tuple(q)
def inverse(p):
    r = [0]*len(p)
    for i, v in enumerate(p): r[v-1] = i+1
    return tuple(r)
def ides(p): return des(inverse(p))

print("== A. C1: inverse symmetry of the uniform-route marginals from the reversed line")
for n in range(2, 10):
    w0 = tuple(range(n, 0, -1))
    # completions
    perms_by_inv = defaultdict(list)
    level = {w0: 1}; levels = []
    while level:
        levels.append(level)
        nxt = defaultdict(int)
        for q, c in level.items():
            for r in moves(q): nxt[r] += c
        level = dict(nxt)
    # completions N(q): by symmetry compute backward
    N = {tuple(range(1, n+1)): 1}
    for lev in reversed(levels[:-1]):
        for q in lev: N[q] = sum(N[r] for r in moves(q))
    total = N[w0]
    sym = True; means = []; imono_path = True
    for lev in levels:
        mass = {q: c*N[q] for q, c in lev.items()}
        assert sum(mass.values()) == total
        if n <= 8:
            for q, m in mass.items():
                if mass.get(inverse(q), 0) != m: sym = False
        means.append(Fraction(sum(m*des(q) for q, m in mass.items()), total))
    if n <= 7:
        for lev in levels:
            for q in lev:
                for r in moves(q):
                    if ides(r) > ides(q): imono_path = False
    mono = all(means[k+1] <= means[k] for k in range(len(means)-1))
    print(f"n={n} routes={total} marginals inverse-symmetric={sym if n<=8 else 'not tested'} "
          f"inverse-descents never rise on a move={imono_path if n<=7 else 'not tested'} mean Des nonincreasing={mono}")
