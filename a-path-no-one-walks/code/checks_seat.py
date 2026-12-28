"""No one Mole can sit in the Eagle's seat (Result R5).

For every start of 3 to 7 elements, compute the equal-weight averaged Mole
journey exactly (rational arithmetic) and ask whether any single route walks it
exactly. Writes ../results_seat.json. Runs in well under a minute.
"""
import itertools, json
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

def des(p): return sum(p[i] > p[i + 1] for i in range(len(p) - 1))

def moves(p):
    for i in range(len(p) - 1):
        if p[i] > p[i + 1]:
            q = list(p); q[i], q[i + 1] = q[i + 1], q[i]; yield tuple(q)

out = {}
for n in range(3, 8):
    @lru_cache(None)
    def N(p):
        ms = list(moves(p)); return 1 if not ms else sum(N(q) for q in ms)
    s = dict(unsorted_starts=0, routes_differ=0, some_route_walks_average=0, average_has_fractional_value=0)
    for w in itertools.permutations(range(1, n + 1)):
        if des(w) == 0: continue
        s["unsorted_starts"] += 1
        level, total, means, differ = {w: 1}, N(w), [], False
        while level:
            means.append(Fraction(sum(c * N(q) * des(q) for q, c in level.items()), total))
            differ |= len({des(q) for q in level}) > 1
            nxt = {}
            for q, c in level.items():
                for r in moves(q): nxt[r] = nxt.get(r, 0) + c
            level = nxt
        if not differ: continue
        s["routes_differ"] += 1
        if any(m.denominator != 1 for m in means):
            s["average_has_fractional_value"] += 1; continue
        cur = {w} if des(w) == means[0] else set()
        for k in range(1, len(means)):
            cur = {r for q in cur for r in moves(q) if des(r) == means[k]}
        if cur: s["some_route_walks_average"] += 1
    out[n] = s
    print(n, s)
Path(__file__).resolve().parent.parent.joinpath("results_seat.json").write_text(json.dumps(out, indent=1))
