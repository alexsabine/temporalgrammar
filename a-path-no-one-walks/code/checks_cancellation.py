"""Complete cancellation (Section 3.4).

A start is "forced" when every route from it steps back at least once on the
Mole's ruler (descents). For every start of 4 to 7 elements this script counts
the forced starts, and among them (a) those whose equal-weight averaged journey
has less Surplus than the smoothest route (Result R1) and (b) those whose
averaged journey never rises at all. Exact rational arithmetic throughout.
Writes ../results_cancellation.json. Runs in well under a minute.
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
for n in range(4, 8):
    @lru_cache(None)
    def N(p):                      # number of routes from p
        ms = list(moves(p)); return 1 if not ms else sum(N(q) for q in ms)
    @lru_cache(None)
    def least_rise(p):             # smallest total rise over routes from p
        ms = list(moves(p))
        return 0 if not ms else min(max(des(q) - des(p), 0) + least_rise(q) for q in ms)
    s = dict(forced_starts=0, mean_below_smoothest_route=0, mean_never_rises=0, never_rising_examples=[])
    for w in itertools.permutations(range(1, n + 1)):
        if des(w) == 0 or least_rise(w) == 0: continue
        s["forced_starts"] += 1
        level, total, means = {w: 1}, N(w), []
        while level:
            means.append(Fraction(sum(c * N(q) * des(q) for q, c in level.items()), total))
            nxt = {}
            for q, c in level.items():
                for r in moves(q): nxt[r] = nxt.get(r, 0) + c
            level = nxt
        mean_rise = sum(max(means[k + 1] - means[k], 0) for k in range(len(means) - 1))
        if 2 * mean_rise < 2 * least_rise(w): s["mean_below_smoothest_route"] += 1
        if mean_rise == 0:
            s["mean_never_rises"] += 1
            if n <= 6: s["never_rising_examples"].append("".join(map(str, w)))
    out[n] = s
    print(n, s)

w = (3, 6, 1, 5, 4, 2)
@lru_cache(None)
def N6(p):
    ms = list(moves(p)); return 1 if not ms else sum(N6(q) for q in ms)
@lru_cache(None)
def lr6(p):
    ms = list(moves(p)); return 0 if not ms else min(max(des(q) - des(p), 0) + lr6(q) for q in ms)
out["361542"] = dict(routes=N6(w), least_route_surplus=2 * lr6(w))
print("361542", out["361542"])
Path(__file__).resolve().parent.parent.joinpath("results_cancellation.json").write_text(json.dumps(out, indent=1))
