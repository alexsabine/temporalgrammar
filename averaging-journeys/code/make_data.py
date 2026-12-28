"""Compute the numbers behind the figures and tables of the companion paper. Standard library only.
Writes ../data/companion_results.json. About two minutes (the n = 8 census is separate, see census.py)."""
import itertools, json, math
from fractions import Fraction
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path
def des(p): return sum(p[i] > p[i+1] for i in range(len(p)-1))
def moves(p):
    for i in range(len(p)-1):
        if p[i] > p[i+1]:
            q = list(p); q[i], q[i+1] = q[i+1], q[i]; yield tuple(q)
OUT = {}
# 1. reversed line: mean Mole trace and mean route Surplus
rev = {}
for n in range(3, 10):
    w0 = tuple(range(n, 0, -1)); levels = []; level = {w0: 1}
    while level:
        levels.append(level); nxt = defaultdict(int)
        for q, c in level.items():
            for r in moves(q): nxt[r] += c
        level = dict(nxt)
    N = {tuple(range(1, n+1)): 1}
    for lev in reversed(levels[:-1]):
        for q in lev: N[q] = sum(N[r] for r in moves(q))
    tot = N[w0]
    mean = [Fraction(sum(c*N[q]*des(q) for q, c in lev.items()), tot) for lev in levels]
    EU = Fraction(sum(c*N[r]*max(0, des(r)-des(q)) for lev in levels for q, c in lev.items() for r in moves(q)), tot)
    rev[n] = dict(routes=tot, mean=[float(x) for x in mean], mean_route_surplus=float(2*EU),
                  nonincreasing=all(mean[k+1] <= mean[k] for k in range(len(mean)-1)))
    print("reversed", n, tot, float(2*EU), rev[n]["nonincreasing"], flush=True)
OUT["reversed_line"] = rev
# 2. 361542
w = (3, 6, 1, 5, 4, 2)
def routes(p):
    ms = list(moves(p))
    if not ms: yield (p,)
    for q in ms:
        for r in routes(q): yield (p,)+r
R = list(routes(w)); L = len(R[0])
traces = [[des(q) for q in r] for r in R]
S = Counter(2*sum(max(0, t[k+1]-t[k]) for k in range(L-1)) for t in traces)
cols = [sorted(t[k] for t in traces) for k in range(L)]
Q = Counter(2*sum(max(0, cols[k+1][i]-cols[k][i]) for k in range(L-1)) for i in range(len(R)))
tc = Counter(tuple(t) for t in traces)
OUT["361542"] = dict(routes=len(R), mean=[sum(t[k] for t in traces)/len(R) for k in range(L)],
    surplus_distribution={str(k): v for k, v in sorted(S.items())},
    quantile_distribution={str(k): v for k, v in sorted(Q.items())},
    mean_surplus=str(Fraction(sum(s*c for s, c in S.items()), len(R))),
    snapshot_surplus=str(Fraction(sum(s*c for s, c in Q.items()), len(R))),
    distinct_traces=[[list(t), c] for t, c in tc.items()])
print("361542", OUT["361542"]["surplus_distribution"], OUT["361542"]["quantile_distribution"])
# 3. two opposed blocks, m = n
def bmoves(wd):
    for i in range(len(wd)-1):
        if wd[i] == 1 and wd[i+1] == 0: yield wd[:i]+(0, 1)+wd[i+2:]
def bd(wd): return sum(wd[i] == 1 and wd[i+1] == 0 for i in range(len(wd)-1))
@lru_cache(None)
def bdist(wd):
    ms = list(bmoves(wd)); d = bd(wd)
    if not ms: return ((0, 1),)
    c = Counter()
    for q in ms:
        up = max(0, bd(q)-d)
        for u, k in bdist(q): c[u+up] += k
    return tuple(sorted(c.items()))
@lru_cache(None)
def bpeak(wd):
    ms = list(bmoves(wd)); d = bd(wd)
    return d if not ms else max(d, min(bpeak(q) for q in ms))
blocks = {}
for n in range(1, 9):
    wd = (1,)*n+(0,)*n; dist = bdist(wd); tot = sum(k for _, k in dist)
    blocks[n] = dict(routes=str(tot), min_S=2*dist[0][0], max_S=2*dist[-1][0],
                     mean_S=float(Fraction(2*sum(u*k for u, k in dist), tot)), min_peak=bpeak(wd))
    print("blocks", n, blocks[n], flush=True)
OUT["two_blocks"] = blocks
# 4. balanced random mixing
mix = {}
for n in range(1, 8):
    tot = Fraction(0); cnt = 0
    for ones in itertools.combinations(range(2*n), n):
        wd = tuple(1 if i in ones else 0 for i in range(2*n)); tot += bdist(wd)[0][0]; cnt += 1
    f = Fraction(n+1, 2)-Fraction(4**n, 2*math.comb(2*n, n))
    mix[n] = dict(exact=str(tot/cnt), formula=str(f), equal=(tot/cnt == f))
OUT["mixing"] = mix
# 5. peak census
import bisect
def inv(p): return sum(p[i] > p[j] for i in range(len(p)) for j in range(i+1, len(p)))
def lis(p):
    t = []
    for v in p:
        i = bisect.bisect_left(t, v)
        if i == len(t): t.append(v)
        else: t[i] = v
    return len(t)
peak = {}
for n in range(2, 10):
    U = {}; P = {}; c = Counter(); ok = True; ok321 = True
    for p in sorted(itertools.permutations(range(1, n+1)), key=inv):
        d = des(p); ms = list(moves(p))
        if not ms: U[p] = 0; P[p] = 0; continue
        U[p] = min(max(0, des(q)-d)+U[q] for q in ms); P[p] = max(d, min(P[q] for q in ms))
        c["unsorted"] += 1; ok &= d <= P[p] <= d+1
        c["forced"] += U[p] > 0; c["forced_peak"] += P[p] > d; c["forced_not_peak"] += (U[p] > 0 and P[p] == d)
        if lis(tuple(-v for v in p)) < 3:
            c["avoid321"] += 1; ok321 &= U[p] == n-lis(p)-d
    peak[n] = dict(c, peak_bound=ok, formula_321=ok321); print("peak", n, peak[n], flush=True)
OUT["peak"] = peak
Path(__file__).resolve().parent.parent.joinpath("data", "companion_results.json").write_text(json.dumps(OUT, indent=1))
