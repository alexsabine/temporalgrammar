import itertools, sys
from fractions import Fraction
from collections import defaultdict, Counter
from functools import lru_cache
def des(p): return sum(p[i] > p[i+1] for i in range(len(p)-1))
def moves(p):
    for i in range(len(p)-1):
        if p[i] > p[i+1]:
            q = list(p); q[i], q[i+1] = q[i+1], q[i]; yield tuple(q)
NMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 7
print("== D. snapshot census (integers only)")
for n in range(4, NMAX+1):
    @lru_cache(None)
    def N(p):
        ms = list(moves(p)); return 1 if not ms else sum(N(q) for q in ms)
    @lru_cache(None)
    def U(p):
        ms = list(moves(p)); d = des(p)
        return 0 if not ms else min(max(0, des(q)-d) + U(q) for q in ms)
    c = Counter()
    for w in itertools.permutations(range(1, n+1)):
        if des(w) == 0: continue
        c['unsorted'] += 1
        tot = N(w); level = {w: 1}
        nums = []; tails = []; differ = False
        while level:
            dist = defaultdict(int)
            for q, k in level.items(): dist[des(q)] += k*N(q)
            if len(dist) > 1: differ = True
            nums.append(sum(d*m for d, m in dist.items()))
            tails.append([sum(m for d, m in dist.items() if d >= j) for j in range(1, n)])
            nxt = defaultdict(int)
            for q, k in level.items():
                for r in moves(q): nxt[r] += k
            level = nxt
        smean = 2*sum(max(0, nums[k+1]-nums[k]) for k in range(len(nums)-1))          # times tot
        ssnap = 2*sum(max(0, tails[k+1][j]-tails[k][j]) for k in range(len(tails)-1) for j in range(n-1))  # times tot
        smin = 2*U(w)*tot
        assert smean <= ssnap
        if differ: c['differ'] += 1
        if any(x % tot for x in nums): c['fractional'] += 1
        if U(w) > 0:
            c['forced'] += 1
            if smean < smin: c['mean<min'] += 1
            if ssnap < smin: c['snap<min'] += 1
            if smean == 0: c['forced&mean0'] += 1
    print(n, dict(c), flush=True)

print("== E. 361542")
w = (3,6,1,5,4,2)
def routes(p):
    ms = list(moves(p))
    if not ms: yield (p,)
    for q in ms:
        for r in routes(q): yield (p,)+r
R = list(routes(w)); L = len(R[0])
S = Counter(2*sum(max(0, des(r[k+1])-des(r[k])) for k in range(L-1)) for r in R)
print("routes", len(R), "S distribution", dict(sorted(S.items())), "E[S] =", Fraction(sum(s*c for s, c in S.items()), len(R)))
cols = [sorted(des(r[k]) for r in R) for k in range(L)]
Q = Counter(2*sum(max(0, cols[k+1][i]-cols[k][i]) for k in range(L-1)) for i in range(len(R)))
print("quantile reconstruction", dict(sorted(Q.items())), "E =", Fraction(sum(s*c for s, c in Q.items()), len(R)))
print("first step rises/falls:", Counter(des(r[1])-des(r[0]) for r in R))
print("== path-flow dimension R-E+V-2")
for start in [(4,3,2,1), (5,4,3,2,1), w]:
    seen = {start}; stack = [start]; E = 0
    while stack:
        p = stack.pop()
        for q in moves(p):
            E += 1
            if q not in seen: seen.add(q); stack.append(q)
    Rn = sum(1 for _ in routes(start)) if len(start) < 6 or start == w else None
    print(start, "R", Rn, "V", len(seen), "E", E, "dim", Rn - E + len(seen) - 2)
