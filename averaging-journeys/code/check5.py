"""Checks for the later additions: exact peak criterion, full-state snapshots, almost every mean is
unwalkable, the element ruler, and the upper snapshot bound. Standard library only."""
import itertools
from fractions import Fraction
from collections import Counter
from functools import lru_cache
def des(p): return sum(p[i] > p[i+1] for i in range(len(p)-1))
def inv(p): return sum(p[i] > p[j] for i in range(len(p)) for j in range(i+1, len(p)))
def moves(p):
    for i in range(len(p)-1):
        if p[i] > p[i+1]:
            q = list(p); q[i], q[i+1] = q[i+1], q[i]; yield tuple(q)
def routes(p):
    ms = list(moves(p))
    if not ms: yield (p,); return
    for q in ms:
        for r in routes(q): yield (p,)+r
def surplus(t): return sum(abs(b-a) for a, b in zip(t, t[1:]))-abs(t[-1]-t[0])
def S(r): return surplus([des(q) for q in r])
P = lambda s: tuple(int(c) for c in s)

print("== 1. a higher peak is forced iff every first move raises the count")
for n in range(2, 10):
    peak = {}; forced = 0
    for p in sorted(itertools.permutations(range(1, n+1)), key=inv):
        ms = list(moves(p)); d = des(p)
        peak[p] = max(d, min((peak[q] for q in ms), default=0))
        crit = bool(ms) and all(des(q) > d for q in ms)
        assert crit == (peak[p] > d), p
        forced += crit
    bound = Fraction(5, 6)**(n//3)
    print(f"n={n} forced higher peak={forced} share={forced/ (len(peak)-1):.4f} bound (5/6)^floor(n/3)={float(bound):.4f}")

print("== 2. identical full-state snapshots, different mean Surplus (start 251643)")
R = list(routes(P("251643"))); print("routes", len(R), "total Surplus", sum(map(S, R)))
left = [P(s) for s in "251364 215634 125643 215463 251436".split()]
ra = [P(s) for s in "215364 125634 125463 215436 251346".split()]
rb = [P(s) for s in "251346 215364 125634 125463 215436".split()]
pre = {q: next(r[:3] for r in R if r[2] == q) for q in left}
suf = {q: next(routes(q)) for q in set(ra)}
A = [pre[q]+suf[x] for q, x in zip(left, ra)]; B = [pre[q]+suf[x] for q, x in zip(left, rb)]
assert all(r in R for r in A+B)
snap = lambda pop: [Counter(r[k] for r in pop) for k in range(len(pop[0]))]
assert snap(A) == snap(B)
print("A", [S(r) for r in A], "B", [S(r) for r in B], "same snapshots True")
for sign in (-1, 1):
    w = Counter(R)
    for r in A: w[r] -= sign
    for r in B: w[r] += sign
    assert min(w.values()) >= 0
    pop = list(w.elements()); assert snap(pop) == snap(R)
    print("reweighted population, same snapshots as uniform, mean Surplus", Fraction(sum(map(S, pop)), len(pop)))

print("== 3. two value-triples with two inversions each force a fractional mean at two moves from the end")
for n in range(6, 9):
    m = n//3; tot = hit = 0
    for w in itertools.permutations(range(1, n+1)):
        pos = {v: i for i, v in enumerate(w)}; tot += 1
        good = 0
        for j in range(m):
            a, b, c = 3*j+1, 3*j+2, 3*j+3
            good += ((pos[a] > pos[b])+(pos[a] > pos[c])+(pos[b] > pos[c])) >= 2
        if good >= 2:
            hit += 1
            level = {w}
            for _ in range(inv(w)-2): level = {q for p in level for q in moves(p)}
            assert {des(q) for q in level} == {1, 2}, w
    lb = 1-Fraction(m+1, 2**m)
    print(f"n={n} share with the condition={hit}/{tot}={hit/tot:.4f} (formula {float(lb):.4f}); all have states of count 1 and 2 at step L-2")

print("== 4. the element ruler (start 125364)")
def own(p, v):
    i = p.index(v); return int(i > 0 and p[i-1] > v)+int(i+1 < len(p) and v > p[i+1])
for r in routes(P("125364")):
    print("".join(map(str, r[0])), "->", " ".join("".join(map(str, q)) for q in r[1:]), "| global", [inv(q) for q in r],
          "local", [des(q) for q in r], "element 4", [own(q, 4) for q in r], "its Surplus", surplus([own(q, 4) for q in r]))

print("== 5. upper snapshot bound for 361542")
R = list(routes(P("361542"))); L = len(R[0]); N = len(R)
cols = [sorted(des(r[k]) for r in R) for k in range(L)]
lo = sum(Fraction(sum(abs(x-y) for x, y in zip(cols[k], cols[k+1])), N) for k in range(L-1))-3
hi = sum(Fraction(sum(abs(x-y) for x, y in zip(cols[k], reversed(cols[k+1]))), N) for k in range(L-1))-3
print("least", lo, "true mean", Fraction(sum(map(S, R)), N), "greatest", hi)
print("== 6. averaging can add Surplus when directions differ:", surplus([1, 2, 1]), "from", surplus([0, 2, 2]), surplus([2, 2, 0]))
