import itertools, bisect, math
from fractions import Fraction
from collections import defaultdict
def des(p): return sum(p[i] > p[i+1] for i in range(len(p)-1))
def inv(p): return sum(p[i] > p[j] for i in range(len(p)) for j in range(i+1, len(p)))
def moves(p):
    for i in range(len(p)-1):
        if p[i] > p[i+1]:
            q = list(p); q[i], q[i+1] = q[i+1], q[i]; yield tuple(q)
def lis(p):
    t=[]
    for v in p:
        i=bisect.bisect_left(t,v)
        if i==len(t): t.append(v)
        else: t[i]=v
    return len(t)
def avoids321(p):
    # longest decreasing subsequence < 3
    return lis(tuple(-v for v in p)) < 3

print("== B. peak bound and C. 321-avoiding formula")
for n in range(2, 10):
    perms = sorted(itertools.permutations(range(1, n+1)), key=inv)
    U = {}; P = {}
    ok_peak = True; ok321 = True; n321 = 0
    forced = peakforced = both = 0
    for p in perms:
        d = des(p); ms = list(moves(p))
        if not ms: U[p]=0; P[p]=0; continue
        U[p] = min(max(0, des(q)-d) + U[q] for q in ms)
        P[p] = max(d, min(P[q] for q in ms))
        if not (d <= P[p] <= d+1): ok_peak = False
        if U[p] > 0: forced += 1
        if P[p] > d: peakforced += 1
        if U[p] > 0 and P[p] == d: both += 1
        if avoids321(p):
            n321 += 1
            if U[p] != n - lis(p) - d: ok321 = False
    print(f"n={n} unsorted={len(perms)-1} forced={forced} forced_peak={peakforced} forced_no_peak={both} "
          f"peak_bound_holds={ok_peak} 321-avoiding(unsorted)={n321} formula_holds={ok321}")
    if n == 9: break

print("== G. two opposed blocks and F. balanced mixing (binary words, 10 -> 01)")
def bmoves(w):
    for i in range(len(w)-1):
        if w[i]==1 and w[i+1]==0:
            yield w[:i]+(0,1)+w[i+2:]
def bd(w): return sum(w[i]==1 and w[i+1]==0 for i in range(len(w)-1))
from functools import lru_cache
@lru_cache(None)
def bU(w):
    ms=list(bmoves(w)); d=bd(w)
    return 0 if not ms else min(max(0,bd(q)-d)+bU(q) for q in ms)
@lru_cache(None)
def bP(w):
    ms=list(bmoves(w)); d=bd(w)
    return d if not ms else max(d,min(bP(q) for q in ms))
ok=True
for m in range(1,7):
    for n in range(1,7):
        w=(1,)*m+(0,)*n
        if bU(w)!=min(m,n)-1: ok=False
        if bP(w)!=(2 if min(m,n)>=2 else 1): ok=False
print("blocks m,n<=6: U_min=min(m,n)-1 and peak 2 (1 if a block is single):", ok)
for n in range(1,8):
    tot=Fraction(0); cnt=0
    for ones in itertools.combinations(range(2*n), n):
        w=tuple(1 if i in ones else 0 for i in range(2*n)); tot+=bU(w); cnt+=1
    formula=Fraction(n+1,2)-Fraction(4**n,2*math.comb(2*n,n))
    print(f"n={n} E[U_min]={tot/cnt} formula={formula} equal={tot/cnt==formula}")
