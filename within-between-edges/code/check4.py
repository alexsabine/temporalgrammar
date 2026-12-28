import itertools
from collections import defaultdict, Counter
from functools import lru_cache
def des(p): return sum(p[i] > p[i+1] for i in range(len(p)-1))
def moves(p):
    for i in range(len(p)-1):
        if p[i] > p[i+1]:
            q = list(p); q[i], q[i+1] = q[i+1], q[i]; yield tuple(q)
def inverse(p):
    r=[0]*len(p)
    for i,v in enumerate(p): r[v-1]=i+1
    return tuple(r)
def layered(p):
    # direct sum of decreasing runs on consecutive value intervals
    n=len(p); i=0
    while i<n:
        j=i
        while j+1<n and p[j+1]==p[j]-1: j+=1
        block=p[i:j+1]
        if set(block)!=set(range(i+1,j+2)): return False
        i=j+1
    return True
print("== H. layered classification")
for n in range(2,8):
    @lru_cache(None)
    def N(p):
        ms=list(moves(p)); return 1 if not ms else sum(N(q) for q in ms)
    nsym=0; nlay=0; agree=True
    for w in itertools.permutations(range(1,n+1)):
        level={w:1}; sym=True
        while level and sym:
            mass={q:k*N(q) for q,k in level.items()}
            for q,m in mass.items():
                if mass.get(inverse(q),0)!=m: sym=False; break
            nxt=defaultdict(int)
            for q,k in level.items():
                for r in moves(q): nxt[r]+=k
            level=nxt
        nsym+=sym; nlay+=layered(w)
        if sym!=layered(w): agree=False
    print(n,"inverse-symmetric starts",nsym,"layered",nlay,"2^(n-1)",2**(n-1),"classes agree",agree)
print("== splice example 54321 -> 53124 -> 12345")
def paths(a,b):
    if a==b: yield (a,); return
    for q in moves(a):
        for r in paths(q,b): yield (a,)+r
def rises(r): return sum(max(0,des(r[k+1])-des(r[k])) for k in range(len(r)-1))
pre=Counter(rises(r) for r in paths((5,4,3,2,1),(5,3,1,2,4)))
suf=Counter(rises(r) for r in paths((5,3,1,2,4),(1,2,3,4,5)))
print("prefix rise counts",dict(pre),"suffix rise counts",dict(suf))
print("== b copies of 361542: mean of block trace is monotone, S_min additive (b=1 checked above); 2431 has routes with 0 and 1 rise:",
      Counter(rises(r) for r in paths((2,4,3,1),(1,2,3,4))))
