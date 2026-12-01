# Our own simulation (illustration): 16 children, random swaps of wrong neighbours. Rulers: wrong pairs up to k apart (k=1 neighbours only, k=15 every pair).
import numpy as np, json
N=16
def within(a,k): return sum(1 for i in range(N) for j in range(i+1,min(N,i+k+1)) if a[i]>a[j])
def run(rng,glue=()):
    a=list(rng.permutation(N)); H=[a[:]]; sw=[]
    while True:
        c=[i for i in range(N-1) if a[i]>a[i+1] and i not in glue and i+1 not in glue]
        if not c: break
        i=c[rng.integers(len(c))]; a[i],a[i+1]=a[i+1],a[i]; H.append(a[:]); sw.append(int(i))
    return H,sw
def pick(seed0,glue=()):
    best=None
    for s in range(seed0,seed0+400):
        H,sw=run(np.random.default_rng(s),glue); B=[within(h,1) for h in H]; rises=sum(max(0,B[i]-B[i-1]) for i in range(1,len(B)))
        if glue==() and 50<=len(sw)<=58 and rises>=9 and B[1]<=B[0] and (best is None): best=(s,H,sw)
        if glue and 14<=len(sw)<=34 and best is None: best=(s,H,sw)
    return best
s,H,sw=pick(1); out={'N':N,'seed':s,'hist':[[int(x) for x in h] for h in H],'swaps':sw,'tr':{str(k):[within(h,k) for h in H] for k in range(1,N)}}
G=(4,9,12); s2,H2,sw2=pick(500,G); out['glue']={'at':G,'hist':[[int(x) for x in h] for h in H2],'swaps':sw2,'B':[within(h,1) for h in H2]}
rng=np.random.default_rng(7); R=3000; back=np.zeros(N); 
for _ in range(R):
    Hh,_s=run(rng)
    for k in range(1,N):
        tr=[within(h,k) for h in Hh]; back[k]+=sum(max(0,tr[i]-tr[i-1]) for i in range(1,len(tr)))
out['back_by_k']=[round(float(back[k]/R),3) for k in range(1,N)]; out['runs']=R
B=out['tr']['1']; A=out['tr']['15']; out['B_rises']=sum(max(0,B[i]-B[i-1]) for i in range(1,len(B))); out['A_rises']=sum(max(0,A[i]-A[i-1]) for i in range(1,len(A)))
json.dump(out,open('maths.json','w')); print(s,len(sw),'B rises',out['B_rises'],'A rises',out['A_rises'],'B',B[:20]); print('glue',s2,len(sw2)); print(out['back_by_k'])
