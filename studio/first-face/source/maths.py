# Film two: every number shown on screen comes from this file. Deterministic (fixed seeds). Run: python3 maths.py  -> maths.json
import numpy as np, json
OUT={}
# ---------- A. The first face: primacy fades, presence persists ----------
# Faces are points in an 8-dimensional "face space". Three caregivers are fixed points; everyone else is a new point.
# The share of meetings that are with a caregiver falls with age. The norm (reference face) is the running mean of all faces met.
def diet(n_total=5000,seed=1):
    r=np.random.default_rng(seed); d=8; care=r.normal(0,1,(3,d)); who=[]; X=[]
    for n in range(n_total):
        pc=0.15+0.80*np.exp(-n/600)                  # share of meetings with caregivers: 95% at the start, 15% late on
        if n==0 or r.random()<pc: k=0 if n==0 else r.choice(3,p=[.7,.2,.1]); who.append(k); X.append(care[k]+r.normal(0,.15,d))
        else: who.append(-1); X.append(r.normal(0,1,d))
    return np.array(X),np.array(who),care
X,who,care=diet(); n=np.arange(1,len(X)+1); norm=np.cumsum(X,0)/n[:,None]
first_glimpse=1/n                                     # weight of the very first meeting in a running mean
first_person=np.cumsum(who==0)/n                      # weight of all meetings with that same person
dist_to_first=np.linalg.norm(norm-care[0],axis=1); dist_pop=np.linalg.norm(norm,axis=1)
K=.02; m=X[0].copy(); wfirst=1.; rec=[]; share0=[]; s0=1.        # a fixed-gain learner for comparison: only the recent past counts
for i in range(1,len(X)): m=m+K*(X[i]-m); s0=s0*(1-K)+(K if who[i]==0 else 0); share0.append(s0)
OUT['A']=dict(n=[10,100,1000,5000],first_glimpse=[float(first_glimpse[q-1]) for q in (10,100,1000,5000)],first_person=[float(first_person[q-1]) for q in (10,100,1000,5000)],
              fixed_gain_first_person_at_5000=float(share0[-1]),dist_norm_to_first_face=[float(dist_to_first[q-1]) for q in (10,100,1000,5000)],dist_norm_to_population_centre=[float(dist_pop[q-1]) for q in (10,100,1000,5000)],
              curve_n=[int(q) for q in np.unique(np.geomspace(1,5000,120).astype(int))])
OUT['A']['curve_glimpse']=[float(first_glimpse[q-1]) for q in OUT['A']['curve_n']]; OUT['A']['curve_person']=[float(first_person[q-1]) for q in OUT['A']['curve_n']]
# ---------- B. Narrowing: tuning to the faces you meet costs you the faces you do not ----------
# Two groups of faces differ along different directions. Readout has a fixed budget of sensitivity to share among directions.
# An untuned learner shares it equally. A tuned learner gives it to the directions that varied in its own experience.
def narrowing(seed=2,trials=4000):
    r=np.random.default_rng(seed); d=8; own=np.zeros(d); own[:4]=1; oth=np.zeros(d); oth[4:]=1; res={}
    for label,tune in (('3 months',0.),('6 months',.5),('9 months',1.)):
        seen=r.normal(0,1,(400,d))*np.sqrt(.92*own+.08*oth)            # experience: mostly own-group variation
        var=seen.var(0); g_t=var/var.sum()*d; g=(1-tune)*np.ones(d)+tune*g_t      # sensitivity per direction, total fixed at d
        acc={}
        for nm,grp in (('own',own),('other',oth)):
            a=r.normal(0,1,(trials,d))*np.sqrt(grp); b=r.normal(0,1,(trials,d))*np.sqrt(grp); probe=a+0      # is the probe face a (same) or b (different)?
            na=lambda: r.normal(0,1.2,(trials,d))
            ra=a*np.sqrt(g)+na(); rb=b*np.sqrt(g)+na(); rp=probe*np.sqrt(g)+na()
            acc[nm]=float((np.linalg.norm(rp-ra,axis=1)<np.linalg.norm(rp-rb,axis=1)).mean())
        res[label]=acc
    return res
OUT['B']=narrowing()
# ---------- C. Triplet loss: pull the same face together, push different faces apart (Schroff et al. 2015) ----------
def triplet(seed=3,steps=1500,margin=.6,lr=.08):
    r=np.random.default_rng(seed); ids=6; per=8; Z=r.normal(0,1,(ids*per,2)); lab=np.repeat(np.arange(ids),per); Z0=Z.copy(); L=[]
    for s in range(steps):
        G=np.zeros_like(Z); tot=0; cnt=0
        for _ in range(96):
            a=r.integers(len(Z)); p=r.choice(np.nonzero(lab==lab[a])[0]); ng=r.choice(np.nonzero(lab!=lab[a])[0])
            dp=Z[a]-Z[p]; dn=Z[a]-Z[ng]; l=dp@dp-dn@dn+margin; cnt+=1
            if l>0: tot+=l; G[a]+=2*(dp-dn); G[p]+=-2*dp; G[ng]+=2*dn
        Z-=lr*G/96; Z-=Z.mean(0); Z*=min(1.,2.2/np.abs(Z).max()); L.append(tot/cnt)
    def score(Z):       # share of points whose nearest neighbour is the same person
        D=np.linalg.norm(Z[:,None]-Z[None],axis=2)+np.eye(len(Z))*9; return float((lab[D.argmin(1)]==lab).mean())
    return Z0,Z,lab,L,score(Z0),score(Z)
Z0,Z1,lab,L,s0_,s1_=triplet(); OUT['C']=dict(before=Z0.tolist(),after=Z1.tolist(),label=lab.tolist(),loss=[float(x) for x in L[::15]],same_neighbour_before=s0_,same_neighbour_after=s1_)
# ---------- D. Prototype drift: the stored anchor goes stale as the learner changes (Yu et al. 2020) ----------
def drift(seed=4):
    r=np.random.default_rng(seed); cen=np.array([[-2.2,1.2],[-.6,-1.6],[1.4,1.5],[2.4,-.9]]); old=[cen[k]+r.normal(0,.38,(120,2)) for k in range(4)]; proto=np.array([o.mean(0) for o in old])
    def warp(P):        # what learning the new task does to the feature space: a smooth bend and shift
        x,y=P[:,0],P[:,1]; return np.stack([x*np.cos(.5)-y*np.sin(.5)+.9+.25*np.sin(y),x*np.sin(.5)+y*np.cos(.5)-.5+.2*np.cos(x)],1)
    new=np.concatenate([r.normal(c,.9,(150,2)) for c in ((-1.5,-.2),(1.2,.3),(0,1.8))]); new_after=warp(new); dvec=new_after-new
    old_after=[warp(o) for o in old]; true=np.array([o.mean(0) for o in old_after])
    w=np.exp(-((proto[:,None,:]-new[None])**2).sum(2)/(2*.6**2)); comp=proto+(w[:,:,None]*dvec[None]).sum(1)/w.sum(1,keepdims=True)
    def acc(P_): X_=np.concatenate(old_after); y=np.repeat(np.arange(4),120); return float((np.linalg.norm(X_[:,None]-P_[None],axis=2).argmin(1)==y).mean())
    return dict(stale=acc(proto),compensated=acc(comp),oracle=acc(true),proto=proto.tolist(),comp=comp.tolist(),true=true.tolist(),old=[o[:60].tolist() for o in old],old_after=[o[:60].tolist() for o in old_after],
                err_stale=float(np.linalg.norm(proto-true,axis=1).mean()),err_comp=float(np.linalg.norm(comp-true,axis=1).mean()))
OUT['D']=drift()
# ---------- E. The still face (Tronick et al. 1978) as a broken expectation ----------
# The infant keeps a running estimate p of "when I signal, the face answers". Surprise at each signal is -log of the probability given to what happened.
def still(K=.12):
    seq=[1]*30+[0]*20+[1]*30; seq=[(0 if (s==1 and i%10==7) else s) for i,s in enumerate(seq)]; p=.5; P_=[]; S_=[]
    for s in seq: S_.append(float(-np.log(p if s else 1-p))); p=min(.98,max(.02,p+K*(s-p))); P_.append(float(p))
    ph=lambda a,b: float(np.mean(S_[a:b])); return dict(seq=seq,p=P_,surprise=S_,play=ph(15,30),still_first5=ph(30,35),still_last5=ph(45,50),reunion_first5=ph(50,55),reunion_last5=ph(75,80))
OUT['E']=still()
# ---------- F. Meeting a new face: three ways to hold the reference (links to film one) ----------
def meet(seed=6,n=300):
    r=np.random.default_rng(seed); world=np.cumsum(r.normal(0,.12,n)); faces=world+r.normal(0,1,n); res={}
    for nm,K in (('held hard',.005),('balanced',.113),('let go',.9)):
        m=0.; M=[]
        for f in faces: m=m+K*(f-m); M.append(m)
        res[nm]=dict(K=K,error=float(np.mean((np.array(M)-world)**2)))
    r_=.12**2/1.0; res['best_K_theory']=float((-r_+np.sqrt(r_*r_+4*r_))/2); return res
OUT['F']=meet()
json.dump(OUT,open('maths.json','w'))
for k in 'ABEF': print(k,json.dumps({a:b for a,b in OUT[k].items() if not isinstance(b,list) or len(b)<8})[:900])
print('C',OUT['C']['same_neighbour_before'],OUT['C']['same_neighbour_after'],OUT['C']['loss'][0],OUT['C']['loss'][-1]); print('D',{k:OUT['D'][k] for k in ('stale','compensated','oracle','err_stale','err_comp')})
