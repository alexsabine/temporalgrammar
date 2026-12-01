# Lesson two: every number on the board comes from here. Deterministic. Run: python3 maths.py -> maths.json
import numpy as np, json
OUT={}
# A. Evidence gathering to a line. Each glance adds a small push towards the truth (mu) plus chance (sigma). He acts when the running total reaches +a (right) or -a (wrong).
mu,sig,dt=.5,1.,.01
def run(a,n=4000,seed=1):
    r=np.random.default_rng(seed); x=np.zeros(n); t=np.zeros(n); live=np.ones(n,bool); k=0
    while live.any() and k<200000:
        x[live]+=mu*dt+sig*np.sqrt(dt)*r.normal(0,1,live.sum()); k+=1; hit=live&(np.abs(x)>=a); t[hit]=k*dt; live&=~hit
    return float((x>0).mean()),float(t.mean())
res={}
for nm,a in (('low',.8),('middle',2.0),('high',4.6)):
    acc,tm=run(a); res[nm]=dict(a=a,right=acc,time=tm,right_theory=float(1/(1+np.exp(-2*mu*a/sig**2))),time_theory=float(a/mu*np.tanh(mu*a/sig**2)))
OUT['A']=res; OUT['A']['high_over_low_time']=res['high']['time']/res['low']['time']
r=np.random.default_rng(12); n=1400; tr=np.cumsum(mu*dt+sig*np.sqrt(dt)*r.normal(0,1,(6,n)),1); OUT['A']['traces']=[[round(float(v),3) for v in row[::7]] for row in tr]; OUT['A']['trace_dt']=dt*7
# B. Heating and cooling (Newton): the iron moves towards the temperature around it, losing the same share of the remaining difference each second.
t=np.linspace(0,30,121); Tfire=1650.; T0=300.; tau=9.; heat=Tfire-(Tfire-T0)*np.exp(-t/tau); cool=300+(1500-300)*np.exp(-t/tau)
OUT['B']=dict(t=[round(float(v),2) for v in t],heat=[round(float(v),1) for v in heat],cool=[round(float(v),1) for v in cool],colours={'dull red':900,'orange':1200,'straw yellow':1500},t_at={k:float(-tau*np.log((Tfire-v)/(Tfire-T0))) for k,v in (('dull red',900),('orange',1200),('straw yellow',1500))},share_lost_each_second=float(1-np.exp(-1/tau)))
# C. Wien: the peak of the glow rises in step with temperature. 900 : 1200 : 1500 K = 3 : 4 : 5.
OUT['C']=dict(ratio=[3,4,5],peak_micrometres={str(T):round(2897.8/T,2) for T in (900,1200,1500)})
json.dump(OUT,open('maths.json','w')); print({k:{q:round(v,3) for q,v in d.items()} for k,d in res.items()}); print(OUT['A']['high_over_low_time'],OUT['B']['t_at'],OUT['B']['share_lost_each_second'],OUT['C'])
