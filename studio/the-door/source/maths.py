# Lesson three, "The Door": every number on screen comes from here. Deterministic (fixed seeds). Run: python3 maths.py -> maths.json
# Three doors. A: a sure reward of 0.40 each visit. B: a gamble he knows, paying 1 with probability 0.55. C: unknown; it pays 1 with a rate
# theta he does not know. His belief about theta is a Beta(a, b) distribution, starting flat at Beta(1, 1) and narrowing with each visit.
#   extrinsic value of a door = the reward he expects from one visit (A 0.40, B 0.55, C a/(a+b))
#   epistemic value of a door = the information he expects one visit to give him about that door's rate, in nats:
#       I = H(mean) - E[H(theta)],  with  E[H(theta)] = -[ m (psi(a+1) - psi(a+b+1)) + (1-m) (psi(b+1) - psi(a+b+1)) ],  m = a/(a+b)
#   A and B have nothing to teach (their rates are known), so their epistemic value is 0. He opens the door with the largest sum.
import numpy as np, json
from scipy.special import digamma as psi
from scipy import integrate, stats
A_PAY=.40; B_RATE=.55
h=lambda p: float(-(p*np.log(p)+(1-p)*np.log(1-p))) if 0<p<1 else 0.
def info(a,b):
    m=a/(a+b); return h(m)+(m*(psi(a+1)-psi(a+b+1))+(1-m)*(psi(b+1)-psi(a+b+1)))
def info_numeric(a,b):
    f=lambda t: stats.beta.pdf(t,a,b)*(-(t*np.log(t)+(1-t)*np.log(1-t))); m=a/(a+b); return h(m)-integrate.quad(f,1e-12,1-1e-12)[0]
OUT={'setup':dict(A=A_PAY,B=B_RATE,prior=[1,1])}
OUT['check_info']=[dict(a=a,b=b,closed=float(info(a,b)),numeric=float(info_numeric(a,b))) for a,b in ((1,1),(2,1),(3,5),(10,4),(30,30))]
def run(theta,mode,n=60,seed=0):
    r=np.random.default_rng(seed); a=b=1.; rows=[]; tot=0.
    for k in range(n):
        ex=[A_PAY,B_RATE,a/(a+b)]; ep=[0.,0.,float(info(a,b))]
        sc=[ex[i]*(mode!='wonder')+ep[i]*(mode!='want') for i in range(3)]; c=int(np.argmax(sc))
        if c==0: pay=A_PAY
        elif c==1: pay=float(r.random()<B_RATE)
        else: pay=float(r.random()<theta); a+=pay; b+=1-pay
        tot+=pay; rows.append(dict(visit=k+1,choice='ABC'[c],extr=[round(x,4) for x in ex],epis=[round(x,4) for x in ep],a=a,b=b))
    return rows,tot
# two single stories for the plates: a poor door behind C, and a good one
for nm,theta,seed in (('poor',.30,44),('good',.75,3)):
    rows,tot=run(theta,'both',n=40,seed=seed); OUT[nm]=dict(theta=theta,rows=rows,total=tot,left_at=next((q['visit'] for q in rows if q['choice']!='C'),None))
# three travellers on many sets of doors: theta drawn afresh each time, uniformly between 0 and 1
R=np.random.default_rng(2027); N=4000; thetas=R.random(N); res={}
for mode in ('want','wonder','both'):
    tots=[]; best=[]
    for i,th in enumerate(thetas):
        rows,tot=run(th,mode,n=60,seed=1000+i); last=rows[-1]['choice']; tots.append(tot); best.append(last==('C' if th>B_RATE else 'B'))
    res[mode]=dict(mean_total=float(np.mean(tots)),ends_on_best=float(np.mean(best)))
OUT['travellers']=res; OUT['travellers']['n_sets']=N; OUT['travellers']['visits']=60
OUT['closed_form']=dict(want_total=60*B_RATE,want_best=B_RATE,wonder_total=60*.5,wonder_best=1-B_RATE,first_info=float(np.log(2)-.5))
json.dump(OUT,open('maths.json','w'))
print('info check',[(q['a'],q['b'],round(q['closed'],5),round(q['numeric'],5)) for q in OUT['check_info']])
for nm in ('poor','good'): print(nm,OUT[nm]['total'],OUT[nm]['left_at'],''.join(q['choice'] for q in OUT[nm]['rows']),[ (round(q['extr'][2],2),round(q['epis'][2],3)) for q in OUT[nm]['rows'][:12]])
print(res,OUT['closed_form'])
