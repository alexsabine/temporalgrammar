# Turing's reaction and diffusion, in the Gray-Scott form (our own simulation, for the picture). Two chemicals spread and react;
# from the same two rules and a little noise, every run settles into its own pattern.
import numpy as np, sys, os
S=os.path.dirname(os.path.abspath(__file__)); N=200
def lap(Z): return np.roll(Z,1,0)+np.roll(Z,-1,0)+np.roll(Z,1,1)+np.roll(Z,-1,1)-4*Z
def run(F,K,seed,steps,snaps):
    r=np.random.default_rng(seed); U=np.ones((N,N),np.float32); V=np.zeros((N,N),np.float32)
    for _ in range(14): x,y=r.integers(20,N-20,2); s_=r.integers(3,7); U[y-s_:y+s_,x-s_:x+s_]=.5; V[y-s_:y+s_,x-s_:x+s_]=.25
    V+=r.uniform(0,.02,(N,N)).astype(np.float32); out=[]
    for i in range(steps):
        uvv=U*V*V; U+=.16*lap(U)-uvv+F*(1-U); V+=.08*lap(V)+uvv-(F+K)*V
        if i in snaps: out.append(V.copy())
    return out
grow_snaps=set(int(x) for x in np.unique(np.round(np.geomspace(20,9000,150))))
G=run(.0367,.0649,1,9001,grow_snaps); np.save(S+'/gs/grow.npy',np.stack(G).astype(np.float16))
P=[(.0367,.0649),(.030,.062),(.025,.060),(.039,.065),(.022,.051),(.046,.063),(.029,.057),(.035,.065),(.018,.051),(.042,.059),(.034,.0618),(.026,.055)]
ims=[run(F,K,10+i,7000,{6999})[0] for i,(F,K) in enumerate(P)]; np.save(S+'/gs/many.npy',np.stack(ims).astype(np.float16)); print('ok',len(G))
