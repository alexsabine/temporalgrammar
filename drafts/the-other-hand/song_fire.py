# "The Other Hand": a score made from the physics of a forge. D major, three beats to the bar at 80 a minute: strike, tap, tap.
#   Heat and pitch  Wien's law: the peak of the light from a hot body rises in step with its temperature. Three forge colours taken at 900 K (dull red),
#                   1200 K (orange) and 1500 K (straw yellow) stand as 3 : 4 : 5. With 900 K set to D, that is D, G, B: a major chord. This is the fire motif.
#   Loudness        Stefan-Boltzmann: power radiated goes as the fourth power of temperature. The glow tone swells as T^4 (then compressed, to be bearable).
#   Cooling         Newton's law: after each blow the glow tone falls back from 1500 K towards 900 K exponentially, quick at first and then slow.
#   The anvil       A struck free bar rings at 1 : 2.756 : 5.404 : 8.933 times its lowest tone (Euler-Bernoulli). Those four partials are the anvil.
#   The flame       A small fire puffs at about 1.5 / sqrt(diameter in metres) times a second: near 11 a second for a flame two centimetres across.
#   Crackle         Sparks come at random (a Poisson process) at a rate that rises with heat as exp(-E/kT) (Arrhenius). Their sizes follow a power law.
# The form follows the film: heat gathers, the blow falls on a bar line the voice has left empty, and the iron cools. Urizen's passage has no fire in it.
import numpy as np, wave, subprocess, json, os
S=os.path.dirname(os.path.abspath(__file__)); SR=44100; TM=json.load(open(S+'/timing.json')); BPM=TM['bpm']; BT=60/BPM; BAR=3*BT; rng=np.random.default_rng(1804)
TOTAL=TM['total']; SEC={x[0]:x for x in TM['secs']}; CUES=TM['cues']; STRIKES=TM['strikes']; total=int((TOTAL+6)*SR); L=np.zeros(total); R=np.zeros(total)
def put(sig,t,pan=0.,gain=1.):
    i=int(t*SR); j=min(total,i+len(sig)); a=(pan+1)*np.pi/4
    if j>i and i>=0: L[i:j]+=sig[:j-i]*np.cos(a)*gain; R[i:j]+=sig[:j-i]*np.sin(a)*gain
m2f=lambda m:440*2**((m-69)/12); NN={'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}
def mid(n): return NN[n[0]]+(1 if '#' in n else 0)+12*(int(n[-1])+1)
D4=m2f(mid('D4')); T2F=lambda T: D4*T/900.                    # Wien: pitch in step with temperature; 900 K is D
def env(n,a,r): e=np.ones(n); a=min(a,n//2); r=min(r,n//2); e[:a]=np.sin(np.linspace(0,np.pi/2,a))**2; e[-r:]*=np.cos(np.linspace(0,np.pi/2,r))**2; return e
def pad(notes,t0,dur,dark,vol,pan0=-.5,pan1=.5):
    n=int(dur*SR); t=np.arange(n)/SR; e=env(n,int(.9*SR),int(1.3*SR))
    for k,m in enumerate(notes):
        s=np.zeros(n); fr=m2f(m)
        for v,dt in enumerate([-.005,-.002,0,.0027,.0052]):
            ph=2*np.pi*fr*(1+dt)*t+v*1.3+k
            for h in range(1,9):
                if fr*h>5000: break
                s+=np.sin(h*ph)*h**(-dark)
        put(s/5*e*vol,t0,pan0+(pan1-pan0)*k/max(1,len(notes)-1))
def harp(m,t0,vol,pan=0.,dur=2.6,bright=.5):                    # a plucked string (Karplus-Strong): a burst of noise going round a loop that loses a little each time
    f=m2f(m); N=max(2,int(round(SR/f))); n=int(dur*SR); buf=rng.uniform(-1,1,N); buf=np.convolve(buf,np.ones(3)/3,'same')*(1-bright)+buf*bright; out=np.empty(n); k=0; g=.996 if f<300 else .9935
    while k<n:
        m_=min(N,n-k); out[k:k+m_]=buf[:m_]; buf=g*.5*(buf+np.roll(buf,1)); k+=m_
    out*=env(n,40,int(.3*SR)); put(out*vol,t0,pan)
def anvil(t0,vol,f0=540.,pan=0.,dec=3.0):                       # a free bar: 1, 2.756, 5.404, 8.933
    n=int(3.2*SR); t=np.arange(n)/SR; s=sum(a*np.sin(2*np.pi*f0*r*t+p)*np.exp(-t*dec*(1+.45*k)) for k,(r,a,p) in enumerate([(1,1,0),(2.756,.62,1),(5.404,.36,2),(8.933,.16,3)]))
    click=np.diff(rng.normal(0,1,n),prepend=0)*np.exp(-t*220)*.5; s=(s+click); s[:30]*=np.linspace(0,1,30); put(s*vol,t0,pan)
def thud(t0,vol):
    n=int(.5*SR); t=np.arange(n)/SR; f=52+60*np.exp(-t*26); put(np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*8)*vol,t0)
def tap(t0,vol,pan=.2): anvil(t0,vol,f0=810.,pan=pan,dec=9.)      # the hammer resting on the anvil between blows
def glow(t0,temps,vol,pan=0.):                                   # the iron singing its heat: pitch from Wien, loudness from T^4
    T=np.asarray(temps,float); n=len(T); f=T2F(T); ph=2*np.pi*np.cumsum(f)/SR; t=np.arange(n)/SR; amp=(T/1500.)**4; amp=amp**.45
    s=(np.sin(ph)+.42*np.sin(2*ph+.3)+.2*np.sin(3*ph+1)+.08*np.sin(4*ph))*(1+.05*np.sin(2*np.pi*11.0*t)); put(s*amp*env(n,int(.5*SR),int(.5*SR))*vol,t0,pan)
def heat_curve(dur,T0=900.,T1=1500.,tau=None):                   # Newton's law, warming towards the fire
    n=int(dur*SR); t=np.arange(n)/SR; tau=tau or dur/2.6; Tf=T0+(T1-T0)/(1-np.exp(-dur/tau)); return Tf-(Tf-T0)*np.exp(-t/tau)
def cool_curve(dur,T0=1500.,Ta=900.,tau=1.3): n=int(dur*SR); t=np.arange(n)/SR; return Ta+(T0-Ta)*np.exp(-t/tau)
def colour_noise(n,lo,hi):
    X=np.fft.rfft(rng.normal(0,1,n)); f=np.fft.rfftfreq(n,1/SR); X*=((f>lo)&(f<hi))/np.maximum(f,20)**.5; x=np.fft.irfft(X,n); return x/np.abs(x).max()
def fire(t0,dur,heat,vol):                                       # heat: a function of time in seconds giving 0..1
    n=int(dur*SR); t=np.arange(n)/SR; h=np.array([heat(t0+q) for q in t[::2205]]); h=np.interp(t,t[::2205],h); x=colour_noise(n,180,2600); slow=colour_noise(n,.2,3.)
    x*=(.55+.45*slow)*(1+.22*np.sin(2*np.pi*11.2*t+3*slow))*h; put(x*vol,t0,-.25); put(np.roll(x,2311)*vol,t0,.25)
    lam=1.0+26*np.exp(-2.2/np.maximum(h,.05)+2.2)                 # sparks a second: Arrhenius in the heat
    k=0.
    while k<dur:
        i=int(k*SR); k+=rng.exponential(1/lam[min(n-1,i)])
        if k>=dur: break
        size=min(1.,.12*rng.pareto(1.6)+.05); m=int((.004+.012*rng.random())*SR); c=np.diff(rng.normal(0,1,m),prepend=0)*np.exp(-np.arange(m)/m*5); put(c*size*vol*2.2*h[min(n-1,int(k*SR))],t0+k,rng.uniform(-.8,.8))
def bellows(t0,vol):                                             # one breath of the bellows, two bars long
    n=int(2*BAR*SR); t=np.arange(n)/SR; x=colour_noise(n,90,900)*np.sin(np.pi*t/(2*BAR))**2; put(x*vol,t0,0)
def pizz(m,t0,vol): harp(m,t0,vol,0.,dur=1.1,bright=.15)
def glass(m,t0,dur,vol,pan=0.):                                  # Urizen: a pure tone, exactly on the line
    n=int(dur*SR); t=np.arange(n)/SR; put(np.sin(2*np.pi*m2f(m)*t)*env(n,int(.02*SR),int(.12*SR))*vol,t0,pan)
def tick(t0,vol,pan=0.):
    n=int(.03*SR); x=np.diff(rng.normal(0,1,n),prepend=0)*np.exp(-np.arange(n)/SR*160); put(x*vol,t0,pan)
def reverb(x,decay=2.1,length=3.4):
    n=int(length*SR); tt=np.arange(n)/SR; ir=rng.normal(0,1,n)*np.exp(-tt*decay); ir[:int(.012*SR)]=0; ir=np.convolve(ir,np.hanning(7)/np.hanning(7).sum(),'same'); ir/=np.sqrt((ir**2).sum())
    m=len(x)+n-1; Fn=1<<(m-1).bit_length(); return np.fft.irfft(np.fft.rfft(x,Fn)*np.fft.rfft(ir,Fn),Fn)[:len(x)]
# ───────── the form ─────────
bar=lambda t: int(round(t/BAR)); P=lambda k: bar(SEC[k][1]); E=lambda k: bar(SEC[k][2]+.5)+1; NB=bar(TOTAL)
cue=lambda sec,i: CUES[[c[0] for c in TM['secs']].index(sec) and sum(len([1]) for _ in [])+0 or 0][0]
idx={}; k_=0
for sc in json.load(open(S+'/script.json')): idx[sc['id']]=k_; k_+=len(sc['text'])
cue=lambda sec,i: CUES[idx[sec]+i][0]
c4a,c4b=P('c4')-1,P('c5')-1                                       # Urizen's bars
def heat(t):                                                     # how hot the forge is, 0..1, across the film
    b=t/BAR
    if c4a-1<=b<c4b+1: return float(np.clip(min(c4a+1-b,b-c4b+1),.0,1)*.5) if (b<c4a+1 or b>c4b-1) else 0.0
    base=.35+.45*min(1,b/P('c3'));
    for s in STRIKES:
        if s-14<t<=s: base=max(base,.55+.45*(1-(s-t)/14))
    if b>P('c6'): base=.42
    return float(min(1,base)*min(1,t/6)*min(1,max(0,(TOTAL-t)/7)))
fire(0,TOTAL,heat,.085)
for b in range(0,NB-2,2):
    if not (c4a<=b<c4b): bellows(b*BAR,.05*heat(b*BAR+1)+.012)
CH={'D':['D3','A3','D4','F#4'],'G':['G2','D3','B3','G4'],'Bm':['B2','F#3','B3','D4'],'A':['A2','E3','C#4','E4'],'Em':['E3','B3','E4','G4'],'D/F#':['F#2','D3','A3','D4']}
LOS=['D','D','G','G','Bm','Bm','A','A']; WALK=['G','D/F#','Em','A','G','D/F#','A','D']
FIRE_MOTIF=['D4','G4','B4']                                       # 3 : 4 : 5
# the last lesson, remembered: its four notes in the old mode, then the third lifts from F to F sharp: he has hands
for k,(bt,nm) in enumerate([(0,'A4'),(1.5,'D5'),(2.5,'E5'),(3,'C5')]): harp(mid(nm),P('c1')*BAR+bt*BT*.75,.16,(-.4,.4)[k%2],bright=.35)
pad([mid(x) for x in ['D3','A3','F4']],(P('c1')-1)*BAR,4*BAR,2.0,.10); pad([mid(x) for x in ['D3','A3','F#4']],(P('c1')+4)*BAR,4*BAR,1.9,.12)
for k,nm in enumerate(FIRE_MOTIF): harp(mid(nm),cue('c1',2)+2.4+k*BT,.20,(-.3,0,.3)[k])
def forge_bar(b,amt,ch,strike=True):
    t0=b*BAR
    if strike: anvil(t0,.10*amt,pan=-.15); thud(t0,.22*amt)
    tap(t0+BT,.035*amt,.25); tap(t0+2*BT,.028*amt,.35)
    pizz(mid(CH[ch][0]),t0,.20*amt)
def harp_bar(b,ch,amt,up=True):
    notes=[mid(x)+12 for x in CH[ch][1:]]; seq=[notes[0],notes[1],notes[2],notes[1],notes[2]+ (0 if not up else 0),notes[1]]
    for q in range(6): harp(seq[q],b*BAR+q*.5*BT,(.10 if q%2 else .14)*amt,(-.45,.45)[q%2])
strike_bars=[bar(s) for s in STRIKES]
# Los at the forge (c2), and the gathering of heat (c3)
for b in range(P('c2'),c4a):
    k=b-P('c2'); ch=LOS[k%8]; t0=b*BAR; amt=.55+.45*min(1,k/20); near=min([sb-b for sb in strike_bars if sb>=b] or [99])
    if k%2==0: pad([mid(x) for x in CH[ch]],t0,2*BAR+1.2,1.9-.3*amt,.11*amt)
    if b in strike_bars: continue                                   # the blow has its own bar
    if b-1 in strike_bars or b-2 in strike_bars: harp_bar(b,ch,.5); continue                      # after the blow: only the cooling, and the harp answering
    forge_bar(b,amt*(.7 if near>6 else 1),ch,strike=(k%4==0 and near>3) or (b>P('c3')+2 and k%2==0 and near>3)); harp_bar(b,ch,amt*.8)
# the colour climbing: dull red, orange, straw yellow, and on to the blow
def heat_and_strike(ts,t_start,big=1.):
    dur=ts-t_start; glow(t_start,heat_curve(dur),.075*big); anvil(ts,.34*big,f0=540,dec=1.6); anvil(ts+.012,.16*big,f0=270,pan=.2,dec=1.2); thud(ts,.6*big)
    glow(ts+.05,cool_curve(2*BAR+1.5),.10*big)                      # Newton's cooling: quick, then slow
    for k,nm in enumerate(reversed(FIRE_MOTIF)): harp(mid(nm)+12,ts+BAR+k*BT,.16,(.3,0,-.3)[k])
heat_and_strike(STRIKES[0],cue('c3',5)-.4)
for k,nm in enumerate(FIRE_MOTIF): harp(mid(nm)+12,cue('c3',1)+(.9,2.9,4.6)[k],.17,(-.3,0,.3)[k],dur=3.2)     # the three colours named
heat_and_strike(STRIKES[1],STRIKES[1]-6*BAR,big=.9)
# Urizen: no fire. Everything on the line, the same each time.
for b in range(c4a,c4b):
    t0=b*BAR; k=b-c4a
    for q in range(3): tick(t0+q*BT,.05,(-.5,0,.5)[q]); glass(mid(['D5','A5','D6'][q]) if k%2==0 else mid(['E5','B5','E6'][q]),t0+q*BT,.42,.05,(-.5,0,.5)[q])
    if k%2==0: pad([mid('D3'),mid('A3')] if k%4==0 else [mid('E3'),mid('B3')],t0,2*BAR+.6,3.2,.10)
# Ingold: call and answer. The anvil asks, the harp replies, and the next bar begins from the reply.
for b in range(P('c5'),P('c6')-1):
    k=b-P('c5'); ch=LOS[k%8]; t0=b*BAR; amt=.6+.4*min(1,k/10)
    if b in strike_bars: continue
    if b-1 in strike_bars or b-2 in strike_bars: harp_bar(b,ch,.5); continue
    if k%2==0: pad([mid(x) for x in CH[ch]],t0,2*BAR+1.2,1.7,.11*amt); forge_bar(b,amt,ch,strike=True)
    else: harp_bar(b,ch,amt); pizz(mid(CH[ch][0]),t0,.16*amt); tap(t0+2*BT,.025*amt,.3)
# Los again, with the lantern: the hammer is down. A walking bass, one steady light, the tune opening out.
lan=np.full(int((E('c6')-P('c6')+2)*BAR*SR),1500.); glow((P('c6')-1)*BAR,lan,.035,.3)
for b in range(P('c6')-1,NB-3):
    k=b-(P('c6')-1); ch=WALK[k%8]; t0=b*BAR
    if k%2==0: pad([mid(x) for x in CH[ch]],t0,2*BAR+1.4,1.6,.12)
    for q in range(3): pizz(mid(CH[ch][0])+(0,7,12)[q] if q<2 else mid(CH[ch][1]),t0+q*BT,.17)
    harp_bar(b,ch,.85)
    if k%4==3:
        for q,nm in enumerate(FIRE_MOTIF): harp(mid(nm)+12,t0+q*BT,.15,(-.3,0,.3)[q])
tE=(NB-3)*BAR; pad([mid(x) for x in ['D3','A3','D4','F#4','A4']],tE,3*BAR+3,1.5,.14)
for k,nm in enumerate(['D4','G4','B4','D5']): harp(mid(nm),tE+k*BT,.2,(-.3,-.1,.1,.3)[k],dur=4)
tap(tE+2*BAR,.05); tap(tE+2*BAR+BT,.03)
L2=L+.26*reverb(L)+.09*reverb(R); R2=R+.26*reverb(R)+.09*reverb(L); pk=np.percentile(np.abs(np.concatenate([L2,R2])),99.9); st=np.tanh(np.stack([L2,R2],1)/pk*1.1)*.9
fo=int(4*SR); n_end=int((TOTAL+1)*SR); st=st[:n_end]; st[-fo:]*=np.linspace(1,0,fo)[:,None]
ww=wave.open(S+'/song.wav','wb'); ww.setnchannels(2); ww.setsampwidth(2); ww.setframerate(SR); ww.writeframes((st*32767).astype(np.int16).tobytes()); ww.close()
rms=[round(float(np.sqrt((st[int(b*BAR*SR):int((b+1)*BAR*SR)]**2).mean())),3) for b in range(0,NB,6)]
print('seconds',round(len(st)/SR,1),'bars',NB,'strike bars',strike_bars,'Urizen bars',c4a,c4b); print('loudness every six bars:',rms)
