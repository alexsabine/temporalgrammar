# "The Door": a score for two voices. G major, four beats to the bar at 88 a minute.
#   The getter   a harp figure that returns to the same four notes every bar: it knows what it wants.
#   The finder   a glass tone that wanders. The size of its steps follows the information one more visit is expected to give about an unknown
#                door (maths.py): 0.19, 0.14, 0.10 ... shrinking roughly as one over twice the number of visits. As there is less left to learn,
#                the wandering narrows until the two voices are playing the same notes.
#   It opens by remembering the forge (D, G, B: 3 : 4 : 5) and ends on an unresolved chord: he has gone in, and we do not yet know what he finds.
import numpy as np, wave, subprocess, json, os
S=os.path.dirname(os.path.abspath(__file__)); SR=44100; TM=json.load(open(S+'/timing.json')); BPM=TM['bpm']; BT=60/BPM; BAR=4*BT; rng=np.random.default_rng(1789)
TOTAL=TM['total']; SEC={x[0]:x for x in TM['secs']}; CUES=TM['cues']; total=int((TOTAL+6)*SR); L=np.zeros(total); R=np.zeros(total)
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

bar=lambda t: int(round(t/BAR)); P=lambda k: bar(SEC[k][1]); NB=bar(TOTAL); MJ=json.load(open(S+'/maths.json'))
INFO=[r['epis'][2] for r in MJ['good']['rows']]                     # what one more visit is expected to teach, visit by visit
SCALE=[mid(x) for x in ['D4','E4','G4','A4','B4','D5','E5','G5','A5','B5','D6']]; OST=['G4','B4','D5','B4']
CHG={'G':['G2','D3','B3','D4'],'Em':['E2','B2','G3','B3'],'C':['C3','G3','E4','G4'],'D':['D3','A3','F#3','A3']}; PROG=['G','G','Em','Em','C','C','D','D']
def pad_bar(b,ch,vol,dark=1.9): pad([mid(x) for x in CHG[ch]],b*BAR,2*BAR+1.2,dark,vol)
def getter(b,vol,oct=0):
    for q,nm in enumerate(OST): harp(mid(nm)+12*oct,b*BAR+q*BT,vol*(1.15 if q==0 else 1),(-.4,.4)[q%2])
pos=5
def finder(b,vol,spread):                                           # spread 1 = free wandering, 0 = playing the getter's notes
    global pos
    for q in range(4):
        if rng.random()<.25+.5*spread or q==0:
            step=int(round(rng.normal(0,1+4.5*spread))); pos=int(np.clip(pos+step,1,len(SCALE)-2)); target=mid(OST[q])+12
            m=SCALE[pos]+12 if rng.random()<spread else target
            if spread<.08: m=target
            glass(m,b*BAR+q*BT+(.5*BT if rng.random()<.5*spread else 0),.9*BT,vol,(.45,-.45)[q%2]); glass(m+12,b*BAR+q*BT,.5*BT,vol*.25,(.45,-.45)[q%2])
# the forge remembered
for k,nm in enumerate(['D4','G4','B4']): harp(mid(nm),1.2+k*BT,.2,(-.3,0,.3)[k],dur=3.2)
for b in range(0,NB-1,2): pad_bar(b,PROG[(b//2*2)%8],.10 if b<P('d4') else .12)
# two reasons
for b in range(P('d1'),P('d2')): 
    if b%2==0: getter(b,.10)
# I want: the getter alone, climbing its ladder a step each bar and never arriving
for k,b in enumerate(range(P('d2'),P('d3'))):
    for q in range(4): harp(SCALE[min(len(SCALE)-1,1+(k+q)%9)]+ (12 if (k+q)>=9 else 0),b*BAR+q*BT,.13,(-.4,.4)[q%2])
# the ladder now: the finder alone, hesitant; where the question is put (does it reach?) it turns and runs back down
tf=CUES[[c[2] for c in CUES].index([c[2] for c in CUES if c[2].startswith('Wanting can add rungs')][0])][1]-1.2
for b in range(P('d3'),P('d4')):
    if abs(b*BAR-tf)<BAR: 
        for q in range(8): glass(SCALE[max(0,9-q)]+12,tf+q*.25*BT,.3*BT,.07,(.4,-.4)[q%2])
    elif b%2==0 or b*BAR>tf: finder(b,.06,.9)
# the two values together: the finder's wandering narrows as the information left to gain shrinks
d4,d6,d7=P('d4'),P('d6'),P('d7')
for b in range(d4,d7):
    u=(b-d4)/max(1,(d6-d4)); k=min(len(INFO)-1,int(u*len(INFO))); spread=float(np.clip(INFO[k]/INFO[0],0,1)) if b<d6 else 0.
    getter(b,.10+.03*min(1,u)); finder(b,.055+.02*min(1,u),spread); pizz(mid(CHG[PROG[b%8]][0]),b*BAR,.16); pizz(mid(CHG[PROG[b%8]][0]),b*BAR+2*BT,.11)
# the door: an open sound, one steady light, and no ending
for b in range(d7,NB-1):
    if (b-d7)%2==0: pad([mid(x) for x in ['D3','A3','D4','G4']],b*BAR,2*BAR+1.5,1.6,.14)
    getter(b,.07*max(.2,1-(b-d7)/8)); glass(mid('B5'),b*BAR,BAR,.03,.3)
tE=(NB-2)*BAR; pad([mid(x) for x in ['D3','A3','E4','G4','A4']],tE,2*BAR+3,1.5,.13)
for k,nm in enumerate(['G4','A4','D5']): harp(mid(nm),tE+k*BT,.18,(-.3,0,.3)[k],dur=4)
L2=L+.26*reverb(L)+.09*reverb(R); R2=R+.26*reverb(R)+.09*reverb(L); pk=np.percentile(np.abs(np.concatenate([L2,R2])),99.9); st=np.tanh(np.stack([L2,R2],1)/pk*1.1)*.9
fo=int(4*SR); n_end=int((TOTAL+1)*SR); st=st[:n_end]; st[-fo:]*=np.linspace(1,0,fo)[:,None]
ww=wave.open(S+'/song.wav','wb'); ww.setnchannels(2); ww.setsampwidth(2); ww.setframerate(SR); ww.writeframes((st*32767).astype(np.int16).tobytes()); ww.close()
rms=[round(float(np.sqrt((st[int(b*BAR*SR):int((b+1)*BAR*SR)]**2).mean())),3) for b in range(0,NB,8)]
print('seconds',round(len(st)/SR,1),'bars',NB,'loudness every eight bars:',rms)
