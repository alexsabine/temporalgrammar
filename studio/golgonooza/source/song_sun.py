# A sketch built on the three statements:
#   Coherence   C(t) = integral of L dtau          -> everything that has happened so far, counted. It drives density, brightness and loudness.
#   Rupture     delta(now)                          -> one empty bar: the Now, with nothing in it but the echo of what came before.
#   Regeneration R = integral of phi * exp(C/Omega) * Theta dtau -> the return is rebuilt only from bars already heard, each weighted by exp(C/Omega).
# D Dorian at 92 beats a minute, as in the Sun Song. The tones under the bells are the Sun's comb (spacing 135.1 microhertz, raised 19 octaves).
import numpy as np, wave, subprocess, json
SR=44100; BPM=92; BT=60/BPM; BAR=4*BT; rng=np.random.default_rng(1795)
TM=json.load(open('/home/user/care/film5/timing.json')); TOTAL=TM['total']; SEC={x[0]:x for x in TM['secs']}; total=int((TOTAL+6)*SR); L=np.zeros(total); R=np.zeros(total)
def put(sig,t,pan=0.,gain=1.):
    i=int(t*SR); j=min(total,i+len(sig)); a=(pan+1)*np.pi/4
    if j>i and i>=0: L[i:j]+=sig[:j-i]*np.cos(a)*gain; R[i:j]+=sig[:j-i]*np.sin(a)*gain
SUN_D=135.1e-6*2**19
m2f=lambda m:SUN_D*2**((m-38)/12)        # D2 is the Sun's comb (135.1 microhertz raised 19 octaves); every other note is tuned from it
NN={'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}
def mid(n): return NN[n[0]]+12*(int(n[-1])+1)
OMEGA=1/np.pi
def w(c): return np.exp(c/OMEGA)      # exp(C/Omega), with C counted from 0 to 1 across the build
wmax=w(1.)
def pad(notes,t0,dur,d0,d1,vol,pan0=-.5,pan1=.5):       # darkness d: harmonics fall off as h^-d. It opens as C grows.
    n=int(dur*SR); t=np.arange(n)/SR; d=np.linspace(d0,d1,n); e=np.ones(n); a=int(min(.9,dur*.3)*SR); r=int(min(1.4,dur*.4)*SR); e[:a]=np.sin(np.linspace(0,np.pi/2,a))**2; e[-r:]*=np.cos(np.linspace(0,np.pi/2,r))**2
    for k,m in enumerate(notes):
        s=np.zeros(n); fr=m2f(m)
        for v,dt in enumerate([-.006,-.003,0,.0032,.0061]):
            ph=2*np.pi*fr*(1+dt)*t+v*1.3+k
            for h in range(1,11):
                if fr*h>6500: break
                s+=np.sin(h*ph)*h**(-d)
        put(s/5*e*vol,t0,pan0+(pan1-pan0)*k/max(1,len(notes)-1))
def choir(notes,t0,dur,vol):
    n=int(dur*SR); t=np.arange(n)/SR; e=np.ones(n); a=int(1.1*SR); r=int(1.6*SR); e[:a]=np.sin(np.linspace(0,np.pi/2,a))**2; e[-r:]*=np.cos(np.linspace(0,np.pi/2,r))**2
    for k,m in enumerate(notes):
        fr=m2f(m); s=np.zeros(n)
        for v,dt in enumerate([-.007,-.004,-.0015,0,.002,.0045,.0072]):
            vib=.004*np.sin(2*np.pi*(4.6+.2*v)*t+v); ph=2*np.pi*fr*(1+dt)*t+v*2.1
            for h in range(1,24):
                f=fr*h
                if f>5200: break
                form=np.exp(-((f-720)/260)**2)+.55*np.exp(-((f-1150)/300)**2)+.22*np.exp(-((f-2700)/500)**2)+.12/h
                s+=form*np.sin(h*(ph+vib))
        put(s/7*e*vol*(1+.06*np.sin(2*np.pi*7.83*t)),t0,-.45+.9*k/max(1,len(notes)-1))   # 7.83 Hz: the Earth's own ringing, kept going by lightning
def bell(m,t0,vol,pan=0.,dec=3.2,fb=.5,taps=5):          # a struck tone with echoes a dotted quaver apart, crossing left and right
    n=int(2.2*SR); t=np.arange(n)/SR; fr=m2f(m); idx=2.4*np.exp(-t*7)+.35; s=np.sin(2*np.pi*fr*t+idx*np.sin(2*np.pi*fr*2.0*t))*np.exp(-t*dec); s[:60]*=np.linspace(0,1,60)
    for k in range(taps): put(s,t0+k*.75*BT,pan*(1 if k%2==0 else -1) if k else pan,vol*fb**k)
def sub(m,t0,dur,vol):
    n=int(dur*SR); t=np.arange(n)/SR; fr=m2f(m); s=np.tanh(1.6*(np.sin(2*np.pi*fr*t)+.25*np.sin(4*np.pi*fr*t))); e=np.ones(n); a=int(.03*SR); r=int(.25*SR); e[:a]=np.linspace(0,1,a); e[-r:]*=np.linspace(1,0,r)
    pump=1-.45*np.exp(-((t%(2*BT)))*7); put(s*e*pump*vol,t0)
def kick(t0,vol):
    n=int(.34*SR); t=np.arange(n)/SR; f=46+78*np.exp(-t*30); put(np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*11)*vol,t0)
def tick(t0,vol,pan):
    n=int(.05*SR); x=rng.normal(0,1,n); x=np.diff(x,prepend=0); put(x*np.exp(-np.arange(n)/SR*90)*vol,t0,pan)
def sun(t0,dur,vol,k0):                                    # the Sun's comb. Only overtones that belong to the mode are used (2, 3, 4, 6, 8, 9, 12: D, A, D, A, D, E, A).
    n=int(dur*SR); t=np.arange(n)/SR; F0=SUN_D; SMALL=9.0e-6*2**19     # the small separation, about 9 microhertz: each tone has a neighbour that far below, and the pair beat slowly (4.7 a second)
    e=np.sin(np.linspace(0,np.pi,n))**1.5; s_=sum((np.sin(2*np.pi*F0*k*t+k)+.45*np.sin(2*np.pi*(F0*k-SMALL)*t+2*k))/k for k in k0); put(s_*e*vol,t0,0)
def snare(t0,vol,pan=0.):
    n=int(.2*SR); t=np.arange(n)/SR; x=rng.normal(0,1,n); x=x-np.convolve(x,np.ones(8)/8,'same'); put((x*np.exp(-t*34)*.8+np.sin(2*np.pi*196*t)*np.exp(-t*42)*.6)*vol,t0,pan)
def hat(t0,vol,pan):
    n=int(.035*SR); x=np.diff(np.diff(rng.normal(0,1,n),prepend=0),prepend=0); put(x*np.exp(-np.arange(n)/SR*150)*vol,t0,pan)
def twostep(b,amt,full=True):                         # two-step, in double time: kick, snare, late kick, snare. Soft, and a little swung.
    for half in range(2):
        t0=b*BAR+half*2*BT; kick(t0,.44*amt); snare(t0+.5*BT,.17*amt,.08); kick(t0+1.25*BT,.33*amt); snare(t0+1.5*BT,.19*amt,-.08)
        if full:
            snare(t0+.875*BT,.045*amt,.3); snare(t0+1.875*BT,.04*amt,-.3)
            for q in range(8): sw=.035*BT if q%2 else 0; hat(t0+q*.25*BT+sw,(.030 if q%2 else .018)*amt*(1.5 if q in(2,6) else 1),.55 if q%2 else -.55)
def whistler(t0,vol,D=64.,fhi=5200.,flo=950.,pan0=-.5,pan1=.5):   # lightning, heard by radio: the high tones arrive first, so the note falls. f = (D / t)^2
    ta,tb=D/np.sqrt(fhi),D/np.sqrt(flo); n=int((tb-ta)*SR); tau=ta+np.arange(n)/SR; fq=(D/tau)**2; ph=2*np.pi*np.cumsum(fq)/SR
    e=np.sin(np.linspace(0,np.pi,n))**.7; x=(np.sin(ph)+.5*np.sin(ph*1.004+1)+.35*np.sin(ph*.996+2))*e*vol
    pan=np.linspace(pan0,pan1,n); a=(pan+1)*np.pi/4; i=int((t0+ta)*SR); j=min(total,i+n); L[i:j]+=(x*np.cos(a))[:j-i]; R[i:j]+=(x*np.sin(a))[:j-i]; tick(t0,.05,0)
def whale(t0,m0,m1,dur,vol,pan=0.,dip=1.5):                       # shaped like a humpback unit: one slow glide of a second or three, rich in overtones
    n=int(dur*SR); t=np.arange(n)/SR; u=t/dur; g=u*u*(3-2*u); mm=m0+(m1-m0)*g-dip*np.clip((u-.82)/.18,0,1)**2+.18*np.sin(2*np.pi*2.1*t)*np.clip(u*3,0,1)
    fr=440*2**((mm-69)/12); ph=2*np.pi*np.cumsum(fr)/SR; s=np.zeros(n)
    for h in range(1,13):
        f=fr*h; form=np.exp(-((f-520)/330)**2)+.5*np.exp(-((f-1350)/420)**2)+.1/h; s+=form*np.sin(h*ph)
    e=np.sin(np.pi*np.clip(u,0,1))**.8; e[:int(.25*SR)]*=np.linspace(0,1,int(.25*SR)); x=s*e*vol
    for k,(dly,gg) in enumerate([(0,1),(.31,.42),(.67,.24),(1.1,.13)]): put(x,t0+dly,pan*(1 if k%2==0 else -1),gg)
CH=[[mid('D3'),mid('A3'),mid('E4'),mid('F4')],[mid('F3'),mid('C4'),mid('E4'),mid('A4')],[mid('C3'),mid('G3'),mid('D4'),mid('E4')],[mid('G3'),mid('B3'),mid('D4'),mid('A4')]]
ROOT=[mid('D2'),mid('F2'),mid('C2'),mid('G1')]
HOOK=[(0,'A4'),(1.5,'D5'),(2.5,'E5'),(3,'C5')]
def bar_notes(c):                                          # phi: what a bar of the tune holds. It gathers notes as coherence grows.
    ns=list(HOOK) if c>.12 else [(0,'A4'),(2.5,'E5')] if c>.05 else []
    if c>.35: ns+=[(.75,'G4')]
    if c>.5: ns+=[(3.5,'F5')]
    if c>.65: ns+=[(2,'A5')]
    if c>.8: ns=[(b,n) for b,n in ns]+[(1,'D6'),(3.75,'G5')]
    return ns
def play_bar(b,ns,vol,oct=0):
    for bt,nm in ns: bell(mid(nm)+12*oct,b*BAR+bt*BT,vol,pan=.45 if int(bt*4)%2 else -.45)
def reverb(x,decay=1.9,length=3.8):
    n=int(length*SR); tt=np.arange(n)/SR; ir=rng.normal(0,1,n)*np.exp(-tt*decay); ir[:int(.015*SR)]=0; ir=np.convolve(ir,np.hanning(7)/np.hanning(7).sum(),'same'); ir/=np.sqrt((ir**2).sum())
    m=len(x)+n-1; Fn=1<<(m-1).bit_length(); return np.fft.irfft(np.fft.rfft(x,Fn)*np.fft.rfft(ir,Fn),Fn)[:len(x)]

# ───────── the piece, laid against the film ─────────
bar_of=lambda t: t/BAR
RUP=int(np.floor((SEC['d12'][1]-.3)/BAR)); NBARS=int(round(TOTAL/BAR))          # the empty bar falls in the silence after "Without contraries is no progression"
P=lambda k: SEC[k][1]/BAR
# coherence by bar: it only ever grows, in steps that follow the film
KN=[(RUP*f,c) for f,c in zip(np.linspace(0,1,10),[.20,.28,.36,.42,.50,.58,.66,.76,.84,1.0])]
def cof(b): xs=[k[0] for k in KN]; ys=[k[1] for k in KN]; return float(np.interp(b,xs,ys))
A_=[[mid('D3'),mid('A3'),mid('E4'),mid('F4')],[mid('F3'),mid('C4'),mid('E4'),mid('A4')],[mid('C3'),mid('G3'),mid('D4'),mid('E4')],[mid('G3'),mid('B3'),mid('D4'),mid('A4')]]; RA=[mid('D2'),mid('F2'),mid('C2'),mid('G1')]
B_=[[mid('A2'),mid('E3'),mid('G3'),mid('C4')],[mid('F3'),mid('C4'),mid('E4'),mid('A4')],[mid('G3'),mid('B3'),mid('D4'),mid('A4')],[mid('E3'),mid('B3'),mid('D4'),mid('G4')]]; RB=[mid('A1'),mid('F2'),mid('G1'),mid('E2')]
C_=[[mid('D3'),mid('A3'),mid('D4'),mid('F4')],[mid('E3'),mid('B3'),mid('D4'),mid('G4')],[mid('F3'),mid('C4'),mid('E4'),mid('A4')],[mid('G3'),mid('B3'),mid('D4'),mid('A4')]]; RC=[mid('D2'),mid('E2'),mid('F2'),mid('G2')]
def loop(b):
    if b>=(RUP*.82) and b<RUP: return C_,RC,int(b-int((RUP*.82)))
    if (RUP*.40)<=b<(RUP*.55): return B_,RB,int(b-int((RUP*.40)))
    return A_,RA,b
def hydrogen(t0,vol,oct=0):       # hydrogen's first ultraviolet series: its first line, second line and limit stand as 1 : 32/27 : 4/3. From D that is D, F, G.
    f0=m2f(mid('D5')+12*oct)
    for k,(r,dt) in enumerate([(1,0),(32/27,1.5),(4/3,3.0)]):
        n=int(3.0*SR); t=np.arange(n)/SR; fr=f0*r; idx=1.8*np.exp(-t*6)+.3; x=np.sin(2*np.pi*fr*t+idx*np.sin(2*np.pi*fr*2*t))*np.exp(-t*1.5); x[:60]*=np.linspace(0,1,60)
        for q in range(5): put(x,t0+dt*BT+q*.75*BT,(.4 if (q+k)%2 else -.4),vol*.55**q)
memory=[]
for b in range(RUP):                                           # ── coherence accumulates ──
    c=cof(b+1); g=w(c)/wmax; CHS,RTS,k=loop(b); ch=CHS[k%4]; t0=b*BAR
    first=any(abs(b-int(np.ceil(P(q))))<.5 for q in ('d2','d3','d4','d5','d6','d7','d8','d9','d10','d11'))    # the bar a new passage begins: a small rupture, a breath
    pad(ch,t0,BAR+1.2,2.65-1.25*c,2.65-1.25*cof(b+2),.17+.17*g)
    sun(t0,BAR,.012+.02*g,[2,3,4,6,8,9])
    ns=bar_notes(c) if b>=1 else []; memory.append((b,ns,c)); play_bar(b,ns,.17+.20*g)
    if b in (0,int(np.ceil((RUP*.25))),int(np.ceil((RUP*.55))),int(np.ceil((RUP*.82)))): hydrogen(t0,.20+.10*g)
    if c>.28 and not first: sub(RTS[k%4],t0,BAR-.05,.18+.22*g)
    if .28<c<=.6 and not first:
        for q in (0,2): kick(t0+q*BT,.18+.34*g)
    if c>.62 and not first: twostep(b,.26+.46*g,full=c>.9)
    if c>.24 and b>=2 and not first:
        step=.5 if c<.72 else .25; seq=[ch[1]+12,ch[2]+12,ch[3]+12,ch[2]+12]
        for q in range(int(4/step)): bell(seq[q%4]+(12 if c>.9 and q%8>=4 else 0),t0+q*step*BT,.045+.06*g,pan=(-.7,.7)[q%2],dec=6,fb=.35,taps=3)
n=int(2*BT*SR); x=np.diff(rng.normal(0,1,n),prepend=0)*np.linspace(0,1,n)**3*.10; put(x,(RUP-.5)*BAR,0)
# ── rupture: the Now ──
tR=RUP*BAR; bell(mid('A5'),tR+.02,.20,0,dec=1.4,fb=.62,taps=7); whistler(tR+.05,.07)
# ── regeneration: each bar is drawn from the bars already heard, weighted by exp(C/Omega) ──
src=[m for m in memory if m[1]]; wt=np.array([w(m[2]) for m in src]); wt/=wt.sum()
NAME=RUP+1; LASTLINE=int(TM['cues'][-1][0]/BAR); END=NBARS
for b in range(RUP+1,END):
    k=b-(RUP+1); ch=A_[k%4]; t0=b*BAR; pick=src[rng.choice(len(src),p=wt)][1]
    if b<NAME:                                                 # the quiet return: the river. No drums. What was heard comes back softly.
        u=k/max(1,NAME-RUP-1); pad(ch,t0,BAR+1.6,2.1-.4*u,2.1-.4*u,.20+.06*u); choir([ch[1]+12,ch[2]+12],t0,BAR+1.4,.07+.05*u); sun(t0,BAR,.022,[2,3,4,6,8,9]); play_bar(b,pick,.17+.05*u)
        if k>=2: sub(RA[k%4],t0,BAR-.05,.14+.08*u)
        if k==0: hydrogen(t0,.2)
    elif b<LASTLINE:                                           # the name: everything returns
        pad(ch,t0,BAR+1.6,1.5,1.5,.30); choir([ch[1]+12,ch[2]+12,ch[3]+12],t0,BAR+1.4,.21); sun(t0,BAR,.03,[2,3,4,6,8,9,12]); play_bar(b,pick,.38)
        sub(RA[k%4],t0,BAR-.05,.42); twostep(b,1.0,full=True); seq=[ch[1]+12,ch[2]+12,ch[3]+12,ch[2]+24]
        for q in range(16): bell(seq[q%4],t0+q*.25*BT,.085,pan=(-.7,.7)[q%2],dec=6,fb=.35,taps=3)
    else:                                                      # for whoever comes after: it thins, and is handed on
        u=(b-LASTLINE)/max(1,END-LASTLINE); f=max(.1,1-u*1.1); pad(ch,t0,BAR+1.8,1.6+1.2*u,1.6+1.2*u,.28*f); choir([ch[1]+12,ch[2]+12],t0,BAR+1.4,.14*f); play_bar(b,pick,.26*f+.04)
        if u<.4: sub(RA[k%4],t0,BAR-.05,.3*f); twostep(b,.5*f,full=False)
tE=LASTLINE*BAR+BAR*1.2
hydrogen((END-2)*BAR,.22); whistler((END-1)*BAR+.6,.035,pan0=.5,pan1=-.5)
pad([mid('D3'),mid('A3'),mid('D4'),mid('A4')],(END-1)*BAR,7.0,2.3,3.1,.2)

_N=json.load(open('/home/user/care/film5/script.json')); _idx={}; _k=0
for _c in _N: _idx[_c['id']]=_k; _k+=len(_c['text'])
cue=lambda sec,i: TM['cues'][_idx[sec]+i][0]
def _band(n,lo,hi):
    X=np.fft.rfft(rng.normal(0,1,n)); f=np.fft.rfftfreq(n,1/SR); X*=((f>lo)&(f<hi)); x=np.fft.irfft(X,n); return x/np.abs(x).max()
def bees(t0,dur,vol):                                      # many wings near 230 a second, moved to the nearest note of the mode (B below middle C, as tuned to the Sun)
    n=int(dur*SR); t=np.arange(n)/SR; f0=m2f(mid('B3')); x=np.zeros(n)
    for v in range(14):
        fr=f0*(1+rng.normal(0,.012)); slow=1+.5*np.sin(2*np.pi*(.15+.3*rng.random())*t+6*rng.random()); ph=2*np.pi*fr*t+rng.random()*6+2.5*np.sin(2*np.pi*(3+4*rng.random())*t)
        x+=(np.sin(ph)+.5*np.sin(2*ph)+.3*np.sin(3*ph)+.15*np.sin(4*ph))*slow
    e=np.sin(np.pi*np.clip(t/dur,0,1))**.5; put(x/14*e*vol,t0,-.2); put(np.roll(x,1777)/14*e*vol,t0,.2)
def starlings(t0,dur,vol):                                 # a rush of many wings, and a little chatter on notes of the mode
    n=int(dur*SR); t=np.arange(n)/SR; x=_band(n,700,5200)*(1+.5*np.sin(2*np.pi*.23*t))*(1+.3*_band(n,2,12)); e=np.sin(np.pi*np.clip(t/dur,0,1))**.6; put(x*e*vol,t0,-.3); put(np.roll(x,2903)*e*vol,t0,.3)
    for _ in range(int(dur*1.4)):
        tc=rng.random()*dur; m_=int(.06*SR); tt=np.arange(m_)/SR; fr=m2f(mid(['D7','E7','A6','G6'][rng.integers(4)])); put(np.sin(2*np.pi*fr*tt*(1+.15*tt/.06))*np.sin(np.pi*tt/.06)**2*vol*.5*np.sin(np.pi*tc/dur),t0+tc,rng.uniform(-.7,.7))
def anvil(t0,vol,f0=540.,dec=2.0):                         # a struck bar keeps its own tones: 1, 2.756, 5.404, 8.933
    n=int(3*SR); t=np.arange(n)/SR; x=sum(a*np.sin(2*np.pi*f0*r*t+p)*np.exp(-t*dec*(1+.45*q)) for q,(r,a,p) in enumerate([(1,1,0),(2.756,.62,1),(5.404,.36,2),(8.933,.16,3)])); x[:30]*=np.linspace(0,1,30); put(x*vol,t0,.1)
bees(cue('d5',2)-1.2,cue('d5',4)-cue('d5',2)+2.2,.030); bees(cue('d6',0)-1.2,cue('d6',2)-cue('d6',0)+2.0,.030); starlings(cue('d7',0)-1.2,cue('d7',3)-cue('d7',0)+2.0,.034)
anvil(np.ceil((cue('d7',3)+2.2)/BT)*BT,.11)
L2=L+.30*reverb(L)+.10*reverb(R); R2=R+.30*reverb(R)+.10*reverb(L)
pk=np.percentile(np.abs(np.concatenate([L2,R2])),99.9); st=np.tanh(np.stack([L2,R2],1)/pk*1.1)*.9
end=int((TOTAL+4)*SR); st=st[:end]; st[:int(.6*SR)]*=np.linspace(0,1,int(.6*SR))[:,None]; st[-int(4*SR):]*=np.linspace(1,0,int(4*SR))[:,None]**1.5
ww=wave.open('song.wav','wb'); ww.setnchannels(2); ww.setsampwidth(2); ww.setframerate(SR); ww.writeframes((st*32767).astype(np.int16).tobytes()); ww.close()
subprocess.run(['ffmpeg','-y','-loglevel','error','-i','song.wav','-af','loudnorm=I=-15:TP=-1.2','-b:a','224k','golgonooza-score.mp3'],check=True)
x=st.mean(1); rms=[round(float(np.sqrt((x[int(b*BAR*SR):int((b+1)*BAR*SR)]**2).mean())),2) for b in range(END)]
print('seconds',round(len(st)/SR,1),'bars',END,'rupture bar',RUP,'name bar',NAME,'last line bar',LASTLINE);  print('loudness by bar:',rms)
