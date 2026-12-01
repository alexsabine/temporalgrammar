# Golgonooza, scored after "Murmuration" (the author's own song: post-rock in E minor / C major at 72 beats a minute, guitar-like open chords).
# The plan of that song is one long gathering and release, and it is laid here against the film:
#   DAWN        Good's sentence, the question            sparse harmonics over a low E, a single bird
#   AWAKENING   the cell that makes its own skin          clean arpeggios (Em C G Em | Am C Em C), pad and bass enter
#   (Urizen)    "Self-closd, all-repelling"               one string, alone, nothing answering
#   MORNING     how to read a map of makers               the arpeggio fills out; the tremolo guitar enters (Em C G D | Am C Em7 G | Em Cmaj7 G D)
#   ASCENT      count the makers: cell, hive, mycelium, the machine that learns     tremolo layers stack (Em C G Am | Em C G D | Am Bm C D)
#   FLOCK       sympoiesis, over the murmuration          the song's own home: birds, the full arpeggio, warm
#   RAIN        discovered only / created and discovered  pentatonic drops (E G A B D) over held chords
#   (pull back) the view from nowhere                     thins to the low E and single notes
#   WANDER      two Londons                               one clean line wanders the pentatonic over C and G; the straight way is the bass
#   BUILDING    Golgonooza                                the tremolo wall returns, "ever building"
#   RUPTURE     one empty bar, in the silence before the last passage: a low E, and the echo
#   RAINBOW     created and found                         the choir; then REGEN: the morning's bars come back, chosen by how full they were
#   DUSK        the low E, a last arpeggio
# Coherence c runs 0..1 across the film and sets how many notes a bar holds, how bright it is and how loud; later bars are drawn from remembered ones.
import numpy as np, wave, subprocess, json, os
S=os.path.dirname(os.path.abspath(__file__)); SR=44100; BPM=72; BT=60/BPM; BAR=4*BT; rng=np.random.default_rng(1820)
TM=json.load(open(S+'/timing.json')); TOTAL=TM['total']; SEC={x[0]:x for x in TM['secs']}; total=int((TOTAL+7)*SR); L=np.zeros(total); R=np.zeros(total)
_N=json.load(open(S+'/script.json')); _idx={}; _k=0
for _c in _N: _idx[_c['id']]=_k; _k+=len(_c['text'])
cue=lambda sec,i: TM['cues'][_idx[sec]+i][0]
def put(sig,t,pan=0.,gain=1.):
    i=int(t*SR); j=min(total,i+len(sig)); a=(pan+1)*np.pi/4
    if j>i and i>=0: L[i:j]+=sig[:j-i]*np.cos(a)*gain; R[i:j]+=sig[:j-i]*np.sin(a)*gain
m2f=lambda m:440*2**((m-69)/12)
def env(n,a,r): e=np.ones(n); a=max(1,min(a,n//2)); r=max(1,min(r,n//2)); e[:a]=np.sin(np.linspace(0,np.pi/2,a))**2; e[-r:]*=np.cos(np.linspace(0,np.pi/2,r))**2; return e
def string(m,dur,bright=.5):                                   # a plucked string: noise going round a loop that loses a little each time
    f=m2f(m); N=max(2,int(round(SR/f))); n=int(dur*SR); buf=rng.uniform(-1,1,N); buf=np.convolve(buf,np.ones(5)/5,'same')*(1-bright)+buf*bright; out=np.empty(n); k=0; g=.9972 if f<200 else .9958 if f<500 else .993
    while k<n:
        q=min(N,n-k); out[k:k+q]=buf[:q]; buf=g*.5*(buf+np.roll(buf,1)); k+=q
    return out*env(n,30,int(.25*SR))
def clean(m,t,vol,pan=0.,dur=3.0,bright=.45): put(string(m,dur,bright)*vol,t,pan)
def strum(ch,t,vol,down=True,spread=.022,bright=.4,dur=3.4):
    order=ch if down else ch[::-1]
    for i,m in enumerate(order): clean(m,t+i*spread*(1+.2*rng.normal()),vol*(1-.06*i)*(1+.08*rng.normal()),(-.35+.14*i) if down else (.35-.14*i),dur,bright)
def trem(ch,t,vol,dur,rate):                                   # the tremolo guitar: held strings whose loudness pulses, faster as more has gathered
    n=int(dur*SR); tt=np.arange(n)/SR; e=env(n,int(.5*SR),int(1.2*SR))
    for k,m in enumerate(ch):
        f=m2f(m); s=sum(np.sin(2*np.pi*f*h*tt*(1+.0015*(k-1))+h*k)*h**-1.5 for h in range(1,9) if f*h<5200); put(s*e*(.55+.45*np.sin(2*np.pi*rate*tt+k))*vol,t,(-.4,0,.4)[k%3])
def pad(notes,t,dur,vol):
    n=int(dur*SR); tt=np.arange(n)/SR; e=env(n,int(1.0*SR),int(1.6*SR))
    for k,m in enumerate(notes):
        f=m2f(m); s=sum(np.sin(2*np.pi*f*(1+d)*tt*h+v+h)*h**-2.0 for v,d in enumerate((-.004,0,.0037)) for h in range(1,7) if f*h<4000); put(s/3*e*vol,t,-.45+.9*k/max(1,len(notes)-1))
def bass(m,t,vol,dur):
    n=int(dur*SR); tt=np.arange(n)/SR; f=m2f(m); s=np.tanh(1.4*(np.sin(2*np.pi*f*tt)+.3*np.sin(4*np.pi*f*tt))); put(s*env(n,int(.02*SR),int(.3*SR))*vol,t)
def drone(t,dur,vol):                                          # the low E under everything
    n=int(dur*SR); tt=np.arange(n)/SR; f=m2f(28); s=np.sin(2*np.pi*f*tt)+.5*np.sin(2*np.pi*2*f*tt+1)+.25*np.sin(2*np.pi*3*f*tt+2); put(s*env(n,int(2*SR),int(2.5*SR))*vol*(1+.1*np.sin(2*np.pi*.13*tt)),t)
def bird(t,vol,pan):
    n=int(.11*SR); tt=np.arange(n)/SR; f0=m2f([88,91,93,95,98][rng.integers(5)]); f=f0*(1+.18*np.sin(np.pi*tt/.11)); put(np.sin(2*np.pi*np.cumsum(f)/SR)*np.sin(np.pi*tt/.11)**2*vol,t,pan)
def birds(t,vol,count):
    for _ in range(count):
        t0=t+rng.random()*1.5
        for q in range(rng.integers(2,5)): bird(t0+q*.13,vol*(.6+.4*rng.random()),rng.uniform(-.8,.8))
PENT=[64,67,69,71,74,76,79,81,83,86]
def drop(t,vol): m=PENT[rng.integers(len(PENT))]; clean(m,t,vol,rng.uniform(-.7,.7),1.3,.7)
def choir(notes,t,dur,vol):
    n=int(dur*SR); tt=np.arange(n)/SR; e=env(n,int(1.2*SR),int(1.8*SR))
    for k,m in enumerate(notes):
        fr=m2f(m); s=np.zeros(n)
        for v,dt in enumerate([-.006,-.003,0,.0025,.0055]):
            vib=.004*np.sin(2*np.pi*(4.7+.2*v)*tt+v); ph=2*np.pi*fr*(1+dt)*tt+v*2.1
            for h in range(1,20):
                f=fr*h
                if f>5000: break
                s+=(np.exp(-((f-700)/260)**2)+.5*np.exp(-((f-1150)/300)**2)+.2*np.exp(-((f-2700)/500)**2)+.1/h)*np.sin(h*(ph+vib))
        put(s/5*e*vol,t,-.45+.9*k/max(1,len(notes)-1))
def _band(n,lo,hi):
    X=np.fft.rfft(rng.normal(0,1,n)); f=np.fft.rfftfreq(n,1/SR); X*=((f>lo)&(f<hi)); x=np.fft.irfft(X,n); return x/np.abs(x).max()
def bees(t0,dur,vol):                                          # many wings near 230 a second, set on B, the fifth of the key
    n=int(dur*SR); t=np.arange(n)/SR; f0=m2f(59); x=np.zeros(n)
    for v in range(14):
        fr=f0*(1+rng.normal(0,.012)); slow=1+.5*np.sin(2*np.pi*(.15+.3*rng.random())*t+6*rng.random()); ph=2*np.pi*fr*t+rng.random()*6+2.5*np.sin(2*np.pi*(3+4*rng.random())*t); x+=(np.sin(ph)+.5*np.sin(2*ph)+.3*np.sin(3*ph)+.15*np.sin(4*ph))*slow
    e=np.sin(np.pi*np.clip(t/dur,0,1))**.5; put(x/14*e*vol,t0,-.2); put(np.roll(x,1777)/14*e*vol,t0,.2)
def wings(t0,dur,vol):
    n=int(dur*SR); t=np.arange(n)/SR; x=_band(n,700,5200)*(1+.5*np.sin(2*np.pi*.23*t))*(1+.3*_band(n,2,12)); e=np.sin(np.pi*np.clip(t/dur,0,1))**.6; put(x*e*vol,t0,-.3); put(np.roll(x,2903)*e*vol,t0,.3)
def anvil(t0,vol,f0=540.,dec=2.0):
    n=int(3*SR); t=np.arange(n)/SR; x=sum(a*np.sin(2*np.pi*f0*r*t+p)*np.exp(-t*dec*(1+.45*q)) for q,(r,a,p) in enumerate([(1,1,0),(2.756,.62,1),(5.404,.36,2),(8.933,.16,3)])); x[:30]*=np.linspace(0,1,30); put(x*vol,t0,.1)
def reverb(x,decay=1.7,length=4.2):
    n=int(length*SR); tt=np.arange(n)/SR; ir=rng.normal(0,1,n)*np.exp(-tt*decay); ir[:int(.015*SR)]=0; ir=np.convolve(ir,np.hanning(7)/np.hanning(7).sum(),'same'); ir/=np.sqrt((ir**2).sum())
    m=len(x)+n-1; Fn=1<<(m-1).bit_length(); return np.fft.irfft(np.fft.rfft(x,Fn)*np.fft.rfft(ir,Fn),Fn)[:len(x)]
# the song's own chords (guitar-like open voicings) and pads
Em=[28,40,52,55,59,64]; C=[24,36,48,52,55,60]; G=[31,43,55,59,62,67]; Am=[33,45,52,57,60,64]; D=[26,38,50,54,57,62]; Bm=[35,47,54,59,62,66]; Em7=[28,40,52,55,59,62]; Cmaj7=[24,36,48,52,55,59]
PAD={id(Em):[52,55,59,64],id(C):[48,52,55,60],id(G):[55,59,62,67],id(Am):[52,57,60,64],id(D):[50,54,57,62],id(Bm):[54,59,62,66],id(Em7):[52,55,59,62],id(Cmaj7):[48,52,55,59]}
AWAKE=[Em,C,G,Em,Am,C,Em,C]; MORN=[Em,C,G,D,Am,C,Em7,G,Em,Cmaj7,G,D]; ASC=[Em,C,G,Am,Em,C,G,D,Am,Bm,C,D]; WAND=[C,G,Am,Em,C,G,D,Em]; RAINCH=[Em,Cmaj7,Am,Em7]
B=lambda t: int(np.floor(t/BAR)); bs=lambda k: B(SEC[k][1]-.4); NB=int(np.ceil(TOTAL/BAR))
RUP=B(SEC['d12'][1]-.3)                                           # the empty bar, in the silence before the last passage
PLAN=[(0,'dawn'),(bs('d2'),'awake'),(bs('d3'),'urizen'),(bs('d4'),'morn'),(bs('d5'),'ascent'),(bs('d7'),'flock'),(bs('d8'),'rain'),(bs('d9'),'pull'),(bs('d10'),'wander'),(bs('d11'),'build'),(RUP,'rupture'),(RUP+1,'rainbow'),(RUP+4,'regen'),(NB-3,'dusk')]
def sect(b):
    cur=PLAN[0]
    for p in PLAN:
        if b>=p[0]: cur=p
    return cur[1],b-cur[0]
c_of=lambda b: float(np.clip(b/max(1,RUP),0,1))**1.15
memory=[]                                                        # bars heard: (fullness, chord, pattern) for the return to draw on
PATS=[[2,3,4,-1,3,-1,-1,-1],[2,4,3,5,4,-1,3,-1],[2,3,4,5,4,3,4,3],[0,2,3,4,5,4,3,4]]
def arp(ch,t0,pat,vol,bright=.45):
    for i,ni in enumerate(pat):
        if ni>=0: clean(ch[ni],t0+i*.5*BT,vol*(1. if i==0 else .78+.2*rng.random()),(-.4,.4)[i%2],3.0,bright)
drone(0,TOTAL+3,.05)
for b in range(NB):
    t0=b*BAR; nm,k=sect(b); c=c_of(b)
    if nm=='dawn':
        clean(Em[4+rng.integers(2)],t0,.10+.012*k,-.2,5.5); strum(Em,t0+2*BT,.035+.004*k,True,.05,.3)
        if k%3==2: birds(t0+1,.05,1)
    elif nm=='awake':
        ch=AWAKE[k%8]; strum(ch,t0,.07+.006*k); arp(ch,t0,PATS[0],.15+.012*k); bass(ch[0]+12,t0,.10+.008*k,3.4*BT)
        if k%2==0: pad(PAD[id(ch)],t0,2*BAR+1,.05+.005*k)
        birds(t0+1+rng.random()*2,.05,1+k//3); memory.append((c,ch,PATS[0]))
    elif nm=='urizen':
        clean(Em[2],t0,.16,0,6.0,.3); clean(Em[2],t0+2*BT,.10,0,5.0,.3)                         # one string, the same note, nothing answering
    elif nm=='morn':
        ch=MORN[k%12]; g=.16+.012*min(k,14); strum(ch,t0,g*.55); strum(ch,t0+2.5*BT,g*.3,False)
        arp(ch,t0,PATS[1] if k<4 else PATS[2],g); bass(ch[0]+12,t0,g*.7,3.5*BT)
        if k>=3: trem(ch[2:5],t0,g*.16,BAR+1.4,5+.2*min(k,12))
        if k%2==0: pad(PAD[id(ch)],t0,2*BAR+1,.07)
        birds(t0+rng.random()*3,.05,1+k//5); memory.append((c,ch,PATS[2]))
    elif nm=='ascent':
        ch=ASC[k%12]; g=.20+.006*min(k,30); strum(ch,t0,g*.6); strum(ch,t0+BT*1.5,g*.3,False); strum(ch,t0+BT*2.5,g*.4); strum(ch,t0+BT*3.5,g*.25,False)
        arp(ch,t0,PATS[3],g*.9,.5); bass(ch[0]+12,t0,g*.75,3.5*BT); bass(ch[0],t0,g*.4,3.8*BT)
        trem(ch[2:5],t0,g*.20,BAR+1.4,6+.1*min(k,18))
        if k>=10: trem([m+12 for m in ch[2:5]],t0+.1,g*.08,BAR+1.2,7)
        pad(PAD[id(ch)],t0,BAR+1.5,.07+.001*min(k,30))
        if k%3==0: birds(t0+1,.045,2)
        memory.append((c,ch,PATS[3]))
    elif nm=='flock':
        ch=MORN[k%12]; strum(ch,t0,.16); strum(ch,t0+2.5*BT,.09,False); arp(ch,t0,PATS[2],.22); bass(ch[0]+12,t0,.16,3.5*BT); pad(PAD[id(ch)],t0,BAR+1.5,.09); trem(ch[2:5],t0,.035,BAR+1.4,5.5)
        birds(t0+rng.random()*2,.07,3+k//2); birds(t0+2,.05,2); memory.append((c,ch,PATS[2]))
    elif nm=='rain':
        ch=RAINCH[k%4]; strum(ch,t0,.11,True,.03,.35); pad(PAD[id(ch)],t0,BAR+1.5,.085); bass(ch[0]+12,t0,.14,3.6*BT); trem(ch[2:5],t0,.05,BAR+1.4,6.5)
        for q in range(3+min(k,8)): drop(t0+rng.random()*BAR,.07+.004*min(k,8))                # questions, falling
    elif nm=='pull':
        clean(Em[5],t0,.13,.2,5.0); clean(Em[3],t0+2*BT,.09,-.2,4.5); strum(Em,t0,.05,True,.06,.3)
    elif nm=='wander':
        ch=WAND[k%8]; strum(ch,t0,.11); bass(ch[0]+12,t0,.15,3.6*BT)                              # the bass is the straight way
        if k%2==0: pad(PAD[id(ch)],t0,2*BAR+1,.08)
        global_w=getattr(sect,'w',4); steps=[]
        for q in range(8):                                                                        # the clean line wanders: mostly a step, sometimes back
            global_w=int(np.clip(global_w+rng.choice([-2,-1,1,1,2]),0,len(PENT)-1)); steps.append(global_w)
        sect.w=global_w
        for q,w in enumerate(steps):
            if q in (3,6) and rng.random()<.6: continue                                             # a pause, where a face is met
            clean(PENT[w],t0+q*.5*BT,.20*(1. if q%2==0 else .8),(-.3,.3)[q%2],2.6,.55)
        memory.append((c,ch,PATS[1]))
    elif nm=='build':
        ch=ASC[(k+4)%12]; g=.27+.012*k; strum(ch,t0,g*.6); strum(ch,t0+BT*1.5,g*.3,False); strum(ch,t0+BT*2.5,g*.42); strum(ch,t0+BT*3.5,g*.28,False)
        arp(ch,t0,PATS[3],g*.8,.55); bass(ch[0]+12,t0,g*.75,3.5*BT); bass(ch[0],t0,g*.5,3.8*BT); trem(ch[2:5],t0,g*.22,BAR+1.4,6.5+.2*k); trem([m+12 for m in ch[2:5]],t0+.1,g*.10,BAR+1.2,7.5); pad(PAD[id(ch)],t0,BAR+1.5,.10)
        memory.append((c,ch,PATS[3]))
    elif nm=='rupture':
        bass(28,t0+.02,.30,BAR*.9); clean(40,t0+.02,.22,0,BAR,.3)                               # the now: one low E, and what is left of the echo
    elif nm=='rainbow':
        ch=[Em,C,G,D,Em,C,G][k%7]; choir([m+12 for m in PAD[id(ch)][:3]],t0,BAR+1.6,.10+.02*min(k,4)); pad(PAD[id(ch)],t0,BAR+1.5,.10); strum(ch,t0,.08+.01*k,True,.035,.35); bass(ch[0]+12,t0,.12,3.6*BT)
    elif nm=='regen':
        fw=np.array([m[0] for m in memory]); wt=np.exp(fw*np.pi); wt/=wt.sum(); _,ch,pat=memory[rng.choice(len(memory),p=wt)]; f=max(.35,1-.05*k)     # the fullest bars are the likeliest to come back
        strum(ch,t0,.17*f); strum(ch,t0+2.5*BT,.09*f,False); arp(ch,t0,pat,.24*f); bass(ch[0]+12,t0,.17*f,3.5*BT); pad(PAD[id(ch)],t0,BAR+1.5,.10*f); trem(ch[2:5],t0,.06*f,BAR+1.4,5.5); choir([m+12 for m in PAD[id(ch)][:2]],t0,BAR+1.4,.07*f)
        if k%2==0: birds(t0+1,.05,2)
    elif nm=='dusk':
        strum(Em if k%2==0 else C,t0,.10*max(.2,1-.2*k),True,.05,.3,5.0)
        if k==0: arp(Em,t0,PATS[0],.14)
# sounds from inside the picture
bees(cue('d5',2)-1.2,cue('d5',4)-cue('d5',2)+2.2,.028); bees(cue('d6',0)-1.2,cue('d6',2)-cue('d6',0)+2.0,.028); wings(cue('d7',0)-1.2,cue('d7',3)-cue('d7',0)+2.0,.030); anvil(np.ceil((cue('d7',3)+2.2)/BT)*BT,.10)
L2=L+.28*reverb(L)+.10*reverb(R); R2=R+.28*reverb(R)+.10*reverb(L); pk=np.percentile(np.abs(np.concatenate([L2,R2])),99.9); st=np.tanh(np.stack([L2,R2],1)/pk*1.1)*.9
n_end=int((TOTAL+2)*SR); st=st[:n_end]; fo=int(5*SR); st[-fo:]*=np.linspace(1,0,fo)[:,None]
ww=wave.open(S+'/song.wav','wb'); ww.setnchannels(2); ww.setsampwidth(2); ww.setframerate(SR); ww.writeframes((st*32767).astype(np.int16).tobytes()); ww.close()
subprocess.run(['ffmpeg','-y','-loglevel','error','-i',S+'/song.wav','-af','loudnorm=I=-15:TP=-1.2','-b:a','224k',S+'/golgonooza-score.mp3'],check=True)
rms=[round(float(np.sqrt((st[int(b*BAR*SR):int((b+1)*BAR*SR)]**2).mean())),3) for b in range(0,NB,6)]
print('seconds',round(len(st)/SR,1),'bars',NB,'plan',[(p[1],p[0]) for p in PLAN]); print('loudness every six bars:',rms)
