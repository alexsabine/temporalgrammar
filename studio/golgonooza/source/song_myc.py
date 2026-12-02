# "Golgonooza", second score: played from the mathematics of mycelium. D major, four beats to the bar at 76 a minute.
# SOURCED NUMBERS, and exactly what each one sets:
#   100 : 62 : 26   extension rates of leading hyphae : primary branches : secondary branches in Neurospora crassa
#                   (McLean & Prosser 1987, as given in Moore, Robson & Trinci, 21st Century Guidebook to Fungi)
#                   -> the three voices' note lengths. The leader plays 16 notes in 3 bars; a branch voice's notes are 1/0.62 as long; a branch of a branch, 1/0.26.
#   90 -> 63 degrees  the angle a young branch makes with its parent, narrowing over about 22 hours (same source)
#                   -> how widely a voice wanders: each voice starts with wide steps and narrows by 63/90 over its first 22 bars.
#   12 h and 16 h   periods of pulsed transport in Phanerochaete velutina (Tlalka et al. 2002, 2003, New Phytologist): 12 : 16 = 3 : 4
#                   -> two held chords that swell every 3 bars and every 4 bars, their roots a fourth apart (D and G), meeting every 12 bars.
#   116, 102, 92, 41 minutes  average intervals between electrical spikes in four fungi (Adamatzky 2022, R. Soc. Open Sci.)
#                   -> the lengths of the four bass notes in each two-bar cell. Used as a rhythm only: nothing is claimed here about what the spikes mean.
#   The museum's own model run, filmed for this lesson (myc/meta.json): its branchings bring voices in; each of its fusions is two voices meeting on a unison or a fifth.
# MY CHOICES, not from any source: the key, the tempo and the scale; unison-or-fifth for a fusion; the instruments, levels and form.
# NOT USED: tip speed (about 1 micrometre a second, Fricker et al. 2017). No claim is made about fungal "language".
# METHOD, as in the earlier scores: accumulate (a line grows note by note); cut (a branching brings a voice in; a fusion is a meeting); regeneration (the branch
# voices replay what the leader played earlier). The leader WANDERS between its resting notes rather than going straight, as Blake's walker does;
# under "charter'd" one held D is the straight line beside it. Diegetic sound is synthesised and credited as such: bees, starlings, the forge.
import os, json
S=os.path.dirname(os.path.abspath(__file__)); src=open('/home/user/care/film3/song_fire.py').read(); head=src[:src.index('# ───────── the form')]
exec(head.replace("S=os.path.dirname(os.path.abspath(__file__))","S='%s'"%S))
BAR=4*BT; NB=int(round(TOTAL/BAR)); bar=lambda t: int(round(t/BAR)); P=lambda k: bar(SEC[k][1]); idx={}; k_=0
for sc in json.load(open(S+'/script.json')): idx[sc['id']]=k_; k_+=len(sc['text'])
cue=lambda sec,i: CUES[idx[sec]+i][0]; cend=lambda sec,i: CUES[idx[sec]+i][1]
MM=json.load(open(S+'/myc/meta.json'))['meta'][:100]; days=np.array([m['t'] for m in MM]); nb=np.array([m['b'] for m in MM]); nf=np.array([m['f'] for m in MM])
nb=np.concatenate([[0],np.cumsum(np.maximum(0,np.diff(nb)))]).astype(float)            # the page keeps only its most recent events, so the running totals are rebuilt from the rises
T0,T1=SEC['d4'][1],SEC['d7'][2]                                       # the run is laid along the film from the first network diagram to the end of "making-with"
def at(t): u=np.clip((t-T0)/(T1-T0),0,1); return float(np.interp(u,np.linspace(0,1,len(MM)),nb)),float(np.interp(u,np.linspace(0,1,len(MM)),nf))
fusion_times=[]; last=nf[0]
for i,v in enumerate(nf):
    if v>last: fusion_times+= [T0+(T1-T0)*i/(len(MM)-1)]*1; last=v
SCALE=[mid(x) for x in ['D4','E4','F#4','A4','B4','D5','E5','F#5','A5']]; REST=[0,2,3,5,7]          # degrees that are D, F sharp, A: where the line may come to rest
r=np.random.default_rng(1794)
def wander(start,goal,n=16,sd=1.25):                                 # a walk from one resting note to another that does not go straight
    path=[start]
    for k in range(1,n):
        left=n-k; pull=(goal-path[-1])/left; step=int(np.clip(round(pull+r.normal(0,sd)),-3,3)); path.append(int(np.clip(path[-1]+step,0,len(SCALE)-1)))
    path[-1]=goal; return path
NC=NB//3+2; lines=[]; cur=0
for k in range(NC): goal=int(r.choice(REST)); age=k*3; sd=1.8*(1-(1-63/90)*min(1,age/22)); lines.append(wander(cur,goal,16,sd)); cur=goal        # 90 -> 63 degrees over 22 bars
DL=3*BAR/16                                                          # the leader's note length
def voices(t):                                                       # how many threads are sounding: from the run's own branchings, and from the film's form
    b=t/BAR
    if b<P('d2') or (P('d3')-1<=b<P('d4')): return 1
    if b<P('d3'): return 2
    if b>=P('d11'): return 6
    if b>=P('d10'): return 2
    if b>=P('d9'): return 3
    if b>=P('d8'): return 4
    nbr,_=at(t); return int(round(2+4*(nbr-nb[0])/max(1,nb.max()-nb[0])))                 # branchings in the filmed run, from its first to its last
for c3 in range(NC-1):                                               # the leader: 16 notes in 3 bars
    t0=c3*3*BAR
    if t0>TOTAL-6: break
    v=voices(t0)
    for q,deg in enumerate(lines[c3]): harp(SCALE[deg],t0+q*DL,(.17 if v>1 else .20)*(1.15 if q%4==0 else .9),-.2,dur=2.4,bright=.3 if v==1 else .42)
tb=0.; k=0                                                           # a primary branch: the leader's earlier notes, each 1/0.62 as long, an octave up
while tb<TOTAL-8:
    if voices(tb)>=4:
        src=lines[max(0,int(tb/(3*BAR))-2)]; harp(SCALE[src[k%16]]+12,tb,.085,.5,dur=2.2,bright=.55)
    tb+=DL/.62; k+=1
tb=0.; k=0                                                           # a secondary branch: 1/0.26 as long, low
while tb<TOTAL-8:
    if voices(tb)>=6:
        src=lines[max(0,int(tb/(3*BAR))-5)]; harp(SCALE[src[k%16]]-12,tb,.10,-.6,dur=3.4,bright=.25)
    tb+=DL/.26; k+=1
PA=[mid(x) for x in ['D3','A3','F#4']]; PB=[mid(x) for x in ['G2','D3','B3']]          # the two pulsing chords, a fourth apart
SPK=np.array([116,102,92,41],float); SPK=SPK/SPK.sum()*2*BAR; BASS=['D2','A2','F#2','A1']
for b in range(NB-2):
    t0=b*BAR; v=voices(t0)
    if v>=2 and b%3==0: pad(PA,t0,3*BAR+.6,1.9,.075+.008*v)                             # every 3 bars
    if v>=3 and b%4==0: pad(PB,t0,4*BAR+.6,2.0,.060+.008*v,-.3,.3)                      # every 4 bars
    if v>=3 and b%2==0:
        tt=t0
        for q in range(4): pizz(mid(BASS[q]),tt,.19 if q==0 else .12); tt+=SPK[q]       # 116 : 102 : 92 : 41
    if v>=5 and b%3==0: pad([m+12 for m in PA[1:]],t0,BAR+1.4,1.5,.05,-.2,.2)
    if P('d10')<=b<P('d11') and b%2==0: pad([mid('D3'),mid('D4')],t0,2*BAR+.8,3.0,.09)                   # charter'd: one held note, the straight line
for ft in fusion_times:                                              # a fusion: two voices meet on a unison or a fifth, on the next half-beat
    tq=np.ceil(ft/(BT/2))*(BT/2); a_=int(r.choice([0,2,3,5])); fifth=bool(r.random()<.5); m1=SCALE[a_]+12; m2=m1+(7 if fifth else 0); harp(m1,tq,.11,-.5,dur=3.0,bright=.6); harp(m2,tq+.03,.11,.5,dur=3.0,bright=.6)
tE=(NB-2)*BAR; pad([mid(x) for x in ['D3','A3','D4','F#4','A4']],tE,2*BAR+2,1.5,.14)
for q,nm in enumerate(['D4','F#4','A4','D5']): harp(mid(nm),tE+q*BT,.18,(-.3,-.1,.1,.3)[q],dur=4)
# ───────── diegetic sound (synthesised) ─────────
def swell(n,a=1.2,rl=1.6): e=np.ones(n); a=int(a*SR); rl=int(rl*SR); e[:a]=np.sin(np.linspace(0,np.pi/2,a))**2; e[-rl:]*=np.cos(np.linspace(0,np.pi/2,rl))**2; return e
def bees(t0,dur,vol):                                                # a honeybee's wingbeat is near 230 a second; forty of them, each a little off, each wandering
    n=int(dur*SR); t=np.arange(n)/SR; Ls=np.zeros(n); Rs=np.zeros(n)
    for k in range(40):
        f0=230*(1+r.normal(0,.035)); wob=np.cumsum(r.normal(0,1,n//441+2)); wob=np.interp(np.arange(n),np.arange(len(wob))*441,wob); f=f0*(1+.012*wob/np.sqrt(np.arange(1,n+1)/441+1)); ph=2*np.pi*np.cumsum(f)/SR
        s=np.sin(ph)+.55*np.sin(2*ph+1)+.3*np.sin(3*ph+2)+.15*np.sin(4*ph); am=.5+.5*np.sin(2*np.pi*(.08+.2*r.random())*t+6.28*r.random())**2; p=r.uniform(-.9,.9); Ls+=s*am*(1-p)/2; Rs+=s*am*(1+p)/2
    e=swell(n); g=vol/40*3; i=int(t0*SR); j=min(total,i+n); L[i:j]+=(Ls*e*g)[:j-i]; R[i:j]+=(Rs*e*g)[:j-i]
def starlings(t0,dur,vol):                                           # the rush of many wings, and a little chatter
    n=int(dur*SR); t=np.arange(n)/SR; x=colour_noise(n,900,5200); slow=colour_noise(n,.15,.9); x*=(.45+.55*slow)*(1+.3*np.sin(2*np.pi*13*t+4*slow)); e=swell(n,1.5,2.0); put(x*e*vol,t0,-.3); put(np.roll(x,3001)*e*vol,t0,.3)
    k=0.
    while k<dur-1:
        k+=r.exponential(.55); m=int((.03+.05*r.random())*SR); tt=np.arange(m)/SR; f0=2300+2400*r.random(); f=f0*(1+.35*np.sin(2*np.pi*(18+20*r.random())*tt)); c=np.sin(2*np.pi*np.cumsum(f)/SR)*np.sin(np.pi*tt/tt[-1])**2; put(c*vol*.5*r.random(),t0+k,r.uniform(-.8,.8))
bees(cue('d5',2)-1.2,cue('d5',4)-cue('d5',2)+2.2,.05); bees(cue('d6',0)-1.2,cue('d6',2)-cue('d6',0)+2.0,.05)
starlings(cue('d7',0)-1.2,cue('d7',3)-cue('d7',0)+2.0,.045)
tf=cue('d7',3)-.8; df=SEC['d7'][2]-tf+2.5; fire(tf,df,lambda t: float(np.sin(np.pi*np.clip((t-tf)/df,0,1))**.6),.07); anvil(cue('d7',3)+2.6,.16,f0=540,dec=2.0); thud(cue('d7',3)+2.6,.3); tap(cue('d7',3)+2.6+BT,.03); tap(cue('d7',3)+2.6+2*BT,.02)
L2=L+.26*reverb(L)+.09*reverb(R); R2=R+.26*reverb(R)+.09*reverb(L); pk=np.percentile(np.abs(np.concatenate([L2,R2])),99.9); st=np.tanh(np.stack([L2,R2],1)/pk*1.1)*.9
fo=int(4*SR); n_end=int((TOTAL+1)*SR); st=st[:n_end]; st[-fo:]*=np.linspace(1,0,fo)[:,None]
ww=wave.open(S+'/song.wav','wb'); ww.setnchannels(2); ww.setsampwidth(2); ww.setframerate(SR); ww.writeframes((st*32767).astype(np.int16).tobytes()); ww.close()
print('seconds',round(len(st)/SR,1),'bars',NB,'fusions heard',len(fusion_times),'voices by section',{k:voices(SEC[k][1]+8) for k in SEC})
