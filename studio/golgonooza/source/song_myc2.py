# "Golgonooza", third score. A strummed, plucked instrument plays from the first bar to the last; every pitch is tuned in just intonation
# from the harmonic series of D; the mathematics of mycelium governs TIME (who plays when, and how long), never free pitch.
#
# TUNING. Tonic D3 = 146.83 Hz. Scale ratios 1, 9/8, 5/4, 4/3, 3/2, 5/3, 15/8. Four chords only, each a pure 4 : 5 : 6 or 10 : 12 : 15 triad:
#   D  = 1, 5/4, 3/2      G = 4/3, 5/3, 2      A = 3/2, 15/8, 9/4      Bm = 5/3, 2, 5/2.   (E minor is not used: in this tuning its third is not pure.)
# PROGRESSION, one chord to the bar, eight bars, breathing out to A and back:   D | G | D | Bm | G | D | A | D .   Under "charter'd" the A is left out
#   (D | G | D | Bm | G | D | G | D) so that one held D, the straight line, is a chord tone in every bar. The piece ends G to D: the fourth, its home interval.
# STRINGS. Each string is the sum of exact harmonics of its pitch (no stretch), plucked a fifth of the way along, upper partials dying faster than lower.
#   Because every partial is an exact multiple and every pitch an exact ratio, the partials of a chord coincide instead of beating.
# RULE FOR EVERY VOICE. A note on a beat, or lasting a beat or more, is a tone of the chord in the strum at that moment. A passing note may fall only on
#   an off-beat, between two chord tones a third apart, and moves by step to the next.
# SOURCED NUMBERS, used for time only:
#   100 : 62 : 26  growth rates of leader, branch and branch of a branch (McLean & Prosser 1987, in Moore, Robson & Trinci, 21st Century Guidebook to Fungi)
#                  -> note lengths of the three voices: 3, 5 and 12 sixteenths (0.75, 1.25 and 3 beats; 3/5 = 0.60 for 0.62, 3/12 = 0.25 for 0.26: rounded to the grid).
#   12 h : 16 h    transport pulses in Phanerochaete velutina (Tlalka et al. 2002, 2003) = 3 : 4
#                  -> two held parts that swell every 3 bars and every 4 bars; and the just fourth, 4/3, is the home interval (D to G).
#   116, 102, 92, 41 minutes  intervals between electrical spikes in four fungi (Adamatzky 2022). A rhythm only; nothing is claimed about what spikes mean.
#                  -> where the strum is accented and the bass plays, in each two-bar cell: 11, 9, 8 and 4 sixteenths (rounded to the grid; they sum to 32).
#   90 -> 63 degrees  a branch's angle narrowing over about 22 hours (McLean & Prosser) -> how far the leader may leap, narrowing over each voice's first 22 bars.
#   The museum's own model run, filmed for this lesson: voices enter as its branchings mount; each fusion is two voices meeting on a unison, fifth or octave,
#   on the next strong beat.
# MY CHOICES: key, tempo, the four chords and their order, the strum pattern, instruments, levels, form.
# Bees are tuned to the chord (their wingbeat, near 230 a second, is moved to the nearest chord tone); the starlings' rush is filtered round chord tones;
# the anvil is a struck bar and keeps its own partials, but is struck on the beat. All three are synthesised.
import os, json
S=os.path.dirname(os.path.abspath(__file__)); src=open('/home/user/care/film3/song_fire.py').read(); head=src[:src.index('# ───────── the form')]
exec(head.replace("S=os.path.dirname(os.path.abspath(__file__))","S='%s'"%S))
from fractions import Fraction as Fr
BAR=4*BT; SX=BT/4; NB=int(round(TOTAL/BAR)); bar=lambda t: int(round(t/BAR)); P=lambda k: bar(SEC[k][1]); idx={}; k_=0
for sc in json.load(open(S+'/script.json')): idx[sc['id']]=k_; k_+=len(sc['text'])
cue=lambda sec,i: CUES[idx[sec]+i][0]
F0=146.83; r=np.random.default_rng(1794)
CHORD={'D':[Fr(1),Fr(5,4),Fr(3,2)],'G':[Fr(4,3),Fr(5,3),Fr(2)],'A':[Fr(3,2),Fr(15,8),Fr(9,4)],'Bm':[Fr(5,3),Fr(2),Fr(5,2)]}
PROG=['D','G','D','Bm','G','D','A','D']; PROG2=['D','G','D','Bm','G','D','G','D']
def chord_of(b):
    if b>=NB-2: return 'G' if b==NB-2 else 'D'
    if b==NB-3: return 'D'
    return (PROG2 if P('d10')<=b<P('d11') else PROG)[b%8]
pc=lambda x: (lambda y: y/Fr(2)**int(np.floor(np.log2(float(y)))))(Fr(x))                 # a ratio folded into one octave
def tones(name,lo,hi):                                           # every tone of a chord between two ratios, ascending
    out=[]
    for base in CHORD[name]:
        p=pc(base)
        for o in range(-3,5):
            v=p*Fr(2)**o
            if lo<=v<=hi: out.append(v)
    return sorted(set(out))
SCALE=sorted({Fr(x)*Fr(2)**o for x in (Fr(1),Fr(9,8),Fr(5,4),Fr(4,3),Fr(3,2),Fr(5,3),Fr(15,8)) for o in range(-2,4)})
# ───────── a string: exact harmonics, plucked a fifth of the way along ─────────
_C={}
def string(ratio,dur,bright=.5):
    key=(ratio,round(dur,2),round(bright,2))
    if key not in _C:
        f=F0*float(ratio); n=int(dur*SR); t=np.arange(n)/SR; s=np.zeros(n); K=int(min(18,9000//f))
        for k in range(1,K+1):
            a=np.sin(k*np.pi*.2)/k*(1 if k==1 else bright**(.35*(k-1)/3+.0)); s+=a*np.sin(2*np.pi*f*k*t)*np.exp(-t*(1.1+.16*k*k*(1.3-bright))*(f/220)**.5)
        s[:int(.004*SR)]*=np.linspace(0,1,int(.004*SR)); s[-int(.05*SR):]*=np.linspace(1,0,int(.05*SR)); _C[key]=s/np.abs(s).max()
    return _C[key]
EVENTS=[]                                                        # (time, length held, ratio, role, strong): kept for the check at the end
def pluck(ratio,t,vol,pan=0.,dur=2.4,bright=.5,role='',strong=True,hold=None):
    put(string(ratio,dur,bright)*vol,t,pan); EVENTS.append((t,hold if hold is not None else min(dur,.75),Fr(ratio),role,strong))
def padj(ratios,t0,dur,vol,pan0=-.4,pan1=.4,role='pad'):          # held tones: exact harmonics, soft
    n=int(dur*SR); t=np.arange(n)/SR; e=env(n,int(.35*SR),int(.35*SR))
    for k,rt in enumerate(ratios):
        f=F0*float(rt); s=sum(np.sin(2*np.pi*f*h*t+h)*h**-2.1 for h in range(1,8) if f*h<5000); put(s*e*vol,t0,pan0+(pan1-pan0)*k/max(1,len(ratios)-1)); EVENTS.append((t0,dur-.3,Fr(rt),role,True))
# ───────── the filmed run: branchings bring voices in, fusions are meetings ─────────
MM=json.load(open(S+'/myc/meta.json'))['meta'][:100]; nb=np.array([m['b'] for m in MM]); nf=np.array([m['f'] for m in MM])
nb=np.concatenate([[0],np.cumsum(np.maximum(0,np.diff(nb)))]).astype(float)            # the page keeps only its latest events, so totals are rebuilt from the rises
T0,T1=SEC['d4'][1],SEC['d7'][2]
fus=[T0+(T1-T0)*i/(len(MM)-1) for i in range(1,len(MM)) if nf[i]>nf[i-1]]
def voices(t):
    b=t/BAR
    if b<P('d2') or (P('d3')-1<=b<P('d4')): return 1
    if b<P('d3'): return 2
    if b>=P('d11'): return 6
    if b>=P('d10'): return 2
    if b>=P('d9'): return 3
    if b>=P('d8'): return 4
    u=np.clip((t-T0)/(T1-T0),0,1); n_=float(np.interp(u,np.linspace(0,1,len(MM)),nb)); return int(round(2+4*n_/max(1,nb.max())))
hum=lambda v,amt=.10: v*(1+float(r.normal(0,amt)))                 # a hand: no two strokes quite alike
late=lambda amt=.006: float(r.normal(0,amt))
# ───────── the strum: from the first bar to the last ─────────
ACC=[0,11,20,28]                                                 # 116 : 102 : 92 : 41, in sixteenths of a two-bar cell
def strum(t,name,level,down=True,accent=False):
    ts=tones(name,Fr(1,2),Fr(5,2)); voic=[ts[0],ts[2],ts[3],ts[4],ts[5]] if len(ts)>=6 else ts; n=len(voic)
    use=voic if level>=4 else (voic[:4] if level==3 else (voic[1:4] if level==2 else voic[1:3]))
    if not down: use=use[-3:][::-1] if len(use)>=3 else use[::-1]
    gap=.011 if down else .008; v0=(.050+.012*level)*(1.35 if accent else 1.)*(1. if down else .62)
    for k,rt in enumerate(use): pluck(rt,t+late()+k*gap,hum(v0*(1-.06*k)),-.35+.7*k/max(1,len(use)-1),dur=2.6 if down else 1.6,bright=.42 if down else .5,role='strum',strong=True,hold=.5)
STRUM_T=[]
for b in range(NB):
    t0=b*BAR; lv=voices(t0); name=chord_of(b); cell=(b%2)*16
    if b>=NB-1: strum(t0,name,5,True,True); STRUM_T.append(t0); break
    for q in range(8):                                           # eight quavers: down on the beat, up between
        six=q*2; acc=(cell+six) in ACC; down=(q%2==0)
        if lv==1 and not down and q not in (3,7): continue           # the single quiet line: fewer up-strokes, but never a silent bar
        strum(t0+six*SX,name,lv if lv<5 else 4,down,acc); STRUM_T.append(t0+six*SX)
    for a in ACC:                                                # an accent that falls between the quavers gets its own light stroke
        if cell<=a<cell+16 and a%2==1: strum(t0+(a-cell)*SX,name,min(3,lv),False,True)
        if cell<=a<cell+16 and lv>=3: rt=CHORD[name][0]; rt=pc(rt)/2 if pc(rt)>=Fr(3,2) else pc(rt); pluck(rt/2 if lv<5 else rt/2,t0+(a-cell)*SX,hum(.20 if a in (0,20) else .13,.06),0.,dur=2.0,bright=.2,role='bass',strong=True,hold=1.0)
# ───────── the three voices: leader, branch, branch of a branch (3, 5 and 12 sixteenths to a note) ─────────
def voice_line(step16,lo,hi,start_bar,alive,vol,pan,bright,dur,role,leap0=3):
    t16=start_bar*16; prev=None; seq=[]
    while t16<(NB-3)*16:
        t=t16*SX; b=int(t16//16)
        if alive(t):
            ts=tones(chord_of(b),lo,hi); age=b-start_bar; leap=max(1,int(round(leap0*(1-(1-63/90)*min(1,age/22)))))      # 90 -> 63 degrees over 22 bars
            if prev is None or prev not in ts: i0=int(np.argmin([abs(float(x)-float(prev if prev else ts[len(ts)//2])) for x in ts]))
            else: i0=ts.index(prev)
            i=int(np.clip(i0+int(r.integers(-leap,leap+1)),0,len(ts)-1)); seq.append([t16,ts[i],True]); prev=ts[i]
        else: prev=None
        t16+=step16
    for k in range(1,len(seq)-1):                                # a passing note: off the beat, between two chord tones a third apart, moving on by step
        a,bb=seq[k-1][1],seq[k+1][1]; i,j=SCALE.index(a),SCALE.index(bb)
        if seq[k][0]%4!=0 and abs(i-j)==2 and seq[k+1][0]-seq[k-1][0]==2*step16 and step16<8 and r.random()<.5: seq[k][1]=SCALE[(i+j)//2]; seq[k][2]=False
    for t16,rt,strong in seq: pluck(rt,t16*SX+late(.004),hum(vol*(1.12 if t16%4==0 else .92),.08),pan,dur=dur,bright=bright,role=role,strong=strong,hold=step16*SX*.9)
voice_line(3,Fr(2),Fr(5),2,lambda t: True,.115,-.25,.5,2.2,'leader')
voice_line(5,Fr(4),Fr(8),P('d4'),lambda t: voices(t)>=4,.07,.5,.6,2.0,'branch')
voice_line(12,Fr(1),Fr(5,2),P('d5'),lambda t: voices(t)>=6,.10,-.55,.3,3.2,'branch of a branch')
# ───────── two held parts, swelling every 3 bars and every 4 bars ─────────
for b in range(NB-1):
    t0=b*BAR; v=voices(t0); c=CHORD[chord_of(b)]; root=pc(c[0]); third=pc(c[1]); fifth=pc(c[2])
    if v>=2: padj([root,fifth if fifth>root else fifth*2],t0,BAR+.25,(.030+.004*v)*(.55+.45*np.cos(2*np.pi*b/3)**2),-.5,.1,'pad of three')
    if v>=3: padj([third*2,root*2],t0,BAR+.25,(.022+.004*v)*(.55+.45*np.cos(2*np.pi*b/4)**2),-.1,.5,'pad of four')
    if P('d10')<=b<P('d11'): padj([Fr(1),Fr(2)],t0,BAR+.25,.045,0,0,'the straight line')                    # charter'd: one held D
# ───────── fusions: two voices meet on a unison, a fifth or an octave, on the next strong beat ─────────
for ft in fus:
    tq=np.ceil(ft/(2*BT))*(2*BT); b=int((tq+1e-6)//BAR)
    if b>=NB-2: continue
    root=pc(CHORD[chord_of(b)][0])*4; other=root*[Fr(1),Fr(3,2),Fr(2)][int(r.integers(0,3))]; pluck(root,tq,.085,-.5,dur=3.0,bright=.65,role='fusion',hold=1.5); pluck(other,tq+.012,.085,.5,dur=3.0,bright=.65,role='fusion',hold=1.5)
# ───────── diegetic sound, tuned to the key ─────────
def swell(n,a=1.2,rl=1.6): e=np.ones(n); a=int(a*SR); rl=int(rl*SR); e[:a]=np.sin(np.linspace(0,np.pi/2,a))**2; e[-rl:]*=np.cos(np.linspace(0,np.pi/2,rl))**2; return e
def nearest_tone(b,target):
    c=tones(chord_of(b),Fr(1),Fr(4)); return float(min(c,key=lambda x: abs(np.log(F0*float(x)/target))))*F0
def bees(t0,dur,vol):
    n=int(dur*SR); t=np.arange(n)/SR; fb=np.array([nearest_tone(int((t0+q)//BAR),230.) for q in t[::4410]]); fb=np.interp(t,t[::4410],fb); k=np.ones(2205)/2205; fb=np.convolve(np.pad(fb,1102,mode='edge'),k,'valid')[:n]   # the wingbeat, moved to the chord tone nearest 230
    Ls=np.zeros(n); Rs=np.zeros(n)
    for j in range(36):
        f=fb*(1+r.normal(0,.0035)); ph=2*np.pi*np.cumsum(f)/SR+6.28*r.random(); s=np.sin(ph)+.5*np.sin(2*ph)+.28*np.sin(3*ph)+.12*np.sin(4*ph); am=.5+.5*np.sin(2*np.pi*(.08+.2*r.random())*t+6.28*r.random())**2; p=r.uniform(-.9,.9); Ls+=s*am*(1-p)/2; Rs+=s*am*(1+p)/2
    e=swell(n); g=vol/36*3; i=int(t0*SR); j=min(total,i+n); L[i:j]+=(Ls*e*g)[:j-i]; R[i:j]+=(Rs*e*g)[:j-i]
def starlings(t0,dur,vol):                                       # a rush of wings, filtered round the chord's tones bar by bar
    n=int(dur*SR); out=np.zeros(n); x=rng.normal(0,1,n); nb_=int(BAR*SR); b0=int(t0//BAR)
    for k,i in enumerate(range(0,n,nb_)):
        seg=x[i:i+nb_+2048]; X=np.fft.rfft(seg); f=np.fft.rfftfreq(len(seg),1/SR); H=np.zeros(len(f))
        for rt in CHORD[chord_of(b0+k)]:
            for o in range(3,6): fc=F0*float(pc(rt))*2**o; H+=np.exp(-((f-fc)/(fc*.018))**2)*(fc<5200)
        y=np.fft.irfft(X*H,len(seg)); w=np.ones(len(seg)); w[:2048]=np.linspace(0,1,2048); w[-2048:]=np.linspace(1,0,2048); m=min(n-i,len(seg)); out[i:i+m]+=(y*w)[:m]
    t=np.arange(n)/SR; slow=colour_noise(n,.15,.9); out=out/np.abs(out).max()*(.45+.55*slow)*(1+.3*np.sin(2*np.pi*13*t)); e=swell(n,1.5,2.0); put(out*e*vol,t0,-.3); put(np.roll(out,3001)*e*vol,t0,.3)
    k=0.
    while k<dur-1:
        k+=r.exponential(.6); tq=np.round((t0+k)/SX)*SX; c=CHORD[chord_of(int(tq//BAR))]; f=F0*float(pc(c[int(r.integers(0,3))]))*2**int(r.integers(4,6)); m=int(.06*SR); tt=np.arange(m)/SR; put(np.sin(2*np.pi*f*tt)*np.sin(np.pi*tt/tt[-1])**2*vol*.4*r.random(),tq,r.uniform(-.8,.8))
bees(cue('d5',2)-1.2,cue('d5',4)-cue('d5',2)+2.2,.040); bees(cue('d6',0)-1.2,cue('d6',2)-cue('d6',0)+2.0,.040); starlings(cue('d7',0)-1.2,cue('d7',3)-cue('d7',0)+2.0,.040)
tf=cue('d7',3)-.8; df=SEC['d7'][2]-tf+2.5; fire(tf,df,lambda t: float(np.sin(np.pi*np.clip((t-tf)/df,0,1))**.6),.05); ta=np.ceil((cue('d7',3)+2.2)/BT)*BT; anvil(ta,.13,f0=540,dec=2.0); thud(ta,.25); tap(ta+BT,.025); tap(ta+2*BT,.018)
# ───────── mix ─────────
L2=L+.24*reverb(L)+.08*reverb(R); R2=R+.24*reverb(R)+.08*reverb(L); pk=np.percentile(np.abs(np.concatenate([L2,R2])),99.95); st=np.tanh(np.stack([L2,R2],1)/pk*1.0)*.9
fo=int(4*SR); n_end=int((TOTAL+1)*SR); st=st[:n_end]; st[-fo:]*=np.linspace(1,0,fo)[:,None]
ww=wave.open(S+'/song.wav','wb'); ww.setnchannels(2); ww.setsampwidth(2); ww.setframerate(SR); ww.writeframes((st*32767).astype(np.int16).tobytes()); ww.close()
# ───────── the check, by calculation ─────────
def rough(notes):                                                # Plomp-Levelt roughness (Sethares' fit) over the first six partials of each sounding pitch
    parts=[(F0*float(rt)*k,a/k) for rt,a in notes for k in range(1,7)]; tot=0.; norm=sum(a for _,a in parts)**2
    for i in range(len(parts)):
        for j in range(i+1,len(parts)):
            f1,a1=parts[i]; f2,a2=parts[j]; lo=min(f1,f2); d=abs(f1-f2); s=.24/(.021*lo+19); tot+=a1*a2*(np.exp(-3.5*s*d)-np.exp(-5.75*s*d))
    return tot/norm if norm else 0.
rows=[]; bad=[]; ref={n:rough([(x,1.) for x in CHORD[n]]) for n in CHORD}
strum_bars=np.bincount([int((t+.04)//BAR) for t in STRUM_T],minlength=NB)
for b in range(NB):
    name=chord_of(b); cset={pc(x) for x in CHORD[name]}; ev=[e for e in EVENTS if b*BAR<=e[0]+.04<(b+1)*BAR]; held={}
    for t,hold,rt,role,strong in ev:
        if strong:
            held[pc(rt)]=held.get(pc(rt),0)+1
            if pc(rt) not in cset: bad.append((b,name,str(pc(rt)),role))
    passing=sorted({str(pc(e[2])) for e in ev if not e[4]}); rg=rough([(rt,1.) for rt in {e[2] for e in ev if e[4]}]); x=st[int(b*BAR*SR):int((b+1)*BAR*SR)]
    rows.append((b,name,' '.join(sorted(str(k) for k in held)),' '.join(passing),rg,int(strum_bars[b]),float(np.sqrt((x**2).mean())) if len(x) else 0.))
R_=np.array([q[4] for q in rows[:-1]]); refmax=max(ref.values())
with open(S+'/score_check.txt','w') as f:
    f.write('Golgonooza score: check by calculation\n\nTuning: D3 = 146.83 Hz; ratios 1, 9/8, 5/4, 4/3, 3/2, 5/3, 15/8. Chords: '+', '.join(f"{k} = {' : '.join(str(x) for x in v)}" for k,v in CHORD.items())+'\n')
    f.write('Progression: '+' | '.join(PROG)+'   (under "charter\'d": '+' | '.join(PROG2)+'); last two bars G | D\n\n')
    f.write(f'Held or accented notes outside the bar\'s chord: {len(bad)}\n'+''.join(f'  bar {b} ({n}): {p} in {role}\n' for b,n,p,role in bad[:40]))
    f.write(f'Bars with no strum: {int((strum_bars[:NB]==0).sum())} of {NB}\n')
    f.write(f'Roughness (Plomp-Levelt, six partials each, 0 = none): a bare pure triad in this register scores {min(ref.values()):.4f} to {refmax:.4f}.\n  Over the piece: mean {R_.mean():.4f}, highest {R_.max():.4f} (bar {int(R_.argmax())}), bars above twice the bare-triad figure: {int((R_>2*refmax).sum())}\n')
    f.write(f'Level: peak {np.abs(st).max():.3f}, mean (RMS) {np.sqrt((st**2).mean()):.3f}\n\nbar  chord  held pitch classes (ratios)              passing        roughness  strums  level\n')
    for b,name,h,p,rg,ns,lv in rows: f.write(f'{b:3d}  {name:5s}  {h:38s} {p:14s} {rg:8.4f}  {ns:4d}   {lv:.3f}\n')
print('seconds',round(len(st)/SR,1),'bars',NB,'bad',len(bad),'no-strum bars',int((strum_bars[:NB]==0).sum()),'roughness mean/max',round(float(R_.mean()),4),round(float(R_.max()),4),'triad ref',{k:round(v,4) for k,v in ref.items()},'peak',round(float(np.abs(st).max()),3))
