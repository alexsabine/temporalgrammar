# "Golgonooza": a score about making-with. D major, four beats to the bar at 76 a minute.
# It begins with one line alone, going round a closed loop of four bars. Then lines enter that it did not make and could not have made:
# a bass under it, a second harp answering it, held voices, bells from the earlier lessons. By the end the first line is one thread in a weave, unchanged.
# In Urizen's passage, and again at "a sealed ring", everything else falls away and the loop is alone, dry.
import os, json
S=os.path.dirname(os.path.abspath(__file__)); src=open('/home/user/care/film3/song_fire.py').read(); head=src[:src.index('# ───────── the form')]
__file__=S+'/song_weave.py'; exec(head.replace("S=os.path.dirname(os.path.abspath(__file__))","S='%s'"%S))
BAR=4*BT; NB=int(round(TOTAL/BAR)); bar=lambda t: int(round(t/BAR)); P=lambda k: bar(SEC[k][1]); E_=lambda k: bar(SEC[k][2])
LOOP=[('D4',0),('A4',1),('F#4',2),('A4',3),('G4',4),('B4',5),('A4',6),('E4',7),('D4',8),('A4',9),('F#4',10),('D5',11),('E4',12),('G4',13),('A4',14),('C#5',15)]      # sixteen beats, then it meets its own start
CH=[['D3','A3','F#4'],['G2','D3','B3'],['D3','A3','F#4'],['A2','E3','C#4']]; ROOT=['D2','G2','D2','A1']
ANS=[[('F#5',.5),('A5',2.5)],[('G5',.5),('D5',2.5)],[('A5',.5),('F#5',2.5)],[('E5',.5),('C#5',2.5),('D5',3.5)]]
def loop_bar(b,vol,dry=False):
    for nm,k in LOOP[(b%4)*4:(b%4)*4+4]: harp(mid(nm),b*BAR+(k%4)*BT,vol,-.25 if not dry else 0.,dur=2.2,bright=.35 if not dry else .15)
alone=set(range(P('d3')-1,E_('d3')+1))|set(range(bar(CUES[[c[2] for c in CUES].index(next(c[2] for c in CUES if c[2].startswith('A sealed ring')))][0]),bar(CUES[[c[2] for c in CUES].index(next(c[2] for c in CUES if c[2].startswith('A ring with makers')))][0])))
def weave(b):                                    # how many other lines have joined, 0..5
    if b in alone: return 0
    if b<P('d2'): return 0 if b<P('d1')+4 else 1
    for k,n in (('d11',5),('d10',5),('d9',3),('d8',4),('d7',5),('d6',3),('d5',3),('d4',2),('d2',2)):
        if b>=P(k): return n
    return 1
for b in range(0,NB-2):
    w=weave(b); t0=b*BAR; k=b%4; loop_bar(b,.17 if w else .20,dry=(w==0))
    if w>=1: pizz(mid(ROOT[k]),t0,.20); pizz(mid(ROOT[k])+12,t0+2*BT,.12)
    if w>=2 and b%2==0: pad([mid(x) for x in CH[k]],t0,2*BAR+1.2,1.9,.10)
    if w>=2 and b%2==1: pad([mid(x) for x in CH[k]],t0,BAR+1.0,1.9,.08)
    if w>=3:
        for nm,bt in ANS[k]: harp(mid(nm),t0+bt*BT,.13,.45,dur=2.6,bright=.5)
    if w>=4: pad([mid(x)+12 for x in CH[k][1:]],t0,BAR+1.4,1.5,.07,-.2,.2)
    if w>=5:
        for q,nm in enumerate(['D5','G5','B5']):                    # the fire motif from lesson two, 3 : 4 : 5
            if k==q%4 or (k==3 and q==2): harp(mid(nm)+0,t0+3*BT,.10,(-.5,0,.5)[q],dur=3)
        if k==0: anvil(t0,.035,f0=810.,pan=.3,dec=6.)
tE=(NB-2)*BAR; pad([mid(x) for x in ['D3','A3','D4','F#4','A4']],tE,2*BAR+2,1.5,.14)
for q,nm in enumerate(['D4','A4','F#4','D5']): harp(mid(nm),tE+q*BT,.18,(-.3,-.1,.1,.3)[q],dur=4)
L2=L+.26*reverb(L)+.09*reverb(R); R2=R+.26*reverb(R)+.09*reverb(L); pk=np.percentile(np.abs(np.concatenate([L2,R2])),99.9); st=np.tanh(np.stack([L2,R2],1)/pk*1.1)*.9
fo=int(4*SR); n_end=int((TOTAL+1)*SR); st=st[:n_end]; st[-fo:]*=np.linspace(1,0,fo)[:,None]
ww=wave.open(S+'/song.wav','wb'); ww.setnchannels(2); ww.setsampwidth(2); ww.setframerate(SR); ww.writeframes((st*32767).astype(np.int16).tobytes()); ww.close()
print('seconds',round(len(st)/SR,1),'bars',NB,'alone bars',sorted(alone)[:3],len(alone),'weave by section',{k:weave(P(k)+1) for k in SEC})
