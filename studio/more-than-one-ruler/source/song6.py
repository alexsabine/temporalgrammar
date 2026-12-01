# Score for "More Than One Ruler": the sort plays itself. Each swap plucks the note of the child who moves down the line (E minor pentatonic, tall = high);
# a swap that sets the neighbours' score back adds a low muted note beneath it. When the line is in order it is played once, bottom to top.
import numpy as np, wave, json, os, subprocess
S=os.path.dirname(os.path.abspath(__file__)); SR=44100; BPM=72; BT=60/BPM; BAR=4*BT; rng=np.random.default_rng(16)
TM=json.load(open(S+'/timing.json')); TOTAL=TM['total']; M=json.load(open(S+'/maths.json')); N_=json.load(open(S+'/script.json')); idx={}; k=0
for c in N_: idx[c['id']]=k; k+=len(c['text'])
cue=lambda s,i: TM['cues'][idx[s]+i][0]; CE=lambda s,i: TM['cues'][idx[s]+i][1]
total=int((TOTAL+6)*SR); L=np.zeros(total); R=np.zeros(total)
def put(sig,t,pan=0.,gain=1.):
    i=int(t*SR); j=min(total,i+len(sig)); a=(pan+1)*np.pi/4
    if j>i and i>=0: L[i:j]+=sig[:j-i]*np.cos(a)*gain; R[i:j]+=sig[:j-i]*np.sin(a)*gain
m2f=lambda m:440*2**((m-69)/12)
def env(n,a,r): e=np.ones(n); a=max(1,min(a,n//2)); r=max(1,min(r,n//2)); e[:a]=np.sin(np.linspace(0,np.pi/2,a))**2; e[-r:]*=np.cos(np.linspace(0,np.pi/2,r))**2; return e
def string(m,dur,bright=.5):
    f=m2f(m); P=max(2,int(round(SR/f))); n=int(dur*SR); buf=rng.uniform(-1,1,P); buf=np.convolve(buf,np.ones(5)/5,'same')*(1-bright)+buf*bright; out=np.empty(n); k=0; g=.9972 if f<200 else .9958 if f<500 else .993
    while k<n:
        q=min(P,n-k); out[k:k+q]=buf[:q]; buf=g*.5*(buf+np.roll(buf,1)); k+=q
    return out*env(n,30,int(.25*SR))
def pad(ch,t,dur,vol):
    n=int(dur*SR); tt=np.arange(n)/SR; e=env(n,int(1.6*SR),int(2.2*SR))
    for k,m in enumerate(ch):
        f=m2f(m); s=sum(np.sin(2*np.pi*f*h*tt*(1+.0012*(k-1))+h*k)*h**-2.0 for h in range(1,7)); put(s*e*(.8+.2*np.sin(2*np.pi*.11*tt+k))*vol,t,(-.4,0,.4)[k%3])
PENT=[52,55,57,59,62,64,67,69,71,74,76,79,81,83,86,88]        # E3 upward, E minor pentatonic: one note for each child, by height
panof=lambda pos: -.6+1.2*pos/15
# the same swap times as the picture
SW=M['swaps']; H=M['hist']; B=M['tr']['1']
T=[cue('r1',1)+2.2,cue('r1',1)+4.6]+list(np.linspace(cue('r2',1)+1.0,CE('r2',3)-2.4,len(SW)-2))
for j,(t,i) in enumerate(zip(T,SW)):
    v=H[j][i+1]; put(string(PENT[v],2.6,.5)*.20,t+.2,panof(i))                       # the smaller child, stepping down the line
    if B[j+1]>B[j]: put(string(40,1.4,.15)*.20,t+.2,0.)                              # the neighbours' score went back: low E, muted
G=M['glue']; GT=np.linspace(cue('r4',1)+.8,CE('r4',1)-1.5,len(G['swaps']))
for j,(t,i) in enumerate(zip(GT,G['swaps'])): put(string(PENT[G['hist'][j][i+1]],2.4,.45)*.17,t+.2,panof(i))
for x in G['at']: put(string(PENT[G['hist'][0][x]]-12,4.,.2)*.16,cue('r4',1)-.3,panof(x))   # the three glued: held low
def scale(t,step,vol,up=True):
    for q in range(16): put(string(PENT[q if up else 15-q],3.2,.5)*vol*(.8+.02*q),t+q*step,panof(q))
scale(CE('r2',3)-1.2,BT/4,.15)                                                       # in order: played once, bottom to top
c0=cue('r5',0)+1.6; c1=CE('r5',0)+1.4                                                # the ruler widens: wider intervals from the low E
for kk in range(1,16): put(string(52,2.2,.3)*.10,c0+(c1-c0)*(kk-1)/14,-.3); put(string(PENT[kk],2.6,.5)*.13,c0+(c1-c0)*(kk-1)/14+.04,.3)
# a quiet bed: Em  C  G  D, two bars each, from the first words to the end
CH=[[40,47,52,55,59],[36,43,48,52,55],[43,47,50,55,59],[38,45,50,54,57]]; t=cue('r1',0)-BAR; q=0
while t<TOTAL-2*BAR: pad(CH[q%4],t,2*BAR+1.5,.012 if t<cue('r6',0) else .016); q+=1; t+=2*BAR
for q,m in enumerate([64,71,76]): put(string(m,5.,.35)*.14,1.6+q*BT,(-.3,0,.3)[q])    # opening: three harmonics
e=cue('r7',1); scale(CE('r7',1)+.6,BT/2,.13)
for q,m in enumerate([40,52,59,64]): put(string(m,7.,.4)*.16,CE('r7',1)+.6+8*BT+q*.05,(-.3,-.1,.1,.3)[q])
# a little room
def room(x):
    y=x.copy()
    for dl,g in ((.031,.22),(.047,.17),(.083,.12),(.139,.08)): d=int(dl*SR); y[d:]+=x[:-d]*g
    return y
L=room(L); R=room(R[::1]); mx=max(np.abs(L).max(),np.abs(R).max()); st=np.stack([L,R],1)/mx*.85; n=int(TOTAL*SR); st=st[:n]; st[-int(3*SR):]*=np.linspace(1,0,int(3*SR))[:,None]
w=wave.open(S+'/song.wav','wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((st*32767).astype(np.int16).tobytes()); w.close(); print('song',round(n/SR,1))
