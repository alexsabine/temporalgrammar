# "More Than One Ruler". Usage: film6.py <t0> <t1>. Line, traces and ruler sweep are read from maths.json (our own simulation); study figures are from the DG ruler note.
import numpy as np, json, os, sys
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from multiprocessing import Pool
S=os.path.dirname(os.path.abspath(__file__)); FD='/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/scratchpad/clips/package/files/'
IT=lambda s: ImageFont.truetype(FD+'im-fell-english-latin-400-italic.woff',int(s)); RG=lambda s: ImageFont.truetype(FD+'im-fell-english-latin-400-normal.woff',int(s))
W,H,FPS,Q=1280,720,24,2
INK=(20,32,42); PAPER=(255,253,248); GOLD=(232,180,60); DGOLD=(176,128,20); VIR=(13,122,112); WARM=(200,72,44); HAIR=(217,207,174); SOFT=(84,90,94)
TM=json.load(open(S+'/timing.json')); CUES=TM['cues']; TOTAL=TM['total']; N_=json.load(open(S+'/script.json')); BASE={}; k_=0
for ch in N_: BASE[ch['id']]=k_; k_+=len(ch['text'])
cue=lambda sec,i: CUES[BASE[sec]+i][0]; CE=lambda sec,i: CUES[BASE[sec]+i][1]
ez=lambda u: (lambda v: v*v*(3-2*v))(min(1.,max(0.,u))); lerp=lambda a,b,u: a+(b-a)*u
def ramp(t,a,b): return ez((t-a)/(b-a)) if b>a else float(t>=a)
def win(t,a,b,f=.6): return ramp(t,a,a+f)*(1-ramp(t,b-f,b))
M=json.load(open(S+'/maths.json')); N=M['N']; HIST=M['hist']; SW=M['swaps']; TR=M['tr']
_PP=None
def canvas():
    global _PP
    if _PP is None:
        yy,xx=np.mgrid[0:H*Q,0:W*Q].astype(np.float32); v=1-.10*(((xx/(W*Q)-.5)**2+(yy/(H*Q)-.5)**2)*1.6); g=np.random.default_rng(2).normal(0,1.6,(H*Q,W*Q,1)).astype(np.float32)
        _PP=Image.fromarray(np.clip(np.array(PAPER,np.float32)[None,None,:]*v[:,:,None]+g,0,255).astype(np.uint8))
    return _PP.copy()
D=lambda im: ImageDraw.Draw(im,'RGBA'); fin=lambda im: im.resize((W,H),Image.LANCZOS).convert('RGB')
A_=lambda a: int(255*min(1,max(0,a)))
def ln(d,pts,col,a=1.,w=4):
    if a>.02 and len(pts)>1: d.line([(x*Q,y*Q) for x,y in pts],fill=col+(A_(a),),width=max(1,int(round(w*Q))),joint='curve')
def pg(d,pts,col,a=1.):
    if a>.01: d.polygon([(x*Q,y*Q) for x,y in pts],fill=col+(A_(a),))
def dot(d,x,y,r,col,a=1.):
    if a>.02: d.ellipse([(x-r)*Q,(y-r)*Q,(x+r)*Q,(y+r)*Q],fill=col+(A_(a),))
def rect(d,x0,y0,x1,y1,col,a=1.,r=0,outline=None,w=2):
    if a>.02: d.rounded_rectangle([x0*Q,y0*Q,x1*Q,y1*Q],radius=r*Q,fill=(col+(A_(a),)) if col else None,outline=(outline+(A_(a),)) if outline else None,width=int(w*Q))
def tx(d,x,y,s,size,col=INK,a=1.,anchor='la',f=IT):
    if a>.02: d.multiline_text((x*Q,y*Q),s,font=f(size*Q),fill=col+(A_(a),),anchor=anchor,align='center' if anchor[0]=='m' else 'left',spacing=6*Q)
NUM=lambda s: ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf',int(s))
def note(d,s,a=1.): tx(d,40,560,s,21,SOFT,a,'ld')
def cite(d,s,a=1.): tx(d,W-40,560,s,21,SOFT,a,'rd')
# ---------------- the line of children ----------------
X0,DX,BASEY=84,45.5,468
hgt=lambda v: 62+v*13.2
def child(d,x,y,v,col=INK,a=1.,s=1.,glued=False):
    h=hgt(v)*s; bw=11*s; hr=10.5*s
    dot(d,x+2*s,y+2,bw*1.25,(60,50,30),a*.10)
    body=[(x-bw*.80,y),(x-bw,y-h+bw*1.1),(x-bw*.55,y-h+2*s),(x+bw*.55,y-h+2*s),(x+bw,y-h+bw*1.1),(x+bw*.80,y)]
    pg(d,body,col,a); dot(d,x,y-h-hr*.95,hr,col,a); lt=tuple(min(255,int(c+(255-c)*.35)) for c in col); dot(d,x-hr*.3,y-h-hr*1.2,hr*.38,lt,a*.55)
    if glued: rect(d,x-17*s,y,x+17*s,y+7*s,DGOLD,a); dot(d,x-11*s,y+3.5*s,1.8*s,PAPER,a); dot(d,x+11*s,y+3.5*s,1.8*s,PAPER,a)
def state(hist,sw,times,t,dur=.42):
    """Positions of each value at time t. Returns (arr at t as completed, {value:(xslot,lift)}, hot set, progress in swaps)."""
    j=int(np.searchsorted(times,t,side='right'))                      # swaps begun
    done=j; hot=set(); pos={}
    if j>0 and t<times[j-1]+dur: done=j-1
    arr=hist[done]
    for i,v in enumerate(arr): pos[v]=(float(i),0.)
    prog=float(done)
    if done<j:
        u=ez((t-times[j-1])/dur); i=sw[j-1]; a,b=arr[i],arr[i+1]; pos[a]=(i+u,-np.sin(np.pi*u)*16); pos[b]=(i+1-u,np.sin(np.pi*u)*5); hot={a,b}; prog=done+u
    elif j>0 and t<times[j-1]+dur+.25: i=sw[j-1]; hot={arr[i],arr[i+1]}
    return arr,pos,hot,prog
def line(d,arr,pos,hot,a=1.,glue=(),x0=X0,dx=DX,y=BASEY,s=1.,marks=1.,floor=True):
    if floor: ln(d,[(x0-34*s,y+1),(x0+dx*(N-1)+34*s,y+1)],INK,a*.35,1.4)
    gv={arr[i] for i in glue}
    for v in sorted(pos,key=lambda v: pos[v][1]):
        xs,lift=pos[v]; child(d,x0+xs*dx,y+lift*s,v,GOLD if v in gv else WARM if v in hot else INK,a,s,v in gv)
    if marks>.02:
        for i in range(N-1):
            if arr[i]>arr[i+1]: x=x0+(i+.5)*dx; pg(d,[(x,y+13*s),(x-7*s,y+27*s),(x+7*s,y+27*s)],WARM,a*marks)
def arcs(d,arr,a=1.,k=N,x0=X0,dx=DX,y=BASEY,col=VIR,w=1.6):
    if a<=.02: return
    for i in range(N):
        for j in range(i+1,min(N,i+int(k)+1)):
            if arr[i]>arr[j]:
                xa,xb=x0+i*dx,x0+j*dx; top=y-max(hgt(arr[i]),hgt(arr[j]))-34; r=(xb-xa)/2; hh=18+r*.42; pts=[(xa+r-r*np.cos(q),top-hh*np.sin(q)) for q in np.linspace(0,np.pi,26)]; ln(d,pts,col,a*(.75 if j-i>1 else .95),w)
def board(d,x,y,w,h,title,tr,prog,col,a=1.,foot=True,n=None,hl=0.):
    if a<=.02: return
    n=n or len(tr)-1; rect(d,x,y,x+w,y+h,(250,246,234),a,3,HAIR,1.4)
    if hl>.02: rect(d,x-4,y-4,x+w+4,y+h+4,None,a*hl,4,GOLD,3)
    tx(d,x,y-12,title,25,col,a,'ld'); mx=max(tr); cur=tr[min(len(tr)-1,int(prog))]; tx(d,x+w,y-10,str(cur),31,col,a,'rd',NUM)
    X=lambda i: x+14+(w-28)*i/n; Y=lambda v: y+h-12-(h-24)*v/mx; rises=0
    for i in range(1,len(tr)):
        if i-1>=prog: break
        u=min(1.,prog-(i-1)); up=tr[i]>tr[i-1]; c=WARM if up else col; wd=4.2 if up else 2.6
        ln(d,[(X(i-1),Y(tr[i-1])),(X(i-1+u),Y(tr[i-1]))],col,a,2.6)
        if u>=1:
            if tr[i]!=tr[i-1]: ln(d,[(X(i),Y(tr[i-1])),(X(i),Y(tr[i]))],c,a,wd)
            if up: rises+=tr[i]-tr[i-1]
    if foot: tx(d,x,y+h+8,('went backwards by %d'%rises) if rises else 'never went backwards',22,WARM if rises else SOFT,a,'la')
def ruler(d,x0,x1,y,a=1.,hgt_=26,ticks=24,col=GOLD):
    if a<=.02: return
    rect(d,x0+3,y+4,x1+3,y+hgt_+4,(60,50,30),a*.18,2); rect(d,x0,y,x1,y+hgt_,col,a,2,DGOLD,1.4)
    for i in range(ticks+1):
        x=x0+6+(x1-x0-12)*i/ticks; ln(d,[(x,y),(x,y+(13 if i%4==0 else 7))],INK,a*.8,1.2)
# ---------------- swap times ----------------
T=[cue('r1',1)+2.2,cue('r1',1)+4.6]; a0=cue('r2',1)+1.0; b0=CE('r2',3)-2.4; T+=list(np.linspace(a0,b0,len(SW)-2)); T=np.array(T)
GH=M['glue']['hist']; GS=M['glue']['swaps']; GA=tuple(M['glue']['at']); GT=np.linspace(cue('r4',1)+.8,CE('r4',1)-1.5,len(GS)); GB=M['glue']['B']
def sc_line(t):
    im=canvas(); d=D(im); a=1-ramp(t,cue('r3',0)-1.6,cue('r3',0)-.7); ti=win(t,1.2,cue('r1',0)-.3,1.)
    if ti>.02: tx(d,W/2,250,'More Than One Ruler',64,INK,ti,'ma',RG); ln(d,[(W/2-150,338),(W/2+150,338)],GOLD,ti,2.5); tx(d,W/2,354,'a short film about patience, and who is measuring it',27,SOFT,ti,'ma')
    arr,pos,hot,prog=state(HIST,SW,T,t); la=ramp(t,cue('r1',0)-.4,cue('r1',0)+1.2)*a
    k=ramp(t,cue('r2',0)-1.2,cue('r2',0)+.6)                                   # boards arrive
    her=win(t,cue('r2',1)-.3,CE('r2',1)+.4); his=win(t,cue('r2',2)-.3,CE('r2',2)+.4); both=ramp(t,cue('r2',3)-.3,cue('r2',3)+.5)
    arcs(d,arr,la*k*(.16+.55*her+.10*both)) if not hot else arcs(d,HIST[min(len(HIST)-1,int(prog))],la*k*(.16+.55*her+.10*both))
    line(d,arr,pos,hot,la,marks=ramp(t,cue('r1',1)+.2,cue('r1',1)+1.)*(1-.55*her))
    tx(d,48,56,'A line of children sorts itself by height.',33,INK,la*(1-k)**4,'ls'); tx(d,48,92,'One rule: two neighbours in the wrong order may swap.',25,SOFT,la*ramp(t,cue('r1',1),cue('r1',1)+.8)*(1-k)**4,'ls')
    tx(d,X0-26,BASEY+62,'red marks: neighbours in the wrong order',21,WARM,la*ramp(t,cue('r1',1)+.6,cue('r1',1)+1.4)*(1-.5*her),'ls')
    tx(d,X0-26,BASEY+62+28,'green arcs: every pair in the wrong order, near or far',21,VIR,la*k*ramp(t,cue('r2',1),cue('r2',1)+.8),'ls')
    tx(d,48,56,'Two people keep score.',33,INK,la*k**4,'ls'); tx(d,48,92,'swaps so far: %d'%int(prog),25,DGOLD,la*k**4,'ls',NUM)
    bp=max(0.,prog)
    board(d,838,96,394,150,'Hers · every wrong pair',TR[str(N-1)],bp,VIR,la*k*(.45+.55*max(her,both,1-his)),hl=her)
    board(d,838,346,394,150,'His · wrong neighbours only',TR['1'],bp,INK,la*k*(.45+.55*max(his,both,1-her)),hl=his)
    tx(d,838,556,'Same children, same swaps.',26,DGOLD,la*both,'ls')
    return fin(im)
def sc_paper(t):
    im=canvas(); d=D(im); a=win(t,cue('r3',0)-.7,cue('r4',0)-.5,.7); p=1-ramp(t,cue('r3',1)-.9,cue('r3',1)-.2); q=ramp(t,cue('r3',1)-.3,cue('r3',1)+.5)
    # the paper, as a card
    ca=a*p; rect(d,150,96,1130,300,(250,246,234),ca,3,HAIR,1.6)
    tx(d,W/2,120,'Classical sorting algorithms as a model of morphogenesis',35,INK,ca,'ma',RG); tx(d,W/2,172,'T. Zhang, A. Goldstein and M. Levin',27,SOFT,ca,'ma'); tx(d,W/2,212,'Adaptive Behavior 33(1), 2025',24,SOFT,ca,'ma')
    u=ramp(t,cue('r3',0)+5.5,cue('r3',0)+7.5); tx(d,W/2,254,'“delayed gratification”',30,WARM,ca*u,'ma')
    # their kind of trace: the second ruler on our line
    tr=TR['1']; n=len(tr)-1; pr=n*ramp(t,cue('r3',0)+2.,CE('r3',0)-1.)
    board(d,330,372,620,150,'the second ruler: wrong neighbours only',tr,pr,INK,ca,foot=pr>n*.6)
    # sixteen hundred runs
    qa=a*q; gx,gy,cs=92,112,10.6; nfill=int(1600*ramp(t,cue('r3',1)+1.2,cue('r3',1)+6.5))
    if qa>.02:
        for i in range(1600):
            r,c=divmod(i,50); x=gx+c*cs; y=gy+r*cs*1.28; on=i<nfill; rect(d,x,y,x+cs-2.4,y+cs*1.28-2.4,VIR if on else HAIR,qa*(1. if on else .55))
        tx(d,gx,gy-14,'1,600 fresh runs of the published code',25,INK,qa,'ls')
        z=ramp(t,cue('r3',1)+6.,cue('r3',1)+7.)
        tx(d,700,150,'Steps back on the first ruler',27,VIR,qa,'la'); tx(d,700,190,'none',84,VIR,qa*z,'la',RG); tx(d,700,290,'in every one of them',27,VIR,qa*z,'la')
        tx(d,700,372,'Steps back on the second ruler',27,INK,qa,'la'); tx(d,700,408,'in every run',40,WARM,qa*z,'la',RG)
        note(d,'our check: plan fixed and timestamped before any run',qa)
    cite(d,'Zhang, Goldstein & Levin, Adaptive Behavior, 2025',ca)
    return fin(im)
PUB=[.24,.29,.32,.37]; TXB=[.083,.130,.178,.211]
def sc_glue(t):
    im=canvas(); d=D(im); a=win(t,cue('r4',0)-.5,cue('r5',0)-.5,.6)
    g=ramp(t,cue('r4',1)-.4,cue('r4',1)+.5); arr,pos,hot,prog=state(GH,GS,GT,t) if g>0 else (GH[0],{v:(float(i),0.) for i,v in enumerate(GH[0])},set(),0.)
    line(d,arr,pos,hot,a,glue=GA if g>.5 else ())
    tx(d,48,56,'Freeze some in place.',33,INK,a,'ls'); tx(d,48,92,'gold: glued to the floor',25,DGOLD,a*g,'ls')
    s3=ramp(t,cue('r4',2)-.2,cue('r4',2)+.6); cuts=[-0.5]+[x for x in GA]+[N-.5]
    for i in range(len(cuts)-1):                                                # the short pieces
        lo=cuts[i]+(1 if i else .5) -.5+(.5 if i else 0); hi=cuts[i+1]-(.5 if i<len(cuts)-2 else 0)-.5+(0 if i<len(cuts)-2 else .5)
        xa=X0+(cuts[i]+ (1 if i else .5))*DX-18; xb=X0+(cuts[i+1]-(1 if i<len(cuts)-2 else .5))*DX+18; y=BASEY+46
        ln(d,[(xa,y-8),(xa,y),(xb,y),(xb,y-8)],DGOLD,a*s3,2.4)
    tx(d,X0-26,BASEY+62+10,'four short lines, each sorting alone',22,DGOLD,a*s3,'ls')
    # the chart
    c=ramp(t,cue('r4',1)+.2,cue('r4',1)+1.); cx,cy,cw,chh=868,130,340,330; rect(d,cx-58,cy-44,cx+cw+26,cy+chh+62,(250,246,234),a*c,3,HAIR,1.4)
    X=lambda k: cx+18+(cw-36)*k/3; Y=lambda v: cy+chh-chh*v/.42
    tx(d,cx-44,cy-36,'the patience score, by number glued',22,INK,a*c,'la')
    for v in (0,.1,.2,.3,.4): ln(d,[(cx,Y(v)),(cx+cw,Y(v))],HAIR,a*c,1); tx(d,cx-8,Y(v),'%.1f'%v,17,SOFT,a*c,'rm',NUM)
    for k in range(4): tx(d,X(k),cy+chh+8,str(k),18,SOFT,a*c,'ma',NUM)
    tx(d,cx+cw/2,cy+chh+32,'children glued',19,SOFT,a*c,'ma')
    u1=ramp(t,cue('r4',1)+1.,cue('r4',1)+3.2); u2=ramp(t,cue('r4',1)+4.6,cue('r4',1)+7.)
    def series(vals,u,col,lab,dy):
        if u<=0: return
        pts=[(X(k),Y(v)) for k,v in enumerate(vals)]; L_=3*u; out=[pts[0]]
        for k in range(1,4):
            if L_>=k: out.append(pts[k])
            elif L_>k-1: f=L_-(k-1); out.append((lerp(pts[k-1][0],pts[k][0],f),lerp(pts[k-1][1],pts[k][1],f)))
        ln(d,out,col,a*c,4)
        for k,pt in enumerate(pts):
            if L_>=k-.02: dot(d,pt[0],pt[1],6.5,col,a*c)
        tx(d,X(3)+2,Y(vals[3])+dy,lab,20,col,a*c*ramp(u,.8,1.),'rs')
    series(PUB,u1,INK,'the paper’s cells, as published',-16); series(TXB,u2,DGOLD,'plainest textbook sort, our runs',-16)
    tx(d,cx+cw/2,cy+chh-22,'same slope: +0.043 per glued child',20,WARM,a*c*ramp(t,cue('r4',1)+7.2,cue('r4',1)+8.),'ms')
    cite(d,'published values: Zhang, Goldstein & Levin, 2025 · textbook runs: our pre-registered check',a*c)
    return fin(im)
BK=M['back_by_k']
def sc_sweep(t):
    im=canvas(); d=D(im); a=win(t,cue('r5',0)-.5,cue('r6',0)-.5,.6); c0=cue('r5',0)
    kf=1+14*ramp(t,c0+1.6,CE('r5',0)+1.4)**1.0; k=int(kf); arr=HIST[0]; pos={v:(float(i),0.) for i,v in enumerate(arr)}
    arcs(d,arr,a*.8,k=k); line(d,arr,pos,set(),a,marks=0)
    xa=X0-14; xb=X0+k*DX+14+(kf-k)*DX; ruler(d,xa,xb,BASEY+18,a,22,ticks=max(4,int(4*kf)))
    tx(d,48,56,'Every ruler in between',33,INK,a,'ls'); tx(d,48,92,'counting wrong pairs up to %d apart'%k if k<15 else 'counting every wrong pair',25,VIR,a,'ls')
    cx,cy,cw,chh=868,150,340,300; rect(d,cx-58,cy-64,cx+cw+26,cy+chh+62,(250,246,234),a,3,HAIR,1.4); tx(d,cx-44,cy-56,'steps back in one sort, on average',22,INK,a,'la')
    for v in (0,5,10): y=cy+chh-chh*v/15; ln(d,[(cx,y),(cx+cw,y)],HAIR,a,1); tx(d,cx-8,y,str(v),17,SOFT,a,'rm',NUM)
    bw=cw/15
    for i in range(15):
        if i+1<=k: h_=chh*BK[i]/15; x=cx+i*bw; rect(d,x+3,cy+chh-max(h_,1.5),x+bw-3,cy+chh,WARM if BK[i]>0 else VIR,a)
        if i in (0,3,7,14): tx(d,cx+(i+.5)*bw,cy+chh+8,str(i+1),19,SOFT,a,'ma')
    tx(d,cx+cw/2,cy+chh+32,'how far apart the ruler looks',19,SOFT,a,'ma')
    note(d,'illustration: our own simulation, %s lines of sixteen'%format(M['runs'],','),a)
    return fin(im)
def mini(d,cx,y,a,arr,s=.42):
    dx=DX*s; x0=cx-dx*(N-1)/2; line(d,arr,{v:(float(i),0.) for i,v in enumerate(arr)},set(),a,x0=x0,dx=dx,y=y,s=s,marks=0)
def sc_pair(t):
    im=canvas(); d=D(im); a=win(t,cue('r6',0)-.5,cue('r7',0)-.6,.6); two=1-ramp(t,cue('r6',2)-.9,cue('r6',2)-.2); three=ramp(t,cue('r6',2)-.3,cue('r6',2)+.5)
    A=a*two; c0=cue('r6',0); y=330
    tx(d,W/2,60,'Where does the patience live?',40,INK,A,'ma',RG)
    u1=ramp(t,c0+2.2,c0+3.0); u2=ramp(t,c0+4.0,c0+4.8); u3=ramp(t,c0+6.0,c0+7.0)
    mini(d,240,y+70,A*(.35+.65*u1),HIST[18]); tx(d,240,y+92,'the children',27,INK,A*u1,'ma')
    ruler(d,900,1180,y+20,A*u2,26); tx(d,1040,y+92,'the ruler',27,DGOLD,A*u2,'ma')
    tr=TR['1']; n=len(tr)-1; bx,bw=500,290
    if A*u3>.02:
        d.ellipse([(bx-34)*Q,(y-118)*Q,(bx+bw+34)*Q,(y+78)*Q],outline=GOLD+(A_(A*u3),),width=int(3*Q))
        pts=[(bx+bw*i/n,y+34-104*tr[i]/max(tr)) for i in range(n+1)]
        for i in range(1,len(pts)): ln(d,[pts[i-1],(pts[i][0],pts[i-1][1]),pts[i]],WARM if tr[i]>tr[i-1] else INK,A*u3,3.4 if tr[i]>tr[i-1] else 2.2)
        tx(d,bx+bw/2,y+92,'the pair',27,WARM,A*u3,'ma')
    c1=cue('r6',1); f1=ramp(t,c1,c1+.7); f2=ramp(t,c1+3.6,c1+4.3); f3=ramp(t,c1+5.6,c1+6.4)
    tx(d,240,y+132,'found',34,VIR,A*f1,'ma',RG); tx(d,1040,y+132,'made',34,DGOLD,A*f2,'ma',RG); tx(d,bx+bw/2,y+132,'found, through something made',30,WARM,A*f3,'ma',RG)
    # three rulers, two questions
    B=a*three; c2=cue('r6',2)
    if B>.02:
        tx(d,W/2,56,'Change the ruler. What is still there?',38,INK,B,'ma',RG)
        rows=[('wrong neighbours',1.5,True),('every wrong pair',7.5,False),('how far each child is from their place',5,False)]; colx=(770,1040); y0=250
        tx(d,colx[0],y0-78,'the line ends\nin order',25,VIR,B,'ma'); tx(d,colx[1],y0-78,'the line shows\npatience',25,WARM,B,'ma')
        e1=ramp(t,c2+4.6,c2+5.6); e2=ramp(t,c2+7.6,c2+8.4)
        for r,(lab,wd,pat) in enumerate(rows):
            yy=y0+r*92; ruler(d,120,120+60+wd*24,yy-12,B,24,ticks=max(4,int(wd*3))); tx(d,400,yy,lab,25,INK,B,'lm')
            ln(d,[(100,yy+44),(1180,yy+44)],HAIR,B,1)
            tx(d,colx[0],yy,'yes',34,VIR,B*ramp(e1,r*.25,r*.25+.4),'mm',RG)
            tx(d,colx[1],yy,'yes' if pat else 'no',34,WARM if pat else SOFT,B*ramp(e2,r*.25,r*.25+.4),'mm',RG)
        note(d,'three rulers, tested on the published code in our check',B*e2)
    return fin(im)
_PL=None
def sc_blake(t):
    global _PL
    im=canvas(); a=ramp(t,cue('r7',0)-.6,cue('r7',0)+.5)
    if _PL is None:
        p=Image.open('/home/user/care/blake-images/urizen_ancient_of_days.jpg').convert('RGB'); w,h=p.size; _PL=p.crop((int(w*.04),int(h*.03),int(w*.96),int(h*.97)))
    hg=440*Q; pw=int(_PL.width*hg/_PL.height); x,y=150*Q,70*Q
    lay=Image.new('RGBA',im.size,(0,0,0,0)); sh=Image.new('RGBA',im.size,(0,0,0,0)); ImageDraw.Draw(sh).rectangle([x-8,y,x+pw+44,y+hg+52],fill=(40,28,14,100)); lay=Image.alpha_composite(lay,sh.filter(ImageFilter.GaussianBlur(22)))
    ld=ImageDraw.Draw(lay); ld.rectangle([x-30,y-30,x+pw+30,y+hg+30],fill=(58,42,26,255)); ld.rectangle([x-18,y-18,x+pw+18,y+hg+18],fill=(246,240,226,255)); lay.paste(_PL.resize((pw,hg),Image.LANCZOS),(x,y))
    lay.putalpha(lay.getchannel('A').point(lambda v: int(v*a))); im=Image.alpha_composite(im.convert('RGBA'),lay).convert('RGB'); d=D(im)
    q=ramp(t,cue('r7',0)+4.2,cue('r7',0)+5.4); rx=150+pw/Q+90
    tx(d,rx,180,'May God us keep\nFrom Single vision & Newtons sleep',38,INK,a*q,'la'); ln(d,[(rx,290),(rx+120,290)],GOLD,a*q,2.5); tx(d,rx,304,'William Blake, letter to Thomas Butts, 1802',23,SOFT,a*q,'la')
    e=ramp(t,cue('r7',1)-.2,cue('r7',1)+.8)
    for r in range(3): ruler(d,rx,rx+lerp(120,180+r*110,e),372+r*40,a*e,22,ticks=8+r*6)
    tx(d,rx,500,'Bring more than one ruler.',40,INK,a*e,'la',RG)
    tx(d,150-15,70+440+24,'William Blake, “The Ancient of Days”, Europe a Prophecy, 1794.\nLibrary of Congress, Rosenwald Collection.',16,SOFT,a,'la')
    cr=ramp(t,CE('r7',1)+1.,CE('r7',1)+2.); tx(d,rx,560,'After a note by Alexander Sabine on the self-sorting arrays\nof Zhang, Goldstein and Levin (2025).',19,SOFT,a*cr,'la')
    return fin(im)
def programme(t):
    if t<cue('r3',0)-.7: return sc_line(t)
    if t<cue('r4',0)-.5: return sc_paper(t)
    if t<cue('r5',0)-.5: return sc_glue(t)
    if t<cue('r6',0)-.5: return sc_sweep(t)
    if t<cue('r7',0)-.6: return sc_pair(t)
    return sc_blake(t)
def one(args):
    i,t,out=args; programme(t).save(f'{out}/{i:05d}.jpg',quality=93)
if __name__=='__main__':
    a=float(sys.argv[1]); b=float(sys.argv[2]); out=S+'/frames'; os.makedirs(out,exist_ok=True); jobs=[(i,i/FPS,out) for i in range(int(a*FPS),int(min(b,TOTAL)*FPS))]
    with Pool(os.cpu_count()) as p: p.map(one,jobs,chunksize=8)
