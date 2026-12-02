# "The Wall and the Beach". Usage: film6.py <t0> <t1>. Line, traces and ruler sweep are read from maths.json (our own simulation); study figures are from the DG ruler note.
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
M=json.load(open(S+'/maths.json'))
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

NIGHT=(18,24,38); PALE=(241,223,174); SEA=(60,128,132); SAND=(236,214,160)
_PH=None
def photo(zoom=1.,cx=.5,cy=.5,warm=0.,grey=0.):
    """The owner's photograph (children softened), cropped to the screen's shape; zoom about a point given as a fraction of the frame."""
    global _PH
    if _PH is None: _PH=Image.open(S+'/wall-soft.jpg').convert('RGB').crop((0,180,1436,988))
    w,h=_PH.size; vw=w/zoom; vh=h/zoom; x0=min(max(cx*w-vw/2,0),w-vw); y0=min(max(cy*h-vh/2,0),h-vh)
    im=_PH.transform((W*Q,H*Q),Image.EXTENT,(x0,y0,x0+vw,y0+vh),Image.BICUBIC)
    if grey>0 or warm>0:
        a=np.asarray(im,np.float32); g=a.mean(2,keepdims=True); a=a+(g-a)*grey; a=a*(1-warm)+a*np.array([1.10,1.0,.84],np.float32)*warm; im=Image.fromarray(np.clip(a,0,255).astype(np.uint8))
    return im,(x0,y0,vw,vh)
def P(pt,view):
    """A point given in the photograph's own pixels, as a place on the screen."""
    x0,y0,vw,vh=view; return ((pt[0]-x0)/vw*W,(pt[1]-180-y0)/vh*H)
def tab(d,x,y,s,size=26,a=1.,col=INK,f=IT,anchor='la',pad=11):
    if a<=.02: return
    b=d.textbbox((x*Q,y*Q),s,font=f(size*Q),anchor=anchor,spacing=6*Q); p=pad*Q
    d.rectangle([b[0]-p+3*Q,b[1]-p+4*Q,b[2]+p+3*Q,b[3]+p+4*Q],fill=(20,14,8,int(60*a))); d.rectangle([b[0]-p,b[1]-p,b[2]+p,b[3]+p],fill=PAPER+(int(244*a),)); d.rectangle([b[0]-p,b[3]+p-3*Q,b[2]+p,b[3]+p],fill=GOLD+(A_(a),))
    d.multiline_text((x*Q,y*Q),s,font=f(size*Q),fill=col+(A_(a),),anchor=anchor,spacing=6*Q)
def arrow(d,p,q,col,a=1.,w=3.5,u=1.,head=13):
    if a<=.02 or u<=0: return
    p=np.array(p,float); q=np.array(q,float); e=p+(q-p)*min(1.,u); v=q-p; v/=max(1e-6,np.linalg.norm(v)); pv=np.array([-v[1],v[0]]); ln(d,[tuple(p),tuple(e-v*head*.5)],col,a,w)
    pg(d,[tuple(e),tuple(e-v*head+pv*head*.5),tuple(e-v*head-pv*head*.5)],col,a)
DOTS=[(968,338),(1016,392),(1086,366),(1104,452),(1190,506),(1052,528),(1256,566)]      # seven moments, placed on the sand of the photograph
ORD_A=[0,1,2,3,5,4,6]; ORD_B=[2,0,1,5,3,6,4]
def spark(d,x,y,r,a=1.,col=GOLD):
    if a<=.02: return
    dot(d,x,y,r*2.6,col,a*.22); dot(d,x,y,r*1.5,col,a*.5); dot(d,x,y,r,(255,246,214),a)
def thread(d,pts,u,col,a=1.,w=3):
    if a<=.02 or u<=0 or len(pts)<2: return
    L_=(len(pts)-1)*min(1.,u); out=[pts[0]]
    for k in range(1,len(pts)):
        if L_>=k: out.append(pts[k])
        elif L_>k-1: f=L_-(k-1); out.append((lerp(pts[k-1][0],pts[k][0],f),lerp(pts[k-1][1],pts[k][1],f)))
    ln(d,out,col,a,w)
def kid(d,x,y,s,col,a=1.,lean=0.):
    if a<=.02: return
    dot(d,x+2,y+2,s*.34,(60,50,30),a*.12); body=[(x-s*.26,y),(x-s*.30+lean*4,y-s*.52),(x-s*.16+lean*7,y-s*.70),(x+s*.16+lean*7,y-s*.70),(x+s*.30+lean*4,y-s*.52),(x+s*.26,y)]
    pg(d,body,col,a); dot(d,x+lean*9,y-s*.88,s*.19,col,a); dot(d,x+lean*9-s*.05,y-s*.93,s*.07,tuple(min(255,int(c+(255-c)*.4)) for c in col),a*.6)
KC=[(60,104,204),(200,72,44),(13,122,112),(176,128,20),(90,96,110),(150,70,120)]
# ---------------- scenes ----------------
def sc_title(t):
    im=canvas(); d=D(im); a=win(t,.8,cue('w1',0)-.5,.9); tx(d,W/2,236,'The Wall and the Beach',66,INK,a,'ma',RG); ln(d,[(W/2-150,326),(W/2+150,326)],GOLD,a,2.5); tx(d,W/2,342,'on doing, remembering and dreaming',28,SOFT,a,'ma'); return fin(im)
def sc_wall1(t):
    c0=cue('w1',0); u=ramp(t,c0-.6,cue('w2',0)); im,v=photo(1.+.07*u,.56,.5); d=D(im)
    tab(d,44,54,'looking on',30,ramp(t,cue('w1',1)-.2,cue('w1',1)+.6)); tab(d,44,112,'all of it at once, and out of reach',22,ramp(t,cue('w1',1)+2.6,cue('w1',1)+3.4),SOFT)
    f=1-ramp(t,c0-.6,c0+.5)
    if f>.01: d.rectangle([0,0,W*Q,H*Q],fill=PAPER+(A_(f),))
    return fin(im)
KICKS=None
def beach_model():
    """The game on the sand, worked out once: a ball passed between six children, with a spark left at each kick."""
    global KICKS
    if KICKS is None:
        r=np.random.default_rng(4); t0=cue('w2',0)+.6; t1=cue('w3',0)-.9; ks=[]; who=0; t=t0+.7
        while t<t1-1.2: nxt=int((who+r.integers(1,5))%6); dur=float(r.uniform(.95,1.45)); ks.append((t,who,nxt,dur)); who=nxt; t+=dur
        KICKS=ks
    return KICKS
def kx(i,t): return 170+i*178+10*np.sin(t*1.3+i*2.1)
def sc_beach(t):
    im=canvas(); d=D(im); c0=cue('w2',0); a=ramp(t,c0-.5,c0+.5)*(1-ramp(t,cue('w3',0)-1.1,cue('w3',0)-.4)); hz=232; gy=470
    pg(d,[(0,0),(W,0),(W,hz),(0,hz)],(232,238,236),a*.9)
    for k in range(7):                                                     # the sea: bands that slide and swell
        y=hz+8+k*20; pts=[(x,y+5*np.sin(x*.012+t*(1.1+.12*k)+k*1.7)+2.5*np.sin(x*.031-t*1.7+k)) for x in range(0,W+20,20)]; pg(d,pts+[(W,y+34),(0,y+34)],tuple(int(lerp(c,p,.18*k)) for c,p in zip(SEA,(214,232,226))),a*.92)
    sy=hz+150; shore=[(x,sy+7*np.sin(x*.008+t*.9)+4*np.sin(x*.021-t*1.3)) for x in range(0,W+20,20)]; pg(d,shore+[(W,600),(0,600)],SAND,a); ln(d,shore,(255,253,244),a*.9,3)
    ks=beach_model(); bx,by=kx(0,t),gy-14; sparks=[]
    for (tk,i,j,dur) in ks:
        if t>=tk: sparks.append((kx(i,tk)+24,gy+10+12*((i*37)%5-2),t-tk))
        if tk<=t<tk+dur: u=(t-tk)/dur; bx=lerp(kx(i,tk)+20,kx(j,tk+dur)-20,u); by=gy-14-150*4*u*(1-u)*min(1.,abs(j-i)/2.2+.35)
        elif t>=tk+dur: bx,by=kx(j,t)-20,gy-14
    for (x,y,age) in sparks: spark(d,x,y,5.5,a*(.55+.45*np.exp(-age*.6)))
    for i in range(6):
        act=max([np.exp(-abs(t-tk)*5) for (tk,ii,jj,du) in ks if ii==i]+[0]); kid(d,kx(i,t),gy+6*np.sin(i*1.7),96+8*((i*5)%3),KC[i],a,lean=.5*act+.12*np.sin(t*2+i))
    dot(d,bx+3,gy+4,11,(60,50,30),a*.13*max(.3,1-(gy-by)/170)); dot(d,bx,by,13,(250,246,238),a); d.ellipse([(bx-13)*Q,(by-13)*Q,(bx+13)*Q,(by+13)*Q],outline=INK+(A_(a),),width=int(2*Q)); dot(d,bx-4,by-4,4,WARM,a)
    tab(d,44,54,'in it',30,a*ramp(t,cue('w2',1)-.2,cue('w2',1)+.6)); tab(d,44,112,'no view of the whole, and everything within reach',22,a*ramp(t,cue('w2',1)+5.4,cue('w2',1)+6.2),SOFT)
    return fin(im)
def house(d,x,y,a,inside,t):
    """A small house in section. Inside: a room, a person, a chair that moves. Outside: the whole shape, and the chair out of reach."""
    if a<=.02: return
    w,h=210,120; col=INK
    if inside:
        d.rectangle([x*Q,y*Q,(x+w)*Q,(y+h)*Q],fill=(250,246,234,A_(a)),outline=col+(A_(a),),width=int(2.4*Q)); cxp=x+70+46*np.sin(t*1.5)
        pg(d,[(cxp,y+h-4),(cxp,y+h-34),(cxp+6,y+h-34),(cxp+6,y+h-58),(cxp+12,y+h-58),(cxp+12,y+h-34),(cxp+30,y+h-34),(cxp+30,y+h-4),(cxp+24,y+h-4),(cxp+24,y+h-26),(cxp+6,y+h-26),(cxp+6,y+h-4)],DGOLD,a)
        kid(d,cxp-34,y+h-4,74,(60,104,204),a,lean=.25)
    else:
        pg(d,[(x,y),(x+w,y),(x+w,y+h),(x,y+h)],(232,226,208),a); pg(d,[(x-16,y),(x+w/2,y-70),(x+w+16,y)],WARM,a*.9); ln(d,[(x,y),(x+w,y),(x+w,y+h),(x,y+h),(x,y)],col,a,2.4); ln(d,[(x-16,y),(x+w/2,y-70),(x+w+16,y)],col,a,2.4)
        d.rectangle([(x+34)*Q,(y+34)*Q,(x+88)*Q,(y+84)*Q],fill=(214,226,232,A_(a)),outline=col+(A_(a),),width=int(2*Q)); cxp=x+46; pg(d,[(cxp,y+82),(cxp,y+66),(cxp+3,y+66),(cxp+3,y+52),(cxp+7,y+52),(cxp+7,y+66),(cxp+18,y+66),(cxp+18,y+82)],DGOLD,a*.45)
        d.rectangle([(x+128)*Q,(y+52)*Q,(x+166)*Q,(y+h)*Q],fill=(120,84,50,A_(a)),outline=col+(A_(a),),width=int(2*Q)); kid(d,x+w+62,y+h,74,(60,104,204),a)
def sc_wall2(t):
    c=[cue('w3',i) for i in range(5)]; u=ramp(t,c[0]-.6,cue('w4',0)); im,v=photo(1.12+.10*u,.74,.46,grey=.35*ramp(t,c[0],c[0]+3)); d=D(im); a=1-ramp(t,cue('w4',0)-1.1,cue('w4',0)-.4)
    pts=[P(p,v) for p in DOTS]
    for k,p in enumerate(pts): spark(d,p[0],p[1],6.5,a*ramp(t,c[1]+.3+k*.3,c[1]+.7+k*.3))
    tab(d,44,54,'looking back',30,a*ramp(t,c[0]+2.6,c[0]+3.4))
    # time runs on; the day is behind, and seen from outside
    g=a*win(t,c[1]+2.0,c[2]-.2,.6)
    if g>.02:
        y=556; d.rectangle([40*Q,(y-44)*Q,1240*Q,(y+30)*Q],fill=PAPER+(int(236*g),)); arrow(d,(70,y),(1200,y),INK,g,3,ramp(t,c[1]+2.2,c[1]+4.2)); tx(d,1206,y-30,'time',22,SOFT,g,'rs')
        ln(d,[(300,y-10),(300,y+10)],DGOLD,g,3); ln(d,[(640,y-10),(640,y+10)],DGOLD,g,3); ln(d,[(300,y),(640,y)],GOLD,g,7); tx(d,470,y-34,'the day on the beach',22,DGOLD,g,'ma')
        k=ramp(t,c[1]+5.0,c[1]+5.8); dot(d,1010,y,8,WARM,g*k); tx(d,1010,y-34,'now, on the wall',22,WARM,g*k,'ma')
    # the house
    hk=a*win(t,c[2]-.2,c[3]-.3,.6)
    if hk>.02:
        d.rectangle([44*Q,150*Q,790*Q,470*Q],fill=PAPER+(int(248*hk),)); d.rectangle([44*Q,466*Q,790*Q,470*Q],fill=GOLD+(A_(hk),)); o=ramp(t,c[2]+.2,c[2]+1.2); n_=ramp(t,CE('w3',2)-2.6,CE('w3',2)-1.8)
        house(d,84,270,hk*(1-.0*o),True,t); tx(d,189,410,'inside: you can move the chair',21,VIR,hk,'ma'); tx(d,189,436,'you cannot see the house',21,SOFT,hk,'ma')
        house(d,440,270,hk*o,False,t); tx(d,580,410,'outside: you can see its whole shape',21,WARM,hk*o,'ma'); tx(d,580,436,'you cannot move the chair',21,SOFT,hk*n_,'ma')
    # the lid of the puzzle box
    lk=a*ramp(t,c[3]-.1,c[3]+.6); ua=ramp(t,c[3]+.4,c[3]+3.0); thread(d,[pts[k] for k in ORD_A],ua,GOLD,lk*.95,3.4)
    if lk>.02:
        xs=[p[0] for p in pts]; ys=[p[1] for p in pts]; x0,x1,y0,y1=min(xs)-34,max(xs)+34,min(ys)-34,max(ys)+34; f=ramp(t,c[3]+3.0,c[3]+4.2)*(1-ramp(t,c[4]-.5,c[4]))
        d.rectangle([x0*Q,y0*Q,x1*Q,y1*Q],outline=PAPER+(A_(lk*f),),width=int(4*Q)); tab(d,x0,y1+16,'the picture on the lid',21,lk*f,INK)
        pk=lk*ramp(t,CE('w3',3)-4.2,CE('w3',3)-3.4)*(1-ramp(t,c[4]-.5,c[4]))
        if pk>.02: d.rectangle([44*Q,330*Q,330*Q,500*Q],fill=(30,34,44,int(238*pk))); spark(d,187,400,9,pk); tx(d,187,452,'inside the day: only the next piece',20,PALE,pk,'ma')
    k=ramp(t,c[4]-.2,c[4]+.6)*a
    if k>.02:
        x0,y0=44,150; d.rectangle([x0*Q,y0*Q,(x0+520)*Q,(y0+214)*Q],fill=PAPER+(int(248*k),)); d.rectangle([x0*Q,(y0+210)*Q,(x0+520)*Q,(y0+214)*Q],fill=GOLD+(A_(k),))
        q1=ramp(t,c[4]+3.,c[4]+3.8); q2=ramp(t,c[4]+5.6,c[4]+6.4)
        tx(d,x0+26,y0+26,'understood backwards',34,VIR,k*q1,'la',RG); arrow(d,(x0+478,y0+92),(x0+30,y0+92),VIR,k*q1,3.5,ramp(t,c[4]+3.2,c[4]+4.4))
        tx(d,x0+26,y0+108,'lived forwards',34,WARM,k*q2,'la',RG); arrow(d,(x0+30,y0+172),(x0+478,y0+172),WARM,k*q2,3.5,ramp(t,c[4]+5.8,c[4]+7.))
        tx(d,x0+26,y0+184,'Kierkegaard, Journals, 1843',18,SOFT,k,'la')
    sa=a*win(t,c[3]+3.2,c[4]-.4,.6)
    if sa>.02: tab(d,W-44,54,'memory is rebuilt, not replayed · Schacter & Addis, 2007',19,sa,SOFT,anchor='ra')
    return fin(im)
PS=M['passes']; LX=lambda p: np.log(p)/np.log(4000)
def chart(d,x,y,w,h,a,dark=False):
    ink=PALE if dark else INK; soft=(150,160,170) if dark else SOFT; hair=(60,70,88) if dark else HAIR
    X=lambda p: x+w*LX(p); Y=lambda e: y+h-h*min(e,1.5)/1.5
    ln(d,[(x,y),(x,y+h),(x+w,y+h)],ink,a*.7,1.6)
    for p in (1,10,100,1000,4000): ln(d,[(X(p),y+h),(X(p),y+h+6)],ink,a*.7,1.4); tx(d,X(p),y+h+10,format(p,','),17,soft,a,'ma',NUM)
    tx(d,x+w/2,y+h+36,'times it has gone over its own day',20,soft,a,'ma'); tx(d,x-12,y-8,'mistakes',20,soft,a,'rs')
    ln(d,[(x,Y(1.)),(x+w,Y(1.))],soft,a*.8,1.2); tx(d,x+w*.40,Y(1.)-6,'knowing nothing',18,soft,a,'ms')
    return X,Y
def curve(d,X,Y,vals,u,col,a,w=4.2):
    n=max(2,int(len(PS)*u)); ln(d,[(X(PS[i]),Y(vals[i])) for i in range(n)],col,a,w)
    return X(PS[n-1]),Y(vals[n-1])
def sc_trap(t):
    im=canvas(); d=D(im); c=[cue('w4',i) for i in range(4)]; a=ramp(t,c[0]-.5,c[0]+.5)*(1-ramp(t,cue('w5',0)-1.1,cue('w5',0)-.4)); r_=ramp(t,c[3]-.5,c[3]+.3); a1=a*(1-r_)
    tx(d,48,56,'Rehearsing one day, over and over',33,INK,a1,'ls')
    px,py,pw,ph=60,150,330,330
    if a1>.02:
        d.rectangle([px*Q,py*Q,(px+pw)*Q,(py+ph)*Q],fill=(250,246,234,A_(a1)),outline=HAIR+(A_(a1),),width=int(1.4*Q))
        pts=[(px+30+(p[0]-950)*.86,py+40+(p[1]-330)*1.02) for p in DOTS]; lap=((t-c[0])*.42)%1; n_=int((t-c[0])*.42)
        thread(d,[pts[k] for k in ORD_A],1.,GOLD,a1*.35,2.4); thread(d,[pts[k] for k in ORD_A],lap,DGOLD,a1,4)
        for p in pts: spark(d,p[0],p[1],5.5,a1)
        tx(d,px,py+ph+12,'the same join, every time',21,SOFT,a1,'la'); tx(d,px+pw,py+ph+12,'%d times'%max(0,n_),21,DGOLD,a1*ramp(t,c[0]+2,c[0]+3),'ra',NUM)
        X,Y=chart(d,520,150,690,330,a1); u=ramp(t,c[1]-.2,c[1]+6.5)
        if u>0:
            ex,ey=curve(d,X,Y,M['awake']['seen'],u,VIR,a1); tx(d,ex+10 if ex<1090 else ex-10,ey-16,'on the day you have',20,VIR,a1*ramp(u,.25,.4),'ls' if ex<1090 else 'rs')
            ex,ey=curve(d,X,Y,M['awake']['new'],u,WARM,a1); tx(d,ex-10,ey-14,'on a new day',20,WARM,a1*ramp(u,.5,.65),'rs')
        y_=a1*ramp(t,c[1]+7.2,c[1]+8.); tx(d,865,172,'very good at being who you were yesterday',25,WARM,y_,'ma')
        g=ramp(t,c[2]+.2,c[2]+1.)*a1
        if g>.02: d.rectangle([520*Q,150*Q,1210*Q,356*Q],fill=PAPER+(int(252*g),)); tx(d,865,186,'When a measure becomes a target,\nit ceases to be a good measure.',33,INK,g,'ma',RG); tx(d,865,296,'Marilyn Strathern, 1997, after Charles Goodhart, 1975',19,SOFT,g,'ma')
        note(d,'illustration: our own simulation',a1*ramp(t,c[1],c[1]+.8))
    # the ruler itself has changed: the same wall, a child who grows, and the measure they carry
    a2=a*r_
    if a2>.02:
        tx(d,48,56,'How the world looked',33,INK,a2,'ls'); gr=ez(ramp(t,c[3]+1.0,CE('w4',3)-2.2)); gy=470; ln(d,[(120,gy),(1160,gy)],INK,a2*.5,1.6)
        pg(d,[(560,gy),(560,gy-150),(900,gy-150),(900,gy)],(214,206,190),a2); ln(d,[(560,gy),(560,gy-150),(900,gy-150),(900,gy)],INK,a2,2.2)
        for k in range(1,6): ln(d,[(560,gy-25*k),(900,gy-25*k)],(150,144,130),a2*.6,1)
        hs=lerp(96,236,gr); kid(d,430,gy,hs,(60,104,204),a2)
        ux=lerp(26,64,gr); x=960; rect(d,x-6,gy-320,x+28,gy,GOLD,a2,2,DGOLD,1.4)                       # the ruler: its unit is the child's own hand-span
        k=0
        while k*ux<=320: ln(d,[(x-6,gy-k*ux),(x+(16 if k%2==0 else 8),gy-k*ux)],INK,a2*.85,1.4); k+=1
        tx(d,48,104,'the wall is %d of your own hand-spans high'%round(150/ux),25,DGOLD,a2,'ls',NUM)
        tx(d,x+44,gy-250,'the wall has\nnot changed',22,SOFT,a2*ramp(gr,.5,.7),'la'); tx(d,x+44,gy-180,'the ruler has',22,WARM,a2*ramp(gr,.75,.95),'la')
        tx(d,430,gy+16,'five' if gr<.5 else 'now',22,SOFT,a2,'ma')
    return fin(im)
def sc_night(t):
    im=Image.new('RGB',(W*Q,H*Q),NIGHT); d=D(im); c=[cue('w5',i) for i in range(4)]; a=ramp(t,c[0]-.5,c[0]+.6)*(1-ramp(t,cue('w6',0)-1.1,cue('w6',0)-.4))
    r=np.random.default_rng(9)
    for k in range(90): x,y=r.uniform(0,W),r.uniform(0,420); dot(d,x,y,r.uniform(.5,1.5),PALE,a*(.25+.3*np.sin(t*r.uniform(.5,2)+k)**2))
    tx(d,48,56,'At night',33,PALE,a,'ls')
    # 1. the clock stops mattering; the ball rolls uphill; the sea is in the wrong place
    s1=a*(1-ramp(t,c[1]-.7,c[1]-.1))
    if s1>.02:
        cx,cy,R_=250,310,104; d.ellipse([(cx-R_)*Q,(cy-R_)*Q,(cx+R_)*Q,(cy+R_)*Q],outline=PALE+(A_(s1*.9),),width=int(2.4*Q))
        for k in range(12): an=k*np.pi/6; ln(d,[(cx+np.cos(an)*(R_-12),cy+np.sin(an)*(R_-12)),(cx+np.cos(an)*(R_-3),cy+np.sin(an)*(R_-3))],PALE,s1*.8,2)
        go=ramp(t,c[0]+3.4,c[0]+7.5); h1=-1.1+t*.9+go*go*9*np.sin(t*1.7); h2=.6-t*.35-go*go*7*np.cos(t*1.1); fa=1-.85*go
        ln(d,[(cx,cy),(cx+np.cos(h1)*78+go*60*np.sin(t),cy+np.sin(h1)*78-go*90)],PALE,s1*fa,3.2); ln(d,[(cx,cy),(cx+np.cos(h2)*52-go*70,cy+np.sin(h2)*52-go*50*np.cos(t))],PALE,s1*fa,4.2); dot(d,cx,cy,4,PALE,s1)
        tx(d,cx,cy+R_+16,'no clock',22,(170,178,190),s1*go,'ma')
        sa=s1*ramp(t,c[0]+7.6,c[0]+8.4); ln(d,[(520,470),(860,320)],PALE,sa*.7,2.4); uu=((t-c[0])*.22)%1; dot(d,lerp(540,840,uu),lerp(446,314,uu)-2,13,(250,246,238),sa); dot(d,lerp(540,840,uu)-4,lerp(446,314,uu)-6,4,WARM,sa)
        wa=s1*ramp(t,c[0]+9.6,c[0]+10.4)
        for k in range(4): y=100+k*14; ln(d,[(x,y+5*np.sin(x*.02+t*1.4+k)) for x in range(470,1230,14)],SEA,wa*.85,2.6)
        tx(d,960,470,'nobody minds',24,(170,178,190),s1*ramp(t,CE('w5',0)-1.6,CE('w5',0)-.8),'ma')
    # 2. everyone in the dream is made by you: six figures, one colour
    s2=a*win(t,c[1]-.2,c[2]-.2,.6)
    if s2>.02:
        gy=440; ln(d,[(120,gy+2),(1160,gy+2)],PALE,s2*.3,1.4)
        for i in range(6):
            x=210+i*172+12*np.sin(t*.9+i*1.9); one=ez(ramp(t,c[1]+1.2+i*.25,c[1]+2.4+i*.25)); col=tuple(int(lerp(p,q,one)) for p,q in zip(KC[i],GOLD)); dot(d,x,gy-52,56,GOLD,s2*.10*one); kid(d,x,gy,100+8*((i*5)%3),col,s2,lean=.15*np.sin(t*1.4+i))
        tx(d,W/2,gy+34,'all of them are you',26,GOLD,s2*ramp(t,c[1]+3.4,c[1]+4.2),'ma')
    # 3. the dots are shaken and joined again: yesterday, transformed
    s3=a*win(t,c[2]-.2,c[3]-.2,.6)
    if s3>.02:
        px,py=150,170; base=[(px+(p[0]-950)*1.0,py+(p[1]-330)*1.05) for p in DOTS]; rr=np.random.default_rng(77); new=[(px+560+rr.uniform(0,330),py+rr.uniform(0,260)) for _ in DOTS]
        sh=ramp(t,c[2]+.4,c[2]+4.2); f=ez(sh); wob=np.sin(np.pi*sh)*26; pts=[(lerp(p[0],q[0],f)+wob*np.sin(t*7+k*2.1),lerp(p[1],q[1],f)+wob*np.cos(t*6+k*1.3)) for k,(p,q) in enumerate(zip(base,new))]
        thread(d,[base[k] for k in ORD_A],1.,PALE,s3*.28,2.2); 
        for p in base: dot(d,p[0],p[1],4,PALE,s3*.3)
        tx(d,px+150,py+300,'yesterday',23,(170,178,190),s3,'ma')
        j=ramp(t,c[2]+4.2,c[2]+6.6); thread(d,[pts[k] for k in ORD_B],j,GOLD,s3,3.4)
        for p in pts: spark(d,p[0],p[1],6.5,s3)
        tx(d,px+725,py+300,'yesterday, transformed',23,GOLD,s3*ramp(j,.6,.9),'ma'); arrow(d,(px+330,py+130),(px+520,py+130),PALE,s3*.6,2.6,ramp(t,c[2]+1.,c[2]+3.))
    # 4. the hypothesis, and the arithmetic
    s4=a*ramp(t,c[3]-.2,c[3]+.6)
    if s4>.02:
        X,Y=chart(d,300,150,720,320,s4,dark=True); u=ramp(t,c[3]+2.0,c[3]+9.0)
        ex,ey=curve(d,X,Y,M['awake']['new'],1.,WARM,s4*.55,3); tx(d,ex-8,ey-12,'awake only, on a new day',19,WARM,s4*.8,'rs')
        if u>0:
            ex,ey=curve(d,X,Y,M['dream']['seen'],u,(90,190,176),s4); tx(d,ex-8,ey+26,'with dreams, on the day you have',19,(90,190,176),s4*ramp(u,.7,.9),'rs')
            ex,ey=curve(d,X,Y,M['dream']['new'],u,GOLD,s4); tx(d,ex-8,ey-12,'with dreams, on a new day',19,GOLD,s4*ramp(u,.7,.9),'rs')
        tx(d,48,560,'the idea: Hoel, 2021, after Crick & Mitchison, 1983, and Hobson & Friston, 2012 · the arithmetic: Bishop, 1995 · the curves: our own simulation',19,(170,178,190),s4*ramp(t,c[3]+8.,c[3]+9.),'ls')
    return fin(im)
def sc_dawn(t):
    c0=cue('w6',0); u=ramp(t,c0-.6,TOTAL); im,v=photo(1.02+.30*ez(u),.80,.44,warm=.55); d=D(im); f=1-ramp(t,c0-.6,c0+.6)
    if f>.01: d.rectangle([0,0,W*Q,H*Q],fill=NIGHT+(A_(f),))
    e=ramp(t,cue('w6',1)-.1,cue('w6',1)+.7); tab(d,44,60,'Go down again.',44,e,INK,RG)
    k=ramp(t,CE('w6',1)+1.,CE('w6',1)+2.); tab(d,44,134,'Photograph and film: Alexander Sabine',19,k,SOFT)
    tab(d,44,196,'not everywhere, not nowhere',24,ramp(t,cue('w6',0)+2.6,cue('w6',0)+3.4)*(1-ramp(t,cue('w6',1)-.6,cue('w6',1)-.1)),SOFT)
    return fin(im)
def programme(t):
    if t<cue('w1',0)-.6: return sc_title(t)
    if t<cue('w2',0)-.5: return sc_wall1(t)
    if t<cue('w3',0)-.4: return sc_beach(t)
    if t<cue('w4',0)-.4: return sc_wall2(t)
    if t<cue('w5',0)-.4: return sc_trap(t)
    if t<cue('w6',0)-.4: return sc_night(t)
    return sc_dawn(t)
def one(args):
    i,t,out=args; programme(t).save(f'{out}/{i:05d}.jpg',quality=93)
if __name__=='__main__':
    a=float(sys.argv[1]); b=float(sys.argv[2]); out=S+'/frames'; os.makedirs(out,exist_ok=True); jobs=[(i,i/FPS,out) for i in range(int(a*FPS),int(min(b,TOTAL)*FPS))]
    with Pool(os.cpu_count()) as p: p.map(one,jobs,chunksize=8)
