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
    tab(d,44,160,'nobody here knows how the day will end',22,a*ramp(t,cue('w2',2)+.2,cue('w2',2)+1.),SOFT)
    return fin(im)

WOODC=None
def wood():
    """A table top: long grain drawn from stretched noise, a little darker toward the edges."""
    global WOODC
    if WOODC is None:
        r=np.random.default_rng(12); h,w=H*Q//4,W*Q//64; n=r.normal(0,1,(h,w)).astype(np.float32); g=np.asarray(Image.fromarray(n).resize((W*Q,H*Q),Image.BICUBIC)); f=r.normal(0,1,(H*Q//2,W*Q//2)).astype(np.float32); f=np.asarray(Image.fromarray(f).resize((W*Q,H*Q),Image.BILINEAR))
        yy,xx=np.mgrid[0:H*Q,0:W*Q].astype(np.float32); band=np.sin(yy*.011+g*1.6)*.5+.5; v=1-.30*(((xx/(W*Q)-.5)**2+(yy/(H*Q)-.5)**2)*2.0)
        base=np.array([150,104,62],np.float32)[None,None,:]*(0.78+.24*band[:,:,None]+.05*g[:,:,None]+.02*f[:,:,None]); WOODC=Image.fromarray(np.clip(base*v[:,:,None],0,255).astype(np.uint8))
    return WOODC.copy()
import jig as JG
_PC={}; _SRC=None
def piece(k,scale,ang):
    key=(k,round(scale,3))
    if key not in _PC:
        if 'raw' not in _PC: _PC['raw']=[Image.open(f'{S}/jig/{i:02d}.png').convert('RGBA') for i in range(24)]
        p=_PC['raw'][k]; _PC[key]=p.resize((max(2,int(p.width*scale*Q)),max(2,int(p.height*scale*Q))),Image.LANCZOS)
    p=_PC[key]
    return p.rotate(ang,Image.BICUBIC,expand=True) if abs(ang)>.3 else p
def put_piece(im,k,cx,cy,ang,scale,a=1.,lift=0.):
    if a<=.02: return
    p=piece(k,scale,ang); al=p.getchannel('A'); sh=Image.new('RGBA',p.size,(20,12,6,0)); sh.putalpha(al.point(lambda v:int(v*.42*a))); off=int((5+16*lift)*Q); x=int(cx*Q-p.width/2); y=int(cy*Q-p.height/2)
    im.paste(sh,(x+off,y+off),sh.filter(ImageFilter.GaussianBlur(3+8*lift)))
    if a<.99: p=p.copy(); p.putalpha(al.point(lambda v:int(v*a)))
    im.paste(p,(x,y),p)
def home(k,ox,oy,sc): i,j=k%6,k//6; return (ox+(i+.5)*200*sc,oy+(j+.5)*200*sc)
SCAT=None
def scatter():
    global SCAT
    if SCAT is None: r=np.random.default_rng(21); SCAT=[(r.uniform(90,720),r.uniform(120,520),r.uniform(-70,70)) for _ in range(24)]
    return SCAT
def lid(im,d,x,y,w,a=1.,lab=True):
    """The box lid: the whole picture, with a rim."""
    global _SRC
    if a<=.02: return
    if _SRC is None: _SRC=Image.open(S+'/wall-soft.jpg').convert('RGB').crop((118,180,1318,980))
    h=int(w*2/3); sh=Image.new('RGBA',im.size,(0,0,0,0)); ImageDraw.Draw(sh).rectangle([(x-4)*Q,(y+2)*Q,(x+w+22)*Q,(y+h+26)*Q],fill=(20,12,6,int(120*a))); im.paste(sh,(0,0),sh.filter(ImageFilter.GaussianBlur(10*Q//2)))
    d.rectangle([(x-12)*Q,(y-12)*Q,(x+w+12)*Q,(y+h+12)*Q],fill=(246,240,226,A_(a))); pic=_SRC.resize((w*Q,h*Q),Image.LANCZOS)
    if a<.99: m=Image.new('L',pic.size,int(255*a)); im.paste(pic,(x*Q,y*Q),m)
    else: im.paste(pic,(x*Q,y*Q))
    d.rectangle([(x-12)*Q,(y-12)*Q,(x+w+12)*Q,(y+h+12)*Q],outline=(120,84,50,A_(a)),width=int(2*Q))
def sc_wall2(t):
    c=[cue('w3',i) for i in range(3)]; u=ramp(t,c[0]-.6,cue('h1',0)); im,v=photo(1.12+.10*u,.74,.46,grey=.35*ramp(t,c[0],c[0]+3)); d=D(im); a=1-ramp(t,cue('h1',0)-1.1,cue('h1',0)-.4)
    pts=[P(p,v) for p in DOTS]
    for k,p in enumerate(pts): spark(d,p[0],p[1],6.5,a*ramp(t,c[1]+.3+k*.35,c[1]+.7+k*.35))
    tab(d,44,54,'looking back',30,a*ramp(t,c[0]+2.6,c[0]+3.4))
    g=a*ramp(t,c[1]+3.4,c[1]+4.2)
    if g>.02:
        y=556; d.rectangle([40*Q,(y-44)*Q,1240*Q,(y+30)*Q],fill=PAPER+(int(236*g),)); arrow(d,(70,y),(1200,y),INK,g,3,ramp(t,c[1]+3.6,c[1]+6.0)); tx(d,1206,y-30,'time',22,SOFT,g,'rs')
        ln(d,[(300,y-10),(300,y+10)],DGOLD,g,3); ln(d,[(640,y-10),(640,y+10)],DGOLD,g,3); ln(d,[(300,y),(640,y)],GOLD,g,7); tx(d,470,y-34,'the day on the beach',22,DGOLD,g,'ma')
        k=ramp(t,c[1]+8.0,c[1]+8.8); dot(d,1010,y,8,WARM,g*k); tx(d,1010,y-34,'now, on the wall',22,WARM,g*k,'ma'); arrow(d,(990,y-58),(660,y-58),WARM,g*ramp(t,c[1]+10.,c[1]+10.6)*.9,2.4,ramp(t,c[1]+10.,c[1]+11.6))
    tab(d,44,112,'looking back is looking from outside',24,a*ramp(t,c[2]+.1,c[2]+.9),SOFT)
    return fin(im)
def bighouse(d,x,y,a,inside,t,dim=1.):
    if a<=.02: return
    w,h=380,220; A=a*dim
    if inside:
        d.rectangle([x*Q,y*Q,(x+w)*Q,(y+h)*Q],fill=(250,246,234,A_(A)),outline=INK+(A_(A),),width=int(3*Q)); cxp=x+170+80*np.sin(t*1.2)
        d.rectangle([(x+250)*Q,(y+30)*Q,(x+340)*Q,(y+110)*Q],fill=(214,226,232,A_(A)),outline=INK+(A_(A),),width=int(2*Q)); ln(d,[(x+295,y+30),(x+295,y+110)],INK,A,2); ln(d,[(x+250,y+70),(x+340,y+70)],INK,A,2)
        pg(d,[(cxp,y+h-6),(cxp,y+h-62),(cxp+10,y+h-62),(cxp+10,y+h-108),(cxp+20,y+h-108),(cxp+20,y+h-62),(cxp+56,y+h-62),(cxp+56,y+h-6),(cxp+46,y+h-6),(cxp+46,y+h-48),(cxp+10,y+h-48),(cxp+10,y+h-6)],DGOLD,A)
        kid(d,cxp-52,y+h-6,150,(60,104,204),A,lean=.2)
    else:
        pg(d,[(x,y),(x+w,y),(x+w,y+h),(x,y+h)],(232,226,208),A); pg(d,[(x-26,y),(x+w/2,y-120),(x+w+26,y)],WARM,A*.92); ln(d,[(x,y),(x+w,y),(x+w,y+h),(x,y+h),(x,y)],INK,A,3); ln(d,[(x-26,y),(x+w/2,y-120),(x+w+26,y)],INK,A,3)
        d.rectangle([(x+52)*Q,(y+52)*Q,(x+152)*Q,(y+142)*Q],fill=(214,226,232,A_(A)),outline=INK+(A_(A),),width=int(2.4*Q)); cxp=x+74; pg(d,[(cxp,y+140),(cxp,y+112),(cxp+5,y+112),(cxp+5,y+90),(cxp+11,y+90),(cxp+11,y+112),(cxp+30,y+112),(cxp+30,y+140)],DGOLD,A*.4)
        d.rectangle([(x+236)*Q,(y+92)*Q,(x+302)*Q,(y+h)*Q],fill=(120,84,50,A_(A)),outline=INK+(A_(A),),width=int(2.4*Q)); pg(d,[(x+250,y-70),(x+250,y-150),(x+290,y-150),(x+290,y-40)],(170,90,70),A); kid(d,x+w+92,y+h,150,(60,104,204),A)
def sc_house(t):
    im=canvas(); d=D(im); c=[cue('h1',i) for i in range(3)]; a=ramp(t,c[0]-.5,c[0]+.5)*(1-ramp(t,cue('p1',0)-1.1,cue('p1',0)-.4)); both=ramp(t,c[2]-.2,c[2]+.6)
    o=ramp(t,c[0]-.2,c[0]+.8); i_=ramp(t,c[1]-.3,c[1]+.6); x1=lerp(430,720,i_)
    tx(d,48,56,'Outside and inside',33,INK,a,'ls')
    bighouse(d,lerp(-420,84,i_) ,290,a*i_,True,t); bighouse(d,x1,290,a*o,False,t,dim=1.)
    tx(d,x1+190,532,'outside: the whole shape',25,WARM,a*o,'ma'); tx(d,x1+190,566,'you cannot move the chair',22,SOFT,a*ramp(t,CE('h1',0)-2.,CE('h1',0)-1.2),'ma')
    tx(d,274,532,'inside: you can move the chair',25,VIR,a*i_,'ma'); tx(d,274,566,'you have lost the shape',22,SOFT,a*ramp(t,CE('h1',1)-1.6,CE('h1',1)-.8),'ma')
    tx(d,W/2,118,'nobody gets both at once',30,DGOLD,a*both,'ma',RG)
    return fin(im)
def sc_puzzle(t):
    im=wood(); d=D(im); c=[cue('p1',i) for i in range(4)]; a=ramp(t,c[0]-.5,c[0]+.5); out=1-ramp(t,cue('s1',0)-1.1,cue('s1',0)-.4); sc_=.34; ox,oy=120,170; SC=scatter()
    hand=ramp(t,CE('p1',0)-3.0,CE('p1',0)-2.0)*(1-ramp(t,c[2]-.6,c[2])); K=4
    asm=ramp(t,c[2]+3.0,c[2]+7.5); alt=ramp(t,CE('p1',2)-3.2,CE('p1',2)-1.0); bright=[2,4,9,15,17,22,10]; swap={9:10,10:9,2:17,17:2}
    for k in range(24):
        sx,sy,sa=SC[k]; hx,hy=home(k,ox,oy,sc_); u=ez(asm) if k in bright else 0.; x,y,an=lerp(sx,hx,u),lerp(sy,hy,u),sa*(1-u)
        if k in swap and alt>0: tx_,ty_=home(swap[k],ox,oy,sc_); lf=np.sin(np.pi*alt); x,y=lerp(x,tx_,ez(alt)),lerp(y,ty_,ez(alt))-34*lf
        if k==K and hand>0: x,y,an=lerp(x,560,ez(hand)),lerp(y,300,ez(hand)),an*(1-ez(hand)); put_piece(im,k,x,y,an,lerp(sc_,.86,ez(hand)),a*out,lift=ez(hand)); continue
        put_piece(im,k,x,y,an,sc_,a*out*(1. if (k in bright or asm<.05) else lerp(1.,.45,ramp(t,c[2],c[2]+2))))
        if k in bright and c[2]<t and asm<1: gx,gy=x,y; dot(d,gx,gy,40,GOLD,a*out*.20*ramp(t,c[2]+.6,c[2]+1.8)*(1-asm))
    lid(im,d,860,150,330,a*out*ramp(t,c[0]+2.6,c[0]+3.6))
    tab(d,860,400,'the lid: the whole picture',22,a*out*ramp(t,c[0]+3.4,c[0]+4.2),INK); tab(d,440,480,'in your hand: one piece',22,a*out*hand,INK)
    tab(d,44,54,'living is the pieces',28,a*out*win(t,c[1]-.1,c[2]-.3,.5),VIR); tab(d,860,96,'remembering is the lid',28,a*out*ramp(t,c[1]+1.9,c[1]+2.6),WARM,anchor='la')
    tab(d,44,54,'made again from a few bright pieces',26,a*out*win(t,c[2]+2.6,c[3]-.3,.6),INK); tab(d,44,104,'and a little different each time',22,a*out*win(t,CE('p1',2)-3.2,c[3]-.3,.6),SOFT)
    if a*out*win(t,c[2]+3.4,c[3]-.4,.6)>.02: tab(d,W-44,560,'memory is rebuilt, not replayed · Schacter & Addis, 2007',19,a*out*win(t,c[2]+3.4,c[3]-.4,.6),SOFT,anchor='rd')
    k=ramp(t,c[3]-.2,c[3]+.6)*out
    if k>.02:
        x0,y0=44,150; d.rectangle([x0*Q,y0*Q,(x0+520)*Q,(y0+214)*Q],fill=PAPER+(int(250*k),)); d.rectangle([x0*Q,(y0+210)*Q,(x0+520)*Q,(y0+214)*Q],fill=GOLD+(A_(k),))
        q1=ramp(t,c[3]+3.,c[3]+3.8); q2=ramp(t,c[3]+5.6,c[3]+6.4)
        tx(d,x0+26,y0+26,'understood backwards',34,VIR,k*q1,'la',RG); arrow(d,(x0+478,y0+92),(x0+30,y0+92),VIR,k*q1,3.5,ramp(t,c[3]+3.2,c[3]+4.4))
        tx(d,x0+26,y0+108,'lived forwards',34,WARM,k*q2,'la',RG); arrow(d,(x0+30,y0+172),(x0+478,y0+172),WARM,k*q2,3.5,ramp(t,c[3]+5.8,c[3]+7.))
        tx(d,x0+26,y0+184,'Kierkegaard, Journals, 1843',18,SOFT,k,'la')
    f=1-ramp(t,c[0]-.5,c[0]+.4)
    if f>.01: d.rectangle([0,0,W*Q,H*Q],fill=PAPER+(A_(f),))
    if out<.99: d.rectangle([0,0,W*Q,H*Q],fill=PAPER+(A_(1-out),))
    return fin(im)
def sc_story(t):
    im=canvas(); d=D(im); c=[cue('s1',i) for i in range(5)]; a=ramp(t,c[0]-.5,c[0]+.5)*(1-ramp(t,cue('c1',0)-1.1,cue('c1',0)-.4))
    # 0. a day is one piece; so is a year; so is a life
    s0=a*(1-ramp(t,c[1]-.6,c[1])); z1=ramp(t,c[0]+3.0,c[0]+4.6); z2=ramp(t,c[0]+5.6,c[0]+7.4)
    if s0>.02:
        tx(d,48,56,'Step further back',33,INK,s0,'ls'); y=320
        spark(d,lerp(W/2,300,ez(z1)),y,lerp(16,5,ez(z1)),s0*(1-.0*z1)); tx(d,W/2,y+40,'a day',26,DGOLD,s0*(1-ramp(z1,0,.3)),'ma')
        if z1>0:
            for k in range(52): x=300+k*13*ez(z1); spark(d,x,lerp(y,y,1),lerp(5,2.2,ez(z2)),s0*z1*(1 if k else 0)) if z2<.02 else None
            tx(d,300+26*13,y+40,'a year',26,DGOLD,s0*ramp(z1,.6,1.)*(1-ramp(z2,0,.3)),'ma')
        if z2>0:
            pts=[(120+k*13.4,y+70*np.sin(k*.09)*ez(z2)-40*np.sin(k*.031+1)*ez(z2)) for k in range(80)]; ln(d,pts,GOLD,s0*z2,3)
            for k in range(0,80,1): dot(d,pts[k][0],pts[k][1],2.6,DGOLD,s0*z2)
            tx(d,W/2,y+130,'a life',26,DGOLD,s0*ramp(z2,.6,1.),'ma')
    # 1. from inside, the next thing; from outside, a shape
    s1_=a*win(t,c[1]-.1,c[2]-.3,.6)
    if s1_>.02:
        tx(d,48,56,'A life, from inside and from outside',33,INK,s1_,'ls'); u=ramp(t,c[1]+.4,c[1]+3.4)
        kid(d,250,430,110,(60,104,204),s1_); arrow(d,(300,372),(300+150*u,372),VIR,s1_,4,1.); tx(d,300,452,'inside: the next thing to do',23,VIR,s1_,'ma')
        v=ramp(t,c[1]+4.0,c[1]+8.5); cx,cy,R_=860,330,150; n=int(90*v); pts=[(cx-R_*np.cos(q),cy-R_*np.sin(q)*.9) for q in np.linspace(0,2*np.pi*v,max(2,n))]; ln(d,pts,WARM,s1_,4)
        for q in np.linspace(0,2*np.pi*v,max(2,int(14*v))): dot(d,cx-R_*np.cos(q),cy-R_*np.sin(q)*.9,5,GOLD,s1_)
        tx(d,cx,cy+R_+26,'outside: a shape, told as a story',23,WARM,s1_*ramp(v,.3,.5),'ma')
    # 2. Campbell and Murdock
    s2=a*win(t,c[2]-.1,c[3]-.3,.6)
    if s2>.02:
        tx(d,48,56,'The shape, told as a story',33,INK,s2,'ls'); cx,cy,R_=330,340,150; u=ramp(t,c[2]+2.2,c[2]+9.0)
        pts=[(cx+R_*np.sin(q),cy-R_*np.cos(q)) for q in np.linspace(0,2*np.pi*u,max(2,int(100*u)))]; ln(d,pts,WARM,s2,4); dot(d,cx,cy-R_,9,INK,s2)
        for q,lab,an in ((.12,'leave home','ls'),(.5,'be tested','ma'),(.88,'come back changed','rs')):
            x,y=cx+R_*np.sin(2*np.pi*q),cy-R_*np.cos(2*np.pi*q); k=ramp(u,q-.06,q+.02); dot(d,x,y,7,GOLD,s2*k); tx(d,x+(16 if an=='ls' else -16 if an=='rs' else 0),y+(18 if an=='ma' else -10),lab,22,INK,s2*k,an)
        tx(d,cx,cy-12,'the hero’s journey',25,WARM,s2*ramp(u,.05,.2),'ma'); tx(d,cx,cy+22,'Campbell, 1949',18,SOFT,s2*ramp(u,.05,.2),'ma')
        w_=ramp(t,CE('s1',2)-7.2,CE('s1',2)-1.0); cx2=900; pts=[(cx2+(R_-110*q/(2.5*2*np.pi))*np.sin(q),cy-(R_-110*q/(2.5*2*np.pi))*np.cos(q)) for q in np.linspace(0,2.5*2*np.pi*w_,max(2,int(160*w_)))]; ln(d,pts,VIR,s2,4)
        if w_>0: dot(d,pts[-1][0],pts[-1][1],7,GOLD,s2)
        tx(d,cx2,cy+R_+20,'the heroine’s journey: also a return',25,VIR,s2*ramp(w_,.2,.4),'ma'); tx(d,cx2,cy+R_+54,'Murdock, 1990',18,SOFT,s2*ramp(w_,.2,.4),'ma')
    # 3. Le Guin: not a spear, a bag
    s3=a*win(t,c[3]-.1,c[4]-.3,.6)
    if s3>.02:
        tx(d,48,56,'Not a spear. A bag.',33,INK,s3,'ls'); sp=1-ramp(t,c[3]+4.2,c[3]+5.4)
        ln(d,[(170,470),(430,210)],INK,s3*lerp(.25,1,sp),5); pg(d,[(430,210),(398,222),(418,242)],INK,s3*lerp(.25,1,sp)); tx(d,300,500,'a spear',24,SOFT,s3*lerp(.4,1,sp),'ma')
        b=ramp(t,c[3]+5.0,c[3]+6.2); bx,by=lerp(700,760,ez(ramp(t,CE('s1',3)-4.4,CE('s1',3)-2.2))),330
        bag=[(bx-70,by-60),(bx-88,by+10),(bx-60,by+74),(bx+60,by+74),(bx+88,by+10),(bx+70,by-60)]; pg(d,bag,(196,150,96),s3*b); ln(d,bag+[bag[0]],INK,s3*b,3); ln(d,[(bx-70,by-60),(bx-30,by-118),(bx+30,by-118),(bx+70,by-60)],INK,s3*b,3)
        for k in range(7): q=ramp(t,c[3]+6.6+k*.5,c[3]+7.4+k*.5); spark(d,bx-48+k*16+6*np.sin(k*2.1),lerp(by-190,by+20+18*np.sin(k*1.7),ez(q)),6,s3*q)
        tx(d,bx,by+100,'something to carry things home in',24,DGOLD,s3*b,'ma')
        g=ramp(t,CE('s1',3)-4.4,CE('s1',3)-3.4); kid(d,560,470,120,(60,104,204),s3*g); kid(d,990,470,120,(13,122,112),s3*g); tx(d,bx,by+134,'and to someone else',24,VIR,s3*ramp(t,CE('s1',3)-2.6,CE('s1',3)-1.8),'ma')
        cite(d,'Ursula K. Le Guin, “The Carrier Bag Theory of Fiction”, 1986',s3*b)
    # 4. the small self holds the piece; the large self is the picture
    s4=a*ramp(t,c[4]-.1,c[4]+.6)
    if s4>.02:
        tx(d,48,56,'Two selves',33,INK,s4,'ls'); put_piece(im,4,300,330,-8,.8,s4,lift=.6); tx(d,300,490,'the small self holds the piece',25,VIR,s4,'ma')
        lg=ramp(t,c[4]+2.0,c[4]+3.0); lid(im,d,700,190,420,s4*lg); tx(d,910,500,'the large self is the picture',25,WARM,s4*lg,'ma')
        tx(d,W/2,560,'we are both, and we mostly forget the second',23,SOFT,s4*ramp(t,c[4]+5.0,c[4]+5.8),'ma')
    return fin(im)
STN=None
def stones():
    """A wall in courses. Each stone is laid in turn; a few fall and are laid again."""
    global STN
    if STN is None:
        r=np.random.default_rng(8); out=[]; y=470; k=0
        for row in range(8):
            x=150+(34 if row%2 else 0)
            while x<1110: w=float(r.uniform(58,104)); out.append((x,y-row*46,w,k,float(r.uniform(.86,1.)))); x+=w+4; k+=1
        STN=out
    return STN
def sc_built(t):
    c=[cue('c1',i) for i in range(4)]; e0=ramp(t,cue('c1',1)-1.0,cue('c1',1)-.2); a=1-ramp(t,cue('w4',0)-1.1,cue('w4',0)-.4)
    if e0<1:
        u=ramp(t,c[0]-.6,c[1]); im,v=photo(1.0+1.7*ez(ramp(t,c[0]+.5,c[0]+5.5)),.97,.99); d=D(im); tab(d,44,54,'the wall they are leaning on',28,ramp(t,c[0]+3.0,c[0]+3.8)*(1-e0)); tab(d,44,108,'somebody built it',24,ramp(t,c[0]+5.2,c[0]+6.0)*(1-e0),SOFT)
        f=1-ramp(t,c[0]-.6,c[0]+.4)
        if f>.01: d.rectangle([0,0,W*Q,H*Q],fill=PAPER+(A_(f),))
        if e0>0: d.rectangle([0,0,W*Q,H*Q],fill=PAPER+(A_(e0),))
        return fin(im)
    im=canvas(); d=D(im); ST=stones(); n=len(ST); laid=n*.72*ramp(t,c[1]-.2,c[3]+4.0)+2; s2=ramp(t,c[2]-.2,c[2]+.6); s3=ramp(t,c[3]-.2,c[3]+.6)
    tx(d,48,56,'Ever building',33,INK,a*(1-s3),'ls'); ln(d,[(110,518),(1170,518)],INK,a*.4,1.6)
    for (x,y,w,k,sh) in ST:
        if k>laid+10: continue
        q=min(1.,max(0.,laid-k)); old=min(1.,max(0.,(laid-k)/(n*.4))); fall=0.
        if s2>0 and k%13==5 and k<laid-6: ph=((t-c[2])*.35+k*.37)%1; fall=np.sin(np.pi*ph)**2 if ph<1 else 0
        if q<=0:
            if k<laid+10: d.rectangle([x*Q,(y-42)*Q,(x+w)*Q,y*Q],outline=(150,144,130,A_(a*.5*(1-(k-laid)/10))),width=int(1.2*Q))      # the courses not yet laid
            continue
        yy=y-(1-ez(q))*60+fall*40; col=tuple(int(lerp(c_,p_,old*.45)) for c_,p_ in zip((206,192,160),(236,230,214))); rect(d,x,yy-42,x+w,yy,tuple(int(v*sh) for v in col),a*(1-.5*fall),2,(120,108,90),1.4)
        spark(d,x+w/2,yy-21,3.6,a*lerp(1.,.28,old)*(1-fall))
    kx_=150+((laid*37)%900); kid(d,kx_,516,70,(60,104,204),a*(1-s3)*.9,lean=.2); kid(d,kx_+70,516,64,(200,72,44),a*(1-s3)*.9,lean=-.2)
    fo=1-ramp(t,c[2]-1.4,c[2]-.6); tx(d,48,96,'the lower stones: people we will never meet',22,SOFT,a*ramp(t,c[1]+2.2,c[1]+3.0)*fo,'ls'); tx(d,48,126,'the outlines above: people who will never meet us',22,SOFT,a*ramp(t,c[1]+7.2,c[1]+8.0)*fo,'ls')
    if s2*(1-s3)*a>.02: tab(d,48,112,'ever building, ever falling',34,s2*(1-s3)*a,WARM,RG); tab(d,48,170,'William Blake, Milton',19,s2*(1-s3)*a,SOFT)
    if s3*a>.02:
        d.rectangle([0,0,W*Q,H*Q],fill=PAPER+(int(228*s3*a),)); tx(d,W/2,130,'re-member',64,INK,s3*a,'ma',RG); tx(d,W/2,214,'to put the members back together',26,SOFT,s3*a*ramp(t,c[3]+3.2,c[3]+4.0),'ma')
        for i in range(7):
            x=250+i*130; g=ramp(t,c[3]+1.0+i*.3,c[3]+1.8+i*.3); kid(d,x,470,104+6*((i*5)%3),KC[i%6],s3*a*g)
            if i: ln(d,[(x-96,412),(x-34,412)],INK,s3*a*g*.7,2.4)
        pos=250+780*(((t-c[3])*.16)%1); spark(d,pos,340+10*np.sin(pos*.05),8,s3*a*ramp(t,c[3]+4.0,c[3]+5.0)); tx(d,W/2,520,'nobody does that alone',26,DGOLD,s3*a*ramp(t,CE('c1',3)-1.6,CE('c1',3)-.8),'ma')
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
    c=[cue('w6',i) for i in range(3)]; s1=ramp(t,c[1]-.6,c[1]+.3); s2=ramp(t,c[2]+2.2,c[2]+4.0)
    if s1<=0:
        u=ramp(t,c[0]-.6,c[1]); im,v=photo(1.02+.10*ez(u),.80,.44,warm=.55); d=D(im); f=1-ramp(t,c[0]-.6,c[0]+.6)
        if f>.01: d.rectangle([0,0,W*Q,H*Q],fill=NIGHT+(A_(f),))
        tab(d,44,60,'somewhere again',32,ramp(t,c[0]+.4,c[0]+1.2)); tab(d,44,118,'not everywhere, not nowhere, and not quite where you were',22,ramp(t,c[0]+2.8,c[0]+3.6),SOFT)
        return fin(im)
    if s2<1:
        im=wood(); d=D(im); SC=scatter(); sh=ramp(t,c[1]+.2,c[1]+2.0); hd=ez(ramp(t,c[1]+5.2,c[1]+6.6)); zm=ez(ramp(t,c[2]+.2,c[2]+3.6)); K=10
        lid(im,d,int(lerp(860,1320,ez(sh))),150,330,1.)
        for k in range(24):
            if k==K: continue
            sx,sy,sa=SC[k]; put_piece(im,k,sx,sy,sa,.34,1.-.7*zm)
        sx,sy,sa=SC[K]; put_piece(im,K,lerp(sx,W/2,hd),lerp(sy,330,hd),sa*(1-hd),lerp(.34,lerp(.9,5.2,zm),hd),1.,lift=hd*(1-zm))
        tab(d,44,54,'the lid is on the shelf',26,ramp(t,c[1]+2.0,c[1]+2.8)*(1-zm),SOFT); tab(d,44,104,'one piece is in your hand',28,ramp(t,c[1]+6.2,c[1]+7.0)*(1-zm),INK)
        f=1-ramp(t,c[1]-.6,c[1]+.3); 
        if s2>0: 
            im2,v=photo(1.5,.80,.44,warm=.55); im=Image.blend(im,im2,s2); d=D(im)
        tab(d,44,60,'Go down again.',44,ramp(t,c[2]+3.0,c[2]+3.8),INK,RG)
        return fin(im)
    u=ramp(t,c[2]+4.0,TOTAL); im,v=photo(1.5+.25*ez(u),.80,.44,warm=.55); d=D(im); tab(d,44,60,'Go down again.',44,1.,INK,RG); k=ramp(t,CE('w6',2)+1.,CE('w6',2)+2.); tab(d,44,134,'Photograph and film: Alexander Sabine',19,k,SOFT)
    return fin(im)
def programme(t):
    if t<cue('w1',0)-.6: return sc_title(t)
    if t<cue('w2',0)-.5: return sc_wall1(t)
    if t<cue('w3',0)-.4: return sc_beach(t)
    if t<cue('h1',0)-.4: return sc_wall2(t)
    if t<cue('p1',0)-.5: return sc_house(t)
    if t<cue('s1',0)-.4: return sc_puzzle(t)
    if t<cue('c1',0)-.6: return sc_story(t)
    if t<cue('w4',0)-.4: return sc_built(t)
    if t<cue('w5',0)-.4: return sc_trap(t)
    if t<cue('w6',0)-.6: return sc_night(t)
    return sc_dawn(t)
def one(args):
    i,t,out=args; programme(t).save(f'{out}/{i:05d}.jpg',quality=93)
if __name__=='__main__':
    a=float(sys.argv[1]); b=float(sys.argv[2]); out=S+'/frames'; os.makedirs(out,exist_ok=True); jobs=[(i,i/FPS,out) for i in range(int(a*FPS),int(min(b,TOTAL)*FPS))]
    with Pool(os.cpu_count()) as p: p.map(one,jobs,chunksize=8)
