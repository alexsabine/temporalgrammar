# Film two, "The First Face". Usage: film2.py <segment> [stride]   Every plotted number is read from maths.json (see maths.py).
import numpy as np, json, os, sys
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from multiprocessing import Pool
S=os.path.dirname(os.path.abspath(__file__)); FD='/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/scratchpad/clips/package/files/'
IT=lambda s: ImageFont.truetype(FD+'im-fell-english-latin-400-italic.woff',int(s)); RG=lambda s: ImageFont.truetype(FD+'im-fell-english-latin-400-normal.woff',int(s))
W,H,FPS,Q=1280,720,24,2
BG=(9,16,22); CREAM=(246,240,226); GOLD=(236,186,70); VIR=(54,186,164); WARM=(236,110,70); BLUE=(120,160,240); DIM=(120,134,140); INK=(20,32,42); PAPER=(255,253,248)
TM=json.load(open(S+'/timing.json')); CUES=TM['cues']; SEC={s[0]:s for s in TM['secs']}; N=json.load(open(S+'/script.json')); BASE={}; k_=0
for ch in N: BASE[ch['id']]=k_; k_+=len(ch['text'])
cue=lambda sec,i: CUES[BASE[sec]+i][0]; CE=lambda sec,i: CUES[BASE[sec]+i][1]
C=lambda sec: [cue(sec,i) for i in range(len(N[[c['id'] for c in N].index(sec)]['text']))]
ez=lambda u: (lambda v: v*v*(3-2*v))(min(1.,max(0.,u))); lerp=lambda a,b,u: a+(b-a)*u
def ramp(t,a,b): return ez((t-a)/(b-a)) if b>a else float(t>=a)
def win(t,a,b,f=.6): return ramp(t,a,a+f)*(1-ramp(t,b-f,b))
MJ=json.load(open(S+'/maths.json'))
# ---------------- drawing on the screen (dark, luminous) ----------------
def canvas(): return Image.new('RGB',(W*Q,H*Q),BG)
def D(im): return ImageDraw.Draw(im,'RGBA')
def ln(d,pts,col,a=1.,w=3):
    if a>.02 and len(pts)>1: d.line([(x*Q,y*Q) for x,y in pts],fill=col+(int(255*min(1,a)),),width=max(1,int(round(w*Q))),joint='curve')
def pg(d,pts,col,a=1.):
    if a>.01 and len(pts)>2: d.polygon([(x*Q,y*Q) for x,y in pts],fill=col+(int(255*min(1,a)),))
def dot(d,x,y,r,col,a=1.):
    if a>.02: d.ellipse([(x-r)*Q,(y-r)*Q,(x+r)*Q,(y+r)*Q],fill=col+(int(255*min(1,a)),))
def ring(d,x,y,r,col,a=1.,w=2):
    if a>.02: d.ellipse([(x-r)*Q,(y-r)*Q,(x+r)*Q,(y+r)*Q],outline=col+(int(255*min(1,a)),),width=max(1,int(w*Q)))
def tx(d,x,y,s,size,col=CREAM,a=1.,anchor='ma',f=IT):
    if a>.02: d.text((x*Q,y*Q),s,font=f(size*Q),fill=col+(int(255*min(1,a)),),anchor=anchor)
def cite(d,s,a=1.): tx(d,W-40,H-150,s,21,DIM,a,'ra')
def note(d,s,a=1.): tx(d,40,H-150,s,21,DIM,a,'la')
def title(d,s,a=1.,y=44): tx(d,W/2,y,s,40,CREAM,a,'ma',RG)
def fin(im):
    im=im.resize((W,H),Image.LANCZOS); gl=im.filter(ImageFilter.GaussianBlur(9)); a=np.asarray(im,np.float32); b=np.asarray(gl,np.float32); return Image.fromarray(np.clip(a+b*.42,0,255).astype(np.uint8))
# ---------------- faces: each is a point in an eight-dimensional space, drawn from its coordinates ----------------
def face(d,cx,cy,s,v,col=CREAM,a=1.,expr=.4,blink=0.,w=None,look=(0,0)):
    if a<=.02: return
    v=np.clip(np.asarray(v,float),-2.4,2.4); w=w or max(1.2,s*.016); rx=s*(.36+.035*v[0]); ry=s*(.47+.03*v[1])
    th=np.linspace(0,2*np.pi,90); jaw=1-.10*(1+.5*v[5])*np.clip(np.sin(th),0,1)**2
    ln(d,[(cx+rx*np.cos(q)*j,cy+ry*np.sin(q)) for q,j in zip(th,jaw)],col,a,w)
    hy=cy-ry*(.62+.06*v[2]); ha=np.linspace(np.pi*1.08,np.pi*1.92,40)                    # hair line
    ln(d,[(cx+rx*1.02*np.cos(q),cy+ry*1.03*np.sin(q)) for q in ha],col,a,w*2.2)
    if v[3]>0: ln(d,[(cx+rx*.9*np.cos(q),hy+ry*.16*np.sin(q*2+v[6])) for q in np.linspace(np.pi*1.15,np.pi*1.85,24)],col,a*.8,w)
    ey=cy-s*(.05+.014*v[2]); ex=s*(.15+.02*v[3]); er=s*(.030+.007*v[4]); lx,ly=look[0]*er*.6,look[1]*er*.5
    for sg in (-1,1):
        x=cx+sg*ex
        if blink>.6: ln(d,[(x-er*1.3,ey),(x+er*1.3,ey)],col,a,w)
        else: ln(d,[(x+er*1.5*np.cos(q),ey+er*1.0*np.sin(q)) for q in np.linspace(0,2*np.pi,24)],col,a,w*.8); dot(d,x+lx,ey+ly,er*.55,col,a)
        bt=.22*v[5]+.25*(expr-.4); ln(d,[(x-sg*er*1.7,ey-er*(2.3+bt*1.6)),(x+sg*er*1.6,ey-er*(2.3-bt*1.6))],col,a,w)
    nl=s*(.12+.022*v[6]); ln(d,[(cx,ey+er),(cx-s*.012,ey+nl),(cx+s*.03,ey+nl+s*.012)],col,a,w*.9)
    my=cy+s*(.215+.012*v[7]); mw=s*(.12+.022*v[7]); cv=s*.075*(expr-.25)
    ln(d,[(cx+u*mw,my-cv*(1-u*u)*-1+0) for u in np.linspace(-1,1,20)],col,a,w*1.1)
_fr=np.random.default_rng(1984); CARE=[np.array([.2,-.4,.3,.8,.9,-.2,.1,.6]),np.array([1.1,.7,-.6,-.9,-.5,1.0,.9,-.4]),np.array([-1.0,.2,1.0,.4,-.2,-.9,-.8,1.1])]; OTHERS=_fr.normal(0,1,(400,8))
CARECOL=[GOLD,VIR,BLUE]
# ---------------- the room, and the screen inside it ----------------
PLATE=np.asarray(Image.open(S+'/room/plate.png').convert('RGB'),np.float32); LIT=np.asarray(Image.open(S+'/room/lit.png').convert('RGB'),np.float32); CORN=json.load(open(S+'/room/corners.json'))
def _coef(dst,src):            # perspective coefficients mapping output (dst) pixel -> source pixel
    A=[]; B=[]
    for (x,y),(u,v) in zip(dst,src): A.append([x,y,1,0,0,0,-u*x,-u*y]); A.append([0,0,0,x,y,1,-v*x,-v*y]); B+= [u,v]
    return np.linalg.solve(np.array(A,float),np.array(B,float))
PC=_coef(CORN,[(0,0),(W,0),(W,H),(0,H)]); _m=Image.new('L',(W,H),255).transform((2560,1440),Image.PERSPECTIVE,PC,Image.BICUBIC); SMASK=np.asarray(_m,np.float32)[:,:,None]/255
_yy,_xx=np.mgrid[0:1440,0:2560].astype(np.float32); GLARE=(np.clip(1-np.abs((_xx-900)+(_yy-380)*1.6)/520,0,1)**2*.05)[:,:,None]
SB=(CORN[0][0]-6,CORN[1][1]-4,CORN[1][0]+6,CORN[2][1]+4)
def room(content,z,power=1.):
    """content: 1280x720 RGB of what the screen shows. z=0 the whole room, z=1 the screen fills the frame."""
    if z>=.999: return content
    c=np.asarray(content,np.float32); avg=c.reshape(-1,3).mean(0)/255*power; warped=np.asarray(content.transform((2560,1440),Image.PERSPECTIVE,PC,Image.BICUBIC),np.float32)
    rm=PLATE+LIT*(avg[None,None,:]*1.25); out=rm*(1-SMASK)+(warped*power+255*GLARE)*SMASK; im=Image.fromarray(np.clip(out,0,255).astype(np.uint8))
    cw=SB[2]-SB[0]; ch=cw*9/16; cyc=(SB[1]+SB[3])/2; full=(0,0,2560,1440); tight=(SB[0],cyc-ch/2,SB[2],cyc+ch/2); e=ez(z); r=[lerp(full[i],tight[i],e) for i in range(4)]
    fr=im.transform((W,H),Image.EXTENT,tuple(r),Image.BICUBIC); k=ramp(z,.86,1.)
    return Image.blend(fr,content,k) if k>0 else fr
def zoom_of(t,ins,outs):            # ins/outs: lists of (time, duration) for pushing in to the screen and pulling back to the room
    z=0.
    for kind,(a,dur) in sorted([('i',x) for x in ins]+[('o',x) for x in outs],key=lambda q:q[1][0]):
        if t>=a: z=ramp(t,a,a+dur) if kind=='i' else 1-ramp(t,a,a+dur)
    return z
# ---------------- plotting helper ----------------
class Plot:
    def __init__(s,x0,y0,w,h,xr,yr,logx=False): s.b=(x0,y0,w,h); s.xr=xr; s.yr=yr; s.lg=logx
    def X(s,v):
        a,b=s.xr
        if s.lg: return s.b[0]+(np.log(v)-np.log(a))/(np.log(b)-np.log(a))*s.b[2]
        return s.b[0]+(v-a)/(b-a)*s.b[2]
    def Y(s,v): a,b=s.yr; return s.b[1]+s.b[3]-(v-a)/(b-a)*s.b[3]
    def axes(s,d,a=1.,xl='',yl=''):
        x0,y0,w,h=s.b; ln(d,[(x0,y0),(x0,y0+h),(x0+w,y0+h)],DIM,a,1.5); tx(d,x0+w/2,y0+h+34,xl,24,DIM,a); tx(d,x0-14,y0-36,yl,24,DIM,a,'la')
    def curve(s,d,xs,ys,col,a=1.,w=3.5,upto=1.):
        n=max(2,int(len(xs)*upto)); ln(d,[(s.X(x),s.Y(y)) for x,y in zip(xs[:n],ys[:n])],col,a,w)
    def tick(s,d,v,lab,a=1.,axis='x'):
        x0,y0,w,h=s.b
        if axis=='x': ln(d,[(s.X(v),y0+h),(s.X(v),y0+h+7)],DIM,a,1.5); tx(d,s.X(v),y0+h+9,lab,20,DIM,a)
        else: ln(d,[(x0-7,s.Y(v)),(x0,s.Y(v))],DIM,a,1.5); tx(d,x0-12,s.Y(v),lab,20,DIM,a,'rm')
# ================= the scenes (each returns the 2x screen image) =================
def sc_title(t):
    c=C('b1'); im=canvas(); d=D(im); a=win(t,c[0]-1.5,c[1]+6,1.2); tx(d,W/2,250,'The First Face',92,CREAM,a,'ma',RG); tx(d,W/2,380,'how one face becomes the measure of all the others',34,GOLD,a*ramp(t,c[1]-.5,c[1]+1))
    face(d,W/2,560,150,CARE[0],GOLD,a*.0); return im
def sc_newborn(t):
    c=C('b2'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); title(d,'Minutes old',a)
    for k,(cx,lab) in enumerate(((400,'face-like'),(880,'the same parts, scrambled'))):
        pts=[(cx+60*np.cos(q)*1.0,330+78*np.sin(q)) for q in np.linspace(0,2*np.pi,60)]; ln(d,pts+[(cx-6,408),(cx-6,470),(cx+6,470),(cx+6,408)],CREAM,a,3)
        bl=[(-22,-22),(22,-22),(0,24)] if k==0 else [(-18,30),(24,4),(-2,-34)]
        for bx,by in bl: pg(d,[(cx+bx-11,330+by-11),(cx+bx+11,330+by-11),(cx+bx+11,330+by+11),(cx+bx-11,330+by+11)],CREAM,a)
        tx(d,cx,486,lab,28,CREAM,a)
        g=ramp(t,c[0]+2.6,c[0]+6.0); ang=(.95 if k==0 else .55)*g; r0=150                     # how far the head turns to follow it (schematic, not to scale)
        ln(d,[(cx+r0*np.sin(q),250-r0*np.cos(q)+r0-70) for q in np.linspace(-ang,ang,40)],GOLD if k==0 else DIM,a,5)
    tx(d,W/2,108,'the newborn turns further to follow the pattern on the left',28,GOLD,ramp(t,c[0]+3.5,c[0]+4.5))
    cite(d,'Johnson, Dziurawiec, Ellis & Morton, Cognition, 1991  ·  drawing schematic',a); return im
def sc_diet(t):
    c=C('b3'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); title(d,'The first months: a few faces, close, and often',a); seq=_SEQ; step=.62; e=(t-(c[0]+.4))/step; n=int(max(0,e)); fr=e-n
    if 0<=n<len(seq):
        k=seq[n]; v=CARE[k] if k>=0 else OTHERS[n]; col=CARECOL[k] if k>=0 else CREAM; sz=lerp(250,330,ez(fr)) if k>=0 else 190; face(d,430,360,sz,v,col,a*np.sin(np.pi*min(1,fr*1.15))**.5,expr=.7,look=(.3*np.sin(t),0))
    cnt=[sum(1 for q in seq[:n+1] if q==j) for j in (0,1,2,-1)]; tot=max(1,n+1)
    for j,(nm,col) in enumerate((('first carer',GOLD),('second',VIR),('third',BLUE),('everyone else',CREAM))):
        y=250+j*72; tx(d,790,y-6,nm,26,col,a,'la'); pg(d,[(960,y),(960+250*cnt[j]/tot,y),(960+250*cnt[j]/tot,y+22),(960,y+22)],col,a*.9); tx(d,1222,y-4,f'{100*cnt[j]/tot:.0f}%',24,col,a,'ra')
    tx(d,790,560-28,f'meetings so far: {min(tot,len(seq))}',24,DIM,a,'la')
    note(d,'illustration: a simulated diet of faces',a); cite(d,'Jayaraman, Fausey & Smith, PLoS ONE, 2015  ·  Smith, Jayaraman, Clerkin & Yu, Trends Cogn. Sci., 2018',a); return im
_r=np.random.default_rng(1); _SEQ=[0]+[int(_r.choice([0,1,2,-1],p=[.63,.18,.09,.10])) for _ in range(120)]
def sc_mirror(t):
    c=C('b4'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); bl=float((t%4.3)<.14); ex=.55+.25*np.sin(t*.9)
    face(d,400,350,400,CARE[0],GOLD,a,expr=ex,blink=bl,look=(.5,.3)); g=ramp(t,c[1]-.2,c[1]+1.6)
    baby=np.array([.1,-1.4,-.2,.3,1.6,.0,-1.5,-.6]); face(d,880,420,190,baby,CREAM,a,expr=ex,blink=float(((t+.5)%4.3)<.14),look=(-.5,-.3))
    for sg in (-1,1): face(d,400+sg*400*(.15+.02*.8)+0,350-400*(.05+.014*.3)+3,26,baby,CREAM,g*.9,expr=ex,w=1.1)      # what she sees in the eyes: herself
    q=ramp(t,c[2]-.2,c[2]+1); tx(d,880,170,'“When I look I am seen, so I exist.”',38,CREAM,q); tx(d,880,224,'D. W. Winnicott, 1967',26,GOLD,q)
    cite(d,'Winnicott, Mirror-role of Mother and Family in Child Development, 1967',a); return im
def sc_still(t):
    c=C('b5'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); E=MJ['E']; n=len(E['seq']); t0=c[0]+1.0; t1=CE('b5',3)+1.5; e=np.clip((t-t0)/(t1-t0)*n,0,n-1e-6); i=int(e); phase='play' if i<30 else ('still' if i<50 else 'reunion')
    title(d,{'play':'Play','still':'The still face','reunion':'Reunion'}[phase],a)
    resp=E['seq'][i] and phase!='still'; ex=(.55+.35*np.sin(t*2.2)) if resp else .25; face(d,330,350,330,CARE[0],GOLD,a,expr=ex,blink=float((t%3.7)<.12) if phase!='still' else 0,look=(.4,.2) if phase!='still' else (0,0))
    by=np.array([.1,-1.4,-.2,.3,1.6,.0,-1.5,-.6]); up=E['surprise'][i]; face(d,330,585,0,by,CREAM,0)
    P=Plot(640,200,540,300,(0,n),(0,2.6)); P.axes(d,a,'the infant signals, again and again','surprise')
    for (a0,b0,lab) in ((0,30,'play'),(30,50,'still face'),(50,80,'reunion')):
        if a0==30: pg(d,[(P.X(a0),P.Y(2.6)),(P.X(b0),P.Y(2.6)),(P.X(b0),P.Y(0)),(P.X(a0),P.Y(0))],CREAM,.07*a)
        tx(d,P.X((a0+b0)/2),P.Y(2.6)+8,lab,22,DIM,a)
    xs=list(range(i+1)); P.curve(d,xs,E['surprise'][:i+1],WARM,a,3.5); dot(d,P.X(i),P.Y(E['surprise'][i]),6,WARM,a)
    note(d,'illustration: a learner that expects an answer, and how surprised it is',a); cite(d,'paradigm: Tronick, Als, Adamson, Wise & Brazelton, 1978',a); return im
_PCA=None
def proj():
    global _PCA
    if _PCA is None:
        X=OTHERS[:160]; u,s,vt=np.linalg.svd(X-X.mean(0),full_matrices=False); _PCA=vt[:2]
    return _PCA
def sc_space(t):
    c=C('b6'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); title(d,'Face space',a); V=proj(); cx,cy,sc=640,350,118
    Pp=OTHERS[:40]@V.T; rx=np.argsort(np.argsort(Pp[:,0]))/39-.5; ry=np.argsort(np.argsort(Pp[:,1]))/39-.5; pos=[(cx+rx[k]*1060,cy+ry[k]*400) for k in range(40)]
    for k in range(40):
        g=ramp(t,c[0]+.3+k*.08,c[0]+.9+k*.08); x,y=pos[k]
        if abs(x-cx)<120 and abs(y-cy)<130: continue
        face(d,x,y,82,OTHERS[k],CREAM,a*g*.8,expr=.45,w=1.2)
    gN=ramp(t,c[0]+4.5,c[0]+6); face(d,cx,cy-10,150,np.zeros(8),GOLD,a*gN,expr=.45,w=2.4); tx(d,cx,cy+78,'the average of all she has met',24,GOLD,a*gN)
    g2=ramp(t,c[1]-.2,c[1]+1.2)
    for k in (3,11,20,34,27):
        x,y=pos[k]
        if abs(x-cx)<120 and abs(y-cy)<130: continue
        ln(d,[(cx,cy),(lerp(cx,x,g2),lerp(cy,y,g2))],GOLD,a*.6*g2,1.6)
    tx(d,W/2,104,'a face is known by how it differs from the centre',28,GOLD,g2)
    cite(d,'Valentine, QJEP, 1991  ·  Leopold, O’Toole, Vetter & Blanz, Nature Neuroscience, 2001',a); return im
def sc_narrow(t):
    c=C('b7'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); title(d,'Tuning has a price',a); B=MJ['B']; ages=['3 months','6 months','9 months']; x0=250
    P=Plot(x0,190,330,300,(0,3),(.45,.8));
    for (lo,nm,col,key) in ((0,'faces like those she meets',GOLD,'own'),(1,'faces unlike them',BLUE,'other')):
        px=x0+lo*430; ln(d,[(px,190),(px,490),(px+330,490)],DIM,a,1.5); tx(d,px+165,150,nm,27,col,a); ln(d,[(px,P.Y(.5)),(px+330,P.Y(.5))],DIM,a*.6,1); tx(d,px+334,P.Y(.5)-12,'chance',18,DIM,a,'la')
        for j,ag in enumerate(ages):
            g=ramp(t,c[0]+1.2+j*1.6,c[0]+2.2+j*1.6) if lo==0 else ramp(t,c[0]+1.6+j*1.6,c[0]+2.6+j*1.6); v=B[ag][key]; bx=px+40+j*98; top=lerp(490,P.Y(v),g)
            pg(d,[(bx,490),(bx,top),(bx+62,top),(bx+62,490)],col,a*.9); tx(d,bx+31,498,ag,20,DIM,a); tx(d,bx+31,top-30,f'{100*v:.0f}%',22,col,a*g)
    tx(d,W/2,104,'told apart correctly, in a simple model with a fixed budget of sensitivity',26,CREAM,a*.9)
    note(d,'illustration: our model, not the published data',a); cite(d,'findings: Pascalis, de Haan & Nelson, Science, 2002  ·  Kelly et al., Psychological Science, 2007',a); return im
def sc_anchor(t):
    c=C('b8'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); title(d,'Is the first face an anchor for life?',a); A=MJ['A']; P=Plot(230,170,760,330,(1,5000),(0,1),logx=True); P.axes(d,a,'faces met so far','share of the reference')
    for v,l in ((1,'1'),(10,'10'),(100,'100'),(1000,'1,000'),(5000,'5,000')): P.tick(d,v,l,a)
    for v in (0,.5,1): P.tick(d,v,f'{int(v*100)}%',a,'y')
    u1=ramp(t,c[1]-.3,c[1]+4.5); P.curve(d,A['curve_n'],A['curve_glimpse'],BLUE,a,4,u1); tx(d,P.X(14),P.Y(.13)-40,'the first glimpse',26,BLUE,a*ramp(t,c[1]+1,c[1]+2),'la')
    tx(d,1010,P.Y(0)-30,'0.02%',24,BLUE,a*ramp(t,c[1]+4.2,c[1]+5),'la')
    u2=ramp(t,c[2]-.3,c[2]+4.5); P.curve(d,A['curve_n'],A['curve_person'],GOLD,a,4,u2); tx(d,P.X(60),P.Y(.72),'the first person, who keeps coming back',26,GOLD,a*ramp(t,c[2]+1,c[2]+2),'la')
    tx(d,1010,P.Y(A['first_person'][3])-14,f"{100*A['first_person'][3]:.0f}%",24,GOLD,a*ramp(t,c[2]+4.2,c[2]+5),'la')
    tx(d,W/2,104,'primacy fades  ·  presence stays',30,GOLD,ramp(t,c[3]-.2,c[3]+1))
    note(d,'illustration: the reference as a running average of a simulated life of faces',a); cite(d,'about 5,000 faces known: Jenkins, Dowsett & Burton, Proc. R. Soc. B, 2018',a); return im
def sc_attach(t):
    c=C('b9'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); title(d,'A base to go out from',a); bx,by=330,360; face(d,bx,by,170,CARE[0],GOLD,a,expr=.6,blink=float((t%4.1)<.12)); tx(d,bx,by+112,'the base',24,GOLD,a)
    e=max(0,t-(c[1]-.5)); k=e/3.4; n=int(k); f=k-n; pts=[]                         # each outing goes further, and comes back
    for j in range(min(n,3)+1):
        R_=60+45*j; uu=np.linspace(0,1 if (j<n or n>3) else f,60); pts+=[(bx+110+R_*1.1*(1-np.cos(2*np.pi*u)),by-R_*.6*np.sin(2*np.pi*u)) for u in uu]
    if len(pts)>1 and t>c[1]-.5: ln(d,pts,CREAM,a*.8,2.2); dot(d,pts[-1][0],pts[-1][1],9,CREAM,a)
    tx(d,1030,170,'internal working model',34,CREAM,ramp(t,c[0]+1,c[0]+2)); tx(d,1030,214,'John Bowlby, 1969',24,GOLD,ramp(t,c[0]+1.4,c[0]+2.4))
    tx(d,1030,290,'secure base',34,CREAM,ramp(t,c[1],c[1]+1)); tx(d,1030,334,'Mary Ainsworth, 1978',24,GOLD,ramp(t,c[1]+.4,c[1]+1.4))
    tx(d,1030,410,'mind-mindedness',34,CREAM,ramp(t,c[2],c[2]+1)); tx(d,1030,454,'Elizabeth Meins, 2001',24,GOLD,ramp(t,c[2]+.4,c[2]+1.4))
    note(d,'drawing schematic',a); return im
def sc_triplet(t):
    c=C('b10'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); title(d,'How a machine learns faces',a); Cc=MJ['C']; Z0=np.array(Cc['before']); Z1=np.array(Cc['after']); lab=Cc['label']; u=ramp(t,c[1]+2.0,CE('b10',1)+2.5); Z=Z0+(Z1-Z0)*u
    cols=[GOLD,VIR,BLUE,WARM,CREAM,(190,140,230)]; cx,cy,sc=430,350,82
    for i,(x,y) in enumerate(Z): dot(d,cx+x*sc,cy+y*sc*.85,8,cols[lab[i]],a*.9)
    A_,P_,N_=0,3,20; pa=(cx+Z[A_][0]*sc,cy+Z[A_][1]*sc*.85); pp=(cx+Z[P_][0]*sc,cy+Z[P_][1]*sc*.85); pn=(cx+Z[N_][0]*sc,cy+Z[N_][1]*sc*.85); g=ramp(t,c[1]-.2,c[1]+1)
    ring(d,pa[0],pa[1],15,CREAM,a*g,2.5); ln(d,[pa,pp],GOLD,a*g*.9,2.5); ln(d,[pa,pn],DIM,a*g*.9,2); tx(d,pa[0],pa[1]-44,'anchor',24,CREAM,a*g); tx(d,pp[0]+14,pp[1]+8,'same person: pull',22,GOLD,a*g,'la'); tx(d,pn[0]+14,pn[1]+8,'someone else: push',22,DIM,a*g,'la')
    P=Plot(850,220,300,220,(0,len(Cc['loss'])),(0,2.6)); P.axes(d,a,'training','error'); P.curve(d,list(range(len(Cc['loss']))),Cc['loss'],WARM,a,3.5,max(.02,u))
    tx(d,1000,512,f"nearest neighbour is the same person: {100*lerp(Cc['same_neighbour_before'],Cc['same_neighbour_after'],u):.0f}%",22,CREAM,a)
    note(d,'illustration: six people, eight pictures each, in a two-dimensional toy',a); cite(d,'method: Schroff, Kalenichenko & Philbin (FaceNet), CVPR, 2015',a); return im
def sc_drift(t):
    c=C('b10'); im=canvas(); d=D(im); a=1.; title(d,'The stored anchor goes stale',a); Dd=MJ['D']; cols=[GOLD,VIR,BLUE,WARM]; cx,cy,sc=470,360,78; u=ramp(t,c[2]+1.0,c[2]+5.5); v=ramp(t,c[3]+.6,c[3]+3.6)
    for k in range(4):
        o=np.array(Dd['old'][k]); oa=np.array(Dd['old_after'][k]); P_=o+(oa-o)*u
        for x,y in P_: dot(d,cx+x*sc,cy-y*sc*.8,4,cols[k],a*.55)
        pr=np.array(Dd['proto'][k]); cp=np.array(Dd['comp'][k]); s=pr+(cp-pr)*v; X_=cx+s[0]*sc; Y_=cy-s[1]*sc*.8
        ln(d,[(X_-13,Y_),(X_+13,Y_)],CREAM,a,3.5); ln(d,[(X_,Y_-13),(X_,Y_+13)],CREAM,a,3.5); ring(d,X_,Y_,17,cols[k],a,2.5)
        if v>0: ln(d,[(cx+pr[0]*sc,cy-pr[1]*sc*.8),(X_,Y_)],CREAM,a*.4,1.5)
    acc=lerp(1.0,Dd['stale'],u) if v<=0 else lerp(Dd['stale'],Dd['compensated'],v)
    tx(d,960,230,'old faces still recognised',26,CREAM,a); tx(d,960,270,f'{100*acc:.0f}%',84,GOLD if v>.9 or u<.05 else WARM,a,'ma',RG)
    tx(d,960,400,'+  the stored anchors',24,CREAM,a); tx(d,960,436,'·  the faces themselves, as now seen',24,DIM,a)
    tx(d,960,500,'move the anchors by the shift seen in today’s faces',24,GOLD,ramp(t,c[3]+.2,c[3]+1.2))
    note(d,'illustration: four classes in a two-dimensional toy',a); cite(d,'method: Yu et al., Semantic Drift Compensation, CVPR, 2020',a); return im
def sc_child(t):
    c=C('b10'); im=canvas(); d=D(im); a=1.; q=ramp(t,c[4]-.4,c[4]+.6); tx(d,W/2,220,'61 hours',120,CREAM,q,'ma',RG); tx(d,W/2,372,'of one child’s view of the world, from 6 to 25 months',32,GOLD,q); tx(d,W/2,430,'enough for a model to learn its first words',32,CREAM,q*ramp(t,c[4]+2,c[4]+3))
    cite(d,'Vong, Wang, Orhan & Lake, Science, 2024',q); return im
def sc_grow(t):
    c=C('b11'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); title(d,'Growing up',a); t0=c[0]; t1=CE('b11',1)+1; u=np.clip((t-t0)/(t1-t0),0,1); age=25*u**1.4; nfaces=int(5000*u**1.6)
    ln(d,[(120,560),(1160,560)],DIM,a,1.5)
    for yv in (0,5,11,18,25): x=120+1040*(yv/25)**(1/1.4); ln(d,[(x,553),(x,567)],DIM,a,1.5); tx(d,x,520,str(yv),22,DIM,a)
    tx(d,1176,520,'years',22,DIM,a,'la'); xa=120+1040*u; dot(d,xa,560,8,GOLD,a)
    wgt=np.exp(-nfaces/900); nv=CARE[0]*(.15+.8*wgt); face(d,640,300,250,nv,GOLD,a,expr=.5,blink=float((t%4.4)<.12)); tx(d,640,452,'the reference she carries',24,GOLD,a)
    for j in range(7):                                                     # faces streaming past
        ph=((t*.33+j/7)%1); k=(int(t*.33+j/7)*7+j)%300; side=-1 if j%2 else 1; x=640+side*lerp(560,200,ph); y=190+ (j%4)*62; face(d,x,y,lerp(46,84,ph),OTHERS[k],CREAM,a*np.sin(np.pi*ph)*.8*min(1,u*6),expr=.45,w=1.0)
    tx(d,1160,96,f'faces known: {nfaces:,}',26,CREAM,a,'ra')
    g=ramp(t,c[2]-.4,c[2]+.6)
    if g>0:
        d.rectangle([0,150*Q,W*Q,500*Q],fill=BG+(int(235*g),)); F_=MJ['F']; mx=max(F_[k]['error'] for k in ('held hard','balanced','let go'))
        for j,(k,lab) in enumerate((('held hard','held too hard'),('balanced','in balance'),('let go','let go'))):
            gg=g*ramp(t,(c[2],c[3]-.3,c[2]+.55*(CE('b11',2)-c[2]))[j],(c[2],c[3]-.3,c[2]+.55*(CE('b11',2)-c[2]))[j]+.8); x=330+j*310; hgt=230*F_[k]['error']/mx
            pg(d,[(x-50,470),(x-50,470-hgt),(x+50,470-hgt),(x+50,470)],GOLD if k=='balanced' else WARM,gg*.9); tx(d,x,476,lab,26,CREAM,gg); tx(d,x,470-hgt-34,f"{F_[k]['error']:.2f}",24,CREAM,gg)
        tx(d,W/2,176,'how wrongly she reads the next face (lower is better)',26,CREAM,g)
    note(d,'illustration: a simulated life of faces',a); return im
def sc_translate(t):
    c=C('b12'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); title(d,'Each of us rebuilds it',a); src=OTHERS[5]*1.2; nA=CARE[1]*.9; nB=CARE[2]*.9; g=ramp(t,c[0]+1.0,c[0]+3.0)
    face(d,640,250,200,src,CREAM,a,expr=.5); tx(d,640,372,'the face that arrives',22,DIM,a)
    for sg,nv,col in ((-1,nA,VIR),(1,nB,BLUE)):
        x=640+sg*400; seen=src+(nv-src)*.45*g; face(d,x,420,200,seen,col,a*g,expr=.5); ln(d,[(640+sg*110,300),(x-sg*110,380)],col,a*g*.6,1.6); tx(d,x,542,'as one person sees it' if sg<0 else 'as another does',22,col,a*g)
        face(d,x,180,70,nv,col,a*.7,expr=.45,w=1.0); tx(d,x,226,'her own centre' if sg<0 else 'his own centre',20,col,a*.7)
    tx(d,W/2,104,'all understanding is translation',30,GOLD,ramp(t,c[1]-.2,c[1]+1)); note(d,'drawing schematic',a); return im
def sc_love(t):
    c=C('b13'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); q=win(t,c[0]-.6,c[2]-.4); tx(d,W/2,210,QUOTE_HOOKS[0],40,CREAM,q); tx(d,W/2,270,QUOTE_HOOKS[1],26,GOLD,q)
    g=ramp(t,c[1]-.3,c[1]+1); face(d,470,440,170,CARE[1],VIR,q*g,expr=.65,look=(.6,0)); face(d,810,440,170,CARE[2],BLUE,q*g,expr=.65,look=(-.6,0))
    q2=ramp(t,c[2]-.2,c[2]+.8); tx(d,W/2,230,'equanimity',64,CREAM,q2,'ma',RG); tx(d,W/2,330,'“an even-minded mental state … toward all experiences or objects,',30,CREAM,q2); tx(d,W/2,372,'regardless of their origin or their affective valence”',30,CREAM,q2); tx(d,W/2,430,'Desbordes et al., Mindfulness, 2015',24,GOLD,q2); return im
QUOTE_HOOKS=('“we would all love better if we used it as a verb”','bell hooks, All About Love, 2000')
def sc_close(t):
    c=C('b15'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2)*(1-ramp(t,CE('b15',2)+2.5,CE('b15',2)+4.5)); adult=CARE[0]*.5+OTHERS[9]*.6; baby=np.array([-.3,-1.4,.2,-.2,1.6,.2,-1.5,-.4]); g=ramp(t,c[1]-.5,c[1]+1.5)
    face(d,430,350,360,adult,GOLD,a,expr=.5+.2*g,blink=float((t%4.2)<.12),look=(.5,.3)); face(d,900,430,180,baby,CREAM,a*ramp(t,c[0]+.5,c[0]+2),expr=.4+.3*g,look=(-.5,-.3))
    for sg in (-1,1): face(d,430+sg*360*(.15+.02*adult[3]),350-360*(.05+.014*adult[2])+3,24,baby,CREAM,a*g*.9,w=1.1)
    return im
SONG=None
def sc_song(t):
    c=C('b14'); im=canvas(); d=D(im); q=win(t,c[0]-.6,CE('b14',len(C('b14'))-1)+1.5)
    for j,(l1,l2) in enumerate(SONGS): tx(d,W/2,230+j*130,l1,38,CREAM,q*ramp(t,c[min(j,len(c)-1)]-.2,c[min(j,len(c)-1)]+.8)); tx(d,W/2,284+j*130,l2,24,GOLD,q*ramp(t,c[min(j,len(c)-1)],c[min(j,len(c)-1)]+1))
    return im
SONGS=[('“Letter to My Daughter”','Bat for Lashes, The Dream of Delphi, 2024')]
# ================= the programme: which scene is on the screen when =================
def programme(t):
    L=[(0,sc_title),(cue('b2',0)-1.2,sc_newborn),(cue('b3',0)-1.2,sc_diet),(cue('b4',0)-1.2,sc_mirror),(cue('b5',0)-1.2,sc_still),(cue('b6',0)-1.2,sc_space),(cue('b7',0)-1.2,sc_narrow),(cue('b8',0)-1.2,sc_anchor),(cue('b9',0)-1.2,sc_attach),
       (cue('b10',0)-1.2,sc_triplet),(cue('b10',2)-.8,sc_drift),(cue('b10',4)-.8,sc_child),(cue('b11',0)-1.2,sc_grow),(cue('b12',0)-1.2,sc_translate),(cue('b13',0)-1.2,sc_love)]
    if 'b14' in BASE and SONGS: L.append((cue('b14',0)-1.0,sc_song))
    L.append((cue('b15',0)-1.2,sc_close)); X=1.0; cur=0
    for i,(a,f) in enumerate(L):
        if t>=a-X/2: cur=i
    im=L[cur][1](t)
    if cur>0 and t<L[cur][0]+X/2: im=Image.blend(L[cur-1][1](t),im,ez((t-(L[cur][0]-X/2))/X))
    return fin(im)
def frame(t):
    c1=C('b1'); tot=TM['total']; INS=[(c1[0]+3.5,5.0),(cue('b6',0)-1.0,3.5),(cue('b10',0)-1.0,3.5),(cue('b13',0)-1.0,3.5)]; OUTS=[(cue('b6',0)-6.5,3.5),(cue('b10',0)-6.5,3.5),(cue('b13',0)-6.5,3.5),(CE('b15',2)+1.0,5.0)]
    OUTS=[o for o in OUTS if o[0]>c1[0]+9]; z=zoom_of(t,INS,OUTS); power=ramp(t,1.2,3.0)*(1-ramp(t,tot-4.5,tot-2.5)); return room(programme(t),z,power) if z<.999 else programme(t)
def one(args):
    i,t,out=args; frame(t).save(f'{out}/{i:05d}.jpg',quality=92); return i
if __name__=='__main__':
    a=float(sys.argv[1]); b=float(sys.argv[2]); stride=int(sys.argv[3]) if len(sys.argv)>3 else 1; out=S+'/frames'; os.makedirs(out,exist_ok=True)
    jobs=[(i,i/FPS,out) for i in range(int(a*FPS),int(b*FPS),stride)]
    with Pool(4) as p: list(p.imap_unordered(one,jobs,chunksize=4))
    print('frames',len(jobs))
