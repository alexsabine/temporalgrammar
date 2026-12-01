# Albion animated from one deterministic set of numbers. Usage: albion.py <segment> [stride]   (renders frames to seg_<name>/)
import numpy as np, json, os, sys
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from multiprocessing import Pool
S=os.path.dirname(os.path.abspath(__file__)); P='/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/images/8.webp'; FD='/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/scratchpad/clips/package/files/'
IT=lambda s: ImageFont.truetype(FD+'im-fell-english-latin-400-italic.woff',s); RG=lambda s: ImageFont.truetype(FD+'im-fell-english-latin-400-normal.woff',s)
W,H,FPS=1280,720,24; SRC=Image.open(P).convert('RGB')
R0=np.array([356,262,430,241.9]); R1=np.array([0,18,1106,622.1])
INK=(20,32,42); PAPER=(255,253,248); GOLD=(232,180,60); VIR=(13,122,112); WARM=(220,92,50); BLUE=(60,104,204); HAIR=(217,207,174)
TM=json.load(open(S+'/timing.json')); CUES=TM['cues']; SEC={s[0]:s for s in TM['secs']}; N=json.load(open(S+'/script.json')); BASE={}; k_=0
for ch in N: BASE[ch['id']]=k_; k_+=len(ch['text'])
cue=lambda sec,i: CUES[BASE[sec]+i][0]
ez=lambda u: (lambda v: v*v*(3-2*v))(min(1.,max(0.,u))); lerp=lambda a,b,u: a+(b-a)*u
def ramp(t,a,b): return ez((t-a)/(b-a)) if b>a else float(t>=a)
# ---------- the numbers ----------
rng=np.random.default_rng(1802); T=46; world=np.cumsum(rng.normal(0,1,T)); seen=world+rng.normal(0,1,T)
def follow(K):
    m=np.zeros(T); c=0.
    for t in range(T): c=c+K*(seen[t]-c); m[t]=c
    return m
M={'heavy':follow(.08),'light':follow(.97),'balance':follow(.618)}
def pair(Ka,Kb,n=14,seed=7,drift=.012):
    r=np.random.default_rng(seed); a,b=0.,1.; A=[a]; B=[b]
    for _ in range(n): a2=a+Ka*(b-a)+r.normal(0,drift); b2=b+Kb*(a-b)+r.normal(0,drift); a,b=a2,b2; A.append(a); B.append(b)
    return np.array(A),np.array(B)
PAIRS={'hold':pair(.08,.08),'letgo':pair(.9,.9),'mirror':pair(.02,.98),'balance':pair(.382,.618)}
# ---------- drawing ----------
class View:
    def __init__(s,rect): s.r=rect; s.k=W/rect[2]
    def pt(s,x,y): return ((x-s.r[0])*s.k,(y-s.r[1])*s.k)
    def base(s): return SRC.transform((W,H),Image.EXTENT,(s.r[0],s.r[1],s.r[0]+s.r[2],s.r[1]+s.r[3]),Image.BICUBIC)
YY,XX=np.mgrid[0:H,0:W].astype(np.float32)
def cone_light(im,heart,half,flood=0.,strength=1.):
    if strength<=0: return im
    ang=np.arctan2(XX-heart[0],-(YY-heart[1])); inside=np.clip((half-np.abs(ang))/.12,0,1); up=np.clip((heart[1]-YY)/70,0,1)
    keep=np.maximum(inside*up,np.clip((YY-heart[1]+150)/210,0,1)); a=np.asarray(im,np.float32); dim=a*(1-strength*.60*(1-keep))[:,:,None]
    soft=np.clip((heart[1]+60-YY)/420,0,1)**1.4; out=dim+(255-dim)*(flood*strength*soft*.86)[:,:,None]; return Image.fromarray(np.clip(out,0,255).astype(np.uint8))
def glows(im,items):           # items: (xy, radius, colour, alpha)
    g=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(g)
    for xy,r,col,a in items:
        if a>0.01: d.ellipse([xy[0]-r,xy[1]-r,xy[0]+r,xy[1]+r],fill=col+(int(255*min(1,a)),))
    return Image.alpha_composite(im.convert('RGBA'),g.filter(ImageFilter.GaussianBlur(11)))
def label(d,xy,s,f,a=1.,anchor='la',fill=PAPER,bg=INK,pad=7):
    if a<=.02: return
    b=d.textbbox(xy,s,font=f,anchor=anchor); d.rectangle([b[0]-pad,b[1]-pad,b[2]+pad,b[3]+pad],fill=bg+(int(160*a),)); d.text(xy,s,font=f,fill=fill+(int(255*a),),anchor=anchor)
def vessel(d,LH,RH,frac,halfw,depth,a=1.,flip=1.,fill=None):
    # the bowl hung from the line between his hands; its lowest point sits at 'frac' of the way from the carried hand to the arriving hand
    cx=lerp(LH[0],RH[0],frac); rim=lerp(LH[1],RH[1],frac)-4; xs=np.linspace(cx-halfw,cx+halfw,140); u=(xs-cx)/halfw; ys=rim+flip*depth*(1-u*u)
    pts=list(zip(xs,ys))
    if fill: d.polygon(pts,fill=fill)
    d.line(pts,fill=PAPER+(int(240*a),),width=5,joint='curve'); return (cx,rim+flip*depth)
def bell(d,LH,RH,sig,height,flip,a=1.):
    cx=(LH[0]+RH[0])/2; base=(LH[1]+RH[1])/2-4; xs=np.linspace(LH[0]+30,RH[0]-30,200); g=np.exp(-((xs-cx)/sig)**2/2); ys=base-flip*height*g
    pts=list(zip(xs,ys)); d.polygon(pts+[(xs[-1],base),(xs[0],base)],fill=GOLD+(int(70*a),)); d.line(pts,fill=PAPER+(int(240*a),),width=5,joint='curve'); return (cx,base-flip*height)
def graph(im,key,upto,x0,y0,w,h,label_,a=1.):
    if a<=.02: return im
    g=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(g); d.rectangle([x0,y0,x0+w,y0+h],fill=PAPER+(int(236*a),),outline=HAIR+(int(255*a),),width=2)
    lo,hi=min(world.min(),seen.min())-1,max(world.max(),seen.max())+1; X=lambda t: x0+22+t/(T-1)*(w-44); Y=lambda v: y0+h-16-(v-lo)/(hi-lo)*(h-58)
    n=int(upto); fr=upto-n
    def path(v):
        pts=[(X(t),Y(v[t])) for t in range(min(n+1,T))]
        if n+1<T and fr>0: pts.append((X(n+fr),Y(lerp(v[n],v[n+1],fr))))
        return pts
    for v,col in ((world,GOLD),(M[key],VIR)):
        pts=path(v)
        if len(pts)>1: d.line(pts,fill=col+(int(255*a),),width=5,joint='curve')
    d.text((x0+16,y0+8),'the world',font=IT(24),fill=(170,120,10,int(255*a))); d.text((x0+w-16,y0+8),label_,font=IT(24),fill=VIR+(int(255*a),),anchor='ra')
    return Image.alpha_composite(im.convert('RGBA'),g)
def bars(im,a):
    if a<=.02: return im
    g=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(g); x0,y0,w,h=70,150,520,250; d.rectangle([x0,y0,x0+w,y0+h],fill=PAPER+(int(238*a),),outline=HAIR+(int(255*a),),width=2)
    d.text((x0+18,y0+12),'how far each one walks',font=IT(27),fill=INK+(int(255*a),)); X=lambda v: x0+200+v*150
    d.line([(X(1),y0+56),(X(1),y0+h-14)],fill=GOLD+(int(255*a),),width=4); d.text((X(1),y0+h-12),'',font=IT(20))
    d.text((X(1)+8,y0+50),'the world',font=IT(22),fill=(170,120,10,int(255*a)))
    for i,(nm,v) in enumerate((('holds too hard',.22),('balance',1.0),('holds too lightly',1.66))):
        yy=y0+92+i*50; d.text((x0+18,yy-4),nm,font=IT(24),fill=INK+(int(255*a),)); d.rectangle([X(0),yy,X(v*a),yy+22],fill=VIR+(int(235*a),))
    return Image.alpha_composite(im.convert('RGBA'),g)
def taiji(im,cx,cy,r,a):
    if a<=.02: return im
    g=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(g); A=int(235*a); lt=PAPER+(A,); dk=INK+(A,)
    d.pieslice([cx-r,cy-r,cx+r,cy+r],90,270,fill=dk); d.pieslice([cx-r,cy-r,cx+r,cy+r],270,90,fill=lt)
    d.ellipse([cx-r/2,cy-r,cx+r/2,cy],fill=lt); d.ellipse([cx-r/2,cy,cx+r/2,cy+r],fill=dk); d.ellipse([cx-r/8,cy-r/2-r/8,cx+r/8,cy-r/2+r/8],fill=dk); d.ellipse([cx-r/8,cy+r/2-r/8,cx+r/8,cy+r/2+r/8],fill=lt)
    d.ellipse([cx-r,cy-r,cx+r,cy+r],outline=HAIR+(A,),width=3); return Image.alpha_composite(im.convert('RGBA'),g)
SET={'heavy':dict(K=.08,half=.09,flood=0,hw=64,dp=170),'light':dict(K=.97,half=3.3,flood=.6,hw=440,dp=16),'balance':dict(K=.618,half=.62,flood=0,hw=430,dp=72)}
def mixset(a,b,u): return {q:lerp(SET[a][q],SET[b][q],u) for q in SET[a]}
def lean(t,v,st,key=None,gp=0,ga=0,glabel='',numbers=1.,pulse_t=None,bar_a=0,breathe=0):
    im=v.base(); LH=v.pt(118,372); RH=v.pt(990,378); HEART=v.pt(566,512)
    im=cone_light(im,HEART,st['half'],st['flood']); g=ImageDraw.Draw(im.convert('RGBA'))
    ov=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(ov); d.line([LH,RH],fill=PAPER+(120,),width=2)
    dp=st['dp']*(1+breathe); bot=vessel(d,LH,RH,st['K']*.62+.19,st['hw']*(1-.25*breathe) if st['hw']<200 else st['hw'],dp)
    im=Image.alpha_composite(im.convert('RGBA'),ov); pos=(bot[0],bot[1]-13)
    it=[(LH,40,WARM,.7),(RH,40,BLUE,.7),(pos,22,GOLD,.95)]
    if pulse_t is not None:                 # what arrives travels in along the open arm at each meeting
        ph=pulse_t%1.0; px=lerp(RH[0],pos[0],ez(ph)); py=lerp(RH[1],pos[1]-10,ez(ph)); it.append(((px,py),13,BLUE,.9*np.sin(np.pi*ph)))
    im=glows(im,it); d=ImageDraw.Draw(im,'RGBA')
    if numbers>0: label(d,(40,36),f"keeps {1-st['K']:.2f}   ·   gives {st['K']:.2f}",IT(30),numbers)
    if key: im=graph(im,key,gp,W-476,H-296,446,176,glabel,ga)
    im=bars(im,bar_a); return im.convert('RGB')
# ---------- the segments (t is seconds from the start of the film) ----------
def seg_a1(t):
    t0=0; t1=cue('a2',0)-.5; u=ramp(t,t0+1,cue('a1',3)); r=R0+(R1-R0)*(u*.9+.1*(t-t0)/(t1-t0)); v=View(r); im=v.base(); LH=v.pt(118,372); RH=v.pt(990,378); HEART=v.pt(566,512)
    aL=ramp(t,cue('a1',1)-.3,cue('a1',1)+1.2); aR=ramp(t,cue('a1',2)-.3,cue('a1',2)+1.2); aM=ramp(t,cue('a1',3)-.2,cue('a1',3)+1.2)
    ov=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(ov)
    if aM>0: d.line([LH,RH],fill=PAPER+(int(140*aM),),width=2)
    im=Image.alpha_composite(im.convert('RGBA'),ov); sway=.5+.2*np.sin((t-cue('a1',3))*1.3)*aM; pos=(lerp(LH[0],RH[0],sway),lerp(LH[1],RH[1],sway)+2)
    im=glows(im,[(LH,44,WARM,.8*aL),(RH,44,BLUE,.8*aR),(pos,22,GOLD,.95*aM)]); d=ImageDraw.Draw(im,'RGBA')
    label(d,(LH[0]-4,LH[1]-62),'all he has been',IT(30),aL); label(d,(RH[0]+4,RH[1]-62),'whatever comes',IT(30),aR,anchor='ra'); return im.convert('RGB')
def seg_a4(t):                              # the bell lives between his hands; turned over, it is the bowl
    v=View(R1); im=v.base(); LH=v.pt(118,372); RH=v.pt(990,378); c=cue('a4',3); flip=lerp(1,-1,ramp(t,c+2.2,c+5.2)); ov=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(ov); d.line([LH,RH],fill=PAPER+(120,),width=2)
    top=bell(d,LH,RH,150,150,flip); im=Image.alpha_composite(im.convert('RGBA'),ov); a=ramp(t,c+4.6,c+6); cx=(LH[0]+RH[0])/2
    im=glows(im,[(LH,40,WARM,.7),(RH,40,BLUE,.7),((cx,top[1]-13 if flip<0 else top[1]),22,GOLD,.95*a)]); d=ImageDraw.Draw(im,'RGBA')
    label(d,(LH[0]-4,LH[1]-62),'what is carried',IT(30),1); label(d,(RH[0]+4,RH[1]-62),'what is met',IT(30),1,anchor='ra'); return im.convert('RGB')
def seg_a5(t):
    v=View(R1); LH=v.pt(118,372); RH=v.pt(990,378); HEART=v.pt(566,512); cB=cue('a5',3); sv=ramp(t,cB+.3,cB+2.2)*(1-ramp(t,cB+4.6,cB+6.4)); st=mixset('balance','heavy',sv)
    im=cone_light(v.base(),HEART,lerp(3.3,st['half'],max(sv,0)) if sv>0 else 3.3,0,strength=sv)
    ov=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(ov); d.line([LH,RH],fill=PAPER+(120,),width=2); cx=(LH[0]+RH[0])/2; bot=vessel(d,LH,RH,.5,430,72)
    aD=ramp(t,cue('a5',1)+3.0,cue('a5',1)+4.2); d.line([(cx,bot[1]-150),(cx,bot[1]-12)],fill=PAPER+(int(230*aD),),width=4)
    im=Image.alpha_composite(im.convert('RGBA'),ov); im=glows(im,[(LH,40,WARM,.7),(RH,40,BLUE,.7),((cx,bot[1]-13),22,GOLD,.95)]); d=ImageDraw.Draw(im,'RGBA')
    label(d,(cx+16,bot[1]-150),'doing',IT(30),aD); label(d,(cx+250,bot[1]-36),'being',IT(30),ramp(t,cue('a5',1)+4.0,cue('a5',1)+5.2))
    im=taiji(im,W-150,150,70,ramp(t,cue('a5',1)+5.6,cue('a5',1)+7)*(1-ramp(t,cB-.6,cB+.6))); return im.convert('RGB')
def run_case(t,key,sec,prev=None,blend=3.0,label_=''):
    t0=cue(sec,0)-.5; u=ramp(t,t0,t0+blend); st=mixset(prev,key,u) if prev else SET[key]; gs=cue(sec,1); dur=(SEC[sec][2]+1.5)-gs; gp=np.clip((t-gs)/dur*(T-1),0,T-1)
    return lean(t,View(R1),st,key,gp,ramp(t,gs-.6,gs+.6),label_,pulse_t=(t-t0)/.62)
def seg_a6(t): return run_case(t,'heavy','a6','balance',5.0,'him: falls behind')
def seg_a7(t): return run_case(t,'light','a7','heavy',4.0,'him: chases every flicker')
def seg_a8(t):
    t0=cue('a8',0)-.5; u=ramp(t,t0,t0+4); st=mixset('light','balance',u); gs=cue('a8',1); ge=cue('a8',4)-1; gp=np.clip((t-gs)/(ge-gs)*(T-1),0,T-1); br=.18*np.sin((t-t0)/.62*2*np.pi)*ramp(t,t0+4,t0+6)
    return lean(t,View(R1),st,'balance',gp,ramp(t,gs-.6,gs+.6)*(1-ramp(t,cue('a8',4)-.8,cue('a8',4)+.4)),'him: keeps pace',pulse_t=(t-t0)/.62,bar_a=ramp(t,cue('a8',4)+.2,cue('a8',4)+2.2),breathe=br)
def seg_a9(t):
    c0,c1,c2=cue('a9',0),cue('a9',1),cue('a9',2); u1=ramp(t,c0-.4,c0+2.2); u2=ramp(t,c1-.4,c1+2.2); u3=ramp(t,c2-.4,c2+2.6)
    st=mixset('balance','heavy',u1); 
    if u2>0: st=mixset('heavy','light',u2)
    if u3>0: st=mixset('light','balance',u3)
    return lean(t,View(R1),st,numbers=0,pulse_t=(t-c0)/.62)
def seg_a10(t):
    s=.5; a=View(R1).base().resize((int(W*s),int(H*s))); b=a.transpose(Image.FLIP_LEFT_RIGHT); im=Image.new('RGB',(W,H),PAPER); y0=150; im.paste(a,(0,y0)); im.paste(b,(W//2,y0)); im=im.convert('RGBA')
    hx,hy=View(R1).pt(566,512); A=(hx*s,y0+hy*s); B=(W-hx*s,y0+hy*s)
    order=[('hold',cue('a10',1),'both hold hard'),('letgo',cue('a10',2),'both let go'),('mirror',cue('a10',3),"one's picture becomes the other"),('balance',cue('a10',5),'each gives, each keeps')]
    cur=None
    for i,(k,c,nm) in enumerate(order):
        if t>=c-.4: cur=(k,c,nm,order[i+1][1]-.4 if i+1<len(order) else 1e9)
    d=ImageDraw.Draw(im,'RGBA'); d.line([A,B],fill=INK+(150,),width=2); d.text((W/2,52),'Two who meet',font=RG(46),fill=INK,anchor='ma')
    X=lambda q: lerp(A[0],B[0],q)
    if cur is None: it=[(A,24,WARM,.9),(B,24,BLUE,.9)]
    else:
        k,c,nm,end=cur; pa,pb=PAIRS[k]; step=.75; e=np.clip((t-c)/step,0,len(pa)-1-1e-6); n=int(e); fr=ez(e-n); xa=lerp(pa[n],pa[n+1],fr); xb=lerp(pb[n],pb[n+1],fr); fade=ramp(t,c-.4,c+.5)
        for q in range(n+1): d.ellipse([X(pa[q])-4,A[1]-4,X(pa[q])+4,A[1]+4],fill=WARM+(110,)); d.ellipse([X(pb[q])-4,A[1]-4,X(pb[q])+4,A[1]+4],fill=BLUE+(110,))
        it=[((X(xa),A[1]),24,WARM,.95),((X(xb),A[1]),24,BLUE,.95)]; label(d,(W/2,112),nm,IT(31),fade,anchor='ma',fill=INK,bg=PAPER)
    im=glows(im,it); return im.convert('RGB')
PATH=np.array([(118,372),(300,425),(452,455),(566,512),(690,452),(840,420),(990,378)],float); _seg=np.linalg.norm(np.diff(PATH,axis=0),axis=1); _cum=np.concatenate([[0],np.cumsum(_seg)])/_seg.sum()
def along(s): s=min(1.,max(0.,s)); i=min(len(_seg)-1,int(np.searchsorted(_cum,s,side='right')-1)); u=(s-_cum[i])/(_cum[i+1]-_cum[i]); return PATH[i]+(PATH[i+1]-PATH[i])*u
def seg_a11(t):
    t0=cue('a11',0)-1.2; t1=TM['total']; u=(t-t0)/(t1-t0); r=R1+(np.array([40,40,1026,577.1])-R1)*(1-ez(u)); v=View(r); HEART=v.pt(566,512); im=cone_light(v.base(),HEART,.62,0,strength=.9*(1-ramp(t,cue('a11',2),cue('a11',2)+5)))
    c=cue('a11',1); s=ramp(t,c,c+9.5); edge=np.sin(np.pi*s)**.6; it=[]
    for j in range(14):
        sj=s-j*.013; a=.8*edge*(1-j/14)**1.5
        if sj>0: it.append((v.pt(*along(sj)),17,WARM,a)); it.append((v.pt(*along(1-sj)),17,BLUE,a))
    it.append((HEART,40,GOLD,.6*np.exp(-((s-.5)/.12)**2)))
    return glows(im,it).convert('RGB')
FEST=Image.open('/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/images/10.webp').convert('RGB')
def seg_fest(t):
    c=[cue('a10b',i) for i in range(9)]
    KEY=[(c[0]-1.7,(0,0,1436,808)),(c[0]+6,(45,100,1300,731)),(c[1]+1.5,(640,300,640,360)),(c[2]-.5,(640,300,640,360)),(c[2]+2,(200,395,480,270)),(c[3]-.5,(200,395,480,270)),(c[3]+2,(700,285,620,349)),(c[4]-.5,(700,285,620,349)),
         (c[4]+1.5,(40,540,560,315)),(c[5]-1,(770,540,560,315)),(c[5]+3.5,(45,100,1300,731)),(c[6]+5,(45,100,1300,731))]
    r=KEY[0][1]
    for (ta,ra),(tb,rb) in zip(KEY,KEY[1:]):
        if t>=ta: u=ez((t-ta)/(tb-ta)); r=tuple(lerp(ra[q],rb[q],u) for q in range(4))
    im=FEST.transform((W,H),Image.EXTENT,(r[0],r[1],r[0]+r[2],r[1]+r[3]),Image.BICUBIC)
    x=ramp(t,c[6]-.9,c[6]+.5)
    if x>0:                                  # the confession: back to Albion, with the light where it first fell
        up=ramp(t,c[7]+2.4,c[7]+4.2); st=dict(SET['balance']); st['dp']=lerp(140,72,up); al=lean(t,View(R1),st,numbers=0,pulse_t=None)
        if up<1:
            v=View(R1); LH=v.pt(118,372); RH=v.pt(990,378); fx=lerp(LH[0],RH[0],st['K']*.62+.19); fy=lerp(LH[1],RH[1],.57)-4+st['dp']-13; d=ImageDraw.Draw(al,'RGBA'); a_=int(230*(1-up)*ramp(t,c[6]+3.5,c[6]+4.5)); d.ellipse([fx-46,fy-46,fx+46,fy+46],outline=PAPER+(a_,),width=4)
        im=Image.blend(im,al,x)
    return im
SEGS={'a1':(seg_a1,0,cue('a2',0)),'a4':(seg_a4,cue('a4',3)-1.5,cue('a5',0)),'a5':(seg_a5,cue('a5',0)-1,cue('a6',0)),'a6':(seg_a6,cue('a6',0)-1,cue('a7',0)),'a7':(seg_a7,cue('a7',0)-1,cue('a8',0)),
      'a8':(seg_a8,cue('a8',0)-1,cue('a9',0)),'a9':(seg_a9,cue('a9',0)-1,cue('a10',0)),'a10':(seg_a10,cue('a10',0)-1,cue('a10b',0)-.7),'fest':(seg_fest,cue('a10b',0)-1.7,cue('a11',0)),'a11':(seg_a11,cue('a11',0)-1.7,TM['total'])}
def one(args):
    name,i,t=args; SEGS[name][0](t).save(f'{S}/seg_{name}/{i:05d}.jpg',quality=92); return i
if __name__=='__main__':
    name=sys.argv[1]; stride=int(sys.argv[2]) if len(sys.argv)>2 else 1; fn,t0,t1=SEGS[name]; os.makedirs(f'{S}/seg_{name}',exist_ok=True); n=int((t1-t0)*FPS)
    jobs=[(name,i,t0+i/FPS) for i in range(0,n,stride)]
    with Pool(3) as p: list(p.imap_unordered(one,jobs,chunksize=4))
    json.dump({'t0':t0,'t1':t1,'n':n},open(f'{S}/seg_{name}/info.json','w')); print(name,n,'frames',round(t0,2),round(t1,2))
