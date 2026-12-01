# Lesson three, "The Door". Usage: door.py <t0> <t1> [stride]  -> frames/%05d.jpg. Every plotted number is read from maths.json (see maths.py).
import numpy as np, json, os, sys
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from multiprocessing import Pool
S=os.path.dirname(os.path.abspath(__file__)); FD='/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/scratchpad/clips/package/files/'
IT=lambda s: ImageFont.truetype(FD+'im-fell-english-latin-400-italic.woff',int(s)); RG=lambda s: ImageFont.truetype(FD+'im-fell-english-latin-400-normal.woff',int(s))
W,H,FPS,Q=1280,720,24,2
INK=(20,32,42); PAPER=(255,253,248); GOLD=(232,180,60); DGOLD=(176,128,20); VIR=(13,122,112); WARM=(220,92,50); BLUE=(60,104,204); HAIR=(217,207,174); NIGHT=(22,34,58); DIM=(120,124,120)
TM=json.load(open(S+'/timing.json')); CUES=TM['cues']; N=json.load(open(S+'/script.json')); BASE={}; k_=0
for ch in N: BASE[ch['id']]=k_; k_+=len(ch['text'])
cue=lambda sec,i: CUES[BASE[sec]+i][0]; CE=lambda sec,i: CUES[BASE[sec]+i][1]
C=lambda sec: [cue(sec,i) for i in range(len(N[[c['id'] for c in N].index(sec)]['text']))]
ez=lambda u: (lambda v: v*v*(3-2*v))(min(1.,max(0.,u))); lerp=lambda a,b,u: a+(b-a)*u
def ramp(t,a,b): return ez((t-a)/(b-a)) if b>a else float(t>=a)
def win(t,a,b,f=.6): return ramp(t,a,a+f)*(1-ramp(t,b-f,b))
MJ=json.load(open(S+'/maths.json'))
def paper():
    yy,xx=np.mgrid[0:H*Q,0:W*Q].astype(np.float32); v=1-.10*(((xx/(W*Q)-.5)**2+(yy/(H*Q)-.5)**2)*1.6)
    return Image.fromarray(np.clip(np.array(PAPER,np.float32)[None,None,:]*v[:,:,None],0,255).astype(np.uint8))
_P=None
def canvas():
    global _P
    if _P is None: _P=paper()
    return _P.copy()
def D(im): return ImageDraw.Draw(im,'RGBA')
def ln(d,pts,col,a=1.,w=4):
    if a>.02 and len(pts)>1: d.line([(x*Q,y*Q) for x,y in pts],fill=col+(int(255*min(1,a)),),width=max(1,int(round(w*Q))),joint='curve')
def pg(d,pts,col,a=1.):
    if a>.01 and len(pts)>2: d.polygon([(x*Q,y*Q) for x,y in pts],fill=col+(int(255*min(1,a)),))
def rc(d,x0,y0,x1,y1,col,a=1.): pg(d,[(x0,y0),(x1,y0),(x1,y1),(x0,y1)],col,a)
def dot(d,x,y,r,col,a=1.):
    if a>.02: d.ellipse([(x-r)*Q,(y-r)*Q,(x+r)*Q,(y+r)*Q],fill=col+(int(255*min(1,a)),))
def ell(d,x,y,rx,ry,col,a=1.):
    if a>.02: d.ellipse([(x-rx)*Q,(y-ry)*Q,(x+rx)*Q,(y+ry)*Q],fill=col+(int(255*min(1,a)),))
def tx(d,x,y,s,size,col=INK,a=1.,anchor='ma',f=IT):
    if a>.02: d.text((x*Q,y*Q),s,font=f(size*Q),fill=col+(int(255*min(1,a)),),anchor=anchor)
def cite(d,s,a=1.): tx(d,W-44,H-158,s,22,DIM,a,'ra')
def note(d,s,a=1.): tx(d,44,H-158,s,22,DIM,a,'la')
def title(d,s,a=1.,y=40): tx(d,W/2,y,s,42,INK,a,'ma',RG)
def fin(im): return im.resize((W,H),Image.LANCZOS).convert('RGB')
def glow(im,x,y,r,col,a):
    if a<=.02: return im
    g=Image.new('RGBA',im.size,(0,0,0,0)); d=ImageDraw.Draw(g); d.ellipse([(x-r)*Q,(y-r)*Q,(x+r)*Q,(y+r)*Q],fill=col+(int(255*min(1,a)),)); return Image.alpha_composite(im.convert('RGBA'),g.filter(ImageFilter.GaussianBlur(r*Q*.45))).convert('RGB')
def person(d,x,y,h,col=INK,a=1.,lean=0.,robe=False,arm=None,hat=False):
    """A small standing figure, feet at (x, y), height h. lean tips the body; arm = angle in radians of a raised arm (None for none)."""
    hx=x+lean*h*.5; dot(d,hx,y-h*.9,h*.085,col,a)
    if robe: pg(d,[(hx-h*.06,y-h*.8),(hx+h*.06,y-h*.8),(x+h*.2,y),(x-h*.2,y)],col,a)
    else:
        ln(d,[(hx,y-h*.8),(x+lean*h*.2,y-h*.42)],col,a,h*.07); ln(d,[(x+lean*h*.2,y-h*.42),(x-h*.09,y)],col,a,h*.055); ln(d,[(x+lean*h*.2,y-h*.42),(x+h*.1,y)],col,a,h*.055)
    if arm is not None: sx,sy=hx,y-h*.74; ln(d,[(sx,sy),(sx+np.cos(arm)*h*.34,sy-np.sin(arm)*h*.34)],col,a,h*.045)
    if hat: ln(d,[(hx-h*.14,y-h*.975),(hx+h*.14,y-h*.975)],col,a,h*.03); rc(d,hx-h*.07,y-h*1.06,hx+h*.07,y-h*.975,col,a)
# ================= scenes =================
def sc_open(t):
    c=C('d1'); im=canvas(); d=D(im); a=win(t,0.6,cue('d2',0)-1.4,1.0); tx(d,W/2,96,'The Door',84,INK,a,'ma',RG); tx(d,W/2,198,'acting to get, and acting to find out',32,DGOLD,a*ramp(t,3,5))
    g=win(t,c[0]-.4,c[1]+.2)                                   # last time: the wandering line, and the level one
    if g>0:
        tr=MJ_L2; x0,y0,w,h=390,300,500,190; ln(d,[(x0,y0),(x0,y0+h),(x0+w,y0+h)],INK,g,3); u=ramp(t,c[0],c[0]+3.0); n=max(2,int(len(tr)*u)); ln(d,[(x0+i/(len(tr)-1)*w,y0+h-30-tr[i]/2.4*(h-50)) for i in range(n)],VIR,g,4)
        ln(d,[(x0,y0+h-30-2.0/2.4*(h-50)),(x0+w,y0+h-30-2.0/2.4*(h-50))],DGOLD,g,4); tx(d,x0+14,y0+h-30-2.0/2.4*(h-50)-34,'enough',28,DGOLD,g,'la'); tx(d,x0+w/2,y0+h+10,'last time: when to strike',26,INK,g)
    g2=ramp(t,c[2]-.2,c[2]+.6)*a
    if g2>0:
        dd=CE('d1',2)-c[2]; gA=ramp(t,c[2]+.36*dd,c[2]+.52*dd); gB=ramp(t,c[2]+.62*dd,c[2]+.8*dd)
        rc(d,300,330,600,470,GOLD,.9*gA*g2); tx(d,450,372,'to get something',36,INK,gA*g2); rc(d,680,330,980,470,VIR,.9*gB*g2); tx(d,830,372,'to find something out',36,PAPER,gB*g2)
    return im
_r=np.random.default_rng(12); MJ_L2=list(np.clip(np.cumsum(.5*.07+np.sqrt(.07)*_r.normal(0,1,60)),-.4,2.4));
for _i in range(len(MJ_L2)):
    if MJ_L2[_i]>=2.0: MJ_L2=MJ_L2[:_i+1]; break
_st=np.random.default_rng(7); STARS=[(_st.uniform(190,1090),_st.uniform(110,430),_st.uniform(1.2,3.0)) for _ in range(70)]
def sc_want(t):
    c=C('d2'); im=canvas(); d=D(im); a=ramp(t,c[0]-1.2,c[0]); x0,y0,x1,y1=180,70,1100,494; rc(d,x0,y0,x1,y1,NIGHT,a)
    for sx,sy,sr in STARS:
        if (sx-930)**2+(sy-156)**2>90**2 and sy<420: dot(d,sx,sy,sr*(1+.3*np.sin(t*1.3+sx)),PAPER,a*.85)
    im=glow(im,930,156,95,GOLD,.35*a); d=D(im); dot(d,930,156,58,GOLD,a); dot(d,956,144,52,NIGHT,a)                    # the crescent
    pg(d,[(x0,446),(420,431),(700,444),(x1,428),(x1,y1),(x0,y1)],(12,20,34),a)                                              # bare earth
    g=ramp(t,c[1]-.3,c[1]+2.2); fx,fy=470,438; tx_,ty_=886,182; ex=lerp(fx,tx_,g); ey=lerp(fy,ty_,g)                         # the ladder goes up
    for off in (-9,9): ln(d,[(fx+off,fy),(ex+off,ey)],PAPER,a,2.4)
    for k in range(1,int(34*g)+1): u=k/34; ln(d,[(lerp(fx,tx_,u)-9,lerp(fy,ty_,u)),(lerp(fx,tx_,u)+9,lerp(fy,ty_,u))],PAPER,a,2)
    person(d,452,440,64,PAPER,a,lean=.35,arm=.95); person(d,360,444,58,PAPER,a*.8); person(d,326,446,56,PAPER,a*.8,robe=True)
    q=ramp(t,c[1]+3.2,c[1]+4.2); tx(d,W/2,502,'“I want! I want!”',42,INK,q); note(d,'drawing after Blake, The Gates of Paradise, plate 9 (1793)',a)
    g3=ramp(t,c[2]+.4,c[2]+1.4); rc(d,800,330,1056,400,GOLD,.92*g3); tx(d,928,346,'what it brings',32,INK,g3); return im
def sc_thel(t):
    c=C('d3'); im=canvas(); d=D(im); a=ramp(t,c[0]-1.2,c[0]); pg(d,[(120,470),(420,430),(760,452),(1160,440),(1160,560),(120,560)],(214,206,180),a)
    px,py=860,470; ell(d,px,py,150,34,INK,a); ell(d,px,py+4,120,22,(6,10,14),a)                                             # the pit
    dd=CE('d3',1)-c[1]; come=ramp(t,c[1]+.25*dd,c[1]+.6*dd); flee=ramp(t,c[1]+.86*dd,c[1]+dd+1.6); x=lerp(300,690,come); x=lerp(x,230,flee)
    v=ramp(t,c[1]+.55*dd,c[1]+.8*dd)*(1-ramp(t,c[2]-1,c[2]))
    for k in range(4):
        ln(d,[(px-60+k*40+14*np.sin(q_*6+t*2+k),py-10-q_*(90+20*k)) for q_ in np.linspace(0,1,30)],INK,a*v*.35,2)
    person(d,x,468,120,INK,a,lean=(-.35*flee if flee>0 else .12*come),robe=True,arm=(2.3 if flee>.05 else None))
    ln(d,[(250,170),(280,156),(310,170)],INK,a*.8,3); ln(d,[(310,170),(340,156),(370,170)],INK,a*.8,3); tx(d,310,182,'the Eagle',22,DIM,a*ramp(t,c[2],c[2]+1))
    ell(d,1030,474,34,12,(120,96,60),a*ramp(t,c[2]+1,c[2]+2)); tx(d,1030,486,'the Mole',22,DIM,a*ramp(t,c[2]+1,c[2]+2))
    q=ramp(t,c[2]+2.2,c[2]+3.2); tx(d,W/2,190,'“Does the Eagle know what is in the pit;',36,INK,q); tx(d,W/2,236,'Or wilt thou go ask the Mole?”',36,INK,q); tx(d,W/2,288,'Thel’s Motto, The Book of Thel, 1789',24,DGOLD,q)
    g=ramp(t,c[3]+.6,c[3]+1.6); tx(d,W/2,84,'somebody has to go and ask',34,VIR,g); note(d,'drawing after Blake, The Book of Thel',a); return im
DX=[330,640,950]; DNAME=['a small, sure reward','a gamble he knows','never opened']; DSUB=['0.40 every time','pays 55 times in 100','might pay nearly always, or hardly ever']
def door(d,x,y,w,h,a,open_=0.,col=(120,78,44),light=False):
    rc(d,x-w/2-8,y-h-8,x+w/2+8,y,INK,a); rc(d,x-w/2,y-h,x+w/2,y,(255,236,170) if light else (36,40,44),a)
    lw=w*(1-open_*.82); rc(d,x-w/2,y-h,x-w/2+lw,y,col,a); dot(d,x-w/2+lw-14,y-h*.48,5,GOLD,a)
    for k in (1,2): ln(d,[(x-w/2+lw*k/3,y-h+6),(x-w/2+lw*k/3,y-6)],(90,56,30),a*.6,1.5)
def sc_doors(t):
    c=C('d4'); im=canvas(); d=D(im); a=ramp(t,c[0]-1.2,c[0]); S1=1-ramp(t,c[3]-1.2,c[3]-.4)
    if S1>0:                                                      # every choice is scored twice
        tx(d,W/2,90,'every choice is scored twice',46,INK,a*S1,'ma',RG); g1=ramp(t,c[1]-.2,c[1]+.8)*S1; g2=ramp(t,c[2]-.2,c[2]+.8)*S1
        rc(d,250,220,330,300,GOLD,g1); tx(d,360,222,'what it is expected to bring',36,INK,g1,'la'); tx(d,360,268,'extrinsic value, often called pragmatic',28,DGOLD,g1*ramp(t,c[1]+2.4,c[1]+3.2),'la')
        rc(d,250,360,330,440,VIR,g2); tx(d,360,362,'what it is expected to teach',36,INK,g2,'la'); tx(d,360,408,'epistemic value',28,VIR,g2*ramp(t,c[2]+2.2,c[2]+3.0),'la')
        cite(d,'Friston, Rigoli, Ognibene, Mathys, FitzGerald & Pezzulo, Cognitive Neuroscience, 2015',a*S1)
    S2=ramp(t,c[3]-.6,c[3]+.2)
    if S2>0:
        by=480; opened=ramp(t,CE('d4',8)-1.0,CE('d4',8)+.6); ex=[.40,.55,.50]; ep=[0,0,MJ['closed_form']['first_info']]; sc_=330
        for k in range(3):
            g=S2*ramp(t,c[3+k]-.2,c[3+k]+.8); door(d,DX[k],by,120,190,g,open_=opened if k==2 else 0,light=(k==2))
            if k==2 and opened<.3: tx(d,DX[k],by-150,'?',70,PAPER,g*(1-opened*3),'ma',RG)
            tx(d,DX[k],by+10,DNAME[k],26,INK,g); tx(d,DX[k],by+42,DSUB[k],20,DIM,g)
            gb=S2*ramp(t,c[6]+.8+k*.5,c[6]+1.6+k*.5); bx=DX[k]+96; top=by-ex[k]*sc_*gb; rc(d,bx,top,bx+54,by,GOLD,gb); tx(d,bx+27,top+8,f'{ex[k]:.2f}',22,INK,gb)
            gg=S2*ramp(t,c[7]+.6,c[7]+1.6)
            if ep[k]>0: rc(d,bx,top-ep[k]*sc_*gg,bx+54,top,VIR,gg); tx(d,bx+27,top-ep[k]*sc_*gg-30,f'+{ep[k]:.2f}',22,VIR,gg)
            elif k<2: tx(d,bx+27,top-30,'+0',22,VIR,gg*ramp(t,c[7]+2.5,c[7]+3.3))
        tx(d,W/2,70,'gold: what he expects to get',30,DGOLD,S2*ramp(t,c[6]+.6,c[6]+1.4)); tx(d,W/2,112,'green: what he expects to learn',30,VIR,S2*ramp(t,c[7]+.4,c[7]+1.2))
        gt=S2*ramp(t,c[8]+.6,c[8]+1.4); tx(d,DX[2]+123,by-.693*sc_-66,'tallest',30,INK,gt)
        note(d,'illustration: our own three-door example. The green is in units of information, the gold in units of reward.',S2)
    return im
def sc_time(t):
    c=C('d5'); im=canvas(); d=D(im); a=ramp(t,c[0]-1.2,c[0]); dd0=CE('d5',0)-c[0]; x0,y0,w,h=170,190,860,330; vmax=.92; Y=lambda v: y0+h-v/vmax*h
    aX=ramp(t,c[0]+.38*dd0,c[0]+.52*dd0)*a; aY=ramp(t,c[0]+.68*dd0,c[0]+.82*dd0)*a; ln(d,[(x0,y0+h),(x0+w,y0+h)],INK,aX,3); tx(d,x0+w/2,y0+h+44,'each visit to the unknown door',28,INK,aX); ln(d,[(x0,y0),(x0,y0+h)],INK,aY,3); tx(d,x0-14,y0-42,'what the door is worth to him',26,INK,aY,'la')
    second=ramp(t,c[5]-.8,c[5]+.2); story='good' if second>.5 else 'poor'; rows=MJ[story]['rows']; nb=14; bw=w/nb*.62; fade=abs(2*second-1)
    if story=='poor':
        nmax=MJ['poor']['left_at']; shown=1+(nmax-1)*ramp(t,c[1]-.2,CE('d5',2)+.5)
    else: nmax=nb; shown=1+(nmax-1)*ramp(t,c[5]+.6,CE('d5',5)+.4)
    for k in range(min(nmax,int(shown)+1)):
        g=a*fade*min(1.,shown-k) if k>=int(shown) else a*fade; r=rows[k]; ex,ep=r['extr'][2],r['epis'][2]; bx=x0+(k+.5)/nb*w-bw/2
        rc(d,bx,Y(ex),bx+bw,y0+h,GOLD,g); rc(d,bx,Y(ex+ep),bx+bw,Y(ex),VIR,g); tx(d,bx+bw/2,y0+h+8,str(k+1),20,DIM,g)
    gL=ramp(t,c[3]-.1,c[3]+.9)*a; yl=Y(MJ['setup']['B']); ln(d,[(x0,yl),(x0+w+16,yl)],INK,gL,3); tx(d,x0+w+24,yl-34,'enough',30,INK,gL,'la'); tx(d,x0+w+24,yl+4,'the gamble',22,DIM,gL,'la'); tx(d,x0+w+24,yl+30,'he knows',22,DIM,gL,'la')
    if story=='poor':
        tx(d,W/2,52,'the green shrinks: less left to learn',30,VIR,a*fade*ramp(t,c[1]+1.2,c[1]+2.0)); tx(d,W/2,94,'the gold sinks: this door pays badly',30,DGOLD,a*fade*ramp(t,c[2]+.6,c[2]+1.4))
        gW=ramp(t,c[4]+.3,c[4]+1.1)*a*fade; k=nmax-1; bx=x0+(k+.5)/nb*w; yy=Y(.24); ln(d,[(bx+30,yy),(bx+130,yy),(bx+116,yy-10)],INK,gW,3); ln(d,[(bx+130,yy),(bx+116,yy+10)],INK,gW,3); tx(d,bx+146,yy-18,'he walks away',30,INK,gW,'la')
    else:
        tx(d,W/2,52,'a better door: the gold climbs, and he stays',30,DGOLD,a*fade*ramp(t,c[5]+2.2,c[5]+3.0))
        tx(d,W/2,94,'only wanting would never have opened it',30,INK,a*fade*ramp(t,c[6]+.3,c[6]+1.1))
    q=ramp(t,c[7]-.5,c[7]+.5)
    if q>0:
        rc(d,0,0,W,H,PAPER,q); tx(d,W/2,200,'“Epistemic value is maximized until there is no further',36,INK,q); tx(d,W/2,248,'information gain, after which exploitation is assured',36,INK,q); tx(d,W/2,296,'through maximization of extrinsic value.”',36,INK,q); tx(d,W/2,366,'Friston et al., Active inference and epistemic value, 2015',26,DGOLD,q)
    cite(d,'illustration: one run of our three-door example',a*(1-q)); return im
def sc_three(t):
    c=C('d6'); im=canvas(); d=D(im); a=ramp(t,c[0]-1.2,c[0]); q=a*(1-ramp(t,c[1]-.8,c[1]))
    tx(d,W/2,210,'“You never know what is enough',42,INK,q); tx(d,W/2,264,'unless you know what is more than enough.”',42,INK,q); tx(d,W/2,340,'William Blake, The Marriage of Heaven and Hell, Proverbs of Hell',26,DGOLD,q)
    g=ramp(t,c[1]-.2,c[1]+.6)
    if g>0:
        Tv=MJ['travellers']; by=470; x0=250; tx(d,W/2,50,'three travellers, four thousand sets of doors',38,INK,g,'ma',RG); ln(d,[(x0-40,by),(1070,by)],INK,g,3); tx(d,x0-56,150,'how often they end at the best door',26,INK,g,'la')
        for k,(key,nm,col,cc) in enumerate((('want','only wants',GOLD,c[2]),('wonder','only wonders',VIR,c[3]),('both','does both',INK,c[4]))):
            gg=g*ramp(t,cc+.4,cc+1.6); x=x0+90+k*270; v=Tv[key]['ends_on_best']; top=by-v*300*gg; rc(d,x-60,top,x+60,by,col,gg); tx(d,x,by+10,nm,30,INK,g*ramp(t,cc-.2,cc+.6)); tx(d,x,top-44,f'{round(100*v)} in 100',30,INK,gg)
            tx(d,x,by+52,f"comes home with {Tv[key]['mean_total']:.0f} of 60",22,DIM,gg*ramp(t,c[4]+2.4,c[4]+3.2))
        ln(d,[(x0-40,by-150),(1070,by-150)],DIM,g*.7,1.5); tx(d,1076,by-162,'half',22,DIM,g,'la')
        gq=ramp(t,c[5]+.4,c[5]+1.4); tx(d,W/2,96,'“There is no known generally optimal solution”  ·  Cohen, McClure & Yu, 2007',26,DGOLD,gq)
        note(d,'illustration: our own simulation, 60 visits each',g)
    return im
def sc_los(t):
    c=C('d7'); im=canvas(); tot=TM['total']; a=ramp(t,c[0]-1.2,c[0])*(1-ramp(t,tot-5,tot-2.5)); d=D(im); x0,y0,x1,y1=250,70,1030,540; rc(d,x0,y0,x1,y1,(196,186,160),a)
    for k in range(9): ln(d,[(x0,y0+52*k),(x1,y0+52*k)],(170,160,134),a*.7,1.5)                                                # a wall of dressed stone
    cx=640; aw=128; top=320; pts=[(cx-aw,y1),(cx-aw,top)]+[(cx+aw*np.cos(q),top-aw*.95*np.sin(q)) for q in np.linspace(np.pi,0,40)]+[(cx+aw,top),(cx+aw,y1)]; pg(d,pts,(10,14,18),a)
    step=ramp(t,c[0]+1.5,CE('d7',3)+3); fx=lerp(cx-70,cx+30,step); gx,gy=fx+58,424
    im=glow(im,gx,gy,150,(255,214,120),.55*a); im=glow(im,gx,gy,60,(255,236,170),.9*a); d=D(im); dot(d,gx,gy,20,(255,244,200),a)
    person(d,fx,y1-2,170,(30,40,48),a,lean=.16,arm=-.3,hat=True)
    q=ramp(t,c[2]-.3,c[2]+.9); tx(d,W/2,96,'“There is a Void, outside of Existence, which if enterd into',30,INK,q*a); tx(d,W/2,134,'Englobes itself & becomes a Womb”',30,INK,q*a)
    tx(d,W/2,22,'Blake, Jerusalem, plate 1: words cut above the arch, erased from later copies',22,DGOLD,q*a); g=ramp(t,c[3]+1.2,c[3]+2.2); tx(d,890,330,'not to get:',32,INK,g*a); tx(d,890,372,'to find out',32,INK,g*a)
    note(d,'drawing after Blake, Jerusalem, frontispiece',a); return im
def programme(t):
    L=[(0,sc_open),(cue('d2',0)-1.4,sc_want),(cue('d3',0)-1.4,sc_thel),(cue('d4',0)-1.4,sc_doors),(cue('d5',0)-1.4,sc_time),(cue('d6',0)-1.4,sc_three),(cue('d7',0)-1.4,sc_los)]; X=1.2; cur=0
    for i,(a,f) in enumerate(L):
        if t>=a-X/2: cur=i
    im=L[cur][1](t)
    if cur>0 and t<L[cur][0]+X/2: im=Image.blend(L[cur-1][1](t),im,ez((t-(L[cur][0]-X/2))/X))
    return fin(im)
def one(args):
    i,t,out=args; programme(t).save(f'{out}/{i:05d}.jpg',quality=92); return i
if __name__=='__main__':
    a=float(sys.argv[1]); b=float(sys.argv[2]); out=S+'/frames'; os.makedirs(out,exist_ok=True); jobs=[(i,i/FPS,out) for i in range(int(a*FPS),int(b*FPS))]
    with Pool(4) as p: list(p.imap_unordered(one,jobs,chunksize=4))
    print('frames',len(jobs))
