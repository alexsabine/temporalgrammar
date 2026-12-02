# Lesson four, "Golgonooza". Usage: film5.py <t0> <t1>  (renders frames/NNNNN.jpg) ; every number shown is read from maths.json.
import numpy as np, json, os, sys, glob
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from multiprocessing import Pool
S=os.path.dirname(os.path.abspath(__file__)); SP='/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/scratchpad/'; FD=SP+'clips/package/files/'
IT=lambda s: ImageFont.truetype(FD+'im-fell-english-latin-400-italic.woff',int(s)); RG=lambda s: ImageFont.truetype(FD+'im-fell-english-latin-400-normal.woff',int(s))
W,H,FPS,Q=1280,720,24,2
INK=(20,32,42); PAPER=(255,253,248); GOLD=(232,180,60); DGOLD=(176,128,20); VIR=(13,122,112); WARM=(220,92,50); BLUE=(60,104,204); HAIR=(217,207,174); GREY=(150,150,146)
TM=json.load(open(S+'/timing.json')); CUES=TM['cues']; SEC={s[0]:s for s in TM['secs']}; N=json.load(open(S+'/script.json')); BASE={}; k_=0
for ch in N: BASE[ch['id']]=k_; k_+=len(ch['text'])
cue=lambda sec,i: CUES[BASE[sec]+i][0]; CE=lambda sec,i: CUES[BASE[sec]+i][1]
C=lambda sec: [cue(sec,i) for i in range(len(N[[c['id'] for c in N].index(sec)]['text']))]
ez=lambda u: (lambda v: v*v*(3-2*v))(min(1.,max(0.,u))); lerp=lambda a,b,u: a+(b-a)*u
def ramp(t,a,b): return ez((t-a)/(b-a)) if b>a else float(t>=a)
def win(t,a,b,f=.6): return ramp(t,a,a+f)*(1-ramp(t,b-f,b))
def part(t,sec,i,k,n,lead=.15): a=cue(sec,i); d=CE(sec,i)-a; s=a+d*(lead+(1-lead)*k/n); return ramp(t,s-.25,s+.45)      # the k-th of n things named in one sentence
MJ=json.load(open(S+'/maths.json')); G=MJ['graphs']
def _paper():
    yy,xx=np.mgrid[0:H*Q,0:W*Q].astype(np.float32); v=1-.10*(((xx/(W*Q)-.5)**2+(yy/(H*Q)-.5)**2)*1.6); return Image.fromarray(np.clip(np.array(PAPER,np.float32)[None,None,:]*v[:,:,None],0,255).astype(np.uint8))
_PP=None
def canvas():
    global _PP
    if _PP is None: _PP=_paper()
    return _PP.copy()
def D(im): return ImageDraw.Draw(im,'RGBA')
def fin(im): return im.resize((W,H),Image.LANCZOS).convert('RGB')
def ln(d,pts,col,a=1.,w=4):
    if a>.02 and len(pts)>1: d.line([(x*Q,y*Q) for x,y in pts],fill=col+(int(255*min(1,a)),),width=max(1,int(round(w*Q))),joint='curve')
def pg(d,pts,col,a=1.):
    if a>.01 and len(pts)>2: d.polygon([(x*Q,y*Q) for x,y in pts],fill=col+(int(255*min(1,a)),))
def dot(d,x,y,r,col,a=1.):
    if a>.02: d.ellipse([(x-r)*Q,(y-r)*Q,(x+r)*Q,(y+r)*Q],fill=col+(int(255*min(1,a)),))
def ring(d,x,y,r,col,a=1.,w=3):
    if a>.02: d.ellipse([(x-r)*Q,(y-r)*Q,(x+r)*Q,(y+r)*Q],outline=col+(int(255*min(1,a)),),width=max(1,int(w*Q)))
def tx(d,x,y,s,size,col=INK,a=1.,anchor='ma',f=IT,sc=Q):
    if a>.02: d.multiline_text((x*sc,y*sc),s,font=f(size*sc),fill=col+(int(255*min(1,a)),),anchor=anchor,align='center' if anchor[0]=='m' else 'left',spacing=6*sc)
def arrow(d,p,q,col,a=1.,w=3.5,u=1.,r0=0,r1=0,head=11,bend=0.):
    """An arrow from p to q, stopping short of the dots (r0, r1). u draws it part of the way. bend curves it."""
    if a<=.02 or u<=0: return
    p=np.array(p,float); q=np.array(q,float); v=q-p; L_=np.linalg.norm(v)
    if L_<1: return
    n=v/L_; perp=np.array([-n[1],n[0]]); a0=p+n*r0; b0=q-n*r1; ts=np.linspace(0,u,24); pts=[a0+(b0-a0)*s+perp*bend*4*s*(1-s) for s in ts]; ln(d,[tuple(x) for x in pts],col,a,w)
    if u>.85:
        e=pts[-1]; dv=pts[-1]-pts[-2]; dv/=max(1e-6,np.linalg.norm(dv)); pv=np.array([-dv[1],dv[0]]); pg(d,[tuple(e+dv*head*.2),tuple(e-dv*head+pv*head*.5),tuple(e-dv*head-pv*head*.5)],col,a)
def node(d,x,y,lab,col,a=1.,r=15,size=24,below=True,lcol=None):
    dot(d,x,y,r,col,a); ring(d,x,y,r,INK,a*.5,1.5)
    if lab: tx(d,x,y+(r+6 if below else -(r+6)),lab,size,lcol or INK,a,'ma' if below else 'md')
def cite(d,s,a=1.): tx(d,W-36,582,s,20,GREY,a,'rd')
def note(d,s,a=1.): tx(d,36,582,s,20,GREY,a,'ld')
def title(d,s,a=1.,y=34): tx(d,W/2,y,s,40,INK,a,'ma',RG)
def loop_pts(cx,cy,rx,ry,n=90,a0=0,a1=2*np.pi): return [(cx+rx*np.cos(q),cy+ry*np.sin(q)) for q in np.linspace(a0,a1,n)]
def person(d,x,y,s,col=INK,a=1.,w=2.2,dashed=False):
    if dashed:
        for q in range(0,12,2): ln(d,loop_pts(x,y-s*.62,s*.2,s*.2,6,q/12*2*np.pi,(q+1)/12*2*np.pi),col,a,w)
        ln(d,[(x-s*.32,y),(x-s*.2,y-s*.34)],col,a*.8,w); ln(d,[(x+s*.2,y-s*.34),(x+s*.32,y)],col,a*.8,w)
    else:
        ring(d,x,y-s*.62,s*.2,col,a,w); ln(d,[(x-s*.34,y),(x-s*.3,y-s*.2),(x-s*.12,y-s*.38),(x+s*.12,y-s*.38),(x+s*.3,y-s*.2),(x+s*.34,y)],col,a,w)
# ---------------- footage from the museum's own pieces ----------------
_FC={}
def footage(key,t,t0,speed=.5):
    d={'wool':SP+'film5/r_wool','hive':SP+'film5/hi/hive','murm':SP+'film5/hi/murmweb'}[key]; fs=_FC.setdefault(key,sorted(glob.glob(d+'/*.jpg'))); n=len(fs); x=max(0.,(t-t0))*24*speed; x=x%(2*(n-1)); x=x if x<=n-1 else 2*(n-1)-x; i=int(x); f=x-i
    def load(j):
        im=Image.open(fs[min(n-1,j)]).convert('RGB')
        if im.size!=(W,H):
            w,h=im.size; ch=w*9/16
            if ch<=h: im=im.crop((0,int((h-ch)/2),w,int((h+ch)/2)))
            else: cw=h*16/9; im=im.crop((int((w-cw)/2),0,int((w+cw)/2),h))
            im=im.resize((W,H),Image.LANCZOS)
        return im
    a=load(i); return Image.blend(a,load(i+1),f) if f>.02 else a
def lbl(d,xy,s,size,a=1.,anchor='la',fill=PAPER,bg=INK,pad=8,f=IT):
    if a<=.02: return
    b=d.textbbox(xy,s,font=f(size),anchor=anchor); d.rectangle([b[0]-pad,b[1]-pad,b[2]+pad,b[3]+pad],fill=bg+(int(190*a),)); d.text(xy,s,font=f(size),fill=fill+(int(255*a),),anchor=anchor)
def arrow1(d,p,q,col,a=1.,w=4,head=14):                    # an arrow drawn straight onto footage (1x)
    if a<=.02: return
    p=np.array(p,float); q=np.array(q,float); v=q-p; v/=max(1e-6,np.linalg.norm(v)); pv=np.array([-v[1],v[0]]); A=int(255*a); d.line([tuple(p),tuple(q-v*head*.6)],fill=col+(A,),width=w); d.polygon([tuple(q),tuple(q-v*head+pv*head*.5),tuple(q-v*head-pv*head*.5)],fill=col+(A,))
# ================= scenes =================
def sc_good(t):
    c=C('d1'); im=canvas(); d=D(im); a0=win(t,0.6,c[0]-.3,.9); tx(d,W/2,230,'Golgonooza',96,INK,a0,'ma',RG); tx(d,W/2,356,'making oneself, and making-with',36,DGOLD,a0)
    a=ramp(t,c[0]-.2,c[0]+.8); cx,cy,r=250,300,120; u=ramp(t,c[0]+.4,c[0]+3.5); ln(d,loop_pts(cx,cy,r,r,90,-np.pi/2,-np.pi/2+2*np.pi*u*.93),DGOLD,a,6)
    if u>.95: e=loop_pts(cx,cy,r,r,3,-np.pi/2+2*np.pi*.93,-np.pi/2+2*np.pi*.95)[-1]; pg(d,[(cx-6,cy-r),(cx-26,cy-r-12),(cx-26,cy-r+12)],DGOLD,a)
    tx(d,cx,cy-34,'a machine\nthat designs\na better machine',27,INK,a*ramp(t,c[0]+2,c[0]+3))
    q1=ramp(t,c[1]+.6,c[1]+1.6); dd=CE('d1',1)-c[1]; q2=ramp(t,c[1]+.55*dd,c[1]+.55*dd+1)
    tx(d,820,180,'“the first ultraintelligent machine\nis the last invention\nthat man need ever make,',36,INK,q1); tx(d,820,338,'provided that the machine is docile enough\nto tell us how to keep it under control.”',30,VIR,q2); tx(d,820,440,'I. J. Good, 1965',24,DGOLD,q1)
    g=ramp(t,c[2]+1.2,c[2]+2.2); tx(d,cx,cy+r+22,'by itself',30,DGOLD,g)
    q3=ramp(t,c[3]+1.6,c[3]+2.6); tx(d,W/2,500,'What is the loop made of?',44,INK,q3,'ma',RG)
    cite(d,'Good, Speculations Concerning the First Ultraintelligent Machine, Advances in Computers 6, 1965',q1); return fin(im)
def sc_cell(t):
    c=C('d2'); im=footage('wool',t,c[0]-1.5,.42).convert('RGBA'); d=ImageDraw.Draw(im,'RGBA')
    lbl(d,(40,34),'autopoiesis: self-making',34,ramp(t,c[0]+4.5,c[0]+5.5),f=RG); lbl(d,(40,92),'Maturana & Varela, 1972; in English 1980',22,ramp(t,c[0]+5,c[0]+6))
    q=win(t,c[1]+.5,c[2]-.3); lbl(d,(40,150),'“a network of processes of production … of components”',26,q)
    q2=ramp(t,c[2]+1.5,c[2]+2.5)*(1-ramp(t,c[3]-.5,c[3])); lbl(d,(40,150),'a cell does make its own skin',26,q2)
    g=ramp(t,c[3]+2.2,c[3]+3.4); arrow1(d,(980,150),(800,290),BLUE,g,5); arrow1(d,(760,330),(1010,250),GOLD,g*ramp(t,c[3]+3,c[3]+4),5); lbl(d,(1240,110),'and its surroundings, each nudging the other',24,g,anchor='ra')
    lbl(d,(40,H-150),'a knitted model of a cell, from the museum',20,ramp(t,c[0],c[0]+1)*.9); return im.convert('RGB')
def sc_urizen(t):
    c=C('d3'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.3); cx,cy,r=420,310,190; u=ramp(t,c[0]+.3,c[0]+3.5); ln(d,loop_pts(cx,cy,r,r,120,np.pi/2,np.pi/2+2*np.pi*u),INK,a,5)
    g=ramp(t,c[0]+1.5,c[0]+3.5)                                   # a figure bent inside his own circle, over his own book (our drawing, not Blake's)
    ring(d,cx-10,cy-58,34,INK,a*g,4); ln(d,[(cx-34,cy-34),(cx-70,cy+20),(cx-66,cy+96),(cx+40,cy+112),(cx+92,cy+70)],INK,a*g,4); ln(d,[(cx-52,cy+2),(cx+2,cy+40),(cx+58,cy+52)],INK,a*g,4); ln(d,[(cx-40,cy-8),(cx+16,cy+24),(cx+64,cy+48)],INK,a*g,3)
    pg(d,[(cx+30,cy+50),(cx+120,cy+38),(cx+128,cy+92),(cx+38,cy+104)],PAPER,a*g); ln(d,[(cx+30,cy+50),(cx+120,cy+38),(cx+128,cy+92),(cx+38,cy+104),(cx+30,cy+50)],INK,a*g,3); ln(d,[(cx+76,cy+44),(cx+84,cy+98)],INK,a*g,2)
    for k in range(4): ln(d,[(cx+42,cy+60+k*10),(cx+70,cy+56+k*10)],INK,a*g*.6,1.5); ln(d,[(cx+90,cy+54+k*10),(cx+120,cy+50+k*10)],INK,a*g*.6,1.5)
    for k in range(10):                                           # all-repelling: short strokes pushing outward
        q=k/10*2*np.pi+.3; ln(d,[(cx+(r+16)*np.cos(q),cy+(r+16)*np.sin(q)),(cx+(r+16+26*g)*np.cos(q),cy+(r+16+26*g)*np.sin(q))],GREY,a*g,2.5)
    q1=ramp(t,c[0]+5.2,c[0]+6.2); tx(d,900,210,'“Self-closd,\nall-repelling”',52,INK,q1,'ma',RG); tx(d,900,356,'William Blake, The Book of Urizen, 1794',24,DGOLD,q1)
    q2=ramp(t,c[1]+2.5,c[1]+3.5); tx(d,900,440,'…and nothing answers',32,GREY,q2)
    note(d,'our drawing, after Blake',a); return fin(im)
RINGN=[(0,-1),(.87,.5),(-.87,.5)]
def ringnodes(cx,cy,r,n=3,rot=-np.pi/2): return [(cx+r*np.cos(rot+k*2*np.pi/n),cy+r*np.sin(rot+k*2*np.pi/n)) for k in range(n)]
_mr=np.random.default_rng(5); MESH=[((i%4-1.5)/1.7+float(_mr.uniform(-.16,.16)),(i//4-1.5)/1.7+float(_mr.uniform(-.16,.16))) for i in (0,1,2,3,4,5,6,7,8,9,10,12,14)]; MESHE=[(i,int(j)) for i in range(13) for j in np.argsort([(MESH[i][0]-MESH[k][0])**2+(MESH[i][1]-MESH[k][1])**2 for k in range(13)])[1:4]]
def sc_shapes(t):
    c=C('d4'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); g3=ramp(t,c[2]+.2,c[2]+1.6)
    if g3<1:                                                     # how to read the picture: dots, an arrow, a line
        a1=a*(1-g3); P=ringnodes(640,300,130); dd=CE('d4',0)-c[0]
        for k,p in enumerate(P): node(d,p[0],p[1],'a part' if k==0 else '',INK,a1*ramp(t,c[0]+.4+k*.5,c[0]+1+k*.5),18,26,below=False)
        u=ramp(t,c[0]+.45*dd,c[0]+.45*dd+1.6); arrow(d,P[0],P[1],INK,a1,4,u,24,24); tx(d,P[0][0]+150,P[0][1]+60,'“is needed to make, or mend”',26,DGOLD,a1*ramp(t,c[0]+.6*dd,c[0]+.6*dd+1),'la')
        u2=ramp(t,c[0]+.8*dd,c[0]+.8*dd+1.5); arrow(d,P[1],P[2],INK,a1,4,u2,24,24); arrow(d,P[2],P[0],INK,a1,4,u2,24,24)
        ub=ramp(t,c[1]+.6,c[1]+3.2); ln(d,loop_pts(640,320,230,215,120,-np.pi/2,-np.pi/2+2*np.pi*ub),VIR,a1,4); tx(d,640,548,'the line round “the system”',26,VIR,a1*ramp(t,c[1]+2.6,c[1]+3.4))
    if g3>0:
        cols=[250,640,1030]; names=['a sealed ring','a ring with makers outside','a mesh']; subs=['the dream','every real case we have counted','no line to draw']; on=[c[3],c[4],c[5]]
        for k in range(3):
            ak=g3*a*(.35+.65*ramp(t,on[k]-.3,on[k]+.6)); cx=cols[k]; tx(d,cx,84,names[k],32,INK,ak,'ma',RG); tx(d,cx,128,subs[k],24,DGOLD,ak*ramp(t,on[k]+1.5,on[k]+2.5))
            if k<2:
                P=ringnodes(cx,330,78)
                for i in range(3): arrow(d,P[i],P[(i+1)%3],INK,ak,3.5,1,17,17)
                for p in P: node(d,p[0],p[1],'',GOLD,ak,14)
                ln(d,loop_pts(cx,338,140,130),VIR,ak,3.5)
                if k==1:
                    for i,(ox,oy) in enumerate(((cx-150,200),(cx+160,250),(cx,520))): node(d,ox,oy,'',BLUE,ak*ramp(t,on[1]+2+i*.5,on[1]+2.6+i*.5),12); arrow(d,(ox,oy),P[i],BLUE,ak*ramp(t,on[1]+2.3+i*.5,on[1]+3+i*.5),3,1,14,17)
            else:
                P=[(cx+x*150,330+y*150) for x,y in MESH]
                for i,j in MESHE: arrow(d,P[i],P[j],INK,ak*.75,2.2,1,11,11,head=8)
                for p in P: node(d,p[0],p[1],'',INK,ak,9)
                dd=CE('d4',5)-c[5]
                for q,(bx,by,br) in enumerate(((cx-50,300,80),(cx+40,360,110))):
                    ub=win(t,c[5]+.35*dd+q*.28*dd,c[5]+.35*dd+q*.28*dd+.3*dd+2,.5); ln(d,loop_pts(bx,by,br,br*.9),VIR,ak*ub,3)
                    if ub>.3:
                        for i,j in MESHE:
                            ins=lambda p: ((p[0]-bx)/br)**2+((p[1]-by)/(br*.9))**2<1
                            if ins(P[j]) and not ins(P[i]): arrow(d,P[i],P[j],BLUE,ak*ub,3,1,11,11,head=9)
        note(d,'illustration: three shapes a map of makers can take',g3*a)
    return fin(im)
def graph_plate(d,g,pos,a,reveal,cx,cy,rx,ry,count_a=0.,title_=None,lab_size=24):
    """Draw one counted map. pos: name -> (x,y). reveal(name) -> 0..1."""
    ln(d,loop_pts(cx,cy,rx,ry),VIR,a,3.5)
    for (p,q) in g['edges']:
        if p==q: continue
        r=min(reveal(p),reveal(q)); col=BLUE if p in g['outside'] else (DGOLD if q in g['outside'] else INK); arrow(d,pos[p],pos[q],col,a*r*(.9 if col!=INK else .55),3 if col!=INK else 2.4,1,17,17,head=9,bend=.0 if col!=INK else 10)
    for nme,(x,y) in pos.items():
        col=GOLD if nme in g['remade'] else (BLUE if nme in g['outside'] else GREY); node(d,x,y,nme,col,a*reveal(nme),15,lab_size,below=y>=cy,lcol=INK)
    if count_a>0: tx(d,cx,cy+ry+18,f"{len(g['remade'])} of {g['needs']}",54,DGOLD,a*count_a,'ma',RG)
def sc_count(t):
    c=C('d5'); a=ramp(t,c[0]-1,c[0]+.2)
    if t<c[2]-.6:                                                # the rule, then the cell
        im=canvas(); d=D(im); g0=1-ramp(t,c[1]-.8,c[1]-.1); title(d,'Count the makers',a)
        tx(d,640,150,'list everything the system needs',32,INK,a*g0*part(t,'d5',0,1,5)); dot(d,470,262,16,GOLD,a*g0*part(t,'d5',0,2,5)); tx(d,500,244,'what it remakes for itself',30,INK,a*g0*part(t,'d5',0,2,5),'la'); dot(d,470,332,16,BLUE,a*g0*part(t,'d5',0,3,5)); tx(d,500,314,'what comes from outside',30,INK,a*g0*part(t,'d5',0,3,5),'la'); tx(d,640,410,'then count',36,DGOLD,a*g0*part(t,'d5',0,4,5),'ma',RG)
        g1=ramp(t,c[1]-.3,c[1]+.6)
        if g1>0:
            g=G['cell']; pos={'membrane':(560,210),'enzymes':(700,300),'ribosomes':(560,390),'genes':(430,300),'food':(950,200),'energy':(960,400),'parent cell':(160,300)}; order=['membrane','enzymes','ribosomes','genes','food','energy','parent cell']
            graph_plate(d,g,pos,a*g1,lambda nme: part(t,'d5',1,order.index(nme),8,.08),565,300,250,170,count_a=ramp(t,CE('d5',1)-1.2,CE('d5',1)-.2)); tx(d,150,110,'a living cell',32,INK,a*g1,'la',RG)
            note(d,'illustration: our simplified map',a*g1)
        return fin(im)
    if t<c[4]-.6:                                                # the hive, on the museum's own footage
        im=footage('hive',t,c[2]-1,.5).convert('RGBA'); d=ImageDraw.Draw(im,'RGBA'); ins=[('workers',(430,150)),('queen',(640,110)),('comb',(250,90)),('stores',(980,90))]; outs=[('flowers',(1060,470),(1010,420)),('water',(140,520),(300,330)),('weather',(420,560),(520,330)),('a hollow',(700,560),(700,335)),('mates from other hives',(170,400),(330,250))]
        for k,(nm,p) in enumerate(ins): lbl(d,p,nm,26,part(t,'d5',2,k,10,.05),fill=INK,bg=GOLD)
        for k,(nm,p,q) in enumerate(outs):
            v=part(t,'d5',2,4+k,10,.05); lbl(d,p,nm,24,v,fill=PAPER,bg=BLUE)
            if nm!='flowers': arrow1(d,(p[0]+40,p[1]-14),q,BLUE,v,4)
        v=part(t,'d5',2,4,10,.05); arrow1(d,(1040,440),(1040,300),BLUE,v,5)
        lbl(d,(W/2,300),'4 of 9',54,ramp(t,CE('d5',2)-1.2,CE('d5',2)-.2),anchor='ma',f=RG,fill=GOLD)
        b=ramp(t,c[3]+3.6,c[3]+4.8); arrow1(d,(1090,300),(1090,440),GOLD,b,5); lbl(d,(1120,370),'both ways',24,b,fill=INK,bg=GOLD)
        lbl(d,(40,H-150),'the museum’s hive  ·  illustration: our simplified map',20,.9); return im.convert('RGB')
    im=canvas(); d=D(im); L_=G['language']; title(d,'A language',a); rows=['the dead','our elders','us']; pos={}
    for g_,i in L_['nodes']: pos[(g_,i)]=(170+i*134+(20 if g_%2 else 0),180+g_*150)
    for (pa,pb) in L_['edges']: arrow(d,pos[tuple(pa)],pos[tuple(pb)],INK,.42*ramp(t,c[4]+.5+pb[0]*.9,c[4]+1.5+pb[0]*.9),1.8,1,10,10,head=7)
    for (g_,i),(x,y) in pos.items(): node(d,x,y,'',INK if g_<2 else GOLD,ramp(t,c[4]+.2+g_*.9,c[4]+.9+g_*.9),9)
    for g_,nm in enumerate(rows): tx(d,70,170+g_*150,nm,26,INK if g_<2 else DGOLD,ramp(t,c[4]+.2+g_*.9,c[4]+.9+g_*.9),'ma')
    dd=CE('d5',4)-c[4]; ub=ramp(t,c[4]+.55*dd,c[4]+.55*dd+2); ln(d,loop_pts(650,480,560,48,120,-np.pi/2,-np.pi/2+2*np.pi*ub),VIR,1,3.5)
    if ub>.9:
        for (pa,pb) in L_['edges']:
            if pb[0]==2 and pa[0]<2: arrow(d,pos[tuple(pa)],pos[tuple(pb)],BLUE,ramp(t,c[4]+.55*dd+2,c[4]+.55*dd+3),2.6,1,10,10,head=8)
    tx(d,640,540,f"draw the line round us: {100*L_['crossing_for_the_living_generation']:.0f}% of the makers of our words are outside it",26,VIR,ramp(t,c[4]+.55*dd+2.4,c[4]+.55*dd+3.4))
    note(d,'illustration: a toy language of three generations, eight speakers each',a); return fin(im)
def sc_knock(t):
    c=C('d6'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); K=MJ['knock']
    if t<c[1]-.6:
        title(d,'Knock it, and see what grows back',a)
        for k,(key,nm,col,when) in enumerate((('ring:B','a part it remakes',DGOLD,cue('d6',0)+.38*(CE('d6',0)-c[0])),('ring:food','something from outside',BLUE,cue('d6',0)+.68*(CE('d6',0)-c[0])))):
            x0=150+k*560; y0=200; w=420; h=240; ak=a*ramp(t,when-.8,when); ln(d,[(x0,y0),(x0,y0+h),(x0+w,y0+h)],INK,ak,2); tx(d,x0+w/2,150,nm,30,col,ak,'ma',RG); tr=K[key]['trace']; n=len(tr); e=np.clip((t-when)/5.0,0,1)*(n-1); m=int(e)
            ln(d,[(x0,y0+h-h*.86),(x0+w,y0+h-h*.86)],GREY,ak*.6,1.5); tx(d,x0+w+6,y0+h-h*.86-14,'whole',20,GREY,ak,'la'); pts=[(x0+12,y0+h-h*.86),(x0+40,y0+h-h*.86),(x0+40,y0+h-h*.86*.3)]+[(x0+40+q/(n-1)*(w-50),y0+h-h*.86*tr[q]) for q in range(m+1)]
            if t>when: ln(d,pts,col,ak,5); dot(d,pts[-1][0],pts[-1][1],8,col,ak); tx(d,x0+54,y0+h-h*.86*.3+8,'knocked',22,INK,ak,'la')
            tx(d,x0+w/2,y0+h+20,'it grows back' if k==0 else 'it stays knocked',30,col,ak*ramp(t,when+4.2,when+5.2)); tx(d,x0+w/2,y0+h+62,'time →',20,GREY,ak)
        note(d,'illustration: the ring of three, in our model',a); return fin(im)
    if t<c[2]-.6:
        LP=MJ['loop']; title(d,'A small mathematical loop',a)
        for k,nm in enumerate(LP['makers']):
            x=130+k*170; v=part(t,'d6',1,min(k,3),7,.35) if k else ramp(t,c[1]+.5,c[1]+1.2); gold=nm in LP['restored'] and t>CE('d6',1)-1.6
            dot(d,x,290,26,GOLD if gold else GREY,a*v); ring(d,x,290,26,INK,a*v*.5,1.5); tx(d,x,330,nm.replace('its ','').replace(' ','\n',1) if len(nm)>12 else nm.replace('its ',''),24,INK,a*v)
        tx(d,640,150,'seven things made it what it was',32,INK,a*ramp(t,c[1]+5.5,c[1]+6.5)); tx(d,640,440,'restored after a knock: 1 of 7',54,DGOLD,a*ramp(t,CE('d6',1)-1.4,CE('d6',1)-.4),'ma',RG)
        note(d,'illustration: our own check on a loop that renews its starting point',a); return fin(im)
    gen=ramp(t,c[4]+2.0,c[4]+3.2); g=G['ml']; names=g['outside']; title(d,'A machine that learns',a); cx,cy=640,335; pos={'weights':(cx,cy)}; lab={'correction by people':'the people\nwho correct it','the questions asked':'the questions\nit is asked','training text':'training text'}
    ang=[-150,-100,-55,-15,35,90,145]
    for k,nm in enumerate(names): q=np.radians(ang[k]); pos[nm]=(cx+430*np.cos(q),cy+190*np.sin(q))
    ln(d,loop_pts(cx,cy,lerp(120,330,gen),lerp(86,150,gen)),VIR,a,3.5)
    wv=ramp(t,c[2]+3.5,c[2]+4.5); node(d,cx,cy,'weights',GOLD,a*wv,20,28); ln(d,loop_pts(cx,cy-34,22,20,30,np.pi*.75,np.pi*2.25),DGOLD,a*wv,3)
    for k,nm in enumerate(names):
        v=part(t,'d6',3,k,8,.02); inside=gen>0 and nm in ('training text','tests'); x,y=pos[nm]
        if inside: x=lerp(x,cx+(-190 if nm=='training text' else 190),gen); y=lerp(y,cy+10,gen)
        col=tuple(int(lerp(BLUE[q],GOLD[q],gen)) for q in range(3)) if inside else BLUE; arrow(d,(x,y),(cx,cy),col if not inside else DGOLD,a*v*.9,3,1,17,22,head=9)
        node(d,x,y,(('its own\npractice text' if nm=='training text' else 'its own tests') if (inside and gen>.5) else lab.get(nm,nm)),col,a*v,15,23,below=y>=cy)
    tx(d,cx+330,500,'1 of 8',54,DGOLD,a*ramp(t,CE('d6',3)-1.2,CE('d6',3)-.2)*(1-gen),'ma',RG); tx(d,cx+330,500,'3 of 8',54,DGOLD,a*ramp(t,CE('d6',4)-1.3,CE('d6',4)-.3),'ma',RG)
    note(d,'illustration: our simplified map',a); return fin(im)
_WS=None
def sc_with(t):
    global _WS
    c=C('d7'); im=footage('murm',t,c[0]-1,.5).convert('RGBA'); d=ImageDraw.Draw(im,'RGBA')
    q=win(t,c[0]+.5,c[1]-.3); lbl(d,(W/2,60),'sympoiesis',44,q,anchor='ma',f=RG); lbl(d,(W/2,130),'“collectively-producing systems that do not have',26,q*ramp(t,c[0]+5,c[0]+6),anchor='ma'); lbl(d,(W/2,172),'self-defined spatial or temporal boundaries”',26,q*ramp(t,c[0]+5,c[0]+6),anchor='ma'); lbl(d,(W/2,222),'Beth Dempster, 1998, as quoted by Haraway',20,q*ramp(t,c[0]+5.4,c[0]+6.4),anchor='ma')
    q1=win(t,c[1]+.4,c[3]-.3); lbl(d,(W/2,70),'“Sympoiesis is a simple word; it means ‘making-with.’',30,q1,anchor='ma'); lbl(d,(W/2,122),'Nothing makes itself; nothing is really autopoietic or self-organizing.”',30,q1*ramp(t,c[2]-.2,c[2]+.8),anchor='ma'); lbl(d,(W/2,174),'Donna Haraway, Staying with the Trouble, 2016',20,q1,anchor='ma')
    lbl(d,(40,H-150),'a flock from the museum: each line joins a bird to one it is following',20,.9*(1-ramp(t,c[3]-.5,c[3]+.5)))
    x=ramp(t,c[3]-.4,c[3]+.8)
    if x>0:
        if _WS is None: _WS=Image.open('/home/user/care/film3/workshop/shots/story_strike1.png').convert('RGB').resize((W,H),Image.LANCZOS)
        w2=_WS.convert('RGBA'); d2=ImageDraw.Draw(w2,'RGBA'); lbl(d2,(40,H-150),'lesson two: the iron answered every blow',22,1.); im=Image.blend(im,w2,x)
    return im.convert('RGB')
def made_with(d,a,people=1.,pulse_t=None,cx=930,cy=300,s=1.,labels=True):
    """The machine drawn as made-with: someone stands at every arrow that crosses the line."""
    ln(d,loop_pts(cx,cy,110*s,84*s),VIR,a,3.2); node(d,cx,cy,'',GOLD,a,16*s); ln(d,loop_pts(cx,cy-28*s,18*s,16*s,30,np.pi*.75,np.pi*2.25),DGOLD,a,2.6)
    for k,(nm,q) in enumerate((('the text',-140),('the goal',-40),('the test',40),('the question',140))):
        r=np.radians(q); x=cx+250*s*np.cos(r); y=cy+170*s*np.sin(r); arrow(d,(x,y),(cx,cy),BLUE,a*people,3,1,34*s,20*s,head=9)
        person(d,x,y+16*s,46*s,INK,a*people)
        if labels: tx(d,x,y+22*s,nm,22,INK,a*people)
        if pulse_t is not None: ph=(pulse_t*.6+k*.25)%1; dot(d,lerp(x,cx,ph),lerp(y,cy,ph),5*s,BLUE,a*people*np.sin(np.pi*ph))
def sc_matter(t):
    c=C('d8'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); q0=win(t,c[0]-.3,c[1]-.3); tx(d,W/2,260,'Why does this matter\nfor the machines we are building?',44,INK,q0,'ma',RG)
    L1=ramp(t,c[1]-.2,c[1]+.8); cx,cy=330,300; tx(d,cx,84,'discovered only',34,INK,L1,'ma',RG)
    pg(d,[(cx-110,cy-84),(cx+110,cy-84),(cx+110,cy+84),(cx-110,cy+84)],HAIR,L1*.5); ln(d,[(cx-110,cy-84),(cx+110,cy-84),(cx+110,cy+84),(cx-110,cy+84),(cx-110,cy-84)],INK,L1,4)
    P=ringnodes(cx,cy+6,46)
    for i in range(3): arrow(d,P[i],P[(i+1)%3],INK,L1,3,1,13,13,head=8)
    for p in P: node(d,p[0],p[1],'',GOLD,L1,11)
    g=ramp(t,c[1]+3,c[1]+4.2); ln(d,[(cx-250,cy+150),(cx-196,cy+120)],INK,L1*g,5); ring(d,cx-262,cy+158,16,INK,L1*g,3); person(d,cx-300,cy+236,60,INK,L1*g); tx(d,cx,cy+110,'a fact of nature:\nwe can only find out what it is',26,GREY,L1*g)
    R1=ramp(t,c[2]-.2,c[2]+.8); tx(d,930,84,'created and discovered',34,INK,R1,'ma',RG); made_with(d,R1,people=ramp(t,c[2]+2.5,c[2]+4),pulse_t=t if t>c[3] else None)
    k=ramp(t,c[3]+1.2,c[3]+2.2); ln(d,[(cx-18,cy-120),(cx-18,cy-140),(cx+18,cy-140),(cx+18,cy-120)],INK,L1*k,4); pg(d,[(cx-28,cy-120),(cx+28,cy-120),(cx+28,cy-88),(cx-28,cy-88)],INK,L1*k); tx(d,cx+44,cy-128,'a lock, fitted once',24,INK,L1*k,'la')
    tx(d,930,520,'the work at the arrows, which does not end',26,VIR,R1*ramp(t,c[3]+4.5,c[3]+5.5)); tx(d,W/2,560,'an argument, not a proof',26,DGOLD,ramp(t,c[4]+.3,c[4]+1.3))
    note(d,'illustration',a*L1); return fin(im)
_SHEET=None
def sc_nowhere(t):
    global _SHEET
    c=C('d9'); a=ramp(t,c[0]-1,c[0]+.2)
    if _SHEET is None:
        s=canvas(); dd=D(s); made_with(dd,1.,1.,None,cx=640,cy=320,s=1.25); tx(dd,640,60,'the loop',34,INK,1,'ma',RG); _SHEET=s.resize((W,H),Image.LANCZOS)
    z=lerp(1.,.30,ramp(t,c[2]+.3,c[2]+5.5)); im=Image.new('RGB',(W*Q,H*Q),(226,214,190)); d=D(im); cx,cy=640,340
    if z<.98:                                                    # the table, and the others round it
        tw,th=1500*z+300,760*z+260; pg(d,loop_pts(cx,cy+40*z,tw/2,th/2),(196,150,96),1); ring(d,cx,cy+40*z,1,INK,0)
        ln(d,loop_pts(cx,cy+40*z,tw/2,th/2),(120,84,44),1,4); o=ramp(t,c[2]+2.8,c[2]+4.6)
        for k,(px,py) in enumerate(((-.42,-.50),(.0,-.56),(.42,-.50),(-.60,.10),(.60,.10))): person(d,cx+px*tw,cy+40*z+py*th+10,150*z+40,INK,o,3)
        for k,(px,py) in enumerate(((-.30,-.2),(.33,-.16),(.30,.25))): pg(d,[(cx+px*tw-60*z,cy+py*th-40*z),(cx+px*tw+60*z,cy+py*th-46*z),(cx+px*tw+64*z,cy+py*th+36*z),(cx+px*tw-56*z,cy+py*th+40*z)],PAPER,o)
    sw,sh=int(W*z*.86*Q),int(H*z*.86*Q); sheet=_SHEET.resize((sw,sh),Image.LANCZOS); sx=int(cx*Q-sw/2); sy=int(cy*Q-sh/2-10*Q); sd=Image.new('RGBA',im.size,(0,0,0,0)); ImageDraw.Draw(sd).rectangle([sx+10*Q,sy+12*Q,sx+sw+10*Q,sy+sh+12*Q],fill=(60,40,20,70)); im=Image.alpha_composite(im.convert('RGBA'),sd.filter(ImageFilter.GaussianBlur(10*Q))).convert('RGB'); im.paste(sheet,(sx,sy)); d=D(im)
    h=ramp(t,c[0]+2.6,c[0]+4.2)                                    # the hand that is drawing it
    if h>0:
        k=z; hx=cx+ (300*k+40*(1-h)); hy=cy+ (190*k); s_=260*k+30
        ln(d,[(hx-s_*.62,hy-s_*.55),(hx-s_*.05,hy-s_*.02)],INK,h,6*k+2); pg(d,[(hx-s_*.66,hy-s_*.60),(hx-s_*.60,hy-s_*.50),(hx-s_*.70,hy-s_*.52)],INK,h)
        pg(d,[(hx-s_*.12,hy-s_*.18),(hx+s_*.26,hy-s_*.30),(hx+s_*.52,hy+s_*.02),(hx+s_*1.5,hy+s_*.62),(hx+s_*1.3,hy+s_*.95),(hx+s_*.30,hy+s_*.34),(hx-s_*.02,hy+s_*.12)],(232,196,160),h); ln(d,[(hx-s_*.12,hy-s_*.18),(hx+s_*.26,hy-s_*.30),(hx+s_*.52,hy+s_*.02),(hx+s_*1.5,hy+s_*.62)],INK,h,3*k+1.5); ln(d,[(hx-s_*.02,hy+s_*.12),(hx+s_*.30,hy+s_*.34),(hx+s_*1.3,hy+s_*.95)],INK,h,3*k+1.5)
    q=win(t,c[1]+.4,c[2]+1.0);
    if q>.02: d.rectangle([0,24*Q,W*Q,112*Q],fill=PAPER+(int(225*q),)); tx(d,W/2,36,'“the god trick of seeing everything from nowhere”',34,INK,q); tx(d,W/2,82,'Donna Haraway, Situated Knowledges, 1988',20,DGOLD,q)
    return fin(im)
_gr=np.random.default_rng(1820); CITY=[(float(x),float(w),float(h),int(k)) for x,w,h,k in zip(np.cumsum(_gr.uniform(52,104,15))+40,_gr.uniform(44,86,15),_gr.uniform(90,280,15),_gr.integers(0,4,15))]
BUILD=[(float(_gr.uniform(90,1190)),float(_gr.uniform(0,1)),int(_gr.integers(0,3))) for _ in range(54)]
def sc_city(t):
    c=C('d10'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); base=470; grow=ramp(t,c[0]+.5,c[1]+2)
    ln(d,[(40+k*20,base+26+5*np.sin(k*.9+t*.8)) for k in range(61)],BLUE,a*.6,2.5); ln(d,[(40+k*20,base+44+4*np.sin(k*.7+1+t*.6)) for k in range(61)],BLUE,a*.35,2)
    for i,(x,w,h,k) in enumerate(CITY):
        g=ez(np.clip(grow*1.6-i*.04,0,1)); fall=.12*np.sin(t*.5+i)*ramp(t,c[1],c[1]+2); hh=h*g*(1-max(0,fall)); top=base-hh
        if hh<4: continue
        ln(d,[(x,base),(x,top),(x+w,top),(x+w,base)],INK,a,3)
        if k==0: ln(d,[(x,top),(x+w/2,top-w*.5),(x+w,top)],INK,a,3)
        if k==1: ln(d,loop_pts(x+w/2,top,w/2,w*.42,24,np.pi,2*np.pi),INK,a,3)
        if k==2: ln(d,[(x+w*.3,top),(x+w*.3,top-34),(x+w*.7,top-34),(x+w*.7,top)],INK,a,3)
        for yy in np.arange(base-26,top+8,-34): ln(d,[(x-12,yy),(x+w+12,yy)],DGOLD,a*.8,1.6)        # scaffolding
        ln(d,[(x-12,base),(x-12,top-10)],DGOLD,a*.8,1.6); ln(d,[(x+w+12,base),(x+w+12,top-10)],DGOLD,a*.8,1.6)
        if i%3==0: ln(d,[(x+w+12,base),(x+w-6,top)],DGOLD,a*.8,2)
    rv=[ramp(t,c[2]+.4,c[2]+1.6),ramp(t,c[0]+3,c[0]+5),ramp(t,c[2]+5.2,c[2]+6.6)]
    for (x,u,kind) in BUILD:
        hgt=[h for (bx,w,h,k) in CITY if bx-14<=x<=bx+w+14]; y=base-(u*hgt[0]*grow*.9 if hgt else 0); col=(GREY,INK,VIR)[kind]; person(d,x,y,30,col,a*rv[kind]*(.7 if kind==0 else 1),2,dashed=(kind==2))
    q1=ramp(t,c[0]+4.8,c[0]+5.8); tx(d,W/2,36,'“Here on the banks of the Thames, Los builded Golgonooza”',32,INK,q1); tx(d,W/2,80,'William Blake, Jerusalem, plate 53',20,DGOLD,q1)
    q2=ramp(t,c[1]+2.6,c[1]+3.6); tx(d,W/2,120,'“ever building, ever falling”   Milton',28,VIR,q2)
    for k,(nm,col) in enumerate((('the dead',GREY),('the living',INK),('those not yet born',VIR))): tx(d,300+k*340,base+62,nm,24,col,rv[k])
    note(d,'our drawing, after Blake. The three kinds of builder are our own reading.',a); return fin(im)
def sc_found(t):
    c=C('d11'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); e1=CE('d11',1); s1=1-ramp(t,c[2]-.8,c[2]-.1)
    bx,by=250,360; g=a*s1; ring(d,bx,by-70,34,INK,g,3.5); ln(d,[(bx-30,by-40),(bx-52,by+40),(bx+52,by+40),(bx+30,by-40)],INK,g,3.5); pg(d,[(bx+20,by-30),(bx+120,by-10),(bx+150,by+70),(bx+60,by+90),(bx+10,by+30)],GOLD,g*.75); ln(d,[(bx+20,by-30),(bx+120,by-10),(bx+150,by+70),(bx+60,by+90),(bx+10,by+30),(bx+20,by-30)],DGOLD,g,3)
    q=ramp(t,c[0]+4.2,c[0]+5.2)*s1; tx(d,820,150,'“the baby creates the object\nbut the object was there\nwaiting to be created”',36,INK,q); tx(d,820,312,'D. W. Winnicott, The Use of an Object, 1969',22,DGOLD,q)
    v=ramp(t,c[1]-.2,c[1]+1)*s1; m=ramp(t,c[1]+.6,c[1]+3); ring(d,lerp(700,770,m),450,84,DGOLD,v,4); ring(d,lerp(940,870,m),450,84,BLUE,v,4); tx(d,lerp(660,720,m),436,'created',26,DGOLD,v); tx(d,lerp(980,922,m),436,'discovered',26,BLUE,v); tx(d,820,548,'both at once',28,INK,v*ramp(t,c[1]+2.8,c[1]+3.6))
    w=ramp(t,c[2]-.2,c[2]+1); L_=G['language']; pos={}
    for g_,i in L_['nodes']: pos[(g_,i)]=(170+i*134+(20 if g_%2 else 0),150+g_*120)
    if w>0:
        f=1-ramp(t,c[3]+1.2,c[3]+2.3)
        for (pa,pb) in L_['edges']: arrow(d,pos[tuple(pa)],pos[tuple(pb)],INK,.4*w*f,1.8,1,10,10,head=7)
        for (g_,i),(x,y) in pos.items(): person(d,x,y+10,30,(GREY,INK,INK)[g_],w*f,2)
        mx,my=640,500; mw=ramp(t,c[2]+3,c[2]+4.2)*f; node(d,mx,my,'our machines',GOLD,w*mw,16,24)
        for i in (1,3,4,6): arrow(d,pos[(2,i)],(mx,my),BLUE,w*mw,2.6,1,16,18,head=8)
    z=ramp(t,c[3]+2.4,c[3]+3.6); tx(d,W/2,230,'keep building, with',76,INK,z,'ma',RG)
    cr=ramp(t,e1+99,e1+100) if False else ramp(t,CE('d11',3)+2.0,CE('d11',3)+3.0); tx(d,W/2,372,'Sources: Good 1965 · Maturana & Varela 1980 · Dempster 1998 · Haraway 1988, 2016 · Winnicott 1969\nBlake: The Book of Urizen, Milton, Jerusalem · the counts and drawings are our own illustrations',20,GREY,cr)
    return fin(im)
def programme(t):
    L=[(0,sc_good),(cue('d2',0)-1.5,sc_cell),(cue('d3',0)-1.2,sc_urizen),(cue('d4',0)-1.2,sc_shapes),(cue('d5',0)-1.2,sc_count),(cue('d6',0)-1.2,sc_knock),(cue('d7',0)-1.2,sc_with),(cue('d8',0)-1.2,sc_matter),(cue('d9',0)-1.2,sc_nowhere),(cue('d10',0)-1.2,sc_city),(cue('d11',0)-1.2,sc_found)]
    X=1.0; cur=0
    for i,(a,f) in enumerate(L):
        if t>=a-X/2: cur=i
    im=L[cur][1](t)
    if cur>0 and t<L[cur][0]+X/2: im=Image.blend(L[cur-1][1](t),im,ez((t-(L[cur][0]-X/2))/X))
    return im
def one(args):
    i,t,out=args; programme(t).save(f'{out}/{i:05d}.jpg',quality=92); return i
if __name__=='__main__':
    a=float(sys.argv[1]); b=float(sys.argv[2]); out=S+'/frames'; os.makedirs(out,exist_ok=True); jobs=[(i,i/FPS,out) for i in range(int(a*FPS),int(b*FPS))]
    with Pool(4) as p: list(p.imap_unordered(one,jobs,chunksize=4))
    print('frames',len(jobs))
