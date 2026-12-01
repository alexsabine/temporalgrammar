# Lesson four, second cut. Usage: film5b.py <t0> <t1>. Real footage: the museum's cell, hive, flock and mycelium; Visscher's London (1616) and the author's own prints; Blake's London plate.
from film5 import *
import film5 as F1, cv2
I_='/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/images/'
SOFT=(70,78,84)
# ---------------- drawing, a little richer ----------------
def gnode(d,x,y,lab,col,a=1.,r=17,size=27,below=True):
    if a<=.02: return
    dot(d,x+3,y+5,r+1,(60,50,30),a*.22); dot(d,x,y,r,col,a); lt=tuple(min(255,int(c+(255-c)*.55)) for c in col); dot(d,x-r*.28,y-r*.30,r*.52,lt,a*.75); ring(d,x,y,r,INK,a*.75,2.2)
    if lab: tx(d,x,y+(r+8 if below else -(r+8)),lab,size,INK,a,'ma' if below else 'md')
def inkloop(d,cx,cy,rx,ry,col,a=1.,w=4.,u=1.,seed=0.):
    if a<=.02 or u<=0: return
    n=140; th=np.linspace(-np.pi/2,-np.pi/2+2*np.pi*u*1.012,max(4,int(n*u))); k=1+.018*np.sin(3*th+seed)+.011*np.sin(7*th+2*seed); pts=[(cx+rx*kk*np.cos(q),cy+ry*kk*np.sin(q)) for q,kk in zip(th,k)]
    for i in range(0,len(pts)-1,6): ln(d,pts[i:i+8],col,a,w*(.72+.5*abs(np.sin(i*.11+seed))))
def note(d,s,a=1.): tx(d,36,580,s,23,SOFT,a,'ld')
def cite(d,s,a=1.): tx(d,W-36,580,s,23,SOFT,a,'rd')
def tab(d,xy,s,size,a=1.,anchor='la',rule=GOLD,f=IT,pad=10,fill=INK):
    """A label on a solid paper tab with a thin rule, drawn at final size onto footage."""
    if a<=.02: return
    b=d.textbbox(xy,s,font=f(size),anchor=anchor); A=int(255*min(1,a)); d.rectangle([b[0]-pad-2,b[1]-pad+3,b[2]+pad+4,b[3]+pad+5],fill=(20,14,8,int(70*a))); d.rectangle([b[0]-pad,b[1]-pad,b[2]+pad,b[3]+pad],fill=PAPER+(int(246*a),)); d.rectangle([b[0]-pad,b[3]+pad-3,b[2]+pad,b[3]+pad],fill=rule+(A,)); d.text(xy,s,font=f(size),fill=fill+(A,),anchor=anchor)
def arrow1(d,p,q,col,a=1.,w=5,head=16):
    if a<=.02: return
    p=np.array(p,float); q=np.array(q,float); v=q-p; v/=max(1e-6,np.linalg.norm(v)); pv=np.array([-v[1],v[0]]); A=int(255*a)
    d.line([tuple(p+2),tuple(q-v*head*.6+2)],fill=(20,14,8,int(90*a)),width=w+2); d.line([tuple(p),tuple(q-v*head*.6)],fill=col+(A,),width=w); d.polygon([tuple(q),tuple(q-v*head+pv*head*.5),tuple(q-v*head-pv*head*.5)],fill=col+(A,))
def figure(d,x,y,s,col=INK,a=1.,wash=None):
    """A standing person as a small inked silhouette: head, shoulders, body."""
    if a<=.02: return
    body=[(x-s*.30,y),(x-s*.34,y-s*.42),(x-s*.20,y-s*.60),(x+s*.20,y-s*.60),(x+s*.34,y-s*.42),(x+s*.30,y)]
    if wash: pg(d,body,wash,a*.85); dot(d,x,y-s*.80,s*.17,wash,a*.85)
    ln(d,body,col,a,max(1.6,s*.045)); ring(d,x,y-s*.80,s*.17,col,a,max(1.6,s*.045))
def paperize(arr,grain=7,seed=3):
    """Aged paper: a little grain and a vignette, on an RGB float array."""
    h,w=arr.shape[:2]; r=np.random.default_rng(seed).normal(0,grain,(h,w,1)).astype(np.float32); yy,xx=np.mgrid[0:h,0:w].astype(np.float32); v=1-.20*(((xx/w-.5)**2+(yy/h-.5)**2)*1.9)**1.1; return np.clip((arr+r)*v[:,:,None],0,255).astype(np.uint8)
_IMG={}
def img(name):
    if name not in _IMG:
        if name=='full': a=np.asarray(Image.open(S+'/london_full.png').convert('RGB'),np.float32)[14:398]; _IMG[name]=Image.fromarray(paperize(a,5))
        elif name in ('L','R'): _IMG[name]=Image.fromarray(paperize(np.asarray(Image.open(S+f'/london_{name}.png').convert('RGB'),np.float32),5,4))
        elif name=='plate':
            p='/home/user/care/blake-images/london_songs.jpg'; src=p if (os.path.exists(p) and os.path.getsize(p)>60000) else I_+'14.jpg'; _IMG[name]=Image.open(src).convert('RGB')
        elif name=='strike': _IMG[name]=Image.open('/home/user/care/film3/workshop/shots/story_strike1.png').convert('RGB').resize((W,H),Image.LANCZOS)
    return _IMG[name]
def plate(name):
    """A real Blake plate from the fetched scans, cropped to the plate."""
    if ('pl',name) not in _IMG:
        a=Image.open('/home/user/care/blake-images/'+name+'.jpg').convert('RGB'); w,h=a.size
        if name=='london_songs': a=a.crop((835,630,1890,2310))
        elif name=='jerusalem_100': a=a.crop((int(w*.03),int(h*.02),int(w*.97),int(h*.98))).rotate(-90,expand=True)
        else: a=a.crop((int(w*.04),int(h*.03),int(w*.96),int(h*.97)))
        _IMG[('pl',name)]=a
    return _IMG[('pl',name)]
def hang(im,pl,x,y,hgt):
    """Hang a plate on the paper: mount, thin frame, soft shadow. Returns its width."""
    w=int(pl.width*hgt/pl.height); sh=Image.new('RGBA',im.size,(0,0,0,0)); ImageDraw.Draw(sh).rectangle([x-8,y-4,x+w+26,y+hgt+30],fill=(40,28,14,90)); im2=Image.alpha_composite(im.convert('RGBA'),sh.filter(ImageFilter.GaussianBlur(12))).convert('RGB'); im.paste(im2)
    im.paste(Image.new('RGB',(w+32,hgt+32),(58,42,26)),(x-16,y-16)); im.paste(Image.new('RGB',(w+20,hgt+20),(246,240,226)),(x-10,y-10)); im.paste(pl.resize((w,hgt),Image.LANCZOS),(x,y)); return w
def view(name,rect):
    """A 16:9 window onto one of the London images; rect = (x, y, width) in its own pixels."""
    x,y,w=rect; h=w*9/16; return img(name).transform((W,H),Image.EXTENT,(x,y,x+w,y+h),Image.BICUBIC)
def band(x,hgt=430,y=150,a=1.):
    """The whole panorama as a long strip on paper, x = 0..1 along it."""
    p=img('full'); w=int(p.width*hgt/p.height); key=('band',hgt)
    if key not in _IMG: _IMG[key]=p.resize((w,hgt),Image.LANCZOS)
    im=canvas().resize((W,H)); st=_IMG[key]; x0=int(np.clip(x,0,1)*(w-W)); im.paste(st.crop((x0,0,x0+W,hgt)),(0,y)); d=ImageDraw.Draw(im,'RGBA'); d.rectangle([0,y-4,W,y-1],fill=INK+(200,)); d.rectangle([0,y+hgt,W,y+hgt+3],fill=INK+(200,)); return im
def lerp3(a,b,u): return tuple(lerp(p,q,u) for p,q in zip(a,b))
# ---------------- a weave that grows like hyphae: tips wander, branch, and fuse where they meet ----------------
def grow_weave(seed=7,n0=9,steps=260):
    r=np.random.default_rng(seed); tips=[dict(x=float(r.uniform(80,1200)),y=735.,th=-np.pi/2+float(r.uniform(-.5,.5)),line=[],born=0,col=k%2) for k in range(n0)]; lines=[]; pts=[]
    for t in tips: lines.append(t)
    for s in range(steps):
        for t in list(tips):
            t['th']+=float(r.normal(0,.16)); t['th']=t['th']*.97+(-np.pi/2)*.03 if t['y']>260 else t['th']; nx=t['x']+7*np.cos(t['th']); ny=t['y']+7*np.sin(t['th']); t['line'].append((nx,ny,s)); fused=False
            if len(t['line'])>12:
                for (px,py,owner) in pts[::3]:
                    if owner is not t and (px-nx)**2+(py-ny)**2<60: fused=True; break
            pts.append((nx,ny,t)); t['x'],t['y']=nx,ny
            if fused or not (-40<nx<1320 and -40<ny<760): tips.remove(t); continue
            if r.random()<.034 and len(tips)<40: nt=dict(x=nx,y=ny,th=t['th']+float(r.choice([-1,1]))*float(r.uniform(.5,1.0)),line=[],born=s,col=1-t['col']); tips.append(nt); lines.append(nt)
    return [(l['col'],l['line']) for l in lines if len(l['line'])>3]
_WV=None
def weave(d,u,a=1.,w=4.2):
    global _WV
    if _WV is None: _WV=grow_weave()
    lim=u*260
    for col,line in _WV:
        p=[(x,y) for x,y,s in line if s<=lim]
        if len(p)>1: ln(d,p,(DGOLD,VIR)[col],a,w)
# ================= scenes =================
def sc_title(t):
    c=C('d1'); u=t/(c[0]+2.5); a=win(t,.5,c[0]-.2,1.0); im=band(.18+.14*ez(u),400,292).convert('RGBA'); d=ImageDraw.Draw(im,'RGBA')
    if a>.02: d.text((640,24),'Golgonooza',font=RG(120),fill=INK+(int(255*a),),anchor='ma'); d.rectangle([420,176,860,180],fill=GOLD+(int(255*a),)); d.text((640,192),'making oneself, and making-with',font=IT(42),fill=DGOLD+(int(255*a),),anchor='ma'); d.text((640,250),'lesson four',font=IT(24),fill=SOFT+(int(255*a),),anchor='ma')
    return im.convert('RGB')
def sc_good(t):
    c=C('d1')
    if t<c[0]-.2: return sc_title(t)
    im=canvas(); d=D(im); a=ramp(t,c[0]-.2,c[0]+.8); cx,cy,r=250,300,128; u=ramp(t,c[0]+.4,c[0]+3.5); inkloop(d,cx,cy,r,r,DGOLD,a,7,u*.93,1.)
    if u>.95: pg(d,[(cx-4,cy-r),(cx-28,cy-r-14),(cx-28,cy-r+14)],DGOLD,a)
    tx(d,cx,cy-40,'a machine\nthat designs\na better machine',30,INK,a*ramp(t,c[0]+2,c[0]+3))
    q1=ramp(t,c[1]+.6,c[1]+1.6); dd=CE('d1',1)-c[1]; q2=ramp(t,c[1]+.55*dd,c[1]+.55*dd+1)
    tx(d,820,170,'“the first ultraintelligent machine\nis the last invention\nthat man need ever make,',38,INK,q1); tx(d,820,336,'provided that the machine is docile enough\nto tell us how to keep it under control.”',32,VIR,q2); tx(d,820,442,'I. J. Good, 1965',27,DGOLD,q1)
    tx(d,cx,cy+r+24,'by itself',32,DGOLD,ramp(t,c[2]+1.2,c[2]+2.2)); tx(d,W/2,506,'What is the loop made of?',46,INK,ramp(t,c[3]+1.6,c[3]+2.6),'ma',RG)
    cite(d,'I. J. Good, Advances in Computers 6, 1965',q1)
    return Image.blend(sc_title(t),fin(im),ramp(t,c[0]-.2,c[0]+.8)) if t<c[0]+.8 else fin(im)
def sc_cell(t):
    c=C('d2'); im=footage('wool',t,c[0]-1.5,.42).convert('RGBA'); d=ImageDraw.Draw(im,'RGBA')
    tab(d,(40,40),'autopoiesis: self-making',38,ramp(t,c[0]+4.5,c[0]+5.5),f=RG); tab(d,(40,112),'Maturana & Varela, 1972; in English 1980',24,ramp(t,c[0]+5,c[0]+6),rule=VIR)
    tab(d,(40,176),'“a network of processes of production … of components”',28,win(t,c[1]+.5,c[2]-.3)); tab(d,(40,176),'a cell does make its own skin',28,ramp(t,c[2]+1.5,c[2]+2.5)*(1-ramp(t,c[3]-.5,c[3])))
    g=ramp(t,c[3]+2.2,c[3]+3.4); arrow1(d,(1010,170),(830,300),BLUE,g,6); arrow1(d,(780,340),(1030,260),DGOLD,g*ramp(t,c[3]+3,c[3]+4),6); tab(d,(1240,96),'and its surroundings: each nudges the other',26,g,anchor='ra',rule=BLUE)
    tab(d,(40,H-170),'a knitted model of a cell, from the museum',22,ramp(t,c[0],c[0]+1),rule=HAIR); return im.convert('RGB')
def sc_urizen(t):
    c=C('d3'); im=canvas().resize((W,H)); a=ramp(t,c[0]-1,c[0]+.3); z=1+.04*ramp(t,c[0]-1,CE('d3',0)+2); pl=plate('urizen_title'); w=hang(im,pl,150,30,int(540*z)); d=ImageDraw.Draw(im,'RGBA')
    q1=ramp(t,c[0]+3.4,c[0]+4.4); d.text((930,170),'“Self-closd,',font=RG(64),fill=INK+(int(255*q1),),anchor='ma'); d.text((930,246),'all-repelling”',font=RG(64),fill=INK+(int(255*q1),),anchor='ma'); d.text((930,350),'William Blake, The Book of Urizen, 1794',font=IT(27),fill=DGOLD+(int(255*q1),),anchor='ma')
    d.text((930,420),'Urizen, bent over his own book',font=IT(30),fill=SOFT+(int(255*ramp(t,c[0]+1,c[0]+2)),),anchor='ma'); d.text((930,520),'title page; the words are from the first chapter\nLibrary of Congress, Lessing J. Rosenwald Collection',font=IT(21),align='center',fill=SOFT+(int(255*a),),anchor='ma'); return im
def sc_shapes(t):
    c=C('d4'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); g3=ramp(t,c[2]+.2,c[2]+1.6)
    if g3<1:
        a1=a*(1-g3); P=ringnodes(640,300,140); dd=CE('d4',0)-c[0]
        u=ramp(t,c[0]+.45*dd,c[0]+.45*dd+1.6); arrow(d,P[0],P[1],INK,a1,5,u,26,26,head=15); u2=ramp(t,c[0]+.8*dd,c[0]+.8*dd+1.5); arrow(d,P[1],P[2],INK,a1,5,u2,26,26,head=15); arrow(d,P[2],P[0],INK,a1,5,u2,26,26,head=15)
        for k,p in enumerate(P): gnode(d,p[0],p[1],'a part' if k==0 else '',(200,196,186),a1*ramp(t,c[0]+.4+k*.5,c[0]+1+k*.5),20,30,below=False)
        tx(d,P[0][0]+290,P[0][1]+70,'“is needed to make,\nor mend”',30,DGOLD,a1*ramp(t,c[0]+.6*dd,c[0]+.6*dd+1),'la')
        inkloop(d,640,322,250,228,VIR,a1,5,ramp(t,c[1]+.6,c[1]+3.2),3.); tx(d,640,558,'the line round “the system”',30,VIR,a1*ramp(t,c[1]+2.6,c[1]+3.4))
    if g3>0:
        cols=[240,640,1040]; names=['a sealed ring','a ring with makers outside','a mesh']; subs=['the dream','every case we have counted','no line to draw']; on=[c[3],c[4],c[5]]
        for k in range(3):
            ak=g3*a*(.30+.70*ramp(t,on[k]-.3,on[k]+.6)); cx=cols[k]; tx(d,cx,70,names[k],36,INK,ak,'ma',RG); tx(d,cx,120,subs[k],27,DGOLD,ak*ramp(t,on[k]+1.5,on[k]+2.5))
            if k<2:
                P=ringnodes(cx,340,84)
                for i in range(3): arrow(d,P[i],P[(i+1)%3],INK,ak,4.5,ramp(t,on[k]-.2+i*.3,on[k]+.6+i*.3) if k==0 else 1,20,20,head=13)
                if k==1:
                    for i,(ox,oy) in enumerate(((cx-160,215),(cx+165,250),(cx,535))): arrow(d,(ox,oy),P[i],BLUE,ak,4,ramp(t,on[1]+2.3+i*.5,on[1]+3.1+i*.5),16,20,head=13); gnode(d,ox,oy,'',BLUE,ak*ramp(t,on[1]+2+i*.5,on[1]+2.6+i*.5),14)
                for p in P: gnode(d,p[0],p[1],'',GOLD,ak,17)
                inkloop(d,cx,348,150,138,VIR,ak,4.5,1,4.+k)
            else:
                P=[(cx+x*165,340+y*165) for x,y in F1.MESH]
                for i,j in F1.MESHE: arrow(d,P[i],P[j],INK,ak*.8,2.8,1,13,13,head=9)
                dd=CE('d4',5)-c[5]
                for q,(bx,by,br) in enumerate(((cx-55,305,86),(cx+45,372,112))):
                    ub=win(t,c[5]+.35*dd+q*.28*dd,c[5]+.35*dd+q*.28*dd+.3*dd+2,.5); inkloop(d,bx,by,br,br*.9,VIR,ak*ub,4,1,q)
                    if ub>.3:
                        ins=lambda p: ((p[0]-bx)/br)**2+((p[1]-by)/(br*.9))**2<1
                        for i,j in F1.MESHE:
                            if ins(P[j]) and not ins(P[i]): arrow(d,P[i],P[j],BLUE,ak*ub,4,1,13,13,head=11)
                for p in P: gnode(d,p[0],p[1],'',(200,196,186),ak,11)
        note(d,'illustration: three shapes a map of makers can take',g3*a)
    return fin(im)
def graph_plate(d,g,pos,a,reveal,cx,cy,rx,ry,count_a=0.,lab_size=27,seed=1.):
    inkloop(d,cx,cy,rx,ry,VIR,a,5,1,seed)
    for (p,q) in g['edges']:
        if p==q: continue
        r=min(reveal(p),reveal(q)); col=BLUE if p in g['outside'] else (DGOLD if q in g['outside'] else INK); arrow(d,pos[p],pos[q],col,a*(.95 if col!=INK else .6),4 if col!=INK else 3,r,20,20,head=12,bend=.0 if col!=INK else 11)
    for nme,(x,y) in pos.items(): gnode(d,x,y,nme,GOLD if nme in g['remade'] else BLUE,a*reveal(nme),17,lab_size,below=y>=cy)
    if count_a>0: tx(d,cx,cy+ry+14,f"{len(g['remade'])} of {g['needs']}",62,DGOLD,a*count_a,'ma',RG)
MM=None
def myc_frame(t,t0,dur):
    global MM
    if MM is None: MM=json.load(open(S+'/myc/meta.json'))
    n=len(MM['meta']); x=np.clip((t-t0)/dur,0,1)*(n-1); i=int(x); f=x-i; A=Image.open(f'{S}/myc/{i:04d}.jpg').convert('RGB'); B=Image.open(f'{S}/myc/{min(n-1,i+1):04d}.jpg').convert('RGB'); fr=Image.blend(A,B,f) if f>.02 else A
    h=H; w=int(fr.width*h/fr.height); fr=fr.resize((w,h),Image.LANCZOS); bg=fr.resize((W,H),Image.BILINEAR).filter(ImageFilter.GaussianBlur(40)); bg=Image.eval(bg,lambda v:int(v*.55)); x0=(W-w)//2; bg.paste(fr,(x0,0)); m=MM['meta'][i]; return bg,m,x0,w
def sc_count(t):
    c=C('d5'); a=ramp(t,c[0]-1,c[0]+.2)
    if t<c[2]-.6:
        im=canvas(); d=D(im); g0=1-ramp(t,c[1]-.8,c[1]-.1); title(d,'Count the makers',a)
        gnode(d,440,236,'',GOLD,a*g0*part(t,'d5',0,1,4),20); tx(d,476,214,'what it remakes for itself',34,INK,a*g0*part(t,'d5',0,1,4),'la'); gnode(d,440,322,'',BLUE,a*g0*part(t,'d5',0,2,4),20); tx(d,476,300,'what comes from outside',34,INK,a*g0*part(t,'d5',0,2,4),'la'); tx(d,640,410,'then count',44,DGOLD,a*g0*part(t,'d5',0,3,4),'ma',RG)
        g1=ramp(t,c[1]-.3,c[1]+.6)
        if g1>0:
            g=G['cell']; pos={'membrane':(580,200),'enzymes':(740,310),'ribosomes':(580,420),'genes':(430,310),'food':(1040,190),'energy':(1050,430),'parent cell':(150,310)}; order=['membrane','enzymes','ribosomes','genes','food','energy','parent cell']
            graph_plate(d,g,pos,a*g1,lambda nme: part(t,'d5',1,order.index(nme),8,.08),585,310,270,180,count_a=ramp(t,CE('d5',1)-1.2,CE('d5',1)-.2)); tx(d,90,104,'a living cell',36,INK,a*g1,'la',RG); note(d,'illustration: our simplified map',a*g1)
        return fin(im)
    if t<c[4]-.6:                                                # the hive
        im=footage('hive',t,c[2]-1,.5).convert('RGBA'); d=ImageDraw.Draw(im,'RGBA'); ins=[('workers',(450,170)),('queen',(660,120)),('comb',(250,96)),('stores',(990,96))]; outs=[('flowers',(1000,420),None),('water',(120,476),(300,330)),('weather',(400,500),(520,335)),('a hollow',(660,500),(700,340)),('mates from other hives',(110,400),(330,250))]
        for k,(nm,p) in enumerate(ins): tab(d,p,nm,28,part(t,'d5',2,k,10,.05),rule=GOLD)
        for k,(nm,p,q) in enumerate(outs):
            v=part(t,'d5',2,4+k,10,.05); tab(d,p,nm,26,v,rule=BLUE)
            if q: arrow1(d,(p[0]+50,p[1]-16),q,BLUE,v,5)
        arrow1(d,(880,372),(880,296),BLUE,part(t,'d5',2,4,10,.05),6); tab(d,(W/2,292),'4 of 9',60,ramp(t,CE('d5',2)-1.2,CE('d5',2)-.2),anchor='ma',f=RG,fill=DGOLD)
        b=ramp(t,c[3]+3.6,c[3]+4.8); arrow1(d,(930,296),(930,372),DGOLD,b,6); tab(d,(1000,330),'both ways',26,b,rule=GOLD)
        tab(d,(40,H-170),'the museum’s hive  ·  illustration: our simplified map',22,1,rule=HAIR); return im.convert('RGB')
    if t<c[6]-.6:                                                # the fungus: wide, then in to one junction
        im,m,x0,w=myc_frame(t,c[4]-1.0,CE('d5',5)+1.2-(c[4]-1.0)); im=im.convert('RGBA'); d=ImageDraw.Draw(im,'RGBA'); zoomed='fus' in m
        tab(d,(40,40),'a fungus in the soil',36,ramp(t,c[4]+.5,c[4]+1.5),f=RG); tab(d,(40,108),f"day {m['t']:.0f}: it grows, branches and fuses",24,ramp(t,c[4]+1.5,c[4]+2.5),rule=VIR)
        if zoomed:
            fx=x0+m['fus'][0]*w; fy=m['fus'][1]*H; g=ramp(t,c[5]-1.5,c[5]-.3); d.ellipse([fx-46,fy-46,fx+46,fy+46],outline=GOLD+(int(255*g),),width=5); tab(d,(fx,fy+66),'two threads fuse: a junction',26,g,anchor='ma',rule=GOLD)
        ins=[('threads',(1010,150)),('growing tips',(1010,214)),('junctions',(1010,278))]; outs=[('dead wood',(60,190)),('water',(60,250)),('soil',(60,310)),('the colony it came from',(60,370))]
        for k,(nm,p) in enumerate(ins): tab(d,p,nm,28,part(t,'d5',5,k,8,.02),rule=GOLD)
        for k,(nm,p) in enumerate(outs): tab(d,p,nm,26,part(t,'d5',5,3+k,8,.02),rule=BLUE)
        tab(d,(1110,410),'3 of 7',60,ramp(t,CE('d5',5)-1.2,CE('d5',5)-.2),anchor='ma',f=RG,fill=DGOLD)
        tab(d,(40,H-262),'the museum’s model of a cord-forming fungus (after Trinci 1974; Boddy 1999; Heaton and others 2010)',21,1,rule=HAIR); tab(d,(40,H-218),'it fuses and shares within itself; what such networks carry between trees is disputed (Karst, Jones & Hoeksema 2023)',21,1,rule=HAIR); return im.convert('RGB')
    im=canvas(); d=D(im); L_=G['language']; title(d,'A language',a); rows=['the dead','our elders','us']; pos={}; c4=c[6]
    for g_,i in L_['nodes']: pos[(g_,i)]=(210+i*130+(22 if g_%2 else 0),176+g_*150)
    for (pa,pb) in L_['edges']: arrow(d,pos[tuple(pa)],pos[tuple(pb)],INK,.5,2.2,ramp(t,c4+.5+pb[0]*.9,c4+1.7+pb[0]*.9),12,12,head=9)
    for (g_,i),(x,y) in pos.items(): gnode(d,x,y,'',(200,196,186) if g_<2 else GOLD,ramp(t,c4+.2+g_*.9,c4+.9+g_*.9),11)
    for g_,nm in enumerate(rows): tx(d,96,160+g_*150,nm,30,INK if g_<2 else DGOLD,ramp(t,c4+.2+g_*.9,c4+.9+g_*.9),'ma')
    dd=CE('d5',6)-c4; ub=ramp(t,c4+.5*dd,c4+.5*dd+2); inkloop(d,680,476,540,46,VIR,1,4.5,ub,5.)
    if ub>.9:
        for (pa,pb) in L_['edges']:
            if pb[0]==2 and pa[0]<2: arrow(d,pos[tuple(pa)],pos[tuple(pb)],BLUE,ramp(t,c4+.5*dd+2,c4+.5*dd+3),3.2,1,12,12,head=10)
    tx(d,640,538,f"draw the line round us: {100*L_['crossing_for_the_living_generation']:.0f}% of the makers of our words are outside it",28,VIR,ramp(t,c4+.5*dd+2.4,c4+.5*dd+3.4))
    note(d,'illustration: a toy language of three generations, eight speakers each',a); return fin(im)
def bar(d,xy,w,level,col,a,label):
    x,y=xy; tab(d,(x,y),label,24,a,rule=col); A=int(255*a); d.rectangle([x-10,y+44,x-10+w,y+62],fill=PAPER+(int(246*a),)); d.rectangle([x-10,y+44,x-10+w*level,y+62],fill=col+(A,)); d.rectangle([x-10,y+44,x-10+w,y+62],outline=INK+(int(160*a),),width=1)
def sc_knock(t):
    c=C('d6'); a=ramp(t,c[0]-1,c[0]+.2); K=MJ['knock']
    if t<c[2]-.6:                                                # take things away from the hive
        im=footage('hive',t,c[0]-1,.5).convert('RGBA'); d=ImageDraw.Draw(im,'RGBA'); dd=CE('d6',0)-c[0]; t1=c[0]+.5*dd; tr=K['hive:comb']['trace']; e=np.clip((t-t1)/5.0,0,1)*(len(tr)-1); lv=1. if t<t1 else tr[int(e)]
        hole=(1-lv)/.7; pts=[(430,70),(640,60),(700,150),(650,250),(470,262),(400,170)]
        if hole>.02: d.polygon(pts,fill=(34,22,12,int(235*min(1,hole)))); d.line(pts+[pts[0]],fill=PAPER+(int(200*min(1,hole)),),width=3)
        tab(d,(40,40),'take things away',36,ramp(t,c[0]+.3,c[0]+1.3),f=RG); bar(d,(60,130),300,lv,GOLD,ramp(t,t1-.6,t1+.2),'wax comb: the bees make more')
        t2=c[1]+.4; tr2=K['hive:flowers']['others_trace']['stores']; e2=np.clip((t-t2)/6.0,0,1)*(len(tr2)-1); g=ramp(t,t2-.3,t2+.8)
        if g>0: d.rectangle([566,366,944,542],fill=(92,84,70,int(236*g))); tab(d,(755,440),'the flowers, gone',26,g,anchor='ma',rule=BLUE); bar(d,(60,250),300,lerp(1,.3,g),BLUE,g,'flowers: nothing inside can replace them'); bar(d,(60,370),300,1. if t<t2 else tr2[int(e2)],GOLD,g,'the hive’s stores: shrink to match')
        tab(d,(40,H-170),'the museum’s hive  ·  illustration: levels from our simplified model',22,1,rule=HAIR); return im.convert('RGB')
    im=canvas(); d=D(im); gen=ramp(t,c[4]+2.0,c[4]+3.2); gen2=ramp(t,c[5]+2.0,c[5]+3.2); wide=ramp(t,c[7]+.2,c[7]+2.4); g=G['ml']; names=g['outside']; title(d,'A machine that learns',a*(1-wide)); cx,cy=640,352; pos={'weights':(cx,cy)}; lab={'correction by people':'the people\nwho correct it','the questions asked':'the questions\nit is asked'}
    ang=[-150,-100,-55,-15,35,90,145]; INS={'training text':(-200,12,gen,'its own\npractice text'),'tests':(200,12,gen,'its own tests'),'the questions asked':(-120,84,gen2,'its own\nquestions')}
    for k,nm in enumerate(names): q=np.radians(ang[k]); pos[nm]=(cx+440*np.cos(q),cy+172*np.sin(q))
    inkloop(d,cx,cy,lerp(lerp(128,340,gen),600,wide),lerp(lerp(lerp(92,156,gen),176,gen2),262,wide),VIR,a,5,1,6.); wv=ramp(t,c[2]+3.5,c[2]+4.5); P2={}
    for k,nm in enumerate(names):
        v=part(t,'d6',3,k,8,.02); x,y=pos[nm]; gg=0.
        if nm in INS: dx,dy,gg,_=INS[nm]; x=lerp(x,cx+dx,gg); y=lerp(y,cy+dy,gg)
        P2[nm]=(x,y); col=tuple(int(lerp(BLUE[q],GOLD[q],gg)) for q in range(3)); arrow(d,(x,y),(cx,cy),DGOLD if gg>.5 else BLUE,a*.95,4,v,20,26,head=12)
    hi=ramp(t,c[6]+.4,c[6]+1.4)                                    # what it is for, and who decides: people stand at those arrows
    for nm,(fx,fy) in (('goals',(-70,-34)),('correction by people',(78,-26))): x,y=P2[nm]; figure(d,x+fx,y+fy+40,62,INK,a*hi,wash=(214,222,236)); ring(d,x,y,27,GOLD,a*hi*(1-wide),4)
    if wide>0:                                                    # the line taken wide enough goes round everyone: the picture becomes the mesh
        ppl=[(150,170),(330,560),(1010,575),(1150,200),(640,110),(120,420),(1180,430)]
        for i,(x,y) in enumerate(ppl): figure(d,x,y,58,INK,a*wide*ramp(t,c[7]+.6+i*.15,c[7]+1.2+i*.15),wash=(226,220,206))
        allp=list(P2.values())+[(x,y-36) for x,y in ppl]
        for i,p_ in enumerate(allp):
            for j in sorted(range(len(allp)),key=lambda q: (allp[q][0]-p_[0])**2+(allp[q][1]-p_[1])**2)[1:3]: arrow(d,p_,allp[j],INK,a*.5*wide,2.4,ramp(t,c[7]+1.0+i*.08,c[7]+2.0+i*.08),18,18,head=9)
        tx(d,640,26,'draw the line wide enough, and it goes round all of us',34,VIR,a*ramp(t,c[7]+1.8,c[7]+2.6),'ma',RG)
    for k,nm in enumerate(names):
        v=part(t,'d6',3,k,8,.02); x,y=P2[nm]; gg=INS[nm][2] if nm in INS else 0.; col=tuple(int(lerp(BLUE[q],GOLD[q],gg)) for q in range(3)); gnode(d,x,y,(INS[nm][3] if (nm in INS and gg>.5) else lab.get(nm,nm)),col,a*v,17,26,below=y>=cy)
    gnode(d,cx,cy,'weights',GOLD,a*wv,23,30); ln(d,loop_pts(cx,cy-38,24,22,30,np.pi*.75,np.pi*2.25),DGOLD,a*wv,3.5)
    n8=[(G['ml'],ramp(t,CE('d6',3)-1.2,CE('d6',3)-.2)*(1-gen)),(G['ml_generous'],ramp(t,CE('d6',4)-1.3,CE('d6',4)-.3)*(1-gen2)),(G['ml_most'],ramp(t,CE('d6',5)-1.0,CE('d6',5)-.1)*(1-wide))]
    for gph,al in n8: tx(d,cx+400,470,f"{len(gph['remade'])} of {gph['needs']}",62,DGOLD,a*al,'ma',RG)
    note(d,'illustration: our simplified map',a); return fin(im)
def sc_with(t):
    c=C('d7'); im=footage('murm',t,c[0]-1,.5).convert('RGBA'); d=ImageDraw.Draw(im,'RGBA')
    q=win(t,c[0]+.5,c[1]-.3); tab(d,(W/2,44),'sympoiesis',50,q,anchor='ma',f=RG); tab(d,(W/2,138),'“collectively-producing systems that do not have',28,q*ramp(t,c[0]+5,c[0]+6),anchor='ma',rule=VIR); tab(d,(W/2,190),'self-defined spatial or temporal boundaries”',28,q*ramp(t,c[0]+5,c[0]+6),anchor='ma',rule=VIR); tab(d,(W/2,246),'Beth Dempster, 1998, as quoted by Haraway',23,q*ramp(t,c[0]+5.4,c[0]+6.4),anchor='ma',rule=HAIR)
    q1=win(t,c[1]+.4,c[3]-.3); tab(d,(W/2,60),'“Sympoiesis is a simple word; it means ‘making-with.’',32,q1,anchor='ma'); tab(d,(W/2,120),'Nothing makes itself; nothing is really autopoietic or self-organizing.”',32,q1*ramp(t,c[2]-.2,c[2]+.8),anchor='ma'); tab(d,(W/2,180),'Donna Haraway, Staying with the Trouble, 2016',23,q1,anchor='ma',rule=HAIR)
    tab(d,(40,H-170),'a flock from the museum: each line joins a bird to one it is following',22,(1-ramp(t,c[3]-.5,c[3]+.5)),rule=HAIR)
    x=ramp(t,c[3]-.4,c[3]+.8)
    if x>0: w2=img('strike').convert('RGBA'); d2=ImageDraw.Draw(w2,'RGBA'); tab(d2,(40,H-170),'lesson two: the iron answered every blow',26,1.); im=Image.blend(im,w2,x)
    return im.convert('RGB')
def made_with(d,a,people=1.,pulse_t=None,cx=930,cy=310,s=1.,labels=True):
    inkloop(d,cx,cy,118*s,90*s,VIR,a,4.5,1,7.)
    for k,(nm,q) in enumerate((('the text',-140),('the goal',-40),('the test',40),('the question',140))):
        r=np.radians(q); x=cx+262*s*np.cos(r); y=cy+178*s*np.sin(r); arrow(d,(x,y),(cx,cy),BLUE,a*people,4,1,40*s,24*s,head=12); figure(d,x,y+22*s,58*s,INK,a*people,wash=(214,222,236))
        if labels: tx(d,x,y+26*s,nm,25,INK,a*people)
        if pulse_t is not None: ph=(pulse_t*.6+k*.25)%1; dot(d,lerp(x,cx,ph),lerp(y,cy,ph),6*s,BLUE,a*people*np.sin(np.pi*ph))
    gnode(d,cx,cy,'',GOLD,a,19*s); ln(d,loop_pts(cx,cy-32*s,20*s,18*s,30,np.pi*.75,np.pi*2.25),DGOLD,a,3)
def sc_matter(t):
    c=C('d8'); im=canvas(); d=D(im); a=ramp(t,c[0]-1,c[0]+.2); q0=win(t,c[0]-.3,c[1]-.3); tx(d,W/2,250,'Why does this matter\nfor the machines we are building?',48,INK,q0,'ma',RG)
    L1=ramp(t,c[1]-.2,c[1]+.8); cx,cy=320,310; tx(d,cx,70,'discovered only',38,INK,L1,'ma',RG)
    pg(d,[(cx-112,cy-80),(cx+124,cy-80),(cx+124,cy+96),(cx-112,cy+96)],(60,50,30),L1*.18); pg(d,[(cx-118,cy-88),(cx+118,cy-88),(cx+118,cy+88),(cx-118,cy+88)],(238,228,204),L1); ln(d,[(cx-118,cy-88),(cx+118,cy-88),(cx+118,cy+88),(cx-118,cy+88),(cx-118,cy-88)],INK,L1,5)
    P=ringnodes(cx,cy+8,50)
    for i in range(3): arrow(d,P[i],P[(i+1)%3],INK,L1,3.5,1,15,15,head=10)
    for p in P: gnode(d,p[0],p[1],'',GOLD,L1,12)
    g=ramp(t,c[1]+3,c[1]+4.2); figure(d,cx-250,cy+120,84,INK,L1*g,wash=(226,220,206)); ln(d,[(cx-228,cy+62),(cx-150,cy+26)],INK,L1*g,7); ring(d,cx-140,cy+20,13,INK,L1*g,4); tx(d,cx,cy+108,'a fact of nature:\nwe can only find out what it is',29,SOFT,L1*g)
    R1=ramp(t,c[2]-.2,c[2]+.8); tx(d,930,70,'created and discovered',38,INK,R1,'ma',RG); made_with(d,R1,people=ramp(t,c[2]+2.5,c[2]+4),pulse_t=t if t>c[3] else None)
    k=ramp(t,c[3]+1.2,c[3]+2.2); ln(d,loop_pts(cx,cy-112,22,26,24,np.pi,2*np.pi),INK,L1*k,6); pg(d,[(cx-34,cy-112),(cx+34,cy-112),(cx+34,cy-70),(cx-34,cy-70)],INK,L1*k); tx(d,cx+52,cy-116,'a lock, fitted once',27,INK,L1*k,'la')
    tx(d,930,528,'the work at the arrows, which does not end',29,VIR,R1*ramp(t,c[3]+4.5,c[3]+5.5)); tx(d,320,528,'an argument, not a proof',29,DGOLD,ramp(t,c[4]+.3,c[4]+1.3)); note(d,'illustration',a*L1); return fin(im)
_HF={}
def seq(folder,pre,u,n):
    x=np.clip(u,0,1)*(n-1); i=int(x); f=x-i; g=lambda j: _HF.setdefault((pre,j),Image.open(f'{S}/{folder}/{pre}_{min(n-1,j):04d}.jpg').convert('RGB').resize((W,H),Image.LANCZOS)); return Image.blend(g(i),g(i+1),f) if f>.02 else g(i)
NH=121
def sc_nowhere(t):
    c=C('d9'); u=ramp(t,c[2]+.2,c[2]+6.4); im=seq('hand','h',u,NH).convert('RGBA'); d=ImageDraw.Draw(im,'RGBA'); q=win(t,c[1]+.3,c[2]+1.2); tab(d,(W/2,44),'“the god trick of seeing everything from nowhere”',34,q,anchor='ma'); tab(d,(W/2,108),'Donna Haraway, Situated Knowledges, 1988',23,q,anchor='ma',rule=HAIR)
    tab(d,(40,H-170),'the hand is in the picture',26,win(t,c[2]+1.8,c[2]+5),rule=GOLD); tab(d,(W-40,H-170),'so are the others at the table',26,ramp(t,c[2]+4.6,c[2]+5.6),anchor='ra',rule=GOLD); return im.convert('RGB')
# ---- two Londons ----
def walk_path():
    """The straight ('charter'd') way and the path actually walked, in the pixels of the left print. Deterministic."""
    A=np.array([190.,1182.]); B=np.array([1350.,1160.]); r=np.random.default_rng(1794); n=400; s=np.linspace(0,1,n); base=A[None,:]+(B-A)[None,:]*s[:,None]; perp=np.array([-(B-A)[1],(B-A)[0]]); perp/=np.linalg.norm(perp)
    off=50*np.sin(s*np.pi*5.2+.6)+30*np.sin(s*np.pi*11+1.9)+16*np.sin(s*np.pi*23); off*=np.sin(np.pi*s)**.5; along=22*np.sin(s*np.pi*8+.3)*np.sin(np.pi*s); P=base+perp[None,:]*off[:,None]+((B-A)/np.linalg.norm(B-A))[None,:]*along[:,None]
    seg=np.linalg.norm(np.diff(P,axis=0),axis=1); cum=np.concatenate([[0],np.cumsum(seg)]); L1=float(cum[-1]); L0=float(np.linalg.norm(B-A)); ext=np.abs(off); idx=[int(i) for i in np.argsort(-ext)]; faces=[]
    for i in idx:
        if all(abs(i-j)>36 for j in faces) and 20<i<n-20: faces.append(i)
        if len(faces)==6: break
    return dict(A=A,B=B,P=P,cum=cum,L0=L0,L1=L1,ratio=L1/L0,faces=sorted(faces))
WP=walk_path(); json.dump(dict(straight=WP['L0'],walked=WP['L1'],ratio=WP['ratio'],extra_share=(WP['L1']-WP['L0'])/WP['L0']),open(S+'/maths_path.json','w'))
def sc_londons(t):
    c=C('d10'); e0=CE('d10',0)
    if t<c[1]-.8:                                                # Visscher: from the sky
        u=(t-(c[0]-1.2))/(c[1]-.8-(c[0]-1.2)); im=band(.02+.80*u,470,150).convert('RGBA'); d=ImageDraw.Draw(im,'RGBA'); tab(d,(40,30),'Visscher’s view of London, 1616',34,ramp(t,c[0]+2.5,c[0]+3.5),f=RG); tab(d,(40,92),'Folger Shakespeare Library print; details from the author’s own prints',21,ramp(t,c[0]+3,c[0]+4),rule=HAIR)
        tab(d,(W-40,60),'every roof, and nobody in it',30,ramp(t,e0-2.6,e0-1.6),anchor='ra',rule=VIR); return im.convert('RGB')
    if t<c[2]-.8:                                                # Blake: walked
        im=canvas().resize((W,H)); pw=hang(im,plate('london_songs'),150,28,548); d=ImageDraw.Draw(im,'RGBA'); a=ramp(t,c[1]-.6,c[1]+.4)
        lines=['“I wander thro’ each charter’d street.','Near where the charter’d Thames does flow','And mark in every face I meet','Marks of weakness, marks of woe”']; dd=CE('d10',1)-c[1]
        for k,l in enumerate(lines): d.text((600,130+k*58),l,font=IT(38),fill=INK+(int(255*ramp(t,c[1]+.28*dd+k*.16*dd,c[1]+.28*dd+k*.16*dd+.8)),))
        d.text((600,386),'William Blake, London, Songs of Experience, 1794',font=IT(27),fill=DGOLD+(int(255*a),)); d.text((600,436),'“I wander”: the present tense. He is still walking.',font=IT(28),fill=VIR+(int(255*ramp(t,CE('d10',1)-.8,CE('d10',1)+.2)),)); d.text((600,548),'words and stops as on the plate; apostrophes as usually printed  ·  plate: The Huntington Library',font=IT(20),fill=SOFT+(int(255*a),)); return im
    if t<c[4]-.8:                                                # street level: the straight way and the walked one
        y0s=960; k=W/1300; sy=250; im=canvas().resize((W,H)); strip=img('L').crop((120,y0s,1420,1280)).resize((W,int((1280-y0s)*k)),Image.LANCZOS); im.paste(strip,(0,sy)); im=im.convert('RGBA'); d=ImageDraw.Draw(im,'RGBA'); d.rectangle([0,sy-4,W,sy-1],fill=INK+(200,)); d.rectangle([0,sy+strip.height,W,sy+strip.height+3],fill=INK+(200,)); Sx=lambda p: ((p[0]-120)*k,sy+(p[1]-y0s)*k)
        g=ramp(t,c[2]+1.2,c[2]+2.4); A_,B_=Sx(WP['A']),Sx(WP['B']); n=len(WP['P']); P=[Sx(p) for p in WP['P']]
        for q in range(0,40,2): d.line([(lerp(A_[0],B_[0],q/40),lerp(A_[1],B_[1],q/40)),(lerp(A_[0],B_[0],(q+1)/40),lerp(A_[1],B_[1],(q+1)/40))],fill=PAPER+(int(255*g),),width=11); d.line([(lerp(A_[0],B_[0],q/40),lerp(A_[1],B_[1],q/40)),(lerp(A_[0],B_[0],(q+1)/40),lerp(A_[1],B_[1],(q+1)/40))],fill=(40,90,230,int(255*g)),width=6)
        dd=CE('d10',2)-c[2]; uw=ramp(t,c[2]+.52*dd,c[3]-.3)**1.0; m=int(uw*(n-1))
        if m>1:
            d.line(P[:m+1],fill=PAPER+(255,),width=15,joint='curve'); d.line(P[:m+1],fill=(8,14,20,255),width=8,joint='curve')
            gx=ramp(t,c[3]+.4,c[3]+2.2)                             # the extra distance, picked out in gold: the last part of the walk, as long as the walk exceeds the straight way
            if gx>0: i0=int(np.searchsorted(WP['cum'],WP['L0'])); i1=int(lerp(i0,n-1,gx)); d.line(P[i0:i1+1],fill=PAPER+(255,),width=17,joint='curve'); d.line(P[i0:i1+1],fill=(255,196,40,255),width=11,joint='curve')
            for i in WP['faces']:
                if i<=m: x,y=P[i]; d.ellipse([x-17,y-17,x+17,y+17],fill=PAPER+(255,),outline=INK+(255,),width=4); d.ellipse([x-7,y-8,x-2,y-3],fill=INK+(255,)); d.ellipse([x+2,y-8,x+7,y-3],fill=INK+(255,)); d.arc([x-8,y-4,x+8,y+9],20,160,fill=INK+(255,),width=3)
        for p_,lab in ((A_,'from'),(B_,'to')): d.ellipse([p_[0]-9,p_[1]-9,p_[0]+9,p_[1]+9],fill=BLUE+(int(255*g),))
        tab(d,(40,30),'charter’d: the straight way',30,g,rule=BLUE); tab(d,(40,98),'wander: the path actually walked, and each face met',30,ramp(t,c[2]+.52*dd,c[2]+.52*dd+1),rule=INK)
        gb=ramp(t,c[3]+.2,c[3]+1.2); x0=800; wS=230; wW=wS*WP['ratio']
        if gb>0:
            tab(d,(x0,30),'the straight way',24,gb,rule=BLUE); d.rectangle([x0-10,74,x0-10+wS,94],fill=BLUE+(int(255*gb),)); tab(d,(x0,116),f"the walk: about a quarter as long again",24,gb,rule=GOLD); d.rectangle([x0-10,160,x0-10+wS,180],fill=INK+(int(255*gb),)); d.rectangle([x0-10+wS,160,x0-10+wW,180],fill=GOLD+(int(255*gb),)); tab(d,(x0-10+wS+6,196),'the extra distance',24,gb*ramp(t,c[3]+1.6,c[3]+2.4),rule=GOLD)
        tab(d,(40,H-176),'lesson one: the extra distance “is not error”  ·  the lesson on faces: “every face I meet”',22,ramp(t,c[3]+2.2,c[3]+3.2),rule=HAIR); tab(d,(W-40,H-176),'illustration: a path we drew on the author’s print',21,g,anchor='ra',rule=HAIR); return im.convert('RGB')
    u=(t-(c[4]-.8))/(CE('d10',5)+2-(c[4]-.8)); im=band(.75-.45*u,400,212).convert('RGBA'); d=ImageDraw.Draw(im,'RGBA')
    q=win(t,c[4]+.3,c[5]-.3); tab(d,(W/2,36),'“The mind-forg’d manacles I hear”',40,q,anchor='ma',f=RG); tab(d,(W/2,116),'the closed loop is something a mind forges',28,q*ramp(t,c[4]+2.2,c[4]+3.2),anchor='ma',rule=VIR)
    q2=ramp(t,c[5]+.2,c[5]+1.2); tab(d,(W/2,30),'You can map a city from above.',42,q2,anchor='ma',f=RG,rule=BLUE); tab(d,(W/2,112),'You can only know it by walking.',42,q2*ramp(t,c[5]+1.6,c[5]+2.4),anchor='ma',f=RG); return im.convert('RGB')
def sc_city(t):
    c=C('d11'); e=CE('d11',2)+2.5; shots=[(c[1]-.8,'L',(160,640,1120),(380,700,1000)),(c[2]-.6,'R',(520,330,1120),(660,420,960))]
    def shot(i): s0=shots[i][0]; s1=shots[i+1][0] if i+1<len(shots) else e; u=(t-s0)/(s1-s0+1.5); return view(shots[i][1],lerp3(shots[i][2],shots[i][3],ez(u)))
    if t<shots[0][0]+1.2:                                         # Los the builder: Jerusalem, plate 100
        im=canvas().resize((W,H)); pl=plate('jerusalem_100'); hang(im,pl,70,96,400); d=ImageDraw.Draw(im,'RGBA'); q=ramp(t,c[0]+2.4,c[0]+3.4)
        d.text((950,170),'“Here on the banks',font=RG(40),fill=INK+(int(255*q),),anchor='ma'); d.text((950,222),'of the Thames,',font=RG(40),fill=INK+(int(255*q),),anchor='ma'); d.text((950,274),'Los builded Golgonooza”',font=RG(40),fill=INK+(int(255*q),),anchor='ma'); d.text((950,350),'William Blake, Jerusalem, plate 53',font=IT(25),fill=DGOLD+(int(255*q),),anchor='ma')
        d.text((70+int(pl.width*400/pl.height)//2,520),'Los at his labours, not the city: Jerusalem, plate 100, a posthumous impression of about 1832\nLibrary of Congress, Lessing J. Rosenwald Collection',font=IT(20),align='center',fill=SOFT+(255,),anchor='ma')
        if t<shots[0][0]: return im
        return Image.blend(im,shot(0),ez((t-shots[0][0])/1.2))
    k=1 if t>=shots[1][0] else 0; im=shot(k)
    if k==1 and t<shots[1][0]+1.2: im=Image.blend(shot(0),im,ez((t-shots[1][0])/1.2))
    im=im.convert('RGBA'); d=ImageDraw.Draw(im,'RGBA'); q2=win(t,c[1]+.2,c[2]-.3); tab(d,(W/2,44),'“ever building, ever falling”',40,q2,anchor='ma',f=RG,rule=VIR); tab(d,(W/2,120),'William Blake, Milton',23,q2,anchor='ma',rule=HAIR)
    for i,(nm,col) in enumerate((('the dead',SOFT),('the living',INK),('those not yet born',VIR))): tab(d,(250+i*390,60),nm,32,part(t,'d11',2,i,4,.1),anchor='ma',rule=(HAIR,GOLD,VIR)[i],fill=col)
    tab(d,(40,H-170),'details of Visscher’s London from the author’s own prints; the three kinds of builder are our own reading',21,1,rule=HAIR); return im.convert('RGB')
NT=49
def sc_found(t):
    c=C('d12'); e1=CE('d12',1); s1=ramp(t,c[2]-.9,c[2]-.1)
    if s1<1:
        im=seq('hand','y',(t-(c[0]-1.2))/(c[2]-(c[0]-1.2)),NT).convert('RGBA'); d=ImageDraw.Draw(im,'RGBA'); q=ramp(t,c[0]+4.2,c[0]+5.2)*(1-ramp(t,c[1]-.5,c[1]+.3)); tab(d,(W/2,44),'“the baby creates the object but the object',32,q,anchor='ma'); tab(d,(W/2,104),'was there waiting to be created”',32,q,anchor='ma'); tab(d,(W/2,164),'D. W. Winnicott, The Use of an Object, 1969',23,q,anchor='ma',rule=HAIR)
        v=ramp(t,c[1]-.2,c[1]+1); m=ramp(t,c[1]+.6,c[1]+3)
        if v>.02:
            ov=Image.new('RGBA',(W*Q,H*Q),(0,0,0,0)); dd=D(ov); pg(dd,[(820,30),(1250,30),(1250,300),(820,300)],PAPER,v*.95); inkloop(dd,lerp(940,985,m),150,86,86,DGOLD,v,5,1,1.); inkloop(dd,lerp(1130,1085,m),150,86,86,BLUE,v,5,1,2.); tx(dd,lerp(905,940,m),134,'created',27,DGOLD,v); tx(dd,lerp(1165,1132,m),134,'discovered',27,BLUE,v); tx(dd,1035,250,'both at once',30,INK,v*ramp(t,c[1]+2.8,c[1]+3.6)); im=Image.alpha_composite(im,ov.resize((W,H),Image.LANCZOS))
        base=im.convert('RGB')
        if s1<=0: return base
    im=canvas(); d=D(im); f=1-ramp(t,c[3]+1.0,c[3]+2.2); weave(d,ramp(t,c[2]-.5,c[3]+5.5),.85,3.0)
    mx,my=640,330; mw=ramp(t,c[2]+2.6,c[2]+3.8)*f
    for i,(x,y) in enumerate(((330,470),(520,520),(760,520),(950,470))): figure(d,x,y,70,INK,ramp(t,c[2]+.3+i*.2,c[2]+1.1+i*.2)*f,wash=(226,220,206)); arrow(d,(x,y-70),(mx,my+20),BLUE,mw,3.5,1,10,24,head=11)
    gnode(d,mx,my,'our machines',GOLD,mw,20,28,below=False)
    z=ramp(t,c[3]+2.3,c[3]+3.5)
    if z>0: pg(d,[(250,190),(1030,190),(1030,330),(250,330)],PAPER,z*.92); pg(d,[(250,324),(1030,324),(1030,330),(250,330)],GOLD,z); tx(d,W/2,202,'keep building, with',84,INK,z,'ma',RG)
    cr=ramp(t,c[3]+3.0,c[3]+3.8)
    if cr>0: pg(d,[(60,372),(1220,372),(1220,572),(60,572)],PAPER,cr*.92); tx(d,W/2,384,'Sources: Good 1965 · Maturana & Varela 1980 · Dempster 1998 · Haraway 1988, 2016 · Winnicott 1969\nBlake plates: Library of Congress, Lessing J. Rosenwald Collection (Urizen, Jerusalem); The Huntington Library (London) · Visscher’s London, 1616 (Folger print)\nfootage: the museum’s own cell, hive, flock and fungus · the counts, maps and drawings are our own illustrations\nscore rhythms from McLean & Prosser 1987, Tlalka et al. 2002 and 2003, Adamatzky 2022, and the museum’s model · hive, flock and fire sounds are synthesised',20,SOFT,cr)
    out=fin(im); return Image.blend(base,out,s1) if s1<1 else out
def programme(t):
    L=[(0,sc_good),(cue('d2',0)-1.5,sc_cell),(cue('d3',0)-1.2,sc_urizen),(cue('d4',0)-1.2,sc_shapes),(cue('d5',0)-1.2,sc_count),(cue('d6',0)-1.2,sc_knock),(cue('d7',0)-1.2,sc_with),(cue('d8',0)-1.2,sc_matter),(cue('d9',0)-1.2,sc_nowhere),(cue('d10',0)-1.2,sc_londons),(cue('d11',0)-1.2,sc_city),(cue('d12',0)-1.2,sc_found)]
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
