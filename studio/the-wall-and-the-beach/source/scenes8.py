
# ================= particles: in action, and on action =================
import cv2
_SD=np.load(S+'/sand.npz'); SF=_SD['frames']; SSH=_SD['shade']; SJ=json.load(open(S+'/sand.json')); FEET=np.array(SJ['feet']); SLOW=np.array(SJ['slow']); SWX,SWY,SSEA=1600,900,210
SIM0=cue('r1',0)-.5
def simf(t): return int(np.clip((t-SIM0)*24,0,len(SF)-1))
def swave(ts): return SSEA+40*max(0.,np.sin(2*np.pi*ts/7.3))**1.4+7*np.sin(2*np.pi*ts/2.9)
def sproj(pts,cam,m,ow,oh):
    cx,cy,s=cam; sc=ow/(W*Q); X=(pts[:,0]-cx)*s*Q*sc+ow/2; Y=(pts[:,1]-cy)*s*Q*sc+oh/2
    if m>0:
        th=np.radians(14); vx=pts[:,0]-800.; vy=pts[:,1]-1350.; vz=-520.
        vf=np.maximum(-vy*np.cos(th)-vz*np.sin(th),1.); vu=-vy*np.sin(th)+vz*np.cos(th)
        px=ow/2+620*Q*sc*vx/vf; py=200*Q*sc-620*Q*sc*vu/vf; X=X+(px-X)*m; Y=Y+(py-Y)*m
    return X,Y
def _splat(X,Y,w,ow,oh,sig):
    m=np.zeros((oh,ow),np.float32); ix=np.rint(X).astype(np.int32); iy=np.rint(Y).astype(np.int32); ok=(ix>=0)&(ix<ow)&(iy>=0)&(iy<oh)
    np.add.at(m,(iy[ok],ix[ok]),w[ok]); return cv2.GaussianBlur(m,(0,0),max(.6,sig))
def topkid(dr,x,y,hd,r,col,a=1.):
    """A child seen from above: shadow, shoulders, head, in screen pixels."""
    c,s_=np.cos(hd),np.sin(hd); A=A_(a)
    def el(cx,cy,rx,ry,fill):
        pts=[(cx+rx*np.cos(q)*c-ry*np.sin(q)*(-s_)*-1+0, cy+rx*np.cos(q)*s_+ry*np.sin(q)*c) for q in np.linspace(0,2*np.pi,24)]; dr.polygon(pts,fill=fill)
    el(x+r*.35,y+r*.45,r*.62,r*1.0,(60,44,24,int(A*.30))); el(x,y,r*.55,r*.95,col+(A,)); dr.ellipse([x-r*.36,y-r*.36,x+r*.36,y+r*.36],fill=tuple(min(255,int(v*1.12)) for v in col)+(A,))
def sandframe(t,fi,cam,m=0.,memory=0.,ow=W*Q,oh=H*Q,trails=0.,ghost=None,walkers=True,vign=0.,glowk=1.):
    P=SF[fi,:,:2]; sp=SF[fi,:,2]; sc=ow/(W*Q); X,Y=sproj(P,cam,m,ow,oh)
    s_eff=cam[2]*(1-m)+ .62*m; sig=max(.8,s_eff*Q*sc*R0g*.5)
    img=np.empty((oh,ow,3),np.float32); img[:]=np.array([206,180,128],np.float32)
    yy=np.linspace(0,1,oh,dtype=np.float32)[:,None,None]; img*=(.94+.08*yy)
    one=np.ones(len(P),np.float32); norm=2*np.pi*sig*sig
    cnt=_splat(X,Y,one,ow,oh,sig); body=np.clip((cnt*norm-.35)/.4,0,1); shd=np.clip((_splat(X+sig*.7,Y+sig*1.0,one,ow,oh,sig*1.15)*norm*1.3-.3)/.5,0,1)
    shv=_splat(X,Y,SSH,ow,oh,sig)/np.maximum(cnt,1e-6); g1=np.array([244,228,186],np.float32); g2=np.array([222,192,134],np.float32)
    gc=g1[None,None,:]*(1-shv[:,:,None])+g2[None,None,:]*shv[:,:,None]; light=np.clip(_splat(X-sig*.5,Y-sig*.6,one,ow,oh,sig*.55)*2*np.pi*(sig*.55)**2-.5,0,1)
    img*=(1-.30*shd[:,:,None]); img=img*(1-body[:,:,None])+gc*body[:,:,None]; img+=light[:,:,None]*np.array([16,14,10],np.float32)
    if glowk>0:
        gs=sig*2.4; gl=np.clip(_splat(X,Y,np.minimum(sp/3.,1.).astype(np.float32),ow,oh,gs)*2*np.pi*gs*gs,0,1.4); img+=gl[:,:,None]*np.array([90,62,10],np.float32)*glowk
    if memory>0:
        gy_=img.mean(2,keepdims=True); img=img+(gy_*np.array([1.10,1.0,.84],np.float32)-img)*(.75*memory)
    if vign>0:
        Y2,X2=np.mgrid[0:oh,0:ow].astype(np.float32); r2=((X2/ow-.5)**2+(Y2/oh-.5)**2)*2.2; img*=(1-vign*np.clip(r2,0,1)**1.3)[:,:,None]
    im=Image.fromarray(np.clip(img,0,255).astype(np.uint8)); dr=ImageDraw.Draw(im,'RGBA')
    ts=(fi/24.); xs=np.arange(-40,SWX+81,40.)
    wl=np.stack([xs,[swave(ts)+6*np.sin(x*.011+ts*1.3) for x in xs]],1); far=np.stack([xs[::-1],np.full(len(xs),-6000.)],1)
    sx,sy=sproj(np.vstack([wl,far]),cam,m,ow,oh); seacol=tuple(int(v*(1-.25*memory)+v*.0) for v in (72,140,146))
    dr.polygon(list(zip(sx,sy)),fill=seacol+(int(205),)); dr.line(list(zip(sx[:len(xs)],sy[:len(xs)])),fill=(255,253,246,int(230*(1-.4*memory))),width=int(4*Q*sc))
    rr=np.random.default_rng(int(ts*6))
    for _ in range(40):
        u=rr.uniform(0,1); x=rr.uniform(0,SWX); y=swave(ts)-rr.uniform(4,140); px,py=sproj(np.array([[x,y]]),cam,m,ow,oh); dr.ellipse([px[0]-2*Q*sc,py[0]-1*Q*sc,px[0]+2*Q*sc,py[0]+1*Q*sc],fill=(255,255,255,int(110*(1-memory*.6))))
    if m>.02:
        hx,hy=sproj(np.array([[x_,-60000.] for x_ in (-20000.,800.,20000.)]),cam,m,ow,oh); hz=float(hy[1])
        sky=Image.new('RGBA',(ow,max(1,int(hz))),(0,0,0,0)); sd=ImageDraw.Draw(sky)
        for k in range(0,max(1,int(hz)),4): f=k/max(1,hz); sd.rectangle([0,k,ow,k+4],fill=(int(lerp(150,236,f)),int(lerp(176,226,f)),int(lerp(206,206,f)),int(255*min(1,m*1.6))))
        im.paste(sky,(0,0),sky); dr=ImageDraw.Draw(im,'RGBA')
    if trails>0:
        for w,col in ((0,(60,104,204)),(1,(13,122,112)),(2,(200,72,44))):
            n=max(2,int(len(FEET)*min(1.,trails))); tx_,ty_=sproj(FEET[:n,w],cam,m,ow,oh); dr.line(list(zip(tx_,ty_)),fill=GOLD+(230,),width=int(3.2*Q*sc)); dr.line(list(zip(tx_,ty_)),fill=col+(150,),width=int(1.2*Q*sc))
    if walkers:
        for w in range(3):
            p=FEET[fi,w]; q=FEET[max(0,fi-6),w]; hd=np.arctan2(p[1]-q[1],p[0]-q[0])+np.pi/2; px,py=sproj(p[None,:],cam,m,ow,oh)
            topkid(dr,float(px[0]),float(py[0]),hd,RFg*cam[2]*Q*sc,KC[[0,2,1][w]])
    if ghost is not None:
        gx,gy,ga=ghost; px,py=sproj(np.array([[gx,gy]]),cam,m,ow,oh); r=RFg*cam[2]*Q*sc*1.05
        for q in np.linspace(0,2*np.pi,18,endpoint=False): dr.arc([px[0]-r,py[0]-r,px[0]+r,py[0]+r],np.degrees(q),np.degrees(q)+11,fill=(255,253,246,A_(ga)),width=int(2.4*Q*sc))
    return im
R0g=6.2; RFg=30.
def follow(fi):
    lo=max(0,fi-30); p=FEET[lo:fi+1,0].mean(0); s=2.35; hw=W/2/s; hh=H/2/s
    return (float(np.clip(p[0],hw,SWX-hw)),float(np.clip(p[1],300,SWY-hh)),s)
def sc_rin(t):
    c=[cue('r1',i) for i in range(2)]; fi=simf(t); im=sandframe(t,fi,follow(fi),vign=.55); d=D(im)
    a=ramp(t,c[0]-.6,c[0]+.4); out=1-ramp(t,cue('w3',0)-1.1,cue('w3',0)-.4)
    tab(d,44,54,'reflection-in-action',32,ramp(t,c[0]+.6,c[0]+1.4),INK,RG); tab(d,44,116,'thinking while doing, from inside the thing you are changing',22,ramp(t,c[0]+5.2,c[0]+6.),SOFT)
    sl=float(SLOW[fi,0]); k=ramp(t,c[1]-.2,c[1]+.6)
    if k>.02:
        x0,y0=W-300,52; d.rectangle([(x0-14)*Q,(y0-14)*Q,(x0+256)*Q,(y0+66)*Q],fill=PAPER+(int(232*k),)); tx(d,x0,y0,'your pace',20,SOFT,k,'la'); rect(d,x0,y0+26,x0+240,y0+40,HAIR,k,2); rect(d,x0,y0+26,x0+240*(sl-.45)/.25,y0+40,VIR,k,2)
        tx(d,x0+240,y0+46,'slower where the sand is deep',16,SOFT,k*ramp(t,c[1]+1.2,c[1]+2.),'ra')
    tab(d,44,166,'the sand pushes back',24,ramp(t,c[1]+1.6,c[1]+2.4),VIR); tab(d,44,214,'nobody here can see the whole beach',22,ramp(t,c[1]+3.8,c[1]+4.6),SOFT); tab(d,44,256,'everybody here can change it',22,ramp(t,CE('r1',1)-2.2,CE('r1',1)-1.4),SOFT)
    tab(d,W-44,560,'Donald Schön, The Reflective Practitioner, 1983',19,ramp(t,c[0]+1.,c[0]+1.8),SOFT,anchor='rd'); note(d,'the sand: our own particle simulation',ramp(t,c[0]+2.,c[0]+2.8))
    if a<.99: d.rectangle([0,0,W*Q,H*Q],fill=PAPER+(A_(1-a),))
    if out<.99: d.rectangle([0,0,W*Q,H*Q],fill=PAPER+(A_(1-out),))
    return fin(im)
FIT=(800.,450.,.8)
def sc_ron(t):
    c=[cue('r2',i) for i in range(5)]; fF=len(SF)-1; a=ramp(t,c[0]-.6,c[0]+.4); out=1-ramp(t,cue('h1',0)-1.2,cue('h1',0)-.5)
    if c[2]-.4<=t<c[3]-.4:
        k=win(t,c[2]-.4,c[3]-.4,.5); L=sandframe(t,120+int((t-c[2])*24)%(len(SF)-121),follow(120+int((t-c[2])*24)%(len(SF)-121)),ow=W*Q//2,oh=H*Q,vign=.4)
        Rm=sandframe(t,fF,(800.,450.,.62),memory=1.,ow=W*Q//2,oh=H*Q,trails=1.,walkers=False,glowk=0.)
        im=Image.new('RGB',(W*Q,H*Q)); im.paste(L,(0,0)); im.paste(Rm,(W*Q//2,0)); d=D(im); ln(d,[(W/2,0),(W/2,H)],GOLD,1.,3)
        tab(d,30,54,'in the moment',30,k,VIR,RG); tab(d,30,108,'you can affect the world around you',22,ramp(t,c[2]+2.,c[2]+2.8),INK)
        tab(d,W/2+30,54,'afterwards',30,k,WARM,RG); tab(d,W/2+30,108,'you can only reflect back on it',22,ramp(t,CE('r2',2)-3.,CE('r2',2)-2.2),INK)
        return fin(im)
    m=ez(ramp(t,c[3]-.2,c[3]+3.2)); rise=ez(ramp(t,c[0]-.4,c[0]+3.)); cam=(800.,lerp(520.,450.,rise),lerp(1.15,.8,rise))
    gh=None; gk=ramp(t,c[1]+5.,c[1]+5.6)*(1-ramp(t,c[2]-1.,c[2]-.5))
    if gk>0: u=ramp(t,c[1]+5.,c[2]-.6); gh=(lerp(380,1240,u),620+70*np.sin(u*6),gk)
    im=sandframe(t,fF,cam,m=m,memory=1.,trails=ramp(t,c[1]+.4,c[1]+4.6),ghost=gh,walkers=False,glowk=0.,vign=.25); d=D(im)
    tab(d,44,54,'reflection-on-action',32,ramp(t,c[0]+.8,c[0]+1.6)*(1-ramp(t,c[3]-.6,c[3]-.1)),INK,RG); tab(d,44,116,'thinking it over afterwards, from outside',22,ramp(t,c[0]+3.,c[0]+3.8)*(1-ramp(t,c[1]-.4,c[1])),SOFT)
    tab(d,44,116,'every footprint, every turn',22,ramp(t,c[1]+2.,c[1]+2.8)*(1-ramp(t,c[2]-.8,c[2]-.4)),SOFT); tab(d,44,166,'reach down and push: nothing moves',24,gk,WARM)
    if m>.02:
        pg(d,[(0,H),(0,606),(110,574),(236,560),(330,584),(440,640),(560,H)],(38,42,52),m); kid(d,236,562,96,(30,34,44),m)
        tab(d,44,54,'from the mountain',30,ramp(t,c[3]+2.2,c[3]+3.),INK,RG); tab(d,44,108,'you can see the whole landscape',22,ramp(t,c[3]+3.,c[3]+3.8),SOFT); tab(d,44,150,'you cannot act inside it',22,ramp(t,CE('r2',3)-1.8,CE('r2',3)-1.),WARM)
    k=ramp(t,c[4]-.2,c[4]+.6)
    if k>.02:
        y=640; d.rectangle([600*Q,(y-50)*Q,1250*Q,(y+30)*Q],fill=PAPER+(int(238*k),)); arrow(d,(620,y),(1230,y),INK,k,3,ramp(t,c[4],c[4]+1.6)); ln(d,[(700,y),(900,y)],GOLD,k,7); tx(d,800,y-36,'the day',20,DGOLD,k,'ma'); dot(d,1130,y,8,WARM,k*ramp(t,c[4]+1.,c[4]+1.6)); tx(d,1130,y-36,'now',20,WARM,k*ramp(t,c[4]+1.,c[4]+1.6),'ma')
        tab(d,620,540,'memory is the same · so is time',24,k*ramp(t,c[4]+1.4,c[4]+2.2),INK)
    note(d,'the sand: our own particle simulation',ramp(t,c[0]+1.,c[0]+1.8)*(1-m))
    if a<.99: d.rectangle([0,0,W*Q,H*Q],fill=PAPER+(A_(1-a),))
    if out<.99: d.rectangle([0,0,W*Q,H*Q],fill=PAPER+(A_(1-out),))
    return fin(im)
# ================= Plato, and forgetting =================
def sil(d,x,y,s,col,a,scale_y=1.):
    body=[(x-s*.26,y),(x-s*.30,y-s*.52*scale_y),(x-s*.16,y-s*.70*scale_y),(x+s*.16,y-s*.70*scale_y),(x+s*.30,y-s*.52*scale_y),(x+s*.26,y)]; pg(d,body,col,a); dot(d,x,y-s*.88*scale_y,s*.19,col,a)
def sc_plato(t):
    c=[cue('pl',i) for i in range(3)]; a=ramp(t,c[0]-.5,c[0]+.4); out=1-ramp(t,cue('k2',0)-1.4,cue('k2',0)-.6)
    if t<c[1]-.3:
        im=Image.new('RGB',(W*Q,H*Q),(22,16,12)); d=D(im); fl=.85+.15*np.sin(t*17)*np.sin(t*5.3); climb=ez(ramp(t,c[0]+7.,CE('pl',0)-.2)); sun=ramp(t,c[0]+8.,CE('pl',0)+.2)
        pg(d,[(760,40),(1270,60),(1270,470),(760,470)],(70,44,26),a); 
        for rad,al in ((520,.10),(360,.14),(220,.22),(120,.4)): dot(d,300,470,rad*fl,(255,150,60),al*a*.5)
        for k in range(3): dot(d,300+8*np.sin(t*9+k),456-k*14,26-k*7,(255,190-k*40,80),a*fl)
        ln(d,[(160,486),(940,486)],(96,72,52),a,14)
        for i in range(4):
            px=180+((t*38+i*190)%760); sil(d,px,470,72,KC[i],a); sx=780+(px-180)*.62; sil(d,sx+6*np.sin(t*13),452,170,(14,10,8),a*.85*fl*(1 if sx<1240 else 0))
        pg(d,[(0,0),(330,0),(250,150),(130,190),(0,170)],(250,236,190),a*(.5+.5*sun)); 
        for rad,al in ((240,.10),(150,.18),(80,.4)): dot(d,150,70,rad,(255,240,200),al*a*(.4+.6*sun))
        heads(d,640,6,34,a,child=1,turn=-ramp(t,c[0]+4.,c[0]+5.))
        if climb>0: x=lerp(300,150,climb); y=lerp(600,150,climb); kid(d,x,y,lerp(90,40,climb),(60,104,204),a)
        if sun>0: d.rectangle([0,0,W*Q,H*Q],fill=(255,244,214,A_(sun*.55)))
        tab(d,44,54,'the cave',30,a*ramp(t,c[0]+1.,c[0]+1.8)*(1-sun),INK,RG); tab(d,W-44,560,'Plato, Republic, book VII',19,a*ramp(t,c[0]+1.,c[0]+1.8),SOFT,anchor='rd')
        if a<.99: d.rectangle([0,0,W*Q,H*Q],fill=(0,0,0,A_(1-a)))
        return fin(im)
    if t<c[2]-.3:
        k=ramp(t,c[1]-.3,c[1]+.4)*(1-ramp(t,c[2]-.9,c[2]-.3)); im=Image.new('RGB',(W*Q,H*Q),(24,30,48)); d=D(im)
        for k2 in range(70): r=np.random.default_rng(k2); dot(d,r.uniform(0,W),r.uniform(0,250),r.uniform(.5,1.4),PALE,k*.5)
        pg(d,[(0,330),(W,310),(W,450),(0,470)],(44,70,104),k)
        for j in range(160): r=np.random.default_rng(1000+j); x=(r.uniform(0,W)+t*r.uniform(30,80))%W; y=r.uniform(330,450); dot(d,x,y,r.uniform(1,2.4),(200,220,255),k*(.3+.4*np.sin(t*3+j)**2))
        pg(d,[(0,470),(W,450),(W,H),(0,H)],(36,40,52),k)
        for i in range(6):
            x=180+i*184; dr_=ramp(t,c[1]+.8+i*.35,c[1]+3.2+i*.35); kid(d,x,520,100,KC[i],k,lean=-.45*np.sin(np.pi*dr_))
            for q in range(3): u=ramp(t,c[1]+1.+i*.35+q*.2,c[1]+3.6+i*.35+q*.2); spark(d,x-16+q*16,lerp(400,440+q*4,ez(u)),5.,k*(1-u))
        tab(d,44,54,'a river of forgetting',30,k*ramp(t,c[1]+.6,c[1]+1.4),INK,RG); tab(d,W-44,560,'Plato, Republic, book X',19,k,SOFT,anchor='rd')
        return fin(im)
    im=canvas(); d=D(im); k=ramp(t,c[2]-.3,c[2]+.4)*out; xs=[150+i*163 for i in range(7)]; ys=[440-30*np.sin(i*.9) for i in range(7)]
    ln(d,list(zip(xs,ys)),HAIR,k,4); u=ramp(t,c[2]+2.,CE('pl',2)+.4)*6; i0=min(6,int(u)); f=u-i0
    for i,(x,y) in enumerate(zip(xs,ys)): spark(d,x,y,7,k*(1. if i<=u else .25))
    kx=lerp(xs[i0],xs[min(6,i0+1)],ez(f)) if i0<6 else xs[6]; ky=lerp(ys[i0],ys[min(6,i0+1)],ez(f)) if i0<6 else ys[6]; kid(d,kx,ky-8,96,(60,104,204),k)
    tab(d,44,54,'the curriculum of being human',30,k*ramp(t,c[2]+1.4,c[2]+2.2),INK,RG); tab(d,44,108,'we forget, so that we can live it',22,k*ramp(t,CE('pl',2)-3.,CE('pl',2)-2.2),SOFT); tab(d,W-44,560,'after Ram Dass',19,k,SOFT,anchor='rd')
    if out<.99: d.rectangle([0,0,W*Q,H*Q],fill=(7,8,13,A_(1-out)))
    return fin(im)
# ================= the loud world =================
SANSB=lambda s: ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',int(s)); SANS=lambda s: ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',int(s))
TITLES=['THE AI THAT WILL REPLACE YOU','SUPERINTELLIGENCE BY 2030?','AI LORE, EXPLAINED','WE ARE NOT READY','THE LAST INVENTION','IT ALREADY KNOWS','THE TRUTH ABOUT AGI','WATCH BEFORE IT IS TOO LATE','THE MACHINE GOD','I ASKED AN AI ABOUT DEATH','THE END OF WORK','NOBODY IS TALKING ABOUT THIS']
CROWD=[(120+(i%12)*94+(47 if (i//12)%2 else 0),250+(i//12)*120) for i in range(36)]
_THUMB=None
def tile(d,im,x,y,w,i,t,a,ours=False):
    global _THUMB
    h=w*9/16; r=np.random.default_rng(i); base=tuple(int(v) for v in r.uniform(40,170,3))
    if ours:
        if _THUMB is None: _THUMB=Image.open(S+'/cut3.jpg').convert('RGB')
        im.paste(_THUMB.resize((int(w*Q),int(h*Q))),(int(x*Q),int(y*Q))); d=D(im); d.rectangle([(x-4)*Q,(y-4)*Q,(x+w+4)*Q,(y+h+4)*Q],outline=GOLD+(A_(a),),width=int(4*Q))
    else:
        d.rectangle([x*Q,y*Q,(x+w)*Q,(y+h)*Q],fill=base+(A_(a),)); d.rectangle([x*Q,(y+h*.55)*Q,(x+w)*Q,(y+h)*Q],fill=(10,10,14,A_(a*.55)))
        ttl=TITLES[i%len(TITLES)]; d.multiline_text(((x+8)*Q,(y+h*.58)*Q),'\n'.join([ttl[:16],ttl[16:]]) if len(ttl)>16 else ttl,font=SANSB(w*.085*Q),fill=(255,255,255,A_(a)),spacing=2*Q)
        pg(d,[(x+w/2-12,y+h*.25-14),(x+w/2-12,y+h*.25+14),(x+w/2+14,y+h*.25)],(255,255,255),a*.85); d.rectangle([x*Q,(y+h-4)*Q,(x+w*r.uniform(.1,.9))*Q,(y+h)*Q],fill=(220,30,40,A_(a)))
    v=(r.uniform(.2,3.)*(1+(t%9)*.6)) if not ours else 0; lab=('1 view' if ours else ('%.1fM views'%v))
    d.text((x*Q,(y+h+5)*Q),lab,font=SANS(w*.075*Q),fill=(200,200,206,A_(a)))
    if not ours and np.sin(t*3.1+i*1.7)>.85: dot(d,x+w-8,y+8,7,(230,30,40),a)
    return d
def sc_loud(t):
    c=[cue('l1',i) for i in range(5)]; a=ramp(t,c[0]-.5,c[0]+.5)
    if t<c[3]-.3:
        im=canvas(); d=D(im); grey=ramp(t,c[2]-.3,c[2]+.8); dim=1-.75*grey
        lit=[ramp(t,c[0]+1.2+i*.12,c[0]+1.8+i*.12) for i in range(36)]
        for i,(x,y) in enumerate(CROWD):
            for j in (i+1,i+12):
                if j<36 and lit[i]>.5 and lit[j]>.5 and abs(CROWD[j][0]-x)<160: ln(d,[(x,y-60),(CROWD[j][0],CROWD[j][1]-60)],GOLD,a*.35*dim,1.6)
        lp=ramp(t,c[1]+.2,c[1]+1.2)*(1-grey)
        for i,(x,y) in enumerate(CROWD):
            ox=lp*14*np.cos(t*2.2+i); oy=lp*8*np.sin(t*2.2+i); col=tuple(int(lerp(v,150,grey)) for v in KC[i%6]); kid(d,x+ox,y+oy,64,col,a)
            spark(d,x+ox,y+oy-62,4.5,a*lit[i]*dim)
            if lp>.05 and i%3==0: d.arc([(x-30)*Q,(y-40)*Q,(x+30)*Q,(y+6)*Q],20,320,fill=INK+(A_(a*lp*.5),),width=int(1.6*Q))
        gk=ramp(t,c[1]+3.,c[1]+5.)*(1-grey); sp_=lerp(140,44,ez(ramp(t,c[1]+3.,CE('l1',1)-2.)))
        if gk>.02:
            for x in np.arange(40,W,sp_): ln(d,[(x,140),(x,H-60)],(120,120,126),a*gk*.45,1.4)
            for y in np.arange(140,H-60,sp_): ln(d,[(40,y),(W-40,y)],(120,120,126),a*gk*.45,1.4)
        mk=ez(ramp(t,CE('l1',1)-3.4,CE('l1',1)-2.2))*(1-grey)
        if mk>.02:
            x0=lerp(W+20,520,mk); d.rectangle([x0*Q,150*Q,(x0+720)*Q,560*Q],fill=(214,60,52,A_(a*.92))); d.rectangle([(x0+40)*Q,190*Q,(x0+330)*Q,360*Q],fill=(40,70,160,A_(a))); d.rectangle([(x0+360)*Q,300*Q,(x0+680)*Q,520*Q],fill=(240,200,40,A_(a)))
            d.text(((x0+60)*Q,390*Q),'THE MAP',font=SANSB(92*Q),fill=(255,255,255,A_(a)))
        tab(d,44,54,'love matters · kindness matters',28,a*ramp(t,c[0]+4.,c[0]+4.8)*(1-ramp(t,c[1]-.5,c[1])),INK); tab(d,44,106,'nobody is doing it alone',22,a*ramp(t,CE('l1',0)-1.8,CE('l1',0)-1.),SOFT)
        tab(d,44,54,'stuck in our little loops',26,a*ramp(t,c[1]+.4,c[1]+1.2)*(1-grey),INK); tab(d,44,104,'rules and words can hold us too tightly',22,a*ramp(t,c[1]+3.2,c[1]+4.)*(1-grey),SOFT); tab(d,44,148,'the loudest maps crowd out the land',22,mk*a,WARM)
        if grey>.02: d.rectangle([0,0,W*Q,H*Q],fill=(120,120,124,A_(grey*.35))); tab(d,W/2,330,'enough of war · too much suffering',30,grey*ramp(t,c[2]+.6,c[2]+1.4),INK,anchor='ma')
        if a<.99: d.rectangle([0,0,W*Q,H*Q],fill=PAPER+(A_(1-a),))
        return fin(im)
    im=Image.new('RGB',(W*Q,H*Q),(14,14,18)); d=D(im); den=ramp(t,c[3],CE('l1',4)); w=lerp(250,150,den); gap=w*.12; cols=int(W//(w+gap))+1; scroll=(t-c[3])*lerp(30,140,den)
    hh=w*9/16+28+gap; rows=int(H//hh)+3; i=0
    for r_ in range(rows):
        for q in range(cols):
            x=gap/2+q*(w+gap); y=r_*hh-(scroll%hh); idx=int(r_+scroll//hh)*cols+q
            if np.random.default_rng(idx).random()<.55+.45*den: d=tile(d,im,x,y,w,idx,t+idx,ramp(t,c[3]+.1*(idx%7),c[3]+.6+.1*(idx%7)))
    ok=ramp(t,c[4]+.6,c[4]+1.4)
    if ok>.02:
        d.rectangle([0,0,W*Q,H*Q],fill=(0,0,0,A_(ok*.55))); d=tile(d,im,W/2-190,H/2-130,380,0,t,ok,ours=True); tab(d,W/2-190,H/2+120,'The Wall and the Beach · this film',22,ok,INK); tab(d,W/2-190,H/2+168,'yes, this film too',22,ramp(t,CE('l1',4)-1.6,CE('l1',4)-.8),WARM)
    end=ramp(t,CE('l1',4)+.4,CE('l1',4)+1.)
    if end>.01: d.rectangle([0,0,W*Q,H*Q],fill=NIGHT+(A_(end),))
    return fin(im)
