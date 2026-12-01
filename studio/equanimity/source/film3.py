# Third cut. Usage: film3.py <segment> [stride]
from base import *
import base
I_='/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/'
Q=2                                                            # supersampling for the drawn plates
CE=lambda sec,i: CUES[BASE[sec]+i][1]
def win(t,a,b,f=.6): return ramp(t,a,a+f)*(1-ramp(t,b-f,b))
C=lambda sec: [cue(sec,i) for i in range(len(N[[c['id'] for c in N].index(sec)]['text']))]
def paper(col=PAPER):
    yy,xx=np.mgrid[0:H*Q,0:W*Q].astype(np.float32); v=1-.10*(((xx/(W*Q)-.5)**2+(yy/(H*Q)-.5)**2)*1.6)
    return Image.fromarray(np.clip(np.array(col,np.float32)[None,None,:]*v[:,:,None],0,255).astype(np.uint8)).convert('RGBA')
_P={}
def canvas(col=PAPER):
    if col not in _P: _P[col]=paper(col)
    return _P[col].convert('RGB')
def fin(im): return im.resize((W,H),Image.LANCZOS).convert('RGB')
def ln(d,pts,col,a=1.,w=4):
    if a>.02 and len(pts)>1: d.line([(x*Q,y*Q) for x,y in pts],fill=col+(int(255*min(1,a)),),width=int(w*Q),joint='curve')
def pg(d,pts,col,a=1.):
    if a>.01 and len(pts)>2: d.polygon([(x*Q,y*Q) for x,y in pts],fill=col+(int(255*min(1,a)),))
def dot(d,x,y,r,col,a=1.):
    if a>.02: d.ellipse([(x-r)*Q,(y-r)*Q,(x+r)*Q,(y+r)*Q],fill=col+(int(255*min(1,a)),))
def tx(d,x,y,s,size,col=INK,a=1.,anchor='ma',f=IT):
    if a>.02: d.text((x*Q,y*Q),s,font=f(int(size*Q)),fill=col+(int(255*min(1,a)),),anchor=anchor)
def bellpts(cx,base_,sig,h,x0=60,x1=1220,n=400):
    xs=np.linspace(x0,x1,n); return list(zip(xs,base_-h*np.exp(-((xs-cx)/sig)**2/2)))
def bellc(d,cx,base_,sig,h,col,a=1.,fill=.22,w=5,x0=60,x1=1220,line=PAPER):
    p=bellpts(cx,base_,sig,h,x0,x1); pg(d,p+[(x1,base_),(x0,base_)],col,a*fill); ln(d,p,col,a,w)
DGOLD=(176,128,20); GK=lambda s_: ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf',s_)
# ---------------- the point, the comb, the staircase ----------------
SPX=[240+j*114 for j in range(8)]
def st_A(t):
    c2=C('a2'); c3=C('a3'); im=canvas(); d=ImageDraw.Draw(im,'RGBA')
    split=ramp(t,c3[1]-1.2,c3[1]+.4); by=lerp(470,270,split); hh=lerp(330,150,split); a0=ramp(t,c2[0]-1.2,c2[0]+.2)
    ln(d,[(120,by),(1160,by)],INK,.55*a0,2)
    sq=ramp(t,c2[0]+.4,c2[1]+2.6); sig=lerp(150,1.0,sq**.7); mv=ramp(t,c3[0]-.8,c3[0]+.5); x0=lerp(640,SPX[0],mv); h0=hh*lerp(.28,1,sq)
    if sig>2.2: bellc(d,x0,by,sig,h0,GOLD,a0,fill=.35)
    else: ln(d,[(x0,by),(x0,by-h0)],DGOLD,1,5); dot(d,x0,by-h0,7,DGOLD)
    aD=ramp(t,c2[2]+.6,c2[2]+1.6)*(1-ramp(t,c3[0]-1.2,c3[0]-.4)); tx(d,x0+38,by-h0+6,'δ',76,INK,aD,'la',GK); tx(d,x0,by+18,'now',34,INK,ramp(t,c2[2]+3.6,c2[2]+4.4)*(1-split))
    tx(d,640,60,'the Dirac delta',40,INK,aD,'ma',RG)
    for j in range(1,8):
        g=ramp(t,c3[0]+.7+j*.5,c3[0]+1.0+j*.5)
        if g>0: ln(d,[(SPX[j],by),(SPX[j],by-hh*g)],DGOLD,1,5); dot(d,SPX[j],by-hh*g,7,DGOLD,g)
        if j<3: tx(d,SPX[j],by+18,'now',34,INK,g*(1-split))
    tx(d,150,by-hh-52,'the comb: each now, as it happens',30,INK,split*(1-ramp(t,c3[4]-.4,c3[4]+.4)),'la')
    # the staircase: a running sum
    sy=500; sw=(t-(c3[1]+.5))/5.4; sx=lerp(170,1130,min(1,max(0,sw)))
    if split>0:
        ln(d,[(120,sy),(1160,sy)],INK,.55*split,2); pts=[(170,sy)]; k=0
        for j in range(8):
            if sx>=SPX[j]: k+=1; pts+=[(SPX[j],sy-22*(k-1)),(SPX[j],sy-22*k)]
        pts.append((sx,sy-22*k)); fa=ramp(t,c3[2]-.2,c3[2]+1.4)
        if sw>0:
            pg(d,pts+[(sx,sy)],VIR,.10+.22*fa); ln(d,pts,VIR,1,5)
            if 0<sw<1: ln(d,[(sx,by),(sx,sy-22*k)],INK,.22,1.5); dot(d,sx,sy-22*k,7,VIR)
        tx(d,150,by+26,'the running sum: everything so far',30,VIR,ramp(t,c3[1]+2.2,c3[1]+3.2),'la')
    g=ramp(t,c3[3]-1.0,c3[3]+.2)
    if g>0:                                                        # between one now and the next: the path actually walked
        pg(d,[(0,by+12),(W,by+12),(W,H),(0,H)],PAPER,g); xa,xb,yb=300,980,520
        for x in (xa,xb): ln(d,[(x,yb),(x,yb-170)],DGOLD,g,5); dot(d,x,yb-170,7,DGOLD,g); tx(d,x,yb+14,'now',30,INK,g)
        ln(d,[(xa,yb),(xb,yb)],INK,.5*g,2); u1=ramp(t,c3[3]+.6,CE('a3',3)+.5); uu=np.linspace(0,u1,240); sx=uu+.085*np.sin(6*np.pi*uu); pts=list(zip(xa+(xb-xa)*sx,yb-78-34*np.sin(4*np.pi*uu)*np.sin(np.pi*uu)))
        ln(d,[(xa,yb-78),(xb,yb-78)],INK,.35*g,1.5); tx(d,xb+18,yb-90,'the straight way',24,INK,.7*g,'la')
        if u1>0: ln(d,pts,VIR,g,5); dot(d,pts[-1][0],pts[-1][1],8,VIR,g)
        tx(d,640,yb-190,'the way he actually went: his past in the making',30,VIR,g*ramp(t,c3[3]+2.5,c3[3]+3.5))
        q=ramp(t,c3[4]+.4,c3[4]+1.4); tx(d,640,by-hh-104,'“an explicit representation of past and future states”',30,INK,q); tx(d,640,by-hh-66,'Friston, FitzGerald, Rigoli, Schwartenbeck & Pezzulo, Neural Computation, 2017',22,INK,q*.8)
    return im
# ---------------- chance, and the bell that nobody drew ----------------
_r=np.random.default_rng(1757); NG=440; NS=12; STEPS=_r.choice([-1,1],(NG,NS)); POSN=np.concatenate([np.zeros((NG,1)),np.cumsum(STEPS,1)],1); FINAL=POSN[:,-1].astype(int)
ORD=np.zeros(NG,int); _cnt={}
for k in range(NG): ORD[k]=_cnt.get(FINAL[k],0); _cnt[FINAL[k]]=ORD[k]+1
GX=lambda p: 640+p*21.5
def st_B(t):
    c=C('a4'); im=canvas(); d=ImageDraw.Draw(im,'RGBA'); by=585; top=96; rs=14.5; fd=ramp(t,c[2]-1.0,c[2]+.3); span=c[2]-1.2-(c[0]-.6); a0=1-fd
    ln(d,[(120,by),(1160,by)],INK,.55,2)
    if a0>0:
        for i in range(NS):
            for p in range(-i,i+1,2): dot(d,GX(p),top+i*rs+rs,2.2,INK,.25*a0)
        land=0
        for k in range(NG):
            tk=(c[0]-.6)+span*.86*(k/NG)**.62; u=(t-tk)/1.5
            if u<=0: continue
            col=DGOLD
            slot=ORD[k]; sxp=GX(FINAL[k])+((slot%4)-1.5)*9.6; syp=by-6-(slot//4)*9.6
            if u<.62:
                e=u/.62*NS; i=int(e); f=ez(e-i); x=GX(lerp(POSN[k,i],POSN[k,min(NS,i+1)],f)); y=top+e*rs
            elif u<1: f=(u-.62)/.38; x=lerp(GX(FINAL[k]),sxp,f); y=lerp(top+NS*rs,syp,f*f)
            else: x,y=sxp,syp; land+=1
            dot(d,x,y,4.3,col,.9*a0)
        frac=land/NG
    else: frac=1.
    # the smooth bell
    aC=ramp(t,c[1]-.2,c[1]+1.6); sig0=np.sqrt(NS)*21.5; h0=NG*.2256/4*9.6
    sq=ramp(t,c[2]+.2,c[2]+2.6); sp=ramp(t,c[2]+4.4,c[2]+7.0); bk=ramp(t,c[3]-1.6,c[3]+.2)
    sig=sig0*lerp(1,.03,sq); sig=lerp(sig,sig0*9,sp); sig=lerp(sig,sig0,bk); h=min(400,h0*sig0/sig)*(frac if a0>0 else 1)
    mid=lerp(by,by-60,fd)
    bellc(d,640,by,sig,h,GOLD,aC,fill=.10+.25*fd)
    ln(d,bellpts(640,by,sig,h),DGOLD,aC,4)
    tx(d,640,48,'add up many small chances',34,INK,a0*ramp(t,c[0]+1,c[0]+2),'ma')
    tx(d,640,48,'squeezed: the single point',34,INK,ramp(t,c[2]+1.6,c[2]+2.6)*(1-ramp(t,c[2]+4.0,c[2]+4.8)),'ma')
    tx(d,640,48,'spread: the same everywhere',34,INK,ramp(t,c[2]+5.6,c[2]+6.6)*(1-bk),'ma')
    tx(d,640,48,'the bell: what lies between',34,INK,ramp(t,c[3],c[3]+.8),'ma')
    g=ramp(t,c[3]-.4,c[3]+1.0)
    if g>0:
        ln(d,[(250,by),(250,by-330)],DGOLD,.5*g,4); ln(d,[(880,by-8),(1140,by-8)],DGOLD,.5*g,4); tx(d,250,by-378,'the point',28,INK,g); tx(d,1010,by-58,'everywhere at once',28,INK,g)
    return im
# ---------------- two bells, and the one that rises between ----------------
def st_C(t):
    c=C('a5'); im=canvas(); d=ImageDraw.Draw(im,'RGBA'); by=505; xp,xl=410,870; s0=118
    ln(d,[(100,by),(1180,by)],INK,.55,2); aP=ramp(t,c[1]-.4,c[1]+1.2); aL=ramp(t,c[2]-.4,c[2]+1.2); aG=ramp(t,c[3]+.9,c[3]+2.6)
    dd=CE('a5',4)-c[4]; u1=ramp(t,c[4]+.22*dd,c[4]+.40*dd)*(1-ramp(t,c[4]+.58*dd,c[4]+.72*dd)); u2=ramp(t,c[4]+.66*dd,c[4]+.84*dd)*(1-ramp(t,c[4]+dd+.8,c[4]+dd+2.2))
    sp=s0*lerp(lerp(1,.42,u1),2.0,u2) if u2>0 else s0*lerp(1,.42,u1); sl=s0*lerp(lerp(1,2.0,u1),.42,u2) if u2>0 else s0*lerp(1,2.0,u1)
    K=sp*sp/(sp*sp+sl*sl); mu=xp+K*(xl-xp); sg=np.sqrt(sp*sp*sl*sl/(sp*sp+sl*sl)); hk=132*s0
    bellc(d,xp,by,sp,hk/sp*aP,WARM,aP,fill=.20); bellc(d,xl,by,sl,hk/sl*aL,BLUE,aL,fill=.20)
    if aG>0: bellc(d,mu,by,sg,hk/sg*aG,GOLD,aG,fill=.45); ln(d,bellpts(mu,by,sg,hk/sg*aG),DGOLD,aG,5); ln(d,[(mu,by),(mu,by+14)],DGOLD,aG,4)
    tx(d,xp,by+20,'what he carries',32,(170,60,28),aP); tx(d,xl,by+20,'what he meets',32,(36,72,160),aL)
    tx(d,mu,by-hk/sg*aG-48,'his best guess',32,INK,ramp(t,c[3]+4.2,c[3]+5.2))
    a4=ramp(t,c[4]-.2,c[4]+.8); tx(d,640,40,f'weight given to what he meets:  {K:.2f}',34,INK,a4,'ma')
    tx(d,640,84,'sure of his past' if u1>.5 and u2<.3 else ('sure of his senses' if u2>.5 else ''),30,VIR,max(u1*(1-u2),u2),'ma')
    return im
def blend_seq(t,stages,X=1.2):                   # stages: (start, fn); dissolve from each to the next
    cur=stages[0]
    for i,sg in enumerate(stages):
        if t>=sg[0]-X/2: cur=sg; nxt=i
    im=cur[1](t)
    if nxt>0 and t<cur[0]+X/2: im=Image.blend(stages[nxt-1][1](t),im,ez((t-(cur[0]-X/2))/X))
    return im
def seg_m1(t): return fin(blend_seq(t,[(0,st_A),(cue('a4',0)-1.6,st_B),(cue('a5',0)-1.6,st_C)]))
# ---------------- back to Albion: the bell between his hands turns over ----------------
def seg_a5b(t):
    v=View(R1); im=v.base(); LH=v.pt(118,372); RH=v.pt(990,378); c=cue('a5',5); flip=lerp(1,-1,ramp(t,c+.9,c+3.9)); ov=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(ov); d.line([LH,RH],fill=PAPER+(120,),width=2)
    top=bell(d,LH,RH,150,150 if flip>0 else 72+78*abs(flip)*0+0,flip) if False else bell(d,LH,RH,150,lerp(72,150,(flip+1)/2),flip); im=Image.alpha_composite(im.convert('RGBA'),ov); a=ramp(t,c+3.4,c+4.8); cx=(LH[0]+RH[0])/2
    im=glows(im,[(LH,40,WARM,.7),(RH,40,BLUE,.7),((cx,top[1]-13 if flip<0 else top[1]),22,GOLD,.95*a)]); d=ImageDraw.Draw(im,'RGBA')
    label(d,(LH[0]-4,LH[1]-62),'what he carries',IT(30),1); label(d,(RH[0]+4,RH[1]-62),'what he meets',IT(30),1,anchor='ra'); return im.convert('RGB')
# ---------------- three older ways of saying it ----------------
def _pot():
    cx,y0,y1,R=640,120,520,205; yy,xx=np.mgrid[0:H,0:W].astype(np.float32); v=np.linspace(0,1,400); ctl=np.array([(0,.50),(.05,.45),(.12,.47),(.30,.78),(.50,.97),(.72,.84),(.90,.58),(1,.46)])
    r=np.interp(v,ctl[:,0],ctl[:,1]); k=np.exp(-np.linspace(-2.6,2.6,141)**2); k/=k.sum(); r=np.convolve(np.pad(r,70,mode='edge'),k,'valid'); dr=np.gradient(r)*400/ (y1-y0)*R
    vi=np.clip((yy-y0)/(y1-y0),0,1); ri=np.interp(vi,v,r)*R; dri=np.interp(vi,v,dr); u=(xx-cx)/np.maximum(ri,1)
    foot=y1+ri*.10*np.sqrt(np.clip(1-u*u,0,1)); inside=(np.abs(u)<1)&(yy>=y0)&(yy<=foot); edge=np.clip((1-np.abs(u))*ri/1.5,0,1)*np.clip((foot-yy)/1.5,0,1)*np.clip((yy-y0)/1.5+1,0,1)
    nz=np.sqrt(np.clip(1-u*u,0,1)); nx=u; ny=-dri*nz*.9; nn=np.sqrt(nx*nx+ny*ny+nz*nz); L_=np.array([-.52,-.50,.69]); lam=np.clip((nx*L_[0]+ny*L_[1]+nz*L_[2])/nn,0,1)
    hv=np.array([-.30,-.29,.91]); spec=np.clip((nx*hv[0]+ny*hv[1]+nz*hv[2])/nn,0,1)**38
    ring=1+.035*np.sin(yy*.9)+.02*np.sin(yy*2.3+1); base_c=np.array([178,98,60],np.float32); sh=(.22+.86*lam)*ring
    rgb=base_c[None,None,:]*sh[:,:,None]+255*.35*spec[:,:,None]; rgb+=np.array([30,44,60],np.float32)[None,None,:]*(np.clip(u,0,1)**3*.5)[:,:,None]
    r0=np.interp(0,v,r)*R; ry=r0*.20; e=((xx-cx)/(r0-7))**2+((yy-y0)/(ry-3))**2; mouth=np.clip((1-e)*14,0,1); e2=((xx-cx)/r0)**2+((yy-y0)/ry)**2; lip=np.clip((1-e2)*14,0,1)
    inner_rgb=np.array([52,26,16],np.float32)[None,None,:]*(.55+.6*np.clip((yy-y0+ry)/(2*ry),0,1))[:,:,None]
    mask=np.maximum(edge*inside,lip); rgb=np.where(lip[:,:,None]>0,np.where(mouth[:,:,None]>.5,inner_rgb,base_c[None,None,:]*1.12),rgb)
    wall=24; ri2=np.clip(ri-wall,0,None); u2=(xx-cx)/np.maximum(ri2,1); hollow=np.clip((1-np.abs(u2))*ri2/10,0,1)*np.clip((y1-wall-yy)/10,0,1)*np.clip((yy-y0)/6,0,1)*(ri2>0); hollow=np.maximum(hollow,mouth*.9)
    shd=np.exp(-(((xx-cx-40)/260)**2+((yy-y1-22)/26)**2)*1.4)*.42
    return np.clip(rgb,0,255),mask,hollow,shd
_PT=None
def st_pot(t):
    global _PT
    if _PT is None: _PT=_pot()
    rgb,mask,hollow,shd=_PT; c=C('a6'); bg=np.asarray(canvas((246,240,226)).resize((W,H)).convert('RGB'),np.float32); g=np.clip((np.mgrid[0:H,0:W][0]-470)/250,0,1)[:,:,None]; bg=bg*(1-.16*g)
    bg=bg*(1-shd[:,:,None]); cut=ramp(t,c[1]+1.6,c[1]+3.6)
    glow=np.array([255,222,140],np.float32); pot=rgb*(1-(hollow*cut*.74)[:,:,None])+glow*(hollow*cut*.74)[:,:,None]
    out=bg*(1-mask[:,:,None])+pot*mask[:,:,None]; im=Image.fromarray(np.clip(out,0,255).astype(np.uint8)); z=1+.05*ramp(t,c[0]-1,c[2]); w_=W/z; h_=H/z
    im=im.transform((W,H),Image.EXTENT,(640-w_/2,330-h_*.46,640+w_/2,330+h_*.54),Image.BICUBIC); d=ImageDraw.Draw(im,'RGBA')
    aa=ramp(t,c[1]+2.6,c[1]+3.6)
    if aa>.02: d.text((1030,250),'the space\ninside',font=IT(40),fill=INK+(int(255*aa),),anchor='ma',align='center',spacing=6); d.text((1030,360),'Tao Te Ching, 11',font=IT(26),fill=INK+(int(170*aa),),anchor='ma')
    return im.resize((W*Q,H*Q),Image.BILINEAR).convert('RGB')
def st_taiji(t):
    c=C('a6'); DK=(16,26,35); im=canvas(DK); R_=205; n=2*(R_+30)*Q; yy,xx=np.mgrid[0:n,0:n].astype(np.float32); x=(xx-n/2)/(R_*Q); y=(yy-n/2)/(R_*Q); th=-(t-c[2])*.22; xr=x*np.cos(th)-y*np.sin(th); yr=x*np.sin(th)+y*np.cos(th)
    rr=np.sqrt(x*x+y*y); up=(xr**2+(yr+.5)**2)<.25; dn=(xr**2+(yr-.5)**2)<.25; lightside=np.where(up,True,np.where(dn,False,xr>0)); pu=1+.35*ramp(t,c[2]+4.6,c[2]+5.4)*(1-ramp(t,CE('a6',2),CE('a6',2)+1.4)); ds=.125*pu
    lightside=np.where((xr**2+(yr+.5)**2)<ds*ds,False,lightside); lightside=np.where((xr**2+(yr-.5)**2)<ds*ds,True,lightside)
    shade=(1-.20*np.clip(rr,0,1)**2)*(1+.10*(-x*.6-y*.7)); lc=np.array([252,247,234],np.float32); dc=np.array([34,50,62],np.float32)
    col=np.where(lightside[:,:,None],lc[None,None,:],dc[None,None,:])*shade[:,:,None]; a=np.clip((1-rr)*R_*Q/1.5,0,1); rim=np.clip(1-np.abs(rr-1.018)*R_*Q/ (2.2*Q),0,1)
    col=col*(1-rim[:,:,None])+np.array(GOLD,np.float32)[None,None,:]*rim[:,:,None]; a=np.maximum(a,rim)
    tile=Image.fromarray(np.dstack([np.clip(col,0,255),a*255]).astype(np.uint8),'RGBA'); a0=ramp(t,c[2]-.6,c[2]+.8)
    gl=Image.new('RGBA',im.size,(0,0,0,0)); g=ImageDraw.Draw(gl); g.ellipse([(640-R_-60)*Q,(318-R_-60)*Q,(640+R_+60)*Q,(318+R_+60)*Q],fill=GOLD+(46,)); im=Image.alpha_composite(im.convert('RGBA'),gl.filter(ImageFilter.GaussianBlur(60*Q)))
    im.alpha_composite(tile,(int(640*Q-n/2),int(318*Q-n/2))); im=im.convert('RGB'); d=ImageDraw.Draw(im,'RGBA'); cr=(246,240,226)
    aY=ramp(t,c[2]+3.0,c[2]+4.0); ln(d,[(170,350),(170,230)],GOLD,aY,5); dot(d,170,230,7,GOLD,aY); tx(d,170,372,'yang',40,cr,aY); tx(d,170,420,'the point · doing',28,cr,aY*.8)
    xs=np.linspace(1030,1190,60); ln(d,list(zip(xs,240+100*(1-((xs-1110)/80)**2))),GOLD,aY,5); tx(d,1110,372,'yin',40,cr,aY); tx(d,1110,420,'the bowl · being',28,cr,aY*.8)
    return im
def st_lute(t):
    c=cue('a6',3); dd=CE('a6',3)-c; im=canvas((244,236,220)); d=ImageDraw.Draw(im,'RGBA'); xl,xr=230,1050; L_=xr-xl; s=np.linspace(0,1,160); a0=ramp(t,c-.8,c+.6); WOOD=(104,62,34)
    for x in (xl,xr): pg(d,[(x-9,120),(x+9,120),(x+9,540),(x-9,540)],WOOD,a0);
    ys=(190,330,470); snap=c+.62*dd; q=ramp(t,snap,snap+.5); tt=ramp(t,c+.3,snap)                       # too tight: thinner, higher, then it breaks
    if q<=0: ln(d,list(zip(xl+s*L_,ys[0]+(1.5+2*tt)*np.sin(np.pi*s)*np.sin(t*(60+60*tt)))),INK,a0,lerp(2.4,1.3,tt))
    else:
        sh=np.linspace(0,1,60); sw=np.sin((t-snap)*7)*np.exp(-(t-snap)*1.4)*30
        ln(d,list(zip(xl+sh*L_*.5*(1-.42*q)+sw*sh,ys[0]+sh**2*150*q)),INK,a0,1.6); ln(d,list(zip(xr-sh*L_*.5*(1-.42*q)-sw*sh,ys[0]+sh**2*150*q)),INK,a0,1.6)
        fl=max(0,1-(t-snap)/.25); dot(d,xl+L_/2,ys[0],26*fl,GOLD,.6*fl)
    A=17*ramp(t,c+.6,c+2.0); env=A*np.sin(np.pi*s); x_=xl+s*L_                                           # in tune: it sings
    pg(d,list(zip(x_,ys[1]-env))+list(zip(x_[::-1],ys[1]+env[::-1])),GOLD,.30*a0); ln(d,list(zip(x_,ys[1]+env*np.sin(t*2*np.pi*2.3))),DGOLD,a0,3.4)
    sl=c+.84*dd; g=ramp(t,sl-.3,sl+1.2); ln(d,list(zip(x_,ys[2]+(4*s*(1-s))*(8+78*g)+2*g*np.sin(t*2.2+s*6)*np.sin(np.pi*s))),INK,a0,3.0)          # too slack: it hangs
    for x in (xl,xr):
        for y in ys: dot(d,x,y,9,(60,36,20),a0)
    tx(d,640,ys[0]-58,'too tight',32,INK,ramp(t,snap-1.2,snap-.4)); tx(d,640,ys[2]-50,'too slack',32,INK,ramp(t,sl-.6,sl+.4)); tx(d,640,ys[1]-64,'in tune',32,VIR,ramp(t,sl+1.0,sl+1.8))
    tx(d,640,54,'the lute string',36,INK,a0,'ma',RG)
    return im
def seg_tr(t): c=C('a6'); return fin(blend_seq(t,[(0,st_pot),(c[2]-.9,st_taiji),(c[3]-1.0,st_lute)]))
def seg_a6b(t):                               # being first, then doing: each of us is both
    v=View(R1); LH=v.pt(118,372); RH=v.pt(990,378); c=cue('a6',4); c5=cue('a6',5); im=v.base()
    ov=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(ov); d.line([LH,RH],fill=PAPER+(120,),width=2); cx=(LH[0]+RH[0])/2; bot=vessel(d,LH,RH,.5,430,72)
    aD=ramp(t,c5+1.6,c5+3.0); top=bot[1]-12-78*aD
    if aD>0: d.line([(cx,bot[1]-12),(cx,top)],fill=PAPER+(235,),width=4)
    im=Image.alpha_composite(im.convert('RGBA'),ov); im=glows(im,[(LH,40,WARM,.7),(RH,40,BLUE,.7),((cx,top-2 if aD>0 else bot[1]-13),22,GOLD,.95)]); d=ImageDraw.Draw(im,'RGBA')
    label(d,(cx-250,bot[1]-36),'being: the bowl',IT(30),ramp(t,c+2.6,c+3.8),anchor='ra'); label(d,(cx+250,bot[1]-36),'doing: the point',IT(30),aD)
    label(d,(W/2,60),'“be before do”  ·  D. W. Winnicott',IT(30),ramp(t,c5+.4,c5+1.4),anchor='ma'); return im.convert('RGB')
# ---------------- the weighing, as a small panel beside him ----------------
def bells_panel(im,K,a):
    if a<=.02: return im
    x0,y0,w,h=W-476,28,446,168; g=Image.new('RGB',(W,H),PAPER); d=ImageDraw.Draw(g,'RGBA'); d.rectangle([x0,y0,x0+w-1,y0+h-1],outline=HAIR+(255,),width=2); a_card=a; a=1.
    by=y0+h-34; xa,xb=x0+110,x0+w-110; K_=min(.95,max(.05,K)); s=74.; sp=s*np.sqrt(K_); sl=s*np.sqrt(1-K_); sg=s*np.sqrt(K_*(1-K_)); mu=xa+K*(xb-xa); xs=np.linspace(x0+8,x0+w-8,220); hk=30*s*.42
    for cx,sig,col,fa in ((xa,sp,WARM,70),(xb,sl,BLUE,70),(mu,sg,GOLD,150)):
        ys=by-np.minimum(h-74,hk/sig*np.exp(-((xs-cx)/sig)**2/2)*(h-74)/ (hk/ (s*.2))*1.0) if False else by-(h-70)*min(1.,(s*.27)/sig)*np.exp(-((xs-cx)/sig)**2/2)
        p=list(zip(xs,ys)); d.polygon(p+[(xs[-1],by),(xs[0],by)],fill=col+(int(fa*a),)); d.line(p,fill=(col if col!=GOLD else DGOLD)+(int(255*a),),width=3,joint='curve')
    d.line([(x0+8,by),(x0+w-8,by)],fill=INK+(int(140*a),),width=1); d.text((xa,by+4),'carries',font=IT(22),fill=(170,60,28,int(255*a)),anchor='ma'); d.text((xb,by+4),'meets',font=IT(22),fill=(36,72,160,int(255*a)),anchor='ma')
    d.text((x0+w/2,y0+6),'the weighing',font=IT(22),fill=INK+(int(255*a),),anchor='ma'); im=im.convert('RGB'); im.paste(g.crop((x0,y0,x0+w,y0+h)),(x0,y0),Image.new('L',(w,h),int(240*a_card))); return im
def run_case(t,key,sec,prev=None,blend=3.0,label_=''):
    t0=cue(sec,0)-.5; u=ramp(t,t0,t0+blend); st=mixset(prev,key,u) if prev else SET[key]; gs=cue(sec,1); dur=(SEC[sec][2]+1.5)-gs; gp=np.clip((t-gs)/dur*(T-1),0,T-1)
    return bells_panel(lean(t,View(R1),st,key,gp,ramp(t,gs-.6,gs+.6),label_,pulse_t=(t-t0)/.62),st['K'],ramp(t,gs-.6,gs+.6))
def seg_a7(t): return run_case(t,'heavy','a7','balance',5.0,'him: falls behind')
def seg_a8(t): return run_case(t,'light','a8','heavy',4.0,'him: chases every flicker')
def seg_a9(t):
    t0=cue('a9',0)-.5; u=ramp(t,t0,t0+4); st=mixset('light','balance',u); gs=cue('a9',1); c4=cue('a9',5); c6=cue('a9',6); ge=c4-1; gp=np.clip((t-gs)/(ge-gs)*(T-1),0,T-1); br=.18*np.sin((t-t0)/.62*2*np.pi)*ramp(t,t0+4,t0+6)
    im=bells_panel(lean(t,View(R1),st,'balance',gp,ramp(t,gs-.6,gs+.6)*(1-ramp(t,c4-.8,c4+.4)),'him: keeps pace',pulse_t=(t-t0)/.62,bar_a=ramp(t,c4+.2,c4+2.2),breathe=br),st['K'],1)
    q=win(t,cue('a9',4)-.2,c4-.6); d=ImageDraw.Draw(im,'RGBA'); label(d,(W-30,214),'a level that watches, and sets the weights',IT(26),q,anchor='ra'); label(d,(W-30,258),'Sandved-Smith et al., Neuroscience of Consciousness, 2021',IT(20),q,anchor='ra')
    q2=ramp(t,c6+.5,c6+1.5); label(d,(70,420),'at balance: he walks as far as the world walks',IT(24),q2); return im
BOWLS=Image.open(S+'/bowls.png').convert('RGB'); BX=[516,2093,1280]            # cup, plate, bowl: in the order they are spoken of
def seg_a10(t):
    c=C('a10'); u=ramp(t,c[0]-1,CE('a10',2)+3); r=[lerp(a_,b_,u) for a_,b_ in zip((0,60,2560,1500),(150,170,2410,1441))]; a=np.asarray(BOWLS,np.float32); xx=np.arange(2560,dtype=np.float32)[None,:,None]; lit=np.zeros((1,2560,1),np.float32)
    for k in range(3): lit=np.maximum(lit,np.exp(-((xx-BX[k])/330)**2)*ramp(t,c[k]-.5,c[k]+.9))
    out=a*(.5+.5*lit); im=Image.fromarray(np.clip(out,0,255).astype(np.uint8)).transform((W,H),Image.EXTENT,tuple(r),Image.BICUBIC); d=ImageDraw.Draw(im,'RGBA'); S_=lambda x,y: ((x-r[0])/(r[2]-r[0])*W,(y-r[1])/(r[3]-r[1])*H)
    for k,nm in enumerate(('held too hard','held too lightly','in between')): p=S_(BX[k],990); label(d,p,nm,IT(30),ramp(t,c[k]+.2,c[k]+1.2),anchor='ma')
    return im
# ---------------- two who meet: two impressions of the same print ----------------
SRC2=Image.open(I_+'scratchpad/dl/g_albion.jpg').convert('RGB'); K2=427/1106
def pair2(Ka,Kb,n=14,seed=7,drift=.010,h=.10):          # each also keeps a pull towards his own history (0 and 1)
    r=np.random.default_rng(seed); a,b=0.,1.; A=[a]; B=[b]
    for _ in range(n): a2=a+Ka*(b-a)-h*a+r.normal(0,drift); b2=b+Kb*(a-b)+h*(1-b)+r.normal(0,drift); a,b=a2,b2; A.append(a); B.append(b)
    return np.array(A),np.array(B)
PAIRS2={'hold':pair2(.08,.08),'letgo':pair2(.92,.92),'mirror':pair2(.02,.98),'balance':pair2(.618,.618)}
def seg_a11(t):
    s=.5; a=View(R1).base().resize((int(W*s),int(H*s))); r2=R1*K2+np.array([0,6,0,0]); b=SRC2.transform((W,H),Image.EXTENT,(r2[0],r2[1],r2[0]+r2[2],r2[1]+r2[3]),Image.BICUBIC).resize((int(W*s),int(H*s)),Image.LANCZOS)
    im=Image.new('RGB',(W,H),PAPER); y0=150; im.paste(a,(0,y0)); im.paste(b,(W//2,y0)); im=im.convert('RGBA')
    hx,hy=View(R1).pt(566,512); A=(hx*s,y0+hy*s); B=(W/2+hx*s,y0+hy*s); c=C('a11')
    order=[('hold',c[1],'both hold hard'),('letgo',c[2],'both let go'),('mirror',c[3],"one's picture becomes the other's"),('balance',c[5],'each gives, each keeps')]; cur=None
    for i,(k,cc,nm) in enumerate(order):
        if t>=cc-.4: cur=(k,cc,nm)
    d=ImageDraw.Draw(im,'RGBA'); d.line([A,B],fill=PAPER+(200,),width=3); d.text((W/2,40),'Two who meet',font=RG(46),fill=INK,anchor='ma'); X=lambda q: lerp(A[0],B[0],q)
    d.line([(W/2,A[1]-9),(W/2,A[1]+9)],fill=PAPER+(200,),width=3)
    if cur is None: it=[(A,24,WARM,.9),(B,24,BLUE,.9)]
    else:
        k,cc,nm=cur; pa,pb=PAIRS2[k]; step=.75; e=np.clip((t-cc)/step,0,len(pa)-1-1e-6); n=int(e); fr=ez(e-n); xa=lerp(pa[n],pa[n+1],fr); xb=lerp(pb[n],pb[n+1],fr); fade=ramp(t,cc-.4,cc+.5)
        for q in range(n+1): d.ellipse([X(pa[q])-4,A[1]-4,X(pa[q])+4,A[1]+4],fill=WARM+(150,)); d.ellipse([X(pb[q])-4,A[1]-4,X(pb[q])+4,A[1]+4],fill=BLUE+(150,))
        it=[((X(xa),A[1]),24,WARM,.95),((X(xb),A[1]),24,BLUE,.95)]; label(d,(W/2,104),nm,IT(31),fade,anchor='ma',fill=INK,bg=PAPER)
        # the distance between them, exchange by exchange
        gx,gy,gw,gh=390,528,500,70; d.text((gx-14,gy+gh/2),'the gap',font=IT(24),fill=INK+(int(255*fade),),anchor='rm'); d.line([(gx,gy+gh),(gx+gw,gy+gh)],fill=INK+(int(140*fade),),width=1)
        gap=np.abs(pb-pa); pts=[(gx+q/(len(pa)-1)*gw,gy+gh-min(1.,gap[q])*gh) for q in range(n+1)]+[(gx+e/(len(pa)-1)*gw,gy+gh-min(1.,abs(xb-xa))*gh)]
        d.line(pts,fill=VIR+(int(255*fade),),width=4,joint='curve')
    im=glows(im,it); return im.convert('RGB')
# ---------------- the same weighing at scale ----------------
FEST=Image.open(I_+'images/10.webp').convert('RGB'); STAGE=(668,498)
_fr=np.random.default_rng(11); _u=_fr.random(90); _v=_fr.random(90); CROWD=[(lerp(lerp(205,330,v),lerp(520,660,v),u)+0, lerp(lerp(520,412,u*0+0),lerp(545,430,0),0)*0+lerp(lerp(432,415,u),lerp(545,470,u),v)) for u,v in zip(_u,_v)]
def crowd_sim(Kp,Kl,n=12,N_=40,seed=3,h=.10):
    r=np.random.default_rng(seed); x=1+r.normal(0,.22,N_); home=x.copy(); p=0.; P_=[p]; X_=[x.copy()]
    for _ in range(n): m=x.mean(); p2=p+Kp*(m-p)-h*p; x=x+Kl*(p-x)+h*(home-x)+r.normal(0,.02,N_); p=p2; P_.append(p); X_.append(x.copy())
    return np.array(P_),np.array(X_)
SIMS=[('held too hard',crowd_sim(.04,.5)),('let go',crowd_sim(.96,.5)),('in balance',crowd_sim(.618,.618))]
def seg_fest(t):
    c=C('a12'); WIDE=(45,100,1300,731); AR=(150,300,760,427.5)
    KEY=[(c[0]-1.7,(0,0,1436,808)),(c[0]+4.5,WIDE),(c[1]+1.2,(640,300,640,360)),(c[2]-1.0,(760,285,560,315)),(c[2]+1.6,AR),(c[7]-.8,AR),(c[7]+2.6,(505,548,300,168.75)),(c[8]-.6,(505,548,300,168.75)),(c[8]+3.2,WIDE),(c[8]+9,(0,0,1436,808))]
    r=KEY[0][1]
    for (ta,ra),(tb,rb) in zip(KEY,KEY[1:]):
        if t>=ta: u=ez((t-ta)/(tb-ta)); r=tuple(lerp(ra[q],rb[q],u) for q in range(4))
    im=FEST.transform((W,H),Image.EXTENT,(r[0],r[1],r[0]+r[2],r[1]+r[3]),Image.BICUBIC).convert('RGBA'); S_=lambda p: ((p[0]-r[0])/r[2]*W,(p[1]-r[1])/r[3]*H)
    aF=ramp(t,c[2]+1.2,c[2]+2.6)*(1-ramp(t,c[7]-1.2,c[7]-.2))
    if aF>0:                                                    # the player, and the room: what is given goes out, what is met comes back
        ov=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(ov); st=S_(STAGE); it=[(st,26,GOLD,.95*aF)]; give=ramp(t,c[4]-.3,c[4]+1); take=ramp(t,c[6]-.3,c[6]+1)
        for j,p in enumerate(CROWD):
            q=S_(p); d.line([st,q],fill=PAPER+(int(120*aF),),width=1)
            ph=((t-c[2])/1.9+j*.37)%1
            if give>0 and j%2==0: it.append(((lerp(st[0],q[0],ph),lerp(st[1],q[1],ph)),6,WARM,.9*aF*give*np.sin(np.pi*ph)))
            if take>0 and j%2==1: it.append(((lerp(q[0],st[0],ph),lerp(q[1],st[1],ph)),6,BLUE,.9*aF*take*np.sin(np.pi*ph)))
        im=Image.alpha_composite(im,ov); im=glows(im,it); d=ImageDraw.Draw(im,'RGBA'); label(d,(st[0]+26,st[1]-52),'the player',IT(28),aF*ramp(t,c[3]-.2,c[3]+.8)); label(d,S_((300,470)),'the room',IT(28),aF*ramp(t,c[3]+1.4,c[3]+2.4))
    # the card: a past, given a shape; then three ways of holding it
    aE=ramp(t,c[4]-.4,c[4]+.6)*(1-ramp(t,c[5]-1.2,c[5]-.4)); aS=ramp(t,c[5]-.5,c[5]+.5)*(1-ramp(t,c[7]-1.6,c[7]-.6))
    if max(aE,aS)>0.02:
        a=max(aE,aS); g=Image.new('RGB',(W,H),PAPER); d=ImageDraw.Draw(g,'RGBA'); x0,y0,w,h=40,26,1200,190; d.rectangle([x0,y0,x0+w-1,y0+h-1],outline=HAIR+(255,),width=2)
        if aE>0.02:
            dd=CE('a12',4)-c[4]; A_=int(255*aE); by=y0+h-40; n=min(10,int(ramp(t,c[4]+.2,c[4]+.55*dd)*10+1e-6)); pts=[(x0+70,by)]
            for j in range(n): pts+=[(x0+70+(j+1)*34,by-j*11),(x0+70+(j+1)*34,by-(j+1)*11)]
            pts.append((x0+70+(n+1)*34,by-n*11)); d.line(pts,fill=VIR+(A_,),width=4); d.line([(x0+50,by),(x0+470,by)],fill=INK+(int(140*aE),),width=1); d.text((x0+260,by+6),'years of practice',font=IT(24),fill=INK+(A_,),anchor='ma')
            ar=ramp(t,c[4]+.5*dd,c[4]+.7*dd); ym=y0+h/2; d.line([(x0+540,ym),(x0+650,ym)],fill=INK+(int(255*aE*ar),),width=3); d.line([(x0+632,ym-12),(x0+650,ym),(x0+632,ym+12)],fill=INK+(int(255*aE*ar),),width=3)
            xs=np.linspace(x0+720,x0+1130,200); gb=ramp(t,c[4]+.55*dd,c[4]+.85*dd); ys=by-118*gb*np.exp(-((xs-(x0+925))/62)**2/2); p=list(zip(xs,ys)); d.polygon(p+[(xs[-1],by),(xs[0],by)],fill=WARM+(int(80*aE*gb),)); d.line(p,fill=WARM+(int(255*aE*gb),),width=4,joint='curve')
            d.line([(x0+700,by),(x0+1150,by)],fill=INK+(int(140*aE),),width=1); d.text((x0+925,by+6),'the shape it takes: ego',font=IT(24),fill=INK+(int(255*aE*gb),),anchor='ma')
        if aS>0.02:
            dd=CE('a12',5)-c[5]; on=[c[5]+.20*dd,c[5]+.62*dd,c[6]-.3]
            for i,(nm,(P_,X_)) in enumerate(SIMS):
                ai=aS*ramp(t,on[i],on[i]+.8)
                if ai<=.02: continue
                px=x0+30+i*392; pw,ph=352,112; py=y0+44; A_=int(255*ai); d.text((px+pw/2,y0+8),nm,font=IT(26),fill=INK+(A_,),anchor='ma'); e=np.clip((t-on[i]-.4)/.42,0,len(P_)-1-1e-6); n=int(e); fr=e-n
                XX_=lambda q: px+q/(len(P_)-1)*pw; YY_=lambda v: py+ph-(v+.25)/1.8*ph
                for j in range(0,X_.shape[1]): pts=[(XX_(q),YY_(X_[q,j])) for q in range(n+1)]+[(XX_(e),YY_(lerp(X_[n,j],X_[n+1,j],fr)))]; d.line(pts,fill=BLUE+(int(80*ai),),width=2)
                pts=[(XX_(q),YY_(P_[q])) for q in range(n+1)]+[(XX_(e),YY_(lerp(P_[n],P_[n+1],fr)))]; d.line(pts,fill=DGOLD+(A_,),width=4,joint='curve')
                d.text((px+4,py+ph+2),'player',font=IT(20),fill=DGOLD+(A_,)); d.text((px+pw-4,py+ph+2),'room',font=IT(20),fill=(36,72,160,A_),anchor='ra')
        im=im.convert('RGB'); im.paste(g.crop((x0,y0,x0+w,y0+h)),(x0,y0),Image.new('L',(w,h),int(244*a)))
    return im.convert('RGB')
def seg_a13(t):
    c=C('a13'); t0=c[0]-1.2; t1=TM['total']; u=(t-t0)/(t1-t0); r=R1+(np.array([40,40,1026,577.1])-R1)*(1-ez(u)); v=View(r); HEART=v.pt(566,512); im=cone_light(v.base(),HEART,.62,0,strength=.9*(1-ramp(t,c[2],c[2]+5)))
    cc=c[1]; s=ramp(t,cc,cc+9.5); edge=np.sin(np.pi*s)**.6; it=[]
    for j in range(14):
        sj=s-j*.013; a=.8*edge*(1-j/14)**1.5
        if sj>0: it.append((v.pt(*along(sj)),17,WARM,a)); it.append((v.pt(*along(1-sj)),17,BLUE,a))
    it.append((HEART,40,GOLD,.6*np.exp(-((s-.5)/.12)**2))); im=glows(im,it); d=ImageDraw.Draw(im,'RGBA')
    a=ramp(t,c[0]+1.6,c[0]+2.8)*(1-ramp(t,c[1]-1.4,c[1]-.4)); label(d,(W/2,70),'Without Contraries is no progression',RG(40),a,anchor='ma'); label(d,(W/2,128),'William Blake, The Marriage of Heaven and Hell',IT(24),a*.9,anchor='ma'); return im.convert('RGB')
c_=cue
SEGS={'a1':(seg_a1,0,c_('a2',0)),'m1':(seg_m1,c_('a2',0)-1.6,c_('a5',5)),'a5b':(seg_a5b,c_('a5',5)-1.4,c_('a6',0)+.6),'tr':(seg_tr,c_('a6',0)-1.0,c_('a6',4)),'a6b':(seg_a6b,c_('a6',4)-1.2,c_('a7',0)),
      'a7':(seg_a7,c_('a7',0)-1,c_('a8',0)),'a8':(seg_a8,c_('a8',0)-1,c_('a9',0)),'a9':(seg_a9,c_('a9',0)-1,c_('a10',0)),'a10':(seg_a10,c_('a10',0)-1,c_('a11',0)),
      'a11':(seg_a11,c_('a11',0)-1,c_('a12',0)-.7),'fest':(seg_fest,c_('a12',0)-1.7,c_('a13',0)),'a13':(seg_a13,c_('a13',0)-1.7,TM['total'])}
def one(args):
    name,i,t=args; SEGS[name][0](t).save(f'{S}/seg_{name}/{i:05d}.jpg',quality=92); return i
if __name__=='__main__':
    name=sys.argv[1]; stride=int(sys.argv[2]) if len(sys.argv)>2 else 1; fn,t0,t1=SEGS[name]; os.makedirs(f'{S}/seg_{name}',exist_ok=True); n=int((t1-t0)*FPS)
    if stride==1:
        for f in os.listdir(f'{S}/seg_{name}'): os.remove(f'{S}/seg_{name}/{f}')
    jobs=[(name,i,t0+i/FPS) for i in range(0,n,stride)]
    with Pool(3) as p: list(p.imap_unordered(one,jobs,chunksize=4))
    json.dump({'t0':t0,'t1':t1,'n':n},open(f'{S}/seg_{name}/info.json','w')); print(name,n,'frames',round(t0,2),round(t1,2))
