# Film two, second cut: real faces (Face Research Lab London Set, DeBruine & Jones 2017, CC BY 4.0), morphed and averaged from the set's own templates.
from film2 import *
import film2 as F1, faces as FX, cv2
DB_=FX.db(); NP=len(DB_['ids']); ETH=DB_['eth'].tolist()
CARERS=[41,40,82]; CW=[.7,.2,.1]; _rs=np.random.default_rng(22); STRANGERS=[int(i) for i in _rs.permutation([i for i in range(NP) if i not in CARERS])]
POP=FX.mix([(1,i,0) for i in range(NP)])
_TH={}
def thumb(i,size,smile=0):
    k=(i,size,smile)
    if k not in _TH: _TH[k]=FX.cutout(*FX.person(i,smile),int(size*Q))
    return _TH[k]
def paste(im,arr,cx,cy,a=1.):
    """Lay a face cut-out on the dark screen (lighten), centred at cx, cy in screen units."""
    if a<=.02: return
    s=arr.shape[0]; x0=int(cx*Q-s/2); y0=int(cy*Q-s/2); xa,ya=max(0,x0),max(0,y0); xb,yb=min(W*Q,x0+s),min(H*Q,y0+s)
    if xb<=xa or yb<=ya: return
    reg=np.asarray(im.crop((xa,ya,xb,yb)),np.float32); src=arr[ya-y0:yb-y0,xa-x0:xb-x0].astype(np.float32); bg=np.array(BG,np.float32)
    out=np.maximum(reg,bg+(src-bg)*min(1,a)) if a<1 else np.maximum(reg,src); im.paste(Image.fromarray(out.clip(0,255).astype(np.uint8)),(xa,ya))
def photo(im,cx,cy,size,tex,shape,a=1.): paste(im,FX.cutout(tex,shape,int(size*Q)),cx,cy,a)
def lerpf(A,B,u): return ((1-u)*A[0]+u*B[0],(1-u)*A[1]+u*B[1])
def fin(im):
    im=im.resize((W,H),Image.LANCZOS); gl=im.filter(ImageFilter.GaussianBlur(9)); a=np.asarray(im,np.float32); b=np.asarray(gl,np.float32); return Image.fromarray(np.clip(a+b*.20,0,255).astype(np.uint8))
CREDIT='faces: Face Research Lab London Set'
BABY=np.array([.1,-1.4,-.2,.3,1.6,.0,-1.5,-.6])
def reference(n):                      # the running average after n meetings, from the simulated diet in maths.py
    A=MJ['A']; share1=float(np.interp(np.log(max(1,n)),np.log(A['curve_n']),A['curve_person'])); care=min(1.,share1/.7) if n>1 else 1.; w=[care*.7,care*.2,care*.1] if n>1 else [1,0,0]
    tex=sum(w[k]*FX.person(CARERS[k])[0] for k in range(3))+(1-sum(w))*POP[0]; shp=sum(w[k]*FX.person(CARERS[k])[1] for k in range(3))+(1-sum(w))*POP[1]; return tex,shp
# ================= scenes =================
def sc_title(t):
    c=C('b1'); im=canvas(); k=(t*.22); i=int(k)%40; f=ez(k-int(k)); A_=FX.person(STRANGERS[i]); B_=FX.person(STRANGERS[(i+1)%40]); a=win(t,c[0]-1.5,c[1]+6,1.2)
    photo(im,W/2,330,470,*lerpf(A_,B_,f),a*.42); d=D(im); tx(d,W/2,250,'The First Face',92,CREAM,a,'ma',RG); tx(d,W/2,380,'how one face becomes the measure of all the others',34,GOLD,a*ramp(t,c[1]-.5,c[1]+1)); return im
def sc_diet(t):
    c=C('b3'); im=canvas(); a=ramp(t,c[0]-1,c[0]+.2); seq=F1._SEQ; step=.62; e=(t-(c[0]+.4))/step; n=int(max(0,e)); fr=max(0.,e-n); g=ramp(t,c[2]-.3,c[2]+1.2)
    if e>=0 and n<len(seq) and g<1:
        k=seq[n]; i=CARERS[k] if k>=0 else STRANGERS[n%90]; sz=int(lerp(330,400,ez(fr))) if k>=0 else 250; paste(im,FX.cutout(*FX.person(i,.8 if k>=0 else 0),int(sz*.85)*Q),400,350,a*np.sin(np.pi*min(1,fr*1.15))**.5*(1-g))
    if g>0: photo(im,400,350,340,*reference(100),g)
    d=D(im); title(d,'The first months: a few faces, close, and often',a); cnt=[sum(1 for q in seq[:n+1] if q==j) for j in (0,1,2,-1)]; tot=max(1,min(n+1,len(seq)))
    for j,(nm,col) in enumerate((('first carer',GOLD),('second',VIR),('third',BLUE),('everyone else',CREAM))):
        y=250+j*72; tx(d,790,y-6,nm,26,col,a,'la'); pg(d,[(960,y),(960+250*cnt[j]/tot,y),(960+250*cnt[j]/tot,y+22),(960,y+22)],col,a*.9); tx(d,1222,y-4,f'{100*cnt[j]/tot:.0f}%',24,col,a,'ra')
    tx(d,790,532,f'meetings so far: {tot}',24,DIM,a,'la'); tx(d,400,128,'her reference: the average of every face so far',24,GOLD,g)
    note(d,'illustration: a simulated diet  ·  '+CREDIT,a); cite(d,'Jayaraman, Fausey & Smith, 2015  ·  Smith, Jayaraman, Clerkin & Yu, 2018',a); return im
def feeling(t): return .5+.42*np.sin(t*.9)*np.sin(t*.37+1)             # the baby's feeling, as one number moving in time
def sc_mirror(t):
    c=C('b4'); im=canvas(); a=ramp(t,c[0]-1,c[0]+.2); fb=feeling(t); fm=feeling(t-.45)                                 # the mother's face follows, a moment later
    photo(im,380,335,440,*FX.person(CARERS[0],float(np.clip(fm,0,1))),a); d=D(im); g=ramp(t,c[1]-.2,c[1]+1.4)
    face(d,860,330,150,BABY,CREAM,a*g,expr=.15+.75*fb,look=(-.5,-.2)); tx(d,860,428,'the baby (drawn)',20,DIM,a*g)
    g2=ramp(t,c[2]-.2,c[2]+1); P=Plot(690,470,400,90,(0,6),(0,1)); ts=np.linspace(t-6,t,90)
    P.curve(d,list(ts-t+6),[feeling(q) for q in ts],CREAM,a*g2,2.5); P.curve(d,list(ts-t+6),[feeling(q-.45) for q in ts],GOLD,a*g2,2.5); tx(d,1100,476,'her feeling',20,CREAM,a*g2,'la'); tx(d,1100,512,'the face, answering',20,GOLD,a*g2,'la')
    q=ramp(t,c[3]-.2,c[3]+1); tx(d,890,150,'“When I look I am seen, so I exist.”',36,CREAM,q); tx(d,890,200,'D. W. Winnicott, 1967',24,GOLD,q)
    note(d,CREDIT,a); cite(d,'Winnicott, Mirror-role of Mother and Family in Child Development, 1967',a); return im
def sc_still(t):
    c=C('b5'); im=canvas(); a=ramp(t,c[0]-1,c[0]+.2); E=MJ['E']; n=len(E['seq']); t0=c[0]+1.0; t1=CE('b5',3)+1.5; e=np.clip((t-t0)/(t1-t0)*n,0,n-1e-6); i=int(e); phase='play' if i<30 else ('still' if i<50 else 'reunion')
    sm=float(np.clip(feeling(t*1.6-.45),0,1)) if phase!='still' else 0.; sm=sm*ramp(e,50,53) if phase=='reunion' else sm*(1-ramp(e,29,30)) if phase=='play' else 0.
    photo(im,330,350,400,*FX.person(CARERS[0],sm),a); d=D(im); title(d,{'play':'Play','still':'The still face','reunion':'Reunion'}[phase],a)
    P=Plot(640,200,540,300,(0,n),(0,2.6)); P.axes(d,a,'the infant signals, again and again','surprise')
    for (a0,b0,lab) in ((0,30,'play'),(30,50,'still face'),(50,80,'reunion')):
        if a0==30: pg(d,[(P.X(a0),P.Y(2.6)),(P.X(b0),P.Y(2.6)),(P.X(b0),P.Y(0)),(P.X(a0),P.Y(0))],CREAM,.07*a)
        tx(d,P.X((a0+b0)/2),P.Y(2.6)+8,lab,22,DIM,a)
    P.curve(d,list(range(i+1)),E['surprise'][:i+1],WARM,a,3.5); dot(d,P.X(i),P.Y(E['surprise'][i]),6,WARM,a)
    note(d,'illustration: a learner that expects an answer  ·  '+CREDIT,a); cite(d,'paradigm: Tronick, Als, Adamson, Wise & Brazelton, 1978',a); return im
_SP=None
def space_pos():
    global _SP
    if _SP is None:
        idx=STRANGERS[:34]; X=np.array([DB_['P'][i].ravel() for i in idx]); X=X-X.mean(0); u,s,vt=np.linalg.svd(X,full_matrices=False); pc=u[:,:2]*s[:2]; rx=np.argsort(np.argsort(pc[:,0]))/33-.5; ry=np.argsort(np.argsort(pc[:,1]))/33-.5
        _SP=[(i,300+rx[k]*520,340+ry[k]*400) for k,i in enumerate(idx)]
    return _SP
def sc_space(t):
    c=C('b6'); im=canvas(); a=ramp(t,c[0]-1,c[0]+.2); cx,cy=300,340; who=CARERS[2]
    for k,(i,x,y) in enumerate(space_pos()):
        g=ramp(t,c[0]+.3+k*.09,c[0]+.9+k*.09)
        if abs(x-cx)<80 and abs(y-cy)<86: continue
        paste(im,thumb(i,74),x,y,a*g)
    gN=ramp(t,c[0]+4.5,c[0]+6); photo(im,cx,cy,120,*POP,a*gN)
    u=ramp(t,c[2]-.2,c[2]+4.0)+.6*ramp(t,c[2]+5.0,CE('b6',2)); per=FX.person(who); tex=POP[0]+u*(per[0]-POP[0]); shp=POP[1]+u*(per[1]-POP[1]); gB=ramp(t,c[1]-.4,c[1]+.8); photo(im,900,310,350,np.clip(tex,0,255),shp,a*gB)
    d=D(im); title(d,'Face space',a); tx(d,cx,cy+84,'the average',22,GOLD,a*gN); 
    x0,x1=720,1080; SY=528; ln(d,[(x0,SY),(x1,SY)],DIM,a*gB,2)
    for v,l in ((0,'the average'),(1,'her'),(1.6,'caricature')): x=lerp(x0,x1,v/1.6); ln(d,[(x,SY-7),(x,SY+7)],DIM,a*gB,2); tx(d,x,SY+10,l,20,DIM,a*gB)
    dot(d,lerp(x0,x1,u/1.6),SY,9,GOLD,a*gB); tx(d,900,104,'a face is known by how it differs from the centre',26,GOLD,a*ramp(t,c[1]-.2,c[1]+1))
    note(d,'each small face placed by its measured shape  ·  '+CREDIT,a); cite(d,'Valentine, 1991  ·  Leopold et al., 2001',a); return im
def sc_narrow(t):
    c=C('b7'); im=canvas(); a=ramp(t,c[0]-1,c[0]+.2); B=MJ['B']; ages=['3 months','6 months','9 months']; u=ramp(t,c[0]+2,c[1]+6); tune=u; k=int(min(2,u*3)); s_other=np.sqrt((1-tune)+tune*.16)
    pairs=((('faces like those she meets',GOLD,'own'),(36,38),1.0,330),(('faces unlike them',BLUE,'other'),(3,11),s_other,950))
    for (nm,col,key),(i,j),sc_,x in pairs:
        A_=FX.person(i); B_=FX.person(j); M=lerpf(A_,B_,.5)
        for sg,Pn in ((-1,A_),(1,B_)): photo(im,x+sg*118,310,210,M[0]+sc_*(Pn[0]-M[0]),M[1]+sc_*(Pn[1]-M[1]),a)
    d=D(im); title(d,'Tuning has a price',a); tx(d,W/2,104,f'two people, as her eyes come to tell them apart: {ages[k]}',26,CREAM,a)
    for (nm,col,key),(i,j),sc_,x in pairs:
        tx(d,x,150,nm,27,col,a); v=float(np.interp(u*2,[0,1,2],[B[g][key] for g in ages])); pg(d,[(x-150,470),(x-150+300*(v-.5)/.3,470),(x-150+300*(v-.5)/.3,492),(x-150,492)],col,a*.9); ln(d,[(x-150,462),(x-150,500)],DIM,a,1.5)
        tx(d,x,500,f'told apart correctly: {100*v:.0f}%   (chance is 50%)',22,col,a)
    note(d,'illustration: differences shrunk by our model’s sensitivity, not the published data  ·  '+CREDIT,a); cite(d,'findings: Pascalis, de Haan & Nelson, 2002  ·  Kelly et al., 2007',a); return im
def sc_anchor(t):
    c=C('b8'); im=canvas(); a=ramp(t,c[0]-1,c[0]+.2); A=MJ['A']; P=Plot(250,150,720,250,(1,5000),(0,1),logx=True)
    for q,nv in enumerate((1,10,100,1000,5000)): paste(im,FX.cutout(*reference(nv),int(92*Q)),P.X(nv),500,a*ramp(t,c[0]+1+q*.5,c[0]+1.8+q*.5))
    d=D(im); title(d,'Is the first face an anchor for life?',a); P.axes(d,a,'','share of the reference')
    for v,l in ((1,'1'),(10,'10'),(100,'100'),(1000,'1,000'),(5000,'5,000')): P.tick(d,v,l,a)
    for v in (0,.5,1): P.tick(d,v,f'{int(v*100)}%',a,'y')
    tx(d,P.X(70),436,'faces met so far, and the reference she carries at each point',20,DIM,a)
    u1=ramp(t,c[1]-.3,c[1]+4.5); P.curve(d,A['curve_n'],A['curve_glimpse'],BLUE,a,4,u1); tx(d,P.X(14),P.Y(.13)-40,'the first glimpse',26,BLUE,a*ramp(t,c[1]+1,c[1]+2),'la'); tx(d,990,P.Y(0)-30,'0.02%',24,BLUE,a*ramp(t,c[1]+4.2,c[1]+5),'la')
    u2=ramp(t,c[2]-.3,c[2]+4.5); P.curve(d,A['curve_n'],A['curve_person'],GOLD,a,4,u2); tx(d,P.X(60),P.Y(.74),'the first person, who keeps coming back',26,GOLD,a*ramp(t,c[2]+1,c[2]+2),'la'); tx(d,990,P.Y(A['first_person'][3])-14,f"{100*A['first_person'][3]:.0f}%",24,GOLD,a*ramp(t,c[2]+4.2,c[2]+5),'la')
    tx(d,W/2,100,'primacy fades  ·  presence stays',30,GOLD,ramp(t,c[3]-.2,c[3]+1)); note(d,'illustration: a running average of a simulated life  ·  '+CREDIT,a); cite(d,'about 5,000 faces known: Jenkins, Dowsett & Burton, 2018',a); return im
def sc_attach(t):
    c=C('b9'); im=canvas(); a=ramp(t,c[0]-1,c[0]+.2); bx,by=300,360; photo(im,bx,by-10,220,*FX.person(CARERS[0],.7),a); d=D(im); title(d,'A base to go out from',a); tx(d,bx,by+140,'the base',24,GOLD,a)
    e=max(0,t-(c[1]-.5)); k=e/3.4; n=int(k); f=k-n; pts=[]
    for j in range(min(n,3)+1):
        R_=60+45*j; uu=np.linspace(0,1 if (j<n or n>3) else f,60); pts+=[(bx+130+R_*1.1*(1-np.cos(2*np.pi*u)),by-R_*.6*np.sin(2*np.pi*u)) for u in uu]
    if len(pts)>1 and t>c[1]-.5: ln(d,pts,CREAM,a*.8,2.2); dot(d,pts[-1][0],pts[-1][1],9,CREAM,a)
    for (y,nm,who,cc) in ((170,'internal working model','John Bowlby, 1969',c[0]+1),(290,'secure base','Mary Ainsworth, 1978',c[1]),(410,'mind-mindedness','Elizabeth Meins, 2001',c[2])): tx(d,1040,y,nm,34,CREAM,ramp(t,cc,cc+1)); tx(d,1040,y+44,who,24,GOLD,ramp(t,cc+.4,cc+1.4))
    note(d,'drawing schematic  ·  '+CREDIT,a); return im
def sc_triplet(t):
    c=C('b10'); im=canvas(); a=ramp(t,c[0]-1,c[0]+.2); Cc=MJ['C']; g=ramp(t,c[1]-.2,c[1]+1); pull=ramp(t,c[1]+2.5,CE('b10',1)+1.5); xa,xp,xn=330,lerp(560,470,pull),lerp(790,930,pull)
    paste(im,thumb(CARERS[2],170),xa,300,a*g); paste(im,thumb(CARERS[2],170,1),xp,300,a*g); paste(im,thumb(STRANGERS[7],170),xn,300,a*g); d=D(im); title(d,'How a machine learns faces',a)
    tx(d,xa,420,'anchor',26,CREAM,a*g); tx(d,xp,420,'the same person: pull',24,GOLD,a*g); tx(d,xn,420,'someone else: push',24,DIM,a*g); ln(d,[(xa+60,440+26),(xp-10,440+26)],GOLD,a*g,3); ln(d,[(xa+60,480),(xn-10,480)],DIM,a*g,2)
    P=Plot(1010,220,190,170,(0,len(Cc['loss'])),(0,2.6)); P.axes(d,a*g,'training','error'); P.curve(d,list(range(len(Cc['loss']))),Cc['loss'],WARM,a*g,3.5,max(.02,pull))
    tx(d,640,530,f"in a toy of six people: nearest neighbour is the same person {100*lerp(Cc['same_neighbour_before'],Cc['same_neighbour_after'],pull):.0f}% of the time",22,CREAM,a*g)
    note(d,'illustration  ·  '+CREDIT,a); cite(d,'method: Schroff, Kalenichenko & Philbin (FaceNet), CVPR, 2015',a); return im
def sc_grow(t):
    c=C('b11'); im=canvas(); a=ramp(t,c[0]-1,c[0]+.2); t0=c[0]; t1=CE('b11',1)+1; u=np.clip((t-t0)/(t1-t0),0,1); nfaces=max(1,int(5000*u**1.6)); g=ramp(t,c[2]-.4,c[2]+.6)
    if g<1:
        photo(im,640,300,280,*reference(nfaces),a*(1-g))
        for j in range(6):
            ph=((t*.33+j/6)%1); k=(int(t*.33+j/6)*6+j)%90; side=-1 if j%2 else 1; x=640+side*lerp(560,230,ph); y=200+(j%3)*110; paste(im,thumb(STRANGERS[k],92),x,y,a*np.sin(np.pi*ph)*.9*min(1,u*6)*(1-g))
    d=D(im); title(d,'Growing up',a); ln(d,[(120,560),(1160,560)],DIM,a,1.5)
    for yv in (0,5,11,18,25): x=120+1040*(yv/25)**(1/1.4); ln(d,[(x,553),(x,567)],DIM,a,1.5); tx(d,x,520,str(yv),22,DIM,a)
    tx(d,1176,520,'years',22,DIM,a,'la'); dot(d,120+1040*u,560,8,GOLD,a); tx(d,640,468,'the reference she carries',24,GOLD,a*(1-g)); tx(d,1160,96,f'faces known: {nfaces:,}',26,CREAM,a,'ra')
    if g>0:
        F_=MJ['F']; mx=max(F_[k]['error'] for k in ('held hard','balanced','let go')); tm=(c[2],c[3]-.3,c[2]+.55*(CE('b11',2)-c[2]))
        for j,(k,lab) in enumerate((('held hard','held too hard'),('balanced','in balance'),('let go','let go'))):
            gg=g*ramp(t,tm[j],tm[j]+.8); x=330+j*310; hgt=230*F_[k]['error']/mx; pg(d,[(x-50,470),(x-50,470-hgt),(x+50,470-hgt),(x+50,470)],GOLD if k=='balanced' else WARM,gg*.9); tx(d,x,476,lab,26,CREAM,gg); tx(d,x,470-hgt-34,f"{F_[k]['error']:.2f}",24,CREAM,gg)
        tx(d,W/2,176,'how wrongly she reads the next face (lower is better)',26,CREAM,g)
    note(d,'illustration: a simulated life of faces  ·  '+CREDIT,a); return im
_refs=None
def two_refs():
    global _refs
    if _refs is None: _refs=(FX.mix([(1,i,0) for i in STRANGERS[40:48]]),FX.mix([(1,i,0) for i in STRANGERS[60:68]]))
    return _refs
def sc_translate(t):
    c=C('b12'); im=canvas(); a=ramp(t,c[0]-1,c[0]+.2); src=FX.person(STRANGERS[12]); RA,RB=two_refs(); g=ramp(t,c[0]+1.0,c[0]+3.5)
    photo(im,640,265,210,*src,a)
    for sg,R_ in ((-1,RA),(1,RB)): x=640+sg*400; photo(im,x,420,210,*lerpf(src,R_,.5*g),a*g); photo(im,x,165,84,*R_,a*.9)
    d=D(im); title(d,'Each of us rebuilds it',a); tx(d,640,150,'the face that arrives',22,DIM,a)
    for sg,col,l1,l2 in ((-1,VIR,'as one person sees it','her own centre'),(1,BLUE,'as another does','his own centre')): x=640+sg*400; ln(d,[(640+sg*120,300),(x-sg*120,370)],col,a*g*.6,1.6); tx(d,x,548,l1,22,col,a*g); tx(d,x,222,l2,20,col,a*.8)
    note(d,'illustration: the arriving face drawn halfway towards each viewer’s own average  ·  '+CREDIT,a); return im
def sc_line(t):
    c=C('b12'); im=canvas(); A_=FX.person(22); B_=FX.person(85); g=ramp(t,c[1]-.6,c[1]+.4)
    for k in range(11): paste(im,FX.cutout(*lerpf(A_,B_,k/10),int(96*Q)),115+k*105,480,g*ramp(t,c[1]+.3+k*.22,c[1]+.9+k*.22))
    u=.5-.5*np.cos(np.clip((t-(c[2]-.5))/9.0,0,3)*np.pi) if t>c[2]-.5 else 0.; photo(im,640,255,330,*lerpf(A_,B_,u),g)
    d=D(im); title(d,'One person becoming another',g); x=115+u*1050; ln(d,[(x,540),(x,556)],GOLD,g,3); dot(d,x,560,6,GOLD,g); tx(d,115,404,'one person',20,DIM,g); tx(d,1165,404,'another',20,DIM,g)
    tx(d,W/2,104,'all understanding is translation',30,GOLD,ramp(t,c[3]-.2,c[3]+1)); note(d,'eleven equal steps of shape and colour  ·  '+CREDIT,g); return im
def sc_love(t):
    c=C('b13'); im=canvas(); q=win(t,c[0]-.6,c[2]-.4); g=ramp(t,c[1]-.3,c[1]+1); sm=float(np.clip(.5+.5*np.sin(t*.8),0,1))
    paste(im,FX.cutout(*FX.person(STRANGERS[20],sm),int(200*Q)),470,430,q*g); paste(im,FX.cutout(*FX.person(STRANGERS[31],float(np.clip(.5+.5*np.sin(t*.8-.6),0,1))),int(200*Q)),810,430,q*g)
    q2=ramp(t,c[2]-.2,c[2]+.8)
    for k in range(12): paste(im,thumb(STRANGERS[70+k],84),100+k*98,490,q2*ramp(t,c[2]+.5+k*.12,c[2]+1.2+k*.12))
    d=D(im); tx(d,W/2,170,F1.QUOTE_HOOKS[0],40,CREAM,q); tx(d,W/2,230,F1.QUOTE_HOOKS[1],26,GOLD,q)
    tx(d,W/2,150,'equanimity',64,CREAM,q2,'ma',RG); tx(d,W/2,250,'“an even-minded mental state … toward all experiences or objects,',30,CREAM,q2); tx(d,W/2,292,'regardless of their origin or their affective valence”',30,CREAM,q2); tx(d,W/2,350,'Desbordes et al., Mindfulness, 2015',24,GOLD,q2); note(d,CREDIT,max(q*g,q2)); return im
def sc_close(t):
    c=C('b15'); im=canvas(); e2=CE('b15',2); a=ramp(t,c[0]-1,c[0]+.2)*(1-ramp(t,e2+2.5,e2+4.5)); g=ramp(t,c[1]-.5,c[1]+1.5); photo(im,430,335,430,*FX.person(STRANGERS[2],float(g)),a)
    d=D(im); face(d,900,400,170,np.array([-.3,-1.4,.2,-.2,1.6,.2,-1.5,-.4]),CREAM,a*ramp(t,c[0]+.5,c[0]+2),expr=.3+.5*g,look=(-.5,-.3)); q=ramp(t,e2+.5,e2+1.5)*a
    tx(d,W/2,596,'Faces: Face Research Lab London Set, L. DeBruine & B. Jones, 2017, CC BY 4.0. Images morphed and averaged.',20,DIM,q); return im
def programme(t):
    L=[(0,sc_title),(cue('b2',0)-1.2,F1.sc_newborn),(cue('b3',0)-1.2,sc_diet),(cue('b4',0)-1.2,sc_mirror),(cue('b5',0)-1.2,sc_still),(cue('b6',0)-1.2,sc_space),(cue('b7',0)-1.2,sc_narrow),(cue('b8',0)-1.2,sc_anchor),(cue('b9',0)-1.2,sc_attach),
       (cue('b10',0)-1.2,sc_triplet),(cue('b10',2)-.8,F1.sc_drift),(cue('b10',4)-.8,F1.sc_child),(cue('b11',0)-1.2,sc_grow),(cue('b12',0)-1.2,sc_translate),(cue('b12',1)-.8,sc_line),(cue('b13',0)-1.2,sc_love),(cue('b15',0)-1.2,sc_close)]
    X=1.0; cur=0
    for i,(a,f) in enumerate(L):
        if t>=a-X/2: cur=i
    im=L[cur][1](t)
    if cur>0 and t<L[cur][0]+X/2: im=Image.blend(L[cur-1][1](t),im,ez((t-(L[cur][0]-X/2))/X))
    return fin(im)
def frame(t):
    c1=C('b1'); tot=TM['total']; INS=[(c1[0]+3.5,5.0),(cue('b6',0)-1.0,3.5),(cue('b10',0)-1.0,3.5),(cue('b13',0)-1.0,3.5)]; OUTS=[(cue('b6',0)-6.5,3.5),(cue('b10',0)-6.5,3.5),(cue('b13',0)-6.5,3.5),(CE('b15',2)+2.0,5.0)]
    z=zoom_of(t,INS,OUTS); power=ramp(t,1.2,3.0)*(1-ramp(t,tot-4.5,tot-2.5)); p=programme(t); return room(p,z,power) if z<.999 else p
def one(args):
    i,t,out=args; frame(t).save(f'{out}/{i:05d}.jpg',quality=92); return i
if __name__=='__main__':
    a=float(sys.argv[1]); b=float(sys.argv[2]); out=S+'/frames'; os.makedirs(out,exist_ok=True); jobs=[(i,i/FPS,out) for i in range(int(a*FPS),int(b*FPS))]
    with Pool(4) as p: list(p.imap_unordered(one,jobs,chunksize=4))
    print('frames',len(jobs))
