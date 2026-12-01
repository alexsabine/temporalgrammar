
# ================= the flower =================
GSG=np.load(S+'/gs/grow.npy').astype(np.float32); GSM=np.load(S+'/gs/many.npy').astype(np.float32); _OK=None
def gscol(V,mask,sky=(150,186,222)):
    v=np.clip(V/.35,0,1)[:,:,None]; w=np.array([248,246,238],np.float32); g=np.array([46,128,100],np.float32); c=w*(1-v)+g*v
    sk=np.array(sky,np.float32); return (c*mask[:,:,None]+sk*(1-mask[:,:,None])).astype(np.uint8)
def petalmask(n,lobes=5,rot=0.):
    yy,xx=np.mgrid[0:n,0:n].astype(np.float32); x=(xx-n/2)/(n/2); y=(yy-n/2)/(n/2); r=np.hypot(x,y); th=np.arctan2(y,x)+rot
    edge=.80+.14*np.cos(lobes*th)**2; return np.clip((edge-r)*30,0,1)
def gsflower(im,V,cx,cy,size,a=1.,rot=0.,sky=None):
    n=V.shape[0]; m=petalmask(n,5,rot); rgb=gscol(V,m,(0,0,0)); al=(m*255*a).astype(np.uint8); p=Image.fromarray(rgb).convert('RGBA'); p.putalpha(Image.fromarray(al)); p=p.resize((int(size*Q),int(size*Q)),Image.LANCZOS); im.paste(p,(int((cx-size/2)*Q),int((cy-size/2)*Q)),p)
def minif(d,x,y,r,a,col=(246,240,226),ctr=GOLD,rot=0.):
    for k in range(5): an=rot+k*2*np.pi/5; pts=[(x+np.cos(an+q*.55)*r*q2,y+np.sin(an+q*.55)*r*q2) for q,q2 in ((-1,.35),(-.7,.85),(0,1.),(.7,.85),(1,.35))]; pg(d,[(x,y)]+pts,col,a)
    dot(d,x,y,r*.22,ctr,a)
def sc_flower(t):
    c=[cue('fl',i) for i in range(7)]; a=ramp(t,c[0]-.5,c[0]+.4); out=1-ramp(t,cue('f1',0)-1.2,cue('f1',0)-.5)
    if t<c[3]-.3:
        im=Image.new('RGB',(W*Q,H*Q),(10,12,20)); d=D(im); s0=1-ramp(t,c[1]-.6,c[1])
        br=.6+.4*np.sin(t*1.7)
        if s0>.02:
            for rad,al in ((90,.08),(50,.16),(26,.36),(10,1.)): dot(d,W/2,H/2,rad*br,(255,244,214),al*s0*a)
            tx(d,W/2,H/2+120,'being it',26,(170,178,190),s0*ramp(t,c[0]+3.,c[0]+3.8),'ma')
        s1=win(t,c[1]-.3,c[2]-.3,.6)
        if s1>.02:
            st=ramp(t,c[1],c[1]+4.); r=np.random.default_rng(3)
            for k in range(160): an=r.uniform(0,6.283); rr=r.uniform(10,60)+st*r.uniform(80,420); x=300+np.cos(an)*rr*.9; y=300+np.sin(an)*rr*.6; dot(d,x,y,r.uniform(.8,2.4),(255,226,170) if k%5 else (255,160,90),s1*(1-.6*st))
            tx(d,300,150,'stars',22,(170,178,190),s1*ramp(t,c[1]+.4,c[1]+1.2),'ma')
            cl=ramp(t,c[1]+3.,c[1]+7.); n=2**int(min(5,cl*6))
            for k in range(n): an=k*2.39996; rr=8*np.sqrt(k)*2.2; dot(d,640+np.cos(an)*rr,330+np.sin(an)*rr,7,(120,200,170),s1*cl); ln(d,[(640+np.cos(an)*rr-5,330+np.sin(an)*rr),(640+np.cos(an)*rr+5,330+np.sin(an)*rr)],(20,60,50),s1*cl*.5,1)
            tx(d,640,190,'cells',22,(170,178,190),s1*ramp(t,c[1]+3.,c[1]+3.8),'ma')
            fw=ramp(t,c[1]+6.,CE('fl',1)+.2); nb=int(60*fw)
            for k in range(nb):
                life=min(1.,(fw*60-k)/6.); x=880+(k%10)*34; y=200+(k//10)*48; bl=np.sin(np.pi*min(1.,life))
                minif(d,x,y,13*bl,s1*bl*.9,rot=k*.7)
                if life>=1: spark(d,x,y,3.,s1*.9)
            tx(d,1040,150,'ten thousand flowers',22,(170,178,190),s1*ramp(t,c[1]+6.,c[1]+6.8),'ma')
        s2=ramp(t,c[2]-.3,c[2]+.5)
        if s2>.02:
            n=int(260*ramp(t,c[2]-.3,c[2]+5.)); cx,cy=640,320
            for k in range(n):
                an=k*2.39996; rr=5.6*np.sqrt(k); x=cx+np.cos(an)*rr; y=cy+np.sin(an)*rr; spark(d,x,y,2.6+1.2*(k==n-1),s2)
            if n>0:
                an=n*2.39996; rr=5.6*np.sqrt(n); x=cx+np.cos(an)*rr; y=cy+np.sin(an)*rr; ph=(t*1.4)%1
                ln(d,[(x,y),(x+20*np.cos(an+.5),y+20*np.sin(an+.5))],GOLD,s2*(1-ph),2); ln(d,[(x,y),(x+20*np.cos(an-.5),y+20*np.sin(an-.5))],(170,178,190),s2*(1-ph)*.6,2)
            tab(d,44,54,'every moment of becoming, a small decision',26,s2*ramp(t,c[2]+1.,c[2]+1.8),INK); tab(d,44,104,'created and discovered, all the way down',22,s2*ramp(t,CE('fl',2)-3.,CE('fl',2)-2.2),SOFT); tab(d,W-44,560,'after A. N. Whitehead, Process and Reality, 1929',19,s2*ramp(t,c[2]+1.,c[2]+1.8),SOFT,anchor='rd')
        if a<.99: d.rectangle([0,0,W*Q,H*Q],fill=(0,0,0,A_(1-a)))
        return fin(im)
    if t<c[4]-.3:
        im=Image.new('RGB',(W*Q,H*Q),(150,186,222)); d=D(im); k=win(t,c[3]-.3,c[4]-.3,.6); split=ramp(t,c[3]+5.,c[3]+6.5)
        sky=Image.new('RGB',(W*Q,H*Q)); a_=np.zeros((H*Q,W*Q,3),np.float32); yy=np.linspace(0,1,H*Q)[:,None]; a_[:]=np.array([120,160,210],np.float32); a_+= (yy*np.array([90,70,30],np.float32))[:,:,None].transpose(0,2,1)[:,:,0][:,:,None] if False else 0
        if split<1:
            fi=int(np.clip(ramp(t,c[3]-.2,c[3]+5.)*(len(GSG)-1),0,len(GSG)-1)); gsflower(im,GSG[fi],W/2,H/2-10,lerp(560,180,ez(split)),k*(1-split*.0),rot=t*.03)
        if split>0:
            for i in range(12): x=140+(i%6)*200; y=170+(i//6)*240; g=ramp(t,c[3]+5.+i*.15,c[3]+6.+i*.15); gsflower(im,GSM[i],x,y,190,k*g,rot=i*.4+t*.02)
        d=D(im); tab(d,44,54,'from two simple rules',28,k*ramp(t,c[3]+.6,c[3]+1.4),INK); tab(d,W-44,560,'after Alan Turing, 1952 · the patterns: our own simulation',19,k,SOFT,anchor='rd')
        tab(d,44,54 if split<.5 else 54,'why these forms?',30,k*ramp(t,CE('fl',3)-4.6,CE('fl',3)-3.8),INK,RG)
        return fin(im)
    global _OK
    if _OK is None: _OK=Image.open(S+'/okeeffe.jpg').convert('RGB')
    if t<c[5]-.3:
        k=win(t,c[4]-.3,c[5]-.3,.6); im=Image.new('RGB',(W*Q,H*Q),(28,28,32)); d=D(im); z=1+.10*ramp(t,c[4]-.3,c[5]); h=int(560*z); w=int(h*_OK.width/_OK.height); x=int(360-w/2+ (1-z)*40); y=int(H/2-h/2)
        sh=Image.new('RGBA',im.size,(0,0,0,0)); ImageDraw.Draw(sh).rectangle([(x+8)*Q,(y+14)*Q,(x+w+20)*Q,(y+h+26)*Q],fill=(0,0,0,int(170*k))); im.paste(sh,(0,0),sh.filter(ImageFilter.GaussianBlur(18))); d=D(im)
        d.rectangle([(x-14)*Q,(y-14)*Q,(x+w+14)*Q,(y+h+14)*Q],fill=(196,176,140,A_(k))); im.paste(_OK.resize((w*Q,h*Q),Image.LANCZOS),(x*Q,y*Q),Image.new('L',(w*Q,h*Q),A_(k))); d=D(im)
        q1=ramp(t,c[4]+2.4,c[4]+3.4); tx(d,700,170,OKQ,30,PALE,k*q1,'la',IT); ln(d,[(700,400),(820,400)],GOLD,k*q1,2.5); tx(d,700,414,OKSRC,18,(170,178,190),k*q1,'la')
        tx(d,700,470,OKCRED,17,(150,156,166),k*ramp(t,c[4]+.6,c[4]+1.4),'la')
        return fin(im)
    im=Image.new('RGB',(W*Q,H*Q),(28,28,32)); d=D(im); k=ramp(t,c[5]-.3,c[5]+.3)*out; turn=ez(ramp(t,c[5]+.2,c[5]+2.4))
    if turn<1:
        h=616; w=int(h*_OK.width/_OK.height); sx=abs(np.cos(np.pi*turn)); ww=max(2,int(w*sx)); x=int(360-ww/2); y=int(H/2-h/2)
        if turn<.5: im.paste(_OK.resize((ww*Q,h*Q),Image.LANCZOS),(x*Q,y*Q))
        else: d.rectangle([x*Q,y*Q,(x+ww)*Q,(y+h)*Q],fill=(150,120,84)); d.rectangle([(x+10*sx)*Q,(y+10)*Q,(x+ww-10*sx)*Q,(y+h-10)*Q],outline=(110,84,56),width=int(8*Q))
        d=D(im)
    else:
        for rad,al in ((300,.06),(180,.10),(90,.2)): dot(d,360,H/2,rad,(246,244,236),al*k)
        gsflower(im,GSM[0],360,H/2,260,k); d=D(im)
        g=ramp(t,c[5]+2.6,c[5]+3.6); x=930; kid(d,x,520,260,(60,104,204),k*g); spark(d,x,520-260*.88,7,k*g*.0)
        for rr in (0,1): dot(d,x-26+52*rr,520-260*.90,7,(250,246,238),k*g); dot(d,x-26+52*rr-3,520-260*.90,3.5,(20,24,30),k*g)
        e=ramp(t,c[5]+4.,c[5]+5.); n=int(14*e)
        for j in range(n): u=j/14.; px=lerp(500,840,u); py=H/2-20*np.sin(np.pi*u)+6*np.sin(t*3+j); spark(d,px,py,2.6,k*e*(.4+.6*np.sin(t*2-j*.5)**2))
        tab(d,44,54,'here you are, seeing it',28,k*ramp(t,c[5]+2.8,c[5]+3.6)*(1-ramp(t,c[6]-.5,c[6])),INK); tab(d,44,104,'it could not know itself without you',24,k*ramp(t,CE('fl',5)-2.4,CE('fl',5)-1.6)*(1-ramp(t,c[6]-.5,c[6])),WARM)
        s6=ramp(t,c[6]-.2,c[6]+.6)
        if s6>.02:
            r1=ramp(t,CE('fl',6)-4.6,CE('fl',6)-3.6); r2=ramp(t,CE('fl',6)-2.4,CE('fl',6)-1.4)
            arrow(d,(520,250),(800,250),WARM,k*s6*r1,4,r1); tab(d,520,190,'you are real because it is',24,k*s6*r1,WARM); arrow(d,(800,470),(520,470),VIR,k*s6*r2,4,r2); tab(d,520,494,'it is real because you see it',24,k*s6*r2,VIR)
            tab(d,44,54,'“'+SAGQ+'”',26,k*s6*ramp(t,c[6]+.6,c[6]+1.4),INK); tab(d,44,104,SAGSRC,18,k*s6*ramp(t,c[6]+.6,c[6]+1.4),SOFT)
    if out<.99: d.rectangle([0,0,W*Q,H*Q],fill=(0,0,0,A_(1-out)))
    return fin(im)
