
# ================= chapters: order, cards, summaries, and the new scenes =================
ORDER=[c_['id'] for c_ in N_]
def nx(sec):
    i=ORDER.index(sec); return TOTAL if i+1>=len(ORDER) else cue(ORDER[i+1],0)
CHS=[(1,'In and out','Why can you not see the whole\nwhile you are inside it?'),(2,'The lid','What is a memory?'),(3,'The same day','What if you only ever\nrehearsed yesterday?'),(4,'The night','Why are dreams so strange?'),(5,'Still you?','Are you the same person you were?'),(6,'The others','Who made the pieces?'),(7,'Why these forms?','Why is anything beautiful?'),(8,'Drift','What happens when a whole group\nchanges at once?')]
WORDN=['one','two','three','four','five','six','seven','eight']
import textwrap as _tw
def sc_co(t):
    c0=cue('co',0); im,v=photo(1.0,.5,.5); d=D(im); a=ramp(t,c0-.5,c0+.4); d.rectangle([0,0,W*Q,H*Q],fill=(10,12,18,A_(.55*a)))
    tx(d,W/2,230,'Here is a question that sounds simple.',26,PALE,a*ramp(t,c0+.3,c0+1.1),'ma'); tx(d,W/2,290,'Can you ever see yourself\nfrom outside?',52,(255,252,240),a*ramp(t,c0+2.4,c0+3.4),'ma',RG)
    e=ramp(t,nx('co')-.9,nx('co')-.3)
    if e>.01: d.rectangle([0,0,W*Q,H*Q],fill=PAPER+(A_(e),))
    f=1-ramp(t,c0-.6,c0+.2)
    if f>.01: d.rectangle([0,0,W*Q,H*Q],fill=PAPER+(A_(f),))
    return fin(im)
def sc_co2(t):
    im=canvas(); d=D(im); c0=cue('co2',0); a=ramp(t,c0-.4,c0+.4)*(1-ramp(t,nx('co2')-.8,nx('co2')-.3)); e=CE('co2',0)
    tx(d,W/2,60,'Eight chapters',40,INK,a,'ma',RG); ln(d,[(W/2-120,116),(W/2+120,116)],GOLD,a,2.4)
    for i,(n,ti,q) in enumerate(CHS):
        g=ramp(t,c0+8.+i*.9,c0+8.8+i*.9); y=150+i*54; tx(d,250,y,str(n),30,DGOLD,a*g,'ra',RG); tx(d,280,y+2,ti,28,INK,a*g,'la',RG); tx(d,620,y+8,q.replace('\n',' '),21,SOFT,a*g,'la')
    return fin(im)
def sc_card(t):
    own=next(s for s in ('ch1','ch2','ch3','ch4','ch5','ch6','ch7','ch8') if cue(s,0)-.6<=t<nx(s)); n=int(own[2]); _,ti,q=CHS[n-1]; c0=cue(own,0)
    im=canvas(); d=D(im); a=ramp(t,c0-.5,c0+.3)*(1-ramp(t,nx(own)-.7,nx(own)-.2))
    tx(d,170,170,str(n),190,GOLD,a,'ma',RG); tx(d,320,196,'Chapter '+WORDN[n-1],22,DGOLD,a,'la'); tx(d,320,232,ti,64,INK,a*ramp(t,c0+.2,c0+1.),'la',RG)
    ln(d,[(322,330),(322+260*ramp(t,c0+.6,c0+1.8),330)],GOLD,a,2.4); tx(d,320,352,q,32,SOFT,a*ramp(t,CE(own,0)-3.4,CE(own,0)-2.6),'la')
    for i in range(8): x=W/2-140+i*40; (dot(d,x,600,6,GOLD,a) if i<n else ring(d,x,600,6,HAIR,a,1.6))
    return fin(im)
def sc_nut(t):
    own=next(s for s in ('ns1','ns2','ns3','ns4','ns5','ns6','ns7','ns8') if cue(s,0)-.6<=t<nx(s)); c0=cue(own,0); txts=dict((c_['id'],c_['text']) for c_ in N_)[own]
    im=Image.new('RGB',(W*Q,H*Q),(247,241,226)); d=D(im); a=ramp(t,c0-.5,c0+.3)*(1-ramp(t,nx(own)-.7,nx(own)-.2))
    tx(d,120,96,'In a nutshell',24,DGOLD,a,'la'); ln(d,[(122,132),(300,132)],GOLD,a,2)
    body=txts[0].replace('So, in a nutshell. ','')
    sents=re.split(r'(?<=[.?!])\s+',body); y=170; nwords=len(body.split()); dur=CE(own,0)-c0-.8; wcount=0
    for s_ in sents:
        g=ramp(t,c0+.9+dur*(wcount/nwords),c0+1.6+dur*(wcount/nwords)); wcount+=len(s_.split())
        for line in _tw.wrap(s_,46): tx(d,120,y,line,34,INK,a*g,'la',RG); y+=48
        y+=10
    if len(txts)>1:
        g=ramp(t,cue(own,1)-.2,cue(own,1)+.6); yb=max(y+30,470); arrow(d,(120,yb+20),(170,yb+20),WARM,a*g,3)
        for k,line in enumerate(_tw.wrap(txts[1],60)): tx(d,186,yb+4+k*34,line,25,WARM,a*g,'la')
    return fin(im)
def sc_gd(t):
    im=canvas(); d=D(im); c=[cue('gd',i) for i in range(2)]; a=ramp(t,c[0]-.4,c[0]+.4)*(1-ramp(t,nx('gd')-.8,nx('gd')-.3)); per=1.8; k=int(max(0,t-c[0]-1.)//per); f=(max(0,t-c[0]-1.)%per)/per
    x0,y0,w0,h0=300,160,300,300; rect(d,x0+8,y0+10,x0+w0+8,y0+h0+10,(60,50,30),a*.18,4); rect(d,x0,y0,x0+w0,y0+h0,PAPER,a,4,HAIR,2); rect(d,x0,y0,x0+w0,y0+76,(196,58,48),a,4)
    tx(d,x0+w0/2,y0+20,'FEBRUARY',30,(255,250,240),a,'ma',RG); tx(d,x0+w0/2,y0+96,'2',150,INK,a,'ma',RG)
    if f<.35:
        u=f/.35; pg(d,[(x0,y0+76+(h0-76)*0),(x0+w0,y0+76),(x0+w0-u*40,y0+h0-u*190),(x0+u*30,y0+h0-u*160)],(250,247,238),a*(1-u)); 
    tx(d,x0+w0/2,y0+h0+24,'day %d'%(k+1),24,DGOLD,a*ramp(t,c[0]+1.,c[0]+1.6),'ma',NUM)
    cx,cy=840,300; sh=6*np.sin(t*60)*max(0,1-f*5); ring(d,cx+sh,cy,92,INK,a,5); dot(d,cx+sh,cy,86,(250,247,238),a); ln(d,[(cx+sh,cy),(cx+sh,cy-62)],INK,a,5); ln(d,[(cx+sh,cy),(cx+sh+44,cy)],INK,a,4)
    for q in range(12): an=q*np.pi/6; ln(d,[(cx+sh+np.cos(an)*76,cy+np.sin(an)*76),(cx+sh+np.cos(an)*84,cy+np.sin(an)*84)],INK,a,2)
    dot(d,cx-62+sh,cy-92,22,INK,a); dot(d,cx+62+sh,cy-92,22,INK,a); tx(d,cx,cy+118,'6:00',30,INK,a,'ma',NUM)
    g=ramp(t,c[1]-.2,c[1]+.6)
    if g>.02:
        d.rectangle([660*Q,150*Q,1200*Q,470*Q],fill=PAPER+(A_(a*g),)); u=ramp(t,c[1]+.4,CE('gd',1)-1.)
        rect(d,700,200,700+440*min(1,u*1.2),236,VIR,a*g,3); tx(d,700,180,'that one day',22,VIR,a*g,'ls'); rect(d,700,300,700+440*.12,336,WARM,a*g,3); tx(d,700,280,'any other day',22,WARM,a*g,'ls')
        tx(d,700,380,'very good at one day',26,INK,a*g*ramp(t,c[1]+3.,c[1]+3.8),'la',RG)
    tab(d,W-44,560,'Groundhog Day, 1993, directed by Harold Ramis',19,a,SOFT,anchor='rd')
    return fin(im)
def head(d,cx,cy,r,a,awake=True,dimfront=0.):
    pg(d,[(cx-r*.9,cy+r*.7),(cx-r*.55,cy+r*1.35),(cx+r*.2,cy+r*1.35),(cx+r*.35,cy+r*.9)],(214,206,190),a); dot(d,cx,cy,r,(232,226,210),a); ring(d,cx,cy,r,INK,a,2.4)
    if dimfront>0:
        pts=[(cx+r*np.cos(q),cy+r*np.sin(q)) for q in np.linspace(-1.1,.3,20)]+[(cx+r*.25,cy+r*.05),(cx+r*.3,cy-r*.5)]; pg(d,pts,(90,96,110),a*.45*dimfront)
    ex,ey=cx+r*.62,cy-r*.12
    if awake: dot(d,ex,ey,r*.11,(250,250,250),a); dot(d,ex+r*.03,ey,r*.06,INK,a)
    else: ln(d,[(ex-r*.1,ey),(ex+r*.1,ey+r*.02)],INK,a,2.4)
def sc_biz(t):
    c0=cue('w5',1); e0=CE('w5',1); im=canvas(); d=D(im); a=ramp(t,c0-.4,c0+.4)*(1-ramp(t,cue('w5',2)-.8,cue('w5',2)-.3)); L=ramp(t,c0+3.,c0+4.); Rr=ramp(t,c0+11.,c0+12.); fr=ramp(t,e0-9.,e0-7.)
    ln(d,[(W/2,120),(W/2,560)],HAIR,a,2)
    head(d,250,330,100,a*L,True); wx=520
    pg(d,[(wx-50,420),(wx+90,420),(wx+90,300),(wx-50,300)],(214,232,226),a*L); pg(d,[(wx-50,420),(wx+90,420),(wx+90,380),(wx-50,380)],SAND,a*L); pg(d,[(wx-50,380),(wx+90,380),(wx+90,350),(wx-50,350)],SEA,a*L)
    ok=ez(ramp(t,c0+5.5,c0+9.)); gx,gy=230,300; tilt=lerp(-.6,0,ok); ln(d,[(gx-46*np.cos(tilt),gy-46*np.sin(tilt)),(gx+46*np.cos(tilt),gy+46*np.sin(tilt))],SEA,a*L,8); tx(d,gx,gy+26,'its guess',16,SOFT,a*L,'ma')
    for j in range(5): u=((t*.8+j*.2)%1); x=lerp(wx-60,330,u); dot(d,x,330+(j-2)*8,4,GOLD,a*L*ramp(t,c0+5.,c0+5.6))
    tab(d,60,130,'awake: the world corrects you',22,a*L,VIR)
    head(d,W/2+250,330,100,a*Rr,False,dimfront=fr); r=np.random.default_rng(int((t-c0)*1.3)); pts=[(W/2+200+r.uniform(-60,40),280+r.uniform(-30,70)) for _ in range(7)]
    if Rr>0: thread(d,pts,1.,GOLD,a*Rr*.8,2.4); [spark(d,x,y,4.5,a*Rr) for x,y in pts]
    tab(d,W/2+20,130,'asleep: very little does',22,a*Rr,WARM); tab(d,W/2+20,500,'parts of the frontal lobes, which help us check and judge: quieter',18,a*fr,SOFT)
    tab(d,W-44,560,'one theory: Hobson & Friston, 2012 · REM sleep scans: Maquet et al., 1996; Braun et al., 1997',17,a*ramp(t,c0+1.,c0+1.8),SOFT,anchor='rd')
    return fin(im)
PLK=None
def sc_th(t):
    global PLK
    c=[cue('th',i) for i in range(2)]; im=canvas(); d=D(im); a=ramp(t,c[0]-.4,c[0]+.4)*(1-ramp(t,nx('th')-.8,nx('th')-.3)); s2=ramp(t,c[1]-.4,c[1]+.4)
    if PLK is None: PLK=np.random.default_rng(6).permutation(60)
    sx=lerp(1.,.62,ez(s2)); ox=lerp(640,380,ez(s2)); cy=340; rep_=int(60*ramp(t,c[0]+4.,c[0]+12.))
    for row in range(5):
        for col in range(12):
            k=row*12+col; y=cy+row*22; inset=row*row*7; x0=ox+(-300+inset+col*(600-2*inset)/12)*sx; x1=ox+(-300+inset+(col+1)*(600-2*inset)/12)*sx
            new=np.where(PLK==k)[0][0]<rep_; rect(d,x0+1,y,x1-1,y+20,(214,170,90) if new else (126,90,58),a,1,INK,1)
    ln(d,[(ox,cy),(ox,cy-230*sx)],INK,a,5); pg(d,[(ox+6,cy-220*sx),(ox+6,cy-40*sx),(ox+170*sx,cy-50*sx)],(240,232,212),a); pg(d,[(ox-6,cy-200*sx),(ox-6,cy-50*sx),(ox-130*sx,cy-60*sx)],(240,232,212),a)
    tx(d,ox,cy+130,'planks replaced: %d of 60'%rep_,22,DGOLD,a*(1-s2),'ma',NUM); tab(d,44,54,'was it still the same ship?',26,a*ramp(t,CE('th',0)-2.6,CE('th',0)-1.8)*(1-s2),INK)
    if s2>.02:
        x=900; kid(d,x,520,300,(60,104,204),a*s2); r=np.random.default_rng(int(t*4))
        for _ in range(50): px=x+r.uniform(-70,70); py=r.uniform(270,515); spark(d,px,py,2.5,a*s2*r.uniform(.3,1))
        ring(d,x,520-300*.88,58,GOLD,a*s2*ramp(t,c[1]+5.,c[1]+5.8),2.4); tab(d,1010,250,'most cortical neurons: as old as you',20,a*s2*ramp(t,c[1]+5.,c[1]+5.8),SOFT)
        tab(d,44,54,'many cells replaced over the years',24,a*s2*ramp(t,c[1]+2.,c[1]+2.8),INK); tab(d,44,104,'and a way of seeing, remade a little every night',22,a*s2*ramp(t,CE('th',1)-3.,CE('th',1)-2.2),SOFT)
    tab(d,W-44,560,'Plutarch, Life of Theseus · Spalding et al., Cell, 2005',19,a,SOFT,anchor='rd')
    return fin(im)
_LG=None
def lgaps():
    global _LG
    if _LG is None: r=np.random.default_rng(12); g=r.gamma(4.,.25,400); _LG=np.cumsum(g)
    return _LG
def sc_ln(t):
    c=[cue('ln',i) for i in range(3)]; im=Image.new('RGB',(W*Q,H*Q),(18,22,34)); d=D(im); a=ramp(t,c[0]-.4,c[0]+.4)*(1-ramp(t,nx('ln')-.8,nx('ln')-.3)); tt=t-c[0]
    B=lgaps(); i=int(np.searchsorted(B,tt)); since=tt-(B[i-1] if i>0 else 0); fl=np.exp(-since*5.)
    for side,x in ((0,430),(1,850)):
        for rad,al in ((150,.06),(90,.12),(50,.25)): dot(d,x,320,rad*(.6+.5*fl),(255,214,130),a*al*(.3+fl))
        rect(d,x-50,230,x+50,410,None,a,6,(170,140,80),4); ln(d,[(x-60,230),(x+60,230)],(170,140,80),a,6); ln(d,[(x,200),(x,230)],(170,140,80),a,3); ring(d,x,192,10,(170,140,80),a,3)
        if side==0: dot(d,x,330,9,(255,190,90),a*.9); dot(d,x,326,5,(255,236,190),a)
        else:
            if fl>.2: dot(d,x,330,9*fl,(255,190,90),a*fl)
            rect(d,x-40,430,x+40,476,(232,224,200),a,2); n=min(14,i)
            for q in range(n): ln(d,[(x-34+q*5,440),(x-34+q*5,466)],INK,a,1.4)
            if since<.3: arrow(d,(x,428),(x,350),GOLD,a*(1-since/.3),2.4)
    tab(d,330,520,'a flame that lasts',22,a*ramp(t,c[0]+4.,c[0]+4.8),VIR); tab(d,760,520,'goes out, and relights from its note',22,a*ramp(t,c[0]+6.5,c[0]+7.3),WARM)
    tab(d,44,54,'watching cannot tell them apart',26,a*ramp(t,c[1]-.2,c[1]+.6),INK)
    s3=ramp(t,c[2]-.2,c[2]+.6)
    if s3>.02:
        ring(d,850,453,52,GOLD,a*s3,2.4); tab(d,44,104,'the note, not the flame',24,a*s3,GOLD); sxp=lerp(-60,W+60,((t-c[2])*.05)%1); pg(d,[(sxp-40,600),(sxp+40,600),(sxp+28,616),(sxp-28,616)],(120,96,60),a*s3); ln(d,[(sxp,600),(sxp,560)],PALE,a*s3,2); pg(d,[(sxp+2,562),(sxp+26,596),(sxp+2,596)],PALE,a*s3)
    note(d,'after the two-lantern book in the hidden library',a*.0)
    return fin(im)
def sc_en(t):
    c=[cue('en',i) for i in range(2)]; u=ramp(t,c[0]-.6,TOTAL); im,v=photo(1.02+.14*ez(u),.80,.44,warm=.55); d=D(im); f=1-ramp(t,c[0]-.6,c[0]+.4)
    if f>.01: d.rectangle([0,0,W*Q,H*Q],fill=PAPER+(A_(f),))
    tab(d,44,60,'can you see yourself from outside?',28,ramp(t,c[0]+.4,c[0]+1.2),INK); tab(d,44,118,'not on your own · others can, and you can do it for them',24,ramp(t,c[0]+3.,c[0]+3.8),WARM)
    tab(d,44,200,'We carry each other through time.',40,ramp(t,c[1]-.2,c[1]+.8),INK,RG); tab(d,44,278,'Photograph and film: Alexander Sabine',19,ramp(t,CE('en',1)+1.,CE('en',1)+2.),SOFT)
    e=ramp(t,TOTAL-2.4,TOTAL-.2)
    if e>.01: d.rectangle([0,0,W*Q,H*Q],fill=PAPER+(A_(e),))
    return fin(im)
SCN={'co':sc_co,'w1':sc_wall1,'w2':sc_beach,'w3':sc_wall2,'co2':sc_co2,'r1':sc_rin,'r2':sc_ron,'h1':sc_house,'p1':sc_puzzle,'q1':sc_second,'gd':sc_gd,'w4':sc_trap,'w5':sc_night,'th':sc_th,'ln':sc_ln,'s1':sc_story,'a1':sc_arch,'c1':sc_built,'k1':sc_cinema,'pl':sc_plato,'k2':sc_cinema,'fl':sc_flower,'l1':sc_loud,'m1':sc_meta,'w6':sc_dawn,'f1':sc_fourth,'en':sc_en}
STARTS=[(cue(s,0),s) for s in ORDER]
def programme(t):
    if t<cue('co',0)-.6: return sc_title(t)
    sec=ORDER[0]
    for st,s in STARTS:
        if t>=st-.5: sec=s
    if sec.startswith('ch'): im=sc_card(t)
    elif sec.startswith('ns'): im=sc_nut(t)
    elif sec=='w5' and cue('w5',1)-.4<=t<cue('w5',2)-.4: im=sc_biz(t)
    else: im=SCN[sec](t)
    ch=None
    for i in range(1,9):
        if cue('ch%d'%i,0)+0.<=t: ch=i
    if ch and not (sec.startswith('ch') or sec.startswith('ns') or sec in ('en','co','co2')):
        dr=ImageDraw.Draw(im,'RGBA'); lab='%d · %s'%(ch,CHS[ch-1][1]); f_=IT(15); bw=dr.textlength(lab,font=f_); dr.rectangle([W-bw-30,8,W-12,32],fill=(255,253,248,170)); dr.text((W-bw-21,11),lab,font=f_,fill=(84,90,94,230))
    return im
'''
