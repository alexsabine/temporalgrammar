# One deterministic pipeline: the numbers first, then pictures drawn from those numbers on Blake's print.
import numpy as np, json
from PIL import Image, ImageDraw, ImageFont, ImageFilter
P='/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/images/8.webp'; FD='/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/scratchpad/clips/package/files/'
IT=lambda s: ImageFont.truetype(FD+'im-fell-english-latin-400-italic.woff',s); RG=lambda s: ImageFont.truetype(FD+'im-fell-english-latin-400-normal.woff',s)
W,H=1280,720; src=Image.open(P).convert('RGB'); R=(0,18,1106,622.1); k=W/R[2]
base=src.transform((W,H),Image.EXTENT,(R[0],R[1],R[0]+R[2],R[1]+R[3]),Image.BICUBIC)
pt=lambda x,y: ((x-R[0])*k,(y-R[1])*k)
LH=pt(118,372); RH=pt(990,378); HEART=pt(566,512); HEAD=pt(566,300)
INK=(20,32,42); PAPER=(255,253,248); GOLD=(224,174,53); VIR=(13,122,112); WARM=(214,92,52); BLUE=(52,98,196)
# ---- the numbers (seed fixed) ----
rng=np.random.default_rng(1802); T=46; world=np.cumsum(rng.normal(0,1,T)); seen=world+rng.normal(0,1,T)
def follow(K):
    m=np.zeros(T); c=0.
    for t in range(T): c=c+K*(seen[t]-c); m[t]=c
    return m
CASES={'heavy':dict(K=.08,title='Too heavy on the past',line='He sees what he expects. The world moves on without him.',verb='falls behind'),
       'light':dict(K=.97,title='Too light on the past',line='Anything might be out there. Every flicker is followed.',verb='chases every flicker'),
       'balance':dict(K=.618,title='Balance',line='A little more than half to what arrives. A little less than half to what he carries.',verb='keeps pace')}
for n,c in CASES.items():
    m=follow(c['K']); c['m']=m; c['cone']=c['K']/(1-c['K']); c['err']=float(np.mean((m[:-1]-world[1:])**2)); c['path']=float(np.abs(np.diff(m)).sum()/np.abs(np.diff(world)).sum())
json.dump({n:{q:(v if not isinstance(v,np.ndarray) else None) for q,v in c.items()} for n,c in CASES.items()},open('storyboard/numbers.json','w'),indent=1)
def text(d,xy,s,f,fill=INK,anchor='la',pad=0,bg=None):
    if bg:
        b=d.textbbox(xy,s,font=f,anchor=anchor); d.rectangle([b[0]-pad,b[1]-pad,b[2]+pad,b[3]+pad],fill=bg)
    d.text(xy,s,font=f,fill=fill,anchor=anchor)
def glow(im,xy,r,col,a):
    g=Image.new('RGBA',im.size,(0,0,0,0)); d=ImageDraw.Draw(g); d.ellipse([xy[0]-r,xy[1]-r,xy[0]+r,xy[1]+r],fill=col+(int(255*a),)); return Image.alpha_composite(im,g.filter(ImageFilter.GaussianBlur(r*.45)))
def cone_light(im,half,flood=0.):          # the light behind him is the cone of what could happen next
    yy,xx=np.mgrid[0:H,0:W]; ang=np.arctan2(xx-HEART[0],-(yy-HEART[1])); inside=np.clip((half-np.abs(ang))/.10,0,1); up=np.clip((HEART[1]-yy)/60,0,1)
    keep=np.maximum(inside*up,np.clip((yy-HEART[1]+140)/200,0,1))                      # below his arms the picture is left alone
    a=np.asarray(im.convert('RGB'),float); dim=a*(.38+.62*keep[:,:,None]); out=dim+(255-dim)*flood*(up*.85)[:,:,None]
    return Image.fromarray(np.clip(out,0,255).astype(np.uint8)).convert('RGBA')
def bowl(d,halfw,depth,col,wd=5):          # the vessel hung between his hands
    cx=HEART[0]; rim=(LH[1]+RH[1])/2-6; xs=np.linspace(cx-halfw,cx+halfw,120); ys=rim+depth*(1-((xs-cx)/halfw)**2)
    d.line(list(zip(xs,ys)),fill=col+(235,),width=wd,joint='curve'); return (cx,rim+depth)
def inset(im,c,x0,y0,w,h,label):
    d=ImageDraw.Draw(im,'RGBA'); d.rectangle([x0,y0,x0+w,y0+h],fill=PAPER+(238,),outline=(217,207,174,255),width=2)
    lo,hi=min(world.min(),seen.min())-1,max(world.max(),seen.max())+1; X=lambda t: x0+22+t/(T-1)*(w-44); Y=lambda v: y0+h-26-(v-lo)/(hi-lo)*(h-66)
    d.line([(X(t),Y(world[t])) for t in range(T)],fill=GOLD+(255,),width=5,joint='curve'); d.line([(X(t),Y(c['m'][t])) for t in range(T)],fill=VIR+(255,),width=5,joint='curve')
    text(d,(x0+18,y0+10),'the world',IT(24),fill=(170,120,10)); text(d,(x0+w-18,y0+10),'him: '+label,IT(24),fill=VIR,anchor='ra')
def frame(n):
    c=CASES[n]; K=c['K']
    half={'heavy':.10,'light':3.2,'balance':.62}[n]; flood={'heavy':0,'light':.55,'balance':0}[n]
    im=cone_light(base,half,flood); d=ImageDraw.Draw(im,'RGBA')
    d.line([LH,RH],fill=PAPER+(150,),width=2)                                             # the line between what he carries and what arrives
    hw,dp={'heavy':(70,230),'light':(430,26),'balance':(430,150)}[n]; bot=bowl(d,hw,dp,PAPER)
    pos=(LH[0]+(RH[0]-LH[0])*(.5+ (K-.5)*.55),bot[1]-14)
    im=glow(im,LH,46,WARM,.75); im=glow(im,RH,46,BLUE,.75); im=glow(im,pos,26,GOLD,.95); d=ImageDraw.Draw(im,'RGBA')
    text(d,(LH[0]-6,LH[1]-64),'all he has been',IT(30),fill=PAPER,bg=INK+(150,),pad=6); text(d,(RH[0]+6,RH[1]-64),'what is arriving',IT(30),fill=PAPER,anchor='ra',bg=INK+(150,),pad=6)
    text(d,(40,34),c['title'],RG(50),fill=PAPER,bg=INK+(165,),pad=10)
    text(d,(40,104),f"keeps {1-K:.2f}   ·   gives {K:.2f}",IT(30),fill=PAPER,bg=INK+(150,),pad=8)
    inset(im,c,W-470,H-250,440,220,c['verb'])
    text(d,(40,H-60),c['line'],IT(31),fill=PAPER,bg=INK+(170,),pad=10)
    im.convert('RGB').save(f'storyboard/{n}.jpg',quality=92); return im.convert('RGB')
def opening():
    im=base.convert('RGBA'); im=glow(im,LH,54,WARM,.8); im=glow(im,RH,54,BLUE,.8); im=glow(im,HEART,30,GOLD,.9); d=ImageDraw.Draw(im,'RGBA'); d.line([LH,HEART,RH],fill=PAPER+(170,),width=3)
    text(d,(LH[0]-6,LH[1]-64),'all he has been',IT(32),fill=PAPER,bg=INK+(150,),pad=6); text(d,(RH[0]+6,RH[1]-64),'what is arriving',IT(32),fill=PAPER,anchor='ra',bg=INK+(150,),pad=6)
    text(d,(HEART[0],HEART[1]+44),'where he stands now',IT(30),fill=PAPER,anchor='ma',bg=INK+(150,),pad=6)
    text(d,(40,H-60),'Each moment, he has to decide how far to lean.',IT(33),fill=PAPER,bg=INK+(170,),pad=10); im.convert('RGB').save('storyboard/opening.jpg',quality=92); return im.convert('RGB')
def two():
    s=.5; a=base.resize((int(W*s),int(H*s))); b=a.transpose(Image.FLIP_LEFT_RIGHT); im=Image.new('RGB',(W,H),PAPER); im.paste(a,(0,150)); im.paste(b,(W//2,150)); im=im.convert('RGBA')
    A=(HEART[0]*s,150+HEART[1]*s); B=(W-HEART[0]*s,150+HEART[1]*s); meet=(A[0]+(B[0]-A[0])*.382,A[1])
    for q,col in ((A,WARM),(B,BLUE)): im=glow(im,q,26,col,.9)
    im=glow(im,meet,24,GOLD,.95); d=ImageDraw.Draw(im,'RGBA'); d.line([A,B],fill=INK+(160,),width=2)
    text(d,(W/2,40),'Two who meet',RG(50),anchor='ma'); text(d,(W/2,100),'one gives a little less, one a little more: they meet, and each is still himself',IT(30),anchor='ma')
    text(d,(A[0],A[1]+36),'moves 0.38 of the way',IT(27),anchor='ma',fill=PAPER,bg=INK+(150,),pad=6); text(d,(B[0],B[1]+36),'moves 0.62 of the way',IT(27),anchor='ma',fill=PAPER,bg=INK+(150,),pad=6)
    im.convert('RGB').save('storyboard/two.jpg',quality=92); return im.convert('RGB')
fr=[opening(),frame('heavy'),frame('light'),frame('balance'),two()]
o=Image.new('RGB',(W*3//2+20,H+H//2+30),'white')
for i,f in enumerate(fr[:3]): o.paste(f.resize((W//2,H//2)),(i*(W//2+10),0))
for i,f in enumerate(fr[3:]): o.paste(f.resize((W//2,H//2)),(i*(W//2+10),H//2+10))
o.save('storyboard/sheet.jpg',quality=90)
for n,c in CASES.items(): print(n,'K',c['K'],'cone',round(c['cone'],3),'err',round(c['err'],2),'path',round(c['path'],2))
