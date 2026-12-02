import os, sys, textwrap, glob
from PIL import Image, ImageDraw, ImageFont, ImageFilter
FPS=12; W,H=1280,720; OUT='out4'; os.makedirs(OUT,exist_ok=True)
def F(s):
    for d in ('fr6','fr5','fr4','fr3','fr'):
        f=sorted(glob.glob(f'{d}/{s}/*.jpg'))
        if f: return f
    return []
s1,s2,s3,s4,s4b,s5,n1,n2,n3,m1,m2,m3,m4,m5,p1,p2,p3=[F(k) for k in ('s1','s2','s3','s4','s4b','s5','n1','n2','n3','m1','m2','m3','m4','m5','p1','p2','p3')]
sec=lambda n: int(round(n*FPS))
def cut(src,a,b,kind='full'):
    r=[(f,kind) for f in src[sec(a):sec(b)]]; assert len(r)==sec(b)-sec(a),(a,b,len(r)); return r
T=[]
T+=cut(s1,0,7)+cut(s1,9.5,16.5)                   # court, clock
T+=cut(n1,1,15)                                   # Newton
T+=cut(s2,0,10)                                   # single vision
T+=cut(m4,1,6)+cut(m1,7.5,12.5)+cut(m4,8,13)+cut(m2,1.5,6.5)   # coast, Borges, heavens, deep map: 20 s
T+=cut(s3,3,11)+cut(s3,13,17)+cut(s3,22,24)+cut(s3,28,30)       # edges, 16 s
T+=cut(m5,0.5,7.5)                                # no group can hold the map
T+=cut(p1,0.25,10.25)                             # deeper past, wider future
T+=cut(p3,0.25,12.25,'card')                      # a network of labs
T+=cut(s4,0,2)+cut(s4,5,9)+cut(s4,17,21)          # tunnel, LUCA, mirrors
T+=cut(p1,10.5,17)+cut(p2,0.25,5.25)+cut(p2,5.75,9.75)+cut(m3,1,5.5)+cut(m3,7,11)   # strange loop, Theseus, snowflake, vortex, double pendulum: 24 s
T+=cut(n2,6.5,15.5)                               # squiggle
T+=cut(s5,0,12)+cut(s5,21,31)+cut(s5,36,43)       # child, walks, stream
print('picture frames',len(T),'=',len(T)/FPS,'s')
N=[(0,"This is a museum. It has no building. It opens in a browser, and you can walk around."),
 (7,"I'm Alexander Sabine. I made it to ask one question: what is worth teaching, right now?"),
 (14,"This is William Blake's Newton. Behind him the rock is covered in living colour, and he is not looking at it. Blake does not ask him to put down the compasses. He asks him to look up."),
 (28,"In 2026 we are all Newton. Machines draw maps faster than we can check them. So the skill is to use a model, and notice that it is one."),
 (38,"How long is a coastline? It depends on your ruler."),
 (43,"A map as detailed as the land would be as big as the land."),
 (48,"Two machines for the heavens, drawing the same sky."),
 (53,"One place, in layers, with room for yours."),
 (58,"Each circle is a map, made from where someone started. Laid over each other, nothing can surprise you. Pulled apart, nothing meets. Learning happens where the edges meet."),
 (74,"No single group can hold the whole map."),
 (81,"Everyone arrives carrying a history. Bring more histories into the conversation, and what can happen next grows wider. I call that widening the relational light cone."),
 (91,"So picture not one museum but a network: a lab, a classroom, a studio, a field station, each built by the people who know it, and joined by tunnels. Learning at the frontier, distributed."),
 (103,"This one already has a neighbour: a lab about how chemistry became life, with a small cell called LUCA for a guide."),
 (113,"And it has to be alive."),(115,"A camera looking at its own screen."),(119.5,"A ship rebuilt plank by plank. Is it the same ship?"),(124.5,"A snowflake with an endless edge."),(128.5,"A vortex you can spin up."),(133,"Two pendulums that will not agree."),
 (137,"None of this is delivered to you. The museum makes a mark, and you turn it into something. Co-created, and co-discovered."),
 (146,"Why now? Because answers are becoming free. A machine hands you one in a second. But learning was never just moving a fact from A to B."),
 (158,"Knowledge lived has to be walked: through art, culture and drama, the telling and retelling of the human, and more than human, story."),
 (168,"A story to imagine forward, together. Meet at the edges, with equanimity. And bring someone with you."),
 (175,None)]
# split each block into sentences, timed by word count
import re
cues=[]
for (t0,txt),(t1,_) in zip(N,N[1:]):
    if not txt: continue
    parts=re.findall(r'[^.?!]+[.?!]+[”"]?\s*',txt); parts=[p.strip() for p in parts if p.strip()]
    merged=[]
    for p in parts:
        if merged and len(merged[-1].split())<5: merged[-1]+=' '+p
        else: merged.append(p)
    tot=sum(len(p.split()) for p in merged); t=t0; span=(t1-t0)-0.4
    for p in merged:
        d=span*len(p.split())/tot; cues.append((t,t+d,p)); t+=d
def ts(x): h=int(x//3600); m=int(x%3600//60); s=x%60; return f"{h:02d}:{m:02d}:{int(s):02d},{int(round((s-int(s))*1000)):03d}"
open('narration4.srt','w').write(''.join(f"{i+1}\n{ts(a)} --> {ts(b)}\n{p}\n\n" for i,(a,b,p) in enumerate(cues)))
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf',33); small=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf',22); big=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf',64)
band=Image.new('RGBA',(W,190),(0,0,0,0)); bd=ImageDraw.Draw(band)
for y in range(190): bd.line([(0,y),(W,y)],fill=(10,12,18,int(215*min(1,y/90))))
def caption(im,text):
    im.paste(band,(0,H-190),band); d=ImageDraw.Draw(im); lines=textwrap.wrap(text,width=72)[:3]; y=H-34-len(lines)*42
    for ln in lines:
        w=d.textlength(ln,font=font); d.text(((W-w)/2+2,y+2),ln,font=font,fill=(0,0,0)); d.text(((W-w)/2,y),ln,font=font,fill=(246,240,224)); y+=42
def card(path):
    c=Image.new('RGB',(W,H),(18,22,31)); im=Image.open(path).convert('RGB').resize((880,550),Image.LANCZOS); c.paste(im,((W-880)//2,8)); return c
total=180*FPS; only=sys.argv[1:] 
for i in range(total):
    t=i/FPS
    if i<len(T):
        path,kind=T[i]; im=card(path) if kind=='card' else Image.open(path).convert('RGB')
        if im.size!=(W,H): im=im.resize((W,H),Image.LANCZOS)
    else:
        im=Image.new('RGB',(W,H),(243,236,217)); d=ImageDraw.Draw(im)
        for k,(txt,f,col,y) in enumerate([('Blake, read twice   ·   a lab of origins',big,(28,34,51),250),('two museums and a tunnel',font,(138,103,26),350),('Alexander Sabine, 2026',small,(90,96,112),430),('Picture cut for narration. The words are a draft; no voice has been recorded.',small,(150,150,150),640)]):
            w=d.textlength(txt,font=f); d.text(((W-w)/2,y),txt,font=f,fill=col)
    cue=[c for c in cues if c[0]<=t<c[1]]
    if cue: caption(im,cue[0][2])
    if t<1: im=Image.blend(Image.new('RGB',(W,H),(0,0,0)),im,t)
    if t>179: im=Image.blend(im,Image.new('RGB',(W,H),(0,0,0)),min(1,t-179))
    im.save(f'{OUT}/{i:05d}.jpg',quality=92)
print('written',total,'cues',len(cues))
