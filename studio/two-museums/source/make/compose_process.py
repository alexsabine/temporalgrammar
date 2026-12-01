import os, sys, textwrap, glob, json, re, wave, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
FPS=12; W,H=1280,720; OUT='out11'; os.makedirs(OUT,exist_ok=True); TTS='../tts'
def F(s):
    for d in ('fr11','fr10','fr9','fr8','fr7','fr6','fr5','fr4','fr3','fr'):
        f=sorted(glob.glob(f'{d}/{s}/*.jpg'))
        if f: return f
    return []
SRC={k:F(k) for k in ('s1','s2','s3','s4','s4b','s5','n1','n2','n3','m1','m2','m3','m4','m5','p1','p2','p3','q1','q2','r1','r2','e1','d1','e2','t1','u1')}
sec=lambda n: int(round(n*FPS))
def cut(src,a,b,kind='full'): return [(f,kind) for f in SRC[src][sec(a):sec(b)]]
GAP=0.5
# key, extra pause after, footage (a list of cuts; stretched or padded to fit the spoken length)
F0={'court':cut('s1',0,13),'clock':cut('s1',13,20),'newton':cut('n1',0.3,16),'single':cut('s2',0,10),'fep':cut('u1',0.5,2.5)+cut('q1',1,3.2)+cut('u1',3.7,13.5),
 'edges1':cut('e1',1,6),'edges2':cut('e1',6,11.5),'edges3':cut('e1',11.5,16),'edges4':cut('e2',1,8.9),
 'sym':cut('q2',0.5,10),'within':cut('m5',0,8),'drift1':cut('d1',1.3,4),'drift2':cut('d1',4,6.2)+cut('d1',8,11),
 'winnicott':cut('n2',6,19),'desire':cut('m2',8,14.5),'network':cut('p3',0.25,12.5,'card'),'luca':cut('s4',0,2.5)+cut('s4',4.5,9.5)+cut('s4',9.5,14.5),
 'lab1':cut('r1',0.5,11),'lab2':cut('r2',7.5,13,'card'),'lab3':cut('t1',7,13,'card'),'lab4':cut('t1',0.5,6.5,'card'),'lab5':cut('s4',17,22),
 'play1':cut('p2',0.25,5.5),'play2':cut('n2',0.5,5.5),'play3':cut('m3',1,5),
 'child':cut('s5',0,13),'walks':cut('s5',21,31),'loop':cut('p1',10.5,17),'end':cut('s3',28.5,35)}
BL=json.load(open(f'{TTS}/blocks11.json')); TXT={k:t for k,t,c in BL}
import wave as _w
_sp=sum(_w.open(f'{TTS}/h_{k}.wav').getnframes()/22050 for k,_,_ in BL); INNER=0.5; _ni=sum(1 for b in BL if b[2]=='i'); _np=len(BL)-_ni
PASS=max(0.5,min(1.4,(175.4-0.6-_sp-_ni*INNER-1.2)/_np)); print('speech',round(_sp,1),'passage gap',round(PASS,2))
EXTRA={'edges4':0.9,'lab1':0.5,'end':0.3}
B=[(k,(INNER if c=='i' else PASS)+EXTRA.get(k,0),F0[k]) for k,_,c in BL]; GAP=0.0
SR=22050; audio=[]; T=[]; cues=[]; t=0.6; audio.append(np.zeros(int(0.6*SR),np.int16)); lead=[('s1',0)]
T+= [SRC['s1'][0]]*0  # placeholder
frames_before=sec(0.6); T=[(SRC['s1'][0],'full')]*frames_before
for key,extra,foot in B:
    w=wave.open(f'{TTS}/h_{key}.wav'); a=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32); _f=int(0.03*SR); a[:_f]*=np.linspace(0,1,_f); a[-_f:]*=np.linspace(1,0,_f); a=a.astype(np.int16); d=len(a)/SR
    span=d+GAP+extra; n=sec(t+span)-len(T)
    # fit footage: sample evenly if a little short or long (never faster than 1.25x, pad by holding the last frame if much too short)
    if len(foot)>=n: idx=[int(i*min(len(foot)/n,1.0)) for i in range(n)]
    else:
        r=len(foot)/n
        idx=[int(i*r) for i in range(n)] if r>0.62 else list(range(len(foot)))+[len(foot)-1]*(n-len(foot))
    T+=[foot[i] for i in idx]
    audio.append(a); audio.append(np.zeros(int((GAP+extra)*SR),np.int16))
    txt=TXT[key].replace('Looka','LUCA').replace('twenty twenty-six','2026').replace('Mister','Mr'); parts=[p.strip() for p in re.findall(r'[^.?!:]+[.?!:]+\s*',txt) if p.strip()]
    merged=[]
    for p in parts:
        if merged and len(merged[-1].split())<4: merged[-1]+=' '+p
        else: merged.append(p)
    tot=sum(len(p.split()) for p in merged); c=t
    for p in merged: dd=d*len(p.split())/tot; cues.append((c,c+dd+0.15,p)); c+=dd
    t+=span
speech_end=t; total=max(180.0,speech_end+2.8); print('speech ends',round(speech_end,1),'film',total)
aud=np.concatenate(audio); aud=np.concatenate([aud,np.zeros(int(total*SR)-len(aud),np.int16)]) if len(aud)<int(total*SR) else aud[:int(total*SR)]
w=wave.open('voice_raw.wav','wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(aud.tobytes()); w.close()
def ts(x): h=int(x//3600); m=int(x%3600//60); s=x%60; return f"{h:02d}:{m:02d}:{int(s):02d},{int(round((s-int(s))*1000))%1000:03d}"
open('narration11.srt','w').write(''.join(f"{i+1}\n{ts(a)} --> {ts(b)}\n{p}\n\n" for i,(a,b,p) in enumerate(cues)))
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf',33); small=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf',23); big=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf',64)
band=Image.new('RGBA',(W,190),(0,0,0,0)); bd=ImageDraw.Draw(band)
for y in range(190): bd.line([(0,y),(W,y)],fill=(10,12,18,int(215*min(1,y/90))))
def caption(im,text):
    im.paste(band,(0,H-190),band); d=ImageDraw.Draw(im); lines=textwrap.wrap(text,width=72)[:3]; y=H-34-len(lines)*42
    for ln in lines:
        w=d.textlength(ln,font=font); d.text(((W-w)/2+2,y+2),ln,font=font,fill=(0,0,0)); d.text(((W-w)/2,y),ln,font=font,fill=(246,240,224)); y+=42
def card(path):
    c=Image.new('RGB',(W,H),(18,22,31)); im=Image.open(path).convert('RGB').resize((880,550),Image.LANCZOS); c.paste(im,((W-880)//2,8)); return c
N=sec(total); cache={}
for i in range(N):
    tt=i/FPS
    if i<len(T):
        path,kind=T[i]; im=card(path) if kind=='card' else Image.open(path).convert('RGB')
        if im.size!=(W,H): im=im.resize((W,H),Image.LANCZOS)
    else:
        im=Image.new('RGB',(W,H),(243,236,217)); d=ImageDraw.Draw(im)
        for txt,f,col,y in [('Blake, read twice   ·   a lab of origins',big,(28,34,51),170),('two museums and a tunnel',font,(138,103,26),262),('Alexander Sabine, 2026',small,(90,96,112),330),('For the Active Inference Institute',font,(28,34,51),430),('models modelling models who model models,',small,(138,103,26),482),('and how to see through them, in 2026 and beyond',small,(138,103,26),514),('The narrator is a synthetic voice. She is nobody, and was made with many.',small,(120,110,90),634),('Voice made with Piper from the CSTR VCTK Corpus, University of Edinburgh (CC BY 4.0).',small,(150,145,130),676)]:
            w=d.textlength(txt,font=f); d.text(((W-w)/2,y),txt,font=f,fill=col)
    cue=[c for c in cues if c[0]<=tt<c[1]]
    if cue and i<len(T): caption(im,cue[0][2])
    if tt<0.8: im=Image.blend(Image.new('RGB',(W,H),(0,0,0)),im,tt/0.8)
    if tt>total-0.8: im=Image.blend(im,Image.new('RGB',(W,H),(0,0,0)),min(1,(tt-(total-0.8))/0.8))
    im.save(f'{OUT}/{i:05d}.jpg',quality=92)
print('frames',N,'picture',len(T),'cues',len(cues)); json.dump({'total':total},open('total.json','w'))
