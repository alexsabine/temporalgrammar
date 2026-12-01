import os, textwrap, glob, json, re, wave, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
FPS=12; W,H=1280,720; OUT='out'; os.makedirs(OUT,exist_ok=True)
SPAN=json.load(open('span.json')); BL=json.load(open('blocks.json')); CUT=json.load(open('cuts.json'))     # cuts.json: where in the long party take each block starts, in seconds
fr=lambda n: sorted(glob.glob(f'fr/{n}/*.jpg')); sec=lambda s: int(round(s*FPS))
FOOT={k:fr(k) for k in ('open1','open2','gate','tent','hybrid','checker','ames','drum','hall','laser','evo1','park1','ring','sun','board','stars')}
FOOT['evo2']=sum((fr('evo2_'+k) for k in ('drift','landscape','price','web')),[]); FOOT['evo3']=sum((fr('evo3_'+k) for k in ('margulis','niche','baldwin')),[])
FOOT['art']=fr('art_morning_stars')+fr('art_sun_gate'); FOOT['const']=fr('const_a')+fr('const_b')
PL=fr('partylong'); FOOT['party']=PL[sec(CUT['party']):]; FOOT['quote']=PL[sec(CUT['quote']):]; FOOT['close1']=fr('under'); FOOT['close2']=fr('wide')
ZOOM=set(); SR=22050; LEAD=0.7; audio=[np.zeros(int(LEAD*SR),np.int16)]; T=[FOOT['open1'][0]]*sec(LEAD); cues=[]; t=LEAD
for key,txt,_ in BL:
    w=wave.open(f'h_{key}.wav'); a=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32); f=int(0.03*SR); a[:f]*=np.linspace(0,1,f); a[-f:]*=np.linspace(1,0,f); a=a.astype(np.int16); d=len(a)/SR
    span=SPAN[key]; n=sec(t+span)-len(T); foot=FOOT[key]; assert foot, key
    if key=='quote': ZOOM.update(foot[:n])
    T+=[foot[min(i,len(foot)-1)] for i in range(n)]
    pre=0.3; audio.append(np.zeros(int(pre*SR),np.int16)); audio.append(a); audio.append(np.zeros(max(0,int(round((t+span)*SR))-sum(len(x) for x in audio)),np.int16))
    txt2=txt.replace("Blake's","Blake’s"); parts=[p.strip() for p in re.findall(r'[^.?!:]+[.?!:]+\s*',txt2) if p.strip()]; merged=[]
    for p in parts:
        if merged and len(merged[-1].split())<4: merged[-1]+=' '+p
        else: merged.append(p)
    tot=sum(len(p.split()) for p in merged); c=t+pre
    for p in merged: dd=d*len(p.split())/tot; cues.append((c,c+dd+0.15,p)); c+=dd
    t+=span
speech_end=t; total=speech_end+7.5; print('picture ends',round(speech_end,1),'film',round(total,1))
aud=np.concatenate(audio); aud=np.concatenate([aud,np.zeros(max(0,int(total*SR)-len(aud)),np.int16)])[:int(total*SR)]
w=wave.open('voice_raw.wav','wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(aud.tobytes()); w.close()
def ts(x): h=int(x//3600); m=int(x%3600//60); s=x%60; return f"{h:02d}:{m:02d}:{int(s):02d},{int(round((s-int(s))*1000))%1000:03d}"
open('narration.srt','w').write(''.join(f"{i+1}\n{ts(a)} --> {ts(b)}\n{p}\n\n" for i,(a,b,p) in enumerate(cues)))
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf',33); small=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf',23); big=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf',60)
band=Image.new('RGBA',(W,190),(0,0,0,0)); bd=ImageDraw.Draw(band)
for y in range(190): bd.line([(0,y),(W,y)],fill=(10,12,18,int(215*min(1,y/90))))
def caption(im,text):
    im.paste(band,(0,H-190),band); d=ImageDraw.Draw(im); lines=textwrap.wrap(text,width=72)[:3]; y=H-34-len(lines)*42
    for ln in lines:
        w=d.textlength(ln,font=font); d.text(((W-w)/2+2,y+2),ln,font=font,fill=(0,0,0)); d.text(((W-w)/2,y),ln,font=font,fill=(246,240,224)); y+=42
N=sec(total); starts=[]; tt=LEAD
for key,_,_ in BL: starts.append(tt); tt+=SPAN[key]
for i in range(N):
    tt=i/FPS
    if i<len(T):
        im=Image.open(T[i]).convert('RGB')
        if T[i] in ZOOM: im=im.crop((W//2-352,int(H*0.47)-198,W//2+352,int(H*0.47)+198)).resize((W,H),Image.LANCZOS)
        if im.size!=(W,H): im=im.resize((W,H),Image.LANCZOS)
    else:
        im=Image.new('RGB',(W,H),(243,236,217)); d=ImageDraw.Draw(im)
        for txt,f,col,y in [('Blake, read twice',big,(28,34,51),150),('a circus of illusions  ·  a lab of origins  ·  a park by the sea',font,(138,103,26),240),('Alexander Sabine, 2026',small,(90,96,112),306),('Made so that knowledge can be learned at the edges:',font,(28,34,51),410),('where what you think meets what does not fit, and you are not alone there.',small,(138,103,26),462),('The narrator is a synthetic voice. She is nobody, and was made with many.',small,(120,110,90),620),('Voice made with Piper from the CSTR VCTK Corpus, University of Edinburgh (CC BY 4.0).',small,(150,145,130),660)]:
            w=d.textlength(txt,font=f); d.text(((W-w)/2,y),txt,font=f,fill=col)
    cue=[c for c in cues if c[0]<=tt<c[1]]
    if cue and i<len(T): caption(im,cue[0][2])
    if tt<0.8: im=Image.blend(Image.new('RGB',(W,H),(0,0,0)),im,tt/0.8)
    if tt>total-0.8: im=Image.blend(im,Image.new('RGB',(W,H),(0,0,0)),min(1,(tt-(total-0.8))/0.8))
    im.save(f'{OUT}/{i:05d}.jpg',quality=92)
print('frames',N,'picture',len(T),'cues',len(cues)); json.dump({'total':total,'starts':dict(zip([b[0] for b in BL],starts))},open('total.json','w'))
