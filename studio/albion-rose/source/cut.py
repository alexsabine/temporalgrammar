import json, os, subprocess, sys, textwrap, wave
import numpy as np
from PIL import Image, ImageDraw, ImageFont
S=os.path.dirname(os.path.abspath(__file__)); U=S+'/..'; C=U+'/../clips'; F='/home/user/temporalgrammar/museum/films/'; A='/home/user/albionrose/img/'
IT=C+'/package/files/im-fell-english-latin-400-italic.woff'; FPS=24; X=1.0
T='crop=998:561:141:0'; H='crop=960:540:160:82'
TM=json.load(open(S+'/timing.json')); TOTAL=TM['total']; cues=TM['cues']
# (start, kind, ...)   every scene is one sustained take
SC=[(0.0,'seq',U+'/hero',0,399,'fit'),
    (20.0,'seq',U+'/hi/leaf',0,319,'tilt'),
    (44.6,'seq',U+'/hi/murmweb',0,399,'drift'),
    (53.9,'seq',U+'/r_wool',0,287,'fit'),
    (61.9,'seq',U+'/hi/hive',0,319,'drift'),
    (80.0,'seq',U+'/r2_inkdead',0,239,'fit'),
    (85.6,'seq',U+'/r2_inkliving',0,263,'fit'),
    (98.4,'vid',F+'two-museums.mp4',43.5,15.6,T),
    (116.5,'vid',F+'two-museums.mp4',156.6,11.2,T),
    (125.7,'vid',F+'two-museums.mp4',18.4,5.4,T),
    (132.3,'vid',F+'held.mp4',388,15.5,H),
    (146.8,'vid',F+'held.mp4',277.5,7.0,H),
    (152.2,'vid',F+'held.mp4',297.5,7.0,H),
    (157.6,'vid',F+'held.mp4',404,13.4,H),
    (170.0,'seq',U+'/w_pair',0,299,'fit'),
    (180.6,'seq',U+'/ball',428,632,'fit'),
    (185.0,'img',A+'outdoors.jpg'),
    (195.2,'seq',U+'/arms',0,407,'fit'),
    (212.6,'seq',U+'/hero',100,399,'fit')]
def run(c,inp=None):
    r=subprocess.run(c,input=inp,capture_output=True)
    if r.returncode: print(' '.join(map(str,c))[:300]); print(r.stderr.decode()[-900:]); sys.exit(1)
clips=[]
for i,sc in enumerate(SC):
    t0=sc[0]-(X/2 if i else 0); t1=(SC[i+1][0]+X/2) if i+1<len(SC) else TOTAL; dur=t1-t0; n=round(dur*FPS); out=f'{S}/sc_{i:02d}.mp4'; clips.append((out,n/FPS))
    if '--only' in sys.argv and os.path.exists(out): continue
    enc=['-r',str(FPS),'-an','-c:v','libx264','-crf','16','-preset','veryfast','-pix_fmt','yuv420p',out]
    if sc[1]=='vid':
        _,_,src,s0,nat,crop=sc; kk=min(dur/nat,1.3)
        vf=f"{crop},scale=1280:720:flags=lanczos,setpts={kk:.4f}*(PTS-STARTPTS),fps={FPS},tpad=stop_mode=clone:stop_duration=30,trim=0:{dur:.4f},setpts=PTS-STARTPTS"
        run(['ffmpeg','-v','error','-y','-ss',str(s0),'-t',str(nat),'-i',src,'-vf',vf,'-frames:v',str(n)]+enc)
    elif sc[1]=='seq':
        _,_,d,fa,fb,mode=sc; cnt=fb-fa+1; rate=cnt/dur
        if mode=='fit': g="scale=1280:720:flags=lanczos"
        elif mode=='drift': g=f"scale=1536:864:force_original_aspect_ratio=increase:flags=lanczos,crop=1536:864,zoompan=z='1.2-0.2*on/{cnt}':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1280x720:fps={rate:.4f}"
        elif mode=='tilt': g=f"scale=1280:-2:flags=lanczos,crop=1280:720:0:'(ih-720)*(0.06+0.66*min(n/{cnt}\\,1))'"
        vf=f"{g},fps={FPS},tpad=stop_mode=clone:stop_duration=30,trim=0:{dur:.4f},setpts=PTS-STARTPTS"
        run(['ffmpeg','-v','error','-y','-framerate',f'{rate:.4f}','-start_number',str(fa),'-i',f'{d}/%04d.jpg','-vf',vf,'-frames:v',str(n)]+enc)
    else:
        im=Image.open(sc[2]).convert('RGB'); w,h=im.size; bw=min(w,h*16/9); bh=bw*9/16; buf=bytearray()
        for f in range(n):
            u=f/max(1,n-1); z=1.0+.10*u; ww=bw/z; hh=bh/z; x=(w-ww)*.5; y=(h-hh)*.6; buf+=im.transform((1280,720),Image.EXTENT,(x,y,x+ww,y+hh),Image.BICUBIC).tobytes()
        run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r',str(FPS),'-i','-']+enc,bytes(buf))
    print(os.path.basename(out),round(dur,2),flush=True)
# dissolves
inp=[]; fc=[]; off=0; last='[0:v]'
for i,(c,d) in enumerate(clips): inp+=['-i',c]
for i in range(1,len(clips)):
    off=SC[i][0]-X/2; lab=f'[x{i}]'; fc.append(f"{last}[{i}:v]xfade=transition=fade:duration={X}:offset={off:.4f}{lab}"); last=lab
# the empty bar: the picture goes to light and comes back
rup=TM['rup']*4*60/92
fc.append(f"{last}fade=in:st=0:d=1.2:color=0xfffdf8,fade=out:st={TOTAL-3.2:.3f}:d=3:color=0xfffdf8[v]")
run(['ffmpeg','-v','error','-y']+inp+['-filter_complex',';'.join(fc),'-map','[v]','-r',str(FPS),'-c:v','libx264','-crf','16','-preset','veryfast','-pix_fmt','yuv420p',S+'/picture.mp4'])
# subtitles (none over the title cards)
def sub(text,out):
    im=Image.new('RGBA',(1280,720),(0,0,0,0)); d=ImageDraw.Draw(im)
    if text:
        f=ImageFont.truetype(IT,33); lines=textwrap.wrap(text,64); bh=38+40*len(lines); y0=720-bh
        d.rectangle([0,y0,1280,720],fill=(255,253,248,232)); d.line([0,y0,1280,y0],fill=(217,207,174,255),width=2)
        for q,l in enumerate(lines): w=d.textlength(l,font=f); d.text(((1280-w)/2,y0+16+40*q),l,font=f,fill=(20,32,42,255))
    im.save(out)
sub('',S+'/sub_blank.png'); L=[]; t=0
for q,(c0,c1,tx) in enumerate(cues):
    if c0<20 or c0>212: continue
    c0=round(c0*FPS)/FPS; c1=round((c1+.5)*FPS)/FPS
    if c0>t: L.append((S+'/sub_blank.png',c0-t))
    sub(tx,f'{S}/sub_{q:02d}.png'); L.append((f'{S}/sub_{q:02d}.png',c1-c0)); t=c1
L.append((S+'/sub_blank.png',TOTAL-t+1)); open(S+'/subs.txt','w').write(''.join(f"file '{p}'\nduration {d:.4f}\n" for p,d in L)+f"file '{S}/sub_blank.png'\n")
# the whale's own song, at the moments the singer on screen begins each unit
SR=44100; song=json.load(open(S+'/whalesong.json')); units={u['id']:u for u in song['units']}; rng=np.random.default_rng(4)
w=wave.open(S+'/song.wav'); mus=np.frombuffer(w.readframes(w.getnframes()),np.int16).reshape(-1,2).astype(np.float32)/32768
def unit(u):
    n=int(u['dur']*SR); t=np.arange(n)/SR; ct=np.array(u['contour'],float); fr=np.interp(t,ct[:,0],ct[:,1])*(1+.01*np.sin(2*np.pi*4.5*t)); ph=2*np.pi*np.cumsum(fr)/SR; s=np.zeros(n)
    for h in range(1,14):
        f=fr*h; form=np.exp(-((f-480)/340)**2)+.5*np.exp(-((f-1300)/450)**2)+.12/h; s+=form*np.sin(h*ph)
    e=np.sin(np.pi*np.clip(t/u['dur'],0,1))**.7; return s*e/np.abs(s).max()
t0w=SC[14][0]-X/2; d0=clips[14][1]
for fr_,uid in [(860,'moan'),(1051,'upsweep'),(1230,'lowmoan')]:
    at=t0w+(fr_-700)/750*d0; x=unit(units[uid])*.16
    for k,(dl,g) in enumerate([(0,1),(.33,.4),(.71,.22),(1.2,.12)]):
        i=int((at+dl)*SR); j=min(len(mus),i+len(x)); pan=(-.25,.25)[k%2]; a=(pan+1)*np.pi/4; mus[i:j,0]+=x[:j-i]*g*np.cos(a); mus[i:j,1]+=x[:j-i]*g*np.sin(a)
    print('whale',uid,'at',round(at,2))
ww=wave.open(S+'/bed.wav','wb'); ww.setnchannels(2); ww.setsampwidth(2); ww.setframerate(SR); ww.writeframes((np.clip(mus,-1,1)*32767).astype(np.int16).tobytes()); ww.close()
af="[3:a]aformat=channel_layouts=stereo,asplit=2[v1][v2];[2:a]volume=0.5,equalizer=f=2600:t=q:w=0.9:g=-4[m];[m][v1]sidechaincompress=threshold=0.02:ratio=9:attack=25:release=900:makeup=1[duck];[duck][v2]amix=inputs=2:normalize=0:weights='1 1.9',loudnorm=I=-16:TP=-1.5[a]"
run(['ffmpeg','-v','error','-y','-i',S+'/picture.mp4','-f','concat','-safe','0','-i',S+'/subs.txt','-i',S+'/bed.wav','-i',S+'/voice_m.wav','-filter_complex',f"[1:v]fps={FPS},format=rgba[s];[0:v][s]overlay=0:0:shortest=1,format=yuv420p[o];"+af,'-map','[o]','-map','[a]','-c:v','libx264','-crf','22','-preset','slow','-c:a','aac','-b:a','160k','-movflags','+faststart','-t',str(TOTAL),S+'/albion-rose.mp4'])
run(['ffmpeg','-v','error','-y','-i',S+'/albion-rose.mp4','-vf','fps=1/4.9,scale=320:-1,tile=8x6','-frames:v','1',S+'/sheet.jpg'])
print('done',os.path.getsize(S+'/albion-rose.mp4'))
