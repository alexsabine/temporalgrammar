import json, os, subprocess, sys, textwrap
from PIL import Image, ImageDraw, ImageFont
S=os.path.dirname(os.path.abspath(__file__)); IT='/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/scratchpad/clips/package/files/im-fell-english-latin-400-italic.woff'; FPS=24; X=1.0
TM=json.load(open(S+'/timing.json')); TOTAL=TM['total']; cues=TM['cues']
info=lambda n: json.load(open(f'{S}/seg_{n}/info.json'))
SC=[(0.0,'alb','a1'),(25.6,'bench','bA',126),(43.85,'bench','bC',174),(64.7,'bench','bD',168)]
for n in ('a4','a5','a6','a7','a8','a9','a10','fest','a11'): SC.append((info(n)['t0']+.5,'alb',n))
def run(c):
    r=subprocess.run(c,capture_output=True)
    if r.returncode: print(' '.join(map(str,c))[:400]); print(r.stderr.decode()[-900:]); sys.exit(1)
clips=[]
for i,sc in enumerate(SC):
    t0=sc[0]-(X/2 if i else 0); t1=(SC[i+1][0]+X/2) if i+1<len(SC) else TOTAL; dur=t1-t0; n=round(dur*FPS); out=f'{S}/sc_{i:02d}.mp4'; clips.append(out)
    enc=['-r',str(FPS),'-an','-c:v','libx264','-crf','16','-preset','veryfast','-pix_fmt','yuv420p',out]
    if sc[1]=='alb':
        inf=info(sc[2]); first=max(0,round((t0-inf['t0'])*FPS))
        run(['ffmpeg','-v','error','-y','-framerate',str(FPS),'-start_number',str(first),'-i',f'{S}/seg_{sc[2]}/%05d.jpg','-vf',f'tpad=stop_mode=clone:stop_duration=20,trim=0:{dur:.4f},setpts=PTS-STARTPTS','-frames:v',str(n)]+enc)
    else:
        rate=sc[3]/dur            # the bench takes were filmed at half rate: blend up to 24 a second
        run(['ffmpeg','-v','error','-y','-framerate',f'{rate:.4f}','-i',f'{S}/{sc[2]}/%04d.jpg','-vf',f"minterpolate=fps={FPS}:mi_mode=blend,tpad=stop_mode=clone:stop_duration=20,trim=0:{dur:.4f},setpts=PTS-STARTPTS",'-frames:v',str(n)]+enc)
    print(os.path.basename(out),round(dur,2),flush=True)
inp=[]; fc=[]; last='[0:v]'
for c in clips: inp+=['-i',c]
for i in range(1,len(clips)): lab=f'[x{i}]'; fc.append(f"{last}[{i}:v]xfade=transition=fade:duration={X}:offset={SC[i][0]-X/2:.4f}{lab}"); last=lab
fc.append(f"{last}fade=in:st=0:d=1.5:color=0xfffdf8,fade=out:st={TOTAL-3.5:.3f}:d=3.2:color=0xfffdf8[v]")
run(['ffmpeg','-v','error','-y']+inp+['-filter_complex',';'.join(fc),'-map','[v]','-r',str(FPS),'-c:v','libx264','-crf','16','-preset','veryfast','-pix_fmt','yuv420p',S+'/picture.mp4'])
def sub(text,out):
    im=Image.new('RGBA',(1280,720),(0,0,0,0)); d=ImageDraw.Draw(im)
    if text:
        f=ImageFont.truetype(IT,32); lines=textwrap.wrap(text,68); bh=34+38*len(lines); y0=720-bh
        d.rectangle([0,y0,1280,720],fill=(255,253,248,234)); d.line([0,y0,1280,y0],fill=(217,207,174,255),width=2)
        for q,l in enumerate(lines): w=d.textlength(l,font=f); d.text(((1280-w)/2,y0+14+38*q),l,font=f,fill=(20,32,42,255))
    im.save(out)
sub('',S+'/sub_blank.png'); L=[]; t=0
for q,(c0,c1,tx) in enumerate(cues):
    c0=round(c0*FPS)/FPS; c1=round((c1+.5)*FPS)/FPS
    if q+1<len(cues): c1=min(c1,round(cues[q+1][0]*FPS)/FPS)
    if c0>t: L.append((S+'/sub_blank.png',c0-t))
    sub(tx,f'{S}/sub_{q:02d}.png'); L.append((f'{S}/sub_{q:02d}.png',c1-c0)); t=c1
L.append((S+'/sub_blank.png',TOTAL-t+1)); open(S+'/subs.txt','w').write(''.join(f"file '{p}'\nduration {d:.4f}\n" for p,d in L)+f"file '{S}/sub_blank.png'\n")
af="[3:a]aformat=channel_layouts=stereo,asplit=2[v1][v2];[2:a]volume=0.46,equalizer=f=2600:t=q:w=0.9:g=-4[m];[m][v1]sidechaincompress=threshold=0.02:ratio=9:attack=25:release=900:makeup=1[duck];[duck][v2]amix=inputs=2:normalize=0:weights='1 1.9',loudnorm=I=-16:TP=-1.5[a]"
run(['ffmpeg','-v','error','-y','-i',S+'/picture.mp4','-f','concat','-safe','0','-i',S+'/subs.txt','-i',S+'/song.wav','-i',S+'/voice_m.wav','-filter_complex',f"[1:v]fps={FPS},format=rgba[s];[0:v][s]overlay=0:0:shortest=1,format=yuv420p[o];"+af,'-map','[o]','-map','[a]','-c:v','libx264','-crf','22','-preset','slow','-c:a','aac','-b:a','160k','-movflags','+faststart','-t',str(TOTAL),S+'/equanimity.mp4'])
run(['ffmpeg','-v','error','-y','-i',S+'/equanimity.mp4','-vf','fps=1/6.7,scale=320:-1,tile=8x6','-frames:v','1',S+'/sheet.jpg'])
print('done',os.path.getsize(S+'/equanimity.mp4'))
