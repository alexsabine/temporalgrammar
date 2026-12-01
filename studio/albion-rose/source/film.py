import json, os, subprocess, sys, textwrap
from PIL import Image, ImageDraw, ImageFont
S=os.path.dirname(os.path.abspath(__file__)); C=S+'/../clips'; F='/home/user/temporalgrammar/museum/films/'; A='/home/user/albionrose/img/'
IT=C+'/package/files/im-fell-english-latin-400-italic.woff'; FPS=24
T='crop=998:561:141:0'; H='crop=960:540:160:82'; D='crop=1100:619:90:0'
tour=lambda s,n,c=T:('vid',F+'two-museums.mp4',s,n,c); held=lambda s,n=7.5:('vid',F+'held.mp4',s,n,H)
seq=lambda d,a,b,mode='cover':('seq',d,a,b,mode); img=lambda p,r0,r1:('img',p,r0,r1)
PR='/tmp/claude-0/-home-user/1edd5cc0-6987-5771-b57b-68d2ef3dbc39/images/8.webp'; TOY='/home/user/temporalgrammar/museum/img/toy.jpg'
def full(p,z0=1.0,z1=1.08,fx=.5,fy=.5):
    w,h=Image.open(p).size; bw=min(w,h*16/9); bh=bw*9/16
    def rect(z): ww=bw/z; hh=bh/z; return ((w-ww)*fx,(h-hh)*fy,ww,hh)
    return img(p,rect(z0),rect(z1))
# groups: (section, first cue, last cue, [(shot, weight), ...])
G=[('s1',0,3,[(seq(S+'/hero',0,399,'fit'),1)]),
 ('s2',0,0,[(tour(43.5,7.5),1)]),('s2',1,1,[(tour(52.3,7.0),1)]),('s2',2,2,[(tour(169.6,4.8),1)]),('s2',3,4,[(held(334),1)]),('s2',5,5,[(held(277.5),1)]),('s2',6,6,[(held(297.5),1)]),
 ('s3',0,3,[(seq(S+'/cross',0,399,'pad'),1)]),
 ('s4',0,2,[(full(TOY,1.0,1.12),1)]),('s4',3,5,[(tour(85,11.5),1)]),('s4',6,7,[(held(376),1)]),
 ('s5',0,1,[(tour(24.3,11.4),1)]),('s5',2,3,[(seq(C+'/murm',0,179),1)]),('s5',4,4,[(tour(18.3,5.5),1)]),('s5',5,5,[(tour(128.6,4.6),1)]),
 ('s6',0,1,[(tour(1.5,7.5),1)]),('s6',2,2,[(tour(108.2,5.2),1),(tour(100.2,6.0,D),1.2)]),('s6',3,4,[(seq(C+'/leaf',0,179,'pillar'),1.3),(seq(C+'/hive',0,179),1),(seq(C+'/myc',0,179,'pillar'),1.1)]),
 ('s6',5,5,[(full(A+'m-studio.jpg',1.0,1.1),1)]),('s6',6,6,[(full(A+'wool.jpg',1.0,1.1),1),(full(A+'ink.jpg',1.08,1.0),1)]),('s6',7,7,[(tour(169.6,4.8),1),(held(388),1.3)]),
 ('s7',0,0,[(full(A+'leaf.jpg',1.0,1.1),1)]),('s7',1,1,[(tour(96.2,4.6),1)]),('s7',2,2,[(full(A+'outdoors.jpg',1.0,1.1,.5,.6),1)]),('s7',3,3,[(held(410),1)]),
 ('s8',0,1,[(img(PR,(0,20,1106,622),(110,50,886,498)),1)]),('s8',2,3,[(img(PR,(230,80,646,363),(0,20,1106,622)),1)]),('s8',4,5,[(seq(S+'/hero',120,399,'fit'),1)])]
tm=json.load(open(S+'/timing.json')); cues=tm['cues']; secs={s[0]:s for s in tm['secs']}; N=json.load(open(S+'/script.json'))
base={}; k=0
for ch in N: base[ch['id']]=k; k+=len(ch['text'])
order=[s[0] for s in tm['secs']]
def gstart(i):
    sec,a,b,_=G[i]
    if i==0: return 0.0
    if a==0: return secs[sec][1]-.9
    return cues[base[sec]+a][0]-.35
bounds=[gstart(i) for i in range(len(G))]+[tm['total']]
def run(c,inp=None):
    r=subprocess.run(c,input=inp,capture_output=True)
    if r.returncode: print(r.stderr.decode()[-900:]); sys.exit(1)
def enc(out): return ['-r',str(FPS),'-an','-c:v','libx264','-crf','17','-preset','veryfast','-pix_fmt','yuv420p',out]
shots=[]; fcount=0
for i,(sec,a,b,sl) in enumerate(G):
    t0,t1=bounds[i],bounds[i+1]; wsum=sum(w for _,w in sl); t=t0
    for j,(sh,w) in enumerate(sl):
        te=t1 if j==len(sl)-1 else t+(t1-t0)*w/wsum
        n=round(te*FPS)-round(t*FPS); dur=n/FPS; out=f'{S}/shot_{i:02d}_{j}.mp4'; shots.append(out); first=(a==0 and j==0); last=(i==len(G)-1 or G[i+1][1]==0) and j==len(sl)-1
        fade=f"fade=in:0:{10 if first else 5}:color=0xfffdf8"+(f",fade=out:st={dur-.45:.3f}:d=0.45:color=0xfffdf8" if last else '')
        if '--only' in sys.argv and os.path.exists(out): t=te; continue
        if sh[0]=='vid':
            _,src,s0,nat,crop=sh; kk=min(dur/nat,1.7)
            fc=f"{crop},scale=1280:720:flags=lanczos,setpts={kk:.4f}*(PTS-STARTPTS),fps={FPS},tpad=stop_mode=clone:stop_duration=40,trim=0:{dur:.4f},setpts=PTS-STARTPTS,{fade}"
            run(['ffmpeg','-v','error','-y','-ss',str(s0),'-t',str(nat+.2),'-i',src,'-vf',fc,'-frames:v',str(n)]+enc(out))
        elif sh[0]=='seq':
            _,d,fa,fb,mode=sh; cnt=fb-fa+1; rate=max(cnt/dur,9)
            if mode=='cover': g="scale=1280:720:force_original_aspect_ratio=increase:flags=lanczos,crop=1280:720"
            elif mode=='fit': g="scale=1280:720:flags=lanczos"
            elif mode=='pad': g="scale=-2:660:flags=lanczos,pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=0xfffefb"
            else: g="split[a][b];[a]scale=1280:720,boxblur=30:4,eq=brightness=-0.05[bg];[b]scale=-2:720:flags=lanczos[fg];[bg][fg]overlay=(W-w)/2:0"
            fc=f"[0:v]{g},fps={FPS},tpad=stop_mode=clone:stop_duration=40,trim=0:{dur:.4f},setpts=PTS-STARTPTS,{fade}[o]"
            run(['ffmpeg','-v','error','-y','-framerate',f'{rate:.4f}','-start_number',str(fa),'-i',f'{d}/%04d.jpg','-filter_complex',fc,'-map','[o]','-frames:v',str(n)]+enc(out))
        else:
            _,p,r0,r1=sh; im=Image.open(p).convert('RGB'); buf=bytearray()
            for f in range(n):
                u=f/max(1,n-1); u=u*u*(3-2*u)*.5+u*.5; x,y,ww,hh=[r0[q]+(r1[q]-r0[q])*u for q in range(4)]
                buf+=im.transform((1280,720),Image.EXTENT,(x,y,x+ww,y+hh),Image.BICUBIC).tobytes()
            run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r',str(FPS),'-i','-','-vf',fade]+enc(out),bytes(buf))
        t=te; print(os.path.basename(out),round(dur,2),flush=True)
open(S+'/shots.txt','w').write(''.join(f"file '{x}'\n" for x in shots))
# subtitles as a timed run of transparent images
def sub(text,out):
    im=Image.new('RGBA',(1280,720),(0,0,0,0)); d=ImageDraw.Draw(im)
    if text:
        f=ImageFont.truetype(IT,33); lines=textwrap.wrap(text,66); bh=40+40*len(lines); y0=720-bh
        d.rectangle([0,y0,1280,720],fill=(255,253,248,236)); d.line([0,y0,1280,y0],fill=(217,207,174,255),width=2)
        for q,l in enumerate(lines): w=d.textlength(l,font=f); d.text(((1280-w)/2,y0+17+40*q),l,font=f,fill=(20,32,42,255))
    im.save(out)
sub('',S+'/sub_blank.png'); L=[]; t=0
for q,(c0,c1,tx) in enumerate(cues):
    c0=round(c0*FPS)/FPS; c1=round((c1+.35)*FPS)/FPS
    if q+1<len(cues): c1=min(c1,round(cues[q+1][0]*FPS)/FPS)
    if c0>t: L.append((S+'/sub_blank.png',c0-t))
    sub(tx,f'{S}/sub_{q:02d}.png'); L.append((f'{S}/sub_{q:02d}.png',c1-c0)); t=c1
L.append((S+'/sub_blank.png',tm['total']-t+1))
open(S+'/subs.txt','w').write(''.join(f"file '{p}'\nduration {d:.4f}\n" for p,d in L)+f"file '{S}/sub_blank.png'\n")
run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',S+'/shots.txt','-f','concat','-safe','0','-i',S+'/subs.txt','-i',S+'/voice_m.wav','-filter_complex',f"[1:v]fps={FPS},format=rgba[s];[0:v][s]overlay=0:0:shortest=1,format=yuv420p[o]",'-map','[o]','-map','2:a','-c:v','libx264','-crf','23','-preset','slow','-c:a','aac','-b:a','96k','-movflags','+faststart','-t',str(tm['total']),S+'/albion-rose.mp4'])
run(['ffmpeg','-v','error','-y','-i',S+'/albion-rose.mp4','-vf','fps=1/5.5,scale=320:-1,tile=8x6','-frames:v','1',S+'/sheet.jpg'])
print('done',os.path.getsize(S+'/albion-rose.mp4'))
