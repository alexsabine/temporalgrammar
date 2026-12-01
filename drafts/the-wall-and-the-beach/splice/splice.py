# Adds three short passages to the published cut of "The Wall and the Beach" without rebuilding it (the source of the
# eight-chapter cut was not kept). Each passage is spoken by the same voice, over the film's own frame held still, with the
# film's own music stretched out underneath; everything after it moves later by the passage's length.
# Usage: python3 splice.py <published.mp4> <out.mp4>      Needs: piper, numpy, PIL, ffmpeg; FILM_FONTS and FILM_VOICE as for the other films.
import json, os, sys, subprocess, wave, textwrap, time, numpy as np
T0=time.time(); log=lambda *a: print(round(time.time()-T0),*a,flush=True)
from PIL import Image, ImageDraw, ImageFont, ImageFilter
S=os.path.dirname(os.path.abspath(__file__)); SRC=sys.argv[1]; OUT=sys.argv[2]; WK=os.environ.get('SPLICE_WORK',S+'/work'); os.makedirs(WK,exist_ok=True)
FD=os.environ.get('FILM_FONTS','/tmp/claude-0/-home-user/7139805f-d010-54dd-8f06-ab18066e0d22/scratchpad/films/fonts/package/files/'); VP=os.environ.get('FILM_VOICE','/tmp/claude-0/-home-user/7139805f-d010-54dd-8f06-ab18066e0d22/scratchpad/films/piper/')
IT=lambda s: ImageFont.truetype(FD+'im-fell-english-latin-400-italic.woff',int(s)); RG=lambda s: ImageFont.truetype(FD+'im-fell-english-latin-400-normal.woff',int(s))
FPS=24; SR=48000; W,H,Q=1280,720,2; INK=(20,32,42); PAPER=(255,253,248); GOLD=(232,180,60); WARM=(200,72,44); VIR=(13,122,112); SOFT=(84,90,94)
LOC='Library of Congress, Lessing J. Rosenwald Collection'
# where each passage goes (seconds in the published cut; each is on a frame boundary, in a stretch with music and no voice), and its lines
INS=[dict(id='A',cut=136.125,strip_before=True,lines=["William Blake put the question in two lines. Does the Eagle know what is in the pit? Or wilt thou go ask the Mole?","The eagle has the wall. The mole has the sand."]),
     dict(id='B',cut=660.875,strip_before=False,lines=["The motto Blake wrote for his eagle and his mole has two more lines. Can Wisdom be put in a silver rod? Or Love in a golden bowl?","Perhaps a rod is for ruling, and a bowl is for keeping. A bag is for carrying to someone else."]),
     dict(id='C',cut=1215.25,strip_before=False,lines=["The eagle cannot know the pit. The mole cannot see the field.","Each has to ask the other."])]
LEAD,GAP,TAIL,XF=1.25,.8,1.5,.7
run=lambda c: subprocess.run(c,check=True,capture_output=True)
ez=lambda u: (lambda v: v*v*(3-2*v))(min(1.,max(0.,u))); ramp=lambda t,a,b: ez((t-a)/(b-a)) if b>a else float(t>=a)
# ---------- sound ----------
run(['ffmpeg','-v','error','-y','-i',SRC,'-ac','2','-ar',str(SR),WK+'/orig.wav'])
def rd(p): w=wave.open(p); a=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768; return a.reshape(-1,w.getnchannels())
OR=rd(WK+'/orig.wav'); rms=lambda x: float(np.sqrt((x**2).mean())) if len(x) else 0.
from piper import PiperVoice, SynthesisConfig
V=PiperVoice.load(VP+'en_GB-vctk-medium.onnx',VP+'en_GB-vctk-medium.onnx.json'); SID=json.load(open(VP+'en_GB-vctk-medium.onnx.json'))['speaker_id_map']['p288']
def say(t,name):                                                        # the same voice and the same treatment as the film's narration
    a=np.concatenate([c.audio_int16_array for c in V.synthesize(t.replace('’',"'"),syn_config=SynthesisConfig(speaker_id=SID,length_scale=1.16))]).astype(np.float32)/32768
    nz=np.nonzero(np.abs(a)>.004)[0]; a=a[max(0,nz[0]-400):nz[-1]+1200]; w=wave.open(WK+'/v.wav','wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050); w.writeframes((np.clip(a,-1,1)*32767).astype(np.int16).tobytes()); w.close()
    run(['ffmpeg','-y','-loglevel','error','-i',WK+'/v.wav','-af','asetrate=22050*0.945,aresample=44100,atempo=1/0.945,bass=g=2.5:f=180,equalizer=f=3000:t=q:w=1.2:g=2.5,treble=g=-1:f=7000,acompressor=threshold=-22dB:ratio=3:attack=6:release=120:makeup=3,aecho=0.85:0.5:24|41:0.07|0.04','-ar',str(SR),'-ac','1',WK+f'/{name}.wav'])
    return rd(WK+f'/{name}.wav')[:,0]
def stretch(x,n_out,win=.4,seed=1):                                      # hold a moment of music: its spectrum kept, its phases scattered, laid end to end
    n=int(win*SR)//2*2; wdw=(1-np.linspace(-1,1,n)**2)**1.25; hop=n//2; steps=n_out//hop+3; r=np.random.default_rng(seed); out=np.zeros((steps*hop+n,x.shape[1]),np.float32)
    span=max(1,len(x)-n)
    for k in range(steps):
        p=int(span*k/max(1,steps-1)); seg=x[p:p+n]
        if len(seg)<n: seg=np.vstack([seg,np.zeros((n-len(seg),x.shape[1]),np.float32)])
        for c in range(x.shape[1]):
            sp=np.abs(np.fft.rfft(seg[:,c]*wdw)); ph=r.uniform(0,2*np.pi,len(sp)); out[k*hop:k*hop+n,c]+=(np.fft.irfft(sp*np.exp(1j*ph),n)*wdw).astype(np.float32)
    return out[hop:hop+n_out]
def voiced_level(t0,t1):                                                 # how loud the film is while someone is speaking, near the cut
    m=OR[int(t0*SR):int(t1*SR)].mean(1); fr=np.array([rms(m[i:i+2400]) for i in range(0,len(m)-2400,2400)]); return float(np.median(fr[fr>.5*fr.max()]))
log('voice model loaded'); parts=[]; pos=0; REPORT=[]; shift=0.
for q,I in enumerate(INS):
    cut=I['cut']; ci=int(round(cut*SR)); clips=[say(s,f"{I['id']}{k}") for k,s in enumerate(I['lines'])]; t=LEAD; cues=[]
    for k,a in enumerate(clips): cues.append((t,t+len(a)/SR)); t+=len(a)/SR+GAP
    D=np.ceil((t-GAP+TAIL)*FPS)/FPS; n=int(round(D*SR)); xf=int(XF*SR)
    src=OR[ci-int(.55*SR):ci+int(.75*SR)]; lvl=rms(OR[ci-int(.12*SR):ci+int(.12*SR)].mean(1)); bed=stretch(src,n+2*xf,seed=7+q); bed*=lvl/max(1e-6,rms(bed.mean(1)))
    target=voiced_level(cut-14,cut-.6); v=np.zeros(n+2*xf,np.float32)
    for (c0,c1),a in zip(cues,clips): i=xf+int(c0*SR); v[i:i+len(a)]+=a
    env=np.zeros(n+2*xf,np.float32)
    for c0,c1 in cues: env[xf+int((c0-.25)*SR):xf+int((c1+.5)*SR)]=1
    k=int(.35*SR); cs=np.concatenate([[0.],np.cumsum(env,dtype=np.float64)]); env=((cs[np.minimum(len(env),np.arange(len(env))+k//2)]-cs[np.maximum(0,np.arange(len(env))-k//2)])/k).astype(np.float32); sp=np.concatenate([a for a in clips]); vr=rms(sp[np.abs(sp)>.01])
    under=min(lvl*.6,.22*target); g=1+(under/lvl-1)*env; bedm=bed*g[:,None]
    vg=np.sqrt(max(1e-9,target**2-under**2))/ (rms(np.concatenate([a[int(.1*SR):] for a in clips]))+1e-9); mix=bedm+(v*vg*.86)[:,None]
    fi=np.sin(np.linspace(0,np.pi/2,xf))[:,None]; fo=np.cos(np.linspace(0,np.pi/2,xf))[:,None]
    a0=OR[pos:ci].copy(); a0[-xf:]=a0[-xf:]*fo+mix[:xf]*fi                 # the film fades into the held music over the last moment before the cut
    parts+=[a0,mix[xf:xf+n]]; pos=ci; I['D']=float(D); I['cues']=cues; I['tail']=mix[xf+n:]
    REPORT.append(dict(id=I['id'],cut=cut,at=round(cut+shift,3),length=float(D),lines=[[round(cut+shift+c0,2),round(cut+shift+c1,2),s] for (c0,c1),s in zip(cues,I['lines'])],level_at_cut=round(lvl,4),voiced_target=round(target,4),bed_under_voice=round(under,4))); shift+=D
    log('sound for',I['id'],D)
    nxt=OR[ci:ci+xf]                                                       # and the held music fades back into the film after it
    OR[ci:ci+xf]=nxt*fi+I['tail']*fo
parts.append(OR[pos:]); A=np.clip(np.vstack(parts),-1,1); w=wave.open(WK+'/new.wav','wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((A*32767).astype(np.int16).tobytes()); w.close()
# ---------- picture ----------
def grab(t,name): run(['ffmpeg','-v','error','-y','-ss',f'{t:.4f}','-i',SRC,'-frames:v','1',WK+'/'+name]); return Image.open(WK+'/'+name).convert('RGB')
REF=grab(134.5,'ref.png')                                                 # a frame with a one-line subtitle: the strip and the mark are copied from it
STRIP=REF.crop((0,648,W,H)); clean=STRIP.crop((40,0,360,72)); STRIP.paste(clean,(360,0)); STRIP.paste(clean.transpose(Image.FLIP_LEFT_RIGHT),(680,0)); STRIP.paste(clean,(880,0)); MARK=REF.crop((1206,652,W,H)); STRIP.paste(clean.crop((0,0,80,72)),(1200,0))
def strip(im,text):
    if not text: return im
    f=IT(32); lines=textwrap.wrap(text,68); bh=34+38*len(lines); y0=H-bh; im=im.copy()
    for y in range(y0,H,72): im.paste(STRIP.crop((0,0,W,min(72,H-y))),(0,y))
    im.paste(STRIP.crop((0,0,W,6)),(0,y0)); im.paste(MARK,(1206,H-68)); d=ImageDraw.Draw(im)
    for k,l in enumerate(lines): w=d.textlength(l,font=f); d.text(((W-w)/2,y0+14+38*k),l,font=f,fill=INK)
    return im
A_=lambda a: int(255*min(1,max(0,a)))
def tab(d,x,y,s,size=26,a=1.,col=INK,f=IT,anchor='la',pad=11):
    if a<=.02: return
    b=d.textbbox((x*Q,y*Q),s,font=f(size*Q),anchor=anchor); p=pad*Q
    d.rectangle([b[0]-p+3*Q,b[1]-p+4*Q,b[2]+p+3*Q,b[3]+p+4*Q],fill=(20,14,8,int(60*a))); d.rectangle([b[0]-p,b[1]-p,b[2]+p,b[3]+p],fill=PAPER+(int(244*a),)); d.rectangle([b[0]-p,b[3]+p-3*Q,b[2]+p,b[3]+p],fill=GOLD+(A_(a),))
    d.text((x*Q,y*Q),s,font=f(size*Q),fill=col+(A_(a),),anchor=anchor)
def tx(d,x,y,s,size,col=INK,a=1.,anchor='la',f=IT):
    if a>.02: d.text((x*Q,y*Q),s,font=f(size*Q),fill=col+(A_(a),),anchor=anchor)
def ln(d,pts,col,a=1.,w=3):
    if a>.02: d.line([(x*Q,y*Q) for x,y in pts],fill=col+(A_(a),),width=int(w*Q),joint='curve')
MOTTO=Image.open(S+'/thel_motto.jpg').convert('RGB')
def plate(lay,cx,cy,wid,a,hi=None):
    """Thel's Motto, laid on as a card with a soft shadow; hi = which pair of lines is ruled under in gold (0 the first two, 1 the last two)."""
    if a<=.02: return
    k=wid*Q/MOTTO.width; w,h=int(MOTTO.width*k),int(MOTTO.height*k); x0,y0=int(cx*Q-w/2),int(cy*Q-h/2); sh=Image.new('RGBA',lay.size,(0,0,0,0)); ImageDraw.Draw(sh).rectangle([x0+8*Q,y0+10*Q,x0+w+8*Q,y0+h+10*Q],fill=(20,14,8,int(110*a))); lay.alpha_composite(sh.filter(ImageFilter.GaussianBlur(5*Q)))
    card=MOTTO.resize((w,h),Image.LANCZOS).convert('RGBA'); card.putalpha(A_(a)); lay.alpha_composite(card,(x0,y0)); d=ImageDraw.Draw(lay); d.rectangle([x0,y0,x0+w,y0+h],outline=(90,80,62,A_(a)),width=Q)
    if hi is not None:
        for r in (0,1): yy=y0+h*(.575,.668,.772,.872)[2*hi+r]; d.line([(x0+w*.06,yy),(x0+w*(.95,.73,.86,.70)[2*hi+r],yy)],fill=GOLD+(A_(.9*a*hi_a[0]),),width=2*Q)
hi_a=[1.]
def overlay(I,t):
    D=I['D']; c=I['cues']; out=1-ramp(t,D-.75,D-.1); lay=Image.new('RGBA',(W*Q,H*Q),(0,0,0,0)); d=ImageDraw.Draw(lay)
    if I['id']=='A':
        a=ramp(t,.25,1.1)*out; hi_a[0]=ramp(t,c[0][0]+3.0,c[0][0]+4.0); plate(lay,846,330,620,a,0); d=ImageDraw.Draw(lay)
        tx(d,538,522,'Blake, The Book of Thel, 1789: Thel’s Motto  ·  '+LOC,17,(60,52,40),a)
        g=ramp(t,c[1][0]+.2,c[1][0]+1.0)*out; g2=ramp(t,c[1][0]+1.5,c[1][0]+2.3)*out; tab(d,40,250,'the eagle has the wall: all of it, from above',24,g); tab(d,40,300,'the mole has the sand: one step of it, from inside',24,g2,WARM)
    if I['id']=='B':
        a=ramp(t,.25,1.1)*out; d.rectangle([0,60*Q,W*Q,640*Q],fill=(250,249,244)+(A_(.98*a),)); hi_a[0]=ramp(t,c[0][0]+4.6,c[0][0]+5.6); plate(lay,370,320,600,a,1); d=ImageDraw.Draw(lay)
        tx(d,72,506,'Blake, The Book of Thel, 1789: Thel’s Motto  ·  '+LOC,17,SOFT,a)
        g0=ramp(t,c[0][0]+5.2,c[0][0]+6.0)*out; g1=ramp(t,c[0][0]+7.2,c[0][0]+8.0)*out; g2=ramp(t,c[1][0]+3.4,c[1][0]+4.2)*out
        ln(d,[(850,170),(850,420)],(150,156,164),g0,7); ln(d,[(838,170),(862,170)],(150,156,164),g0,7); tx(d,850,436,'a silver rod',24,SOFT,g0,'ma'); tx(d,850,468,'for ruling?',22,WARM,ramp(t,c[1][0]+.4,c[1][0]+1.2)*out,'ma')
        if g1>.02: d.pieslice([(936)*Q,(262)*Q,(1064)*Q,(418)*Q],0,180,fill=GOLD+(A_(g1),)); ln(d,[(1000,416),(1000,440)],GOLD,g1,10); ln(d,[(972,442),(1028,442)],GOLD,g1,6)
        tx(d,1000,462,'a golden bowl',24,SOFT,g1,'ma'); tx(d,1000,494,'for keeping?',22,WARM,ramp(t,c[1][0]+1.6,c[1][0]+2.4)*out,'ma')
        if g2>.02: pts=[(1128,300),(1148,262),(1202,262),(1222,300),(1222,372),(1202,398),(1148,398),(1128,372)]; d.polygon([(x*Q,y*Q) for x,y in pts],fill=(196,150,90,A_(g2)),outline=INK+(A_(g2),)); ln(d,pts+[pts[0]],INK,g2,2.5)
        tx(d,1175,412,'a bag',24,SOFT,g2,'ma'); tx(d,1175,444,'for carrying',22,VIR,g2,'ma'); tx(d,1175,470,'to someone else',22,VIR,g2,'ma')
    if I['id']=='C':
        g0=ramp(t,c[0][0]+.2,c[0][0]+1.0)*out; g1=ramp(t,c[0][0]+2.4,c[0][0]+3.2)*out; g2=ramp(t,c[1][0]+.1,c[1][0]+.9)*out
        ex,ey=930,92; ln(d,[(ex-40,ey+8),(ex-15,ey-10),(ex,ey+4),(ex+15,ey-10),(ex+40,ey+8)],INK,g0,4); tab(d,ex+60,ey-14,'the eagle cannot know the pit',24,g0)
        mx,my=930,470; ln(d,[(mx-30,my+6),(mx-14,my-10),(mx,my-15),(mx+14,my-10),(mx+30,my+6)],(92,64,40),g1,7); tab(d,mx+48,my-22,'the mole cannot see the field',24,g1,WARM)
        if g2>.02: ln(d,[(ex,ey+26+k*14) for k in range(0,int(1+25*g2))][:2] if False else [(ex,ey+30),(ex,ey+30+(my-ey-66)*g2)],GOLD,g2,3.5)
        tab(d,ex+22,(ey+my)/2-14,'each has to ask the other',26,g2,VIR)
    return lay.resize((W,H),Image.LANCZOS)
seg=[]; t_prev=0.
for I in INS:
    # where a subtitle is on screen, the frame is taken from before it starts to change
    base=grab(I['cut']-(.3 if I['strip_before'] else 1/FPS+.002),f"base{I['id']}.png"); D=I['D']; n=int(round(D*FPS)); fd=WK+f"/ins{I['id']}"; os.makedirs(fd,exist_ok=True); [os.remove(fd+'/'+x) for x in os.listdir(fd)]; c=I['cues']
    bare=base.copy()
    if I['strip_before']: bare=strip(base,' ')                               # the old line is wiped from the strip once the new passage begins
    for k in range(n):
        t=k/FPS; im=bare.copy() if (t>=.12 or not I['strip_before']) else base.copy(); im=im.convert('RGBA'); im.alpha_composite(overlay(I,t)); im=im.convert('RGB')
        cur=None
        for (c0,c1),s in zip(c,I['lines']):
            if t>=c0-.1: cur=s
        if cur and (I['strip_before'] or t<c[-1][1]+.5): im=strip(im,cur)
        elif I['strip_before'] and t>=.12: im=strip(im,' ')
        im.save(f'{fd}/{k:05d}.png')
    log('frames for',I['id'],n)
    seg.append((t_prev,I['cut'],fd,n)); t_prev=I['cut']
# ---------- join ----------
if os.environ.get('SPLICE_PREVIEW'): json.dump(REPORT,open(WK+'/report.json','w'),ensure_ascii=False,indent=1); sys.exit(0)
# each piece is encoded on its own with the same settings, then the pieces are laid end to end without encoding again
ENC=['-r',str(FPS),'-c:v','libx264','-crf','22','-preset','slow','-profile:v','high','-level','3.1','-pix_fmt','yuv420p','-x264-params','keyint=48:min-keyint=48:scenecut=0','-an']
def enc(args,name):
    r=subprocess.run(['ffmpeg','-v','error','-y']+args+ENC+[WK+'/'+name],capture_output=True)
    if r.returncode: print(r.stderr.decode()[-1200:]); sys.exit(1)
    log('piece',name); return name
pieces=[]; total=0
for k,(a,b,fd,n) in enumerate(seg):
    nf=int(round((b-a)*FPS)); pieces.append(enc(['-ss',f'{a:.4f}','-i',SRC,'-frames:v',str(nf)],f'p{k}.mp4')); pieces.append(enc(['-framerate',str(FPS),'-i',fd+'/%05d.png','-frames:v',str(n)],f'i{k}.mp4')); total+=nf+n
pieces.append(enc(['-ss',f'{t_prev:.4f}','-i',SRC],'pz.mp4'))
open(WK+'/list.txt','w').write(''.join(f"file '{WK}/{p}'\n" for p in pieces))
r=subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',WK+'/list.txt','-i',WK+'/new.wav','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','160k','-ar','48000','-movflags','+faststart',OUT],capture_output=True)
if r.returncode: print(r.stderr.decode()[-1500:]); sys.exit(1)
json.dump(REPORT,open(S+'/inserted.json','w'),ensure_ascii=False,indent=1); print(json.dumps(REPORT,ensure_ascii=False,indent=1))
