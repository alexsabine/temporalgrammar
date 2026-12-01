import json, wave, subprocess, numpy as np
from piper import PiperVoice, SynthesisConfig
P='/tmp/claude-0/x/piper/'; v=PiperVoice.load(P+'en_GB-vctk-medium.onnx',P+'en_GB-vctk-medium.onnx.json'); SID=json.load(open(P+'en_GB-vctk-medium.onnx.json'))['speaker_id_map']['p288']; SR=22050
BT=60/92; BAR=4*BT
def synth(t,**kw):
    a=np.concatenate([c.audio_int16_array for c in v.synthesize(t,syn_config=SynthesisConfig(speaker_id=SID,length_scale=1.16,**kw))]).astype(np.float32)/32768
    nz=np.nonzero(np.abs(a)>.004)[0]; return a[max(0,nz[0]-400):nz[-1]+1200]
def lumpiness(a):                          # how much one word stands out: loudest tenth-of-a-second against the typical one
    n=int(.1*SR); e=np.array([np.sqrt((a[i:i+n]**2).mean()) for i in range(0,len(a)-n,n//2)]); e=e[e>.01]; return float(e.max()/np.median(e))
def say(t):
    t=t.replace('“','').replace('”','').replace('’',"'").replace('Winnicott','Winnicot').replace('Beulah','Byoola').replace('Jung','Yoong').replace('Bowlby','Bole-bee').replace('Meins','Mines').replace('Tronick','Tronnick').replace('paediatrician','pediatrician')
    if False:         # several takes, more evenly spoken; keep the one in which no word jumps out
        takes=[synth(x,noise_scale=ns,noise_w_scale=nw) for x in (t,t.replace(', and',' and')) for ns,nw in ((.30,.45),(.40,.6),(.25,.35))]
        sc=[lumpiness(a) for a in takes]; print('last line takes, lumpiness:',np.round(sc,2)); return takes[int(np.argmin(sc))]
    return synth(t)
up=lambda t,g: np.ceil(t/g-1e-6)*g
N=json.load(open('script.json')); clips=[]; cues=[]; secs=[]; t=0.; rup=None
for pi,ch in enumerate(N):
    for i,s in enumerate(ch['text']):
        a=say(s); d=len(a)/SR; nw=len(s.split())
        if pi==0 and i==0: st=up(2.6*BAR,BAR)                         # the music has the first bars to itself
        elif i==0 and ch['id']=='b15': rup=int(np.ceil((t+.5)/BAR)); st=(rup+1)*BAR+BT   # the empty bar, then the voice a beat into the next
        elif i==0: st=up(t+2.4,BAR)                                    # a new passage begins on a bar line, after a clear breath
        else: st=up(t+pause,2*BT)                                      # a new sentence begins on the half-bar

        if i==0: p0=st
        clips.append((st,a)); cues.append([round(float(st),2),round(float(st+d),2),s]); t=st+d
        pause=min(2.3,.7+.06*nw)                                      # the longer the sentence, the longer the silence it has earned
    secs.append([ch['id'],round(float(p0),2),round(float(t),2)])
total=float(up(t+9,BAR)); wav=np.zeros(int(total*SR),np.float32)
for st,a in clips: i=int(st*SR); wav[i:i+len(a)]+=a
w=wave.open('voice.wav','wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(wav,-1,1)*32767).astype(np.int16).tobytes()); w.close()
subprocess.run(['ffmpeg','-y','-loglevel','error','-i','voice.wav','-af','asetrate=22050*0.945,aresample=44100,atempo=1/0.945,bass=g=2.5:f=180,equalizer=f=3000:t=q:w=1.2:g=2.5,treble=g=-1:f=7000,acompressor=threshold=-22dB:ratio=3:attack=6:release=120:makeup=3,aecho=0.85:0.5:24|41:0.07|0.04,loudnorm=I=-16:TP=-1.5','-ar','44100','-ac','1','voice_m.wav'],check=True)
json.dump({'total':round(total,2),'cues':cues,'secs':secs,'rup':rup},open('timing.json','w'),ensure_ascii=False); print(round(total,1),'rupture bar',rup); print(secs)
