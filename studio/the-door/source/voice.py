import json, wave, subprocess, numpy as np
from piper import PiperVoice, SynthesisConfig
import os; P=os.environ.get('FILM_VOICE','/tmp/claude-0/-home-user/7139805f-d010-54dd-8f06-ab18066e0d22/scratchpad/films/piper/'); v=PiperVoice.load(P+'en_GB-vctk-medium.onnx',P+'en_GB-vctk-medium.onnx.json'); SID=json.load(open(P+'en_GB-vctk-medium.onnx.json'))['speaker_id_map']['p288']; SR=22050
BPM=88; BT=60/BPM; BAR=4*BT
def say(t):
    t=t.replace('⟂','').strip().replace('’',"'").replace('Thel ','Thell ').replace('thro ','through ').replace('Nights','Night\'s').replace('Times Ocean','Time\'s Ocean').replace('drownd','drowned').replace('possess’d','possessed').replace('Los ','Loss ').replace('Los,','Loss,').replace('Los.','Loss.')
    a=np.concatenate([c.audio_int16_array for c in v.synthesize(t,syn_config=SynthesisConfig(speaker_id=SID,length_scale=1.16))]).astype(np.float32)/32768
    nz=np.nonzero(np.abs(a)>.004)[0]; return a[max(0,nz[0]-400):nz[-1]+1200]
up=lambda t,g: np.ceil(t/g-1e-6)*g
N=json.load(open('script.json')); clips=[]; cues=[]; secs=[]; strikes=[]; t=0.; hold=0
for pi,ch in enumerate(N):
    for i,s in enumerate(ch['text']):
        a=say(s); d=len(a)/SR; nw=len(s.split())
        if pi==0 and i==0: st=up(4*BAR,BAR)                      # the fire has the first bars to itself
        elif i==0: st=up(t+2.6+hold,2*BAR)                       # a new passage begins on a two-bar line
        else: st=up(t+pause+hold,BAR)                            # a new sentence begins on a bar line
        if i==0: p0=st
        clips.append((st,a)); cues.append([round(float(st),2),round(float(st+d),2),s.replace(' ⟂','')]); t=st+d; hold=0
        pause=min(2.3,.7+.06*nw)
        if '⟂' in s: k=up(t+.35,BAR); strikes.append(round(float(k),3)); hold=float(k-t)+2*BAR-pause          # the blow falls on the next bar line, and rings for two bars
    secs.append([ch['id'],round(float(p0),2),round(float(t),2)])
total=float(up(t+10,BAR)); wav=np.zeros(int(total*SR),np.float32)
for st,a in clips: i=int(st*SR); wav[i:i+len(a)]+=a
w=wave.open('voice.wav','wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(wav,-1,1)*32767).astype(np.int16).tobytes()); w.close()
subprocess.run(['ffmpeg','-y','-loglevel','error','-i','voice.wav','-af','asetrate=22050*0.945,aresample=44100,atempo=1/0.945,bass=g=2.5:f=180,equalizer=f=3000:t=q:w=1.2:g=2.5,treble=g=-1:f=7000,acompressor=threshold=-22dB:ratio=3:attack=6:release=120:makeup=3,aecho=0.85:0.5:24|41:0.07|0.04,loudnorm=I=-16:TP=-1.5','-ar','44100','-ac','1','voice_m.wav'],check=True)
json.dump({'total':round(total,2),'cues':cues,'secs':secs,'strikes':strikes,'bpm':BPM},open('timing.json','w'),ensure_ascii=False); print(round(total,1),strikes); print(secs)
