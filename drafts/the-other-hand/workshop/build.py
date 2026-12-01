# Rebuild the page after the narration changes: python3 build.py   (copies the current narration, timing and script from the folder above, and any downloaded pictures)
import json, os, shutil
H=os.path.dirname(os.path.abspath(__file__)); U=os.path.dirname(H)
s=open(H+'/index.src.html').read(); T=json.load(open(U+'/timing.json')); N=json.load(open(U+'/script.json')); MJ=json.load(open(U+'/maths.json'))
open(H+'/index.html','w').write(s.replace('/*TIMING*/null',json.dumps(T,ensure_ascii=False)).replace('/*SCRIPT*/null',json.dumps(N,ensure_ascii=False)).replace('/*MATHS*/null',json.dumps(MJ)))
shutil.copy(U+'/the-other-hand-narrated.mp3',H+'/story.mp3'); json.dump(T,open(H+'/story_timing.json','w'),ensure_ascii=False)
try:
    from PIL import Image
    for k in ('los_forge','urizen','los_door'):
        p=H+'/dl/'+k+'.raw'
        if os.path.exists(p) and os.path.getsize(p)>100000:
            try: im=Image.open(p).convert('RGB'); im.thumbnail((1400,1400)); im.save(H+'/img/'+k+'.jpg',quality=88); print(k,im.size)
            except Exception as e: print(k,'not an image',e)
except ImportError: pass
print('built: narration',T['total'],'s; blows at',T['strikes'])
