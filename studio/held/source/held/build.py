import os
HERE=os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
ref=open(os.path.join(HERE,'..','..','reference','clay-sea.html')).read()
def sect(name, end=None):
    i=ref.index(name); i=ref.rindex('/*',0,i)
    j=ref.index(end,i) if end else ref.index('\n/* ───',i+10)
    return ref[i:j]
noise=sect('noise (CPU)'); rend=sect(' renderer '); mats=sect(' materials '); helpers=sect('geometry helpers'); post=sect(' post: ','function draw(f){')
post=post.replace('aoMat=pm(DEPTH+`uniform vec2 uRes; varying vec2 vUv;','aoMat=pm(DEPTH+`uniform vec2 uRes; uniform float uAOs; varying vec2 vUv;').replace('float R=.24, ssr','float R=.24*uAOs, ssr').replace("gl_FragColor=vec4(vec3(max(0.,1.-sum*5.*R/22.*1.9)),1.); }`, Object.assign({},U));","gl_FragColor=vec4(vec3(max(0.,1.-sum*5.*R/22.*1.9)),1.); }`, Object.assign({uAOs:{value:1}},U));")
assert 'uAOs:{value:1}' in post
import json
newton='const NEWTON="'+open('newton.b64').read().strip()+'";\n'
narr=newton+'const NARR='+json.dumps(json.load(open('narration_timing.json')),ensure_ascii=False)+';\n'
body=noise+'\n'+rend+'\n'+mats+'\n'+helpers+'\n'+post+'\n'+narr+open('app.js').read()
open('index.html','w').write(open('head.html').read()+body+'\n})();\n</script>\n'); print(len(body))
