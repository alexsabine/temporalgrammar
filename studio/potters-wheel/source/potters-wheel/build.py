import os
HERE=os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
import re
ref=open(os.path.join(HERE,'..','..','reference','clay-sea.html')).read()
def sect(name, end=None):
    i=ref.index(name); i=ref.rindex('/*',0,i)
    j=ref.index(end,i) if end else ref.index('\n/* ───',i+10)
    return ref[i:j]
noise=sect('noise (CPU)'); rend=sect(' renderer '); mats=sect(' materials '); helpers=sect('geometry helpers'); post=sect(' post: ','function draw(f){')
head='''<meta charset="utf-8">
<title>The Potter's Wheel</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,600;1,9..144,400&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root{
  /* layout: full-bleed studio; stage rail left, instruments right, one caption card above a quiet control bar */
  --studio:#0b0a09; --ink:#f3ecdf; --ink-soft:rgba(243,236,223,.72); --panel:rgba(16,14,12,.56); --line:rgba(243,236,223,.2);
  --accent:#f0b45a; --bad:#e5604c; --slip:#b39b84;
  --display:"Fraunces",Georgia,"Times New Roman",serif; --mono:"DM Mono",ui-monospace,Menlo,Consolas,monospace;
  color-scheme:dark;
}
*{box-sizing:border-box}
html,body{height:100%;margin:0;background:var(--studio);color:var(--ink);overflow:hidden}
body{font:400 13px/1.45 var(--mono)}
#stage{position:fixed;inset:0;width:100%;height:100%;display:block;touch-action:none;cursor:grab}
#stage.touching{cursor:none}
.glass{background:var(--panel);border:1px solid var(--line);border-radius:16px;-webkit-backdrop-filter:blur(14px) saturate(1.2);backdrop-filter:blur(14px) saturate(1.2)}
.head{position:fixed;left:max(20px,env(safe-area-inset-left,0px));top:calc(16px + env(safe-area-inset-top,0px));pointer-events:none;text-shadow:0 1px 12px rgba(0,0,0,.6);max-width:min(44ch,60vw)}
.head h1{font:600 clamp(22px,3vw,34px)/1.05 var(--display);margin:0 0 6px;letter-spacing:-.01em;text-wrap:balance}
.head p{margin:0;color:var(--ink-soft)}
#key{display:grid;grid-template-columns:auto 1fr;gap:2px 10px;margin:4px 0 8px;font-size:12.5px}#key dt{color:var(--accent)}#key dd{margin:0;color:var(--ink)}
#caveat{font:italic 400 13.5px/1.35 var(--display);color:var(--ink)!important}
#weight{margin:0 0 7px;font:500 12.5px/1 var(--mono);color:var(--accent);letter-spacing:.02em}#weight[data-tone=bad]{color:var(--bad)}
.bar button:disabled{opacity:.35;cursor:default}
#glazes button{width:26px;height:26px;padding:0;border-radius:50%;background:var(--g);border:2px solid rgba(243,236,223,.35)}#glazes button[aria-pressed=true]{border-color:var(--ink);background:var(--g)}
#rail{position:fixed;left:max(16px,env(safe-area-inset-left,0px));top:50%;transform:translateY(-50%);margin:0;padding:16px 18px 16px 16px;list-style:none;display:flex;flex-direction:column;gap:13px;pointer-events:none;background:var(--panel);border:1px solid var(--line);border-radius:16px;-webkit-backdrop-filter:blur(14px);backdrop-filter:blur(14px)}
#rail li{display:grid;grid-template-columns:14px auto;column-gap:10px;align-items:baseline;opacity:.42;transition:opacity .4s}
#rail li::before{content:"";width:8px;height:8px;border-radius:50%;border:1.5px solid var(--ink);grid-row:1/3;align-self:center}
#rail li b{font:600 17px/1.1 var(--display)}
#rail li span{grid-column:2;font-size:11.5px;color:var(--ink-soft)}
#rail li[data-on="1"]{opacity:1}#rail li[data-on="1"]::before{background:var(--accent);border-color:var(--accent);box-shadow:0 0 0 5px rgba(240,180,90,.22)}
#rail li[data-on="done"]{opacity:.7}#rail li[data-on="done"]::before{background:var(--ink)}
.inst{position:fixed;right:max(16px,env(safe-area-inset-right,0px));top:calc(16px + env(safe-area-inset-top,0px));width:308px;padding:0;overflow:hidden}
#hud{display:block;width:100%;height:566px}
.dock{position:fixed;left:max(16px,env(safe-area-inset-left,0px));right:max(16px,env(safe-area-inset-right,0px));bottom:calc(16px + env(safe-area-inset-bottom,0px));display:flex;flex-direction:column;align-items:center;gap:10px;pointer-events:none}.dock>*{pointer-events:auto}
#card{width:min(720px,100%);padding:13px 20px 12px;text-align:center}
#card[data-tone=bad]{border-color:var(--bad)}#card[data-tone=warn]{border-color:var(--accent)}
#craft{font:400 clamp(16px,1.45vw,19px)/1.36 var(--display);margin:0;text-wrap:balance}
#people{margin:9px 0 0;color:var(--accent);font-size:13px;text-wrap:balance}
#people::before{content:"Between people · ";color:var(--ink-soft)}
#quote{margin:8px 0 0;font:italic 400 13.5px/1.4 var(--display);color:var(--ink-soft)}
.bar{width:100%;display:flex;flex-wrap:wrap;gap:10px 14px;align-items:center;padding:10px 14px;font-size:12.5px}
.bar button,.sheet button{font:500 12.5px/1 var(--mono);color:var(--ink);background:transparent;border:1px solid var(--line);border-radius:999px;padding:9px 13px;cursor:pointer;white-space:nowrap}
.bar button:hover{border-color:var(--ink-soft)}
.bar button[aria-pressed="true"]{background:var(--ink);color:#15120e;border-color:var(--ink)}
.bar button:focus-visible,.bar input:focus-visible,.sheet button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.seg{display:flex;gap:4px}.grow{flex:1 1 8px}
.pedal{display:flex;align-items:center;gap:10px;flex:1 1 240px;min-width:200px}
.pedal label{color:var(--ink-soft);white-space:nowrap}
#speed{flex:1;min-width:90px;accent-color:var(--accent);height:22px}
#rpm{font-variant-numeric:tabular-nums;min-width:8ch;color:var(--accent)}
#inst{display:none}
.sheet{position:fixed;inset:0;display:grid;place-items:center;background:rgba(0,0,0,.55);padding:20px;z-index:5}
.sheet[hidden]{display:none}
.sheet>div{max-width:680px;max-height:86vh;overflow:auto;padding:26px 30px;font:400 14.5px/1.55 Georgia,serif;color:var(--ink)}
.sheet h2{font:600 26px/1.1 var(--display);margin:0 0 10px}.sheet h3{font:500 12px/1 var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--accent);margin:20px 0 6px}
.sheet p{margin:0 0 9px}.sheet small{color:var(--ink-soft);font:400 12px/1.5 var(--mono)}
#chap{position:fixed;left:max(20px,env(safe-area-inset-left,0px));top:calc(58px + env(safe-area-inset-top,0px));margin:0;font:500 12.5px/1 var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--accent);text-shadow:0 1px 10px rgba(0,0,0,.7)}
#pull{position:fixed;left:max(26px,env(safe-area-inset-left,0px));top:calc(104px + env(safe-area-inset-top,0px));margin:0;max-width:min(31ch,42vw);font:italic 400 clamp(17px,1.7vw,23px)/1.3 var(--display);color:var(--ink);text-shadow:0 2px 16px rgba(0,0,0,.9),0 0 3px rgba(0,0,0,.8);transform:rotate(-3.2deg);transform-origin:left top;opacity:0;transition:opacity 1.1s;pointer-events:none;z-index:2;text-wrap:balance;white-space:pre-line}
#pull[data-on="1"]{opacity:.96}
#pull cite{display:block;margin-top:9px;font:500 11.5px/1.3 var(--mono);font-style:normal;letter-spacing:.04em;color:var(--accent)}
body:not([data-ui=film]) #pull{display:none}
#scale{position:fixed;right:max(24px,env(safe-area-inset-right,0px));top:calc(22px + env(safe-area-inset-top,0px));margin:0;text-align:right;font:400 13.5px/1.7 var(--mono);color:var(--ink-soft);text-shadow:0 1px 12px rgba(0,0,0,.9);opacity:0;transition:opacity .8s;pointer-events:none;z-index:2;font-variant-numeric:tabular-nums}#scale b{color:var(--ink);font-weight:500}#scale[data-on="1"]{opacity:1}body:not([data-ui=film]) #scale{display:none}
.linst{position:fixed;left:max(16px,env(safe-area-inset-left,0px));top:50%;transform:translateY(-34%);width:316px;padding:0;overflow:hidden;opacity:0;transition:opacity .8s;pointer-events:none}#lhud{display:block;width:100%;height:232px}
body[data-ui=film][data-left="1"] .linst{opacity:1}body:not([data-ui=film]) .linst{display:none}
#sub{position:fixed;left:50%;transform:translateX(-50%);bottom:calc(86px + env(safe-area-inset-bottom,0px));width:min(880px,calc(100% - 40px));margin:0;text-align:center;font:400 clamp(20px,2.3vw,30px)/1.32 var(--display);text-wrap:balance;color:var(--ink);text-shadow:0 2px 18px rgba(0,0,0,.95),0 0 3px rgba(0,0,0,.9);opacity:0;transition:opacity .45s;pointer-events:none}
#sub[data-on="1"]{opacity:1}
#fbar{position:fixed;left:max(16px,env(safe-area-inset-left,0px));right:max(16px,env(safe-area-inset-right,0px));bottom:calc(16px + env(safe-area-inset-bottom,0px));display:flex;gap:10px;align-items:center;padding:9px 12px;font-size:12.5px}
#fbar button,#start button{font:500 12.5px/1 var(--mono);color:var(--ink);background:transparent;border:1px solid var(--line);border-radius:999px;padding:9px 13px;cursor:pointer;white-space:nowrap}
#fbar button:focus-visible,#start button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
#fplay,#start .primary{background:var(--accent)!important;border-color:var(--accent)!important;color:#1a1206!important;min-width:76px}
#start button{font-size:14px;padding:12px 18px}
#track{position:relative;flex:1;height:22px;cursor:pointer;min-width:60px}
#ticks i{position:absolute;top:8px;height:6px;border-radius:3px;background:rgba(243,236,223,.16);box-shadow:inset -2px 0 0 var(--studio)}#ticks i[data-on=done]{background:rgba(243,236,223,.4)}#ticks i[data-on="1"]{background:rgba(243,236,223,.28)}
#fprog{position:absolute;left:0;top:8px;height:6px;border-radius:3px;background:var(--accent);pointer-events:none;mix-blend-mode:screen;opacity:.9}
#ftime{font-variant-numeric:tabular-nums;color:var(--ink-soft);white-space:nowrap}
body::after{content:"";position:fixed;inset:0;pointer-events:none;box-shadow:inset 0 0 0 0 #000;transition:box-shadow .8s;z-index:1}
body[data-slow="1"]::after{box-shadow:inset 0 0 220px 40px rgba(0,0,0,.55)}
body[data-slow="1"] #chap::after{content:"  ·  slow motion";color:var(--ink-soft)}
body:not([data-ui=film]) #fbar,body:not([data-ui=film]) #sub,body:not([data-ui=film]) #chap{display:none}
body[data-ui=film] .dock,body[data-ui=film] #rail,body[data-ui=film] #key,body[data-ui=film] #caveat{display:none}
body[data-ui=film] .inst{opacity:0;transition:opacity .8s;top:calc(16px + env(safe-area-inset-top,0px))}body[data-ui=film][data-gauge="1"] .inst{opacity:1}
body[data-ui=film] #hud{height:400px}
body[data-ui=start] .dock,body[data-ui=start] #rail,body[data-ui=start] .inst,body[data-ui=start] .head{display:none}
.glass,.sheet,#fbar,.dock,.inst,#rail,.head,#chap,#sub{z-index:2}.sheet{z-index:6}
#fail{position:fixed;inset:0;display:none;place-items:center;padding:24px;text-align:center;font:400 15px/1.5 var(--mono)}
@media (max-width:1000px){ #rail{display:none} .inst{width:260px} #hud{height:548px} #inst{display:inline-block} body.noinst .inst{display:none} }
@media (max-width:1000px){ .linst{display:none} }
@media (max-width:700px){ #pull{font-size:15px;max-width:70vw;top:calc(84px + env(safe-area-inset-top,0px))} #fprev,#fnext,#ftime{display:none} #sub{bottom:calc(78px + env(safe-area-inset-bottom,0px));font-size:19px} body[data-ui=film] .inst{display:none} #key,#caveat{display:none} .inst{display:none} body.noinst .inst{display:block;left:16px;right:16px;width:auto;top:70px} #card{padding:10px 14px} #craft{font-size:15px} #people{font-size:12px} #quote{display:none} .bar{gap:8px 8px;padding:8px 10px} .bar button{padding:8px 10px} .head p{display:none} }
@media (prefers-reduced-motion:reduce){ #rail li{transition:none} }
</style>
<canvas id="stage" aria-label="A potter's wheel seen from the potter's seat, with wet clay turning on it"></canvas>
<div class="head"><h1>The Potter’s Wheel</h1><dl id="key"><dt>The hand</dt><dd>the world outside: a parent, a teacher, whoever they lean on</dd><dt>The clay</dt><dd>another person, becoming</dd><dt>The wheel</dt><dd>time, and its pace</dd></dl><p id="caveat">Clay is passive. A child never is: active, capable, and full of meaning of their own.</p></div>
<ol id="rail" aria-label="Stages"></ol>
<div class="inst glass"><canvas id="hud" role="img" aria-label="Instruments: the clay cut through, the view from above, and how far each touch moves the clay"></canvas></div>
<p id="chap" aria-live="off"></p>
<blockquote id="pull" data-on="0"><span></span><cite></cite></blockquote>
<p id="scale" data-on="0"></p>
<div class="linst glass"><canvas id="lhud" role="img" aria-label="A graph of the arithmetic behind the current scene"></canvas></div>
<p id="sub" data-on="0" aria-live="polite"></p>
<div id="fbar" class="glass">
  <button id="fplay" type="button">Pause</button><button id="fprev" type="button" aria-label="Previous chapter">‹</button><button id="fnext" type="button" aria-label="Next chapter">›</button>
  <div id="track" role="group" aria-label="Chapters"><div id="ticks"></div><i id="fprog"></i></div>
  <span id="ftime">0:00 / 0:00</span>
  <button id="fsound" type="button" aria-pressed="true">Sound on</button>
  <button id="fexplore" type="button">Try it yourself</button>
</div>
<div id="start" class="sheet"><div class="glass" style="text-align:center;max-width:560px">
  <h2 style="font-size:38px;margin-bottom:12px">The Potter’s Wheel</h2>
  <p style="font:400 18px/1.45 var(--display)">How to use your weight beside another person: when to hold still, when to add more, when to learn from them, and when to let go.</p>
  <p><small>A ten-minute film with narration, then the wheel is yours. The narrator is a synthetic voice.</small></p>
  <p style="display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin-top:18px"><button id="beginFilm" type="button" class="primary">Begin the film</button><button id="beginExplore" type="button">Go straight to the wheel</button></p>
</div></div>
<div class="dock">
<div id="card" class="glass" aria-live="polite"><p id="weight" hidden></p><p id="craft"></p><p id="people"></p><p id="quote" hidden></p></div>
<div class="bar glass">
  <div class="seg" id="modes"><button type="button" data-m="design">Potter with a design</button><button type="button" data-m="absent">Absent potter</button><button type="button" data-m="good">Good-enough potter</button><button type="button" data-m="hands">Your hands</button></div>
  <div class="pedal"><label for="speed">Wheel</label><input id="speed" type="range" min="0" max="4" step="0.05" value="2.4"><span id="rpm">0 rpm</span></div>
  <button id="water" type="button" title="A wet sponge (W)">Water</button>
  <button id="cut" type="button">Cut free</button>
  <button id="fire" type="button">Fire</button>
  <div id="glazes" class="seg" role="group" aria-label="Glaze"></div>
  <button id="again" type="button">New clay</button>
  <span class="grow"></span>
  <div class="seg"><button id="lensP" type="button" aria-pressed="true">Potter’s seat</button><button id="lensA" type="button" aria-pressed="false">From above</button></div>
  <button id="inst" type="button">Instruments</button>
  <button id="about" type="button">About</button>
  <button id="tofilm" type="button">Watch the film</button>
</div>
</div>
<div class="sheet" id="sheet" hidden><div class="glass">
  <h2>What this is, and is not</h2>
  <p>One lump of clay, one wheel, one pair of hands. It is a way of seeing how one person shapes another without breaking them: by holding still, by pressing just enough, by going at the pace the other can bear, and by letting go.</p>
  <h3>The model</h3>
  <p>The pot is a stack of rings. Clay is never made or lost: whatever a touch frees, the rim rises to use. A touch is a meeting of two firmnesses. Each turn the clay moves a share of the way to the hand, and that share is <em>hand ÷ (hand + clay)</em>. Thick, drier clay holds its shape; a thin wet wall gives way to almost anything. This is the same rule a Kalman filter uses to weigh what it already believes against what arrives, and the same weighting the free energy principle calls precision.</p>
  <p>A still hand centres the clay, because once a turn the high side meets it. A moving hand does not. Speed throws anything off-centre further out and opens thin walls. Every change is counted; changes made and then unmade are the surplus, and they tire the clay.</p>
  <h3>What it leaves out</h3>
  <p><strong>What the clay “wants” is put in by this model.</strong> Each lump is given a form it yields to most easily, so that the meeting has two sides. Real clay wants nothing. And clay is compliant in a way no child is: it cannot refuse, imagine, or change the potter. The piece is about how to use weight with someone who can do all three, and the aim is that they come through as themselves.</p>
  <p><strong>The balance in the film</strong> is the potter’s weight divided by the clay’s firmness. At one, they are matched. One finding surprised me and is worth knowing: the potter who forces the clay does not read as heavy on the balance, because clay that is being forced resists harder. The harm shows as strain in the wall, not on the balance.</p>
  <p><strong>The voice</strong> is synthetic, and the same one as the museum films: Piper, model en_GB-vctk-medium, speaker p225, slowed a little, with light compression and room. It was trained on the CSTR VCTK Corpus (University of Edinburgh), CC BY 4.0. The corpus is recordings of real volunteers, so the voice is derived from a real person’s, though it is not presented as theirs.</p>
  <p>Real clay is far richer than this: it shears, it has grain and memory, it dries unevenly, and a potter uses two hands, a sponge and a rib at once. The numbers are the model’s own and are not measurements of clay or of people. The link to people is an analogy offered for teaching, not a finding.</p>
  <h3>Where the ideas come from</h3>
  <p>Holding, the good-enough carer and graduated failure: D. W. Winnicott (1953, 1960). Potential space, play, and the question never to be asked: Winnicott, Playing and Reality (1971). The hundred languages of children, and the image of the child as rich and capable: L. Malaguzzi, tr. L. Gandini. Against the learner as an empty vessel: P. Freire (1970). Centring as a way of life: M. C. Richards (1964). The fixed point: L. E. J. Brouwer (1911). The partial view: D. Haraway, Situated Knowledges (1988). The reading of the Now as an empty place between the settled past and the open future is an interpretation. Rousseau’s tutor in <em>Emile</em> (1762) arranges the child’s world with care; the “noble savage” is not his phrase. Blake’s quarrel with Rousseau is in <em>Jerusalem</em>, plate 52, “To the Deists”, where he also writes that a person “must continually be changed into his direct Contrary”. Equanimity ordinarily means evenness of mind; the sense used here, the past carried at its earned weight, is this film’s own. Lines on screen marked “after” are paraphrases; all quotations should be checked against your own editions. Surviving without retaliating: Winnicott (1969). The weighting of prior and evidence: R. E. Kalman (1960); K. Friston (2010). Reflection in action at the bench: D. Schön (1983). Enabling constraint: A. Juarrero (1999). The measure becoming the target: D. T. Campbell (1979); M. Strathern (1997). The wheel as a way of thinking about persons: M. C. Richards, Centering (1964). Counting change, the cut and the surplus follow a process reading (CRR), which is a way of reading, not a theorem. Quotations should be checked against your own editions.</p>
  <p><small>Renderer, clay shader, lens and grain follow the studio’s Clay Sea piece. three.js r158.</small></p>
  <button id="close" type="button">Close</button>
</div></div>
<div id="fail">This piece needs WebGL 2, which this browser or device has not made available.</div>
<script src="https://cdn.jsdelivr.net/npm/three@0.158.0/build/three.min.js"></script>
<script>
(function(){
'use strict';
const TEST = window.__TEST || null;
const canvas = document.getElementById('stage');
if (!window.THREE || !canvas.getContext('webgl2')) { document.getElementById('fail').style.display='grid'; return; }
'''
import json
NARR=json.load(open('narration_timing.json'))
narr='const NARR='+json.dumps(NARR,ensure_ascii=False)+';\n'
post=post.replace('aoMat=pm(DEPTH+`uniform vec2 uRes; varying vec2 vUv;','aoMat=pm(DEPTH+`uniform vec2 uRes; uniform float uAOs; varying vec2 vUv;').replace('float R=.24, ssr','float R=.24*uAOs, ssr').replace("gl_FragColor=vec4(vec3(max(0.,1.-sum*5.*R/22.*1.9)),1.); }`, Object.assign({},U));","gl_FragColor=vec4(vec3(max(0.,1.-sum*5.*R/22.*1.9)),1.); }`, Object.assign({uAOs:{value:1}},U));")
assert 'uAOs:{value:1}' in post and 'R=.24*uAOs' in post
body=noise+'\n'+rend+'\n'+mats+'\n'+helpers+'\n/* ───────────────────────── the clay model, and the demonstration ───────────────────────── */\n'+open('pot_model.js').read()+'\n'+open('demo_script.js').read()+'\nconst PotModel=window.PotModel, PotDemo=window.PotDemo;\n'+post+'\n'+narr+open('app.js').read()
open('index.html','w').write(head+body+'\n})();\n</script>\n')
print(len(head+body))
