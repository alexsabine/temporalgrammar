/* "Strike while the iron is hot": the forge as a game. It shares the room, the fire and the iron with the story; nothing in the physics is changed.
   The idea it teaches is the story's: each glance at the glow is a noisy reading, waiting gathers readings, and you must choose how sure is sure enough before you strike.
   Rules. The iron moves under the hammer only between about 1150 K and 1450 K (orange to straw yellow). Colder, a blow does nothing and below 1000 K it cracks the bar.
   Hotter than about 1550 K the iron burns. The colour on the bar is the true Planck colour of its temperature; the "glances" trace adds seeded noise to that true value,
   as glare and scale do to the eye. All chance in the game comes from one seeded generator, so a filmed game repeats exactly. */
const BAND=[1150,1450], RIPE=1300, BURNK=1550, CRACKK=1000;
const OBJ=[{name:'a hook',need:8},{name:'a leaf',need:12},{name:'a ring',need:16}];
const G={i:0,prog:0,good:0,bad:0,cracks:0,burns:0,streak:0,best:0,heats:1,outT:null,waits:[],hits:[],done:false,msg:'',msgT:0,flash:0,flashCol:'',kick:0,close:0,trace:true,glance:[],gAcc:0,burnAcc:0,bar:0,score:null,card:true,holdT:null};
let GR=rng(1978);
const tipT=()=>{ let m=0; const T=S.bar.T; for(let i=0;i<34;i++) if(T[i]>m) m=T[i]; return m; };
const gsay=(m,sec)=>{ G.msg=m; G.msgT=sec||2.6; };
/* ── the page furniture of the game ── */
{ const st=document.createElement('style'); st.textContent=`
#hud{position:absolute;left:50%;top:10px;transform:translateX(-50%);text-align:center;color:#fffdf8;font-style:italic;text-shadow:0 1px 3px rgba(0,0,0,.7);pointer-events:none;display:none;max-width:92%}
#hud b{font-weight:400;font-size:21px;font-style:normal} #hud .pips{letter-spacing:3px;font-style:normal;color:#e8b43c;font-size:17px} #hud .msg{font-size:19px;min-height:1.4em;color:#ffe9a8}
#gtrace{position:absolute;right:10px;bottom:10px;width:230px;height:120px;background:rgba(255,253,248,.93);border:1px solid #d9cfae;display:none}
#gflash{position:absolute;inset:0;pointer-events:none;opacity:0}
#gcard,#gscore{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);background:rgba(255,253,248,.97);border:1px solid #c9a44a;padding:16px 20px;max-width:min(460px,92%);font-size:16px;line-height:1.45;display:none;text-align:left}
#gcard h2,#gscore h2{font-weight:400;margin:0 0 8px;font-size:22px} #gcard p,#gscore p{margin:6px 0} #gscore .n{font-size:19px}
body.play #title,body.play #pyro{display:none!important} body.play #enough,body.play #enough-l{display:none!important}
@media (max-height:480px){ #hud b{font-size:16px} #hud .msg{font-size:15px} #gtrace{width:170px;height:84px} #gcard,#gscore{font-size:14px;padding:10px 14px} }
@media (max-width:480px){ #gtrace{width:150px;height:84px} }`; document.head.appendChild(st);
  const stg=$('stage'), mk=(tag,id,html)=>{ const e=document.createElement(tag); e.id=id; if(html) e.innerHTML=html; stg.appendChild(e); return e; };
  mk('div','gflash'); mk('div','hud','<b id="gobj"></b><div class="pips" id="gpips"></div><div class="msg" id="gmsg"></div>'); const c=mk('canvas','gtrace'); c.width=460; c.height=240;
  mk('div','gcard','<h2>Strike while the iron is hot</h2><p>1. Pull the bellows and watch the colour of the iron climb.</p><p>2. When you judge it straw yellow, carry it to the anvil and strike. Too cold and it will not move, or cracks. Too hot and it burns.</p><p>3. It cools as you work. Decide when to go back to the fire.</p><p><button id="gstart" class="go">Start</button></p>');
  mk('div','gscore','<h2 id="gs1"></h2><p class="n" id="gs2"></p><p id="gs3"></p><p><button id="gnext" class="go">Next</button> <button id="gagain">Again</button> <button id="ghigher">Try a higher bar</button> <button id="glower">Try a lower bar</button></p>');
  const tb=document.createElement('button'); tb.id='gtr'; tb.className='play on'; tb.textContent='Glances'; $('bar').insertBefore(tb,$('board')); tb.onclick=()=>{ G.trace=!G.trace; tb.classList.toggle('on',G.trace); };
  $('gstart').onclick=()=>{ G.card=false; $('gcard').style.display='none'; }; $('gnext').onclick=()=>newObject(Math.min(OBJ.length-1,G.i+1)); $('gagain').onclick=()=>newObject(G.i);
  $('ghigher').onclick=()=>{ G.bar=1; newObject(G.i); gsay('This time, wait until you are surer.',4); }; $('glower').onclick=()=>{ G.bar=-1; newObject(G.i); gsay('This time, strike on your first good guess.',4); }; }
function newObject(i){ G.i=i; G.prog=0; G.good=0; G.bad=0; G.cracks=0; G.burns=0; G.streak=0; G.heats=1; G.outT=null; G.waits=[]; G.hits=[]; G.done=false; G.score=null; G.glance=[]; S.bar=makeBar(); S.place='fire'; S.from='fire'; S.move=1; S.blows=0; S.swing=null; ev.length=0; $('gscore').style.display='none'; sheetDirty=true; gsay('Make '+OBJ[i].name+': '+OBJ[i].need+' good blows.',4); }
/* ── sound: a struck free bar rings at 1, 2.756, 5.404 and 8.933 times its lowest tone; a cold blow is a short dull knock ── */
function gSound(kind,power){ if(!AC){ try{ AC=new (window.AudioContext||window.webkitAudioContext)(); soundOn=true; $('sound').classList.add('on'); }catch(e){ return; } } if(!soundOn) return; const t0=AC.currentTime, out=AC.createGain(); out.gain.value=.22*(.5+power); out.connect(AC.destination);
  if(kind==='cold'){ const o=AC.createOscillator(), g=AC.createGain(); o.frequency.setValueAtTime(190,t0); o.frequency.exponentialRampToValueAtTime(70,t0+.12); g.gain.setValueAtTime(1,t0); g.gain.exponentialRampToValueAtTime(.001,t0+.16); o.connect(g); g.connect(out); o.start(t0); o.stop(t0+.2); return; }
  [[1,1,1.6],[2.756,.6,1.1],[5.404,.34,.7],[8.933,.15,.4]].forEach(([r,a,d])=>{ const o=AC.createOscillator(), g=AC.createGain(); o.frequency.value=(kind==='ripe'?620:540)*r; g.gain.setValueAtTime(a,t0); g.gain.exponentialRampToValueAtTime(.001,t0+d); o.connect(g); g.connect(out); o.start(t0); o.stop(t0+d+.05); }); }
/* ── the rules, hooked onto the forge's own functions ── */
const _setPlace=setPlace; setPlace=function(p){ const was=S.place; _setPlace(p); if(mode!=='play'||S.place===was) return; if(p==='anvil') G.outT=S.t+.75; if(p==='fire'&&was!=='fire') G.heats++; };
const _strikeNow=strikeNow; strikeNow=function(v){ if(mode!=='play') return _strikeNow(v); const on=S.place==='anvil'&&S.move>=1, T=tipT(), power=(v-VMIN)/(VMAX-VMIN); G.kick=.5+.6*power; if(navigator.vibrate) try{ navigator.vibrate(on?25:8); }catch(e){}
  if(!on){ gSound('cold',power); gsay('The iron is not on the anvil.'); return {hit:false,e:.72,T:288}; }
  const wait=G.outT===null?0:Math.max(0,S.t-G.outT), inBand=T>=BAND[0]&&T<=BAND[1]; if(!G.done){ G.waits.push(wait); G.hits.push(inBand?1:0); }
  if(inBand){ const r=blow(S.bar,.03+.011*G.prog+.01*GR(),v); S.blows++; S.last=r; G.prog++; G.good++; G.streak++; G.best=Math.max(G.best,G.streak); const ripe=Math.abs(T-RIPE)<55, n=Math.round(30+70*power);
    for(let k=0;k<n;k++){ const a=GR()*TAU, sp=1.2+3.6*GR(); sparks.push({p:[ANV.x-.15,ANV.top+.02,ANV.z],v:[Math.cos(a)*sp,1.0+2.8*GR(),Math.sin(a)*sp],d:(2+5*GR())*1e-4,T:Math.max(T,1300)}); }
    gSound(ripe?'ripe':'ring',power); if(ripe){ G.flash=1; G.flashCol='rgba(232,180,60,.26)'; gsay('The ripe moment.'+(G.streak>2?'  '+G.streak+' in a row.':'')); } else gsay(G.streak>2?G.streak+' in a row.':'Good.',1.6);
    if(G.prog>=OBJ[G.i].need&&!G.done) finish(); return r; }
  G.streak=0; G.bad++;
  if(T<BAND[0]){ gSound('cold',power); for(let k=0;k<8;k++){ const a=GR()*TAU; sparks.push({p:[ANV.x-.15,ANV.top+.02,ANV.z],v:[Math.cos(a)*.8,.6,Math.sin(a)*.8],d:6e-4,T:900}); } if(T<CRACKK){ G.cracks++; addCrack(); G.flash=.7; G.flashCol='rgba(40,40,46,.5)'; gsay('Too cold: it has cracked. Back to the fire.',3.2); } else gsay('Too cold to move. Back to the fire.',2.6); }
  else { gSound('ring',power); G.burns++; G.flash=.8; G.flashCol='rgba(255,255,255,.5)'; for(let k=0;k<60;k++){ const a=GR()*TAU, sp=2+4*GR(); sparks.push({p:[ANV.x-.15,ANV.top+.03,ANV.z],v:[Math.cos(a)*sp,2+3*GR(),Math.sin(a)*sp],d:2e-4,T:1900}); } gsay('Too hot: it sparkles and burns away.',3); }
  return {hit:true,e:.6,T}; };
const cracks=new THREE.Group(); scene.add(cracks);
function addCrack(){ const m=new THREE.Mesh(new THREE.BoxGeometry(.004,.002,.045),new THREE.MeshBasicMaterial({color:0x050505})); m.position.set(ANV.x-.2+.03+.03*cracks.children.length,ANV.top+.02,ANV.z); m.rotation.y=.3; cracks.add(m); }
function finish(){ G.done=true; const n=G.waits.length, w=G.waits.reduce((a,b)=>a+b,0)/Math.max(1,n), right=G.hits.reduce((a,b)=>a+b,0)/Math.max(1,n); G.score={wait:w,right,n,cracks:G.cracks,burns:G.burns,heats:G.heats,best:G.best};
  $('gs1').textContent='You made '+OBJ[G.i].name+'.'; $('gs2').textContent='You struck after '+w.toFixed(1)+' seconds on average, and were right '+Math.round(right*10)+' times in 10.';
  $('gs3').textContent=(right>=.9?(w>3?'Slower and surer: few wasted blows, and more heats to pay for them.':'Quick and sure: that is a smith.'):(w<2?'Quicker and less sure: some blows fell on iron that was not ready.':'You waited, and still misjudged: the glow is a noisy witness.'))+' Heats used: '+G.heats+'. Cracks: '+G.cracks+'. Burns: '+G.burns+'. The board shows where you stand.';
  $('gscore').style.display='block'; $('gnext').style.display=G.i<OBJ.length-1?'':'none'; sheetDirty=true; boardPlayAt=-9; cracks.clear(); }
const _step=step; step=function(dt){ _step(dt); if(mode!=='play') return; G.msgT-=dt; G.flash=Math.max(0,G.flash-dt*2.2); G.kick=Math.max(0,G.kick-dt*4); const T=tipT();
  if(S.place==='fire'&&T>BURNK){ G.burnAcc+=dt; if(G.burnAcc>1.2){ G.burnAcc=0; G.burns++; gsay('It is burning in the fire. Take it out.',2.5); for(let k=0;k<20;k++){ const a=GR()*TAU; sparks.push({p:[FIREP[0]+.1,FIREP[1]+.1,FIREP[2]],v:[Math.cos(a)*1.5,2+2*GR(),Math.sin(a)*1.5],d:2e-4,T:1900}); } } } else G.burnAcc=0;
  G.gAcc+=dt; if(G.gAcc>=.25){ G.gAcc=0; const glare=S.place==='fire'?1.5:1; G.glance.push(T+glare*95*(GR()+GR()+GR()-1.5)*1.15); if(G.glance.length>60) G.glance.shift(); } };
/* ── the close view at the anvil ── */
const _freeCam=freeCam; const CP=new THREE.Vector3(), CT=new THREE.Vector3();
freeCam=function(){ _freeCam(); const want=(mode==='play'&&!view&&S.place==='anvil')?1:0; G.close+=(want-G.close)*.08; if(G.close<.002){ if(cam.fov!==baseFov()){ cam.fov=baseFov(); cam.updateProjectionMatrix(); } return; }
  const e=ez(G.close), port=cam.aspect<1; CP.set(ANV.x-.06,port?1.62:1.3,ANV.z+(port?.95:.66)); CT.set(ANV.x-.06,.83,ANV.z); const k=G.kick*.012; cam.position.lerp(CP,e); cam.position.y+=k*Math.sin(S.t*90); cam.position.x+=k*Math.cos(S.t*70);
  const dir=new THREE.Vector3(); cam.getWorldDirection(dir); const cur=cam.position.clone().add(dir.multiplyScalar(1.2)); cam.lookAt(cur.lerp(CT,e)); const f=baseFov()+(40-baseFov())*e; if(Math.abs(cam.fov-f)>.05){ cam.fov=f; cam.updateProjectionMatrix(); } };
function baseFov(){ return cam.aspect<1?70:(stage.clientHeight<420?46:52); }
/* ── what the player sees of the game ── */
function gDraw(){ const play=mode==='play'; $('hud').style.display=play&&!view?'block':'none'; $('gtrace').style.display=play&&G.trace?'block':'none'; $('gcard').style.display=play&&G.card?'block':'none'; if(!play){ $('gscore').style.display='none'; return; }
  const o=OBJ[G.i]; $('gobj').textContent='Forge '+o.name; $('gpips').textContent='●'.repeat(G.prog)+'○'.repeat(Math.max(0,o.need-G.prog))+'   heat '+G.heats; $('gmsg').textContent=G.msgT>0?G.msg:''; const fl=$('gflash'); fl.style.opacity=G.flash; fl.style.background=G.flashCol;
  if(G.trace){ const c=$('gtrace'), g=c.getContext('2d'), w=c.width, h=c.height, Y=K=>h-18-clamp((K-800)/900,0,1)*(h-40); g.fillStyle='#fffdf8'; g.fillRect(0,0,w,h); g.fillStyle='rgba(232,180,60,.3)'; g.fillRect(0,Y(BAND[1]),w,Y(BAND[0])-Y(BAND[1])); g.fillStyle='#14202a'; g.font='italic 22px Georgia'; g.fillText('workable',8,Y(BAND[1])+24); g.fillText('your glances',8,h-4);
    if(G.bar){ g.strokeStyle='#0d7a70'; g.setLineDash([8,6]); g.lineWidth=3; const yb=Y(G.bar>0?1330:1180); g.beginPath(); g.moveTo(0,yb); g.lineTo(w,yb); g.stroke(); g.setLineDash([]); }
    let run=0; G.glance.forEach((K,i)=>{ const x=w-(G.glance.length-1-i)*(w/60)-6; g.fillStyle='rgba(13,122,112,.55)'; g.beginPath(); g.arc(x,Y(K),5,0,7); g.fill(); }); const m=G.glance.slice(-8); if(m.length){ run=m.reduce((a,b)=>a+b,0)/m.length; g.strokeStyle='#b08014'; g.lineWidth=4; g.beginPath(); g.moveTo(w-70,Y(run)); g.lineTo(w,Y(run)); g.stroke(); } } }
const _render=render; render=function(tS,wall){ _render(tS,wall); gDraw(); };
/* the board in free play: where the player stands on the picture of plate four */
const _plateLive=plateLive; plateLive=function(b){ if(!G.score) return _plateLive(b); const x0=230,y0=700,x1=1440,y1=210, X=s=>x0+clamp(s/10,0,1)*(x1-x0), Y=r=>y0-clamp((r-.5)/.5,0,1)*(y0-y1); b.txt('quick, or sure?',800,96,62,INK,1); b.axes(x0,y0,x1,y1-30,1,1,'how long before the blow','how often right');
  const P=[MATHS.A.low,MATHS.A.middle,MATHS.A.high], pts=P.map(p=>[X(p.time),Y(p.right)]); b.line(pts,VIR,6,.8); P.forEach((p,i)=>{ b.dot(pts[i][0],pts[i][1],14,VIR,1); b.txt(['low bar','middle','high bar'][i],pts[i][0]+22,pts[i][1]+52,40,VIR,1,'left'); });
  const ux=X(G.score.wait), uy=Y(G.score.right); for(let j=0;j<12;j++){ const an=j*Math.PI/6; b.line([[ux+24*Math.cos(an),uy+24*Math.sin(an)],[ux+50*Math.cos(an),uy+50*Math.sin(an)]],GOLD,6,1); } b.dot(ux,uy,18,GOLD,1); b.txt('you: '+G.score.wait.toFixed(1)+' s, right '+Math.round(G.score.right*10)+' in 10',Math.min(1150,Math.max(620,ux+40)),uy<330?uy+96:uy-70,48,DGOLD,1);
  b.txt('the curve is the model of plate four, in its own units of time',800,860,36,INK,.75); };
/* controls: tap or click the picture at the anvil to strike; hold the Strike button to raise the hammer higher */
{ const sb=$('strike'); sb.onclick=null; const down=()=>{ G.holdT=performance.now(); }, up=()=>{ if(G.holdT===null) return; const p=clamp((performance.now()-G.holdT)/700,.25,1); G.holdT=null; swing(p); }; sb.addEventListener('pointerdown',down); sb.addEventListener('pointerup',up); sb.addEventListener('pointerleave',()=>{ G.holdT=null; });
  canvas.addEventListener('pointerup',e=>{ if(mode==='play'&&G.close>.8&&!G.card&&!G.done) swing(+$('power').value); }); }
const _toPlay=toPlay; toPlay=function(){ _toPlay(); newObject(G.i); G.card=true; $('lead').textContent=''; };
window.__workshop.game={ G, tipT, newObject, snap(){ G.close=1; freeCam(); render(1e9,S.t); }, state:()=>({obj:OBJ[G.i].name,prog:G.prog,need:OBJ[G.i].need,done:G.done,score:G.score,heats:G.heats,tip:Math.round(tipT())}),
  /* a scripted player, for tests: heats to about `at` kelvin, carries, and strikes `per` times a heat */
  auto(at,per,maxSec){ G.card=false; let guard=0, nx=0; const adv=(s)=>{ for(let i=0;i<Math.round(s*30);i++) step(1/30); }; while(!G.done&&S.t<1e5&&guard++<400){ if(S.place!=='fire'){ setPlace('fire'); adv(.9); } let t0=S.t; while(tipT()<at&&S.t-t0<(maxSec||120)){ if(S.t>=nx){ doPump(); nx=S.t+1; } adv(.2); } setPlace('anvil'); adv(.9); for(let k=0;k<per&&!G.done;k++){ swing(.8); adv(.7); } } freeCam(); render(1e9,S.t); return this.state(); } };
$('skip').onclick=()=>toPlay(); { const l=$('enough').previousElementSibling; if(l) l.id='enough-l'; }
