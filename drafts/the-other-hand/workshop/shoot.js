const {chromium}=require('playwright'); const fs=require('fs');
(async()=>{ const b=await chromium.launch({args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']});
 const mode=process.argv[2]||'desk'; const vp={desk:{width:1280,height:720},phone:{width:390,height:844},land:{width:844,height:390}}[mode]; const pre=mode==='desk'?'':mode+'_';
 const p=await b.newPage({viewport:vp}); const errs=[]; p.on('pageerror',e=>errs.push('PAGEERR '+e.message)); p.on('console',m=>{ if(m.type()==='error'&&!/404/.test(m.text())) errs.push('CONSOLE '+m.text()); });
 await p.addInitScript(()=>{ window.__TEST={}; }); await p.goto('http://localhost:8791/index.html'); await p.waitForFunction('window.__workshop',{timeout:60000}); await p.waitForTimeout(1500);
 const T=JSON.parse(fs.readFileSync(__dirname+'/story_timing.json')); const W=await p.evaluate(()=>({pl:window.__workshop.plates}));
 const shots=[]; if(mode==='desk'){ shots.push(['story_000_start',2]); T.secs.forEach(s=>shots.push(['story_'+s[0],s[1]+4])); shots.push(['story_strike1',T.strikes[0]+.12],['story_strike2',T.strikes[1]+.12],['story_door',T.secs.find(s=>s[0]==='c6')[1]+12],['story_quench',T.secs.find(s=>s[0]==='c4')[1]-.6]); }
 for(const k of Object.keys(W.pl)) { const [a,e]=W.pl[k]; if(k!=='P3') shots.push([pre+'plate_'+k,e-2.0]); else shots.push([pre+'plate_'+k,await p.evaluate(()=>window.__workshop.cE('c3',8)-.3)]); }
 shots.sort((a,b)=>a[1]-b[1]);
 for(const [n,t] of shots){ const s=await p.evaluate(t=>window.__workshop.shot(t),t); console.log(n,JSON.stringify(s)); await p.screenshot({path:__dirname+`/shots/${n}.png`}); }
 if(mode==='desk'){ const r=await p.evaluate(()=>{ const w=window.__workshop; w.shot(30); w.play(); const lo=w.probe(14,0); w.look([-1.45,1.25,-1.2],[-2.4,1.15,-2.2]); return lo; }); await p.screenshot({path:__dirname+'/shots/fire_low_blast.png'});
   const hi=await p.evaluate(()=>{ const w=window.__workshop; const e=w.probe(24,1.0); w.look([-1.45,1.25,-1.2],[-2.4,1.15,-2.2]); return e; }); await p.screenshot({path:__dirname+'/shots/fire_high_blast.png'});
   const puff=(e)=>{ const x=e.slice(-450), m=x.reduce((a,b)=>a+b,0)/x.length, y=x.map(v=>v-m); let best=0,bl=0; for(let lag=3;lag<90;lag++){ let c=0; for(let i=0;i+lag<y.length;i++) c+=y[i]*y[i+lag]; if(c>best){ best=c; bl=lag; } } const v=y.reduce((a,b)=>a+b*b,0); return {hz:bl?30/bl:0, strength:best/v, mean:m}; };
   console.log('PUFF low',JSON.stringify(puff(r)),'high',JSON.stringify(puff(hi)));
   console.log('FRAME ms',await p.evaluate(()=>window.__workshop.timeFrames(40)),'grid',await p.evaluate(()=>window.__workshop.fire.grid));
   await p.evaluate(()=>{ const w=window.__workshop; w.act('anvil'); w.advance(1.2); }); await p.screenshot({path:__dirname+'/shots/play_hot_on_anvil.png'});
   await p.evaluate(()=>{ window.__workshop.act('goto',0); }); for(let i=0;i<40;i++) await p.evaluate(()=>window.__workshop.advance(.05)); await p.screenshot({path:__dirname+'/shots/play_los_painting.png'}); }
 console.log('ERRORS',JSON.stringify(errs)); await b.close(); })().catch(e=>{ console.error(e); process.exit(1); });
