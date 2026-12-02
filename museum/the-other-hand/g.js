const {chromium}=require('playwright');(async()=>{const b=await chromium.launch({args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']});
const sizes={desk:[1280,720],land:[844,390],phone:[390,844]}; const which=process.argv[2]||'desk'; const [W,H]=sizes[which]; const pre=which==='desk'?'':which+'_';
const p=await b.newPage({viewport:{width:W,height:H}});const errs=[];p.on('pageerror',e=>errs.push('PAGEERR '+e.message+' '+(e.stack||'').split('\n')[1]));p.on('console',m=>{if(m.type()==='error'&&!/404/.test(m.text()))errs.push(m.text())});
await p.addInitScript(()=>{window.__TEST={}});await p.goto('http://localhost:8791/index.html');await p.waitForFunction('window.__workshop&&window.__workshop.game',{timeout:60000});await p.waitForTimeout(1200);
const S=n=>p.screenshot({path:__dirname+'/shots/'+pre+n+'.png'});
if(which==='desk'){ const pk=await p.evaluate(()=>window.__workshop.plates.PK); if(pk){ await p.evaluate(t=>window.__workshop.shot(t),pk[1]-2.2); await S('plate_PK'); } }
await p.evaluate(()=>{const w=window.__workshop; w.play(); w.game.G.card=false;});
const ev=f=>p.evaluate(f);
// cold on the anvil
await ev(()=>{const w=window.__workshop; w.act('anvil'); w.advance(3); w.game.snap();}); await S('game_cold'); await ev(()=>{const w=window.__workshop; w.act('strike',.8); w.advance(.25); w.game.snap();}); await S('game_cracked_blow');
// heat into the band
await ev(()=>{const w=window.__workshop; w.act('fire'); w.advance(1); let n=0; while(w.game.tipT()<1330&&n++<3000){ if(n%30==0) w.act('pump'); step(1/30);} w.act('anvil'); w.advance(1.6); w.game.snap();}); await S('game_in_band');
await ev(()=>{const w=window.__workshop; w.act('strike',.9); w.advance(.2); w.game.snap();}); await S('game_perfect_blow'); console.log('after blow',JSON.stringify(await ev(()=>window.__workshop.game.state())));
await ev(()=>{const w=window.__workshop; w.look([-1.25,1.05,-.55],[-.9,.78,-1.0]);}); await S('anvil_reflections');
// too hot
await ev(()=>{const w=window.__workshop; w.act('fire'); w.advance(1); let n=0; while(w.game.tipT()<1600&&n++<6000){ if(n%30==0) w.act('pump'); step(1/30);} w.act('anvil'); w.advance(1.2); w.game.snap();}); await S('game_too_hot'); console.log('hot',JSON.stringify(await ev(()=>window.__workshop.game.state())));
// a whole object by the scripted player
const t0=Date.now(); const r=await ev(()=>{const w=window.__workshop; w.game.newObject(0); return w.game.auto(1380,3);}); console.log('auto',JSON.stringify(r),'ms',Date.now()-t0); await S('game_score_card');
await ev(()=>{const w=window.__workshop; document.getElementById('gscore').style.display='none'; w.advance(1.5); const v=boardView(); w.look([v[0],v[1],v[2]],[v[3],v[4],v[5]]);}); await S('game_score_board');
if(which==='desk'){ await ev(()=>{const w=window.__workshop; w.game.newObject(0); for(let i=0;i<750;i++) step(1/30); w.advance(.1); w.look([-1.2,1.35,-.9],[-2.4,1.15,-2.2]);}); await S('fire_idle'); await ev(()=>{const w=window.__workshop; for(let i=0;i<750;i++){ if(i%30==0) w.act('pump'); step(1/30);} w.advance(.1); w.look([-1.2,1.35,-.9],[-2.4,1.15,-2.2]);}); await S('fire_full_blast'); console.log('frame ms',await ev(()=>window.__workshop.timeFrames(40)),'grid',await ev(()=>window.__workshop.fire.grid),'env',await ev(()=>window.__envErr||'ok')); }
console.log('ERRORS',JSON.stringify(errs));await b.close()})().catch(e=>{console.error(e);process.exit(1)});
