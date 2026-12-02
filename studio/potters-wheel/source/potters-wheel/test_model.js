/* Checks on the clay model and the three potters. node test_model.js
   Each line is a stated property with PASS or FAIL. Illustrations from one implementation, not evidence about clay or people. */
const M=require('./pot_model.js'),D=require('./demo_script.js');const dt=1/60;let fails=0;
const ok=(name,cond,detail)=>{console.log((cond?'PASS ':'FAIL ')+name+(detail?'  ['+detail+']':''));if(!cond)fails++};
function run(kind,want,watch){const P=M.create(1,want),st={lam:0};let t=0;const tot=D.total(kind);let minS=0,maxOm=0,sumOm=0,nOm=0,vmin=9,vmax=0,sumP=0,against=0;
 while(t<tot+1){const a=D.at(kind,t,P,st,dt);if(a.cut&&!P.cut)P.cutFree();if(a.water&&!P._w){P.water();P._w=1}if(!a.water)P._w=0;P.step(dt,a.w,a.hand);t+=dt;
  minS=Math.min(minS,P.C-P.Cstar);if(!P.collapsed){const v=P.volume()/P.V0;vmin=Math.min(vmin,v);vmax=Math.max(vmax,v)}
  if(a.hand&&P.press>.02&&P.depth()>.05&&a.hand.type!=='hold'&&a.hand.type!=='top'){const om=P.omega();maxOm=Math.max(maxOm,om);sumOm+=om;nOm++;sumP+=P.press;if(P.withNow<-.3)against++}
  if(watch)watch(P,a,t,st)}
 return {P,st,minS,maxOm,meanOm:nOm?sumOm/nOm:0,meanP:nOm?sumP/nOm:0,against:nOm?against/nOm:0,vmin,vmax}}
const row=(tag,r)=>console.log('     '+tag.padEnd(16),'height',(r.P.H*10).toFixed(1)+'cm','strain',r.P.strained().toFixed(2),'surplus',(r.P.S||0).toFixed(2),'fit',r.P.fit().toFixed(2),'mean balance',r.meanOm.toFixed(2),'picture moved',(r.st.lam||0).toFixed(2),r.P.collapsed?'COLLAPSED:'+r.P.why:'');
// 1. one turn of contact moves the clay exactly the weighted share, and that share is a precision-weighted average
{const P=M.create(1,'jar');for(let j=0;j<P.M;j++){P.e[j]=0}const j0=25,old=P.ro[j0],target=old-.2;const p=Math.min(1,.2/.3),firm=P.firmAt(j0),K=2.5*p/(2.5*p+firm);
 let turned=0;const hand={on:true,type:'out',y:j0*P.DY,R:target,vy:0,vR:0};const w=2;const before=P.ro[j0];
 // hold K fixed for the check by measuring one small step and extrapolating: d = pen*(1-(1-K)^dth)
 P.step(dt,w,hand);const moved=before-P.ro[j0],pred=.2*(1-Math.pow(1-K,w*dt));ok('a step of contact moves the ring by gap x (1-(1-K)^turns)',Math.abs(moved-pred)<2e-4,'moved '+moved.toFixed(5)+' predicted '+pred.toFixed(5));
 const avg=(firm*old+2.5*p*target)/(firm+2.5*p);ok('one whole turn at that weight is the precision-weighted average of clay and hand',Math.abs((old+K*(target-old))-avg)<1e-9,'K '+K.toFixed(3)+' balance '+(K/(1-K)).toFixed(2));}
// 2. the three potters on the same lump
const g=run('good','bowl'),d=run('design','bowl'),a=run('absent','bowl');row('good-enough',g);row('with a design',d);row('absent',a);
ok('surplus S = C - C* is never negative, for any potter',Math.min(g.minS,d.minS,a.minS)>-1e-6);
ok('clay is conserved while the pot stands (within 0.5%)',g.vmin>.995&&g.vmax<1.005&&d.vmin>.995&&d.vmax<1.005,'good '+g.vmin.toFixed(4)+'..'+g.vmax.toFixed(4));
ok('the good-enough potter reaches the form the clay gives most easily',g.P.fit()>.75&&!g.P.collapsed,'fit '+g.P.fit().toFixed(2));
ok('the potter with a design leaves at least three times the strain',d.P.strained()>3*g.P.strained(),d.P.strained().toFixed(2)+' against '+g.P.strained().toFixed(2));
ok('the potter with a design overworks the clay more (surplus)',d.P.S>g.P.S*1.5,d.P.S.toFixed(2)+' against '+g.P.S.toFixed(2));
ok('the good-enough potter keeps her weight near the clay’s (mean balance between 0.4 and 1.6)',g.meanOm>.4&&g.meanOm<1.6,g.meanOm.toFixed(2));
ok('the potter with a design presses harder',d.meanP>g.meanP*1.3,d.meanP.toFixed(2)+' against '+g.meanP.toFixed(2));
ok('the potter with a design spends far more of the time against the clay',d.against>g.against*2,Math.round(d.against*100)+'% against '+Math.round(g.against*100)+'%');
console.log('     note: the designer’s balance reads '+d.meanOm.toFixed(2)+', much like the good-enough potter’s '+g.meanOm.toFixed(2)+'. Clay that is being forced resists harder, so the balance looks even. The difference shows as strain, not on the balance.');
ok('the good-enough potter’s picture moves to the clay; the designer’s does not',g.st.lam>.8&&!(d.st.lam>0),'moved '+g.st.lam.toFixed(2));
ok('with no hand at all the clay is lost',a.P.collapsed&&a.P.why==='wobble');
// 3. holding: a still hand centres, a moving one does not; lending weight settles a wobble
{const P=M.create(1,'bowl');let t=0;while(t<6){P.step(dt,3,{on:true,type:'out',y:.5,R:.88,vy:0,vR:0});t+=dt}const still=P.wobble();
 const Q=M.create(1,'bowl');t=0;while(t<6){Q.step(dt,3,{on:true,type:'out',y:.5,R:.88,vy:1.2,vR:1.2});t+=dt}ok('a still hand centres the clay and a moving hand does not',still<.02&&Q.wobble()>.08,'still '+still.toFixed(3)+' moving '+Q.wobble().toFixed(3));}
{let wb=0,wa=0;run('good','bowl',(P,a,t)=>{if(a.key==='wobble')wb=Math.max(wb,P.wobble());if(a.key==='lend_ease')wa=P.wobble()});ok('lent weight settles a wobble, and is then withdrawn',wb>.03&&wa<.012,'from '+wb.toFixed(3)+' to '+wa.toFixed(3));}
// 4. the same touch on a thick and a thin wall
{const P=M.create(1,'jar');const thick=2.5*.3/(2.5*.3+P.firmAt(10));const g2=run('good','jar');const Pt=g2.P;let jm=0,tm=9;for(let j=10;j<Pt.n()-2;j++){const t=Pt.ro[j]-Pt.ri[j];if(Pt.ri[j]>0&&t<tm){tm=t;jm=j}}const thin=2.5*.3/(2.5*.3+Pt.firmAt(jm));
 ok('the same touch moves a thin wet wall much further than a thick lump',thin>thick*1.8,'lump '+Math.round(thick*100)+'% thin wall '+Math.round(thin*100)+'%');}
console.log(fails?fails+' FAILED':'all passed');process.exit(fails?1:0);
