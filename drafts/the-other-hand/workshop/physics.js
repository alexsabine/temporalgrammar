function rng(seed){ let a=seed>>>0; return ()=>{ a=(a+0x6D2B79F5)>>>0; let t=a; t=Math.imul(t^(t>>>15),t|1); t^=t+Math.imul(t^(t>>>7),t|61); return ((t^(t>>>14))>>>0)/4294967296; }; }
function h1(n){ const s=Math.sin(n*127.1)*43758.5453; return s-Math.floor(s); }
function sn(x){ const i=Math.floor(x), f=x-i, u=f*f*(3-2*f); return h1(i)+(h1(i+1)-h1(i))*u; }          // smooth noise in one dimension, 0..1

/* ═════════════════════════ the physics (no drawing in here; every number on the page comes from these) ═════════════════════════ */
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v)), lerp=(a,b,t)=>a+(b-a)*t, sat=v=>clamp(v,0,1);
const sstep=(a,b,x)=>{ const t=clamp((x-a)/(b-a),0,1); return t*t*(3-2*t); };
const TAU=Math.PI*2, GRAV=9.81, K0=273.15;
const PH={ h:6.62607015e-34, c:2.99792458e8, k:1.380649e-23, sigma:5.670374419e-8 };

/* ── 1. Black-body colour. Planck's law, weighted by the CIE 1931 colour matching functions, gives X, Y, Z; the standard
   matrix gives linear sRGB. The matching functions are the piecewise-Gaussian fit of Wyman, Sloan and Shirley (2013),
   good to about one part in a hundred. Luminance is 683 lm/W times the Y integral, in candela per square metre. ── */
function planck(lam,T){ return 2*PH.h*PH.c*PH.c/Math.pow(lam,5)/Math.expm1(PH.h*PH.c/(lam*PH.k*T)); }      // W per m2 per steradian per metre of wavelength
function cmf(nm){ const g=(m,s1,s2)=>{ const t=(nm-m)/(nm<m?s1:s2); return Math.exp(-.5*t*t); };
  return [ 1.056*g(599.8,37.9,31.0)+.362*g(442.0,16.0,26.7)-.065*g(501.1,20.4,26.2), .821*g(568.8,46.9,40.5)+.286*g(530.9,16.3,31.1), 1.217*g(437.0,11.8,36.0)+.681*g(459.0,26.0,13.8) ]; }
function bbXYZ(T){ let X=0,Y=0,Z=0; for(let nm=380;nm<=780;nm+=2){ const L=planck(nm*1e-9,T)*2e-9, m=cmf(nm); X+=L*m[0]; Y+=L*m[1]; Z+=L*m[2]; } return [X,Y,Z]; }
function bbxy(T){ const v=bbXYZ(T), s=v[0]+v[1]+v[2]; return [v[0]/s, v[1]/s]; }
function bbLum(T){ return 683*bbXYZ(T)[1]; }                                                              // cd/m2 of a perfect black body
function xyz2rgb(v){ return [ 3.2406*v[0]-1.5372*v[1]-.4986*v[2], -.9689*v[0]+1.8758*v[1]+.0415*v[2], .0557*v[0]-.2040*v[1]+1.0570*v[2] ]; }
function bbChroma(T){ const v=bbXYZ(T), r=xyz2rgb([v[0]/v[1],1,v[2]/v[1]]); return r.map(c=>Math.max(c,0)); }  // linear sRGB at unit luminance; a glow this red lies outside sRGB, so the negative blue is cut to nothing
/* What the screen can do with it. Iron at 1300 C is some thousands of times brighter than iron at 700 C; no screen is.
   So the brightness drawn is the true luminance raised to a power (DISP.gamma), then put through the same film curve
   as everything else in the picture. The hue is the computed one; the brightness is squeezed. */
const DISP={ Tref:1273.15, gain:.54, gamma:.55 }; let LREF=0;
function bbDisplay(T){ if(!LREF) LREF=bbLum(DISP.Tref); if(T<700) return [0,0,0]; const c=bbChroma(T), d=DISP.gain*Math.pow(bbLum(T)/LREF,DISP.gamma); return [c[0]*d,c[1]*d,c[2]*d]; }
function tone(c){ const L=.2126*c[0]+.7152*c[1]+.0722*c[2], w=L/(L+5), k=w*w*.92;                           // very bright colours wash towards white, as in an eye or a camera
  return c.map(v=>{ v=v+(L-v)*k; return clamp(v*(2.51*v+.03)/(v*(2.43*v+.59)+.14),0,1); }); }                 // then the usual filmic shoulder (Narkowicz's fit)
function srgb8(c){ return c.map(v=>Math.round(255*(v<=.0031308?12.92*v:1.055*Math.pow(v,1/2.4)-.055))); }
function swatch(T){ return srgb8(tone(bbDisplay(T))); }                                                   // the colour the page shows for a body at T kelvin

/* ── 2. The fire: one lump of burning charcoal (the heart of the fire) with a temperature T.
   Carbon burns as fast as the air brings oxygen (C + O2 -> CO2), unless it is too cold for the chemistry (an
   Arrhenius rate); the two limits act in series. Heat leaves by radiation from the open top (emissivity x sigma x
   area x T^4), with the hot gases (mass flow x specific heat x rise) and through the hearth. dT/dt = net / (m c).
   The bellows are a reservoir: a pull fills it, a weighted board presses the air out through the tuyere. ── */
const FUR={ m:.35, cp:1300, area:.025, eps:.85, wall:1.5, Tair:288.15, dH:32.8e6, O2:.233, eff:.9, cpg:1150, kA:40, kE:9000,
  draught:.0022, blast:.018, tau:3.5, pull:.36, rhoAir:1.2 };
function airFlow(b){ return FUR.draught+FUR.blast*Math.sqrt(sat(b)); }                                       // kg of air a second for a reservoir fill b in 0..1
function furnaceRates(T,air){ const rO=air*FUR.O2*(12/32)*FUR.eff, rK=FUR.kA*Math.exp(-FUR.kE/T), burn=rO*rK/(rO+rK),
    gen=burn*FUR.dH, rad=FUR.eps*PH.sigma*FUR.area*(Math.pow(T,4)-Math.pow(FUR.Tair,4)), flue=(air+burn)*FUR.cpg*(T-FUR.Tair), wall=FUR.wall*(T-FUR.Tair);
  return { burn, gen, rad, flue, wall, net:gen-rad-flue-wall }; }
function furnaceStep(f,dt,toIron){ const n=Math.max(1,Math.ceil(dt/.02)), h=dt/n; let r;
  for(let i=0;i<n;i++){ f.air=airFlow(f.b); r=furnaceRates(f.T,f.air); f.T+=h*(r.net-(toIron||0))/(FUR.m*FUR.cp); f.burnt+=h*r.burn; f.b=Math.max(0,f.b-h*Math.sqrt(Math.max(f.b,0))/FUR.tau); if(f.b<1e-5) f.b=0; }
  f.rates=r; return f; }
function furnaceSteady(air){ let lo=600, hi=2600; for(let i=0;i<60;i++){ const m=(lo+hi)/2; if(furnaceRates(m,air).net>0) lo=m; else hi=m; } return (lo+hi)/2; }   // the hot steady state
function pump(f){ f.b=Math.min(1,f.b+FUR.pull); f.pulls=(f.pulls||0)+1; return f.b; }

/* ── 3. The iron: a flat bar cut into cells along its length. Each cell keeps its own length dx, width w, thickness h
   and temperature T. Heat moves between neighbours by Fourier's law (the heat equation in one dimension, in
   conservative form, so heat is neither made nor lost by the sums), and leaves through the sides by radiation and
   convection to whatever the cell is in: air, fire or water. Explicit steps, well inside the stability limit. ── */
const IRON={ rho:7700, c:600, k:40, eps:.8, hAir:18, L:.6, N:120, w:.040, h:.012, hot:.28, zones:7, zoneLen:.02,
  s0:400e6, sT:463, face:.022, hamM:3, spread:.55, strainMax:.42, Tcrack:873.15, Tweld:1523.15, Tburn:1673.15, burnRate:.004, scaleK:.045, scaleE:14000 };
const ALPHA=IRON.k/(IRON.rho*IRON.c);
function makeBar(o){ o=o||{}; const N=o.N||IRON.N, L=o.L||IRON.L, T0=o.T||288.15, b={ N, dx:new Float64Array(N).fill(L/N), w:new Float64Array(N).fill(o.w||IRON.w), h:new Float64Array(N).fill(o.h||IRON.h),
    T:new Float64Array(N).fill(T0), q:new Float64Array(N), scale:new Float64Array(N), dmg:new Float64Array(N), crack:new Uint8Array(N), V0:0, burnt:0, shed:0, blows:0, steam:0, toWater:0, fromFire:0, lostAir:0 };
  b.V0=barVolume(b); return b; }
function barVolume(b){ let v=0; for(let i=0;i<b.N;i++) v+=b.dx[i]*b.w[i]*b.h[i]; return v; }
function barEnergy(b){ let e=0; for(let i=0;i<b.N;i++) e+=IRON.rho*IRON.c*b.dx[i]*b.w[i]*b.h[i]*b.T[i]; return e; }
function barLength(b){ let s=0; for(let i=0;i<b.N;i++) s+=b.dx[i]; return s; }
/* Boiling in the trough. Above the Leidenfrost point the iron wears a jacket of steam and cools slowly (film
   boiling); when it falls below, the water touches it and the heat flux leaps (transition, then nucleate boiling up to
   the critical heat flux); below 100 C it is plain convection. The numbers are of the size reported for steel in cold water; cold water holds the jacket only down to about 600 C. */
const BOIL={ Tsat:373.15, Tleid:873.15, hFilm:800, chf:3.5e6, dTchf:30, hConv:1200, hfg:2.257e6, cw:4186, toSteam:.5, mass:40 };
function boilFlux(Ts,Tw){ if(Ts<=BOIL.Tsat) return { q:BOIL.hConv*(Ts-Tw), regime:'convection' };
  const film=T=>BOIL.hFilm*(T-BOIL.Tsat)+IRON.eps*PH.sigma*(Math.pow(T,4)-Math.pow(BOIL.Tsat,4));
  if(Ts>=BOIL.Tleid) return { q:film(Ts), regime:'film' };
  const dT=Ts-BOIL.Tsat; if(dT<=BOIL.dTchf){ const qc=BOIL.hConv*(BOIL.Tsat-Tw); return { q:qc+(BOIL.chf-qc)*Math.pow(dT/BOIL.dTchf,3), regime:'nucleate' }; }
  const u=(dT-BOIL.dTchf)/(BOIL.Tleid-BOIL.Tsat-BOIL.dTchf); return { q:Math.exp(lerp(Math.log(BOIL.chf),Math.log(film(BOIL.Tleid)),u)), regime:'transition' }; }
/* env: { kind(i): 0 air, 1 fire, 2 water;  Tfire, blast (0..1), Tw, Tair, lossless } */
function barStep(b,dt,env){ env=env||{}; const N=b.N, T=b.T, q=b.q, Ta=env.Tair||288.15, rc=IRON.rho*IRON.c; let fire=0, water=0, steam=0, air=0;
  let amin=1e9; for(let i=0;i<N;i++) amin=Math.min(amin,b.dx[i]); const n=Math.max(1,Math.ceil(dt/Math.min(.02,.2*amin*amin/ALPHA))), h=dt/n;
  for(let s=0;s<n;s++){ q.fill(0);
    for(let i=0;i<N-1;i++){ const A1=b.w[i]*b.h[i], A2=b.w[i+1]*b.h[i+1], f=IRON.k*(T[i+1]-T[i])/(.5*b.dx[i]/A1+.5*b.dx[i+1]/A2); q[i]+=f; q[i+1]-=f; }   // watts across the face between two cells
    if(!env.lossless) for(let i=0;i<N;i++){ const S=2*(b.w[i]+b.h[i])*b.dx[i]+(i===0?b.w[i]*b.h[i]:0), kind=env.kind?env.kind(i):0; let f;
      if(kind===1){ f=S*(IRON.eps*PH.sigma*(Math.pow(env.Tfire,4)-Math.pow(T[i],4))+(60+150*Math.sqrt(env.blast||0))*(env.Tfire-T[i])); fire+=f*h; }
      else if(kind===2){ const cap=rc*b.dx[i]*b.w[i]*b.h[i]*(T[i]-env.Tw)/h; f=-Math.min(S*boilFlux(T[i],env.Tw).q,cap); water-=f*h; if(T[i]>BOIL.Tsat) steam+=-f*h*BOIL.toSteam/(BOIL.hfg+BOIL.cw*(BOIL.Tsat-env.Tw)); }
      else { f=-S*(IRON.eps*PH.sigma*(Math.pow(T[i],4)-Math.pow(Ta,4))+IRON.hAir*(T[i]-Ta)); air-=f*h; }
      q[i]+=f; }
    for(let i=0;i<N;i++){ T[i]+=h*q[i]/(rc*b.dx[i]*b.w[i]*b.h[i]);
      if(!env.lossless){ b.scale[i]+=h*IRON.scaleK*Math.exp(-IRON.scaleE/T[i]);                                    // oxide (scale) grows on hot iron
        if(T[i]>IRON.Tburn){ const lost=Math.min(.5,h*IRON.burnRate*(T[i]-IRON.Tburn)/100), v=b.dx[i]*b.w[i]*b.h[i]; b.h[i]*=1-lost; b.burnt+=v*lost; } } } }   // burning iron is lost for good
  b.fromFire+=fire; b.toWater+=water; b.steam+=steam; b.lostAir+=air; return { fire:fire/dt, water:water/dt, steam:steam/dt, air:air/dt }; }
/* The blow. A hammer of mass m arriving at speed v carries momentum m v and energy m v^2 / 2. Hot iron is soft and
   the blow is nearly dead; cold iron and bare anvil throw the hammer back. The energy that stays does plastic work:
   work = flow stress x volume under the face x true strain. The thickness goes down by that strain; width and length
   go up by exactly as much between them, so each cell keeps its volume. */
function flowStress(T){ return IRON.s0*Math.exp(-(T-K0)/IRON.sT); }                                           // pascals; a fit to handbook values for soft iron: 400 MPa cold, about 37 MPa at 1100 C
function restitution(T){ return clamp(.12+.6*flowStress(T)/IRON.s0,.12,.72); }
function blow(b,x,v,m){ m=m||IRON.hamM; let s=0, c=-1, best=1e9; const xs=new Float64Array(b.N);
  for(let i=0;i<b.N;i++){ xs[i]=s+b.dx[i]/2; s+=b.dx[i]; if(Math.abs(xs[i]-x)<best){ best=Math.abs(xs[i]-x); c=i; } }
  const idx=[], wt=[]; let vol=0, Tm=0, wsum=0; for(let i=0;i<b.N;i++){ const d=Math.abs(xs[i]-x)/(IRON.face/2+b.dx[i]/2); if(d<1){ const g=Math.cos(d*Math.PI/2); idx.push(i); wt.push(g*g); const V=b.dx[i]*b.w[i]*b.h[i]; vol+=V*g*g; Tm+=b.T[i]*g*g; wsum+=g*g; } }
  if(!idx.length) return { hit:false, e:.72, energy:.5*m*v*v, impulse:m*v*1.72, strain:0, T:288.15, cell:-1, sparks:0 };
  Tm/=wsum; const e=restitution(Tm), E=.5*m*v*v, work=E*(1-e*e)*.9, sig=flowStress(Tm), strain=Math.min(IRON.strainMax,work/(sig*vol)); let shed=0, cracked=false, healed=false;
  const V0=barVolume(b);
  idx.forEach((i,j)=>{ const eps=strain*wt[j], r=Math.exp(-eps); b.h[i]*=r; b.w[i]*=Math.pow(r,-IRON.spread); b.dx[i]*=Math.pow(r,-(1-IRON.spread));        // h w dx is unchanged
    b.T[i]+=sig*eps/(IRON.rho*IRON.c);                                                                         // the work done turns to heat in the iron (about a degree)
    const sc=b.scale[i]; if(sc>0){ const lost=Math.min(.2*b.h[i],sc*.8); shed+=lost*b.w[i]*b.dx[i]; b.h[i]-=lost; b.scale[i]=sc*.2; }                       // the blow knocks the scale off: that iron is gone
    if(Tm<IRON.Tcrack){ b.dmg[i]+=.4*wt[j]*E/100; if(b.dmg[i]>=1&&!b.crack[i]){ b.crack[i]=1; cracked=true; } }
    else if(Tm>IRON.Tweld&&b.crack[i]){ b.crack[i]=0; b.dmg[i]=0; healed=true; } });
  b.shed+=shed; b.blows++;
  return { hit:true, e, energy:E, work, impulse:m*v*(1+e), strain, T:Tm, cell:c, sparks:shed, cracked, healed, volBefore:V0, volAfter:barVolume(b)+shed }; }
function zoneCells(j){ const per=Math.round(IRON.hot/IRON.zones/(IRON.L/IRON.N)), a=j*per+Math.round((per-IRON.zoneLen/(IRON.L/IRON.N))/2); return [a, a+Math.round(IRON.zoneLen/(IRON.L/IRON.N))]; }  // the cells of cut j, counted from the tip
function zoneThin(b,j){ const z=zoneCells(j); let m=0; for(let i=z[0];i<z[1];i++) m+=b.h[i]; return 1-m/(z[1]-z[0])/IRON.h; }   // how far cut j has gone down: 0 untouched, 0.42 is 42% thinner
function zoneX(b,j){ const z=zoneCells(j); let s=0, x=0; for(let i=0;i<z[1];i++){ if(i>=z[0]) x+=s+b.dx[i]/2; s+=b.dx[i]; } return x/(z[1]-z[0]); }
const DONE=.42;                                                                                               // a cut counts as made when the iron there has lost 42% of its first thickness, on average over the cut

/* ── 4. Sparks: flakes of hot scale. Thrown on ballistic paths (gravity, no air drag), each a small sphere of oxide
   cooling by radiation alone: dT/dt = -(6 eps sigma / (rho c d)) (T^4 - Tair^4). With Tair = 0 that has the exact
   answer T = T0 (1 + 3 K T0^3 t)^(-1/3), which the test checks. ── */
const SPARK={ rho:5700, c:700, eps:.8, d:3e-4 };
function sparkK(d){ return 6*SPARK.eps*PH.sigma/(SPARK.rho*SPARK.c*(d||SPARK.d)); }
function sparkCool(T,dt,d,Tair){ const K=sparkK(d), Ta4=Math.pow(Tair===undefined?288.15:Tair,4), f=x=>-K*(Math.pow(x,4)-Ta4);                      // one Runge-Kutta step
  const k1=f(T), k2=f(T+.5*dt*k1), k3=f(T+.5*dt*k2), k4=f(T+dt*k3); return T+dt*(k1+2*k2+2*k3+k4)/6; }
function sparkExact(T0,t,d){ return T0*Math.pow(1+3*sparkK(d)*T0*T0*T0*t,-1/3); }

/* ── 5. The ring of the anvil: a handful of modes, each a sine that dies away. A blow is a half-sine push lasting the
   contact time tc, so mode f is excited by impulse x the spectrum of that push, cos(pi f tc) / (1 - (2 f tc)^2):
   a short hard contact (cold iron, bare face) rings bright, a long soft one (hot iron) is a dull knock. The
   frequencies and decay times are chosen by ear for a large anvil; they are not measured from one. ── */
const ANVIL={ f:[1174,2290,3052,3916,5134,6650], tau:[1.15,.85,.6,.42,.3,.2], w:[1,.8,.62,.5,.36,.25], tcHard:2.2e-4 };
function contactTime(e){ return ANVIL.tcHard*(1+5*(1-clamp(e,0,.72)/.72)); }
function ringModes(impulse,e){ const tc=contactTime(e); return ANVIL.f.map((f,i)=>{ const u=2*f*tc, sp=Math.abs(Math.abs(u-1)<1e-6?Math.PI/4:Math.cos(Math.PI*f*tc)/(1-u*u));
  return { f, tau:ANVIL.tau[i]*(.35+.65*e/.72), a:impulse*ANVIL.w[i]*sp }; }); }
function ringSamples(modes,rate,dur){ const n=Math.floor(rate*dur), out=new Float32Array(n); for(const m of modes){ const w=TAU*m.f/rate, d=Math.exp(-1/(m.tau*rate)); let env=m.a; for(let i=0;i<n;i++){ out[i]+=env*Math.sin(w*i); env*=d; } } return out; }
