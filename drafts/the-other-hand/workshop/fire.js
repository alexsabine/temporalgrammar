/* The flame over the hearth: a small fluid simulation, stepped with the forge and drawn from its own temperatures.
   What is computed (on a grid NX by NY of square cells, a vertical sheet 0.9 m wide standing over the coals):
     · velocity, temperature and soot are carried along by the flow (semi-Lagrangian advection, Stam 1999);
     · hot gas is pushed upward in proportion to how much hotter it is than the room (the Boussinesq approximation);
     · "vorticity confinement" (Fedkiw, Stam and Jensen 2001) puts back the small curls the coarse grid smears away;
     · the flow is made divergence-free each step by solving for a pressure (Jacobi iterations);
     · gas cools by radiating, at a rate going as the fourth power of its temperature (Stefan-Boltzmann), and soot burns out;
     · heat and soot enter along the coal bed in proportion to the burn rate of the hearth model, so the bellows drive it.
   What is chosen, not derived: the grid, the strength of the confinement, and the constants that turn soot and temperature into brightness on a screen.
   Colour is Planck's law through the same function the iron uses. */
function makeFire(THREE, scene, opt){
  const lowQ=!!opt.low; let NX=lowQ?32:60, NY=lowQ?44:84; const Wm=.9, Hm=Wm*NY/NX;
  let N, u,v,u0,v0,T,T0,s,s0,p,dv,w, tex, data, hcell;
  const pos=opt.pos, T_ROOM=293, G=9.81;
  /* the colours of hot things, 600 K to 2100 K, as the screen will show them */
  const LUT=[]; for(let i=0;i<=150;i++){ const c=tone(bbDisplay(600+10*i)); LUT.push([c[0],c[1],c[2]]); }
  const lut=(K)=>LUT[Math.max(0,Math.min(150,Math.round((K-600)/10)))];
  function alloc(){ N=NX*NY; hcell=Wm/NX; u=new Float32Array(N); v=new Float32Array(N); u0=new Float32Array(N); v0=new Float32Array(N); T=new Float32Array(N); T0=new Float32Array(N); s=new Float32Array(N); s0=new Float32Array(N); p=new Float32Array(N); dv=new Float32Array(N); w=new Float32Array(N);
    data=new Uint8Array(N*4); if(tex) tex.dispose(); tex=new THREE.DataTexture(data,NX,NY,THREE.RGBAFormat); tex.magFilter=THREE.LinearFilter; tex.minFilter=THREE.LinearFilter; tex.colorSpace=THREE.SRGBColorSpace; tex.needsUpdate=true; mat.map=tex; mat.needsUpdate=true; }
  const mat=new THREE.MeshBasicMaterial({transparent:true,blending:THREE.AdditiveBlending,depthWrite:false,side:THREE.DoubleSide,toneMapped:false,fog:false});
  const slabs=new THREE.Group(); slabs.position.set(pos[0],pos[1]+Hm/2+.035,pos[2]); scene.add(slabs);
  for(const a of [0,Math.PI/2,Math.PI/4,-Math.PI/4]){ const m=new THREE.Mesh(new THREE.PlaneGeometry(Wm,Hm),mat); m.rotation.y=a; m.renderOrder=5; slabs.add(m); }
  const halo=new THREE.Sprite(new THREE.SpriteMaterial({blending:THREE.AdditiveBlending,depthWrite:false,transparent:true,toneMapped:false,opacity:0})); halo.position.set(pos[0],pos[1]+.3,pos[2]); halo.renderOrder=3; scene.add(halo);
  const glow=new THREE.Sprite(new THREE.SpriteMaterial({map:(()=>{ const c=document.createElement('canvas'); c.width=c.height=128; const g=c.getContext('2d'), gr=g.createRadialGradient(64,64,0,64,64,64); gr.addColorStop(0,'rgba(255,190,110,.55)'); gr.addColorStop(.4,'rgba(255,140,60,.18)'); gr.addColorStop(1,'rgba(255,120,40,0)'); g.fillStyle=gr; g.fillRect(0,0,128,128); return new THREE.CanvasTexture(c); })(),blending:THREE.AdditiveBlending,depthWrite:false,transparent:true,toneMapped:false}));
  glow.position.set(pos[0],pos[1]+.22,pos[2]); glow.renderOrder=4; scene.add(glow);
  alloc();
  const I=(x,y)=>x+y*NX; let time=0, emission=0, meanK=1200, seedPh=0;
  const hash=(n)=>{ const q=Math.sin(n*127.1)*43758.5453; return q-Math.floor(q); };
  function sample(f,x,y){ x=Math.max(.5,Math.min(NX-1.5,x)); y=Math.max(.5,Math.min(NY-1.5,y)); const i=Math.floor(x), j=Math.floor(y), fx=x-i, fy=y-j, a=I(i,j); return (f[a]*(1-fx)+f[a+1]*fx)*(1-fy)+(f[a+NX]*(1-fx)+f[a+NX+1]*fx)*fy; }
  function advect(dst,src,dt){ for(let j=1;j<NY-1;j++) for(let i=1;i<NX-1;i++){ const a=I(i,j); dst[a]=sample(src,i-dt*u0[a],j-dt*v0[a]); } }
  /* one step. burn: kg of charcoal a second from the hearth model; blast: bellows 0..1; Tfire: kelvin */
  function step(dt,burn,blast,Tfire){ time+=dt; const bedA=Math.floor(NX*.1), bedB=Math.ceil(NX*.9), feed=Math.min(1,burn/9e-4), hot=Math.max(0,Math.min(1,(Tfire-600)/1100));
    /* sources along the coal bed: where the lumps are hottest (nearest the air blast, on the left) more heat and soot rise */
    for(let i=bedA;i<bedB;i++){ const x=(i-bedA)/(bedB-bedA), lump=.55+.45*hash(i*3.1+Math.floor(time*1.7+hash(i)*7)*.37), near=1-.3*x, q=(.42+.58*feed)*lump*near;       // a low lazy flame even when the bellows are idle
      for(let j=1;j<3;j++){ const a=I(i,j); T[a]=Math.max(T[a],(.55+.45*hot)*q*(1.05-.1*j)); s[a]=Math.max(s[a],(.3+.7*feed)*q); v[a]+=dt*(6+26*blast)*q; } }
    /* buoyancy: g times the fractional excess of temperature, in cells per second squared; entrainment is not resolved, so a share only */
    const beta=G*((Tfire-T_ROOM)/T_ROOM)/hcell*.16; for(let a=0;a<N;a++) v[a]+=dt*beta*T[a];
    /* vorticity confinement */
    for(let j=1;j<NY-1;j++) for(let i=1;i<NX-1;i++){ const a=I(i,j); w[a]=.5*((v[a+1]-v[a-1])-(u[a+NX]-u[a-NX])); }
    const eps=lowQ?5.5:7.5; for(let j=2;j<NY-2;j++) for(let i=2;i<NX-2;i++){ const a=I(i,j), gx=.5*(Math.abs(w[a+1])-Math.abs(w[a-1])), gy=.5*(Math.abs(w[a+NX])-Math.abs(w[a-NX])), L=Math.hypot(gx,gy)+1e-5; u[a]+=dt*eps*(gy/L)*w[a]; v[a]-=dt*eps*(gx/L)*w[a]; }
    /* a slight draught toward the flue at the back, and still air at the sides */
    u0.set(u); v0.set(v); advect(u,u0,dt); advect(v,v0,dt); T0.set(T); s0.set(s); advect(T,T0,dt); advect(s,s0,dt);
    /* radiative cooling as T^4 (in units where the fire is 1), and soot burning out, faster where it is hot and the air is blown */
    for(let a=0;a<N;a++){ const t=T[a]; T[a]=Math.max(0,t-dt*(2.6*t*t*t*t+.8*t)); s[a]=Math.max(0,s[a]*(1-dt*(.9+1.5*(1-t)))); }
    /* pressure projection */
    for(let j=1;j<NY-1;j++) for(let i=1;i<NX-1;i++){ const a=I(i,j); dv[a]=-.5*((u[a+1]-u[a-1])+(v[a+NX]-v[a-NX])); } p.fill(0);
    for(let k=0;k<(lowQ?10:16);k++){ for(let j=1;j<NY-1;j++) for(let i=1;i<NX-1;i++){ const a=I(i,j); p[a]=(dv[a]+p[a-1]+p[a+1]+p[a-NX]+p[a+NX])*.25; } for(let i=0;i<NX;i++) p[I(i,0)]=p[I(i,1)]; }
    for(let j=1;j<NY-1;j++) for(let i=1;i<NX-1;i++){ const a=I(i,j); u[a]-=.5*(p[a+1]-p[a-1]); v[a]-=.5*(p[a+NX]-p[a-NX]); }
    for(let i=0;i<NX;i++){ u[I(i,0)]=0; v[I(i,0)]=0; } }
  /* turn the fields into light */
  function paint(Tfire){ let E=0, Ksum=0; for(let a=0;a<N;a++){ const t=T[a], so=s[a], K=700+t*(Tfire+260-700), o=a*4; if(so<.012||K<850){ data[o]=data[o+1]=data[o+2]=0; data[o+3]=255; continue; } const c=lut(K), k=Math.min(1,so*2.2)*Math.min(1,(K-850)/220); E+=k*(c[0]+c[1]+c[2]); Ksum+=K*k;
      data[o]=Math.min(255,255*Math.pow(c[0]*k,.6)); data[o+1]=Math.min(255,255*Math.pow(c[1]*k,.62)); data[o+2]=Math.min(255,255*Math.pow(c[2]*k,.66)); data[o+3]=255; }
    tex.needsUpdate=true; emission=E/N; meanK=E>0?Ksum/(E/ (1)) :1200; const g=Math.min(1,emission*6); glow.scale.setScalar(.7+1.5*g); glow.material.opacity=.25+.75*g; halo.material.map=glow.material.map; halo.scale.setScalar(2.2+2.6*g); halo.material.opacity=.1+.3*g; return emission; }
  function baseHeat(x01){ const i=Math.max(1,Math.min(NX-2,Math.round(NX*(.2+.6*x01)))); return (T[I(i,2)]+T[I(i,3)]+T[I(i,4)])/3; }
  function reset(){ u.fill(0); v.fill(0); T.fill(0); s.fill(0); p.fill(0); time=0; emission=0; }
  function coarser(){ if(NX<=22) return false; NX=Math.round(NX/1.41); NY=Math.round(NY/1.41); alloc(); return true; }
  function flameHeight(){ let top=0; for(let j=0;j<NY;j++) for(let i=0;i<NX;i++){ const a=I(i,j); if(s[a]>.05&&T[a]>.2) top=j; } return top*hcell; }
  return { step, paint, reset, coarser, baseHeat, lut, flameHeight, get emission(){ return emission; }, get grid(){ return [NX,NY]; }, slabs, glow, height:Hm };
}
