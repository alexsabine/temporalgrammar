(function () {
'use strict';
const TH = window.Thunder;
const qs = new URLSearchParams(location.search);
const SEED = +(qs.get('seed') || (Date.now() % 100000));
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

const stage = document.getElementById('stage');
const cv = document.getElementById('sky');
const dial = document.getElementById('dial');
const gl = cv.getContext('webgl2', { antialias: false, alpha: false, premultipliedAlpha: false, preserveDrawingBuffer: false });
if (!gl) { document.getElementById('fail').style.display = 'flex'; return; }

/* ------------------------------------------------------------------ world */
const CELL_KM = TH.CELL / 1000, STEP_T = TH.STEP_TIME, CLOUD_BASE = 1.5;
const SUN = norm([-0.9, 0.06, 0.45]);
const AZ = 4 * Math.PI / 180;
let D = 11, C = [0, 0, 0];
function placeStorm() { C = [D * Math.sin(AZ), 0, D * Math.cos(AZ)]; }
placeStorm();
function norm(v) { const l = Math.hypot(v[0], v[1], v[2]); return [v[0] / l, v[1] / l, v[2] / l]; }

/* --------------------------------------------------------- storm models */
const storm = TH.makeStorm(SEED);
storm.run(240);                                   // a mature cell, not one just forming
const far = [TH.makeStorm(SEED + 101, { wbar: 8 }), TH.makeStorm(SEED + 202, { wbar: 7 })];
far.forEach(s => s.run(200));
const FAR_POS = [[-30, 6.5, 34], [-46, 6, 50]];   // km: distant cells low on the left horizon
let modelRng = TH.rngFrom(SEED * 7 + 3);

/* ------------------------------------------------------ leaders (worker) */
const leaderQueue = [];
let worker = null, pendingJobs = 0, leaderSeed = SEED * 13 + 1;
try {
  const src = document.getElementById('thunder-model').textContent +
    '\nonmessage=function(e){var L=Thunder.growLeader(e.data.seed,{x0:e.data.x0});var n=L.nodes.length;var x=new Int16Array(n),y=new Int16Array(n),p=new Int32Array(n),d=new Int32Array(n);for(var i=0;i<n;i++){x[i]=L.nodes[i].x;y[i]=L.nodes[i].y;p[i]=L.nodes[i].parent;d[i]=L.nodes[i].depth;}postMessage({x:x,y:y,p:p,d:d,contact:L.contact,W:L.W,H:L.H},[x.buffer,y.buffer,p.buffer,d.buffer]);};';
  worker = new Worker(URL.createObjectURL(new Blob([src], { type: 'application/javascript' })));
  worker.onmessage = e => { pendingJobs--; leaderQueue.push(packLeader(e.data)); fillLeaders(); };
} catch (err) { worker = null; }
function fillLeaders() {
  while (leaderQueue.length + pendingJobs < 3) {
    const s = leaderSeed++, x0 = 30 + Math.floor(TH.rngFrom(s)() * 40);
    if (worker) { pendingJobs++; worker.postMessage({ seed: s, x0 }); }
    else { const L = TH.growLeader(s, { x0 }); leaderQueue.push(packLeader({ x: L.nodes.map(n => n.x), y: L.nodes.map(n => n.y), p: L.nodes.map(n => n.parent), d: L.nodes.map(n => n.depth), contact: L.contact, W: L.W, H: L.H })); }
  }
}
function packLeader(m) {
  const n = m.x.length, onMain = new Uint8Array(n), sub = new Float32Array(n);
  for (let c = m.contact; c >= 0; c = m.p[c]) onMain[c] = 1;
  for (let i = n - 1; i >= 0; i--) { sub[i] += 1; if (m.p[i] >= 0) sub[m.p[i]] += sub[i]; }
  return { x: m.x, y: m.y, p: m.p, d: m.d, contact: m.contact, W: m.W, H: m.H, onMain, sub, n, Tl: m.d[m.contact] * STEP_T };
}
fillLeaders();

/* ------------------------------------------------------------ GL setup */
function sh(type, s) { const o = gl.createShader(type); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o)); return o; }
function prog(vs, fs) { const p = gl.createProgram(); gl.attachShader(p, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p)); const u = {}; const nu = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); for (let i = 0; i < nu; i++) { const a = gl.getActiveUniform(p, i); u[a.name.replace('[0]', '')] = gl.getUniformLocation(p, a.name); } return { p, u }; }

const VS_FULL = `#version 300 es
out vec2 vUv; void main(){ vec2 p=vec2((gl_VertexID<<1)&2, gl_VertexID&2); vUv=p; gl_Position=vec4(p*2.-1.,0.,1.); }`;

const COMMON = `
uniform vec3 uR,uU,uF; uniform vec2 uTan;
uniform sampler3D uN;
float n3(vec3 p){ return texture(uN,p).r; }
vec3 rayDir(vec2 uv){ vec2 s=uv*2.-1.; return normalize(uF+s.x*uTan.x*uR+s.y*uTan.y*uU); }
const vec3 FLASHC = vec3(0.78,0.82,1.0);
`;

const FS_CLOUD = `#version 300 es
precision highp float; precision highp sampler3D;
in vec2 vUv; out vec4 o;
${COMMON}
uniform vec3 uC, uSun, uFP, uFPb, uFP2, uFP3; uniform float uT, uFl, uFl2, uFl3; uniform int uSteps; uniform vec2 uRes;
float bil(float n){ return 1.-abs(2.*n-1.); }
float fbm(vec3 p){
  float s=.5*n3(p); p=p*2.03+vec3(.17,.31,.07);
  s+=.25*bil(n3(p)); p=p*2.01+vec3(.41,.13,.29);
  s+=.125*bil(n3(p)); p=p*2.02+vec3(.23,.37,.11);
  s+=.0625*bil(n3(p));
  return s/.9375;
}
float fbm2(vec3 p){ return .6667*n3(p)+.3333*n3(p*2.03+vec3(.17,.31,.07)); }
float tower(vec3 q, vec2 c, float R0, float R1, float top, float base){
  float h=q.y;
  float r=length(q.xz-c-vec2(.17*max(h-base,0.),0.));
  float R=mix(R0,R1,smoothstep(base,top,h));
  float t=min(R-r,(h-base)*4.);
  float dome=R1*.95-length(vec3(q.x-c.x-.17*(top-base),(h-top+R1*.35)*1.15,q.z-c.y));
  return max(min(t,(top-R1*.35-h)*2.),dome);
}
float shape(vec3 q){
  float r=length(q.xz);
  float base=1.5-.22*smoothstep(2.6,0.,r);
  float s=tower(q,vec2(0.),3.3,2.4,9.6,base);
  s=max(s,tower(q,vec2(-4.6,1.2),1.9,1.3,6.4,1.6));
  s=max(s,tower(q,vec2(-7.6,-1.4),1.4,1.0,4.6,1.7));
  s=max(s,tower(q,vec2(-2.4,-3.2),1.5,1.1,5.4,1.6));
  vec2 a=(q.xz-vec2(5.,.3))/vec2(9.5,6.2);
  float ar=length(a);
  float thick=mix(1.15,.25,smoothstep(.1,1.,ar));
  float anv=min((1.-ar)*6.,thick-abs(q.y-9.75-ar*.25));
  return max(s,anv);
}
float dens(vec3 p, bool lite){
  vec3 q=p-uC; float s=shape(q);
  if(s<-1.4) return 0.;
  float hi=smoothstep(7.8,9.2,q.y);
  vec3 w=q*mix(vec3(.075,.06,.075),vec3(.05,.042,.05),hi)+vec3(uT*.0011+hi*uT*.002,-uT*.0019*(1.-hi),uT*.0004);
  float f= lite? fbm2(w): fbm(w);
  float d=s*mix(1.1,1.3,hi)+(f-.52)*mix(3.6,1.7,hi);
  return smoothstep(0.,mix(.5,.9,hi),d);
}
float rainD(vec3 p){
  vec3 q=p-uC; if(q.y>1.45) return 0.;
  float r=length((q.xz-vec2(.5,0.))*vec2(.75,1.));
  float m=smoothstep(3.,.8,r+(n3(vec3(q.x*.12,uT*.002,q.z*.12))-.5)*2.);
  if(m<=0.) return 0.;
  float st=n3(vec3(q.x*.9+q.y*.12,q.y*.02-uT*.025,q.z*.9));
  return m*(.25+.75*st*st)*smoothstep(-.1,.4,q.y+.2);
}
vec3 sky(vec3 d){
  float e=max(d.y,0.);
  vec2 sd=normalize(uSun.xz); float ca=dot(normalize(d.xz+1e-5),sd);
  float w=pow(ca*.5+.5,4.);
  vec3 zen=vec3(.018,.03,.075), hor=mix(vec3(.10,.11,.16),vec3(.34,.22,.20),w);
  vec3 c=mix(hor,zen,pow(clamp(e*1.6,0.,1.),.5));
  c+=vec3(1.,.38,.13)*exp(-e/.055)*pow(ca*.5+.5,6.)*1.5;
  c+=vec3(1.,.72,.45)*exp(-e/.016)*pow(ca*.5+.5,16.)*1.2;
  float az=atan(d.x,d.z);
  float bank=.006+.03*smoothstep(-.45,-.85,az)*smoothstep(-1.35,-1.0,az)*(.4+.6*fbm2(vec3(az*5.1,.7,.2)))+.014*smoothstep(.55,.8,n3(vec3(az*1.3,.1,.9)))*fbm2(vec3(az*6.,.3,.5));
  if(e<bank && e>.0045){
    float k=smoothstep(bank,bank-.004,e)*smoothstep(.0045,.007,e);
    vec3 bc=vec3(.035,.038,.055)+vec3(.12,.06,.05)*w*smoothstep(bank-.02,bank,e);
    vec3 g=FLASHC*(uFl2*exp(-length(d-normalize(uFP2))*18.)+uFl3*exp(-length(d-normalize(uFP3))*22.))*1.4;
    c=mix(c,bc+g,k);
  }
  c+=FLASHC*uFl*.05*exp(-length(d-normalize(uFP))*1.2);
  return c;
}
float ign(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
bool box(vec3 ro, vec3 rd, vec3 a, vec3 b, out float t0, out float t1){
  vec3 i=1./rd, ta=(a-ro)*i, tb=(b-ro)*i; vec3 mn=min(ta,tb), mx=max(ta,tb);
  t0=max(max(mn.x,mn.y),max(mn.z,0.)); t1=min(min(mx.x,mx.y),mx.z); return t1>t0;
}
void main(){
  vec3 rd=rayDir(vUv); vec3 ro=vec3(0.,.002,0.);
  if(rd.y<-.002){ o=vec4(0.,0.,0.,1.); return; }
  vec3 col=vec3(0.); float T=1.;
  float t0,t1;
  vec3 sunC=vec3(1.,.45,.25)*1.7;
  if(box(ro,rd,uC+vec3(-12.,0.,-9.),uC+vec3(16.,11.,9.),t0,t1)){
    float fine=max(.055,(t1-t0)/float(uSteps)*.5);
    float t=t0+fine*ign(gl_FragCoord.xy+fract(uT*.37)*vec2(97.,61.));
    for(int i=0;i<200;i++){
      if(i>=uSteps*2||t>t1) break;
      vec3 p=ro+rd*t;
      float sd=shape(p-uC);
      float r=rainD(p);
      if(sd<-1.45 && r<=0.){ vec3 qq=p-uC; float rr=max(length(qq.xz-vec2(.5,0.))-3.6,qq.y-1.6); t+=max(fine,min((-sd-1.3)*.7,max(rr,0.)*.8+fine)); continue; }
      float d=dens(p,false);
      if(d>.003){
        float h=p.y;
        float lit=smoothstep(5.8,7.6,h);
        float sun=0.;
        if(lit>0.){ float sh=dens(p+uSun*.6,true)+dens(p+uSun*1.6,true)*1.2; sun=exp(-sh*1.15)*(.55+.45*exp(-sh*2.))*lit; }
        float up=dens(p+vec3(-.3,.8,0.),true);
        float side=smoothstep(-1.,1.,dot(normalize(p.xz-uC.xz),normalize(uSun.xz)));
        vec3 amb=mix(vec3(.020,.024,.036),vec3(.085,.10,.16),smoothstep(1.4,10.,h))*(1.-.35*up)*(.75+.35*side);
        vec3 c=sunC*sun+amb;
        float dd=length(p-uFP), db=length(p-uFPb);
        c+=FLASHC*uFl*(exp(-dd/1.5)/(.25+dd*dd*.45)*2.6+exp(-db/1.2)/(.2+db*db*.6)*3.4);
        float a=1.-exp(-d*4.6*fine);
        col+=T*a*c; T*=1.-a;
      }
      if(r>0.){
        vec3 c=vec3(.028,.033,.046)+vec3(.05,.03,.025)*smoothstep(.8,-.8,p.x-uC.x);
        float dd=length(p-uFPb);
        c+=FLASHC*uFl*exp(-dd/1.5)/(.2+dd*dd*.3)*1.6;
        float a=1.-exp(-r*.6*fine);
        col+=T*a*c; T*=1.-a;
      }
      if(T<.015) break;
      t+=fine;
    }
  }
  vec3 s=sky(rd);
  // haze between us and the storm
  col+=T*s;
  o=vec4(col,1.);
}`;

const FS_COMP = `#version 300 es
precision highp float; precision highp sampler3D;
in vec2 vUv; out vec4 o;
${COMMON}
uniform sampler2D uA, uB; uniform float uT, uFl, uExp, uBolt; uniform vec3 uFP; uniform vec2 uRes;
vec3 aces(vec3 x){ return clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.); }
vec2 proj(vec3 d){ float z=dot(d,uF); return .5+.5*vec2(dot(d,uR)/z/uTan.x, dot(d,uU)/z/uTan.y); }
float ign(vec2 p){ return fract(52.9829189*fract(dot(p,vec2(.06711056,.00583715)))); }
void main(){
  vec3 rd=rayDir(vUv); vec3 c;
  if(rd.y>=0.){ vec2 px=.5/vec2(textureSize(uA,0)); c=.4*texture(uA,vUv).rgb+.15*(texture(uA,vUv+vec2(px.x,px.y)).rgb+texture(uA,vUv+vec2(-px.x,px.y)).rgb+texture(uA,vUv+vec2(px.x,-px.y)).rgb+texture(uA,vUv-px).rgb); }
  else{
    float t=.002/(-rd.y); vec2 P=rd.xz*t*1000.;           // metres on the sea
    float pix=2.*uTan.y/uRes.y;
    float fx=t*1000.*pix, fz=fx/max(-rd.y,1e-4);
    vec2 g=vec2(0.);
    // a handful of swells and wind ripples, each faded once it is smaller than a pixel
    vec4 W[6]; W[0]=vec4(.10,1.,.018,.55); W[1]=vec4(-.25,1.,.028,.8); W[2]=vec4(.45,1.,.05,1.2);
    W[3]=vec4(-.6,1.,.09,1.7); W[4]=vec4(.15,1.,.16,2.3); W[5]=vec4(-.3,1.,.3,3.1);
    for(int i=0;i<6;i++){
      vec2 dir=normalize(W[i].xy); float k=6.2832*W[i].z; float lam=1./W[i].z;
      float fade=1.-smoothstep(.25,1.,fz/lam);
      float a=.035/W[i].w*fade*(.45+1.1*n3(vec3(P*.0035+float(i)*.13,uT*.004)));
      float ph=dot(P,dir)*k+uT*sqrt(9.8*k)*.6+float(i)*1.7;
      g+=dir*cos(ph)*a*k/k*W[i].w*.9;
    }
    g+=(vec2(n3(vec3(P*.02,uT*.01)),n3(vec3(P*.02+.5,uT*.01)))-.5)*.05*(1.-smoothstep(.2,1.,fz/30.));
    vec3 n=normalize(vec3(-g.x,1.,-g.y));
    vec3 rr=reflect(rd,n); rr.y=max(rr.y,.0008);
    vec3 refl=texture(uA,clamp(proj(rr),vec2(0.),vec2(1.))).rgb;
    float cs=clamp(dot(-rd,n),0.,1.);
    float fr=.02+.98*pow(1.-cs,5.);
    vec3 water=vec3(.004,.008,.011)+FLASHC*uFl*.006;
    c=mix(water,refl,fr);
    // the sea fades into the haze at the horizon
    c=mix(c,texture(uA,vec2(vUv.x,proj(vec3(rd.x,.0015,rd.z)).y)).rgb,exp(-t*.55)*0.+smoothstep(-.012,0.,rd.y)*.6);
  }
  c+=texture(uB,vUv).rgb*uBolt;
  c*=uExp;
  c=aces(c);
  c=pow(c,vec3(1./2.2));
  vec2 v=vUv-.5; c*=1.-.32*dot(v,v)*1.5;
  c+=(ign(gl_FragCoord.xy+fract(uT*13.)*50.)-.5)/255.*2.;
  o=vec4(c,1.);
}`;

const VS_BOLT = `#version 300 es
precision highp float;
uniform vec3 uR,uU,uF; uniform vec2 uTan;
in vec3 aA, aB; in vec2 aS; in vec4 aI;   // aS: side, end ; aI: depth, main, sub, -
uniform vec2 uRes; uniform float uPad, uMir, uT;
out vec2 vP; flat out vec2 vA; flat out vec2 vBp; flat out vec4 vI; flat out float vHa; flat out float vHb; out float vH;
vec4 toClip(vec3 p){ vec3 d=p-vec3(0.,.002,0.); float z=dot(d,uF); return vec4(dot(d,uR)/uTan.x, dot(d,uU)/uTan.y, 0., z); }
void main(){
  vec3 a=aA, b=aB;
  if(uMir>.5){ a.y=-a.y; b.y=-b.y; }
  vec4 ca=toClip(a), cb=toClip(b);
  vec2 sa=(ca.xy/ca.w*.5+.5)*uRes, sb=(cb.xy/cb.w*.5+.5)*uRes;
  if(uMir>.5){ float w=2.5; sa.x+=sin(sa.y*.21+uT*3.)*w; sb.x+=sin(sb.y*.21+uT*3.)*w; }
  vec2 dir=normalize(sb-sa+1e-4); vec2 nrm=vec2(-dir.y,dir.x);
  float pad=uPad*(uMir>.5?1.8:1.);
  vec2 s=mix(sa,sb,aS.y)+nrm*aS.x*pad+dir*(aS.y*2.-1.)*pad;
  gl_Position=vec4(s/uRes*2.-1.,0.,1.);
  vP=s; vA=sa; vBp=sb; vI=aI; vHa=aA.y; vHb=aB.y; vH=mix(aA.y,aB.y,aS.y);
}`;
const FS_BOLT = `#version 300 es
precision highp float;
in vec2 vP; flat in vec2 vA; flat in vec2 vBp; flat in vec4 vI; flat in float vHa; flat in float vHb; in float vH; out vec4 o;
uniform float uReveal, uMainB, uBranchB, uLeadB, uMir, uBase, uCore, uGlowW;
void main(){
  if(vI.x>uReveal) discard;
  vec2 pa=vP-vA, ba=vBp-vA;
  if(uMir>.5){ pa.y*=.3; ba.y*=.3; }
  float hh=clamp(dot(pa,ba)/max(dot(ba,ba),1e-6),0.,1.);
  float d=length(pa-ba*hh);
  float h=mix(vHa,vHb,hh);
  float main=vI.y, sub=vI.z;
  float b= main>.5 ? uMainB : uBranchB*clamp(sqrt(sub)/14.,.05,1.);
  float lead=uLeadB*(.2+.8*smoothstep(uReveal-30.,uReveal,vI.x));
  b=max(b,lead*clamp(sqrt(sub)/10.,.12,1.));
  float inCloud=mix(1.,.012,smoothstep(uBase-.08,uBase+.1,h));
  float core=exp(-(d*d)/(uCore*uCore));
  float glow=exp(-d/uGlowW)*.34+exp(-d/(uGlowW*4.))*.07;
  float wid=main>.5?1.:.6;
  vec3 col=vec3(1.,.97,1.)*core*2.6*wid+vec3(.55,.62,1.)*glow;
  col*=b*inCloud*(uMir>.5?.38:1.);
  o=vec4(col,1.);
}`;

let P1, P2, P3;
try { P1 = prog(VS_FULL, FS_CLOUD); P2 = prog(VS_FULL, FS_COMP); P3 = prog(VS_BOLT, FS_BOLT); }
catch (err) { console.error(err); document.getElementById('fail').style.display = 'flex'; return; }

// tileable 3D value noise, 64^3, lattice period 16
const NS = 64, NL = 16;
const noiseTex = gl.createTexture();
(function () {
  const r = TH.rngFrom(9157), lat = new Float32Array(NL * NL * NL);
  for (let i = 0; i < lat.length; i++) lat[i] = r();
  const L = (x, y, z) => lat[((z & 15) * NL + (y & 15)) * NL + (x & 15)];
  const s = t => t * t * (3 - 2 * t);
  const data = new Uint8Array(NS * NS * NS);
  let k = 0;
  for (let z = 0; z < NS; z++) for (let y = 0; y < NS; y++) for (let x = 0; x < NS; x++) {
    const fx = x * NL / NS, fy = y * NL / NS, fz = z * NL / NS;
    const ix = Math.floor(fx), iy = Math.floor(fy), iz = Math.floor(fz);
    const u = s(fx - ix), v = s(fy - iy), w = s(fz - iz);
    const a = L(ix, iy, iz) + (L(ix + 1, iy, iz) - L(ix, iy, iz)) * u, b = L(ix, iy + 1, iz) + (L(ix + 1, iy + 1, iz) - L(ix, iy + 1, iz)) * u;
    const c = L(ix, iy, iz + 1) + (L(ix + 1, iy, iz + 1) - L(ix, iy, iz + 1)) * u, d = L(ix, iy + 1, iz + 1) + (L(ix + 1, iy + 1, iz + 1) - L(ix, iy + 1, iz + 1)) * u;
    const e = a + (b - a) * v, f = c + (d - c) * v;
    data[k++] = Math.round(255 * (e + (f - e) * w));
  }
  gl.bindTexture(gl.TEXTURE_3D, noiseTex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, NS, NS, NS, 0, gl.RED, gl.UNSIGNED_BYTE, data);
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
})();

const fboTex = gl.createTexture(), fbo = gl.createFramebuffer();
let A_W = 0, A_H = 0;
function sizeA(w, h) {
  if (w === A_W && h === A_H) return;
  A_W = w; A_H = h;
  gl.bindTexture(gl.TEXTURE_2D, fboTex);
  const hdr = !!gl.getExtension('EXT_color_buffer_float');
  gl.texImage2D(gl.TEXTURE_2D, 0, hdr ? gl.RGBA16F : gl.RGBA8, w, h, 0, gl.RGBA, hdr ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, fboTex, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}
const emptyVao = gl.createVertexArray();
const boltTex = gl.createTexture(), boltFbo = gl.createFramebuffer();
let B_W = 0, B_H = 0, boltDirty = true;
function sizeB(w, h) {
  if (w === B_W && h === B_H) return;
  B_W = w; B_H = h;
  const hdr = !!gl.getExtension('EXT_color_buffer_float');
  gl.bindTexture(gl.TEXTURE_2D, boltTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, hdr ? gl.RGBA16F : gl.RGBA8, w, h, 0, gl.RGBA, hdr ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.bindFramebuffer(gl.FRAMEBUFFER, boltFbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, boltTex, 0);
  gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}

/* bolt geometry */
const boltVao = gl.createVertexArray(), boltBuf = gl.createBuffer();
let boltCount = 0;
function buildBolt(L, off) {
  const segs = [];
  for (let i = 0; i < L.n; i++) { const p = L.p[i]; if (p >= 0) segs.push([p, i]); }
  const F = 13, data = new Float32Array(segs.length * 6 * F);
  const W = (gx) => C[0] + off[0] + (gx - L.W / 2) * CELL_KM;
  const H = (gy) => (L.H - 1 - gy) * CELL_KM;
  const Z = C[2] + off[1];
  const jit = TH.rngFrom(L.n * 31 + 7);
  const jx = new Float32Array(L.n).map(() => (jit() - .5) * CELL_KM * .7), jy = new Float32Array(L.n).map(() => (jit() - .5) * CELL_KM * .7);
  let k = 0; const corners = [[-1, 0], [1, 0], [1, 1], [-1, 0], [1, 1], [-1, 1]];
  const pts = [];
  for (const [a, b] of segs) {
    const A3 = [W(L.x[a]) + jx[a], H(L.y[a]) + (L.y[a] >= L.H - 1 ? 0 : jy[a]), Z + jx[a] * .5];
    const B3 = [W(L.x[b]) + jx[b], H(L.y[b]) + (L.y[b] >= L.H - 1 ? 0 : jy[b]), Z + jx[b] * .5];
    A3[1] = Math.max(A3[1], 0); B3[1] = Math.max(B3[1], 0);
    pts.push([A3, B3, L.onMain[b], L.sub[b]]);
    for (const [s, e] of corners) {
      data.set([A3[0], A3[1], A3[2], B3[0], B3[1], B3[2], s, e, L.d[b], L.onMain[b] && L.onMain[a] ? 1 : 0, L.sub[b], 0, 0], k); k += F;
    }
  }
  gl.bindVertexArray(boltVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, boltBuf);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
  const loc = n => gl.getAttribLocation(P3.p, n);
  const st = F * 4;
  [['aA', 3, 0], ['aB', 3, 12], ['aS', 2, 24], ['aI', 4, 32]].forEach(([n, sz, of]) => { const l = loc(n); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, sz, gl.FLOAT, false, st, of); });
  gl.bindVertexArray(null);
  boltCount = segs.length * 6;
  return pts;
}

/* ---------------------------------------------------------------- audio */
let AC = null, master = null, verb = null, soundOn = false, ambGain = null;
function noiseBuf(sec, brown) {
  const n = Math.floor(AC.sampleRate * sec), b = AC.createBuffer(1, n, AC.sampleRate), d = b.getChannelData(0);
  let last = 0; for (let i = 0; i < n; i++) { const w = Math.random() * 2 - 1; if (brown) { last = (last + .02 * w) / 1.02; d[i] = last * 3.5; } else d[i] = w; }
  return b;
}
function startAudio() {
  AC = new (window.AudioContext || window.webkitAudioContext)();
  master = AC.createGain(); master.gain.value = .9;
  const comp = AC.createDynamicsCompressor(); comp.threshold.value = -10; comp.ratio.value = 4;
  master.connect(comp); comp.connect(AC.destination);
  // a long rolling tail: the sound comes back from the cloud base, the sea and the hills
  const irLen = Math.floor(AC.sampleRate * 3.2), ir = AC.createBuffer(2, irLen, AC.sampleRate);
  for (let ch = 0; ch < 2; ch++) { const d = ir.getChannelData(ch); let lp = 0; for (let i = 0; i < irLen; i++) { const t = i / AC.sampleRate; lp += .08 * ((Math.random() * 2 - 1) - lp); d[i] = lp * Math.exp(-t / .85) * 2.4; } }
  verb = AC.createConvolver(); verb.buffer = ir; verb.connect(master);
  // rain on the water and the wash of the sea
  ambGain = AC.createGain(); ambGain.gain.value = 0; ambGain.connect(master);
  const rain = AC.createBufferSource(); rain.buffer = noiseBuf(4, false); rain.loop = true;
  const hp = AC.createBiquadFilter(); hp.type = 'highpass'; hp.frequency.value = 900;
  const lp = AC.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 5200;
  const rg = AC.createGain(); rg.gain.value = .035;
  rain.connect(hp); hp.connect(lp); lp.connect(rg); rg.connect(ambGain); rain.start();
  const sea = AC.createBufferSource(); sea.buffer = noiseBuf(6, true); sea.loop = true;
  const sl = AC.createBiquadFilter(); sl.type = 'lowpass'; sl.frequency.value = 380;
  const sg = AC.createGain(); sg.gain.value = .32;
  const lfo = AC.createOscillator(), lfoG = AC.createGain(); lfo.frequency.value = .09; lfoG.gain.value = .18; lfo.connect(lfoG); lfoG.connect(sg.gain); lfo.start();
  sea.connect(sl); sl.connect(sg); sg.connect(ambGain); sea.start();
}
/* thunder from the channel: each segment's pulse arrives after its own distance over c */
function thunder(segs3, delayExtra) {
  if (!AC || !soundOn) return;
  const c = TH.soundSpeed(15), Lm = [0, 2, 0];
  const segsM = segs3.map(s => [s[0].map(v => v * 1000), s[1].map(v => v * 1000)]);
  const th = TH.thunderArrivals(segsM, Lm, c);
  const sr = 22050, len = Math.ceil((th.duration + 1.2) * sr);
  const buf = AC.createBuffer(1, len, sr), d = buf.getChannelData(0);
  const r = TH.rngFrom(segs3.length * 17 + 5);
  th.arr.forEach((a, i) => {
    const s = segs3[i]; const bright = s[2] ? 1 : Math.min(1, Math.sqrt(s[3]) / 14);
    const fc = 70 + 5200 * Math.exp(-a.r / 1700);                 // the air takes out the high notes with distance
    const dur = Math.min(.06, Math.max(.0035, 1 / (2 * fc))) * (0.7 + 0.6 * r());
    const amp = Math.sqrt(a.len) * (0.25 + bright) / (a.r / 1000);
    const st = Math.floor(((a.t - th.onset) + r() * .004) * sr), n = Math.floor(dur * sr);
    for (let j = 0; j < n && st + j < len; j++) d[st + j] += amp * (1 - 2 * j / n);
  });
  // smooth by the mean distance, then normalise
  const fm = 60 + 3000 * Math.exp(-th.rmin / 2200), al = 1 - Math.exp(-2 * Math.PI * fm / sr);
  let y = 0, pk = 1e-9; for (let i = 0; i < len; i++) { y += al * (d[i] - y); d[i] = y; pk = Math.max(pk, Math.abs(y)); }
  for (let i = 0; i < len; i++) d[i] /= pk;
  const src = AC.createBufferSource(); src.buffer = buf;
  const g = AC.createGain(); g.gain.value = Math.min(.95, 1.6 / Math.pow(th.rmin / 1000, .75));
  const dry = AC.createGain(); dry.gain.value = .55;
  src.connect(g); g.connect(dry); dry.connect(master); g.connect(verb);
  src.start(AC.currentTime + Math.max(0, th.onset + (delayExtra || 0)));
}

/* --------------------------------------------------------------- flashes */
let flash = null;            // the flash being drawn
let lastInfo = null, slowNext = false;
const slowFactor = 300;
function startFlash(rec) {
  const r = modelRng;
  if (rec.type === 'cg') {
    if (!leaderQueue.length) { rec._wait = true; pendingCG = rec; return; }
    const L = leaderQueue.shift(); fillLeaders();
    const off = [(r() - .5) * 4.4, (r() - .5) * 3.2];
    const pts = buildBolt(L, off);
    const slow = slowNext; if (slow) { slowNext = false; btnSlow.setAttribute('aria-pressed', 'false'); }
    const strokes = rec.strokes.map(s => L.Tl + s);
    const top = [C[0] + off[0] + (L.x[0] - L.W / 2) * CELL_KM, 3.6, C[2] + off[1]];
    const bx = (() => { let best = null; for (let c = L.contact; c >= 0; c = L.p[c]) { const hk = (L.H - 1 - L.y[c]) * CELL_KM; if (hk >= 1.3) { best = c; break; } } return best == null ? L.contact : best; })();
    const baseP = [C[0] + off[0] + (L.x[bx] - L.W / 2) * CELL_KM, 1.25, C[2] + off[1]];
    flash = { type: 'cg', L, off, pts, strokes, tau: 0, end: strokes[strokes.length - 1] + .45, slow, light: top, lightB: baseP, rec };
    const segs3 = pts.map(p => [p[0], p[1], p[2], p[3]]);
    const near = pts.reduce((m, p) => Math.min(m, Math.hypot(p[0][0], p[0][1], p[0][2])), 1e9);
    lastInfo = { type: 'cg', n: strokes.length, delay: near * 1000 / TH.soundSpeed(15) };
    flash.segs3 = segs3;
  } else {
    const pos = [C[0] + (r() - .3) * 6, 5.5 + r() * 3, C[2] + (r() - .5) * 5];
    const pulses = []; let t = 0; const n = 3 + Math.floor(r() * 5);
    for (let i = 0; i < n; i++) { pulses.push([t, .35 + .65 * r(), [pos[0] + (r() - .5) * 3, pos[1] + (r() - .5), pos[2] + (r() - .5) * 2]]); t += .03 + r() * .12; }
    flash = { type: 'ic', pulses, tau: 0, end: t + .4, light: pos, lightB: [pos[0], 3.2, pos[2]], rec };
    const segs3 = []; for (let i = 0; i < 40; i++) { const a = [pos[0] + (r() - .5) * 5, pos[1] + (r() - .5) * 1.5, pos[2] + (r() - .5) * 3]; segs3.push([a, [a[0] + .2, a[1], a[2]], 0, 30]); }
    const dist = Math.hypot(pos[0], pos[1], pos[2]);
    lastInfo = { type: 'ic', delay: dist * 1000 / TH.soundSpeed(15) };
    flash.segs3 = segs3;
  }
  if (!flash.slow) thunder(flash.segs3, 0);
}
let pendingCG = null;

/* --------------------------------------------------------------- controls */
const $ = id => document.getElementById(id);
const btnSnd = $('snd'), btnSlow = $('slow'), btnCount = $('count'), btnPause = $('pause');
let paused = false, showCount = false;
btnSnd.onclick = () => {
  if (!AC) startAudio();
  soundOn = !soundOn; btnSnd.setAttribute('aria-pressed', String(soundOn));
  if (AC.state === 'suspended') AC.resume();
  ambGain.gain.setTargetAtTime(soundOn ? 1 : 0, AC.currentTime, .4);
  master.gain.setTargetAtTime(soundOn ? .9 : 0, AC.currentTime, .1);
};
$('up').oninput = e => { storm.P.wbar = +e.target.value; $('upv').textContent = (+e.target.value).toFixed(1).replace('.0', '') + ' m/s'; };
$('dist').oninput = e => { D = +e.target.value; placeStorm(); $('distv').textContent = (+e.target.value).toFixed(1).replace('.0', '') + ' km'; };
btnSlow.onclick = () => { slowNext = !slowNext; btnSlow.setAttribute('aria-pressed', String(slowNext)); };
btnCount.onclick = () => { showCount = !showCount; btnCount.setAttribute('aria-pressed', String(showCount)); dial.classList.toggle('on', showCount); };
btnPause.onclick = () => { paused = !paused; btnPause.setAttribute('aria-pressed', String(paused)); btnPause.textContent = paused ? 'Play' : 'Pause'; };

let visible = true;
new IntersectionObserver(es => { visible = es[0].isIntersecting; }, { threshold: 0.01 }).observe(stage);

/* ------------------------------------------------------------- readouts */
function readouts() {
  $('r1').textContent = (storm.E / 1000).toFixed(0) + ' kV/m';
  const win = Math.min(300, storm.t), n = storm.flashes.filter(f => f.t > storm.t - win).length;
  $('r2').textContent = (n / (win / 60)).toFixed(1);
  if (lastInfo) {
    $('r3').textContent = lastInfo.type === 'cg' ? `to the sea, ${lastInfo.n} stroke${lastInfo.n > 1 ? 's' : ''}` : 'in the cloud';
    $('r4').textContent = lastInfo.delay.toFixed(1) + ' s';
  }
}

/* -------------------------------------------------------------- the dial */
function drawDial() {
  const dpr = Math.min(2, devicePixelRatio || 1), w = dial.clientWidth, h = dial.clientHeight;
  if (dial.width !== Math.round(w * dpr)) { dial.width = Math.round(w * dpr); dial.height = Math.round(h * dpr); }
  const g = dial.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  if (!showCount) return;
  const small = w < 520, R = small ? 24 : 38, fs = small ? 11.5 : 13.5, lh = fs * 1.35;
  const occ = storm.occasions.slice(-40);
  const meds = occ.map(o => o.half).sort((x, y) => x - y), med = meds.length ? meds[Math.floor(meds.length / 2)] : 0;
  const lines = [
    ['Above threshold, as a half-turn', ''],
    ['Count since the last flash', (storm.occ.arc / storm.P.sigma).toFixed(1)],
    ['At the flash, median of the last ' + occ.length, med.toFixed(2)]
  ];
  g.font = `${fs}px "IM Fell English SC", Georgia, serif`;
  const tw = Math.max(...lines.map(l => g.measureText(l[0] + (l[1] ? '  ' + l[1] : '')).width));
  const pad = 10, bw = R * 2 + 18 + tw + pad * 2 + 14, bh = Math.max(R + 34, lines.length * lh + 18);
  const x0 = 10, y0 = 10;
  g.fillStyle = 'rgba(10,14,22,.58)'; g.fillRect(x0, y0, bw, bh);
  const cx = x0 + pad + R + 6, cy = y0 + bh - 18;
  g.strokeStyle = 'rgba(255,253,248,.55)'; g.lineWidth = 1;
  g.beginPath(); g.arc(cx, cy, R, Math.PI, 2 * Math.PI); g.stroke();
  g.fillStyle = '#e0ae35';
  for (const o of occ) { const a = Math.PI + o.half * Math.PI; g.beginPath(); g.arc(cx + Math.cos(a) * (R + 5), cy + Math.sin(a) * (R + 5), small ? 1.6 : 2.1, 0, 7); g.fill(); }
  const a = Math.PI + storm.theta;
  g.strokeStyle = '#fffdf8'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + Math.cos(a) * R, cy + Math.sin(a) * R); g.stroke();
  g.fillStyle = 'rgba(255,253,248,.92)';
  g.font = `${fs - 1.5}px "IM Fell English SC", Georgia, serif`;
  g.textAlign = 'center'; g.fillText('none', cx - R, cy + 13); g.fillText('all', cx + R, cy + 13); g.textAlign = 'left';
  g.font = `${fs}px "IM Fell English SC", Georgia, serif`;
  const tx = cx + R + 18;
  lines.forEach((l, i) => { const y = y0 + 8 + lh * (i + .8); g.fillText(l[0], tx, y); if (l[1]) { g.fillStyle = '#e0ae35'; g.fillText(l[1], tx + g.measureText(l[0] + '  ').width, y); g.fillStyle = 'rgba(255,253,248,.92)'; } });
}

/* -------------------------------------------------------------- render */
let scale = 0.5, steps = 56, ftimes = [], lastT = performance.now(), simT = 0, uT = 0;
let flSm = 0, fl2 = 0, fl3 = 0, readT = 0, prevNow = performance.now();
const farFlash = [{ v: 0, pos: FAR_POS[0] }, { v: 0, pos: FAR_POS[1] }];
function camera(w, h) {
  const asp = w / h, tx = asp >= 1 ? .86 : .56, ty = tx / asp, hf = asp >= 1 ? .2 : .22;
  const tp = (.5 - hf) * 2 * ty, p = Math.atan(tp);
  return { R: [1, 0, 0], U: [0, Math.cos(p), -Math.sin(p)], F: [0, Math.sin(p), Math.cos(p)], tan: [tx, ty] };
}
function setCam(u, cam) { gl.uniform3fv(u.uR, cam.R); gl.uniform3fv(u.uU, cam.U); gl.uniform3fv(u.uF, cam.F); gl.uniform2fv(u.uTan, cam.tan); }

function frame(now) {
  requestAnimationFrame(frame);
  let rdt = Math.min(.1, (now - lastT) / 1000); lastT = now;
  if (!visible || document.hidden) return;
  if (paused) rdt = 0;
  const rate = flash && flash.slow && flash.tau < flash.L.Tl + .03 ? 1 / slowFactor : 1;
  const dt = rdt * rate;
  // the storm
  let n = Math.round(dt / storm.P.dt);
  if (dt > 0 && n === 0 && Math.random() < dt / storm.P.dt) n = 1;
  for (let i = 0; i < n; i++) { const ev = storm.step(); if (ev) { if (!flash || flash.type === 'ic') startFlash(ev); } }
  if (pendingCG && leaderQueue.length) { const r = pendingCG; pendingCG = null; startFlash(r); }
  far.forEach((s, k) => { const m = Math.round(dt / s.P.dt); for (let i = 0; i < m; i++) if (s.step()) farFlash[k].v = .8 + .6 * Math.random(); farFlash[k].v *= Math.exp(-rdt / .18); });
  uT += dt;
  // the flash
  let mainB = 0, branchB = 0, leadB = 0, reveal = 1e9, target = 0, light = [0, 50, 0], lightB = [0, 50, 0];
  if (flash) {
    flash.tau += dt; const t = flash.tau; light = flash.light; lightB = flash.lightB || flash.light;
    if (flash.type === 'cg') {
      const Tl = flash.L.Tl;
      if (t < Tl) {
        reveal = t / STEP_T; leadB = flash.slow ? .55 : .25;
        const L = flash.L; let tip = 0;
        for (let c = L.contact; c >= 0; c = L.p[c]) if (L.d[c] <= reveal) { tip = c; break; }
        lightB = [C[0] + flash.off[0] + (L.x[tip] - L.W / 2) * CELL_KM, Math.max(1.2, (L.H - 1 - L.y[tip]) * CELL_KM), C[2] + flash.off[1]];
        target = flash.slow ? .14 + .06 * Math.sin(t / STEP_T * 1.7) : .03;
      }
      else {
        for (let k = 0; k < flash.strokes.length; k++) { const dtk = t - flash.strokes[k]; if (dtk >= 0) mainB = Math.max(mainB, (k ? .8 : 1.15) * (Math.exp(-dtk / .05) * .85 + .15 * Math.exp(-dtk / .25))); }
        const d0 = t - flash.strokes[0]; branchB = d0 >= 0 ? .9 * Math.exp(-d0 / .022) : 0;
        target = mainB * 1.2;
        if (flash.slow && t >= flash.strokes[flash.strokes.length - 1] + .3 && !flash.thunderDone) { flash.thunderDone = true; thunder(flash.segs3, 0); }
      }
    } else {
      for (const [t0, a, p] of flash.pulses) { const d = t - t0; if (d >= 0) { const v = a * Math.exp(-d / .07); if (v > target) { target = v; light = p; } } }
      target *= .9; light = light;
    }
    if (t > flash.end) { if (flash.slow && !flash.thunderDone) thunder(flash.segs3, 0); flash = null; }
  }
  if (reduced) { target *= .4; mainB = Math.min(mainB, .55); }
  // safety: the lit area follows a smoothed envelope, so the picture never strobes
  const atk = reduced ? .08 : .018, rel = reduced ? .45 : .22;
  const tau = target > flSm ? atk : rel; flSm += (target - flSm) * (1 - Math.exp(-rdt / tau / (rate < 1 ? 1 : 1)));
  if ((flash && flash.slow && rate < 1) || paused) { flSm = target; }
  // size
  const dpr = Math.min(innerWidth < 600 ? 1.5 : 2, devicePixelRatio || 1);
  const W = Math.round(cv.clientWidth * dpr), H = Math.round(cv.clientHeight * dpr);
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const aw = Math.max(64, Math.round(W * scale)), ah = Math.max(36, Math.round(H * scale));
  sizeA(aw, ah);
  const cam = camera(W, H);
  // pass 1: sky and cloud
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.viewport(0, 0, aw, ah);
  gl.useProgram(P1.p); gl.bindVertexArray(emptyVao);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, noiseTex); gl.uniform1i(P1.u.uN, 0);
  setCam(P1.u, cam);
  gl.uniform3fv(P1.u.uC, C); gl.uniform3fv(P1.u.uSun, SUN); gl.uniform1f(P1.u.uT, uT + 400);
  gl.uniform3fv(P1.u.uFP, light); gl.uniform3fv(P1.u.uFPb, lightB); gl.uniform1f(P1.u.uFl, flSm);
  gl.uniform3fv(P1.u.uFP2, farFlash[0].pos); gl.uniform1f(P1.u.uFl2, farFlash[0].v * (reduced ? .4 : 1));
  gl.uniform3fv(P1.u.uFP3, farFlash[1].pos); gl.uniform1f(P1.u.uFl3, farFlash[1].v * (reduced ? .4 : 1));
  gl.uniform1i(P1.u.uSteps, steps); gl.uniform2f(P1.u.uRes, aw, ah);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  // pass 2: the channel and its reflection, into their own buffer (max blending, so joints do not bead)
  sizeB(W, H);
  const drawBolt = flash && flash.type === 'cg' && boltCount;
  if (drawBolt || boltDirty) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, boltFbo); gl.viewport(0, 0, W, H);
    gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    boltDirty = false;
    if (drawBolt) {
      gl.enable(gl.BLEND); gl.blendEquation(gl.MAX);
      gl.useProgram(P3.p); gl.bindVertexArray(boltVao); setCam(P3.u, cam);
      gl.uniform2f(P3.u.uRes, W, H); gl.uniform1f(P3.u.uT, uT);
      gl.uniform1f(P3.u.uReveal, reveal); gl.uniform1f(P3.u.uMainB, mainB); gl.uniform1f(P3.u.uBranchB, branchB); gl.uniform1f(P3.u.uLeadB, leadB);
      gl.uniform1f(P3.u.uBase, CLOUD_BASE);
      const k = Math.max(.6, 7 / D);
      gl.uniform1f(P3.u.uCore, 1.1 * dpr * k); gl.uniform1f(P3.u.uGlowW, 7 * dpr * k); gl.uniform1f(P3.u.uPad, 44 * dpr * k);
      for (const mir of [1, 0]) { gl.uniform1f(P3.u.uMir, mir); gl.drawArrays(gl.TRIANGLES, 0, boltCount); }
      gl.blendEquation(gl.FUNC_ADD); gl.disable(gl.BLEND); gl.bindVertexArray(null);
      boltDirty = true;
    }
  }
  // pass 3: sea, bolt, grade
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, W, H);
  gl.useProgram(P2.p); gl.bindVertexArray(emptyVao);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, noiseTex); gl.uniform1i(P2.u.uN, 0);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, fboTex); gl.uniform1i(P2.u.uA, 1);
  gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, boltTex); gl.uniform1i(P2.u.uB, 2);
  setCam(P2.u, cam); gl.uniform1f(P2.u.uT, uT); gl.uniform1f(P2.u.uFl, flSm); gl.uniform3fv(P2.u.uFP, light);
  gl.uniform1f(P2.u.uExp, 1.5); gl.uniform1f(P2.u.uBolt, 1); gl.uniform2f(P2.u.uRes, W, H);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  // quality
  ftimes.push(rdt); if (ftimes.length > 45) {
    const m = ftimes.reduce((a, b) => a + b) / ftimes.length; ftimes = [];
    if (m > .026 && (scale > .3 || steps > 32)) { if (steps > 32) steps -= 8; else scale -= .05; }
    else if (m < .014 && (scale < .55 || steps < 64)) { if (steps < 64) steps += 8; else scale += .05; }
  }
  readT += (now - prevNow) / 1000; prevNow = now; if (readT > .25) { readT = 0; readouts(); drawDial(); }
}
readouts();
requestAnimationFrame(frame);

/* for tests */
window.__thunder = {
  storm, get flash() { return flash; }, leaders: leaderQueue,
  force(type) { const rec = { t: storm.t, type, strokes: [0, .06, .13, .2] }; startFlash(rec); },
  setQuality(s, st) { scale = s; steps = st; ftimes = []; },
  freeze(tau) { if (flash) { flash.tau = tau; } paused = true; }
};
})();
