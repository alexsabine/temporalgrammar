/* ───────────────────────── the world: sky, ground, the golden string, tunnels, motes ───────────────────────── */
const V3 = THREE.Vector3, col = (r, g, b) => new THREE.Color(r, g, b), hex = h => new THREE.Color(h);
const SU = { uT: { value: 0 }, uFogCol: { value: col(0, 0, 0) }, uFogDen: { value: .004 }, uBeat: { value: 0 }, uBeatM: { value: 0 }, uHead: { value: 0 }, uAhead: { value: 900 }, uCam: { value: new V3() } };
scene.fog = new THREE.FogExp2(0x000000, .004);
const NOISE = `
float hh(vec3 p){ p=fract(p*.1031); p+=dot(p,p.yzx+33.33); return fract((p.x+p.y)*p.z); }
float vn(vec3 x){ vec3 i=floor(x), f=fract(x); f=f*f*(3.-2.*f);
  return mix(mix(mix(hh(i),hh(i+vec3(1,0,0)),f.x),mix(hh(i+vec3(0,1,0)),hh(i+vec3(1,1,0)),f.x),f.y),
             mix(mix(hh(i+vec3(0,0,1)),hh(i+vec3(1,0,1)),f.x),mix(hh(i+vec3(0,1,1)),hh(i+vec3(1,1,1)),f.x),f.y),f.z); }
float fbm(vec3 p){ return vn(p)*.5+vn(p*2.03+7.)*.27+vn(p*4.1+13.)*.15+vn(p*8.3+29.)*.08; }
vec3 hue(float h){ return clamp(abs(fract(h+vec3(0.,.6667,.3333))*6.-3.)-1.,0.,1.); }`;

/* the sky: a gradient, a sun with Blake's spokes of light about it, painted cloud, stars */
const skyU = { uZen: { value: col(0, 0, 0) }, uHor: { value: col(0, 0, 0) }, uGnd: { value: col(0, 0, 0) }, uSunCol: { value: col(0, 0, 0) }, uSun: { value: new V3(0, 1, 0) },
  uStars: { value: 0 }, uCloud: { value: 0 }, uRays: { value: 0 }, uGain: { value: 1 }, uT: SU.uT };
const skyMat = new THREE.ShaderMaterial({ uniforms: skyU, side: THREE.BackSide, depthWrite: false, depthTest: false, fog: false,
  vertexShader: 'varying vec3 vD; void main(){ vD=position; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }',
  fragmentShader: NOISE + `uniform vec3 uZen,uHor,uGnd,uSunCol,uSun; uniform float uStars,uCloud,uRays,uGain,uT; varying vec3 vD;
void main(){ vec3 d=normalize(vD); float h=d.y;
  vec3 c=mix(uHor,uZen,pow(clamp(h,0.,1.),.5)); c=mix(c,uGnd,smoothstep(.0,-.3,h));
  float sd=max(dot(d,uSun),0.);
  c+=uSunCol*(smoothstep(.9994,.9997,sd)*30.+pow(sd,180.)*1.6+pow(sd,14.)*.4+pow(sd,3.)*.12);
  vec3 sx=normalize(cross(uSun,vec3(.01,1.,.02))), sy=cross(sx,uSun); float ang=atan(dot(d,sy),dot(d,sx));
  float sp=pow(.5+.5*sin(ang*16.+sin(ang*5.+uT*.05)*1.3),4.)*pow(sd,3.)*(1.-smoothstep(.9992,.9996,sd));
  c+=uSunCol*sp*uRays;
  vec2 q=d.xz/(abs(h)+.16); float n=fbm(vec3(q*1.1+uT*.006,uT*.003)); n+=.25*vn(vec3(q*5.,2.));
  float cl=smoothstep(.52,.86,n)*smoothstep(-.04,.16,h);
  c=mix(c,(uHor*1.15+uSunCol*.45*pow(sd,2.))*(.75+.5*smoothstep(.6,1.,n)),cl*uCloud);
  vec3 g=floor(d*240.); float s1=step(.9988,hh(g))*smoothstep(.0,.25,h);
  c+=vec3(1.,.94,.84)*s1*uStars*3.*(.55+.45*sin(uT*2.5+hh(g+3.)*50.));
  gl_FragColor=vec4(c*uGain,1.); }` });
const sky = new THREE.Mesh(new THREE.SphereGeometry(1200, 48, 24), skyMat); sky.renderOrder = -10; sky.frustumCulled = false; scene.add(sky);

/* the ground far below or just beneath: meadow, a ruled floor, or a sea of cloud */
const gndU = { uA: { value: col(0, 0, 0) }, uB: { value: col(0, 0, 0) }, uGrid: { value: 0 }, uSea: { value: 0 }, uEmber: { value: 0 }, uSun: skyU.uSun, uSunCol: skyU.uSunCol, uT: SU.uT, uFogCol: SU.uFogCol, uFogDen: SU.uFogDen, uCam: SU.uCam };
const ground = new THREE.Mesh(new THREE.PlaneGeometry(5000, 5000).rotateX(-PI / 2), new THREE.ShaderMaterial({ uniforms: gndU, fog: false,
  vertexShader: 'varying vec3 vW; void main(){ vec4 w=modelMatrix*vec4(position,1.); vW=w.xyz; gl_Position=projectionMatrix*viewMatrix*w; }',
  fragmentShader: NOISE + `uniform vec3 uA,uB,uSun,uSunCol,uFogCol,uCam; uniform float uGrid,uSea,uEmber,uT,uFogDen; varying vec3 vW;
void main(){ vec2 p=vW.xz; float d=length(vW-uCam);
  float n=fbm(vec3(p*.035,1.)), n2=fbm(vec3(p*.3,5.));
  vec3 c=mix(uA,uB,smoothstep(.3,.7,n))*(.8+.4*n2);
  float sea=fbm(vec3(p*.012+uT*.01,uT*.02)); vec3 cs=mix(uA,uB,smoothstep(.35,.75,sea))*(.9+.5*smoothstep(.5,.9,fbm(vec3(p*.05-uT*.02,3.))));
  c=mix(c,cs,uSea);
  vec2 g=abs(fract(p/6.+.5)-.5)*6.; float ln=1.-smoothstep(0.,.06+d*.0012,min(g.x,g.y)); vec2 g2=abs(fract(p/30.+.5)-.5)*30.; ln=max(ln,1.-smoothstep(0.,.14+d*.002,min(g2.x,g2.y)));
  c=mix(c,uB*2.2,ln*uGrid);
  float em=smoothstep(.62,.9,fbm(vec3(p*.05,uT*.15))); c+=vec3(1.,.28,.04)*em*uEmber*2.5;
  c*=.35+.65*max(uSun.y,0.)+.0*uSunCol.r; c+=uSunCol*.06*max(uSun.y,0.);
  c=mix(uFogCol,c,exp(-d*uFogDen*1.4));
  gl_FragColor=vec4(c,1.); }` }));
ground.frustumCulled = false; scene.add(ground);

/* ── the golden string: two rails, a spine, sleepers. Where the way forks there are two of everything. ── */
const railM = new THREE.MeshPhysicalMaterial({ color: 0xe0ae35, metalness: 1, roughness: .26, envMapIntensity: 1.25 });
const spineM = new THREE.MeshPhysicalMaterial({ color: 0x8a5a22, metalness: .85, roughness: .42 });
for (const m of [railM, spineM]) m.onBeforeCompile = sh => { sh.uniforms.uHead = SU.uHead; sh.uniforms.uAhead = SU.uAhead;
  sh.vertexShader = 'attribute float aS; varying float vS;\n' + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n vS=aS;');
  sh.fragmentShader = 'uniform float uHead,uAhead; varying float vS;\n' + sh.fragmentShader.replace('#include <dithering_fragment>', '#include <dithering_fragment>\n float e=vS-uHead-uAhead; if(e>0.) discard; gl_FragColor.rgb+=vec3(1.,.8,.35)*smoothstep(-5.,0.,e)*6.;'); };
function forkShape(s, st) { if (!ST[st].choice) return 0; const cp = forkAt[st]; return RIDE.sstep(cp - 26, cp - 4, s) * (1 - RIDE.sstep(cp + 8, cp + 40, s)); }
const forkAt = ST.map((x, i) => x.choice ? RIDE.newRide(TR, {}).choicePoint(i) : -1), FORKW = 2.3;
function sweep(i0, i1, offR, offU, rad, sides, lat) {            /* a tube along the track between samples i0 and i1 */
  const pos = [], nor = [], aS = [], idx = []; let k = 0;
  for (let i = i0; i <= i1; i += 2, k++) { const j = Math.min(i, TR.N - 1), s = j * .5, o = offR + (lat ? lat(s) : 0);
    const px = TR.pos[j * 3] + TR.rt[j * 3] * o + TR.up[j * 3] * offU, py = TR.pos[j * 3 + 1] + TR.rt[j * 3 + 1] * o + TR.up[j * 3 + 1] * offU, pz = TR.pos[j * 3 + 2] + TR.rt[j * 3 + 2] * o + TR.up[j * 3 + 2] * offU;
    for (let a = 0; a < sides; a++) { const an = a / sides * TAU, c = Math.cos(an), sn = Math.sin(an), nx = TR.rt[j * 3] * c + TR.up[j * 3] * sn, ny = TR.rt[j * 3 + 1] * c + TR.up[j * 3 + 1] * sn, nz = TR.rt[j * 3 + 2] * c + TR.up[j * 3 + 2] * sn;
      pos.push(px + nx * rad, py + ny * rad, pz + nz * rad); nor.push(nx, ny, nz); aS.push(s); }
    if (k > 0) for (let a = 0; a < sides; a++) { const b = (a + 1) % sides, p0 = (k - 1) * sides, p1 = k * sides; idx.push(p0 + a, p1 + a, p0 + b, p0 + b, p1 + a, p1 + b); } }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3)); g.setAttribute('aS', new THREE.Float32BufferAttribute(aS, 1)); g.setIndex(idx); return g; }
const railsOf = [];                                                  /* per station: the meshes of its track */
const tieGeo = new THREE.BoxGeometry(1.5, .07, .2), tieM = new THREE.MeshStandardMaterial({ color: 0x5a3a1c, roughness: .8 }), tiesOf = [];
for (let st = 0; st < NST; st++) { const i0 = Math.round(TR.s0[st] / .5), i1 = Math.min(TR.N - 1, Math.round(TR.s0[st + 1] / .5) + 2), grp = new THREE.Group(), ties = []; scene.add(grp); railsOf.push(grp);
  const branches = ST[st].choice ? [-1, 1] : [0];
  for (const br of branches) { const lat = br ? (s => br * FORKW * forkShape(s, st)) : null;
    for (const side of [-1, 1]) { const m = new THREE.Mesh(sweep(i0, i1, side * .55, .0, .06, 6, lat), railM); m.castShadow = true; m.receiveShadow = true; grp.add(m); }
    const sp = new THREE.Mesh(sweep(i0, i1, 0, -.3, .1, 6, lat), spineM); sp.castShadow = true; grp.add(sp);
    for (let i = i0; i < i1; i += 3) { const s = i * .5, f = lat ? lat(s) : 0; if (br === 1 && Math.abs(f) < .04) continue; ties.push([i, f]); } }
  const tm = new THREE.InstancedMesh(tieGeo, tieM, ties.length), m4 = new THREE.Matrix4(), X = new V3(), Y = new V3(), Z = new V3(), Q = new V3(); ties.sort((a, b) => a[0] - b[0]);
  ties.forEach(([i, f], k) => { X.fromArray(TR.rt, i * 3); Y.fromArray(TR.up, i * 3); Z.fromArray(TR.tan, i * 3); Q.fromArray(TR.pos, i * 3).addScaledVector(X, f).addScaledVector(Y, -.12); m4.makeBasis(X, Y, Z).setPosition(Q); tm.setMatrixAt(k, m4); });
  tm.castShadow = true; tm.receiveShadow = true; tm.frustumCulled = false; tm.userData.s = ties.map(t => t[0] * .5); grp.add(tm); tiesOf.push(tm); }

/* ── a skin round the track: the wall of a tunnel or a chamber. radius(u, angle) in metres. ── */
function tubeGeo(sA, sB, radius, sides, step) { sides = sides || 32; step = step || 1; const pos = [], nor = [], uv = [], aU = [], idx = [], f = {}; const n = Math.ceil((sB - sA) / step);
  for (let k = 0; k <= n; k++) { const u = k / n, s = lerp(sA, sB, u); RIDE.frame(TR, s, f); const cx = f.p[0] + f.u[0], cy = f.p[1] + f.u[1], cz = f.p[2] + f.u[2];
    for (let a = 0; a <= sides; a++) { const an = a / sides * TAU, c = Math.cos(an), sn = Math.sin(an), r = radius(u, an), nx = f.r[0] * c + f.u[0] * sn, ny = f.r[1] * c + f.u[1] * sn, nz = f.r[2] * c + f.u[2] * sn;
      pos.push(cx + nx * r, cy + ny * r, cz + nz * r); nor.push(-nx, -ny, -nz); uv.push(a / sides, s); aU.push(u); }
    if (k > 0) for (let a = 0; a < sides; a++) { const p0 = (k - 1) * (sides + 1), p1 = k * (sides + 1); idx.push(p0 + a, p0 + a + 1, p1 + a, p0 + a + 1, p1 + a + 1, p1 + a); } }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setAttribute('aU', new THREE.Float32BufferAttribute(aU, 1)); g.setIndex(idx); return g; }
const TUNNEL_VS = `attribute float aU; varying vec2 vUv; varying float vU; varying vec3 vW; uniform float uT,uSqueeze,uBreath;
void main(){ vUv=uv; vU=aU; vec3 p=position; float w=sin(uv.y*.55-uT*1.7); p+=normal*(uSqueeze*(.32+.3*w)+uBreath*.18*sin(uT*.8+uv.y*.2));
  vec4 wp=modelMatrix*vec4(p,1.); vW=wp.xyz; gl_Position=projectionMatrix*viewMatrix*wp; }`;
function tunnelMat(kind, o) { o = o || {}; const u = { uT: SU.uT, uBeat: SU.uBeat, uBeatM: SU.uBeatM, uCam: SU.uCam, uSqueeze: { value: 0 }, uBreath: { value: 0 }, uOpen: { value: 0 }, uFade: { value: 1 }, uDisco: { value: 0 },
    uA: { value: hex(o.a || 0x2a0408) }, uB: { value: hex(o.b || 0xc8381c) }, uC: { value: hex(o.c || 0xffb07a) } };
  return new THREE.ShaderMaterial({ uniforms: u, side: THREE.DoubleSide, fog: false, defines: { [kind]: 1 }, vertexShader: TUNNEL_VS,
    fragmentShader: NOISE + `uniform float uT,uBeat,uBeatM,uSqueeze,uOpen,uFade,uDisco; uniform vec3 uA,uB,uC,uCam; varying vec2 vUv; varying float vU; varying vec3 vW;
void main(){ float a=vUv.x*6.2831853, s=vUv.y; vec3 p=vec3(cos(a)*2.2,sin(a)*2.2,s*.22); vec3 c; float d=length(vW-uCam);
#ifdef WOMB
  float back=fbm(p*.55+vec3(0.,0.,uT*.02)), lit=smoothstep(.3,.75,back);
  float r1=1.-abs(2.*vn(p*1.15+3.)-1.), r2=1.-abs(2.*vn(p*3.1+9.)-1.), veins=pow(r1,9.)*.9+pow(r2,12.)*.45;
  c=mix(uA,uB,lit)+uC*pow(lit,3.)*.55; c*=1.-veins*.7; c+=uB*veins*.25*uBeat;
  c*=.72+.5*uBeatM+.1*uBeat;
  for(int k=0;k<4;k++){ float fk=float(k); vec2 ctr=vec2(fract(.13+fk*.27+uT*(.011+.004*fk)), 70.+fk*5.+sin(uT*(.07+.02*fk)+fk*2.)*9.+15.*fract(fk*.37));
    vec2 dd=vec2(abs(fract(vUv.x-ctr.x+.5)-.5)*11., (s-ctr.y)*.42); float l=exp(-dot(dd,dd)*1.6);
    vec3 dc = k==0?vec3(1.,.18,.55): k==1?vec3(.5,.28,1.): k==2?vec3(1.,.72,.18): vec3(.15,.75,1.);
    c+=dc*l*uDisco*(.5+.5*sin(uT*1.3+fk*1.7))*.85; }
  c*=1.35;
#endif
#ifdef CANAL
  float fold=pow(sin(s*2.6+sin(a*3.)*.7-uT*.6)*.5+.5,1.5), n=fbm(p*1.4), rib=sin(a*9.+n*6.)*.5+.5;
  c=mix(uA,uB,fold*.55+n*.45)*(.5+1.1*uSqueeze)*(.6+.4*rib);
  float r1=1.-abs(2.*vn(p*1.6+3.)-1.); c*=1.-pow(r1,9.)*.6;
  c+=uC*pow(vU,9.)*uOpen*uOpen*2.2; c+=uB*.35*uBeat*fold;
#endif
#ifdef PALE
  float fold=sin(s*1.4+sin(a*2.)*.9)*.5+.5, n=fbm(p*.9+vec3(0.,0.,uT*.03));
  c=mix(uA,uB,fold*.35+n*.65)*.8; vec2 sc=vec2(vUv.x*150.,s*9.); vec2 cf=fract(sc)-.5; float st=step(.985,hh(vec3(floor(sc),3.)))*smoothstep(.3,.0,length(cf)); c+=vec3(.95,.97,1.)*st*2.2*smoothstep(.1,.6,vU);
  c+=uC*pow(1.-vU,4.)*.35;
#endif
#ifdef DARK
  float n=fbm(p*1.2); c=mix(uA,uB,n)*.6; c+=uC*pow(.5+.5*sin(s*3.1),40.)*.5;
#endif
  c*=uFade*exp(-d*.012);
  gl_FragColor=vec4(c,1.); }` }); }

/* ── motes: dust, stars, sparks, leaves, lanterns. A cloud of points that wraps round the rider so it never runs out. ── */
function motes(n, box, o) { o = o || {}; const pos = new Float32Array(n * 3), sd = new Float32Array(n), r = RIDE.rng(o.seed || 7); for (let i = 0; i < n; i++) { pos[i * 3] = r() * box; pos[i * 3 + 1] = r() * box * (o.flat || 1); pos[i * 3 + 2] = r() * box; sd[i] = r(); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('aSeed', new THREE.BufferAttribute(sd, 1));
  const u = { uT: SU.uT, uCam: SU.uCam, uBox: { value: new V3(box, box * (o.flat || 1), box) }, uDrift: { value: new V3().fromArray(o.drift || [0, 0, 0]) }, uSize: { value: o.size || 6 }, uCol: { value: hex(o.color || 0xffffff) }, uCol2: { value: hex(o.color2 !== undefined ? o.color2 : (o.color || 0xffffff)) },
    uGain: { value: o.gain !== undefined ? o.gain : 1 }, uJit: { value: o.jit || 0 }, uBeat: SU.uBeat, uPulse: { value: o.pulse || 0 }, uRes: U.uRes };
  const m = new THREE.Points(g, new THREE.ShaderMaterial({ uniforms: u, transparent: true, depthWrite: false, blending: o.solid ? THREE.NormalBlending : THREE.AdditiveBlending, fog: false,
    vertexShader: `attribute float aSeed; uniform float uT,uSize,uJit,uBeat,uPulse; uniform vec3 uCam,uBox,uDrift; uniform vec2 uRes; varying float vS; varying float vF;
void main(){ vec3 p=position+uDrift*uT*(.6+.8*aSeed); p+=uJit*vec3(sin(uT*(.7+aSeed)+aSeed*40.),cos(uT*(.5+aSeed*.7)+aSeed*17.),sin(uT*(.6+aSeed*.4)+aSeed*29.));
  p=mod(p-uCam+uBox*.5,uBox)-uBox*.5+uCam; vec4 mv=viewMatrix*vec4(p,1.); gl_Position=projectionMatrix*mv; vS=aSeed;
  float edge=1.-smoothstep(.36,.5,length((p-uCam)/uBox)); vF=edge*smoothstep(.3,1.2,-mv.z);
  gl_PointSize=uSize*(.5+aSeed)*(1.+uPulse*uBeat)*uRes.y/900.*(14./max(1.,-mv.z)); }`,
    fragmentShader: `uniform vec3 uCol,uCol2; uniform float uGain,uT; varying float vS; varying float vF;
void main(){ vec2 q=gl_PointCoord-.5; float d=length(q); float a=smoothstep(.5,.0,d); a*=a; vec3 c=mix(uCol,uCol2,vS);
  gl_FragColor=vec4(c*uGain*(.6+.4*sin(uT*(1.+vS*3.)+vS*60.)), a*vF); }` }));
  m.frustumCulled = false; m.renderOrder = 5; return m; }
/* a glow that always faces the rider: a light at the end, a lantern, a sun close to */
function glow(color, size, gain) { const m = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShaderMaterial({ uniforms: { uCol: { value: hex(color) }, uGain: { value: gain || 1 }, uRays: { value: 0 }, uT: SU.uT }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: false,
    vertexShader: 'varying vec2 vUv; void main(){ vUv=uv-.5; vec4 mv=modelViewMatrix*vec4(0.,0.,0.,1.); mv.xy+=position.xy*vec2(length(modelMatrix[0].xyz),length(modelMatrix[1].xyz)); gl_Position=projectionMatrix*mv; }',
    fragmentShader: 'uniform vec3 uCol; uniform float uGain,uRays,uT; varying vec2 vUv; void main(){ float d=length(vUv)*2.; float a=exp(-d*d*9.)*1.6+exp(-d*3.2)*.35; float an=atan(vUv.y,vUv.x); a+=uRays*pow(.5+.5*sin(an*12.+sin(an*4.+uT*.2)),5.)*exp(-d*2.2)*.8; a*=smoothstep(1.,.7,d); gl_FragColor=vec4(uCol*a*uGain,1.); }' }));
  m.scale.setScalar(size); m.renderOrder = 6; m.frustumCulled = false; return m; }

/* ── clay people. Everyone you meet is made the way you are, in another colour. They face +x. ── */
const clayM = c => { const m = mat({ color: c, rough: .5, spec: .7, bump: 1, speck: .5 }); m.clearcoat = .25; m.clearcoatRoughness = .4; return m; };
const whiteM = new THREE.MeshPhysicalMaterial({ color: 0xf2ede2, roughness: .25, clearcoat: .6 }), pupilM = new THREE.MeshPhysicalMaterial({ color: 0x15100d, roughness: .08, clearcoat: 1 }), glintM = new THREE.MeshBasicMaterial({ color: 0xffffff });
let FG = null;
function figGeos() { if (FG) return FG; const pts = []; for (let k = 0; k <= 10; k++) { const ph = lerp(1.95, .72, k / 10); pts.push(new V3(.72 + .8 * Math.cos(ph) - (.72 + .8 * Math.cos(1.95)), 0, .8 * Math.sin(ph) - .8 * Math.sin(1.95))); }
  FG = { foot: blob(.2, 1.25, .5, 1, .015, 5, 18), body: blob(1, .56, .6, .54, .06, 1.5, 36), head: blob(.5, 1, .94, 1, .035, 2.4, 32), eye: new THREE.SphereGeometry(.125, 18, 12), pup: new THREE.SphereGeometry(.078, 14, 10), gl: new THREE.SphereGeometry(.02, 8, 6),
    smile: new THREE.TorusGeometry(.065, .014, 6, 14, PI * .9), arm: [1, -1].map(s => clayify(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts.map(p => new V3(p.x, 0, p.z * s))), 22, .115, 10, false), .014, 3)), hand: blob(.16, 1, 1, 1, .014, 4, 14), end: pts[10] }; return FG; }
function figure(color, parent) { const G = figGeos(), g = new THREE.Group(), b = new THREE.Group(), m = clayM(color); g.add(b); (parent || scene).add(g);
  [-1, 1].forEach(s => mesh(G.foot, m, .1, .09, s * .24, b)); mesh(G.body, m, 0, .66, 0, b);
  const head = new THREE.Group(); head.position.set(.04, 1.4, 0); b.add(head); mesh(G.head, m, 0, 0, 0, head);
  const eyes = [-1, 1].map(s => { const e = new THREE.Group(); e.position.set(.41, .05, s * .2); head.add(e); const w = new THREE.Mesh(G.eye, whiteM); w.scale.x = .55; e.add(w); const p = new THREE.Mesh(G.pup, pupilM); p.scale.x = .6; p.position.x = .045; e.add(p); const gl = new THREE.Mesh(G.gl, glintM); gl.position.set(.045, .035, -.025); p.add(gl); e.userData.p = p; return e; });
  const sm = new THREE.Mesh(G.smile, pupilM); sm.rotation.set(0, PI / 2, PI * 1.05); sm.position.set(.485, -.14, 0); head.add(sm);
  const arms = [1, -1].map((s, k) => { const a = new THREE.Mesh(G.arm[k], m), end = new THREE.Mesh(G.hand, m); end.position.set(G.end.x, 0, G.end.z * s); a.add(end); a.castShadow = end.castShadow = true; const p = new THREE.Group(); p.position.set(.72 + .8 * Math.cos(1.95), .98, s * .8 * Math.sin(1.95) * .66); p.add(a); b.add(p); p.userData.s = s; return p; });
  const f = { g, b, m, head, eyes, arms, ph: (figure.n = (figure.n || 0) + 1) * 2.399 % TAU }; setPose(f, {}, 0); return f; }
/* o: hold 0..1 (arms brought round), turn (head), nod, lean, gy/gz (gaze), shut */
function setPose(f, o, t) { const bob = Math.sin(t * 1.9 + f.ph) * .012 + (o.hop || 0), sq = 1 + Math.sin(t * 1.9 + f.ph + 1.2) * .012; f.b.position.y = bob; f.b.rotation.z = o.lean || 0; f.b.scale.set(sq, 1 / sq, sq);
  f.head.rotation.set(Math.sin(t * .7 + f.ph) * .05 + (o.tilt || 0), o.turn || 0, -(o.nod || 0));
  const blink = (Math.sin(t * .9 + f.ph * 7) > .985 || o.shut) ? .12 : 1; f.eyes.forEach(e => { e.scale.y = blink; e.userData.p.position.y = RIDE.clamp(o.gy || 0, -.04, .04); e.userData.p.position.z = RIDE.clamp(o.gz || 0, -.035, .035); });
  f.arms.forEach(p => { const h = o.hold || 0; p.rotation.x = p.userData.s * (1 - h) * 1.2; p.rotation.z = (o.lift || 0); p.rotation.y = -p.userData.s * (o.open || 0) * h; p.scale.set(.55 + .45 * h, 1, .7 + .3 * h); }); }
const tint = (rgb, turn, light) => { const c = col(rgb[0], rgb[1], rgb[2]), h = {}; c.getHSL(h); return new THREE.Color().setHSL((h.h + turn + 1) % 1, RIDE.clamp(h.s * .9 + .1, 0, 1), RIDE.clamp(h.l + (light || 0), .2, .72)); };

/* ── the carriage, and the hands on the bar. Local axes: +z forward, +y up, +x to the rider's left. ── */
const car = new THREE.Group(); scene.add(car); const carBody = new THREE.Group(); car.add(carBody); car.add(camera);
const brassM = new THREE.MeshPhysicalMaterial({ color: 0xd8a84a, metalness: 1, roughness: .22, clearcoat: .3 });
const CARS = { cradle: { name: 'The Cradle', line: 'Carries a middling past.', q: .6, color: [.80, .52, .30] }, ark: { name: 'The Ark', line: 'Carries the long past.', q: .88, color: [.20, .42, .62] }, chariot: { name: 'The Chariot', line: 'Carries only the latest.', q: .3, color: [.86, .34, .16] } };
let lantern = null, lanternG = null, lanternL = null, hands = [], handM = null, tokens = [], carKind = 'cradle';
const CURVE = [a => { const th = a * 5 * PI, r = a; return [r * Math.cos(th), 0, r * Math.sin(th)]; }, a => { const th = a * 3.4 * PI, r = .09 * Math.exp(.225 * th); return [r * Math.cos(th), a * .25, r * Math.sin(th)]; },
  a => { const th = a * TAU, r = .68 + .32 * Math.cos(5 * th); return [r * Math.cos(th), 0, r * Math.sin(th)]; }, a => { const th = a * TAU; return [(Math.sin(th) + 2 * Math.sin(2 * th)) / 3, -Math.sin(3 * th) * .16 + .16, (Math.cos(th) - 2 * Math.cos(2 * th)) / 3]; },
  a => { const th = a * TAU, d = 1 + Math.sin(th) * Math.sin(th); return [1.1 * Math.cos(th) / d, 0, 1.1 * Math.sin(th) * Math.cos(th) / d]; }, a => { const th = a * TAU, r = .6 + .4 * Math.cos(3 * th); return [r * Math.cos(th), .12 * Math.sin(6 * th) + .12, r * Math.sin(th)]; }];
function buildCar(kind) { carKind = kind; while (carBody.children.length) carBody.remove(carBody.children[0]); tokens = []; hands = [];
  const C = CARS[kind], cc = col(C.color[0], C.color[1], C.color[2]);
  const hullM = kind === 'cradle' ? mat({ mode: 'WOOD', rough: .5, spec: .5, env: .9 }) : kind === 'ark' ? mat({ color: cc, rough: .46, spec: .7, bump: 1.2, speck: .6, smear: .3, color2: 0x9fb6c9 }) : new THREE.MeshPhysicalMaterial({ color: 0xc9812e, metalness: 1, roughness: .3, clearcoat: .4 });
  const trimM = kind === 'chariot' ? mat({ color: 0x7a1c10, rough: .5, spec: .7 }) : brassM;
  mesh(rbox(1.5, .16, 2.9, .07, .008, 6), hullM, 0, .22, .2, carBody);                              /* floor */
  for (const s of [-1, 1]) mesh(rbox(.14, .62, 2.7, .06, .008, 6), hullM, s * .72, .56, .2, carBody);   /* sides */
  mesh(rbox(1.5, .7, .16, .07, .008, 6), hullM, 0, .6, -1.2, carBody);                              /* back */
  const prow = mesh(kind === 'ark' ? blob(.62, 1.15, .62, 1.5, .03, 2.2, 36) : rbox(1.5, .62, .7, .2, .012, 5), hullM, 0, kind === 'ark' ? .5 : .52, kind === 'ark' ? 1.55 : 1.42, carBody);
  if (kind === 'cradle') for (const s of [-1, 1]) { const k = mesh(blob(.11, 1, 1, 1, .01, 6, 16), brassM, s * .72, .93, 1.7, carBody); k.castShadow = true; }
  if (kind === 'chariot') for (const s of [-1, 1]) { const h = mesh(clayify(new THREE.TorusGeometry(.26, .06, 10, 28, PI * 1.5), .006, 8), hullM, s * .5, .98, 1.62, carBody); h.rotation.set(0, PI / 2, -.5); }
  const bar = mesh(new THREE.CylinderGeometry(.035, .035, 1.5, 16).rotateZ(PI / 2), brassM, 0, .84, .58, carBody); for (const s of [-1, 1]) mesh(new THREE.CylinderGeometry(.03, .03, .3, 12), brassM, s * .7, .7, .58, carBody);
  mesh(rbox(1.24, .05, .26, .02, .004, 8), trimM, 0, .86, 1.08, carBody);                           /* the shelf where the marks are kept */
  const stem = mesh(new THREE.CylinderGeometry(.014, .02, .26, 10), brassM, 0, 1.0, 1.52, carBody);
  lantern = new THREE.Mesh(new THREE.SphereGeometry(.05, 20, 14), new THREE.MeshBasicMaterial({ color: 0xffffff })); lantern.position.set(0, 1.17, 1.52); carBody.add(lantern); lanternG = glow(0xffffff, .55, .5); lantern.add(lanternG);
  lanternL = new THREE.PointLight(0xffffff, 1.2, 9, 2); lanternL.position.copy(lantern.position); carBody.add(lanternL);
  handM = clayM(tint(C.color, .0, -.06)); handM.sheen = .1; handM.specularIntensity = .35; const fist = blob(.07, 1.15, .85, .95, .008, 9, 18), knuck = blob(.024, 1, 1, 1, .003, 20, 8), thumb = blob(.03, 1, 1, 1.6, .004, 20, 10);
  for (const s of [-1, 1]) { const h = new THREE.Group(); mesh(fist, handM, 0, .02, 0, h); const th = mesh(thumb, handM, -s * .072, -.012, .03, h); th.rotation.y = s * .8;
    const ag = new THREE.Group(); ag.rotation.set(.22, s * .2, 0); h.add(ag); mesh(blob(.06, .8, .7, 2.6, .006, 8, 16), handM, 0, -.02, -.17, ag); h.position.set(s * .3, .86, .58); carBody.add(h); hands.push(h); } }
function addToken(st, choice, given) { const phi = ST[st].phi[choice === 0 ? 0 : (choice < 0 ? 1 : 2)] || ST[st].phi[0], m = clayM(col(phi[0], phi[1], phi[2])); let g;
  if (given) g = blob(.045, 1, 1, 1, .006, 12, 14); else { const f = CURVE[(st + (choice > 0 ? 3 : 0)) % CURVE.length], pts = []; for (let k = 0; k <= 60; k++) { const p = f(k / 60); pts.push(new V3(p[0], p[1], p[2])); } g = clayify(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 90, .11, 8, false), .02, 3); g.scale(.062, .062, .062); }
  const t = mesh(g, m, .5 - tokens.length * .14, .92, 1.08, carBody); t.userData.born = SU.uT.value; t.userData.st = st; tokens.push(t); return t; }

/* ── light. One sun, which is the sky's sun; it follows the carriage so its shadows are always sharp nearby. ── */
const key = new THREE.DirectionalLight(0xffffff, 2); key.castShadow = true; key.shadow.mapSize.set(2048, 2048);
{ const sc = key.shadow.camera; sc.left = -14; sc.right = 14; sc.top = 14; sc.bottom = -14; sc.near = 1; sc.far = 90; sc.updateProjectionMatrix(); key.shadow.bias = -.0008; key.shadow.normalBias = .04; key.shadow.radius = .085 * (sc.far - sc.near) / (sc.right - sc.left); }
scene.add(key, key.target); const fill = new THREE.HemisphereLight(0xffffff, 0x000000, .3); scene.add(fill);
const pmrem = new THREE.PMREMGenerator(renderer), envScene = new THREE.Scene(); envScene.add(new THREE.Mesh(new THREE.SphereGeometry(50, 32, 16), skyMat)); let envRT = null;
function bakeEnv() { const g = skyU.uGain.value; skyU.uGain.value = g * 1.0; const rt0 = pmrem.fromScene(envScene, .02); scene.environment = rt0.texture; if (envRT) envRT.dispose(); envRT = rt0; skyU.uGain.value = g; }

/* ── the threads that come at the end: a net of hyphae grown in from all sides, onto the carriage and across the eyes ── */
const myc = (function () { const r = RIDE.rng(404), pos = [], aT = [], idx = [], tips = [], a = new V3(), b = new V3(), n1 = new V3(), n2 = new V3(), d = new V3(); let maxT = 0, nseg = 0;
  const onCar = () => r() < .12 ? new V3((r() - .5) * .7, 1.36 + (r() - .5) * .5, .1 + r() * .7) : new V3((r() - .5) * 1.5, .3 + r() * .9, -1.2 + r() * 3);
  for (let k = 0; k < 150; k++) { const an = r() * TAU, el = (r() - .3) * 1.5, R0 = 4.5 + r() * 5.5; tips.push({ p: new V3(Math.cos(an) * Math.cos(el) * R0, Math.sin(el) * R0 * .7 + .6, Math.sin(an) * Math.cos(el) * R0 + .4), t: r() * .3, life: 70 + (r() * 50 | 0), w: .005 + r() * .005 }); }
  while (tips.length && nseg < 15000) { const h = tips.pop(); let target = onCar(), t = h.t; a.copy(h.p); d.copy(target).sub(a).normalize();
    for (let i = 0; i < h.life && nseg < 15000; i++) { n1.copy(target).sub(a); const dist = n1.length(); n1.normalize(); d.lerp(n1, .13).add(n2.set(r() - .5, r() - .5, r() - .5).multiplyScalar(.5)).normalize(); b.copy(a).addScaledVector(d, .15);
      n1.set(d.y, -d.x, .3).cross(d).normalize(); n2.copy(d).cross(n1); const base = pos.length / 3;
      for (const [q, tt] of [[a, t], [b, t + .012]]) for (let c = 0; c < 3; c++) { const an = c / 3 * TAU; pos.push(q.x + (n1.x * Math.cos(an) + n2.x * Math.sin(an)) * h.w, q.y + (n1.y * Math.cos(an) + n2.y * Math.sin(an)) * h.w, q.z + (n1.z * Math.cos(an) + n2.z * Math.sin(an)) * h.w); aT.push(tt); }
      for (let c = 0; c < 3; c++) { const c2 = (c + 1) % 3; idx.push(base + c, base + 3 + c, base + c2, base + c2, base + 3 + c, base + 3 + c2); }
      a.copy(b); t += .012; nseg++; if (r() < .05 && tips.length < 500) tips.push({ p: a.clone(), t, life: (h.life - i) * .75 | 0, w: h.w * .82 }); if (dist < .22) target = onCar(); }
    maxT = Math.max(maxT, t); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('aT', new THREE.Float32BufferAttribute(aT.map(v => v / maxT), 1)); g.setIndex(idx);
  const mm = new THREE.Mesh(g, new THREE.ShaderMaterial({ uniforms: { uGrow: { value: 0 }, uT: SU.uT }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, fog: false,
    vertexShader: 'attribute float aT; varying float vT; varying float vZ; void main(){ vT=aT; vec4 mv=modelViewMatrix*vec4(position,1.); vZ=-mv.z; gl_Position=projectionMatrix*mv; }',
    fragmentShader: 'uniform float uGrow,uT; varying float vT; varying float vZ; void main(){ if(vT>uGrow) discard; float tip=smoothstep(uGrow-.035,uGrow,vT); float pk=pow(.5+.5*sin(vT*90.-uT*2.6),24.); vec3 c=vec3(.3,.34,.38)*(.45+.55*smoothstep(0.,.3,uGrow-vT))+vec3(1.,.8,.4)*tip*1.6+vec3(1.,.74,.3)*pk*.9; c*=.5+.5*smoothstep(8.,.6,vZ); c*=smoothstep(.02,.3,vZ); gl_FragColor=vec4(c,1.); }' }));
  mm.frustumCulled = false; mm.visible = false; mm.renderOrder = 7; car.add(mm); return mm; })();
