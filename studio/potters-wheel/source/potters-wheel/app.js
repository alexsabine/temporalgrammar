/* ───────────────────────── the potter's wheel: scene ───────────────────────── */
const $ = id => document.getElementById(id), lerp = (a, b, t) => a + (b - a) * t, TAU = Math.PI * 2;
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0b0a09);
const camera = new THREE.PerspectiveCamera(27, 16 / 9, .6, 60);

/* studio: a tall north window to the left, a warm wall behind, the bounce off the bench */
(function () {
  const es = new THREE.Scene(), bm = (c, i) => { const m = new THREE.MeshBasicMaterial({ color: new THREE.Color(c).multiplyScalar(i), side: THREE.DoubleSide }); m.toneMapped = false; return m; };
  es.add(new THREE.Mesh(new THREE.SphereGeometry(30, 24, 16), bm(0x2a2520, .25)));
  const add = (w, h, c, i, x, y, z) => { const p = new THREE.Mesh(new THREE.PlaneGeometry(w, h), bm(c, i)); p.position.set(x, y, z); p.lookAt(0, 0, 0); es.add(p); };
  add(8, 11, 0xf4f1ea, 11, -11, 8, 2);      // the window
  add(4, 11, 0xf4f1ea, 5, -9, 8, -6);       // its second pane
  add(9, 8, 0xffe2c0, 1.6, 11, 5, 4);       // warm wall bounce
  add(18, 5, 0xffd9b0, 2.2, 2, 10, -10);    // back strip
  add(30, 30, 0x4a3320, .55, 0, -6, 0);     // bench bounce
  const pmg = new THREE.PMREMGenerator(renderer); scene.environment = pmg.fromScene(es, .03).texture; pmg.dispose();
})();
const key = new THREE.DirectionalLight(0xfff0dc, 3.4); key.position.set(-7.5, 9.5, 4.5); key.target.position.set(0, .8, 0);
key.castShadow = true; key.shadow.mapSize.set(4096, 4096);
{ const sc = key.shadow.camera; sc.left = -7; sc.right = 7; sc.top = 6; sc.bottom = -5; sc.near = 1; sc.far = 30; sc.updateProjectionMatrix(); key.shadow.bias = -.0008; key.shadow.normalBias = .045; key.shadow.radius = .085 * (sc.far - sc.near) / (sc.right - sc.left); }
scene.add(key, key.target);
const rim = new THREE.DirectionalLight(0xffd2a6, .9); rim.position.set(6, 4, -7); scene.add(rim);

/* the set: bench, wheel, splash pan, bucket, sponge, tools, a shelf of earlier pots out of focus */
mesh(new THREE.BoxGeometry(44, .5, 26), mat({ mode: 'WOOD', rough: .6, spec: .5, env: .8 }), 0, -1.32, -2).castShadow = false;
mesh(new THREE.BoxGeometry(44, 14, .4), mat({ color: 0xbfb3a2, rough: .95, spec: .15, env: .5, bump: .5, speck: .2 }), 0, 5, -9.2).castShadow = false;
mesh(new THREE.CylinderGeometry(2.55, 2.7, .95, 72), mat({ color: 0x2b2f35, rough: .42, spec: .7, bump: .25, speck: 0 }), 0, -.6, 0);
mesh(lathe([[1.95, -.34], [1.95, -.14], [2.1, -.1], [2.95, -.1], [3.08, -.02], [3.14, .36], [3.22, .4], [3.27, .36], [3.2, -.3], [3.0, -.36], [1.95, -.36]], .006, 5, 96), mat({ color: 0xa99a80, rough: .5, spec: .6, bump: .3, smear: .55, color2: 0x7c6a58, speck: .6 }), 0, 0, 0);
const GLZ = (c, r) => { const m = mat({ color: c, rough: r || .22, spec: 1, bump: .25, speck: .3 }); m.clearcoat = 1; m.clearcoatRoughness = .12; return m; };
mesh(new THREE.BoxGeometry(13, .22, 1.9), mat({ mode: 'WOOD', rough: .55, spec: .5 }), 1.5, 2.3, -8.2);
[[[.05, 0], [.7, .02], [.95, .6], [.85, 1.3], [.5, 1.7], [.42, 2.0], [.5, 2.1]], [[.05, 0], [.5, .02], [1.1, .5], [1.25, .9], [1.3, .95]], [[.05, 0], [.6, .02], [.75, 1.0], [.72, 1.9], [.78, 2.0]], [[.05, 0], [.45, .02], [.9, .4], [.6, 1.0], [.35, 1.5], [.4, 1.6]], [[.05, 0], [.8, .02], [.95, .8], [.9, .95]]]
  .forEach((p, i) => mesh(lathe(p, .012, 3, 48), GLZ([0x6f9a8c, 0x2a1a12, 0xd9d2c2, 0x2f4f86, 0xb89a6a][i], i === 1 ? .16 : .24), -3.2 + i * 2.35, 2.41, -8.2 + (i % 2) * .25));
const bucket = mesh(lathe([[.05, 0], [1.0, 0], [1.22, 1.75], [1.27, 1.78], [1.24, 1.84], [1.13, 1.8], [.94, .12], [.05, .1]], .004, 4, 64), (() => { const m = mat({ color: 0xa7adb3, rough: .38, spec: 1, bump: .2, speck: .5 }); m.metalness = .85; return m; })(), -5.6, -1.07, -1.4);
{ const w = new THREE.Mesh(new THREE.CircleGeometry(1.12, 48), new THREE.MeshPhysicalMaterial({ color: 0x5c4a3c, roughness: .06, metalness: 0, clearcoat: 1 })); w.rotation.x = -Math.PI / 2; w.position.set(-5.6, .38, -1.4); w.receiveShadow = true; scene.add(w); }
mesh(rbox(1.0, .42, .72, .14, .03, 5), mat({ color: 0xd8b04a, rough: .95, spec: .1, bump: 2.2, speck: 0 }), 4.4, -.86, 1.0).rotation.y = .5;
mesh(rbox(1.3, .07, .5, .03, .004, 6), mat({ mode: 'WOOD', rough: .5 }), 4.9, -1.03, -.9).rotation.y = -.7;
const wire = new THREE.Group(); { const steel = new THREE.MeshPhysicalMaterial({ color: 0x8a8d91, roughness: .3, metalness: 1 }); const w = new THREE.Mesh(new THREE.CylinderGeometry(.012, .012, 5.4, 6), steel); w.rotation.z = Math.PI / 2; wire.add(w);
  [-2.75, 2.75].forEach(x => { const t = new THREE.Mesh(new THREE.CylinderGeometry(.09, .09, .5, 12), mat({ mode: 'WOOD', rough: .5 })); t.rotation.x = Math.PI / 2; t.position.x = x; t.castShadow = true; wire.add(t); }); wire.position.set(0, .012, 4.2); wire.visible = false; scene.add(wire); }

/* the wheel head: spun aluminium, with slip thrown across it. Detail is smeared round the axis by the speed, so the
   middle stays sharp and still while the edge streaks. */
const SPIN = { uSpin: { value: 0 }, uBlur: { value: 0 }, uWet: { value: .6 }, uFire: { value: 0 }, uBisque: { value: 0 }, uGlaze: { value: 0 }, uCrack: { value: 0 }, uOpaque: { value: 0 }, uGlazeCol: { value: new THREE.Color(0x7fa696) } };
const headMat = new THREE.MeshPhysicalMaterial({ color: 0x9da2a8, roughness: .26, metalness: 1, envMapIntensity: 1.25 });
headMat.onBeforeCompile = sh => { Object.assign(sh.uniforms, SPIN);
  sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vOP;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvOP=position;');
  sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nuniform mat3 normalMatrix; uniform float uSpin,uBlur; varying vec3 vOP; float gHead;\n' + GLSL_NOISE)
    .replace('#include <color_fragment>', `#include <color_fragment>
{ float rr=length(vOP.xz), th=atan(vOP.z,vOP.x)-uSpin, s=0.; for(int i=0;i<7;i++){ float t=th+(float(i)/6.-.5)*uBlur; s+=vn(vec3(cos(t)*rr*4.2,sin(t)*rr*4.2,1.7))*.7+vn(vec3(cos(t)*rr*11.,sin(t)*rr*11.,4.))*.3; } s/=7.;
  float sp=sin(th*2.+log(rr+.04)*7.)*.5+.5; gHead=smoothstep(.6,.72,s*.74+sp*.26*smoothstep(.15,1.2,rr))*step(.5,vOP.y*30.+.5);
  diffuseColor.rgb=mix(diffuseColor.rgb, vec3(.16,.115,.085)*(.7+.6*s), gHead); }`)
    .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor=mix(clamp(roughnessFactor+(vn(vec3(length(vOP.xz)*70.,2.,0.))-.5)*.2,.12,1.), .5, gHead);')
    .replace('#include <metalnessmap_fragment>', '#include <metalnessmap_fragment>\nmetalnessFactor*=1.-gHead;')
    .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>\n{ float rr=length(vOP.xz); vec3 rad=normalize(normalMatrix*vec3(vOP.x,0.,vOP.z)+1e-5); normal=normalize(normal+rad*cos(rr*74.)*.05*(1.-gHead)); }'); };
const head = new THREE.Mesh(new THREE.CylinderGeometry(1.82, 1.82, .1, 128, 1), headMat); head.position.y = -.05; head.castShadow = head.receiveShadow = true; scene.add(head);

/* the clay. Rebuilt every picture from the model's rings. Wet, with the potter's lines in it. */
const potMat = new THREE.MeshPhysicalMaterial({ shadowSide: THREE.FrontSide, color: 0x7a6452, roughness: .45, metalness: 0, clearcoat: .6, clearcoatRoughness: .25, sheen: .35, sheenRoughness: .5, sheenColor: new THREE.Color(0xcbbba8), specularIntensity: .85, envMapIntensity: 1, side: THREE.DoubleSide });
potMat.onBeforeCompile = sh => { Object.assign(sh.uniforms, SPIN);
  sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nattribute vec3 aInfo; varying vec3 vInfo; varying vec3 vOP;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvOP=position; vInfo=aInfo;');
  sh.fragmentShader = sh.fragmentShader.replace('#include <common>', `#include <common>
uniform mat3 normalMatrix; uniform float uSpin,uBlur,uWet,uFire,uBisque,uGlaze,uCrack,uOpaque; uniform vec3 uGlazeCol; varying vec3 vInfo; varying vec3 vOP; vec3 gPot; float gCrack; vec2 gZen;
` + GLSL_NOISE + `
float potTex(float f){ float rr=length(vOP.xz), th=atan(vOP.z,vOP.x)-uSpin, s=0.; for(int i=0;i<6;i++){ float t=th+(float(i)/5.-.5)*uBlur; s+=vn(vec3(cos(t)*rr*f, vOP.y*f, sin(t)*rr*f)); } return s/6.; }`)
    .replace('#include <color_fragment>', `#include <color_fragment>
{ float t1=potTex(6.), t2=potTex(21.); float slip=smoothstep(.48,.78,vn(vec3(vOP.y*19.,length(vOP.xz)*2.,3.)+t1*1.5)); gPot=vec3(t1,t2,slip);
  diffuseColor.rgb*=.82+.22*t1+.1*t2;
  { float rr0=max(length(vOP.xz),1e-7), lp=log(rr0), th0=atan(vOP.z,vOP.x)-uSpin, near=1.-smoothstep(.2,.55,rr0), sv=0., sp=0.;
    for(int i=0;i<6;i++){ float t=th0+(float(i)/5.-.5)*uBlur; sv+=vn(vec3(lp*2.6+7.,cos(t)*1.9,sin(t)*1.9))*.6+vn(vec3(lp*6.1,cos(t)*4.3,sin(t)*4.3)+3.)*.4; sp+=.5+.5*cos(t*2.+lp*9.); }
    sv/=6.; sp/=6.; gZen=vec2(near, sp); diffuseColor.rgb*=mix(1., (.7+.5*sv)*(.86+.24*sp), near); } diffuseColor.rgb=mix(diffuseColor.rgb, vec3(.62,.54,.46), slip*.34*uWet); diffuseColor.rgb*=mix(.96,.72,uWet);
  /* fired: biscuit, then glaze. A clear glaze pools in the potter's lines and shows them; an opaque one covers them. */
  float thr=atan(vOP.z,vOP.x)-uSpin, raa=1.-smoothstep(.7,2.4,fwidth(vOP.y*135.)), ringv=mix(.5,.5+.5*cos(vOP.y*135.+thr),raa);
  vec3 bis=vec3(.60,.37,.24)*(.78+.32*t1+.14*t2); diffuseColor.rgb=mix(diffuseColor.rgb,bis,uBisque);
  vec3 gz=uGlazeCol*mix(.62+.6*ringv*vInfo.x+.25*(1.-vInfo.x), 1., uOpaque)*(.9+.2*t1); gz=mix(gz,bis*.8,(1.-uOpaque)*.3*(1.-ringv)*vInfo.x);
  diffuseColor.rgb=mix(diffuseColor.rgb,gz,uGlaze);
  gCrack=smoothstep(.022,.0,abs(vn(vec3(cos(thr)*3.1,vOP.y*.9,sin(thr)*3.1)+5.)-.5+(vn(vec3(cos(thr)*9.,vOP.y*7.,sin(thr)*9.))-.5)*.06))*smoothstep(.3,.6,vn(vec3(cos(thr)*.9,vOP.y*.7,sin(thr)*.9)+2.))*uCrack*step(.5,2.-vInfo.y);
  diffuseColor.rgb*=1.-.9*gCrack; }`)
    .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor=clamp(mix(.78,.24,uWet)+(gPot.y-.5)*.34-gPot.z*.1,.1,1.); roughnessFactor=mix(roughnessFactor,.93,uBisque); roughnessFactor=mix(roughnessFactor,mix(.06,.2,gPot.y),uGlaze); roughnessFactor=mix(roughnessFactor,1.,gCrack);')
    .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
{ float rr=length(vOP.xz), th=atan(vOP.z,vOP.x)-uSpin; vec3 up=normalize(normalMatrix*vec3(0.,1.,0.)); float fs=gl_FrontFacing?1.:-1.;
  float soft=(1.-.6*smoothstep(.4,3.,uBlur*rr*3.))*(1.-.8*uGlaze*uOpaque); vec3 nn=normal+up*cos(vOP.y*135.+th)*vInfo.x*.5*soft*fs*(1.-smoothstep(.7,2.4,fwidth(vOP.y*135.)))+up*(gPot.y-.5)*.5;
  if(vInfo.y>1.5){ vec3 rad=normalize(normalMatrix*vec3(vOP.x,0.,vOP.z)+1e-5); nn+=rad*cos(th+log(rr+.02)*13.)*.45*fs; }
  else if(gZen.x>.01){ vec3 rad=normalize(normalMatrix*vec3(vOP.x,0.,vOP.z)+1e-9); nn+=rad*sin(th*2.+log(max(rr,1e-7))*9.)*.3*gZen.x*fs; }
  normal=normalize(nn); }`)
    .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance+=vec3(1.,.30,.05)*uFire*uFire*(.6+.7*gPot.x)*2.4;'); };
const SEG = 96, PMAX = 2 * PotModel.M + 40;
const potGeo = new THREE.BufferGeometry(); { const nv = PMAX * (SEG + 1); potGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(nv * 3), 3)); potGeo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(nv * 3), 3)); potGeo.setAttribute('aInfo', new THREE.BufferAttribute(new Float32Array(nv * 3), 3));
  const ix = new Uint32Array((PMAX - 1) * SEG * 6); let k = 0; for (let p = 0; p < PMAX - 1; p++) for (let s = 0; s < SEG; s++) { const a = p * (SEG + 1) + s, b = a + 1, c = a + SEG + 1, d = c + 1; ix[k++] = a; ix[k++] = c; ix[k++] = b; ix[k++] = b; ix[k++] = c; ix[k++] = d; }
  potGeo.setIndex(new THREE.BufferAttribute(ix, 1)); potGeo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 2, 0), 6); }
const pot = new THREE.Mesh(potGeo, potMat); pot.castShadow = pot.receiveShadow = true; pot.frustumCulled = false; scene.add(pot);
const COS = new Float32Array(SEG + 1), SIN = new Float32Array(SEG + 1); for (let s = 0; s <= SEG; s++) { COS[s] = Math.cos(s / SEG * TAU); SIN[s] = Math.sin(s / SEG * TAU); }
const prof = { r: new Float32Array(PMAX), y: new Float32Array(PMAX), j: new Int16Array(PMAX), k: new Float32Array(PMAX), n: 0 };
function profile(P) { // the outline of the pot, walked up the outside, over the rim and down the inside
  const n = P.n(), DY = P.DY, top = n - 1; let q = 0; const put = (r, y, j, kind) => { prof.r[q] = Math.max(r, 1e-7); prof.y[q] = y; prof.j[q] = j; prof.k[q] = kind; q++; };
  put(P.ro[0] * .93, 0, 0, 0); for (let j = 0; j < top; j++) put(P.ro[j], j * DY + .012, j, 0);
  const ro = P.ro[top], ri = P.ri[top], H = P.H, hollow = ri > 0 && P.depth() > .03;
  if (hollow) { const c = (ro + ri) / 2, rad = Math.max(.012, (ro - ri) / 2); for (let a = 0; a <= 6; a++) { const an = a / 6 * Math.PI; put(c + rad * Math.cos(an), H + rad * Math.sin(an) * .9, top, 0); }
    let jf = top; while (jf > 0 && P.ri[jf - 1] > 0 && (jf - 1) * DY >= P.floor) jf--;
    for (let j = top - 1; j >= jf; j--) put(P.ri[j], j * DY + .012, j, 1);
    const rf = P.ri[jf], yf = Math.max(P.floor, .02); for (let a = 1; a <= 5; a++) { const an = a / 5 * Math.PI / 2; put(rf * Math.cos(an) + .0005, yf - .0 + (1 - Math.sin(an)) * .06 - .06 + .06 * (1 - a / 5) * 0, jf, 2); }
  } else { for (let a = 0; a <= 8; a++) { const an = a / 8 * Math.PI / 2; put(a === 8 ? 0 : ro * Math.cos(an), H + ro * .22 * Math.sin(an), top, 0); } }
  prof.n = q; return q;
}
function buildPot(P, spin) {
  const q = profile(P), pos = potGeo.attributes.position.array, nor = potGeo.attributes.normal.array, inf = potGeo.attributes.aInfo.array; let v = 0;
  for (let p = 0; p < q; p++) {
    const a = Math.max(0, p - 1), b = Math.min(q - 1, p + 1); let tr = prof.r[b] - prof.r[a], ty = prof.y[b] - prof.y[a]; const tl = Math.hypot(tr, ty) || 1; tr /= tl; ty /= tl; const nr = ty, ny = -tr;
    const j = prof.j[p], e = P.e[j], ph = spin + P.ph[j], cx = e * Math.cos(ph), cz = e * Math.sin(ph), r = prof.r[p], y = prof.y[p], lump = Math.min(.5, e * 1.3), ring = Math.min(1, P.ring[j]), kind = prof.k[p], st = P.stress[j];
    for (let s = 0; s <= SEG; s++, v += 3) { const th = s / SEG * TAU - spin, l = 1 + lump * (Math.sin(th * 2 + y * 3.1) * .5 + Math.sin(th * 3 - y * 5.3) * .3 + Math.sin(th * 5 + y * 9) * .2);
      pos[v] = cx + r * l * COS[s]; pos[v + 1] = y; pos[v + 2] = cz + r * l * SIN[s]; nor[v] = nr * COS[s]; nor[v + 1] = ny; nor[v + 2] = nr * SIN[s]; inf[v] = ring; inf[v + 1] = kind; inf[v + 2] = st; }
  }
  potGeo.attributes.position.needsUpdate = potGeo.attributes.normal.needsUpdate = potGeo.attributes.aInfo.needsUpdate = true; potGeo.setDrawRange(0, (q - 1) * SEG * 6);
}
/* the potter's tools: a wooden rib held against the outside, a throwing stick for the inside. The hands are out of frame. */
const fingers = new THREE.Group(), rib = new THREE.Group(), stick = new THREE.Group(); { const wood = mat({ mode: 'WOOD', rough: .42, spec: .7, env: 1 }), wet = mat({ color: 0x6c5848, rough: .3, spec: .9, bump: .6, speck: .3 }); wet.clearcoat = .7;
  const rg = new THREE.SphereGeometry(1, 40, 28); rg.scale(.085, .62, .36); { const p = rg.attributes.position; for (let k = 0; k < p.count; k++) { const z = p.getZ(k), y = p.getY(k); p.setZ(k, z + .1 * (1 - (y / .62) * (y / .62)) - .1); } } const r1 = new THREE.Mesh(clayify(rg, .004, 6), wood); r1.castShadow = true; rib.add(r1);
  const sg = new THREE.CapsuleGeometry(.085, 3.2, 10, 20); const s1 = new THREE.Mesh(clayify(sg, .004, 5), wood); s1.position.y = 1.6 + .2; s1.castShadow = true; stick.add(s1); const knob = new THREE.Mesh(clayify(new THREE.SphereGeometry(.2, 28, 20), .006, 6), wet); knob.scale.set(1, .85, 1); knob.position.y = .16; knob.castShadow = true; stick.add(knob);
  const rib2 = rib.clone(); rib2.name = 'rib2'; fingers.add(rib, rib2, stick); fingers.userData.rib2 = rib2; fingers.visible = false; scene.add(fingers); }

/* ───────────────────────── state ───────────────────────── */
const kiln = new THREE.PointLight(0xff6a1e, 0, 14, 1.6); kiln.position.set(1.2, 2.2, 2.6); scene.add(kiln);
let P = PotModel.create(1, 'bowl'), spin = 0, speed = 0, speedSet = 2.4, mode = 'design', demoT = 0, demoKey = 'spin', lens = 0, lensTo = 0, cutT = -1, frameNo = 0, playing = true, sinceTouch = 99, endHold = 0, clayNo = 0;
const newPost = () => ({ phase: 'wet', t: 0, glaze: '', heat: 0, bisque: 0, glazed: 0, crack: 0 }); let post = newPost(), potSt = { lam: 0 }, lastPicture = null;
const GLAZES = { celadon: ['Celadon', 0x7fa696, 0], tenmoku: ['Tenmoku', 0x2a1a12, 0], cobalt: ['Cobalt', 0x2f4f86, 0], white: ['Opaque white', 0xd9d2c2, 1], bare: ['Leave it bare', 0, 0] };
const ORDER = ['design', 'absent', 'good'];
const hand = { on: false, type: 'out', y: .5, R: 1, vy: 0, vR: 0, side: 1 };
const view = { yaw: 0, pitch: 0, zoom: 1 }; let focusDist = 9;
const watching = () => mode !== 'hands';
function reset() { clayNo++; P = watching() ? PotModel.create(1, 'bowl') : PotModel.create(1 + clayNo * 7, ['jar', 'bowl', 'bottle'][clayNo % 3]); spin = 0; demoT = 0; cutT = -1; hand.on = false; wire.visible = false; pot.position.set(0, 0, 0); pot.scale.setScalar(1); endHold = 0; post = newPost(); potSt = { lam: 0 }; buttons(); }
function fire() { if (post.phase === 'wet' && P.cut && !P.collapsed) { post.phase = 'firing'; post.t = 0; buttons(); } }
function glaze(k) { if (post.phase === 'bisque') { post.glaze = k; if (k === 'bare') { post.phase = 'done'; post.t = 0; } else { SPIN.uGlazeCol.value.set(GLAZES[k][1]); SPIN.uOpaque.value = GLAZES[k][2]; post.phase = 'glazing'; post.t = 0; } buttons(); } }

/* ───────────────────────── what to say ───────────────────────── */
const SAY = {
  spin: ['A lump of clay on a spinning wheel. It is off-centre, and the faster it turns the further it throws itself out.', 'Before anyone holds it, a new life has only its own momentum.', 0],
  centre: ['Hold still. You are not pushing the clay to the centre. The tool stays where it is; once a turn the high side meets it, and gives way.', 'Holding. A reliable presence that puts nothing in. The other finds their own centre against you.', 0],
  ease: ['Ease off slowly. Let go all at once and it lurches off-centre again.', 'Good-enough care withdraws a little at a time.', 0],
  still: ['Now look at the middle. Everything turns round a point that does not move.', 'The still point. It is certain, and there is nothing in it.', 0, '“At the still point of the turning world … there the dance is.” T. S. Eliot, Burnt Norton'],
  open: ['The middle is pressed down, and now there is an inside.', 'A self needs room inside. The clay and the space it holds make the vessel together: figure and ground.', 1, '“Clay is fashioned into vessels; but it is on their empty hollowness that their use depends.” Tao Te Ching 11, tr. Legge'],
  open2: ['The floor widens. Go too deep and there is no ground left to stand on.', 'Room is made inside, and something is kept underneath.', 1],
  inside: ['An inside, an outside, and a wall between them that was not there before.', 'This is the beginning of an edge.', 1],
  feel: ['This potter has no drawing. A light touch, and a wait, to feel which way the clay gives.', 'Good teaching starts by finding out who is there.', 2],
  follow: ['It rises a little, easily, and then no further. The potter stops where the clay stops.', 'Constraint from outside is what lets anything rise at all. The skill is in stopping.', 2],
  follow2: ['From inside, a gentle push outward. The clay opens that way almost by itself.', 'Just enough weight to let the other come through.', 3],
  follow3: ['The potter follows it out. Very little pressure; almost no strain in the wall.', 'With, not to.', 3, '“The most sublime act is to set another before you.” William Blake'],
  wobble: ['A wobble. The rim has started to wander.', 'This is when the other needs more of you, not less.', 2],
  lend: ['Both hands, perfectly still. She lends her weight for as long as it is needed.', 'Support: add your weight when it is needed.', 2],
  lend_ease: ['The wobble has settled, and she gives the weight back.', 'And take it away when it is not.', 2],
  learn: ['She presses toward the pot she had pictured, and the clay resists. So she changes the picture, not the clay.', 'Good teaching runs in both directions.', 3],
  rings: ['Those lines are the potter’s touch. Every pass is still there in the wall.', 'We carry our history at our surface.', 3],
  belly: ['One last pass, and it is the bowl this clay was reaching for. The potter did not know that at the start.', 'Made and found, both.', 3],
  ease2: ['And ease away. Never leave suddenly.', 'Good-enough care withdraws a little at a time.', 3],
  d_plan: ['This potter has a drawing: a tall, narrow bottle. The clay has not been asked.', 'A curriculum decided before the learner arrived.', 2],
  d_pull: ['The first pull goes well enough. Up to here the clay was willing.', 'Some of what we impose happens to suit.', 2],
  d_pull2: ['Now it is being drawn up past where it gives. It takes more force, and the wall remembers.', 'The other complies. Compliance is not agreement.', 2],
  d_pull3: ['Taller still. On the right, the strain is climbing. From the potter’s seat nothing looks wrong.', 'The heavier one rarely feels their own weight.', 2],
  d_shape: ['Held in hard to the shape on the drawing.', 'Control: the same care as holding, unaware of its weight.', 3],
  d_shape2: ['It matches the drawing. A measure of the outline would call this a success.', 'When the measure becomes the target, the measure stops telling you anything.', 3],
  d_done: ['A tall bottle, as designed.', 'It is the potter’s pot.', 3],
  a_start: ['This potter starts the wheel.', 'A beginning is provided.', 0],
  a_gone: ['And leaves. Nothing holds the clay, so nothing centres it.', 'No constraint from outside is not freedom. Nothing can rise without something to rise against.', 0],
  a_gone2: ['The wheel keeps speeding up. The clay throws itself further and further out.', 'Left alone with the pace of the world.', 0],
  a_end: ['No pot. Not because the clay was pressed too hard, but because it was never met.', 'Too little weight is also a way of failing someone.', -1],
  slow: ['The wheel slows. The hands are already gone.', 'The holding ends before the turning does.', 4],
  cut: ['A wire under the foot, and it is free of the wheel.', 'Separation. It leaves carrying its own shape, and the potter’s touch.', 5],
  free: ['It stands on its own, a little off the centre of the wheel, and that no longer matters.', 'Still soft. Nothing is settled until it is fired.', 5],
  fire: ['Into the kiln. Everything it has been through is about to become permanent.', 'A moment settles. After this it is the past, and the past is not remade.', 6],
  fire_crack: ['It cracks. Nothing was wrong on the wheel. The strain of being forced was in the wall all along, and the fire found it.', 'What is imposed can hold for years and show up later.', 6],
  bisque: ['Fired. Smaller, harder, and itself. Now choose how the world will see it.', 'The glaze is the face. The pot underneath is the history.', 7],
  bisque_crack: ['Fired, and cracked along the lines where it was forced.', 'It is still a pot. It carries what happened to it.', 7],
  glazing: ['The glaze melts and sets.', 'A clear glaze pools in the potter’s lines and lets them show. An opaque one covers them. Under either, the pot is what it was thrown as.', 7],
  done_good: ['A bowl. Nobody could have said so beforehand, the potter included. Clay did all of this by being compliant. A child is not compliant, and should not be.', 'Children push back, imagine, and reshape the potter too. Keep them that way. The potter’s whole task was to let this one come through.', 7, '“He who binds to himself a joy / Does the winged life destroy” William Blake'],
  done_design: ['The potter’s bottle, glazed white so the cracks and the lines are covered. Clay let this happen. It could not say no.', 'A child can say no, and that is not a fault to be corrected. It is the thing to protect.', 7],
  done: ['Fired and finished. Clay did all of this by being compliant. A child is not compliant, and should not be.', 'Children push back, imagine, and reshape the potter too. Keep them that way.', 7],
  f_forced: ['It gave way where it was being forced. The clay went along with it for as long as it could.', 'Compliance has a limit, and it is reached without warning. Nothing is wasted: the clay goes back to be thrown again.', -1],
  f_hard: ['That was more than this wall could take. A thick lump would have shrugged it off. A thin wet wall takes the whole of it.', 'A single word is a spell, when the other is this open. Nothing is wasted: the clay goes back to be thrown again.', -1],
  f_thin: ['The wall grew too thin to carry what was above it, and folded.', 'Growth faster than strength. Nothing is wasted: the clay goes back to be thrown again.', -1],
  f_fast: ['Too fast. The wheel opened the wall wider than it could hold, and it flew out flat.', 'When the world turns faster than a form can keep up with, it loses its shape. The answer is a slower wheel, not harder hands.', -1],
  f_wobble: ['It was never centred, and speed made the wobble worse until it tore itself off.', 'Without holding first, everything that comes after is harder.', -1],
  f_wet: ['Too much water. The clay had nothing left to stand on.', 'Too much help dissolves what it was meant to support.', -1],
  f_tired: ['Overworked. Every change you made and unmade stayed in the clay, and at last it gave way.', 'Too much attention is also a weight.', -1],
  hole: ['Through the bottom. There is no floor left.', 'Room inside needs ground underneath.', 1],
  jolt: ['You let go all at once, and it lurched. Ease off slowly.', 'Sudden absence is its own kind of push.', -2],
  chase: ['You are chasing the wobble. Hold still, and let the clay come to you.', 'You cannot push someone to their centre.', 0],
  spell: ['Careful. The wall is thin here, so your touch counts for almost everything.', 'Feel your own weight.', -2],
  against: ['It resists here. You can force it, and it will go, and it will remember.', 'This is your shape, not theirs.', -2],
  along: ['It gives easily here. This is the way it was already going.', 'You are following now, not leading.', -2],
  stopped: ['Nothing happens. A still wheel gives you nothing to work with.', 'Time has to be moving for anything to change.', -2],
  veryfast: ['The wheel is very fast now. Thin walls are beginning to open.', 'Speed is not strength.', -2],
  g_centre: ['Rest against the side of the clay and stay there.', 'Start by holding.', 0],
  g_open: ['Centred, or near enough. Now press down through the middle to open it.', 'Good enough, not perfect.', 1],
  g_pull: ['There is an inside. Press on the outside of the wall and draw slowly upward. Feel where it stops being willing.', 'Meet the push from inside.', 2],
  g_shape: ['Push out from inside, or hold in from outside, and watch whether the clay gives or resists. Slow the wheel when you are done.', 'Find out which pot this is.', 3],
  g_letgo: ['The wheel has stopped. Cut it free when you are ready.', 'Letting go is part of the making.', 4],
  g_fire: ['Free of the wheel. Fire it when you are ready. There is no changing it after that.', 'Still possible, until the moment settles.', 5]
};
const STAGES = [['Centre', 'Holding'], ['Open', 'Making room inside'], ['Raise', 'Push meets push back'], ['Shape', 'Becoming'], ['Let go', 'Graduated release'], ['Cut free', 'Separation'], ['Fire', 'The moment settles'], ['Glaze', 'How it is seen']];
function narrate() {
  if (P.collapsed) return 'f_' + P.why;
  if (post.phase === 'firing') return post.crack > .05 ? 'fire_crack' : 'fire';
  if (post.phase === 'bisque') return post.crack > .05 ? 'bisque_crack' : 'bisque';
  if (post.phase === 'glazing') return 'glazing';
  if (post.phase === 'done') return mode === 'good' ? 'done_good' : mode === 'design' ? 'done_design' : 'done';
  if (watching()) return demoKey;
  if (P.cut) return cutT > 2.4 ? 'g_fire' : 'cut';
  if (P.hole) return 'hole';
  if (P.jolt > .2) return 'jolt';
  const wob = P.wobble(), depth = P.depth(), hollow = depth > .05;
  if (hand.on && speed < .06) return 'stopped';
  if (hand.on && hand.type !== 'top' && hollow && P.K > .78 && P.press > .2) return 'spell';
  if (hand.on && wob > .03 && Math.abs(hand.vy) + Math.abs(hand.vR) > .5) return 'chase';
  if (hand.on && hollow && P.press > .08 && P.withNow < -.45) return 'against';
  if (hand.on && hollow && P.press > .08 && P.withNow > .55) return 'along';
  if (speed > 3.5 && hollow) return 'veryfast';
  if (hand.on) return !hollow ? (hand.type === 'top' ? 'open' : 'centre') : 'g_shape';
  if (wob > .035 && !hollow) return speed > .3 ? (sinceTouch < 3 ? 'g_centre' : 'spin') : 'g_centre';
  if (!hollow) return sinceTouch < 4 ? 'still' : 'g_open';
  if (speed < .08 && P.H > 1.2) return 'g_letgo';
  if (P.depth() < P.H - .3 || sinceTouch > 6 && P.S < .9) return 'g_pull';
  return sinceTouch < 3 && P.ring[Math.round(P.n() / 2)] > .2 ? 'rings' : 'g_shape';
}
function stageNow(key) { const s = SAY[key][2]; if (s >= 0) return s; if (post.phase !== 'wet') return post.phase === 'firing' ? 6 : 7; if (P.cut) return 5; const hollow = P.depth() > .05; return !hollow ? (P.wobble() > .035 ? 0 : 1) : P.depth() < P.H - .3 ? 2 : speed < .08 ? 4 : 3; }

/* ───────────────────────── the instruments: the same meeting, drawn as inference ───────────────────────── */
const hudC = $('hud'), hg = hudC.getContext('2d');
function hud() {
  if (film.on) return hudFilm();
  const dpr = Math.min(window.devicePixelRatio || 1, 2), W = hudC.clientWidth, H = hudC.clientHeight; if (!W) return; if (hudC.width !== Math.round(W * dpr)) { hudC.width = Math.round(W * dpr); hudC.height = Math.round(H * dpr); }
  const g = hg; g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H); const ink = '#f3ecdf', soft = 'rgba(243,236,223,.6)', gold = '#f0b45a', red = '#e5604c', teal = '#8fd0c2';
  g.font = '500 11px "DM Mono", monospace'; g.textBaseline = 'alphabetic';
  const n = P.n(), cx = W * .5, base = 224, sc = Math.min(56, 188 / Math.max(P.H + .3, 2.2)), X = r => cx + r * sc, Y = y => base - y * sc;
  g.fillStyle = soft; g.textAlign = 'left'; g.fillText('THE CLAY, CUT THROUGH', 14, 18);
  g.strokeStyle = 'rgba(243,236,223,.3)'; g.lineWidth = 1; g.beginPath(); g.moveTo(X(-1.9), base + .5); g.lineTo(X(1.9), base + .5); g.stroke();
  g.setLineDash([2, 4]); g.beginPath(); g.moveTo(cx + .5, base); g.lineTo(cx + .5, 28); g.stroke(); g.setLineDash([]);
  const hollow = P.depth() > .03;
  for (const sd of [-1, 1]) for (let j = 0; j < n - 1; j++) { const y0 = j * P.DY, y1 = Math.min(P.H, y0 + P.DY), st = Math.max(P.stress[j], P.strain[j] * .8), inner = P.ri[j] > 0 && y0 >= P.floor ? P.ri[j] : 0; g.fillStyle = st > .75 ? red : st > .4 ? gold : '#b39b84'; const xa = X(sd * inner), xb = X(sd * P.ro[j]); g.fillRect(Math.min(xa, xb), Y(y1), Math.abs(xb - xa) + .6, (y1 - y0) * sc + .7); }
  const outline = (T, col) => { g.strokeStyle = col; g.lineWidth = 1.6; g.setLineDash([4, 4]); for (const sd of [-1, 1]) { g.beginPath(); for (let k = 0; k <= 30; k++) { const u = k / 30, x = X(sd * T.r(u)), y = Y(u * T.H); k ? g.lineTo(x, y) : g.moveTo(x, y); } g.stroke(); } g.setLineDash([]); };
  const reveal = P.cut || P.collapsed; let ly = 50;
  if (watching() && lastPicture && hollow && mode !== 'absent') { const dz = mode === 'design'; outline(lastPicture, dz ? red : gold); g.fillStyle = dz ? red : gold; g.textAlign = 'right'; g.fillText(dz ? '- - the potter’s drawing' : '- - the potter’s picture of it', W - 14, ly); ly += 15; }
  if (reveal && hollow) { outline(P.want, teal); g.fillStyle = teal; g.textAlign = 'right'; g.fillText('- - what the clay gave most easily', W - 14, ly); ly += 15; }
  const h = watching() ? demoHand : (hand.on ? hand : null);
  if (h) { const sd = h.side || 1, hx = X(sd * h.R), hy = Y(h.y); g.strokeStyle = ink; g.lineWidth = 2; g.beginPath(); if (h.type === 'top') { g.moveTo(cx, hy - 34); g.lineTo(cx, hy); } else { const from = h.type === 'out' ? sd * 34 : -sd * 22; g.moveTo(hx + from, hy); g.lineTo(hx, hy); } g.stroke(); g.fillStyle = ink; g.beginPath(); g.arc(h.type === 'top' ? cx : hx, hy, 4, 0, TAU); g.fill(); }
  g.fillStyle = soft; g.textAlign = 'right'; g.fillText((P.H * 10 * pot.scale.y).toFixed(1) + ' cm tall' + (hollow ? ' · wall ' + Math.max(0, P.thin() * 100).toFixed(0) + ' mm' : ''), W - 14, 34);
  const ty = 286, tr = 34, tx = 58; g.fillStyle = soft; g.textAlign = 'left'; g.fillText('FROM ABOVE', 14, 246);
  const wob = P.wobble(), ex = Math.cos(spin) * wob * 110, ez = Math.sin(spin) * wob * 110;
  g.strokeStyle = 'rgba(243,236,223,.22)'; g.lineWidth = 1; g.beginPath(); g.arc(tx, ty, tr, 0, TAU); g.stroke();
  g.strokeStyle = gold; g.lineWidth = 2.2; g.beginPath(); g.ellipse(tx + ex, ty + ez, tr * (1 + wob * .8), tr * (1 - wob * .8), spin, 0, TAU); g.stroke();
  g.strokeStyle = ink; g.lineWidth = 2; g.beginPath(); g.moveTo(tx + tr + 20, ty); g.lineTo(tx + tr - (h ? 4 : -8), ty); g.stroke(); g.fillStyle = ink; g.beginPath(); g.arc(tx, ty, 2.6, 0, TAU); g.fill();
  g.fillStyle = soft; g.fillText('the circle: the clay', tx + tr + 32, ty - 18); g.fillText('the line: the hand', tx + tr + 32, ty - 2); g.fillText('the point: still', tx + tr + 32, ty + 14);
  g.fillStyle = wob > .03 ? gold : teal; g.fillText(wob > .03 ? 'off-centre by ' + (wob * 100).toFixed(0) + ' mm' : 'centred, near enough', tx + tr + 32, ty + 32);
  let y = 346; const bar = (label, v, txt, col) => { g.fillStyle = soft; g.textAlign = 'left'; g.fillText(label, 14, y); g.textAlign = 'right'; g.fillStyle = ink; g.fillText(txt, W - 14, y); g.fillStyle = 'rgba(243,236,223,.12)'; g.fillRect(14, y + 6, W - 28, 4); g.fillStyle = col || gold; g.fillRect(14, y + 6, (W - 28) * clamp(v, 0, 1), 4); y += 27; };
  const touching = P.press > .01, sm = P.strained();
  bar('The hand insists', P.press, touching ? P.press.toFixed(2) : 'off');
  bar('The clay holds its shape', clamp(P.firm / 3, 0, 1), touching ? P.firm.toFixed(2) : '–', '#b39b84');
  bar('So this touch moves it', P.K, touching ? Math.round(P.K * 100) + '% of the way' : '–', P.K > .78 ? red : gold);
  { g.fillStyle = soft; g.textAlign = 'left'; g.fillText('The clay', 14, y); const w = P.withNow, on = touching && hollow; g.textAlign = 'right'; g.fillStyle = !on ? ink : w > .3 ? teal : w < -.3 ? red : ink; g.fillText(!on ? '–' : w > .3 ? 'gives' : w < -.3 ? 'resists' : 'neither', W - 14, y); const mx = W / 2; g.fillStyle = 'rgba(243,236,223,.12)'; g.fillRect(14, y + 6, W - 28, 4); if (on) { g.fillStyle = w > 0 ? teal : red; g.fillRect(Math.min(mx, mx + w * (W / 2 - 14)), y + 6, Math.abs(w) * (W / 2 - 14), 4); } g.fillStyle = ink; g.fillRect(mx - .5, y + 3, 1, 10); y += 27; }
  bar('Forced against its grain', sm / 1.5, sm.toFixed(2), sm > .6 ? red : '#b39b84');
  bar('Worked and reworked', P.over, P.S ? P.S.toFixed(2) : '0.00', P.over > .75 ? red : '#b39b84');
  bar('Wheel', speed / 4.6, Math.round(speed * 60) + ' turns a minute', '#8fb6d6');
  g.fillStyle = soft; g.textAlign = 'left'; g.fillText('moved = hand ÷ (hand + clay)', 14, H - 12);
}
let demoHand = null, lastKey = '';
function say() {
  const key = narrate(), s = SAY[key] || SAY.spin; if (key !== lastKey) { lastKey = key; $('craft').textContent = s[0]; $('people').textContent = s[1]; $('quote').textContent = s[3] || ''; $('quote').hidden = !s[3]; const st = stageNow(key); document.querySelectorAll('#rail li').forEach((li, i) => { li.dataset.on = i === st ? '1' : i < st ? 'done' : '0'; }); $('card').dataset.tone = key.startsWith('f_') || key === 'hole' || key === 'fire_crack' || key === 'bisque_crack' || key === 'a_end' ? 'bad' : ['jolt', 'spell', 'chase', 'veryfast', 'against'].includes(key) || key.startsWith('d_pull') || key.startsWith('d_shape') ? 'warn' : 'ok'; }
  const w = $('weight'); if (P.press > .02) { const pct = Math.round(P.K * 100), hollow = P.depth() > .05; w.hidden = false; w.textContent = (watching() ? 'The potter’s weight in this meeting: ' : 'Your weight in this meeting: ') + pct + '%' + (hollow && Math.abs(P.withNow) > .3 ? (P.withNow > 0 ? ' · the clay gives' : ' · the clay resists') : ''); w.dataset.tone = P.withNow < -.3 && hollow ? 'bad' : 'ok'; } else w.hidden = true;
}

/* ───────────────────────── the film: ten minutes, narrated ─────────────────────────
   The same model, played through a list of beats. A 'play' beat runs the potter's moves at a time scale (below one is
   slow motion, above one is time-lapse); the clay does exactly what it does in the tested runs. A 'hold' beat lets the
   wheel idle while the narrator speaks; the clay is not stepped, so nothing drifts. */
const film = { zoom: 1, across: 0, on: false, playing: false, t: 0, ci: -1, total: 0, ch: [], pots: {}, muted: false, audio: {}, vspin: 0, ts: 1, idle: 0, cue: '' };
const G = k => PotDemo.when('good', k), Dz = k => PotDemo.when('design', k);
const DIR = {
  c01: { pot: 'main', fresh: true, cam: { lens: 0, z: [1.12, .98], yaw: [.32, .06] }, beats: [{ hold: 1, w: 0 }], quotes: [['never a vessel', 'The child is rich in potential, strong, powerful, competent.', 'after Loris Malaguzzi']], pad: 0.6 },
  c02: { left: 'trace', pot: 'main', cam: { lens: 0, z: [.98, .86], yaw: [.06, -.1] }, beats: [{ play: [0, 2], ts: .5 }, { hold: 5, w: 3, vts: 1 }, { hold: 1, w: 3, vts: .16, fill: true }], pad: 0.6 },
  c03: { left: 'trace', pot: 'main', cam: { lens: 0, z: [.9, .8], yaw: [-.1, .18] }, beats: [{ play: [2, 4], ts: .5 }, { play: [4, G('ease')], ts: .13 }, { play: [G('ease'), G('still')], ts: .3 }, { hold: 1, w: 2.8, vts: .5, fill: true }], quotes: [['called this holding', '…the experience of being alone in the presence of someone.', 'D. W. Winnicott, The Capacity to be Alone (1958)']], pad: 0.6 },
  c04: { left: 'speed', pot: 'main', cam: { lens: 1, z: [1, .62], yaw: [0, 0] }, beats: [{ play: [G('still'), G('open')], ts: .6 }, { hold: 1, w: 4.4, vts: 1, fill: true }], quotes: [['except one', 'At the still point of the turning world … there the dance is.', 'T. S. Eliot, Burnt Norton'], ['you have a place', 'The thirty spokes unite in the one nave; but it is on the empty space that the use of the wheel depends.', 'Tao Te Ching 11, tr. Legge']], pad: 0.8 },
  c04z: { pot: 'main', left: 'speed', cam: { lens: 1, z: [.62, .62], yaw: [0, .5], lensAt: ['notice where we are', 0] }, zoomAt: ['go closer', 'perhaps this is', 'notice where we are'], beats: [{ hold: 1, w: 4.4, vts: 1, fill: true }],
    quotes: [['smaller wheel', 'Every continuous map of a disc into itself leaves at least one point fixed.', 'L. E. J. Brouwer, 1911'], ['perhaps this is', '…And do not call it fixity, / Where past and future are gathered.', 'T. S. Eliot, Burnt Norton'], ['partial view', '…the god trick of seeing everything from nowhere.', 'Donna Haraway, Situated Knowledges (1988)']], pad: 0.8 },
  c05: { left: 'gain', pot: 'main', cam: { lens: 0, z: [.92, .84], yaw: [.2, -.05] }, beats: [{ play: [G('open'), G('inside')], ts: .32 }, { play: [G('inside'), G('feel')], ts: .5 }, { hold: 1, w: 2, vts: .4, fill: true }], quotes: [['figure and ground', 'Clay is fashioned into vessels; but it is on their empty hollowness that their use depends.', 'Tao Te Ching 11, tr. Legge']], pad: 0.6 },
  c06: { left: 'gain', pot: 'main', gauge: true, cam: { lens: 0, z: [.95, .82], yaw: [-.05, .22] }, beats: [{ play: [G('feel'), G('follow')], ts: .5 }, { play: [G('follow'), G('follow') + 3.4], ts: .19 }, { play: [G('follow') + 3.4, G('wobble')], ts: .5 }, { hold: 1, w: 1.8, vts: .4, fill: true }], quotes: [['constraint is not', 'Opposition is true Friendship.', 'William Blake'], ['sacred trust', 'The most sublime act is to set another before you.', 'William Blake']], pad: 0.6 },
  c07: { left: 'trace', pot: 'main', gauge: true, cam: { lens: 0, z: [.84, .78], yaw: [.22, .0] }, beats: [{ hold: 2.2, w: 1.8, vts: .5 }, { play: [G('wobble'), G('lend')], ts: .35 }, { play: [G('lend'), G('lend_ease')], ts: .2 }, { play: [G('lend_ease'), G('learn')], ts: .3 }, { hold: 1, w: 1.7, vts: .4, fill: true }], quotes: [['whole art of support', 'Teach us to care and not to care / Teach us to sit still.', 'T. S. Eliot, Ash-Wednesday']], pad: 0.6 },
  c08: { left: 'learn', pot: 'main', gauge: true, cam: { lens: 0, z: [.9, .84], yaw: [0, -.2] }, beats: [{ hold: 5.5, w: 1.6, vts: .4 }, { play: [G('learn'), G('learn') + 3.6], ts: .24 }, { play: [G('learn') + 3.6, G('follow2')], ts: .5 }, { play: [G('follow2'), G('follow3')], ts: .34 }, { hold: 1, w: 1.5, vts: .4, fill: true }], quotes: [['translation', 'No one educates anyone else, nor do we educate ourselves. We educate one another, mediated by the world.', 'after Paulo Freire']], pad: 0.6 },
  c09: { left: 'goodhart', pot: 'design', fresh: true, gauge: true, cam: { lens: 0, z: [1, .9], yaw: [-.25, .15] }, beats: [{ play: [0, Dz('d_plan')], ts: 5 }, { play: [Dz('d_plan'), Dz('d_done')], ts: 2.2 }, { play: [Dz('d_done'), Dz('free') + 1.2], ts: 1.5 }, { hold: 1, w: 0, fill: true }], fire: 'kiln', quotes: [['outline matches', 'When a measure becomes a target, it ceases to be a good measure.', 'Marilyn Strathern, on Goodhart’s law']], pad: 1.2 },
  c10: { left: 'trace', pot: 'absent', fresh: true, cam: { lens: 0, z: [1, .86], yaw: [.2, -.1] }, fallAt: 'nothing holds', beats: [{ play: [0, 3], ts: 1 }, { play: [3, 18.5], ts: 2.4, slowFall: .14 }, { hold: 1, w: .5, fill: true }], quotes: [['good by nature', 'Rousseau thought Men Good by Nature; he found them Evil & found no friend.', 'William Blake, Jerusalem, plate 52'], ['without contraries', 'Without Contraries is no progression.', 'William Blake, The Marriage of Heaven and Hell']], pad: 1.2 },
  c11: { left: 'gain', pot: 'main', gauge: true, cam: { lens: 0, z: [.9, .8], yaw: [-.2, .2] }, beats: [{ hold: 4, w: 1.4, vts: .4 }, { play: [G('follow3'), G('rings')], ts: .2 }, { play: [G('rings'), G('belly')], ts: .5 }, { play: [G('belly'), G('ease2')], ts: .3 }, { play: [G('ease2'), G('slow')], ts: .5 }, { hold: 1, w: 1, vts: .5, fill: true }], quotes: [['light enough', 'He who binds to himself a joy / Does the winged life destroy', 'William Blake']], pad: 0.6 },
  c12: { left: 'learn', pot: 'main', cam: { lens: 0, z: [.86, .92], yaw: [.2, 0] }, beats: [{ play: [G('slow'), G('cut')], ts: .5 }, { play: [G('cut'), G('free')], ts: .3 }, { play: [G('free'), G('free') + 2.6], ts: 1 }, { hold: 1, w: 0, fill: true }], pad: 0.8 },
  c13: { left: 'learn', pot: 'main', cam: { lens: 0, z: [.92, .8], yaw: [0, .45] }, beats: [{ hold: 1, w: 0, fill: true }], fire: 'fire', glaze: 'glaze', quotes: [['becomes the past', 'Eternity is in love with the productions of time.', 'William Blake']], pad: 1.2 },
  c14: { left: 'learn', pot: 'main', cam: { lens: 0, z: [.8, .9], yaw: [.45, -.1], lensAt: ['keeping that space', 1] }, beats: [{ hold: 1, w: 0, fill: true }], quotes: [['never ask', '…we will never ask the question: “Did you conceive of this or was it presented to you from without?”', 'D. W. Winnicott, Playing and Reality'], ['hundred languages', '…and of the hundred / they steal ninety-nine.', 'Loris Malaguzzi, tr. Lella Gandini']], pad: 2.5 }
};
function filmBuild() {
  let t = 0; film.ch = NARR.map(n => { const d = DIR[n.id]; if (d.fallAt) { const c = n.cues.find(c => c[2].toLowerCase().includes(d.fallAt)); if (c) d.beats[1].ts = (14.5 - 3) / Math.max(4, c[0] - 3); }   // the absent potter's clay is lost at script second 14.5
    const beats = d.beats.map(b => Object.assign({}, b, { len: b.play ? (b.play[1] - b.play[0]) / b.ts : b.hold })); const fixed = beats.reduce((s, b) => s + b.len, 0), D = Math.max(n.dur + d.pad, fixed); const f = beats.find(b => b.fill); if (f) f.len += D - fixed;
    const cueAt = w => { const c = n.cues.find(c => c[2].toLowerCase().includes(w)); return c ? c[0] : null; };
    return Object.assign({}, d, n, { beats, D, fill: f, fireAt: d.fire ? cueAt(d.fire) : null, glazeAt: d.glaze ? cueAt(d.glaze) : null, lensT: d.cam.lensAt ? cueAt(d.cam.lensAt[0]) : null, lead: 0, zt: d.zoomAt ? d.zoomAt.map(cueAt) : null, qs: (d.quotes || []).map(q => [cueAt(q[0]), q[1], q[2]]).filter(q => q[0] != null) }); });
  // stretch to ten minutes: a quiet lead-in before each chapter's narration, and more room after the contemplative ones
  const WT = { c04: 3, c14: 2.2, c13: 1.8, c11: 1.5, c01: 1.2 }, have = film.ch.reduce((s, c) => s + c.D, 0), extra = Math.max(0, 590 - have), wsum = film.ch.reduce((s, c) => s + (WT[c.id] || 1), 0);
  film.ch.forEach(c => { const x = extra * (WT[c.id] || 1) / wsum; c.lead = c.id === 'c01' ? 1 : Math.min(3.5, x * .45); c.D += x; if (c.fill) c.fill.len += x; ['fireAt', 'glazeAt', 'lensT'].forEach(k => { if (c[k] != null) c[k] += c.lead; }); c.cues = c.cues.map(q => [q[0] + c.lead, q[1] + c.lead, q[2]]); c.qs.forEach(q => { q[0] += c.lead; }); if (c.zt) c.zt = c.zt.map(v => v + c.lead); c.t0 = t; t += c.D; }); film.total = t;
}
function newPot(kind) { return { kind, P: PotModel.create(1, 'bowl'), st: { lam: 0 }, post: newPost(), cutT: -1, s: 0, wd: 0, tr: [], trS: -1 }; }
function matchTo(P, T) { const n = P.n(); let d = 0, c = 0; for (let j = 4; j < n; j++) if (P.ri[j] > 0) { d += Math.abs(P.ro[j] - T.r(j * P.DY / T.H)); c++; } return c ? clamp(1 - (d / c) / .45 - Math.abs(P.H - T.H) / 2.2, 0, 1) : 0; }
function potStep(o, h) { // one small step of a potter's script on one pot
  const kind = o.kind === 'main' ? 'good' : o.kind, a = PotDemo.at(kind, o.s, o.P, o.st, h); if (a.water && !o.wd) { o.P.water(); o.wd = 1; } if (!a.water) o.wd = 0; if (a.cut && !o.P.cut && !o.P.collapsed) { o.P.cutFree(); o.cutT = 0; }
  o.P.step(h, a.w, a.hand); o.s += h; if (o.cutT >= 0) o.cutT += h;
  if (o.s - o.trS >= .2) { o.trS = o.s; const P = o.P, hollow = P.depth() > .05; o.tr.push({ rev: P.rev, wob: P.wobble(), strain: P.strained(), far: hollow ? 1 - P.fit() : 1, pic: 1 - (o.st.lam || 0), match: hollow && kind === 'design' ? matchTo(P, PotDemo.DESIGN) : 0, hollow }); }
  return a; }
function filmUse(o) { film.cur = o; P = o.P; post = o.post; cutT = o.cutT; potSt = o.st; mode = o.kind === 'main' ? 'good' : o.kind; }
function filmSeek(ci, tau) { // rebuild the state at the start of a chapter by replaying the main pot to where it should be
  ci = clamp(ci, 0, film.ch.length - 1); const main = newPot('main'); let s = 0, fired = false, glazed = false;
  for (let k = 0; k < ci; k++) { const c = film.ch[k]; if (c.pot === 'main') { for (const b of c.beats) if (b.play) s = Math.max(s, b.play[1]); if (c.fireAt != null) fired = true; if (c.glazeAt != null) glazed = true; } }
  while (main.s < s - 1e-6) potStep(main, Math.min(1 / 60, s - main.s));
  if (fired) { Object.assign(main.post, { phase: glazed ? 'done' : 'bisque', bisque: 1, glazed: glazed ? 1 : 0, glaze: glazed ? 'celadon' : '', heat: 0 }); if (glazed) { SPIN.uGlazeCol.value.set(GLAZES.celadon[1]); SPIN.uOpaque.value = 0; } }
  film.pots = { main }; film.ci = -1; film.t = film.ch[ci].t0 + (tau || 0); film.vspin = 0; film.entered = -1; filmEnter(ci); pot.position.x = main.cutT > 2.7 ? .34 : 0; filmAudio(true);
}
function filmEnter(ci) { const c = film.ch[ci]; film.ci = ci; film.entered = ci; if (c.fresh || !film.pots[c.pot]) film.pots[c.pot] = newPot(c.pot); const o = film.pots[c.pot]; filmUse(o); film.fired = false; film.glazedEv = false; if (c.pot !== 'main') { pot.position.x = 0; wire.visible = false; }
  $('chap').textContent = (ci + 1) + ' · ' + c.title; document.body.dataset.gauge = c.gauge ? '1' : '0'; document.querySelectorAll('#ticks i').forEach((e, k) => e.dataset.on = k === ci ? '1' : k < ci ? 'done' : '0'); }
function filmAdvance(dt) {
  if (!film.playing) dt = 0; film.t = Math.min(film.total, film.t + dt); let ci = film.ci; while (ci < film.ch.length - 1 && film.t >= film.ch[ci].t0 + film.ch[ci].D) ci++; if (ci !== film.entered) { filmEnter(ci); filmAudio(true); }
  const c = film.ch[ci], o = film.pots[c.pot], tau = film.t - c.t0; let acc = 0, beat = c.beats[c.beats.length - 1], bt = 0; for (const b of c.beats) { if (tau < acc + b.len) { beat = b; bt = tau - acc; break; } acc += b.len; }
  let h = null, a = null, ts = 1, w = 0;
  if (beat.play && dt > 0) { ts = beat.slowFall && o.P.collapsed && (o.P.fall || 0) < 1.25 ? beat.slowFall : beat.ts; const target = Math.min(beat.play[1], beat.play[0] + (beat.slowFall ? 1e9 : bt * beat.ts)); let left = dt * ts, guard = 0;
    while (left > 1e-6 && guard++ < 400 && (beat.slowFall ? o.s < beat.play[1] : o.s < target)) { const hh = Math.min(1 / 60, left, beat.slowFall ? 1 : target - o.s); a = potStep(o, Math.max(hh, 1e-5)); left -= hh; }
    if (!a) a = PotDemo.at(mode, o.s, o.P, o.st, 0); h = a.hand; w = a.w; if (o.P.collapsed) w = Math.min(w, 1.2); }
  else { a = PotDemo.at(mode, Math.max(0, o.s - 1e-4), o.P, o.st, 0); w = beat.w != null ? beat.w : a.w; ts = beat.vts != null ? beat.vts : 1; if (beat.play) { h = a.hand; w = a.w; ts = beat.ts; } }
  if (h) h.side = 1; demoKey = a.key; lastPicture = a.picture; demoHand = h; cutT = o.cutT; film.ts = ts;
  const vis = w * Math.min(ts, 1.4); speed += (vis - speed) * Math.min(1, (dt || .016) * 3); spin += speed * dt * TAU; sinceTouch = h ? 0 : sinceTouch + dt;
  if (c.fireAt != null && tau >= c.fireAt && !film.fired && post.phase === 'wet' && P.cut) { film.fired = true; fire(); }
  if (c.glazeAt != null && tau >= c.glazeAt && !film.glazedEv && post.phase === 'bisque') { film.glazedEv = true; glaze('celadon'); }
  if (cutT >= 0 && c.pot === 'main') { wire.visible = cutT < 1.6; wire.position.z = lerp(4.2, -3.2, clamp(cutT / 1.3, 0, 1)); pot.position.x = lerp(0, .34, clamp((cutT - 1.5) / 1.2, 0, 1) ** .7); } else if (c.pot !== 'main') { wire.visible = false; pot.position.x = o.cutT >= 0 ? lerp(0, .34, clamp((o.cutT - 1.5) / 1.2, 0, 1) ** .7) : 0; }
  afterwards(dt);
  const u = clamp(tau / c.D, 0, 1), e = u * u * (3 - 2 * u); view.zoom = lerp(c.cam.z[0], c.cam.z[1], e) * (ts < .3 && beat.play ? .94 : 1); view.yaw = lerp(c.cam.yaw[0], c.cam.yaw[1], e); view.pitch = 0; lensTo = c.lensT != null && tau >= c.lensT ? c.cam.lensAt[1] : c.cam.lens;
  let cue = ''; for (const q of c.cues) if (tau >= q[0] - .15 && tau <= q[1] + .9) cue = q[2]; if (cue !== film.cue) { film.cue = cue; $('sub').textContent = cue; $('sub').dataset.on = cue ? '1' : '0'; }
  // falling into the centre: the lens halves the picture again and again. The pattern is the same at every size, so there is always further to go
  let zm = 1; if (c.zt) { const [z0, z1, z2] = c.zt, L = Math.log(1500); if (tau > z0 && tau <= z1) { const u = (tau - z0) / (z1 - z0); zm = Math.exp(L * u * u * (3 - 2 * u)); } else if (tau > z1 && tau <= z2) zm = Math.exp(L + Math.log(4) * (tau - z1) / (z2 - z1)); else if (tau > z2) zm = Math.exp(Math.max(0, (L + Math.log(4)) * (1 - (tau - z2) / 3.2))); }
  film.zoom += (zm - film.zoom) * Math.min(1, (dt || .03) * 6); if (!c.zt) film.zoom = 1;
  const sc = $('scale'); if (film.zoom > 1.4) { const w = film.across * 100, v = TAU * speed * (film.across / 2) * 100, fm = x => x >= 10 ? x.toFixed(0) + ' mm' : x >= 1 ? x.toFixed(1) + ' mm' : x >= .01 ? (x * 1000).toFixed(0) + ' thousandths of a mm' : (x * 1000).toFixed(2) + ' thousandths of a mm'; sc.dataset.on = '1'; sc.innerHTML = '<b>' + fm(w) + '</b> across this picture<br>at its edge the clay moves <b>' + fm(v) + '</b> a second<br>at the centre, <b>nothing</b>'; } else sc.dataset.on = '0';
  let pq = null; for (const q of c.qs) if (tau >= q[0] + .4 && tau < q[0] + 12) pq = q; if (pq !== film.pq) { film.pq = pq; const el = $('pull'); el.dataset.on = pq ? '1' : '0'; if (pq) { el.firstChild.textContent = '“' + pq[1] + '”'; el.lastChild.textContent = pq[2]; } }
  const fmt = s => Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0'); $('ftime').textContent = fmt(film.t) + ' / ' + fmt(film.total); $('fprog').style.width = (film.t / film.total * 100) + '%';
  document.body.dataset.slow = ts < .3 && beat.play ? '1' : '0'; if (film.t >= film.total && film.playing) { film.playing = false; $('fplay').textContent = 'Play again'; }
  filmAudio(false); return h;
}
function filmAudio(force) { // each chapter's narration is fetched once and played from a blob, in step with the film clock
  if (!film.on) return; const c = film.ch[film.ci]; if (!c) return; const tau = film.t - c.t0;
  [film.ci, film.ci + 1].forEach(k => { const ch = film.ch[k]; if (ch && !film.audio[ch.id]) { const el = new Audio(); el.preload = 'auto'; film.audio[ch.id] = el; fetch('audio/' + ch.id + '.mp3').then(r => r.ok ? r.blob() : Promise.reject()).then(b => { el.src = URL.createObjectURL(b); }).catch(() => { el.failed = true; }); } });
  for (const id in film.audio) { const el = film.audio[id]; if (id !== c.id && !el.paused) el.pause(); }
  const el = film.audio[c.id]; if (!el || el.failed || !el.src) return; el.muted = film.muted; const at = tau - c.lead;
  const want = film.playing && at >= 0 && at < c.dur - .05; if (want) { if (force || el.paused || Math.abs(el.currentTime - at) > .4) { try { el.currentTime = clamp(at, 0, c.dur); } catch (e) {} } if (el.paused) { const p = el.play(); if (p && p.catch) p.catch(() => {}); } } else if (!el.paused) el.pause();
}
function filmStart(ci) { film.on = true; film.playing = true; document.body.dataset.ui = 'film'; $('fplay').textContent = 'Pause'; filmSeek(ci || 0, 0); build(); }
function filmStop() { film.on = false; film.playing = false; for (const id in film.audio) film.audio[id].pause(); document.body.dataset.ui = 'explore'; document.body.dataset.slow = '0'; view.zoom = 1; view.yaw = 0; lensTo = 0; pot.position.x = 0; auto = false; setMode('good'); build(); }
/* the left-hand graph: the arithmetic behind whatever is on screen */
const lhC = $('lhud'), lg = lhC.getContext('2d');
function hudLeft() {
  const c = film.ch[film.ci], kind = c && c.left; document.body.dataset.left = kind ? '1' : '0'; if (!kind) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2), W = lhC.clientWidth, H = lhC.clientHeight; if (!W) return; if (lhC.width !== Math.round(W * dpr)) { lhC.width = Math.round(W * dpr); lhC.height = Math.round(H * dpr); }
  const g = lg; g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H); const ink = '#f3ecdf', soft = 'rgba(243,236,223,.62)', faint = 'rgba(243,236,223,.18)', gold = '#f0b45a', red = '#e5604c', teal = '#8fd0c2'; g.font = '500 11.5px "DM Mono", monospace'; g.textBaseline = 'alphabetic';
  const x0 = 16, x1 = W - 16, y0 = 44, y1 = H - 46, title = t => { g.fillStyle = soft; g.textAlign = 'left'; g.fillText(t, 14, 20); }, foot = (a, b) => { g.fillStyle = soft; g.textAlign = 'left'; g.fillText(a, x0, H - 14); if (b) { g.textAlign = 'right'; g.fillText(b, x1, H - 14); } };
  const frame = () => { g.strokeStyle = faint; g.lineWidth = 1; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x0, y1); g.lineTo(x1, y1); g.stroke(); };
  const line = (pts, col, wd, dash) => { if (pts.length < 2) return; g.strokeStyle = col; g.lineWidth = wd || 2.2; g.setLineDash(dash || []); g.lineJoin = 'round'; g.beginPath(); pts.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])); g.stroke(); g.setLineDash([]); };
  const dot = (x, y, col) => { g.fillStyle = col; g.beginPath(); g.arc(x, y, 5, 0, TAU); g.fill(); g.strokeStyle = 'rgba(0,0,0,.5)'; g.lineWidth = 1.5; g.stroke(); };
  const tag = (t, x, y, col, al) => { g.fillStyle = col; g.textAlign = al || 'left'; g.fillText(t, x, y); };
  const tr = film.cur ? film.cur.tr : [], r0 = tr.length ? tr[0].rev : 0, r1 = Math.max(r0 + 8, tr.length ? tr[tr.length - 1].rev : 8), X = r => x0 + (r - r0) / (r1 - r0) * (x1 - x0), Y = v => y1 - clamp(v, 0, 1) * (y1 - y0);
  if (kind === 'trace') { title('OFF CENTRE, TURN BY TURN'); frame(); const top = Math.max(.16, ...tr.map(p => p.wob)); line(tr.map(p => [X(p.rev), Y(p.wob / top)]), gold); const l = tr[tr.length - 1]; if (l) { dot(X(l.rev), Y(l.wob / top), gold); tag((l.wob * 100).toFixed(1) + ' mm', Math.min(X(l.rev) + 9, x1 - 54), Y(l.wob / top) - 9, ink); } tag((top * 100).toFixed(0) + ' mm', x0 + 5, y0 + 4, soft); foot('turns of the wheel', Math.round(r1 - r0) + ' so far'); }
  else if (kind === 'speed') { title('HALVE THE DISTANCE, HALVE THE SPEED'); frame(); const om = TAU * Math.max(speed, .2), lx = v => x0 + (Math.log10(v) + 3.6) / 6 * (x1 - x0), ly = v => y1 - (Math.log10(v) + 2.2) / 6.2 * (y1 - y0);   // millimetres from the centre, and millimetres a second, both on halving scales
    line([[lx(180), ly(om * 180)], [lx(.0004), ly(om * .0004)]], gold); g.fillStyle = soft; g.textAlign = 'center'; [[100, '10 cm'], [1, '1 mm'], [.01, '0.01 mm']].forEach(([v, t]) => { g.fillRect(lx(v) - .5, y1 - 4, 1, 8); g.fillText(t, lx(v), y1 + 16); });
    const r = clamp(film.across * 100 / 2, .0004, 180); dot(lx(r), ly(om * r), ink); tag('the edge of this picture', Math.min(lx(r) + 10, x1 - 150), ly(om * r) - 10, ink); tag('← and on, without end', x0 + 6, y1 - 10, soft); tag('fast', x0 + 5, y0 + 4, soft); foot('distance from the centre'); }
  else if (kind === 'gain') { title('HOW FAR ONE TOUCH MOVES THE CLAY'); frame(); if (P.press > .03) film.h = 2.5 * P.press; const h = film.h || .6, cx = v => x0 + (v - .05) / 3 * (x1 - x0), pts = [], pts2 = []; for (let i = 0; i <= 50; i++) { const cl = .05 + i / 50 * 3; pts.push([cx(cl), Y(h / (h + cl))]); pts2.push([cx(cl), Y(3 * h / (3 * h + cl))]); }
    line(pts2, faint, 1.6, [4, 4]); line(pts, gold); tag('a heavier hand', x1 - 4, pts2[42][1] - 7, soft, 'right'); if (P.press > .03) { dot(cx(clamp(P.firm, .05, 3.05)), Y(P.K), P.K > .78 ? red : ink); tag(Math.round(P.K * 100) + '%', Math.min(cx(clamp(P.firm, .05, 3.05)) + 10, x1 - 34), Y(P.K) - 9, ink); }
    tag('all the way', x0 + 5, y0 + 4, soft); foot('thin, wet wall', 'thick, firm clay'); }
  else if (kind === 'goodhart') { title('THE MEASURE, AND WHAT IT MISSES'); frame(); const q = tr.filter(p => p.hollow); const a = q.map(p => [X(p.rev), Y(p.match)]), b = q.map(p => [X(p.rev), Y(p.strain / 1.5)]); line(b, red); line(a, ink); const l = q[q.length - 1]; if (l) { tag('— match to the drawing: ' + Math.round(l.match * 100) + '%', x0 + 8, y0 + 8, ink); tag('— strain in the wall', x0 + 8, y0 + 25, red); } foot('turns of the wheel'); }
  else if (kind === 'learn') { title('TWO LEARNERS'); frame(); const q = tr.filter(p => p.hollow); line(q.map(p => [X(p.rev), Y(p.pic)]), ink, 2.2, [5, 4]); line(q.map(p => [X(p.rev), Y(p.far)]), teal); const l = q[q.length - 1]; if (l) { tag('- - her picture: how far from the clay', x1, y0 + 8, ink, 'right'); tag('— the pot: how far from its own form', x1, y0 + 25, teal, 'right'); } foot('turns of the wheel', 'both come down'); }
}
function hudFilm() {
  hudLeft(); // in the film: the clay cut through, the potter's picture, and one balance
  const dpr = Math.min(window.devicePixelRatio || 1, 2), W = hudC.clientWidth, H = hudC.clientHeight; if (!W) return; if (hudC.width !== Math.round(W * dpr)) { hudC.width = Math.round(W * dpr); hudC.height = Math.round(H * dpr); }
  const g = hg; g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H); const ink = '#f3ecdf', soft = 'rgba(243,236,223,.62)', gold = '#f0b45a', red = '#e5604c', teal = '#8fd0c2'; g.font = '500 11.5px "DM Mono", monospace';
  const n = P.n(), cx = W * .5, base = 196, sc = Math.min(54, 160 / Math.max(P.H + .3, 2.0)), X = r => cx + r * sc, Y = y => base - y * sc, hollow = P.depth() > .03;
  g.strokeStyle = 'rgba(243,236,223,.3)'; g.lineWidth = 1; g.beginPath(); g.moveTo(X(-1.9), base + .5); g.lineTo(X(1.9), base + .5); g.stroke();
  for (const sd of [-1, 1]) for (let j = 0; j < n - 1; j++) { const y0 = j * P.DY, y1 = Math.min(P.H, y0 + P.DY), st = Math.max(P.stress[j], P.strain[j] * .8), inner = P.ri[j] > 0 && y0 >= P.floor ? P.ri[j] : 0; g.fillStyle = st > .75 ? red : st > .4 ? gold : '#b39b84'; const xa = X(sd * inner), xb = X(sd * P.ro[j]); g.fillRect(Math.min(xa, xb), Y(y1), Math.abs(xb - xa) + .6, (y1 - y0) * sc + .7); }
  const outline = (T, col) => { g.strokeStyle = col; g.lineWidth = 1.8; g.setLineDash([4, 4]); for (const sd of [-1, 1]) { g.beginPath(); for (let k = 0; k <= 30; k++) { const u = k / 30, x = X(sd * T.r(u)), y = Y(u * T.H); k ? g.lineTo(x, y) : g.moveTo(x, y); } g.stroke(); } g.setLineDash([]); };
  g.textAlign = 'left'; let ly = 18; if (lastPicture && hollow && mode !== 'absent') { const dz = mode === 'design'; outline(lastPicture, dz ? red : gold); g.fillStyle = dz ? red : gold; g.fillText(dz ? '- - the potter’s drawing' : '- - the potter’s picture', 14, ly); ly += 16; }
  if ((P.cut || mode === 'design') && hollow) { outline(P.want, teal); g.fillStyle = teal; g.fillText('- - what the clay gives most easily', 14, ly); }
  if (demoHand) { const h = demoHand, hx = X(h.R), hy = Y(h.y); g.strokeStyle = ink; g.lineWidth = 2; g.beginPath(); if (h.type === 'top') { g.moveTo(cx, hy - 30); g.lineTo(cx, hy); } else if (h.type === 'hold') { g.moveTo(hx + 30, hy); g.lineTo(hx + 3, hy); g.moveTo(X(-h.R) - 30, hy); g.lineTo(X(-h.R) - 3, hy); } else { g.moveTo(hx + (h.type === 'out' ? 30 : -20), hy); g.lineTo(hx, hy); } g.stroke(); }
  // the balance: the potter's weight against the clay's own firmness (Omega = hand / clay = K / (1 - K))
  const by = 252, x0 = 22, x1 = W - 22, mid = (x0 + x1) / 2, touching = P.press > .02, om = P.omega(), pos = clamp(Math.log2(Math.max(om, .01)) / 3, -1, 1);
  g.fillStyle = soft; g.textAlign = 'left'; g.fillText('HER WEIGHT', 14, by - 22); g.textAlign = 'right'; g.fillStyle = touching ? ink : soft; g.fillText(touching ? (om >= 10 ? om.toFixed(0) : om.toFixed(1)) + ' × the clay’s' : 'hands off', W - 14, by - 22);
  g.strokeStyle = 'rgba(243,236,223,.35)'; g.lineWidth = 2; g.beginPath(); g.moveTo(x0, by); g.lineTo(x1, by); g.stroke(); g.fillStyle = ink; g.fillRect(mid - 1, by - 9, 2, 18);
  if (touching) { const px = mid + pos * (x1 - x0) / 2; g.fillStyle = Math.abs(pos) < .34 ? teal : pos > 0 ? red : gold; g.beginPath(); g.arc(px, by, 9, 0, TAU); g.fill(); }
  g.fillStyle = soft; g.textAlign = 'left'; g.fillText('too light', x0, by + 26); g.textAlign = 'center'; g.fillText('matched', mid, by + 26); g.textAlign = 'right'; g.fillText('too heavy', x1, by + 26);
  let y = by + 58; const bar = (label, v, txt, col) => { g.fillStyle = soft; g.textAlign = 'left'; g.fillText(label, 14, y); g.textAlign = 'right'; g.fillStyle = ink; g.fillText(txt, W - 14, y); g.fillStyle = 'rgba(243,236,223,.12)'; g.fillRect(14, y + 7, W - 28, 5); g.fillStyle = col; g.fillRect(14, y + 7, (W - 28) * clamp(v, 0, 1), 5); y += 32; };
  bar('Her touch moves the clay', P.K, touching ? Math.round(P.K * 100) + '% of the way' : '–', P.K > .78 ? red : gold);
  const w = P.withNow, on = touching && hollow && demoHand && demoHand.type !== 'hold'; bar('The clay', on ? Math.abs(w) : 0, !on ? '–' : w > .3 ? 'gives' : w < -.3 ? 'resists' : 'neither', w > 0 ? teal : red);
  const sm = P.strained(); bar('Strain left in the wall', sm / 1.5, sm.toFixed(2), sm > .6 ? red : '#b39b84');
}

/* ───────────────────────── a picture ───────────────────────── */
const V3 = new THREE.Vector3(), RIGHT = new THREE.Vector3(), FWD = new THREE.Vector3(), UP = new THREE.Vector3(0, 1, 0);
function place() {
  lens += (lensTo - lens) * .08; const e = lens * lens * (3 - 2 * lens), tall = clamp((P.H - 1.3) / 1.9, 0, 1);
  const tgtY = lerp(lerp(.3, 1.25, tall), .5, e), dist = lerp(lerp(8.8, 12.4, tall), 11.5, e) * view.zoom, pitch = lerp(.36 + view.pitch, 1.5, e), yaw = view.yaw * (1 - e);
  const zf = film.on ? film.zoom : 1, zk = clamp(Math.log(zf) / Math.log(8), 0, 1), nt = P.n() - 1, topY = P.depth() > .03 ? Math.max(P.floor, .02) : P.H + P.ro[nt] * .22, ty = lerp(tgtY, topY, zk), pz = lerp(pitch, Math.PI / 2 - 1e-4, zk);
  camera.position.set(Math.sin(yaw) * Math.cos(pz) * dist, ty + Math.sin(pz) * dist, Math.cos(yaw) * Math.cos(pz) * dist); camera.lookAt(0, ty, 0); focusDist = zk > 0 ? lerp(camera.position.distanceTo(V3.set(0, lerp(P.H * .55, .1, e), 0)), dist, zk) : camera.position.distanceTo(V3.set(0, lerp(P.H * .55, .1, e), 0));
  const asp = camera.aspect, f0 = asp < 1 ? 44 : asp < 1.4 ? 33 : 27; if (Math.abs(camera.fov - f0 / zf) > 1e-9) { camera.fov = f0 / zf; camera.updateProjectionMatrix(); } aoMat.uniforms.uAOs.value = 1 / zf;
  film.across = 2 * dist * Math.tan(camera.fov * Math.PI / 360) * asp;
  FWD.set(-Math.sin(yaw), 0, -Math.cos(yaw)); RIGHT.set(Math.cos(yaw), 0, -Math.sin(yaw));
}
function placeFingers(h) {
  if (!h || !h.on) { fingers.visible = false; return; } fingers.visible = true; const n = P.n(), j = clamp(Math.round(h.y / P.DY), 0, n - 1), sd = h.side || 1; const hold = h.type === 'hold', rib2 = fingers.userData.rib2; rib.visible = h.type === 'out' || hold; rib2.visible = hold; stick.visible = !rib.visible;
  if (hold) { const R = P.ro[j] + .34 + (1 - (h.weight || 0)) * .25; rib.position.copy(RIGHT).multiplyScalar(R).setY(h.y); rib.rotation.set(0, Math.atan2(-RIGHT.z, RIGHT.x) + Math.PI / 2, -.1); rib2.position.copy(RIGHT).multiplyScalar(-R).setY(h.y); rib2.rotation.set(0, Math.atan2(RIGHT.z, -RIGHT.x) + Math.PI / 2, -.1); return; }
  if (h.type === 'out') { const R = Math.max(h.R, P.ro[j] - .03) + .36, ca = .5; rib.position.copy(RIGHT).multiplyScalar(sd * R * Math.cos(ca)).addScaledVector(FWD, -R * Math.sin(ca)).setY(h.y + .08); rib.rotation.set(0, Math.atan2(-(sd * Math.cos(ca) * RIGHT.z - Math.sin(ca) * FWD.z), sd * Math.cos(ca) * RIGHT.x - Math.sin(ca) * FWD.x) + Math.PI / 2, sd * -.12); }
  else { const R = h.type === 'in' ? Math.max(.05, Math.min(h.R, P.ri[j] + .04) - .17) : 0, dir = V3.copy(UP).multiplyScalar(.93).addScaledVector(FWD, -.34).addScaledVector(RIGHT, sd * (h.type === 'in' ? -.12 : .0)).normalize(); stick.quaternion.setFromUnitVectors(UP, dir); stick.position.copy(RIGHT).multiplyScalar(sd * R).setY(Math.max(h.y, P.floor) - .02); }
}
function afterwards(dt) { // the kiln, and the glaze
  const p = post; p.t += dt;
  if (p.phase === 'firing') { p.heat = Math.sin(clamp(p.t / 5.5, 0, 1) * Math.PI); p.bisque = clamp((p.t - 1.6) / 2.2, 0, 1); const s = P.strained(); p.crack = s > .6 ? clamp((p.t - 2.4) / 1.6, 0, 1) * clamp((s - .35) / .9, .25, 1) : 0; if (p.t > 5.5) { p.phase = 'bisque'; p.t = 0; p.heat = 0; buttons(); } }
  else if (p.phase === 'glazing') { p.heat = Math.sin(clamp(p.t / 4.5, 0, 1) * Math.PI) * .8; p.glazed = clamp((p.t - 1.2) / 2, 0, 1); if (p.t > 4.5) { p.phase = 'done'; p.t = 0; p.heat = 0; buttons(); } }
  if (watching() && !film.on && !P.collapsed && P.cut) { if (p.phase === 'wet' && cutT > 4.4) fire(); if (p.phase === 'bisque' && p.t > 3.2) glaze(mode === 'design' ? 'white' : 'celadon'); }
}
function advance(dt) {
  if (film.on) return filmAdvance(dt);
  let h = null, w;
  if (watching()) { const a = PotDemo.at(mode, demoT, P, potSt, dt); lastPicture = a.picture; demoKey = a.key; w = a.w; h = a.hand; if (h) h.side = 1; if (a.water && !advance.wd) { P.water(); advance.wd = 1; } if (!a.water) advance.wd = 0; if (a.cut && !P.cut && !P.collapsed) { P.cutFree(); cutT = 0; buttons(); } demoT += dt;
    const over = P.collapsed || (a.done && (mode === 'absent' || post.phase === 'done')); if (over) { endHold += dt; if (endHold > (P.collapsed ? 7 : 11) && auto) setMode(ORDER[(ORDER.indexOf(mode) + 1) % 3]); } if (P.collapsed) w = Math.min(w, .6); speedSet = w; }
  else { w = P.cut ? 0 : speedSet; if (hand.on) { h = hand; const k = Math.exp(-dt * 9); hand.vy *= k; hand.vR *= k; } }
  demoHand = watching() ? h : null; speed += (w - speed) * Math.min(1, dt * (w < speed ? 1.6 : 2.5)); if (P.cut) speed *= Math.max(0, 1 - dt * 3);
  const sub = 2; for (let i = 0; i < sub; i++) P.step(dt / sub, speed, h); spin += speed * dt * TAU; sinceTouch = h ? 0 : sinceTouch + dt;
  if (cutT >= 0) { cutT += dt; wire.visible = cutT < 1.6; wire.position.z = lerp(4.2, -3.2, clamp(cutT / 1.3, 0, 1)); pot.position.x = lerp(0, .34, clamp((cutT - 1.5) / 1.2, 0, 1) ** .7); }
  afterwards(dt); return h;
}
function draw(dt) {
  const h = advance(dt); frameNo++; place(); buildPot(P, spin); placeFingers(h);
  const b = post.bisque, gl = post.glazed; pot.scale.setScalar(1 - .07 * b);
  SPIN.uSpin.value = spin; SPIN.uBlur.value = clamp(speed * TAU / 48 * (1 + lens * 1.3), 0, 1.5);   /* from above the shutter is left open longer, so the still centre shows */ SPIN.uWet.value = P.wet * (1 - b); SPIN.uFire.value = post.heat; SPIN.uBisque.value = b; SPIN.uGlaze.value = gl; SPIN.uCrack.value = post.crack;
  potMat.clearcoat = lerp(lerp(.15, .85, P.wet) * (1 - b), 1, gl); potMat.clearcoatRoughness = lerp(.25, .06, gl); potMat.sheen = .35 * (1 - b);
  kiln.intensity = post.heat * 60; key.intensity = 3.4 * (1 - .72 * post.heat); rim.intensity = .9 * (1 - .5 * post.heat);
  renderer.setRenderTarget(rt.scene); renderer.render(scene, camera);
  const PM = camera.projectionMatrix.elements;
  for (const m of [aoMat, prepMat]) { m.uniforms.tDepth.value = rt.scene.depthTexture; m.uniforms.uNear.value = camera.near; m.uniforms.uFar.value = camera.far; m.uniforms.uProj.value.set(PM[0], PM[5]); m.uniforms.uRes.value.copy(U.uRes.value); }
  tri.material = aoMat; renderer.setRenderTarget(rt.ao); renderer.render(postScene, postCam);
  prepMat.uniforms.tColor.value = rt.scene.texture; prepMat.uniforms.tAO.value = rt.ao.texture; prepMat.uniforms.uFocus.value = focusDist; prepMat.uniforms.uAperture.value = lerp(7.5, 3, lens);
  tri.material = prepMat; renderer.setRenderTarget(rt.prep); renderer.render(postScene, postCam);
  dofMat.uniforms.tPrep.value = rt.prep.texture; dofMat.uniforms.uMaxPx.value = U.uRes.value.y * .021; dofMat.uniforms.uStep.value = Math.max(1.1, U.uRes.value.y / 820);
  tri.material = dofMat; renderer.setRenderTarget(rt.dof); renderer.render(postScene, postCam);
  finMat.uniforms.tDof.value = rt.dof.texture; finMat.uniforms.uFilm.value.set((rnd(frameNo, 50) - .5) * .6, (rnd(frameNo, 51) - .5) * .6, rnd(frameNo, 52) * 100); finMat.uniforms.uExpo.value = .98 * (1 - .3 * post.heat); finMat.uniforms.uFlash.value = post.heat * .25;
  tri.material = finMat; renderer.setRenderTarget(null); renderer.render(postScene, postCam);
  hud(); say(); $('rpm').textContent = Math.round(speed * 60) + ' rpm';
}

/* ───────────────────────── hands and controls ───────────────────────── */
let auto = true;
function buttons() { const free = P.cut && !P.collapsed; $('cut').disabled = P.cut || P.collapsed || watching(); $('fire').disabled = !(free && post.phase === 'wet') || watching(); $('water').disabled = P.cut || watching(); document.querySelectorAll('#glazes button').forEach(b => { b.disabled = post.phase !== 'bisque' || watching(); b.setAttribute('aria-pressed', String(b.dataset.g === post.glaze)); }); }
function setMode(m, keep) { mode = m; document.querySelectorAll('#modes button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.m === m))); document.body.dataset.mode = m; if (!keep) reset(); if (m === 'hands') { speedSet = 2.6; $('speed').value = 2.6; } buttons(); }
const ray = new THREE.Raycaster(), plane = new THREE.Plane(), hit = new THREE.Vector3(); let down = null, orbit = false, lastPt = null;
function pick(e) { const b = canvas.getBoundingClientRect(); ray.setFromCamera(new THREE.Vector2((e.clientX - b.left) / b.width * 2 - 1, -((e.clientY - b.top) / b.height * 2 - 1)), camera); plane.setFromNormalAndCoplanarPoint(V3.copy(FWD).negate(), new THREE.Vector3(0, 0, 0)); return ray.ray.intersectPlane(plane, hit) ? { x: hit.dot(RIGHT), y: hit.y } : null; }
canvas.addEventListener('pointerdown', e => { if (document.body.dataset.ui !== 'explore') return; canvas.setPointerCapture(e.pointerId); down = { x: e.clientX, y: e.clientY }; const p = lens < .5 ? pick(e) : null, n = P.n();
  if (p && !P.cut && !P.collapsed && post.phase === 'wet' && p.y > -.15 && p.y < P.H + .9 && Math.abs(p.x) < 2.1) {
    if (mode !== 'hands') { auto = false; setMode('hands', true); }
    const j = clamp(Math.round(p.y / P.DY), 0, n - 1), ax = Math.abs(p.x), hollow = P.depth() > .05, top = n - 1; hand.side = p.x >= 0 ? 1 : -1;
    hand.type = (!hollow && p.y > P.H - .12 && ax < P.ro[top] * .75) || (p.y > P.H - .02 && ax < Math.max(.3, P.ri[top] * .5) && !hollow) ? 'top' : hollow && ax < (p.y >= P.H ? P.ri[top] : P.ri[j]) + .02 && p.y > P.floor - .05 ? (p.y < P.floor + .12 && ax < P.ri[j] * .5 ? 'top' : 'in') : 'out';
    hand.on = true; hand.y = clamp(p.y, .05, P.H + .3); hand.R = hand.type === 'top' ? Math.max(.26, ax) : ax; hand.vy = hand.vR = 0; lastPt = { y: hand.y, R: hand.R, t: performance.now() }; orbit = false; canvas.classList.add('touching');
  } else orbit = true; });
canvas.addEventListener('pointermove', e => { if (!down) return;
  if (orbit) { view.yaw = clamp(view.yaw - (e.clientX - down.x) * .005, -.9, .9); view.pitch = clamp(view.pitch + (e.clientY - down.y) * .004, -.3, .5); down = { x: e.clientX, y: e.clientY }; return; }
  const p = pick(e); if (!p || !hand.on) return; const now = performance.now(), dt = Math.max(.008, (now - lastPt.t) / 1000), y = clamp(p.y, hand.type === 'top' ? .02 : .05, P.H + .4), R = hand.type === 'top' ? Math.max(.26, Math.abs(p.x)) : Math.abs(p.x);
  hand.vy += ((y - lastPt.y) / dt - hand.vy) * .35; hand.vR += ((R - lastPt.R) / dt - hand.vR) * .35; hand.y = y; hand.R = R; lastPt = { y, R, t: now }; });
function up() { if (hand.on) { P.release(P.press); hand.on = false; } down = null; orbit = false; canvas.classList.remove('touching'); }
canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up);
canvas.addEventListener('wheel', e => { e.preventDefault(); view.zoom = clamp(view.zoom * Math.exp(e.deltaY * .001), .7, 1.4); }, { passive: false });
$('speed').oninput = () => { speedSet = +$('speed').value; if (mode !== 'hands') { auto = false; setMode('hands', true); } };
document.querySelectorAll('#modes button').forEach(b => { b.onclick = () => { auto = false; setMode(b.dataset.m); }; });
$('water').onclick = () => { P.water(); };
$('cut').onclick = () => { if (!P.cut && !P.collapsed) { speedSet = 0; $('speed').value = 0; setTimeout(() => { if (!P.cut) { P.cutFree(); cutT = 0; buttons(); } }, 900); } };
$('fire').onclick = () => fire();
$('glazes').innerHTML = Object.keys(GLAZES).map(k => '<button type="button" data-g="' + k + '" title="' + GLAZES[k][0] + '" aria-label="' + GLAZES[k][0] + '" style="--g:' + (k === 'bare' ? '#a86a48' : '#' + GLAZES[k][1].toString(16).padStart(6, '0')) + '"></button>').join('');
document.querySelectorAll('#glazes button').forEach(b => { b.onclick = () => glaze(b.dataset.g); });
$('again').onclick = () => { auto = false; reset(); if (mode === 'hands') { speedSet = 2.6; $('speed').value = 2.6; } };
$('lensP').onclick = () => { lensTo = 0; $('lensP').setAttribute('aria-pressed', 'true'); $('lensA').setAttribute('aria-pressed', 'false'); };
$('lensA').onclick = () => { lensTo = 1; $('lensA').setAttribute('aria-pressed', 'true'); $('lensP').setAttribute('aria-pressed', 'false'); };
$('about').onclick = () => { $('sheet').hidden = !$('sheet').hidden; }; $('close').onclick = () => { $('sheet').hidden = true; };
$('inst').onclick = () => { document.body.classList.toggle('noinst'); };
addEventListener('keydown', e => { if (e.target.closest && e.target.closest('input')) return; if (film.on) { if (e.code === 'Space' && !(e.target.closest && e.target.closest('button'))) { e.preventDefault(); $('fplay').click(); } if (e.key === 'ArrowRight') $('fnext').click(); if (e.key === 'ArrowLeft') $('fprev').click(); return; } if (e.code === 'Space' && !(e.target.closest && e.target.closest('button'))) { e.preventDefault(); playing = !playing; } if ((e.key === 'ArrowUp' || e.key === 'ArrowDown') && mode === 'hands') { e.preventDefault(); speedSet = clamp(speedSet + (e.key === 'ArrowUp' ? .2 : -.2), 0, 4); $('speed').value = speedSet; } if ((e.key === 'w' || e.key === 'W') && mode === 'hands') P.water(); if (e.key === 'Escape') $('sheet').hidden = true; });
addEventListener('resize', () => build());
$('rail').innerHTML = STAGES.map(s => '<li data-on="0"><b>' + s[0] + '</b><span>' + s[1] + '</span></li>').join('');

filmBuild(); $('ticks').innerHTML = film.ch.map(c => '<i data-on="0" title="' + c.title + '" style="left:' + (c.t0 / film.total * 100) + '%;width:' + (c.D / film.total * 100) + '%"></i>').join('');
$('track').onclick = e => { const b = $('track').getBoundingClientRect(), t = (e.clientX - b.left) / b.width * film.total; let k = 0; film.ch.forEach((c, i) => { if (t >= c.t0) k = i; }); film.playing = true; $('fplay').textContent = 'Pause'; filmSeek(k, 0); };
$('fplay').onclick = () => { if (film.t >= film.total) { filmStart(0); return; } film.playing = !film.playing; $('fplay').textContent = film.playing ? 'Pause' : 'Play'; filmAudio(true); };
$('fprev').onclick = () => { film.playing = true; $('fplay').textContent = 'Pause'; filmSeek(film.ci - (film.t - film.ch[film.ci].t0 < 3 ? 1 : 0), 0); };
$('fnext').onclick = () => { film.playing = true; $('fplay').textContent = 'Pause'; filmSeek(film.ci + 1, 0); };
$('fsound').onclick = () => { film.muted = !film.muted; $('fsound').setAttribute('aria-pressed', String(!film.muted)); $('fsound').textContent = film.muted ? 'Sound off' : 'Sound on'; filmAudio(false); };
$('fexplore').onclick = () => filmStop(); $('tofilm').onclick = () => filmStart(0);
$('beginFilm').onclick = () => { $('start').hidden = true; filmStart(0); }; $('beginExplore').onclick = () => { $('start').hidden = true; document.body.dataset.ui = 'explore'; auto = true; setMode('design'); };
if (/[?&]q=low/.test(location.search)) budget = 3.5e5;   // for a machine with no graphics card
build(); setMode('good'); document.body.dataset.ui = 'start';
window.PIECE = { name: 'potters-wheel', state: () => ({ H: P.H, wobble: P.wobble(), depth: P.depth(), thin: P.thin(), wet: P.wet, S: P.S, K: P.K, strain: P.strained(), fit: P.fit(), want: P.wantKey, speed, mode, collapsed: P.collapsed, why: P.why, cut: P.cut, key: lastKey, phase: post.phase, crack: post.crack, glaze: post.glaze, volume: P.volume() / P.V0, hand: hand.on ? [hand.type, +hand.R.toFixed(2), +hand.y.toFixed(2)] : null }),
  advance(sec) { for (let t = 0; t < sec; t += 1 / 60) advance(1 / 60); draw(0); renderer.getContext().finish(); return this.state(); }, set(o) { if (o.auto != null) auto = o.auto; if (o.mode) setMode(o.mode); if (o.speed != null) { speedSet = o.speed; $('speed').value = o.speed; } if (o.lens != null) { lensTo = o.lens; lens = o.lens; } if (o.hand) Object.assign(hand, o.hand); if (o.water) P.water(); if (o.fire) fire(); if (o.glaze) glaze(o.glaze); }, get P() { return P; }, film: { start: ci => { $('start').hidden = true; filmStart(ci || 0); }, seek: (ci, tau) => { film.playing = true; filmSeek(ci, 0); for (let t = 0; t < (tau || 0); t += 1 / 30) filmAdvance(1 / 30); film.playing = false; lens = lensTo; draw(0); document.querySelector('.inst').style.transition = 'none'; renderer.getContext().finish(); return { ci: film.ci, t: film.t, total: film.total, ts: film.ts, key: demoKey, cue: film.cue, H: P.H, K: P.K, om: P.omega(), zoom: film.zoom, across: film.across, strain: P.strained(), lam: potSt.lam, phase: post.phase, crack: post.crack, collapsed: P.collapsed, chapters: film.ch.map(c => [c.id, +c.D.toFixed(1), +c.dur.toFixed(1)]) }; } },
  screen(R, y, side) { const b = canvas.getBoundingClientRect(), v = new THREE.Vector3().copy(RIGHT).multiplyScalar((side || 1) * R).setY(y).project(camera); return [b.left + (v.x * .5 + .5) * b.width, b.top + (-v.y * .5 + .5) * b.height]; } };
if (TEST) { draw(0); return; }
let last = 0, slow = 0;
function tick(t) { requestAnimationFrame(tick); const dt = Math.min((t - last) / 1000, film.on ? .5 : .05); last = t; /* the film keeps real time even when pictures are slow, so the voice stays in step */ if (document.hidden) return; const t0 = performance.now(); draw(playing ? dt : 0);
  if (frameNo % 3 === 0) { renderer.getContext().finish(); const ms = performance.now() - t0; if (ms > 34) { if (++slow > 8 && budget > 3.5e5) { budget *= .75; slow = 0; build(); } } else slow = Math.max(0, slow - 1); } }
requestAnimationFrame(tick);
