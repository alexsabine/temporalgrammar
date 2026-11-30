/* ───────────────────────── the twelve stations: the light of each, and what stands in it ───────────────────────── */
const fr0 = { p: [0, 0, 0], t: [0, 0, 0], u: [0, 0, 0], r: [0, 0, 0] };
function P(s, r, u, out) { RIDE.frame(TR, s, fr0); return (out || new V3()).set(fr0.p[0] + fr0.r[0] * (r || 0) + fr0.u[0] * (u || 0), fr0.p[1] + fr0.r[1] * (r || 0) + fr0.u[1] * (u || 0), fr0.p[2] + fr0.r[2] * (r || 0) + fr0.u[2] * (u || 0)); }
const _m4 = new THREE.Matrix4(), _x = new V3(), _y = new V3(), _z = new V3();
function seat(obj, s, r, u) { RIDE.frame(TR, s, fr0); _x.fromArray(fr0.r).negate(); _y.fromArray(fr0.u); _z.fromArray(fr0.t); _m4.makeBasis(_x, _y, _z); obj.quaternion.setFromRotationMatrix(_m4); P(s, r, u, obj.position); return obj; }
const yMin = ST.map((x, i) => { let m = 1e9; for (let k = Math.round(TR.s0[i] / .5); k < Math.round(TR.s0[i + 1] / .5); k++) m = Math.min(m, TR.pos[k * 3 + 1]); return m; });
const S0 = i => TR.s0[i], SL = i => TR.s0[i + 1] - TR.s0[i];

/* the light of each station. Colours are the sky's; the sun is where the key light comes from. */
const PAL = [
  /* queue */     { zen: 0x10153c, hor: 0xd9806e, gnd: 0x090d0c, sun: [-.35, .10, .93], sunCol: 0xffa67c, sunI: 1.5, stars: .7, cloud: .75, rays: .25, gain: .8, fog: 0x3a2434, den: .008, ga: 0x0b1a0c, gb: 0x1f3a1a, gdrop: .5, expo: 1.05, hemi: .45, focus: 12, ap: .15, fov: 58 },
  /* source */    { zen: 0x000000, hor: 0x000000, gnd: 0x000000, sun: [0, 1, 0], sunCol: 0x000000, sunI: 0, stars: 0, cloud: 0, rays: 0, gain: 0, fog: 0x000000, den: .09, expo: 1, hemi: 0, focus: 8, ap: .5, fov: 52, noground: 1 },
  /* womb */      { zen: 0x3a0806, hor: 0x7a1a0c, gnd: 0x2a0404, sun: [.2, .8, .3], sunCol: 0xff5a30, sunI: .5, stars: 0, cloud: 0, rays: 0, gain: .9, fog: 0x180203, den: .03, expo: 1.05, hemi: .55, focus: 3.2, ap: 1.1, fov: 64, noground: 1 },
  /* birth */     { zen: 0x200406, hor: 0x52100c, gnd: 0x120202, sun: [0, .5, .8], sunCol: 0xff7a50, sunI: .4, stars: 0, cloud: 0, rays: 0, gain: .7, fog: 0x0c0102, den: .03, expo: 1, hemi: .4, focus: 5, ap: .8, fov: 70, noground: 1 },
  /* held */      { zen: 0x5d94d2, hor: 0xffdcae, gnd: 0xe8c9b4, sun: [.55, .22, .8], sunCol: 0xffe2b0, sunI: 1.9, stars: 0, cloud: 1, rays: 1, gain: .9, fog: 0xf0d2b8, den: .0032, ga: 0xe9c4b4, gb: 0xfff1de, sea: 1, gdrop: 46, expo: .92, hemi: .4, focus: 40, ap: .13, fov: 66 },
  /* play */      { zen: 0x2f7fd6, hor: 0xcfe6f2, gnd: 0x3a6a2a, sun: [-.4, .7, .5], sunCol: 0xfff3d6, sunI: 3, stars: 0, cloud: .8, rays: .3, gain: 1, fog: 0xcfe2ea, den: .0028, ga: 0x2f6a22, gb: 0x7fae3a, gdrop: 3.5, expo: 1, hemi: .6, focus: 30, ap: .11, fov: 66 },
  /* compasses */ { zen: 0x2c3a52, hor: 0x8b97a6, gnd: 0x1a2028, sun: [.1, .6, -.75], sunCol: 0xdfe6f2, sunI: 1.9, stars: 0, cloud: .15, rays: 0, gain: .85, fog: 0x7f8b9a, den: .0042, ga: 0x1c232e, gb: 0x3a4658, grid: 1, gdrop: 2.2, expo: .95, hemi: .5, focus: 40, ap: .10, fov: 60 },
  /* forge */     { zen: 0x050308, hor: 0x5a1206, gnd: 0x120302, sun: [-.2, .3, -.9], sunCol: 0xff5a1a, sunI: 2.2, stars: .5, cloud: .5, rays: .2, gain: .8, fog: 0x2a0803, den: .0045, ga: 0x0c0403, gb: 0x2a0a04, ember: 1, gdrop: 14, expo: 1.05, hemi: .3, focus: 50, ap: .10, fov: 74 },
  /* other */     { zen: 0x1a2260, hor: 0xe89a86, gnd: 0x0a0f0e, sun: [.5, .13, -.85], sunCol: 0xffb08c, sunI: 2, stars: .5, cloud: .9, rays: .5, gain: .9, fog: 0x4a3046, den: .0034, ga: 0x0d1c10, gb: 0x24401e, gdrop: 22, expo: 1, hemi: .45, focus: 30, ap: .13, fov: 62 },
  /* weight */    { zen: 0x1d5fb4, hor: 0xbfe2e6, gnd: 0x0a5651, sun: [.1, .92, .3], sunCol: 0xfffaf0, sunI: 3.2, stars: 0, cloud: .45, rays: .15, gain: 1, fog: 0xb4dcdc, den: .0022, ga: 0x0a5651, gb: 0x2aa79b, sea: 1, gdrop: 60, expo: 1, hemi: .6, focus: 30, ap: .11, fov: 60 },
  /* evening */   { zen: 0x3a4a78, hor: 0xf0a85a, gnd: 0x3a2412, sun: [-.75, .12, -.6], sunCol: 0xffb060, sunI: 2.4, stars: .15, cloud: .9, rays: .7, gain: .95, fog: 0xc98e56, den: .0046, ga: 0x4a3016, gb: 0x9a6a22, gdrop: 7, expo: 1, hemi: .45, focus: 30, ap: .14, fov: 58 },
  /* death */     { zen: 0x0a0c18, hor: 0x1c2036, gnd: 0x04050a, sun: [0, .6, .8], sunCol: 0xcfd6ff, sunI: .7, stars: 1, cloud: 0, rays: 0, gain: .6, fog: 0x04050a, den: .02, expo: 1, hemi: .45, focus: 7, ap: .3, fov: 56, noground: 1 }
];
PAL.forEach(p => { for (const k of ['zen', 'hor', 'gnd', 'sunCol', 'fog', 'ga', 'gb']) p[k] = hex(p[k] || 0); p.sun = new V3().fromArray(p.sun).normalize(); });

const SETS = []; const G = i => { const g = new THREE.Group(); g.visible = false; scene.add(g); return g; };
const others = [];                                    /* every figure met on the way, for the last tunnel */

/* 0 ── the queue: a garden at dusk. Those who wait stand in pairs, and there is a door. */
(function () { const g = G(), pairs = [];
  mesh(rbox(3.4, .3, 12, .08, .01, 4), mat({ mode: 'WOOD', rough: .6, spec: .4 }), 0, 0, 0, g).position.copy(P(5, -2.9, -.4));
  for (let k = 0; k < 7; k++) { const side = k % 2 ? 1 : -1, s = 6 + k * 2.4, a = figure(tint([.8, .5, .3], k * .14 + .05, 0), g), b = figure(tint([.8, .5, .3], k * .14 + .52, .05), g), c = P(s, side * (3.1 + (k % 3) * .5), -.35), dir = Math.atan2(fr0.t[0], fr0.t[2]);
    a.g.position.copy(c).add(new V3(Math.sin(dir) * .62, 0, Math.cos(dir) * .62)); b.g.position.copy(c).add(new V3(-Math.sin(dir) * .62, 0, -Math.cos(dir) * .62)); a.g.rotation.y = dir + PI / 2; b.g.rotation.y = dir - PI / 2; const sc = .78 + (k % 4) * .06; a.g.scale.setScalar(sc); b.g.scale.setScalar(sc * .94);
    const gl = glow(0xffc49a, .9, .9); gl.position.copy(c).add(new V3(0, 1.0 * sc, 0)); g.add(gl); pairs.push({ a, b, gl }); others.push(a, b); }
  const pillarM = mat({ color: 0x6d6a72, rough: .7, spec: .3, bump: 1.4 }); for (const s of [-1, 1]) seat(mesh(rbox(.9, 7.5, .9, .2, .03, 2), pillarM, 0, 0, 0, g), 22.5, s * 2.6, 3.2);
  seat(mesh(rbox(6.4, .9, 1.1, .25, .03, 2), pillarM, 0, 0, 0, g), 22.5, 0, 7.3);
  const dark = new THREE.Mesh(new THREE.PlaneGeometry(4.4, 7.4), new THREE.MeshBasicMaterial({ color: 0x000000, fog: false })); seat(dark, 23.2, 0, 3.2); g.add(dark);
  const petals = motes(260, 26, { color: 0xffb4a8, color2: 0xff7a8a, size: 5, drift: [.12, -.2, .05], jit: .5, gain: .8, seed: 3 }); g.add(petals);
  const fire = motes(120, 30, { color: 0xffe9a0, size: 4, jit: 1.6, gain: 1.6, pulse: .4, seed: 5 }); g.add(fire);
  SETS[0] = { g, update(E) { pairs.forEach((p, k) => { const w = .5 + .5 * Math.sin(E.t * .5 + k); setPose(p.a, { hold: .75, open: .3, turn: .12 * Math.sin(E.t * .3 + k), nod: .05 }, E.t); setPose(p.b, { hold: .75, open: .3, turn: -.1 * Math.sin(E.t * .27 + k * 2), nod: .04 }, E.t); p.gl.material.uniforms.uGain.value = .5 + .7 * w; }); } }; })();

/* 1 ── the source: nothing, and one point that is always halfway. */
(function () { const g = G(), pt = glow(0xffffff, .5, 1), a = glow(0xffd9a0, .16, 2), b = glow(0xa8c8ff, .16, 2), ring = glow(0xffe9c8, 1, 0); ring.material.uniforms.uRays.value = 1; g.add(pt, a, b, ring);
  const dust = motes(160, 30, { color: 0x8890a8, size: 2.2, jit: .4, gain: .35, seed: 11 }); g.add(dust);
  SETS[1] = { g, update(E) { const s = E.st === 1 ? E.s : (E.st < 1 ? S0(1) : S0(2)), end = S0(2) + 2, u = E.st === 1 ? E.u : (E.st < 1 ? 0 : 1), c = P(s + (end - s) * .5, 0, 1.15);   /* always halfway to where it is */
      pt.position.copy(c); const sp = RIDE.sstep(.62, .86, u), fl = RIDE.sstep(.84, .9, u) * (1 - RIDE.sstep(.9, 1, u));
      pt.material.uniforms.uGain.value = (.5 + .12 * Math.sin(E.t * .7)) * (1 + 8 * fl); pt.scale.setScalar(.35 + 2.4 * fl + .5 * sp);
      const rad = (1 - sp) * 2.4, an = E.t * 1.3 + sp * 14; a.position.copy(c).add(new V3(Math.cos(an) * rad, Math.sin(an) * rad * .8, 0)); b.position.copy(c).add(new V3(-Math.cos(an) * rad, -Math.sin(an) * rad * .8, 0)); a.visible = b.visible = u > .5 && u < .9;
      ring.position.copy(c); ring.scale.setScalar(.1 + fl * 9); ring.material.uniforms.uGain.value = fl * 1.5; E.spark = RIDE.sstep(.86, .9, u); } }; })();

/* 2 ── the womb: a void that has englobed itself. Light comes through the wall. Two hearts. */
(function () { const g = G(), wall = new THREE.Mesh(tubeGeo(S0(2) - 4, S0(3) + 3, u => 1.5 + 6.4 * Math.pow(Math.sin(PI * RIDE.clamp(u, 0, 1)), .55), 40, .75), tunnelMat('WOMB', { a: 0x2a0306, b: 0xd2401c, c: 0xffb886 })); g.add(wall);
  const dust = motes(220, 14, { color: 0xffc890, color2: 0xff8a70, size: 3.4, jit: .5, drift: [.02, .03, 0], gain: .7, pulse: .5, seed: 21 }); g.add(dust);
  SETS[2] = { g, wall, update(E) { const u = E.st === 2 ? E.u : (E.st < 2 ? 0 : 1), m = wall.material.uniforms; m.uBreath.value = 1; m.uDisco.value = RIDE.sstep(.3, .55, u) * (1 - RIDE.sstep(.9, 1, u)); m.uFade.value = RIDE.sstep(-.05, .12, u + (E.st > 2 ? 1 : 0)); m.uSqueeze.value = -.25 * RIDE.sstep(.86, 1, u); } }; })();

/* 3 ── the door: a passage that squeezes and lets go, with light at the far end. */
(function () { const g = G(), wall = new THREE.Mesh(tubeGeo(S0(3) + 2, S0(4) + 1, u => lerp(2.3, 1.55, u), 28, 1), tunnelMat('CANAL', { a: 0x1a0204, b: 0xa82a18, c: 0xfff0d8 })); g.add(wall);
  const end = glow(0xfff4e0, 5, 1); end.position.copy(P(S0(4) + 5, 0, 1.1)); end.material.uniforms.uRays.value = .6; g.add(end);
  SETS[3] = { g, wall, update(E) { const u = E.st === 3 ? E.u : (E.st < 3 ? 0 : 1), m = wall.material.uniforms; m.uSqueeze.value = -(E.R.squeeze || 0) * .55 * (E.st === 3 ? 1 : 0); m.uOpen.value = u; end.material.uniforms.uGain.value = .3 + 5 * u * u; end.scale.setScalar(3 + 16 * u * u * u); g.visible = g.visible && E.st <= 3; } }; })();

/* 4 ── held: the fall that is caught. A large one holds; a larger one stands behind her. */
(function () { const g = G(); let i0 = -1, i1 = 0; for (let i = 0; i < TR.N; i++) if (TR.meta[i].tag === 'mirror') { if (i0 < 0) i0 = i; i1 = i; }
  const im = (i0 + i1) >> 1, rr = Math.hypot(TR.rt[im * 3], TR.rt[im * 3 + 2]), RAD = 40, cx = TR.pos[im * 3] + TR.rt[im * 3] / rr * RAD, cy = TR.pos[im * 3 + 1], cz = TR.pos[im * 3 + 2] + TR.rt[im * 3 + 2] / rr * RAD;
  const big = figure(0xcf8f88, g), older = figure(0x9a86b8, g), oldest = figure(0x7f9ab0, g), SC = 26; big.g.scale.setScalar(SC); big.g.position.set(cx, cy - SC * 1.02, cz);
  const mid = P(im * .5, 0, 0), face = Math.atan2(-(mid.z - cz), mid.x - cx) + PI; big.g.rotation.y = face;
  older.g.scale.setScalar(SC * 1.9); older.g.position.set(cx + Math.sin(face) * 150, cy - SC * 2.4, cz + Math.cos(face) * 150); older.g.rotation.y = face - PI / 2; oldest.g.scale.setScalar(SC * 3.4); oldest.g.position.set(cx + Math.sin(face) * 380, cy - SC * 5, cz + Math.cos(face) * 380); oldest.g.rotation.y = face - PI / 2;
  [big, older, oldest].forEach(f => f.g.traverse(o => { if (o.isMesh) { o.castShadow = false; o.receiveShadow = false; } })); others.push(big);
  let ps = 0; for (let i = 0; i < TR.N; i++) if (TR.meta[i].tag === 'peek') { ps = i * .5; break; }
  const dust = motes(200, 60, { color: 0xfff0c8, size: 3, jit: .8, gain: .5, seed: 31 }); g.add(dust);
  const tv = new V3();
  const headW = new V3();
  SETS[4] = { g, big, update(E) { big.head.getWorldPosition(headW); if (E.st === 4 && E.u > .22) { E.attn = headW; E.attnW = .75; const d = E.s - ps, ph = ((d - 4) % 26) / 26; E.dim = d > 4 && d < 82 && ph < .45 ? RIDE.sstep(0, .08, ph) * (1 - RIDE.sstep(.37, .45, ph)) : 0; }
      tv.copy(E.pos).sub(big.g.position); const want = Math.atan2(-tv.z, tv.x); let dlt = want - big.g.rotation.y; dlt = Math.atan2(Math.sin(dlt), Math.cos(dlt)); big.g.rotation.y += dlt * Math.min(1, E.dt * 1.2 + (E.dt > .09 ? 1 : 0));
      const a = RIDE.clamp(dlt, -.6, .6), near = E.st === 4 && E.u > .2 && E.u < .8 ? 1 : 0, up = Math.atan2(tv.y - SC * 2.4, Math.hypot(tv.x, tv.z));
      setPose(big, { hold: .96, open: .5, turn: a, nod: RIDE.clamp(-up, -.2, .5) + E.look.p * .25 * near, tilt: -E.look.y * .2 * near, gz: RIDE.clamp(-a * .03, -.03, .03) }, E.t * .35);
      setPose(older, { hold: .9, open: .5, nod: .16 }, E.t * .2); setPose(oldest, { hold: .9, open: .5, nod: .2 }, E.t * .12); } }; })();

/* 5 ── made and found: the rails arrive as you do. Hoops, blocks, and others at play beside you. */
(function () { const g = G(), hoops = [], kids = [], r = RIDE.rng(55), cols = [0xd9483a, 0xe0ae35, 0x2aa79b, 0x2f6fd6, 0x8a4fb8, 0xe07a2a];
  for (let k = 0; k < 13; k++) { const s = S0(5) + 18 + k * 21.5, h = mesh(clayify(new THREE.TorusGeometry(2.9, .22, 12, 44), .03, 2), clayM(cols[k % 6]), 0, 0, 0, g); seat(h, s, 0, 1.1); hoops.push(h); }
  for (let k = 0; k < 26; k++) { const s = S0(5) + 8 + r() * (SL(5) - 16), side = r() < .5 ? -1 : 1, w = .8 + r() * 1.8, b = mesh(k % 4 === 3 ? blob(w * .6, 1, 1, 1, .04, 2, 22) : rbox(w, w, w, .12, .02, 3), clayM(cols[(k * 5 + 2) % 6]), 0, 0, 0, g); P(s, side * (5 + r() * 12), 0, b.position); b.position.y = yMin[5] - 3.5 + w * .5 + (k % 5 === 0 ? w : 0); b.rotation.y = r() * 3; }
  for (let k = 0; k < 5; k++) { const f = figure(tint(CARS.cradle.color, .12 + k * .17, .06), g); f.g.scale.setScalar(.8); f.s = S0(5) + 30 + k * 55; f.side = k % 2 ? 1 : -1; kids.push(f); others.push(f); }
  SETS[5] = { g, update(E) { kids.forEach((f, k) => { const hop = Math.abs(Math.sin(E.t * 2.4 + k * 1.3)) * .5; P(f.s + Math.sin(E.t * .3 + k) * 4, f.side * (3.4 + Math.sin(E.t * .5 + k * 2)), -.2, f.g.position); f.g.position.y += hop; tv2.copy(E.pos).sub(f.g.position); f.g.rotation.y = Math.atan2(-tv2.z, tv2.x); setPose(f, { hold: .2, hop: 0, lift: -.6 * hop, nod: -.1 }, E.t); });
      hoops.forEach((h, k) => { h.rotation.z += .0; h.scale.setScalar(1 + .04 * Math.sin(E.t * 2 + k)); }); } }; const tv2 = new V3(); })();

/* 6 ── the compasses: single vision. A ruled floor, a ruled city, a slow chain, and at the top a pause. */
(function () { const g = G(), r = RIDE.rng(66), n = 420, box = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), mat({ color: 0x8e96a3, rough: .8, spec: .25, bump: .8, speck: .3 }), n), m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), sc = new V3(), p = new V3(); let k = 0;
  const c0 = P(S0(6) + 110, 0, 0); for (let i = -14; i <= 14 && k < n; i++) for (let j = -14; j <= 14 && k < n; j++) { if (r() < .5) continue; const x = c0.x + i * 12, z = c0.z + j * 12; let near = false; for (let s = S0(6); s < S0(7) + 40; s += 4) { P(s, 0, 0, p); if (Math.hypot(p.x - x, p.z - z) < 7.5) { near = true; break; } } if (near) continue; const h = 3 + Math.floor(r() * 7) * 3; sc.set(5, h, 5); p.set(x, yMin[6] - 2.2 + h / 2, z); m4.compose(p, q, sc); box.setMatrixAt(k++, m4); }
  box.count = k; box.castShadow = false; box.receiveShadow = true; g.add(box);
  const legM0 = 0; let ls = 0, le = 0; for (let i = 0; i < TR.N; i++) { if (TR.meta[i].tag === 'lift') { if (!ls) ls = i * .5; le = i * .5; } }
  /* the golden compasses stand over the way where it divides */
  const legM = new THREE.MeshPhysicalMaterial({ color: 0xe0ae35, metalness: 1, roughness: .2 }), cs = forkAt[6]; for (const s of [-1, 1]) { const leg = mesh(new THREE.CylinderGeometry(.12, .5, 24, 16), legM, 0, 0, 0, g); seat(leg, cs, s * 6.5, 10.5); leg.rotateZ(s * .52); } seat(mesh(new THREE.SphereGeometry(1.1, 24, 16), legM, 0, 0, 0, g), cs, 0, 21.4);
  /* beside the lift the walls are rulers: everything here is measured */
  const stripeM = new THREE.ShaderMaterial({ uniforms: { uCam: SU.uCam }, side: THREE.DoubleSide, fog: false, vertexShader: 'varying vec2 vUv; varying vec3 vW; void main(){ vUv=uv; vec4 w=modelMatrix*vec4(position,1.); vW=w.xyz; gl_Position=projectionMatrix*viewMatrix*w; }',
    fragmentShader: 'uniform vec3 uCam; varying vec2 vUv; varying vec3 vW; void main(){ float x=vUv.x*118.; float f=abs(fract(x)-.5); float major=step(.5,mod(floor(x),10.)<.5?1.:0.), mid=step(.5,mod(floor(x),5.)<.5?1.:0.); float len=major>.5?.5:(mid>.5?.34:.2); float tick=smoothstep(.06,.03,f)*step(vUv.y,len); float edge=smoothstep(.012,.0,abs(vUv.y-.004)); vec3 c=mix(vec3(.86,.8,.62),vec3(.08,.09,.12),max(tick,edge)); c*=.75+.25*smoothstep(0.,.6,vUv.y); float d=length(vW-uCam); gl_FragColor=vec4(mix(vec3(.5,.545,.6),c,exp(-d*.006)),1.); }' });
  for (const sd of [-1, 1]) { const w = new THREE.Mesh(new THREE.PlaneGeometry(le - ls + 20, 7), stripeM); seat(w, (ls + le) / 2, sd * 4.2, 1.4); w.rotateY(PI / 2); g.add(w); }
  /* at the top: two bars across rails that run away from you. Which is longer? Then the compasses try them. */
  const plate = new THREE.Group(), cv = document.createElement('canvas'); cv.width = 1024; cv.height = 768; { const c = cv.getContext('2d'); c.fillStyle = '#f4eedd'; c.fillRect(0, 0, 1024, 768); c.strokeStyle = '#1c2233'; c.lineWidth = 5; const vx = 512, vy = 40;
    for (const x0 of [150, 874]) { c.beginPath(); c.moveTo(x0, 760); c.lineTo(vx + (x0 - vx) * .06, vy + 40); c.stroke(); } c.lineWidth = 3; for (let k = 0; k < 15; k++) { const f = Math.pow(.8, k), y = vy + 40 + (720 - 40) * f, hw = 362 * (y - vy) / (760 - vy) + 30 * f; c.beginPath(); c.moveTo(vx - hw, y); c.lineTo(vx + hw, y); c.stroke(); }
    c.strokeStyle = '#8a671a'; c.lineWidth = 6; c.strokeRect(14, 14, 996, 740); }
  const tex = new THREE.CanvasTexture(cv); tex.anisotropy = 8; const PW = 9, PH = 6.75; plate.add(new THREE.Mesh(new THREE.PlaneGeometry(PW, PH), new THREE.MeshBasicMaterial({ map: tex, fog: false, color: 0xd8d2c4 })));
  const goldB = new THREE.MeshBasicMaterial({ color: new THREE.Color(1.5, 1.02, .22), fog: false }), barL = 2.5, yLo = -1.75, yHi = 1.55; for (const y of [yLo, yHi]) { const bm = new THREE.Mesh(new THREE.BoxGeometry(barL, .17, .05), goldB); bm.position.set(0, y, .04); plate.add(bm); }
  const comp = new THREE.Group(), legG = new THREE.CylinderGeometry(.035, .012, 2.3, 10).translate(0, -1.15, 0), ang = Math.asin(barL / 2 / 2.3); for (const sd of [-1, 1]) { const lg = new THREE.Mesh(legG, legM); lg.rotation.z = sd * ang; comp.add(lg); } comp.add(new THREE.Mesh(new THREE.SphereGeometry(.11, 14, 10), legM)); comp.position.set(0, 6, .14); plate.add(comp);
  let sm = 0; for (let i = 0; i < TR.N; i++) if (TR.meta[i].tag === 'summit') { sm = i * .5; break; } seat(plate, sm + 12.5, 0, 5.4); plate.rotateY(PI); plate.rotateX(.3); g.add(plate); const legH = 2.3 * Math.cos(ang);
  /* cubes of wire at the top. Which face is the front? */
  const cubes = []; for (let k2 = 0; k2 < 5; k2++) { const c = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(3, 3, 3)), new THREE.LineBasicMaterial({ color: 0xe8edf5, fog: false })); P(le + 12 + k2 * 2, (k2 % 2 ? 1 : -1) * (9 + k2 * 3), 3 + (k2 % 3) * 3, c.position); g.add(c); cubes.push(c); }
  SETS[6] = { g, plate, update(E) { cubes.forEach((c, k2) => { c.rotation.y = E.t * .25 + k2; c.rotation.x = .615; });
      const h = E.st === 6 ? E.R.holdT : (E.st > 6 ? 99 : 0), k1 = RIDE.sstep(4.2, 5.6, h), k2 = RIDE.sstep(7.2, 8.4, h); comp.position.y = lerp(lerp(6, yLo + legH, k1), yHi + legH, k2); comp.visible = h > 3.8;
      if (E.st === 6 && E.s > sm - 14 && !E.R.held) { E.attn = plate.position; E.attnW = .9; } plate.position.y += 0; plate.visible = E.st === 6; } }; })();

/* 7 ── the forge: what immortal hand or eye. Fire below, rings of flame, the hammer. */
(function () { const g = G(), rings = [], ringM = new THREE.MeshBasicMaterial({ color: new THREE.Color(6, 1.6, .25), fog: false });
  for (let k = 0; k < 16; k++) { const s = S0(7) + 60 + k * 38, t = new THREE.Mesh(new THREE.TorusGeometry(3.4, .13, 8, 48), ringM); seat(t, s, 0, 1.1); g.add(t); rings.push(t); }
  const sparks = motes(700, 70, { color: 0xffb040, color2: 0xff3a10, size: 5, drift: [.3, 3.2, .1], jit: 1.2, gain: 2.2, seed: 71 }); g.add(sparks);
  const steel = new THREE.MeshPhysicalMaterial({ color: 0x2a2a30, metalness: .9, roughness: .34 }), an = P(S0(7) + 120, 26, 0); an.y = yMin[7] - 14;
  mesh(rbox(16, 9, 9, .6, .05, .6), steel, an.x, an.y + 4.5, an.z, g); mesh(rbox(24, 4, 10, .6, .05, .6), steel, an.x, an.y + 11, an.z, g);
  const ham = new THREE.Group(); mesh(rbox(7, 7, 11, .5, .05, .6), steel, 0, 0, 0, ham); mesh(new THREE.CylinderGeometry(.7, .7, 26, 12).rotateZ(PI / 2), mat({ mode: 'WOOD' }), 13, 0, 0, ham); ham.position.set(an.x, an.y + 24, an.z); g.add(ham);
  /* the eyes of adolescence: a crowd of them, each turned on you */
  const eyes = [], eyeW = new THREE.MeshBasicMaterial({ color: new THREE.Color(1.5, 1.35, 1.15), fog: false }), eyeP = new THREE.MeshBasicMaterial({ color: 0x050302, fog: false }), eyeG = new THREE.SphereGeometry(1, 20, 14), re = RIDE.rng(77);
  for (let k = 0; k < 54; k++) { const e = new THREE.Group(), w = new THREE.Mesh(eyeG, eyeW), p = new THREE.Mesh(eyeG, eyeP), sz = .7 + re() * 1.5; w.scale.set(1, .62, .5); p.scale.setScalar(.36); p.position.z = .36; e.add(w, p); e.scale.setScalar(sz); const s = S0(7) + SL(7) * (.24 + .46 * re()), side = re() < .5 ? -1 : 1; P(s, side * (7 + re() * 16), 2 + re() * 16 - 6, e.position); g.add(e); eyes.push(e); }
  const glowA = glow(0xff5a14, 30, 1.2); glowA.position.set(an.x, an.y + 14, an.z); g.add(glowA);
  SETS[7] = { g, update(E) { const open = E.st === 7 ? RIDE.sstep(.22, .3, E.u) * (1 - RIDE.sstep(.6, .68, E.u)) : 0; eyes.forEach((e, k) => { e.visible = open > .01; if (!e.visible) return; e.lookAt(SU.uCam.value); const bl = Math.sin(E.t * .8 + k * 2.1) > .97 ? .08 : 1; e.children[0].scale.y = .62 * open * bl; e.children[1].scale.setScalar(.36 * Math.min(1, open * bl * 1.2)); });
      const ph = (E.t * .9) % 1, y = ph < .15 ? ph / .15 : 1 - (ph - .15) / .85; ham.position.y = an.y + 17 + 12 * (1 - y * y) ; glowA.material.uniforms.uGain.value = .5 + 2.5 * Math.max(0, 1 - ph * 5);
      ringM.color.setRGB(5 + 3 * E.beat, 1.3 + E.beat, .2); rings.forEach((t, k) => t.scale.setScalar(1 + .06 * Math.sin(E.t * 5 + k))); } }; })();

/* 8 ── the other: one who rides beside you, made the way you are. */
(function () { const g = G(), oc = new THREE.Group(), rider = figure(0x6f8fd0, oc); g.add(oc);
  mesh(rbox(1.5, .7, 2.6, .2, .012, 5), mat({ color: 0x6f8fd0, rough: .5, spec: .6, bump: 1 }), 0, .45, 0, oc); rider.g.position.set(0, .6, 0); rider.g.rotation.y = -PI / 2; rider.g.scale.setScalar(.72); others.push(rider);
  const lan = glow(0xffd0b0, .8, 1.4); lan.position.set(0, 1.2, 1.3); oc.add(lan);
  const petals = motes(320, 40, { color: 0xffb4a8, color2: 0xff7a8a, size: 5, drift: [.2, -.25, .05], jit: .6, gain: .8, seed: 83 }); g.add(petals);
  const lamps = motes(140, 120, { color: 0xffd9a0, size: 9, drift: [0, .25, 0], jit: .6, gain: 1.2, flat: .5, seed: 85 }); g.add(lamps);
  /* the heart of a rose, opened round the way */
  const pg = clayify(new THREE.SphereGeometry(3, 12, 9, -.62, 1.24, .95, 1.2).translate(3, 0, 0), .05, 1.2), rose = [], r8 = RIDE.rng(88), rs = S0(8) + SL(8) * .4;
  for (let k = 0; k < 9; k++) { const ring = new THREE.Group(), n = 7, t = k / 8, Rr = lerp(7.5, 3.4, Math.sin(PI * t) * .85 + .15 * t), c = new THREE.Color().setHSL(.96 + .03 * t, .62, lerp(.3, .62, t)), pm = mat({ color: c, rough: .62, spec: .4, bump: 1.2, smear: .5, color2: 0xf6c9c0, side: THREE.DoubleSide });
    for (let i = 0; i < n; i++) { const an = i / n * TAU + k * 2.399, p = new THREE.Mesh(pg, pm); p.position.set(Math.cos(an) * Rr, Math.sin(an) * Rr, (r8() - .5) * 1.5); p.rotation.z = an + PI; p.rotation.y = -.35 - .3 * r8(); p.scale.setScalar(.8 + .35 * Math.sin(PI * t)); p.castShadow = false; ring.add(p); }
    seat(ring, rs + k * 7.5, 0, 1.1); g.add(ring); rose.push(ring); }
  SETS[8] = { g, rider, oc, update(E) { rose.forEach((rg, k) => { const dd = rs + k * 7.5 - E.s, op = RIDE.sstep(70, 8, dd); rg.scale.setScalar(.55 + .45 * op); rg.rotateZ(E.dt * .05 * (k % 2 ? 1 : -1)); });
      if (E.st === 8 && E.R.choices[8] > 0) { const kk = RIDE.sstep(S0(8) + SL(8) * .62, S0(9) - 20, E.s); skyU.uRays.value += kk * .9; skyU.uSun.value.y += kk * .22; skyU.uSun.value.normalize(); skyU.uGain.value += kk * .15; }
 const s = E.st === 8 ? E.s : S0(8), ph = s / 22, kiss = E.R.choices[8] > 0, bind = E.R.choices[8] < 0;
      const lat = bind ? 1.7 : 3.1 * Math.cos(ph) + (kiss ? 1.2 * Math.sin(ph * .5) : 0), up = bind ? .0 : 1.3 * Math.sin(ph), ahead = bind ? .2 : 3.5 + 3 * Math.sin(ph * .7);
      seat(oc, RIDE.clamp(s + ahead, S0(8) + 1, S0(9) + 30), lat, up); if (E.st === 8) { E.attn = oc.position; E.attnW = .5; } const dy = Math.atan2(lat, -ahead + .001);
      setPose(rider, { hold: bind ? .9 : .3, turn: RIDE.clamp(-lat * .28, -1.2, 1.2), nod: .05, lift: bind ? 0 : -.25 * Math.max(0, Math.sin(E.t * 1.3)) }, E.t); rider.m.color.copy(tint(CARS[carKind].color, .5, .08)); } }; })();

/* 9 ── the weight: one who goes before you, whom you carry for a while. And the whole way, seen from above. */
(function () { const g = G(), small = new THREE.Group(), child = figure(0xe0ae35, small); g.add(small);
  mesh(rbox(1.0, .45, 1.5, .14, .01, 6), mat({ color: 0xe0ae35, rough: .5, spec: .6 }), 0, .3, 0, small); child.g.position.set(0, .4, 0); child.g.rotation.y = PI / 2; child.g.scale.setScalar(.5); others.push(child);
  /* a great tree at the middle of the climb */
  let cx = 0, cz = 0, n = 0; for (let k = Math.round(S0(9) / .5); k < Math.round((S0(9) + 270) / .5); k++) { cx += TR.pos[k * 3]; cz += TR.pos[k * 3 + 2]; n++; } cx /= n; cz /= n;
  const bark = mat({ color: 0x4a3524, rough: .8, spec: .3, bump: 2 }), leaf = mat({ color: 0x1f6a4a, rough: .7, spec: .3, bump: 1.6, smear: .4, color2: 0x7ab04a }), base = yMin[9] - 60;
  const pts = [[13, 0], [8, 10], [6.5, 30], [6, 70], [7.5, 96], [3, 104], [0, 106]].map(p => new THREE.Vector2(p[0], p[1])); mesh(clayify(new THREE.LatheGeometry(pts, 28), .7, .06), bark, cx, base, cz, g).castShadow = false;
  const r = RIDE.rng(91); for (let k = 0; k < 22; k++) { const a = r() * TAU, d = 6 + r() * 20, b = mesh(blob(9 + r() * 7, 1, .7, 1, 1.2, .08, 16), leaf, cx + Math.cos(a) * d, base + 104 + r() * 16, cz + Math.sin(a) * d, g); b.castShadow = false; }
  /* the map of the whole ride, hung in the air over the plateau */
  const mp = []; for (let i = 0; i < TR.N; i += 8) mp.push(new V3(TR.pos[i * 3], TR.pos[i * 3 + 1], TR.pos[i * 3 + 2])); const mg = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(mp), 1800, 5, 5, false); mg.computeBoundingSphere();
  const map = new THREE.Mesh(mg, new THREE.MeshBasicMaterial({ color: new THREE.Color(2.4, 1.7, .45), fog: false })), holder = new THREE.Group(), bs = mg.boundingSphere; map.position.copy(bs.center).negate(); holder.add(map); holder.scale.setScalar(11 / bs.radius); holder.rotation.x = .45; g.add(holder);
  let pl = 0; for (let i = 0; i < TR.N; i++) if (TR.meta[i].tag === 'plateau') { pl = i * .5; break; } P(pl + 44, 0, 6, holder.position); const dots = [];
  SETS[9] = { g, holder, update(E) { const s = E.st === 9 ? E.s : S0(9), c = E.R.choices[9]; let ahead = 3.3, fade = 1; if (c > 0) { this.free = (this.free || 0) + E.dt; ahead += this.free * this.free * 1.6; fade = RIDE.clamp(1 - this.free / 9, 0, 1); } else if (E.st === 9) this.free = 0;
      seat(small, RIDE.clamp(s + ahead, S0(9) + 2, S0(10) + 60), 0, 0); small.visible = fade > 0 && E.st === 9; setPose(child, { hold: .2, turn: c > 0 ? 0 : PI * .0, nod: -.05, lift: c > 0 ? -.8 : 0 }, E.t); child.g.rotation.y = c > 0 ? -PI / 2 : PI / 2;
      if (E.st === 9 && E.s > pl + 6) { E.attn = holder.position; E.attnW = .85; }
      holder.rotation.y = E.t * .12; while (dots.length < tokens.length) { const t = tokens[dots.length], d = new THREE.Mesh(new THREE.SphereGeometry(16, 12, 8), new THREE.MeshBasicMaterial({ color: t.material.color.clone().multiplyScalar(3), fog: false })); P(forkAt[t.userData.st] > 0 ? forkAt[t.userData.st] : S0(t.userData.st), 0, 0, d.position); map.add(d); dots.push(d); } } }; })();

/* 10 ── evening: what comes back. A ring for each station behind you, as wide as its weight. */
(function () { const g = G(), r = RIDE.rng(101), rings = [], leaves = motes(420, 50, { color: 0xe07a1a, color2: 0xe0ae35, size: 9, drift: [.5, -1.1, .2], jit: 1.4, gain: .9, solid: true, seed: 103 }); g.add(leaves);
  const trunkM = mat({ color: 0x3a2a1c, rough: .8, bump: 2 }), crownM = [0xc9781e, 0xe0ae35, 0xa8492a].map(c => mat({ color: c, rough: .7, spec: .3, bump: 1.6, smear: .5, color2: 0xe6c060 }));
  for (let k = 0; k < 46; k++) { const s = S0(10) + 10 + r() * (SL(10) - 20), side = r() < .5 ? -1 : 1, d = 9 + r() * 40, h = 7 + r() * 8, p = P(s, side * d, 0); p.y = yMin[10] - 7;
    mesh(new THREE.CylinderGeometry(.35, .6, h, 8), trunkM, p.x, p.y + h / 2, p.z, g).castShadow = false; mesh(blob(3 + r() * 2.5, 1, .85, 1, .5, .25, 14), crownM[k % 3], p.x, p.y + h + 1.5, p.z, g).castShadow = false; }
  for (let j = 0; j < 10; j++) { const t = new THREE.Mesh(new THREE.TorusGeometry(1, .035, 8, 64), new THREE.MeshBasicMaterial({ color: 0xffffff, fog: false })); seat(t, S0(10) + 46 + j * 34, 0, 1.1); t.visible = false; g.add(t); rings.push(t); }
  SETS[10] = { g, rings, update(E) { const w = E.R.regen.w, occ = E.R.occ; let mx = 0; for (let j = 1; j < w.length; j++) mx = Math.max(mx, w[j]);
      rings.forEach((t, j) => { const o = occ[j]; t.visible = !!o && E.st >= 10; if (!o) return; const wj = w[j + 1] / (mx || 1); t.scale.setScalar(2.2 + 4.6 * wj); t.material.color.setRGB(o.phi[0] * (1 + 3 * wj), o.phi[1] * (1 + 3 * wj), o.phi[2] * (1 + 3 * wj)); t.rotation.z += .0; }); } }; })();

/* 11 ── the door again: everyone you met stands in the passage. The light is at the near end now. */
(function () { const g = G(), wall = new THREE.Mesh(tubeGeo(S0(11) - 2, S0(12) + 30, u => lerp(3.3, 1.7, RIDE.clamp(u * 1.5 - .3, 0, 1)), 28, 1), tunnelMat('PALE', { a: 0x06070e, b: 0x343a5c, c: 0xf2d8b8 })); g.add(wall);
  const pt = glow(0xffffff, .5, 1); g.add(pt); const stand = [];
  SETS[11] = { g, wall, update(E) { const u = E.st === 11 ? E.u : 0, m = wall.material.uniforms; m.uFade.value = 1 - RIDE.sstep(.55, .98, u);
      if (!stand.length && E.st >= 10) { others.slice(0, 14).forEach((f, k) => { const c = figure(f.m.color.getHex(), g); c.g.scale.setScalar(.8); const s = S0(11) + 3 + k * 2.1, side = k % 2 ? 1 : -1; seat(c.g, s, side * 1.75, -.5); c.g.rotateY(side * -PI * .5 - PI / 2 + PI / 2); c.side = side; stand.push(c); }); }
      stand.forEach((c, k) => setPose(c, { hold: .5, open: .4, nod: .12, turn: 0, shut: u > .8 }, E.t));
      const s = E.st === 11 ? E.s : S0(11), end = S0(12) + 2; pt.position.copy(P(Math.min(S0(12) + 28, s + (end - s) * .5 + 1.5), 0, 1.15)); pt.scale.setScalar(.3 + .2 * (1 - u)); pt.material.uniforms.uGain.value = .7; } }; })();
