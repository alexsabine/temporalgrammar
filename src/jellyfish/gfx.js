/* ---------- drawing: the model's state turned into geometry and light ---------- */
const GFX = (function () {
  const T3 = THREE, TAU = JM.TAU, P = JM.P, { clamp, lerp, sstep } = JM;
  const NTH = 160, NS = 46, NUA = 150, NVA = 11, NUT = 56;
  let renderer, scene, camera, J, S, canvas, small = false;
  const U = { /* shared uniforms */
    uTime: { value: 0 }, uTm: { value: 0 }, uDepth0: { value: 10 }, uSunFrac: { value: 0 }, uX: { value: 0 }, uLayer: { value: 0 }, uB: { value: 0.055 }, uUp: { value: 0.5 },
    uCam: { value: new T3.Vector3() }, uSun: { value: new T3.Vector3(0, 1, 0) }, uE0: { value: new T3.Vector3() }, uKd: { value: new T3.Vector3() }, uC: { value: new T3.Vector3() },
    uGlowP: { value: new T3.Vector3() }, uGlowC: { value: new T3.Vector3() }, uLampC: { value: new T3.Vector3() }, uSky: { value: new T3.Vector3() }, uSunAir: { value: new T3.Vector3(0, 1, 0) }, uSunC: { value: new T3.Vector3() }, uBio: { value: new T3.Vector3() },
    uWxz: { value: new T3.Vector2() }
  };
  const mat = (vs, fs, extra, opt) => new T3.ShaderMaterial(Object.assign({ vertexShader: vs, fragmentShader: fs, uniforms: Object.assign({}, U, extra || {}) }, opt || {}));
  const view = { az: 0.6, pol: 1.78, dist: 0.5, taz: 0.6, tpol: 1.78, tdist: 0.5, idle: 0, auto: true };
  const foc = [0, 0, 0], st = { layer: 0, x: 0, lamp: 1, lampOn: true, expo: 1, A: 0, q: 1, labels: false, glow: 0, off: [0, 0] };
  let dome, bell = {}, armMesh, tentMesh, manub, snow, trPts, preyPts, bolPts, rhoPts, ringLines = [];
  let post = null, fo = foc, main = null; const mates = [];

  function init(cv, jelly) {
    canvas = cv; J = jelly; S = J.S; small = Math.min(innerWidth, innerHeight) < 620;
    renderer = new T3.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance', alpha: false });
    if (!renderer.capabilities.isWebGL2) throw new Error('webgl2');
    renderer.autoClear = false; renderer.sortObjects = true;
    scene = new T3.Scene(); camera = new T3.PerspectiveCamera(38, 1, 0.01, 900);
    dome = new T3.Mesh(new T3.SphereGeometry(400, 48, 32), mat(DOME_VS, DOME_FS, null, { side: T3.BackSide, depthWrite: false, depthTest: false })); dome.renderOrder = -10; dome.frustumCulled = false; scene.add(dome);
    buildBell(); buildChains(); main = { J, bell, armMesh, tentMesh, manub, fo: foc }; buildPoints(); buildRings(); buildPost(); resize();
    for (let k = 0; k < 3; k++) foc[k] = S.pm[k] - S.a[k] * 0.6 * S.D;
  }
  function use(b) { J = b.J; S = J.S; bell = b.bell; armMesh = b.armMesh; tentMesh = b.tentMesh; manub = b.manub; fo = b.fo; }
  /* company: each extra animal has its own model and its own meshes */
  function addMate(jelly) { const b = { J: jelly, fo: [0, 0, 0] }; J = jelly; S = J.S; bell = {}; buildBell(); buildChains(); b.bell = bell; b.armMesh = armMesh; b.tentMesh = tentMesh; b.manub = manub; mates.push(b); use(main); }
  function clearMates() { for (const b of mates) for (const m of [...b.bell.m, b.manub, b.armMesh, b.tentMesh]) { scene.remove(m); m.material.dispose(); } for (const b of mates) { b.bell.gEx.dispose(); b.bell.gSub.dispose(); b.manub.geometry.dispose(); b.armMesh.geometry.dispose(); b.tentMesh.geometry.dispose(); } mates.length = 0; }
  function setJelly(jelly) { main.J = jelly; J = jelly; S = J.S; for (let k = 0; k < 3; k++) foc[k] = S.pm[k] - S.a[k] * 0.6 * S.D; }

  /* ---- bell ---- */
  const col = JM.mkCol(), qs = new Float32Array(JM.NPF);
  function buildBell() {
    const nv = (NTH + 1) * NS, idx = [];
    for (let c = 0; c < NTH; c++) for (let k = 0; k < NS - 1; k++) { const a = c * NS + k, b = (c + 1) * NS + k; idx.push(a, a + 1, b, b, a + 1, b + 1); }
    const mk = () => { const g = new T3.BufferGeometry(); g.setAttribute('position', new T3.BufferAttribute(new Float32Array(nv * 3), 3)); g.setAttribute('normal', new T3.BufferAttribute(new Float32Array(nv * 3), 3)); g.setAttribute('aUv', new T3.BufferAttribute(new Float32Array(nv * 2), 2)); g.setAttribute('aDyn', new T3.BufferAttribute(new Float32Array(nv * 4), 4)); g.setIndex(idx); return g; };
    bell.gEx = mk(); bell.gSub = mk();
    const stim = [], dnn = []; for (let i = 0; i < 4; i++) { stim.push(new T3.Vector4(0, 0, -99, 0)); dnn.push(new T3.Vector4(0, 0, -99, 0)); }
    bell.shared = { uLs: { value: 0.05 }, uGut: { value: 0 }, uCharge: { value: 1 }, uStim: { value: stim }, uStimW: { value: new T3.Vector4() }, uDnn: { value: dnn } };
    const m = (surf, side, order) => { const mm = mat(BELL_VS, BELL_FS, Object.assign({ uSurf: { value: surf }, uFlip: { value: side === T3.BackSide ? -1 : 1 }, uDim: { value: 1 } }, bell.shared), { side, transparent: true, premultipliedAlpha: true, depthWrite: false }); const me = new T3.Mesh(surf ? bell.gSub : bell.gEx, mm); me.renderOrder = order; me.userData.o = order; me.frustumCulled = false; me.matrixAutoUpdate = false; scene.add(me); return me; };
    bell.m = [m(0, T3.BackSide, 0), m(1, T3.BackSide, 1), m(1, T3.FrontSide, 3), m(0, T3.FrontSide, 4)];
    /* manubrium: the short throat the four arms hang from */
    { const g = new T3.CylinderGeometry(0.13, 0.085, 0.5, 20, 6, true); g.translate(0, -0.25, 0); const a = g.attributes.position, uv = new Float32Array(a.count * 2), dy = new Float32Array(a.count * 4);
      for (let i = 0; i < a.count; i++) { uv[i * 2] = 0.29; uv[i * 2 + 1] = Math.atan2(a.getX(i), a.getZ(i)); }
      g.setAttribute('aUv', new T3.BufferAttribute(uv, 2)); g.setAttribute('aDyn', new T3.BufferAttribute(dy, 4));
      manub = new T3.Mesh(g, mat(BELL_VS, BELL_FS, Object.assign({ uSurf: { value: 1 }, uFlip: { value: 1 }, uDim: { value: 0.3 } }, bell.shared), { side: T3.DoubleSide, transparent: true, premultipliedAlpha: true, depthWrite: false })); manub.renderOrder = 2; manub.frustumCulled = false; manub.matrixAutoUpdate = false; scene.add(manub); }
  }
  const bm = new T3.Matrix4();
  function updateBell() {
    const Ls = S.Ls, ds = JM.SMAX / (JM.NPF - 1), pe = bell.gEx.attributes.position.array, ne = bell.gEx.attributes.normal.array, ue = bell.gEx.attributes.aUv.array, de = bell.gEx.attributes.aDyn.array,
      ps = bell.gSub.attributes.position.array, ns = bell.gSub.attributes.normal.array, us = bell.gSub.attributes.aUv.array, dsb = bell.gSub.attributes.aDyn.array;
    const rm = JM.tab(JM.TAB.rM, S.qm) * Ls, tm = S.tm;
    for (let c = 0; c <= NTH; c++) {
      const th = c / NTH * TAU, sn = Math.sin(th), cs = Math.cos(th);
      for (let i = 0; i < JM.NPF; i++) { const s = i * ds; qs[i] = J.qAt(th, P.lag * s * s); }
      JM.bellColumn(qs, col);
      const lob = 1 - Math.pow(Math.abs(Math.cos(8 * th)), 6), act = J.actAt(th), x = ((th / TAU) % 1) * JM.NSEC, j0 = Math.floor(x) % JM.NSEC, pouch = lerp(S.pouch[j0], S.pouch[(j0 + 1) % JM.NSEC], x - Math.floor(x));
      let dth = Math.abs(th - S.wave.th) % TAU; if (dth > Math.PI) dth = TAU - dth; const tA = S.wave.t0 + dth * rm / P.vMNN;
      for (let k = 0; k < NS; k++) {
        const sk = k / (NS - 1), sig = sk * (1 + 0.115 * (lob - 0.2) * sstep(0.78, 1, sk)), xx = Math.min(sig / ds, JM.NPF - 1.001), i0 = xx | 0, f = xx - i0;
        const r = lerp(col.r[i0], col.r[i0 + 1], f), y = lerp(col.y[i0], col.y[i0 + 1], f), ph = lerp(col.ph[i0], col.ph[i0 + 1], f); let rs = lerp(col.rs[i0], col.rs[i0 + 1], f), ys = lerp(col.ys[i0], col.ys[i0 + 1], f);
        if (k === NS - 1) { rs = r; ys = y; }
        const o = (c * NS + k) * 3, sp = Math.sin(ph), cp = Math.cos(ph);
        pe[o] = r * sn * Ls; pe[o + 1] = (y + JM.ORIGIN) * Ls; pe[o + 2] = r * cs * Ls; ne[o] = sp * sn; ne[o + 1] = cp; ne[o + 2] = sp * cs;
        ps[o] = rs * sn * Ls; ps[o + 1] = (ys + JM.ORIGIN) * Ls; ps[o + 2] = rs * cs * Ls; ns[o] = sp * sn; ns[o + 1] = cp; ns[o + 2] = sp * cs;
        const o2 = (c * NS + k) * 2; ue[o2] = sig; ue[o2 + 1] = th; us[o2] = sig; us[o2 + 1] = th;
        const o4 = (c * NS + k) * 4, age = tm - (tA + Math.abs(sig - 0.92) * Ls / P.vMNN), nerve = age > 0 ? Math.exp(-age / 0.16) : 0, q = qs[i0];
        de[o4] = act; de[o4 + 1] = q; de[o4 + 2] = nerve; de[o4 + 3] = pouch; dsb[o4] = act; dsb[o4 + 1] = q; dsb[o4 + 2] = nerve; dsb[o4 + 3] = pouch;
      }
    }
    for (const g of [bell.gEx, bell.gSub]) { g.attributes.position.needsUpdate = true; g.attributes.normal.needsUpdate = true; g.attributes.aUv.needsUpdate = true; g.attributes.aDyn.needsUpdate = true; }
    const a = S.a, e1 = S.e1, e2 = S.e2;
    bm.set(e2[0], a[0], e1[0], S.pm[0] - fo[0], e2[1], a[1], e1[1], S.pm[1] - fo[1], e2[2], a[2], e1[2], S.pm[2] - fo[2], 0, 0, 0, 1);
    for (const m of bell.m) { m.matrix.copy(bm); m.matrixWorld.copy(bm); }
    const y0 = (JM.tab(JM.TAB.y0s, S.qm) + JM.ORIGIN) * Ls; manub.matrix.copy(bm).multiply(new T3.Matrix4().makeTranslation(0, y0, 0)).multiply(new T3.Matrix4().makeScale(Ls, Ls, Ls)); manub.matrixWorld.copy(manub.matrix);
    bell.shared.uLs.value = Ls; bell.shared.uGut.value = clamp(S.G / J.gutMax(), 0, 1); bell.shared.uCharge.value = S.lum * S.lumGate;
    const sv = bell.shared.uStim.value, sw = bell.shared.uStimW.value, dv = bell.shared.uDnn.value, W = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) { const e = S.stims[S.stims.length - 1 - i]; if (e) { sv[i].set(e.s * Math.cos(e.th), e.s * Math.sin(e.th), e.t0, e.amp); W[i] = e.wide; } else sv[i].set(0, 0, -99, 0); }
    sw.set(W[0], W[1], W[2], W[3]);
    let n = 0; for (let i = S.dnn.length - 1; i >= 0 && n < 4; i--) { const e = S.dnn[i]; if (e.chain < 0) { dv[n++].set(e.s * Math.cos(e.th), e.s * Math.sin(e.th), e.t0, 1); } else { const th = e.chain < JM.NTENT ? (e.chain + 0.5) * TAU / JM.NTENT : (e.chain - JM.NTENT + 0.5) * TAU / JM.NARM, sx = e.chain < JM.NTENT ? 0.97 : 0.1; dv[n++].set(sx * Math.cos(th), sx * Math.sin(th), e.t0 + (e.chain < JM.NTENT ? e.node * 0.008 / P.vDNN : 0.2), 0.8); } }
    for (; n < 4; n++) dv[n].set(0, 0, -99, 0);
  }

  /* ---- arms and tentacles ---- */
  const cl = new Float32Array(Math.max(NUA, NUT) * 3);
  function sampleChain(c, n, NU) {
    const X = J.X, o0 = c * JM.CN * 3;
    for (let i = 0; i < NU; i++) { const x = i / (NU - 1) * (n - 1), k = Math.min(n - 2, x | 0), f = x - k, a = Math.max(0, k - 1), b = k, d = k + 1, e = Math.min(n - 1, k + 2);
      for (let m = 0; m < 3; m++) { const p0 = X[o0 + a * 3 + m], p1 = X[o0 + b * 3 + m], p2 = X[o0 + d * 3 + m], p3 = X[o0 + e * 3 + m];
        cl[i * 3 + m] = 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (-p0 + 3 * p1 - 3 * p2 + p3) * f * f * f) - fo[m]; } }
  }
  function buildChains() {
    { const nv = JM.NARM * NUA * NVA, idx = [], uv = new Float32Array(nv * 2);
      for (let a = 0; a < JM.NARM; a++) for (let i = 0; i < NUA; i++) for (let j = 0; j < NVA; j++) { const o = (a * NUA + i) * NVA + j; uv[o * 2] = i / (NUA - 1); uv[o * 2 + 1] = j / (NVA - 1) * 2 - 1; if (i < NUA - 1 && j < NVA - 1) idx.push(o, o + NVA, o + 1, o + 1, o + NVA, o + NVA + 1); }
      const g = new T3.BufferGeometry(); g.setAttribute('position', new T3.BufferAttribute(new Float32Array(nv * 3), 3)); g.setAttribute('normal', new T3.BufferAttribute(new Float32Array(nv * 3), 3)); g.setAttribute('aUv', new T3.BufferAttribute(uv, 2)); g.setAttribute('aSig', new T3.BufferAttribute(new Float32Array(nv * 2), 2)); g.setIndex(idx);
      armMesh = new T3.Mesh(g, mat(ARM_VS, ARM_FS, { uKind: { value: 0 } }, { side: T3.DoubleSide, transparent: true, premultipliedAlpha: true, depthWrite: false })); armMesh.frustumCulled = false; scene.add(armMesh); }
    { const nv = JM.NTENT * NUT * 2, idx = [], uv = new Float32Array(nv * 2);
      for (let a = 0; a < JM.NTENT; a++) for (let i = 0; i < NUT; i++) for (let j = 0; j < 2; j++) { const o = (a * NUT + i) * 2 + j; uv[o * 2] = i / (NUT - 1); uv[o * 2 + 1] = j * 2 - 1; if (i < NUT - 1 && j === 0) idx.push(o, o + 2, o + 1, o + 1, o + 2, o + 3); }
      const g = new T3.BufferGeometry(); g.setAttribute('position', new T3.BufferAttribute(new Float32Array(nv * 3), 3)); g.setAttribute('normal', new T3.BufferAttribute(new Float32Array(nv * 3), 3)); g.setAttribute('aUv', new T3.BufferAttribute(uv, 2)); g.setAttribute('aSig', new T3.BufferAttribute(new Float32Array(nv * 2), 2)); g.setIndex(idx);
      tentMesh = new T3.Mesh(g, mat(ARM_VS, ARM_FS, { uKind: { value: 1 } }, { side: T3.DoubleSide, transparent: true, premultipliedAlpha: true, depthWrite: false })); tentMesh.frustumCulled = false; scene.add(tentMesh); }
  }
  const kern = age => age < 0 ? 0 : (1 - Math.exp(-age / 0.12)) * Math.exp(-age / 1.7);
  function chainSignals(c, u, len, out) {
    let dn = 0, bio = 0; const n = J.chN(c);
    for (const e of S.dnn) { if (e.chain === c) { const age = S.tm - e.t0 - Math.abs(u * (n - 1) - e.node) / (n - 1) * len / P.vDNN; if (age > 0) dn += Math.exp(-age / 0.3); } else if (e.chain < 0) { const age = S.tm - e.t0 - (0.05 + u * len) / P.vDNN; if (age > 0) dn += 0.7 * Math.exp(-age / 0.3); } }
    for (const e of S.stims) if (e.wide) bio += e.amp * kern(S.tm - e.t0 - (0.03 + u * len) / 0.22) * (1 - 0.5 * u);
    out[0] = Math.min(dn, 1.5); out[1] = bio;
  }
  const sg = [0, 0];
  function updateChains(camPos) {
    const D = S.D, tm = S.tm;
    { const pos = armMesh.geometry.attributes.position.array, nor = armMesh.geometry.attributes.normal.array, sig = armMesh.geometry.attributes.aSig.array;
      for (let a = 0; a < JM.NARM; a++) {
        sampleChain(JM.NTENT + a, JM.AN, NUA); const th = (a + 0.5) * TAU / JM.NARM, cs = Math.cos(th), sn = Math.sin(th);
        let nx = S.e1[0] * cs + S.e2[0] * sn, ny = S.e1[1] * cs + S.e2[1] * sn, nz = S.e1[2] * cs + S.e2[2] * sn;
        for (let i = 0; i < NUA; i++) {
          const u = i / (NUA - 1), i0 = Math.max(0, i - 1), i1 = Math.min(NUA - 1, i + 1); let tx = cl[i1 * 3] - cl[i0 * 3], ty = cl[i1 * 3 + 1] - cl[i0 * 3 + 1], tz = cl[i1 * 3 + 2] - cl[i0 * 3 + 2]; let l = Math.hypot(tx, ty, tz) || 1; tx /= l; ty /= l; tz /= l;
          let d = nx * tx + ny * ty + nz * tz; nx -= d * tx; ny -= d * ty; nz -= d * tz; l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
          const bx = ty * nz - tz * ny, by = tz * nx - tx * nz, bz = tx * ny - ty * nx;
          const w = D * (0.035 + 0.13 * Math.pow(Math.sin(Math.PI * Math.min(1, u * 1.06 + 0.03)), 0.7)) * (1 - 0.4 * u);
          chainSignals(JM.NTENT + a, u, 2.1 * D, sg);
          for (let j = 0; j < NVA; j++) { const v = j / (NVA - 1) * 2 - 1, av = Math.abs(v), A = w * 0.40 * av * Math.sqrt(av), ph = u * TAU * 6.5 * (1 + 0.12 * Math.sin(u * 9 + a)) - tm * 0.9 + (v > 0 ? 0 : 2.1) + a * 1.7, sp = Math.sin(ph) + 0.35 * Math.sin(2.7 * ph + a), cp = Math.cos(ph), s2 = Math.sin(2 * ph + 1);
            const fb = v * w * 0.8 + A * 0.25 * s2, fn = (av * av - 0.3) * w * 0.55 + A * sp, ft = A * 0.3 * cp, o = ((a * NUA + i) * NVA + j) * 3;
            pos[o] = cl[i * 3] + bx * fb + nx * fn + tx * ft; pos[o + 1] = cl[i * 3 + 1] + by * fb + ny * fn + ty * ft; pos[o + 2] = cl[i * 3 + 2] + bz * fb + nz * fn + tz * ft;
            const o2 = ((a * NUA + i) * NVA + j) * 2; sig[o2] = sg[0]; sig[o2 + 1] = sg[1]; }
        }
        /* normals from the grid */
        for (let i = 0; i < NUA; i++) for (let j = 0; j < NVA; j++) { const o = ((a * NUA + i) * NVA + j) * 3, iu0 = ((a * NUA + Math.max(0, i - 1)) * NVA + j) * 3, iu1 = ((a * NUA + Math.min(NUA - 1, i + 1)) * NVA + j) * 3, iv0 = ((a * NUA + i) * NVA + Math.max(0, j - 1)) * 3, iv1 = ((a * NUA + i) * NVA + Math.min(NVA - 1, j + 1)) * 3;
          const ax = pos[iu1] - pos[iu0], ay = pos[iu1 + 1] - pos[iu0 + 1], az = pos[iu1 + 2] - pos[iu0 + 2], cx = pos[iv1] - pos[iv0], cy = pos[iv1 + 1] - pos[iv0 + 1], cz = pos[iv1 + 2] - pos[iv0 + 2];
          let x = ay * cz - az * cy, y = az * cx - ax * cz, z = ax * cy - ay * cx; const l = Math.hypot(x, y, z) || 1; nor[o] = x / l; nor[o + 1] = y / l; nor[o + 2] = z / l; }
      }
      armMesh.geometry.attributes.position.needsUpdate = true; armMesh.geometry.attributes.normal.needsUpdate = true; armMesh.geometry.attributes.aSig.needsUpdate = true; }
    { const pos = tentMesh.geometry.attributes.position.array, nor = tentMesh.geometry.attributes.normal.array, sig = tentMesh.geometry.attributes.aSig.array, pxw = 2 * Math.tan(camera.fov * Math.PI / 360) / canvas.height;
      for (let a = 0; a < JM.NTENT; a++) { sampleChain(a, JM.TN, NUT); const len = 2.8 * S.ext * D;
        for (let i = 0; i < NUT; i++) { const u = i / (NUT - 1), i0 = Math.max(0, i - 1), i1 = Math.min(NUT - 1, i + 1); const tx = cl[i1 * 3] - cl[i0 * 3], ty = cl[i1 * 3 + 1] - cl[i0 * 3 + 1], tz = cl[i1 * 3 + 2] - cl[i0 * 3 + 2];
          const vx = camPos.x - cl[i * 3], vy = camPos.y - cl[i * 3 + 1], vz = camPos.z - cl[i * 3 + 2], dist = Math.hypot(vx, vy, vz); let sx = ty * vz - tz * vy, sy = tz * vx - tx * vz, sz = tx * vy - ty * vx; const l = Math.hypot(sx, sy, sz) || 1;
          const w = Math.max(D * (0.0052 * (1 - 0.7 * u) + 0.0011) / (0.45 + 0.55 * S.ext), dist * pxw * 0.9) / l; sx *= w; sy *= w; sz *= w;
          chainSignals(a, u, len, sg);
          for (let j = 0; j < 2; j++) { const o = ((a * NUT + i) * 2 + j) * 3, sgn = j ? 1 : -1; pos[o] = cl[i * 3] + sx * sgn; pos[o + 1] = cl[i * 3 + 1] + sy * sgn; pos[o + 2] = cl[i * 3 + 2] + sz * sgn; nor[o] = vx / dist; nor[o + 1] = vy / dist; nor[o + 2] = vz / dist; const o2 = ((a * NUT + i) * 2 + j) * 2; sig[o2] = sg[0]; sig[o2 + 1] = sg[1]; } } }
      tentMesh.geometry.attributes.position.needsUpdate = true; tentMesh.geometry.attributes.normal.needsUpdate = true; tentMesh.geometry.attributes.aSig.needsUpdate = true; }
  }

  /* ---- specks ---- */
  function mkPts(n, mode, order, blend) {
    const g = new T3.BufferGeometry(); g.setAttribute('position', new T3.BufferAttribute(new Float32Array(n * 3), 3)); g.setAttribute('aA', new T3.BufferAttribute(new Float32Array(n * 4), 4));
    const p = new T3.Points(g, mat(PT_VS, PT_FS, { uPx: { value: 800 }, uBox: { value: 5 }, uSnowT: { value: 0 }, uMode: { value: mode }, uFocus: { value: 0.5 }, uOff: { value: new T3.Vector3() } }, { transparent: true, premultipliedAlpha: true, depthWrite: false, depthTest: false, blending: T3.CustomBlending, blendSrc: T3.OneFactor, blendDst: T3.OneMinusSrcAlphaFactor, blendSrcAlpha: T3.OneFactor, blendDstAlpha: T3.OneMinusSrcAlphaFactor }));
    p.frustumCulled = false; p.renderOrder = 1000 + order; scene.add(p); return p;
  }
  function buildPoints() {
    const R = JM.rng32(11), N = small ? 3000 : 6500; snow = mkPts(N, 0, -5); snow.renderOrder = -5;
    { const p = snow.geometry.attributes.position.array, a = snow.geometry.attributes.aA.array; for (let i = 0; i < N; i++) { p[i * 3] = R(); p[i * 3 + 1] = R(); p[i * 3 + 2] = R(); a[i * 4] = R(); a[i * 4 + 1] = R(); a[i * 4 + 2] = R(); a[i * 4 + 3] = R(); } }
    trPts = mkPts(J.tr.n, 1, 6); { const a = trPts.geometry.attributes.aA.array; for (let i = 0; i < J.tr.n; i++) { a[i * 4 + 2] = R(); a[i * 4 + 3] = R(); } }
    preyPts = mkPts(J.prey.n, 2, 6); { const a = preyPts.geometry.attributes.aA.array; for (let i = 0; i < J.prey.n; i++) a[i * 4] = R(); }
    bolPts = mkPts(40, 3, 7); rhoPts = mkPts(JM.NRHO, 4, 7);
  }
  const tmp = [0, 0, 0];
  function updatePoints() {
    const ox = S.pm[0] - foc[0], oy = S.pm[1] - foc[1], oz = S.pm[2] - foc[2];
    { const p = trPts.geometry.attributes.position.array, a = trPts.geometry.attributes.aA.array, t = J.tr; for (let i = 0; i < t.n; i++) { p[i * 3] = t.x[i] + ox; p[i * 3 + 1] = t.y[i] + oy; p[i * 3 + 2] = t.z[i] + oz; a[i * 4] = t.sp[i]; a[i * 4 + 1] = t.glow[i]; } trPts.geometry.attributes.position.needsUpdate = true; trPts.geometry.attributes.aA.needsUpdate = true; }
    { const p = preyPts.geometry.attributes.position.array, q = J.prey; let n = 0; for (let i = 0; i < q.n; i++) if (q.on[i]) { p[n * 3] = q.x[i] - foc[0]; p[n * 3 + 1] = q.y[i] - foc[1]; p[n * 3 + 2] = q.z[i] - foc[2]; n++; } preyPts.geometry.setDrawRange(0, n); preyPts.geometry.attributes.position.needsUpdate = true; }
    { const p = bolPts.geometry.attributes.position.array, X = J.X; let n = 0; for (const b of S.bolus) { if (n >= 40) break; const k = clamp(b.u, 0, J.chN(b.c) - 1.001), k0 = k | 0, f = k - k0, o = (b.c * JM.CN + k0) * 3; let x = lerp(X[o], X[o + 3], f), y = lerp(X[o + 1], X[o + 4], f), z = lerp(X[o + 2], X[o + 5], f);
        if (b.stage === 1) { const o1 = b.from * JM.CN * 3; x = lerp(X[o1], x, b.w); y = lerp(X[o1 + 1], y, b.w); z = lerp(X[o1 + 2], z, b.w); }
        p[n * 3] = x - foc[0]; p[n * 3 + 1] = y - foc[1]; p[n * 3 + 2] = z - foc[2]; n++; } bolPts.geometry.setDrawRange(0, n); bolPts.geometry.attributes.position.needsUpdate = true; }
    { const p = rhoPts.geometry.attributes.position.array, a = rhoPts.geometry.attributes.aA.array; for (let i = 0; i < JM.NRHO; i++) { const th = i * TAU / JM.NRHO, q = J.qAt(th, P.lag); J.bodyPt(th, JM.tab(JM.TAB.rM, q) * S.Ls * 0.99, (JM.tab(JM.TAB.yM, q) + JM.ORIGIN) * S.Ls, tmp, 0); p[i * 3] = tmp[0] - foc[0]; p[i * 3 + 1] = tmp[1] - foc[1]; p[i * 3 + 2] = tmp[2] - foc[2]; a[i * 4] = clamp(S.pace[i], 0, 1); a[i * 4 + 1] = i === S.leader ? Math.exp(-(S.tm - S.lastFire) / 0.25) : 0; } rhoPts.geometry.attributes.position.needsUpdate = true; rhoPts.geometry.attributes.aA.needsUpdate = true; }
  }
  let flow;
  function buildRings() {
    { const g = new T3.BufferGeometry(); g.setAttribute('position', new T3.BufferAttribute(new Float32Array(J.tr.n * 6), 3)); g.setAttribute('aK', new T3.BufferAttribute(new Float32Array(J.tr.n * 2), 1));
      flow = new T3.LineSegments(g, new T3.ShaderMaterial({ vertexShader: LINE_VS, fragmentShader: LINE_FS, uniforms: { uCol: { value: new T3.Vector3(0.45, 0.9, 1.0) }, uA: { value: 0 } }, transparent: true, depthWrite: false, depthTest: false, blending: T3.AdditiveBlending })); flow.frustumCulled = false; flow.renderOrder = 1008; flow.visible = false; scene.add(flow); }
    for (let i = 0; i < 9; i++) { const g = new T3.BufferGeometry(); g.setAttribute('position', new T3.BufferAttribute(new Float32Array(97 * 3), 3)); const k = new Float32Array(97); for (let j = 0; j < 97; j++) k[j] = 0.5 + 0.5 * Math.sin(j / 96 * TAU * 6); g.setAttribute('aK', new T3.BufferAttribute(k, 1));
      const l = new T3.Line(g, new T3.ShaderMaterial({ vertexShader: LINE_VS, fragmentShader: LINE_FS, uniforms: { uCol: { value: new T3.Vector3() }, uA: { value: 0 } }, transparent: true, depthWrite: false, depthTest: false, blending: T3.AdditiveBlending })); l.frustumCulled = false; l.renderOrder = 1008; l.visible = false; scene.add(l); ringLines.push(l); }
  }
  function updateRings() {
    const on = st.x > 0.02 && Math.round(st.layer) === 4;
    flow.visible = on; if (on) { const p = flow.geometry.attributes.position.array, k = flow.geometry.attributes.aK.array, t = J.tr, ox = S.pm[0] - foc[0], oy = S.pm[1] - foc[1], oz = S.pm[2] - foc[2];
      for (let i = 0; i < t.n; i++) { const o = i * 6, sp = clamp(t.sp[i] * 40, 0, 1), L = 0.5; p[o] = t.x[i] + ox; p[o + 1] = t.y[i] + oy; p[o + 2] = t.z[i] + oz; p[o + 3] = p[o] - t.ux[i] * L; p[o + 4] = p[o + 1] - t.uy[i] * L; p[o + 5] = p[o + 2] - t.uz[i] * L; k[i * 2] = sp; k[i * 2 + 1] = 0; }
      flow.geometry.attributes.position.needsUpdate = true; flow.geometry.attributes.aK.needsUpdate = true; flow.material.uniforms.uA.value = 1.6 * st.x; }
    for (let i = 0; i < ringLines.length; i++) { const l = ringLines[i], g = S.rings[i]; if (!on || !g) { l.visible = false; continue; } l.visible = true;
      let ax = Math.abs(g.ny) < 0.9 ? 0 : 1, ay = Math.abs(g.ny) < 0.9 ? 1 : 0, az = 0; let ux = ay * g.nz - az * g.ny, uy = az * g.nx - ax * g.nz, uz = ax * g.ny - ay * g.nx; const ul = Math.hypot(ux, uy, uz); ux /= ul; uy /= ul; uz /= ul; const vx = g.ny * uz - g.nz * uy, vy = g.nz * ux - g.nx * uz, vz = g.nx * uy - g.ny * ux;
      const p = l.geometry.attributes.position.array; for (let j = 0; j < 97; j++) { const a = j / 96 * TAU, c = Math.cos(a) * g.R, s = Math.sin(a) * g.R; p[j * 3] = g.x - foc[0] + ux * c + vx * s; p[j * 3 + 1] = g.y - foc[1] + uy * c + vy * s; p[j * 3 + 2] = g.z - foc[2] + uz * c + vz * s; }
      l.geometry.attributes.position.needsUpdate = true; const str = clamp(g.G / 6e-4, 0, 1.4) * st.x;
      if (g.stop) l.material.uniforms.uCol.value.set(1.0, 0.42, 0.12); else l.material.uniforms.uCol.value.set(0.2, 0.62, 1.0); l.material.uniforms.uA.value = 0.5 + 3.5 * str; }
  }

  /* ---- bloom and finish ---- */
  function buildPost() {
    const cam = new T3.OrthographicCamera(-1, 1, 1, -1, 0, 1), sc = new T3.Scene(), quad = new T3.Mesh(new T3.PlaneGeometry(2, 2), null); quad.frustumCulled = false; sc.add(quad);
    const pm = (fs, u) => new T3.ShaderMaterial({ vertexShader: POST_VS, fragmentShader: fs, uniforms: u, depthTest: false, depthWrite: false });
    post = { cam, sc, quad, rt: null, down: [], up: [],
      bright: pm(BRIGHT_FS, { tA: { value: null }, uTexel: { value: new T3.Vector2() } }), dn: pm(DOWN_FS, { tA: { value: null }, uTexel: { value: new T3.Vector2() } }),
      upm: pm(UP_FS, { tA: { value: null }, tB: { value: null }, uTexel: { value: new T3.Vector2() }, uMix: { value: 1 } }),
      fin: pm(FINAL_FS, { tA: { value: null }, tB: { value: null }, uTime: U.uTime, uBloom: { value: 0.8 }, uMes: { value: 0 }, uGrain: { value: 0.022 } }) };
  }
  function pass(m, target) { post.quad.material = m; renderer.setRenderTarget(target); renderer.render(post.sc, post.cam); }
  let W = 0, H = 0, OX = 0, OY = 0;
  function resize() {
    const r = canvas.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, small ? 1.5 : 2) * st.q, w = Math.max(64, Math.round(r.width * dpr)), h = Math.max(64, Math.round(r.height * dpr));
    const ox = Math.round(st.off[0] * w / r.width), oy = Math.round(st.off[1] * h / r.height); if (w === W && h === H && ox === OX && oy === OY) return; OX = ox; OY = oy; camera.aspect = w / h; camera.setViewOffset(w, h, -ox, -oy, w, h); camera.updateProjectionMatrix(); if (w === W && h === H) return; W = w; H = h; renderer.setSize(w, h, false);
    const o = { type: T3.HalfFloatType, format: T3.RGBAFormat, minFilter: T3.LinearFilter, magFilter: T3.LinearFilter, depthBuffer: false, stencilBuffer: false };
    if (post.rt) { post.rt.dispose(); post.down.forEach(t => t.dispose()); post.up.forEach(t => t.dispose()); }
    post.rt = new T3.WebGLRenderTarget(w, h, Object.assign({}, o, { depthBuffer: true, samples: small ? 0 : 4 })); post.down = []; post.up = [];
    let cw = w, ch = h; for (let i = 0; i < 6; i++) { cw = Math.max(2, cw >> 1); ch = Math.max(2, ch >> 1); post.down.push(new T3.WebGLRenderTarget(cw, ch, o)); if (i < 5) post.up.push(new T3.WebGLRenderTarget(cw, ch, o)); }
  }
  function setQuality(q) { st.q = q; resize(); }

  /* ---- light, exposure, camera ---- */
  const cp = new T3.Vector3(), tg = new T3.Vector3();
  function frame(dt, time) {
    resize();
    /* focus follows the animal a little behind, so each beat shows as a surge */
    const k = 1 - Math.exp(-dt / 0.5); for (let m = 0; m < 3; m++) { const want = S.pm[m] - S.a[m] * 0.55 * S.D; foc[m] += (want - foc[m]) * k; }
    view.idle += dt; if (view.auto && view.idle > 4) view.taz += dt * 0.035;
    const kv = 1 - Math.exp(-dt / 0.18); view.az += (view.taz - view.az) * kv; view.pol += (view.tpol - view.pol) * kv; view.dist += (view.tdist - view.dist) * kv;
    const sp = Math.sin(view.pol); cp.set(view.dist * sp * Math.sin(view.az), view.dist * Math.cos(view.pol), view.dist * sp * Math.cos(view.az));
    const depthJ = -S.p[1], depth0 = depthJ + (S.pm[1] - foc[1]);     /* world depth at the drawing's origin */
    if (depth0 - cp.y < 0.12) cp.y = depth0 - 0.12;
    camera.position.copy(cp); camera.lookAt(tg.set(0, 0, 0)); camera.updateMatrixWorld();
    const zc = depth0 - cp.y, turb = J.set.turb;
    /* exposure: the eye adapts across nine orders of magnitude, but not completely */
    const lux0 = S.lux0, Eamb = Math.max(1e-12, JM.lightAt(zc, lux0, turb)), A = 0.95 * Math.pow(Eamb / (Eamb + 25), 0.2), expo = A / Eamb; st.expo = st.ready ? st.expo * Math.pow(expo / st.expo, 1 - Math.exp(-dt / 0.6)) : expo; st.ready = true; st.A = A;
    const e = lux0 * st.expo, tr = Math.exp(-P.Kd[0] * turb * zc), tgn = Math.exp(-P.Kd[1] * turb * zc), tb = Math.exp(-P.Kd[2] * turb * zc), mx = Math.max(tr, tgn, tb, 1e-30);
    /* the eye half-adapts to the colour of the light as well as to its strength */
    const wbx = -0.5 + 0.1 * sstep(0.5, 0.9, A); let wr = Math.min(9, Math.pow(Math.max(tr / mx, 1e-9), wbx)), wg = Math.min(9, Math.pow(Math.max(tgn / mx, 1e-9), wbx)), wb = Math.pow(tb / mx, wbx); const nrm = (0.25 * tr + 0.45 * tgn + 0.3 * tb) / (0.25 * tr * wr + 0.45 * tgn * wg + 0.3 * tb * wb);
    U.uE0.value.set(e * wr * nrm, e * wg * nrm, e * wb * nrm); U.uKd.value.set(P.Kd[0] * turb, P.Kd[1] * turb, P.Kd[2] * turb); U.uC.value.set(P.Kd[0] * turb * 1.6 + 0.03 * turb, P.Kd[1] * turb * 1.6 + 0.03 * turb, P.Kd[2] * turb * 1.6 + 0.03 * turb);
    const el = S.sunEl, day = el > 0, alt = day ? el : -el, az = S.sunAz + (day ? 0 : Math.PI), ch = Math.cos(alt), hx = ch * Math.sin(az), hz = ch * Math.cos(az);
    U.uSunAir.value.set(hx, Math.sin(alt), hz); const wx = hx / 1.333, wz = hz / 1.333; U.uSun.value.set(wx, Math.sqrt(Math.max(0.05, 1 - wx * wx - wz * wz)), wz).normalize();
    const sl = JM.surfaceLux(el, J.set.moon), frac = day ? 0.8 * sstep(0, 0.24, alt) * sl.sun / sl.total : 0.6 * sstep(0, 0.24, alt) * (sl.night - 0.0015) / sl.total; U.uSunFrac.value = frac;
    const dusk = 1 - sstep(0, 0.3, Math.abs(el)); U.uSky.value.set(e * 0.30 * (0.62 + 0.5 * dusk), e * 0.30 * (0.78 + 0.05 * dusk), e * 0.30 * (1.0 - 0.25 * dusk)); const sc = e * frac * (day ? 1 : 0.5); U.uSunC.value.set(sc * (1 + 0.3 * dusk), sc * (0.95 - 0.2 * dusk), sc * (0.85 - 0.4 * dusk));
    st.lamp += ((st.lampOn ? 1 : 0) - st.lamp) * (1 - Math.exp(-dt / 0.35)); const lamp = st.lamp * (0.62 + 0.22 * sstep(0.45, 0.92, A));   /* by day the lamp is a diver's strobe: it has to beat the blue */ U.uLampC.value.set(lamp, lamp * 0.97, lamp * 0.9);
    const bio = clamp(1.6 * st.expo, 0, 2.4); U.uBio.value.set(0.10 * bio, 0.50 * bio, 1.0 * bio);
    let g = 0; for (const s of S.stims) g += s.amp * kern(S.tm - s.t0 - 0.15); st.glow = g; U.uGlowP.value.set(S.pm[0] - foc[0], S.pm[1] - foc[1], S.pm[2] - foc[2]); U.uGlowC.value.set(0.03 * bio * g, 0.15 * bio * g, 0.3 * bio * g);
    U.uTime.value = time; U.uTm.value = S.tm; U.uDepth0.value = depth0; U.uCam.value.copy(cp); U.uLayer.value = st.layer; U.uX.value = st.x;
    const wxz = v => ((v % 628.318) + 628.318) % 628.318; U.uWxz.value.set(wxz(S.p[0] - (S.pm[0] - foc[0])), wxz(S.p[2] - (S.pm[2] - foc[2])));
    dome.position.copy(cp);
    updateBell(); updateChains(cp); updatePoints(); updateRings();
    /* every animal: far ones first; and which side of each bell the camera is on decides whether its arms are drawn before or after it */
    const all = [main, ...mates];
    for (const b of all) { if (b !== main) { use(b); for (let m = 0; m < 3; m++) b.fo[m] = foc[m] - J.off[m]; updateBell(); updateChains(cp); }
      const s = b.J.S, f = b.fo, dx = cp.x - (s.pm[0] - f[0]), dy = cp.y - (s.pm[1] - f[1]), dz = cp.z - (s.pm[2] - f[2]); b.d2 = dx * dx + dy * dy + dz * dz;
      b.below = dx * s.a[0] + dy * s.a[1] + dz * s.a[2] < (JM.tab(JM.TAB.yM, s.qm) + JM.ORIGIN) * s.Ls; }
    use(main); all.sort((p, q) => q.d2 - p.d2);
    for (let i = 0; i < all.length; i++) { const b = all[i], o = i * 10; for (const m of b.bell.m) m.renderOrder = o + m.userData.o; b.manub.renderOrder = o + 2; b.armMesh.renderOrder = o + (b.below ? 5 : 2.5); b.tentMesh.renderOrder = o + (b.below ? 5.5 : 2.6); }
    const px = H / (2 * Math.tan(camera.fov * Math.PI / 360));
    for (const p of [snow, trPts, preyPts, bolPts, rhoPts]) { p.material.uniforms.uPx.value = px; p.material.uniforms.uFocus.value = view.dist; }
    const B = snow.material.uniforms.uBox.value, md = v => ((v % B) + B) % B; snow.material.uniforms.uOff.value.set(md(foc[0]), md(foc[1]), md(foc[2])); snow.material.uniforms.uSnowT.value = (S.tm * 0.0009) % (B * 64);
    renderer.setRenderTarget(post.rt); renderer.clear(); renderer.render(scene, camera);
    post.bright.uniforms.tA.value = post.rt.texture; post.bright.uniforms.uTexel.value.set(1 / W, 1 / H); pass(post.bright, post.down[0]);
    for (let i = 1; i < post.down.length; i++) { post.dn.uniforms.tA.value = post.down[i - 1].texture; post.dn.uniforms.uTexel.value.set(1 / post.down[i - 1].width, 1 / post.down[i - 1].height); pass(post.dn, post.down[i]); }
    let src = post.down[post.down.length - 1]; for (let i = post.up.length - 1; i >= 0; i--) { post.upm.uniforms.tA.value = src.texture; post.upm.uniforms.tB.value = post.down[i].texture; post.upm.uniforms.uTexel.value.set(1 / src.width, 1 / src.height); post.upm.uniforms.uMix.value = 0.92; pass(post.upm, post.up[i]); src = post.up[i]; }
    post.fin.uniforms.tA.value = post.rt.texture; post.fin.uniforms.tB.value = src.texture; post.fin.uniforms.uBloom.value = 0.16; post.fin.uniforms.uMes.value = 1 - sstep(0.12, 0.5, A); pass(post.fin, null);
  }
  /* a point in the body's own frame to a place on the screen */
  const v4 = new T3.Vector3();
  function project(th, r, y, out) { J.bodyPt(th, r, y, tmp, 0); v4.set(tmp[0] - foc[0], tmp[1] - foc[1], tmp[2] - foc[2]).project(camera); const rc = canvas.getBoundingClientRect(); out.x = (v4.x * 0.5 + 0.5) * rc.width; out.y = (-v4.y * 0.5 + 0.5) * rc.height; out.vis = v4.z < 1; return out; }
  function projectW(x, y, z, out) { v4.set(x - foc[0], y - foc[1], z - foc[2]).project(camera); const rc = canvas.getBoundingClientRect(); out.x = (v4.x * 0.5 + 0.5) * rc.width; out.y = (-v4.y * 0.5 + 0.5) * rc.height; out.vis = v4.z < 1; return out; }
  function projectChain(c, k, out) { const o = (c * JM.CN + k) * 3, X = J.X; v4.set(X[o] - foc[0], X[o + 1] - foc[1], X[o + 2] - foc[2]).project(camera); const rc = canvas.getBoundingClientRect(); out.x = (v4.x * 0.5 + 0.5) * rc.width; out.y = (-v4.y * 0.5 + 0.5) * rc.height; out.vis = v4.z < 1; return out; }
  /* where on the bell does a click land? the bell is taken as a sphere through its crown and margin */
  function pick(cx, cy) {
    const rc = canvas.getBoundingClientRect(), nx = (cx - rc.left) / rc.width * 2 - 1, ny = -((cy - rc.top) / rc.height * 2 - 1); v4.set(nx, ny, 0.5).unproject(camera); const o = camera.position, dx = v4.x - o.x, dy = v4.y - o.y, dz = v4.z - o.z, dl = Math.hypot(dx, dy, dz);
    const Ls = S.Ls, rM = JM.tab(JM.TAB.rMax, S.qm) * Ls, hgt = -JM.tab(JM.TAB.yM, S.qm) * Ls, Rs = (rM * rM + hgt * hgt) / (2 * hgt), yc = JM.ORIGIN * Ls - Rs;
    const cxw = S.pm[0] - foc[0] + S.a[0] * yc, cyw = S.pm[1] - foc[1] + S.a[1] * yc, czw = S.pm[2] - foc[2] + S.a[2] * yc, ox = o.x - cxw, oy = o.y - cyw, oz = o.z - czw, ux = dx / dl, uy = dy / dl, uz = dz / dl;
    const b = ox * ux + oy * uy + oz * uz, c = ox * ox + oy * oy + oz * oz - Rs * Rs * 1.1, disc = b * b - c; if (disc < 0) return null; const t = -b - Math.sqrt(disc), hx = ox + ux * t, hy = oy + uy * t, hz = oz + uz * t;
    const along = (hx * S.a[0] + hy * S.a[1] + hz * S.a[2]) / (Rs * 1.05), ang = Math.acos(clamp(along, -1, 1)), amax = Math.asin(clamp(rM / Rs, 0, 1)) * (hgt > Rs ? 1.4 : 1); if (ang > amax * 1.25) return null;
    return { th: Math.atan2(hx * S.e2[0] + hy * S.e2[1] + hz * S.e2[2], hx * S.e1[0] + hy * S.e1[1] + hz * S.e1[2]), s: clamp(ang / amax, 0.02, 1) };
  }
  return { addMate, clearMates, mates, init, frame, view, st, project, projectChain, projectW, pick, setQuality, setJelly, U, get renderer() { return renderer; }, get camera() { return camera; } };
})();
