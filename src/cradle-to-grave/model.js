/* MODEL: Cradle to Grave. Pure calculation, no drawing, no DOM. Runs under Node (see test_model.js).
   Three things are worked out here and nowhere else:
   1. the track (a curve in space built from straight runs, turns, climbs and one loop) and the carriage's motion along it;
   2. the timing rule (a count that builds along each station, a cut at a fixed threshold, and what is rebuilt after the cut);
   3. the heart rate that sets the tempo. */
(function (root) {
'use strict';
const PI = Math.PI, TAU = 2 * PI, G = 9.81, DS = 0.5;
const OMEGA = 1 / PI, CSTAR = PI, SIGMA = 1, GAZE = .1, FORKM = 2.3;      /* settings of the timing rule: threshold a half-turn, resolution one radian */
const clamp = (v, a, b) => Math.min(b, Math.max(a, v)), lerp = (a, b, t) => a + (b - a) * t;
const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

/* ── the stations. age in years (negative: before birth). phi: the colour a station leaves, by choice (given, left, right). ── */
const ST = [
  { id: 'queue',     title: 'The Queue',          age: [-1, -1],     phi: [[.81, .56, .53]] },
  { id: 'source',    title: 'The Source',         age: [-1, -.75],   phi: [[.04, .04, .06]] },
  { id: 'womb',      title: 'The Womb',           age: [-.75, 0],    phi: [[.78, .22, .16]] },
  { id: 'birth',     title: 'The Door',           age: [0, 0],       phi: [[.95, .86, .70]] },
  { id: 'held',      title: 'Held',               age: [0, 1],       phi: [[.88, .66, .42], [.93, .56, .30], [.56, .70, .86]], choice: ['Reach', 'Rest'] },
  { id: 'play',      title: 'Made and Found',     age: [1, 5],       phi: [[.90, .74, .22], [.90, .74, .22], [.90, .74, .22]], choice: ['Made', 'Found'] },
  { id: 'compasses', title: 'The Compasses',      age: [5, 12],      phi: [[.30, .42, .62], [.20, .30, .55], [.55, .45, .75]], choice: ['Measure', 'Wonder'] },
  { id: 'forge',     title: 'The Forge',          age: [12, 20],     phi: [[.92, .38, .10], [.96, .30, .06], [.94, .88, .74]], choice: ['Tyger', 'Lamb'] },
  { id: 'other',     title: 'The Other',          age: [20, 35],     phi: [[.81, .46, .50], [.62, .22, .30], [.94, .62, .58]], choice: ['Bind', 'Kiss'] },
  { id: 'weight',    title: 'The Weight',         age: [35, 60],     phi: [[.05, .48, .44], [.04, .34, .32], [.36, .68, .60]], choice: ['Hold on', 'Let go'] },
  { id: 'evening',   title: 'Evening',            age: [60, 85],     phi: [[.72, .50, .26]] },
  { id: 'death',     title: 'The Door Again',     age: [85, 86],     phi: [[.86, .84, .92]] }
];
const NST = ST.length;

/* ── the track: a turtle that walks forward in half-metre steps. yaw turns it, pitch tips it, and a pitch that runs through 360° is a loop. ── */
function buildTrack() {
  const P = [], M = [];                                 /* positions and per-sample notes */
  let x = 0, y = 0, z = 0, yaw = 0, pit = 0, st = 0, cur = { mode: 'drive', v: 2 };
  const station = (i, o) => { st = i; cur = Object.assign({ mode: 'drive', v: 2 }, o); };
  const set = o => { cur = Object.assign({}, cur, o); };
  /* advance len metres while turning `right` degrees and pitching `up` degrees; the turning rate rises and falls smoothly unless o.hard */
  function seg(len, right, up, o) {
    o = o || {}; const n = Math.max(1, Math.round(len / DS)), ds = len / n, dy = -(right || 0) * PI / 180, dp = (up || 0) * PI / 180;
    const r0x = -Math.cos(yaw), r0z = Math.sin(yaw), side = o.side || 0;
    for (let i = 0; i < n; i++) {
      const f = (i + .5) / n, w = o.hard ? 1 : 1 - Math.cos(TAU * f);
      yaw += dy * w / n; pit += dp * w / n;
      const cp = Math.cos(pit);
      x += Math.sin(yaw) * cp * ds + r0x * side * w / n; y += Math.sin(pit) * ds; z += Math.cos(yaw) * cp * ds + r0z * side * w / n;
      P.push(x, y, z);
      M.push({ st, yaw, pit, mode: cur.mode, v: cur.v, flat: !!cur.flat, loop: !!o.loop, tag: cur.tag || '', kyaw: dy * w / len, ds });
    }
  }
  const F = (len, o) => seg(len, 0, 0, o);

  station(0, { v: 1.2 });               F(24);
  station(1, { v: 1.5 });               F(46);
  station(2, { v: .42 });               seg(30, 100, 0);
  station(3, { mode: 'pulse', v: 3 });  seg(16, 0, 28); F(52); seg(16, 0, -28);
  station(4, { v: 2.2 });               F(6);
    set({ mode: 'free' });              seg(22, 0, -52); F(18); seg(34, 0, 52);
    set({ mode: 'drive', v: 4, tag: 'catch' }); F(30);
    set({ v: 4, tag: 'mirror' });       seg(150, 215, 0);
    set({ v: 3.6, tag: 'peek' });       seg(60, -35, 0); F(26);
  station(5, { v: 5.6 });               seg(60, -70, 0);
    seg(12, 0, 13); seg(24, 0, -26); seg(12, 0, 13);
    seg(70, 80, 0); seg(12, 0, 13); seg(24, 0, -26); seg(12, 0, 13);
    seg(50, -40, 0); F(30);
  station(6, { v: 4, flat: true });     F(40); seg(11, 90, 0, { hard: 1 }); F(34); seg(11, -90, 0, { hard: 1 }); F(34);
    set({ v: 3.9, tag: 'lift' });       seg(14, 0, 32); F(80); seg(14, 0, -32);
    set({ mode: 'hold', v: 1.2, tag: 'summit' }); F(16);
  station(7, { mode: 'free' });         seg(26, 0, -62); F(16); seg(64, 0, 62); F(14);
    set({ tag: 'loop' });               seg(128, 0, 360, { side: -11, loop: 1 });
    set({ tag: '' });                   F(14); seg(14, 0, -6); seg(210, 330, 0); seg(14, 0, 6); seg(20, 0, 20); seg(48, 0, -38); seg(24, 0, 18);
    seg(64, -120, 0);
    set({ mode: 'drive', v: 6, tag: 'brake' }); F(44);
  station(8, { v: 6.4 });               seg(90, 60, 0); seg(120, -100, 5); seg(96, 44, -5); F(54);
  station(9, { v: 5 });               seg(12, 0, 7); seg(250, -360, 0); seg(12, 0, -7);
    set({ v: 3, tag: 'plateau' });      F(64);
  station(10, { mode: 'free' });        seg(24, 0, -5.5); seg(170, 90, 0); seg(170, -90, 0); seg(24, 0, 5.5);
    set({ mode: 'drive', v: 3, tag: 'brake' }); F(30);
  station(11, { mode: 'fade', v: 3 });  seg(18, 0, -8); F(28); seg(18, 0, 8);

  const N = M.length, tr = { N, DS, pos: new Float32Array(P), tan: new Float32Array(N * 3), up: new Float32Array(N * 3), rt: new Float32Array(N * 3),
    st: new Uint8Array(N), meta: M, s0: new Float32Array(NST + 1), bank: new Float32Array(N) };
  for (let i = 0; i < N; i++) { tr.st[i] = M[i].st; }
  for (let k = 0, i = 0; k <= NST; k++) { while (i < N && M[i].st < k) i++; tr.s0[k] = i * DS; }
  tr.length = N * DS;
  const setFrames = () => { for (let i = 0; i < N; i++) { const m = M[i], cy = Math.cos(m.yaw), sy = Math.sin(m.yaw), cp = Math.cos(m.pit), sp = Math.sin(m.pit);
    const T = [sy * cp, sp, cy * cp], U = [-sy * sp, cp, -cy * sp], R = [T[1] * U[2] - T[2] * U[1], T[2] * U[0] - T[0] * U[2], T[0] * U[1] - T[1] * U[0]];
    const c = Math.cos(tr.bank[i]), s = Math.sin(tr.bank[i]);
    for (let k = 0; k < 3; k++) { tr.tan[i * 3 + k] = T[k]; tr.up[i * 3 + k] = U[k] * c + R[k] * s; tr.rt[i * 3 + k] = R[k] * c - U[k] * s; } } };
  setFrames();
  /* design speed for banking: one pass of the physics with nobody aboard */
  const vd = new Float32Array(N); { const r = newRide(tr, { quiet: true }); let guard = 0; r.go();
    while (r.s < tr.length - 1 && guard++ < 4e5) { r.step(1 / 60); const i = Math.min(N - 1, Math.floor(r.s / DS)); vd[i] = Math.max(vd[i], Math.abs(r.v)); }
    for (let i = 1; i < N; i++) if (!vd[i]) vd[i] = vd[i - 1]; }
  for (let i = 0; i < N; i++) { const m = M[i]; tr.bank[i] = (m.flat || m.loop) ? 0 : clamp(Math.atan(-vd[i] * vd[i] * m.kyaw * Math.cos(m.pit) / G), -1.25, 1.25); }
  for (let pass = 0; pass < 3; pass++) { const b = Float32Array.from(tr.bank); for (let i = 0; i < N; i++) { let a = 0, c = 0; for (let k = -16; k <= 16; k++) { const j = i + k; if (j >= 0 && j < N) { a += b[j]; c++; } } tr.bank[i] = a / c; } }
  setFrames();
  tr.vd = vd;
  return tr;
}
/* the place and frame at arc length s (metres), written into o = {p,t,u,r} */
function frame(tr, s, o) { const f = clamp(s / tr.DS - .5, 0, tr.N - 1.001), i = Math.floor(f), a = f - i, j = i + 1; o = o || {}; if (!o.p) { o.p = [0, 0, 0]; o.t = [0, 0, 0]; o.u = [0, 0, 0]; o.r = [0, 0, 0]; }
  for (let k = 0; k < 3; k++) { o.p[k] = lerp(tr.pos[i * 3 + k], tr.pos[j * 3 + k], a); o.t[k] = lerp(tr.tan[i * 3 + k], tr.tan[j * 3 + k], a); o.u[k] = lerp(tr.up[i * 3 + k], tr.up[j * 3 + k], a); o.r[k] = lerp(tr.rt[i * 3 + k], tr.rt[j * 3 + k], a); }
  for (const v of [o.t, o.u, o.r]) { const l = Math.hypot(v[0], v[1], v[2]) || 1; v[0] /= l; v[1] /= l; v[2] /= l; } o.i = i; return o; }

/* ── what is rebuilt after a cut: each finished station j leaves phi_j; its weight is recency × salience,
      w_j = q^(n−j) · exp(S_j · Ω). The inherited past (m0) counts as the oldest. Returns the weights (summing to 1) and the weighted mean. ── */
function regenerate(occ, m0, q) {
  const n = occ.length - 1, lw = [(n + 1) * Math.log(Math.max(q, 1e-9))]; for (let j = 0; j <= n; j++) lw.push((n - j) * Math.log(Math.max(q, 1e-9)) + occ[j].S * OMEGA);
  const mx = Math.max.apply(null, lw); let Z = 0; const w = lw.map(l => { const e = Math.exp(l - mx); Z += e; return e; }).map(e => e / Z);
  const m = [0, 0, 0]; for (let k = 0; k < 3; k++) { m[k] = w[0] * m0[k]; for (let j = 0; j <= n; j++) m[k] += w[j + 1] * occ[j].phi[k]; }
  return { w, m };
}

/* ── resting heart rate by age, beats a minute. Before birth: the fetal rate. Typical values; see About for sources. ── */
const HR_TABLE = [[-.62, 110], [-.55, 170], [-.3, 150], [0, 140], [.08, 145], [1, 120], [2, 110], [5, 95], [10, 84], [14, 76], [20, 70], [60, 68], [85, 66]];
function restHR(age) { if (age < HR_TABLE[0][0]) return 0; for (let i = 1; i < HR_TABLE.length; i++) if (age <= HR_TABLE[i][0]) { const a = HR_TABLE[i - 1], b = HR_TABLE[i]; return lerp(a[1], b[1], (age - a[0]) / (b[0] - a[0])); } return 66; }
const maxHR = age => age < 0 ? 180 : 208 - .7 * age;       /* Tanaka, Monahan and Seals 2001, for adults; used here from birth as a ceiling */

/* ── one ride ── */
function newRide(tr, o) {
  o = o || {}; const q = o.q !== undefined ? o.q : .6, m0 = o.m0 || [.81, .56, .53];
  const R = { tr, q, m0, t: 0, s: 0, v: 0, going: false, done: false, st: 0, u: 0, age: -1,
    C: 0, short: 0, Snow: 0, occ: [], regen: regenerate([], m0, q), events: [],
    hr: 0, beat: 0, beats: 0, arousal: 0, g: 1, glat: 0, holdT: 0, held: false, choice: 0, choices: new Int8Array(NST), given: new Uint8Array(NST), fork: 0,
    input: { gazeRate: 0, lean: 0 }, mass: o.mass || 1, drag: o.drag !== undefined ? o.drag : 1 };
  const fr = { p: [0, 0, 0], t: [0, 0, 0], u: [0, 0, 0], r: [0, 0, 0] }; let forkPrev = 0, pulseT = 0;
  R.go = () => { R.going = true; };
  R.choicePoint = st => ST[st].choice ? lerp(tr.s0[st], tr.s0[st + 1], st === 6 ? .36 : st === 7 ? .30 : st === 9 ? .86 : .62) : -1;
  R.step = function (dt) {
    if (!R.going || R.done) { R.t += dt; heart(dt); return; }
    const i = Math.min(tr.N - 1, Math.floor(R.s / DS)), m = tr.meta[i]; frame(tr, R.s, fr);
    const ag = -G * fr.t[1]; let a;
    const servo = (vt, up, dn) => clamp(3 * (vt - R.v), -(dn || 5), up || 3);
    if (m.mode === 'free') a = ag - .0011 * R.drag * R.v * Math.abs(R.v) - .012 * G * Math.sign(R.v);
    else if (m.mode === 'pulse') { pulseT += dt; const u = (R.s - tr.s0[3]) / (tr.s0[4] - tr.s0[3]), per = lerp(8, 3.4, u), ph = (pulseT % per) / per; R.squeeze = Math.pow(Math.max(0, Math.sin(PI * ph)), 2); a = servo(.25 + m.v * R.squeeze * lerp(.7, 1.5, u), 2.5, 4); }
    else if (m.mode === 'hold') { if (!R.held) { R.holdT += dt; a = servo(R.holdT < 1.5 ? m.v : 0, 2, 3); if (R.holdT > 15) R.held = true; } else a = servo(m.v, 1.2, 3); }
    else if (m.mode === 'fade') { const u = (R.s - tr.s0[11]) / (tr.s0[12] - tr.s0[11]); a = servo(lerp(m.v, .35, sstep(.1, .95, u)), 2, 3); }
    else a = servo(m.v, 3, m.tag === 'brake' || m.tag === 'catch' ? 9 : 5);
    R.v += a * dt; const ds = R.v * dt; R.s += ds; R.t += dt;
    if (o.quiet) { if (R.s >= tr.length - 1) R.done = true; return; }
    /* what the body feels: along-track and across-track load, in g. The curvature comes from how the tangent turns. */
    const f1 = frame(tr, R.s - .5), f2 = frame(tr, R.s + .5), kx = f2.t[0] - f1.t[0], ky = f2.t[1] - f1.t[1], kz = f2.t[2] - f1.t[2]; frame(tr, R.s, fr);
    const an = [kx * R.v * R.v, ky * R.v * R.v + G, kz * R.v * R.v];
    R.g = (an[0] * fr.u[0] + an[1] * fr.u[1] + an[2] * fr.u[2]) / G; R.glat = (an[0] * fr.r[0] + an[1] * fr.r[1] + an[2] * fr.r[2]) / G; R.along = a / G;
    /* the count: the length of the path taken, in a space of three things. Phase runs a half-turn per station; looking about and
       moving sideways at a fork are the other two. The shortest way to the cut is straight through, a half-turn. */
    const L = tr.s0[R.st + 1] - tr.s0[R.st], dth = PI * ds / L, dpsi = (R.input.gazeRate || 0) * dt, dlat = PI * Math.abs(R.fork - forkPrev) * FORKM / L; forkPrev = R.fork;
    R.C += Math.hypot(dth, GAZE * dpsi, dlat) / SIGMA; R.short += dth; R.Snow = Math.max(0, R.C - R.short);
    R.u = clamp((R.s - tr.s0[R.st]) / L, 0, 1); R.age = lerp(ST[R.st].age[0], ST[R.st].age[1], R.u);
    /* the fork: a lean before the point is a choice; with no lean, the route is given */
    const cp = R.choicePoint(R.st);
    if (cp > 0) { const part = cp - 26;                              /* where the rails part */
      if (R.s < part) { if (R.input.lean) R.choice = R.input.lean; }
      else if (!R.choices[R.st]) { if (!R.choice) { R.choice = (R.occ.length % 2) ? 1 : -1; R.given[R.st] = 1; } R.choices[R.st] = R.choice; R.events.push({ type: 'choice', st: R.st, choice: R.choice, given: !!R.given[R.st] }); }
      R.fork = sstep(part, cp - 4, R.s) * (1 - sstep(cp + 8, cp + 40, R.s)) * R.choices[R.st]; } else R.fork = 0;
    /* the cut: first arrival at the far side of the station */
    if (R.s >= tr.s0[R.st + 1]) { const S = Math.max(0, R.C - CSTAR), c = R.choices[R.st], spec = ST[R.st];
      const phi = spec.phi[c === 0 ? 0 : (c < 0 ? 1 : 2)] || spec.phi[0];
      R.occ.push({ st: R.st, S, C: R.C, phi, choice: c, given: !!R.given[R.st], t: R.t }); R.regen = regenerate(R.occ, m0, q);
      R.events.push({ type: 'cut', st: R.st, S, C: R.C, w: R.regen.w, m: R.regen.m });
      R.C = 0; R.short = 0; R.Snow = 0; R.choice = 0; R.u = 0; R.st++; if (R.st >= NST) { R.st = NST - 1; R.u = 1; R.done = true; R.v = 0; R.events.push({ type: 'end' }); } }
    heart(dt);
  };
  function heart(dt) {
    const rest = R.done ? 0 : restHR(R.age), mx = maxHR(R.age);
    const want = clamp((Math.abs(R.g - 1) * .5 + Math.abs(R.glat) * .5 + Math.abs(R.v) / 30), 0, 1); R.arousal += (want - R.arousal) * Math.min(1, dt / (want > R.arousal ? 2.5 : 9));
    let target = rest ? Math.min(mx, rest + R.arousal * (mx - rest) * .55) : 0;
    if (R.st === 11 && !R.done) target *= 1 - sstep(.25, .97, R.u);                 /* the last station: the heart slows and stops */
    if (target < 18) target = 0;
    R.hr += (target - R.hr) * Math.min(1, dt / .8); if (target === 0 && R.hr < 20) R.hr = 0;
    if (R.hr > 0) { R.beat += R.hr / 60 * dt; if (R.beat >= 1) { R.beat -= 1; R.beats++; } }
  }
  R.quiet = !!o.quiet;
  return R;
}
const API = { ST, NST, OMEGA, CSTAR, SIGMA, GAZE, G, buildTrack, frame, newRide, regenerate, restHR, maxHR, rng, clamp, lerp, sstep };
if (typeof module !== 'undefined' && module.exports) module.exports = API; else root.RIDE = API;
})(typeof window !== 'undefined' ? window : globalThis);
