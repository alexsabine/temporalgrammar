/* The thunderstorm model. No drawing here: it runs the same in the page and in node.
   Settings and their sources are listed in BETS.md, written before this file. */
(function (root) {
'use strict';

function rngFrom(seed) {               // mulberry32
  let a = seed >>> 0;
  const r = function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  r.normal = function () {
    if (spare !== null) { const s = spare; spare = null; return s; }
    let u = 0, v = 0;
    while (u === 0) u = r();
    v = r();
    const m = Math.sqrt(-2 * Math.log(u));
    spare = m * Math.sin(2 * Math.PI * v);
    return m * Math.cos(2 * Math.PI * v);
  };
  return r;
}

function erf(x) {                       // Abramowitz & Stegun 7.1.26, |error| < 1.5e-7
  const s = x < 0 ? -1 : 1; x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const Phi = z => 0.5 * (1 + erf(z / Math.SQRT2));

const K_COULOMB = 8.9875517923e9;
const DEFAULTS = {
  zNeg: 6000, zPos: 9000,               // m
  Iref: 0.8, wref: 10,                  // A, m/s
  wbar: 10, tauW: 40, nu: 2.5,          // m/s, s, m/s
  tauR: 300,                            // s
  Erb0: 2.84e5, densityRatio: 0.455,    // V/m at sea level; at 7.5 km
  sigmaEfrac: 0.08, hSeed: 1.0,         // share of E_rb; seeds per second
  pIC: 0.7, f: 0.45,
  pNextStroke: 0.7, strokeGM: 0.060, strokeLogSd: 0.8, maxStrokes: 15,
  sigma: 0.05,                          // CRR resolution, Fisher radians
  dt: 0.01
};

function makeStorm(seed, opts) {
  const P = Object.assign({}, DEFAULTS, opts || {});
  const rng = rngFrom(seed);
  const half = (P.zPos - P.zNeg) / 2;
  const k = 2 * K_COULOMB / (half * half);         // V/m per coulomb, at the midpoint
  const Erb = P.Erb0 * P.densityRatio;
  const sigE = P.sigmaEfrac * Erb;

  const S = {
    P, rng, k, Erb, sigE,
    t: 0, Q: 0, eta: P.nu * rng.normal(), w: 0, I: 0, E: 0, p: 0, theta: 0,
    occ: null, occasions: [], flashes: [], firstCutDone: false
  };
  const thetaOf = E => { const p = Phi((E - Erb) / sigE); return { p, th: 2 * Math.asin(Math.sqrt(Math.min(1, Math.max(0, p)))) }; };
  function startOccasion() {
    S.occ = { t0: S.t, th0: S.theta, arc: 0, back: 0, diss: 0, thMax: S.theta };
  }
  function refresh() {
    S.E = k * S.Q;
    const o = thetaOf(S.E); S.p = o.p; S.theta = o.th;
  }
  refresh(); startOccasion();

  S.strokes = function () {                  // times (s) of strokes after the first, for a flash to ground
    const out = [0]; let t = 0;
    while (out.length < P.maxStrokes && rng() < P.pNextStroke) {
      t += P.strokeGM * Math.exp(P.strokeLogSd * rng.normal());
      out.push(t);
    }
    return out;
  };

  S.step = function (dt) {
    dt = dt || P.dt;
    const a = Math.exp(-dt / P.tauW);
    S.eta = S.eta * a + P.nu * Math.sqrt(1 - a * a) * rng.normal();
    S.w = Math.max(0, P.wbar + S.eta);
    S.I = P.Iref * (S.w / P.wref) * (S.w / P.wref);
    const Qeq = S.I * P.tauR;
    S.Q = Qeq + (S.Q - Qeq) * Math.exp(-dt / P.tauR);
    const th0 = S.theta;
    refresh();
    S.t += dt;
    const d = S.theta - th0;
    S.occ.arc += Math.abs(d);
    if (d < 0) S.occ.back += -d;
    S.occ.diss += (d / dt) * (d / dt) * dt;
    if (S.theta > S.occ.thMax) S.occ.thMax = S.theta;

    const hz = P.hSeed * S.p;
    if (hz > 0 && rng() < 1 - Math.exp(-hz * dt)) return S.flash();
    return null;
  };

  S.flash = function () {
    const o = S.occ;
    const T = S.t - o.t0;
    const chord = Math.abs(S.theta - o.th0);
    const rec = {
      t: S.t, T, E: S.E, Q: S.Q, p: S.p,
      C: o.arc / P.sigma, Cstar: chord / P.sigma, S: (o.arc - chord) / P.sigma, B: o.back,
      half: chord / Math.PI, diss: o.diss, complete: S.firstCutDone,
      type: rng() < P.pIC ? 'ic' : 'cg'
    };
    if (rec.type === 'cg') rec.strokes = S.strokes();
    if (S.firstCutDone) S.occasions.push(rec);
    S.flashes.push(rec);
    S.firstCutDone = true;
    S.Q *= (1 - P.f);
    refresh();
    startOccasion();
    return rec;
  };

  S.run = function (seconds) { const n = Math.round(seconds / P.dt); for (let i = 0; i < n; i++) S.step(P.dt); return S; };
  return S;
}

/* ---------- Dielectric breakdown model (Niemeyer, Pietronero & Wiesmann 1984) ---------- */

const NB8 = [[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]];

function sor(phi, fixed, W, H, tol, maxSweeps) {
  const om = 1.9;
  for (let s = 0; s < maxSweeps; s++) {
    let maxd = 0;
    for (let y = 0; y < H; y++) {
      const row = y * W;
      for (let x = 0; x < W; x++) {
        const i = row + x;
        if (fixed[i]) continue;
        const l = x > 0 ? phi[i - 1] : phi[i + 1];          // insulating sides: mirror
        const r = x < W - 1 ? phi[i + 1] : phi[i - 1];
        const u = y > 0 ? phi[i - W] : phi[i + W];
        const d = y < H - 1 ? phi[i + W] : phi[i - W];
        const nv = phi[i] + om * (0.25 * (l + r + u + d) - phi[i]);
        const dd = Math.abs(nv - phi[i]);
        if (dd > maxd) maxd = dd;
        phi[i] = nv;
      }
    }
    if (maxd < tol) return s + 1;
  }
  return maxSweeps;
}

/* Plane-to-ground leader. Grid W x H cells, row 0 is the top (in cloud), row H-1 is the ground (phi = 1).
   Returns nodes {x, y, parent, depth}, contact index, and the main channel (root .. contact). */
function growLeader(seed, opts) {
  const o = Object.assign({ W: 100, H: 101, eta: 2, strike: 3, tol: 1e-4, maxSweeps: 400, x0: null, maxCells: 4000 }, opts || {});
  const rng = rngFrom(seed);
  const W = o.W, H = o.H, N = W * H;
  const phi = new Float64Array(N), fixed = new Uint8Array(N), inCh = new Int32Array(N).fill(-1);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) phi[y * W + x] = y / (H - 1);
  for (let x = 0; x < W; x++) { fixed[(H - 1) * W + x] = 1; phi[(H - 1) * W + x] = 1; }
  const nodes = [];
  const add = (x, y, parent) => {
    const i = y * W + x;
    const depth = parent < 0 ? 0 : nodes[parent].depth + 1;
    nodes.push({ x, y, parent, depth });
    inCh[i] = nodes.length - 1; fixed[i] = 1; phi[i] = 0;
    return nodes.length - 1;
  };
  const x0 = o.x0 == null ? Math.floor(W / 2) : o.x0;
  add(x0, 0, -1);
  sor(phi, fixed, W, H, o.tol, o.maxSweeps);
  let contact = -1, sweeps = 0;
  while (nodes.length < o.maxCells) {
    // candidates: empty neighbours of the channel
    const cand = [], par = [], wt = [];
    let tot = 0;
    for (let n = 0; n < nodes.length; n++) {
      const nd = nodes[n];
      for (const [dx, dy] of NB8) {
        const x = nd.x + dx, y = nd.y + dy;
        if (x < 0 || x >= W || y < 0 || y >= H - 1) continue;
        const i = y * W + x;
        if (fixed[i]) continue;
        const v = Math.pow(Math.max(phi[i], 0), o.eta);
        cand.push(i); par.push(n); wt.push(v); tot += v;
      }
    }
    if (tot <= 0) break;
    let r = rng() * tot, k = 0;
    while (k < cand.length - 1 && r > wt[k]) { r -= wt[k]; k++; }
    const i = cand[k];
    const id = add(i % W, (i / W) | 0, par[k]);
    if (nodes[id].y >= H - 1 - o.strike) {             // within striking distance: upward leader meets it
      let cur = id, x = nodes[id].x;
      for (let y = nodes[id].y + 1; y < H; y++) {
        x = Math.max(0, Math.min(W - 1, x + (rng() < 0.5 ? (rng() < 0.5 ? -1 : 1) : 0)));
        nodes.push({ x, y, parent: cur, depth: nodes[cur].depth + 1, upward: true });
        cur = nodes.length - 1;
      }
      contact = cur;
      break;
    }
    sweeps += sor(phi, fixed, W, H, o.tol, o.maxSweeps);
  }
  const main = [];
  for (let c = contact; c >= 0; c = nodes[c].parent) main.push(c);
  main.reverse();
  return { nodes, contact, main, W, H, sweeps };
}

/* Radial check: seed at the centre, circle of radius R at potential 1. */
function growRadial(seed, opts) {
  const o = Object.assign({ R: 50, eta: 1, cells: 1200, tol: 1e-4, maxSweeps: 600 }, opts || {});
  const rng = rngFrom(seed);
  const W = 2 * o.R + 1, H = W, N = W * H, c = o.R;
  const phi = new Float64Array(N), fixed = new Uint8Array(N);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const r = Math.hypot(x - c, y - c), i = y * W + x;
    if (r >= o.R) { fixed[i] = 1; phi[i] = 1; } else phi[i] = Math.log(Math.max(r, 0.5) / 0.5) / Math.log(o.R / 0.5);
  }
  const pts = [[c, c]]; fixed[c * W + c] = 1; phi[c * W + c] = 0;
  sor(phi, fixed, W, H, o.tol, o.maxSweeps);
  while (pts.length < o.cells) {
    const cand = new Map(); let tot = 0;
    for (const [px, py] of pts) for (const [dx, dy] of NB8) {
      const x = px + dx, y = py + dy, i = y * W + x;
      if (fixed[i] || cand.has(i)) continue;
      const v = Math.pow(Math.max(phi[i], 0), o.eta); cand.set(i, v); tot += v;
    }
    if (tot <= 0) break;
    let r = rng() * tot, pick = -1;
    for (const [i, v] of cand) { pick = i; if ((r -= v) <= 0) break; }
    const x = pick % W, y = (pick / W) | 0;
    pts.push([x, y]); fixed[pick] = 1; phi[pick] = 0;
    if (Math.hypot(x - c, y - c) > o.R - 4) break;
    sor(phi, fixed, W, H, o.tol, o.maxSweeps);
  }
  return pts;
}

function boxDimension(pts, sizes) {
  sizes = sizes || [1, 2, 4, 8, 16];
  const xs = [], ys = [];
  for (const s of sizes) {
    const set = new Set();
    for (const [x, y] of pts) set.add(Math.floor(x / s) + ',' + Math.floor(y / s));
    xs.push(Math.log(1 / s)); ys.push(Math.log(set.size));
  }
  const n = xs.length, mx = xs.reduce((a, b) => a + b) / n, my = ys.reduce((a, b) => a + b) / n;
  let sxy = 0, sxx = 0;
  for (let i = 0; i < n; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) ** 2; }
  return sxy / sxx;
}

/* ---------- Thunder ---------- */
function soundSpeed(Tc) { return 331.3 * Math.sqrt(1 + Tc / 273.15); }
/* segments: array of [ [x,y,z], [x,y,z] ] in metres, listener at L. Returns arrivals (s) of segment midpoints. */
function thunderArrivals(segments, L, c) {
  const arr = [];
  for (const [a, b] of segments) {
    const m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
    const r = Math.hypot(m[0] - L[0], m[1] - L[1], m[2] - L[2]);
    arr.push({ r, t: r / c, len: Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) });
  }
  let rmin = Infinity, rmax = 0;
  for (const s of arr) { if (s.r < rmin) rmin = s.r; if (s.r > rmax) rmax = s.r; }
  return { arr, onset: rmin / c, duration: (rmax - rmin) / c, rmin, rmax };
}

const api = { rngFrom, Phi, makeStorm, growLeader, growRadial, boxDimension, soundSpeed, thunderArrivals, DEFAULTS,
  CELL: 50, STEP_TIME: 250e-6 };
if (typeof module !== 'undefined' && module.exports) module.exports = api;
root.Thunder = api;
})(typeof window !== 'undefined' ? window : globalThis);
