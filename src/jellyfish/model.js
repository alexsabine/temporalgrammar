/* The mauve stinger, Pelagia noctiluca: the model. No drawing in this file.
   Units are SI unless a name says otherwise. Carbon is in milligrams. */
const JM = (function () {
  'use strict';
  const TAU = 6.283185307179586, PI = Math.PI;
  const clamp = (x, a, b) => x < a ? a : x > b ? b : x;
  const lerp = (a, b, t) => a + (b - a) * t;
  const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
  function rng32(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

  /* ---------------- settings and constants ---------------- */
  const P = {
    rho: 1027, nu: 1.05e-6,
    lat: 43.4, doy: 196,                       /* Ligurian Sea, mid July */
    Kd: [0.378, 0.0726, 0.0325],               /* Jerlov IB, 650 / 550 / 475 nm, per metre */
    Tdeep: 13.2, Tsurf: 24.0, zTherm: 35, wTherm: 9,
    sal: 38.25,
    f0: 1.1, Tf0: 18,                          /* pulses per second at 18 C */
    vMNN: 0.7,                                 /* motor nerve net conduction, m/s */
    vDNN: 0.15,                                /* diffuse nerve net, m/s */
    twitch: 0.15,                              /* s of drive per motor volley */
    w0: TAU * 1.25, zeta: 1.0, Fm: 2.05,       /* bell as a driven, damped spring (mesoglea recoil) */
    lag: 0.11,                                 /* s by which the margin trails the bell's crown */
    recov: 0.3,                                /* share of the recovery stroke's impulse that is lost */
    kRecap: 0.55,                              /* passive energy recapture, share of stopping-ring impulse returned */
    sink: 2.5e-4,                              /* excess density / density */
    Kturn: 2.0, gAmp: 0.32, gPace: 0.25,
    preyC: 0.04,                              /* mg C per prey item, a mixed catch of copepods and larger things */
    pCatch: 0.12,
    assim: 0.85, kDig: Math.LN2 / (1.3 * 3600),/* gut half-time 1.3 h: a copepod is gone in about 4 h */
    resp20: 0.034, respExp: 0.93, Q10: 2.25,   /* share of body carbon respired per day at 20 C */
    growMax: 0.04,                             /* per day */
    isoHi: 0.3, isoLo: 0.004,                  /* lux: the band of light the medusa keeps to */
    BOX: 1.5, NPREY: 3600, NTR: 1400, TRBOX: 0.62
  };
  const NSEC = 16, NRHO = 8, HN = 64, HDT = 1 / 120;
  const NPF = 40, SMAX = 1.12, PHI0 = 1.30, DA = 0.22, DB = 0.66;
  const NTENT = 8, NARM = 4, TN = 22, AN = 20, NCH = NTENT + NARM, CN = 22;

  /* ---------------- the bell's shape ----------------
     A meridian is drawn by its tangent angle phi(s), s being arc length from the crown (0) to the margin (1).
     Contraction q bends the bell inward, mostly near the margin; arc length is kept. */
  function phiOf(s, q) { return PHI0 * (0.70 * s + 0.30 * s * s) + q * (DA * s + DB * s * s * s); }
  function thick(s, q) { const e = Math.max(0, 1 - s); return (0.21 * Math.pow(e, 0.8) * (1 - 0.30 * s) + 0.016 * (1 - sstep(0.93, SMAX, s))) * (1 + 0.22 * q); }
  function bellColumn(qs, o) {
    const ds = SMAX / (NPF - 1); let r = 0, y = 0, ph = phiOf(0, qs[0]);
    for (let i = 0; i < NPF; i++) {
      const s = i * ds;
      if (i) { const p1 = phiOf(s, qs[i]), pm = 0.5 * (ph + p1); r += Math.cos(pm) * ds; y -= Math.sin(pm) * ds; ph = p1; }
      const t = thick(s, qs[i]);
      o.r[i] = r; o.y[i] = y; o.ph[i] = ph; o.rs[i] = Math.max(0, r - Math.sin(ph) * t); o.ys[i] = y - Math.cos(ph) * t;
    }
  }
  function mkCol() { return { r: new Float32Array(NPF), y: new Float32Array(NPF), ph: new Float32Array(NPF), rs: new Float32Array(NPF), ys: new Float32Array(NPF) }; }
  /* tables against q, in units of arc length */
  const NQ = 46, Q0 = -0.3, Q1 = 1.5, TAB = { V: new Float32Array(NQ), rM: new Float32Array(NQ), yM: new Float32Array(NQ), rMax: new Float32Array(NQ), rT: new Float32Array(NQ), yT: new Float32Array(NQ), y0s: new Float32Array(NQ) };
  (function () {
    const c = mkCol(), qs = new Float32Array(NPF), ds = SMAX / (NPF - 1), i1 = Math.round(1 / ds), iT = Math.round(0.965 / ds);
    for (let k = 0; k < NQ; k++) {
      const q = Q0 + (Q1 - Q0) * k / (NQ - 1); qs.fill(q); bellColumn(qs, c);
      let V = 0, rmax = 0;
      for (let i = 0; i < i1; i++) { const rm = 0.5 * (c.rs[i] + c.rs[i + 1]); V += PI * rm * rm * (c.ys[i] - c.ys[i + 1]); }
      for (let i = 0; i <= i1; i++) rmax = Math.max(rmax, c.r[i]);
      TAB.V[k] = V; TAB.rM[k] = c.r[i1]; TAB.yM[k] = c.y[i1]; TAB.rMax[k] = rmax; TAB.rT[k] = c.r[iT]; TAB.yT[k] = c.y[iT]; TAB.y0s[k] = c.ys[0];
    }
  })();
  function tab(T, q) { const x = clamp((q - Q0) / (Q1 - Q0), 0, 1) * (NQ - 1), i = Math.min(NQ - 2, x | 0), f = x - i; return T[i] + (T[i + 1] - T[i]) * f; }
  function dtab(T, q) { const x = clamp((q - Q0) / (Q1 - Q0), 0, 0.9999) * (NQ - 1), i = Math.min(NQ - 2, x | 0); return (T[i + 1] - T[i]) * (NQ - 1) / (Q1 - Q0); }
  const R_REST = tab(TAB.rMax, 0);          /* bell radius over arc length, at rest */
  const ORIGIN = 0.42;                       /* the body's origin sits this far (arc lengths) below the crown */

  /* ---------------- the sea ---------------- */
  function sunElevation(hour, doy, lat) {
    const dec = -23.44 * Math.cos(TAU * (doy + 10) / 365) * PI / 180, H = (hour - 12) * 15 * PI / 180, la = lat * PI / 180;
    return Math.asin(Math.sin(la) * Math.sin(dec) + Math.cos(la) * Math.cos(dec) * Math.cos(H));
  }
  function sunAzimuth(hour, doy, lat) {
    const dec = -23.44 * Math.cos(TAU * (doy + 10) / 365) * PI / 180, la = lat * PI / 180, el = sunElevation(hour, doy, lat);
    let az = Math.acos(clamp((Math.sin(dec) - Math.sin(el) * Math.sin(la)) / (Math.cos(el) * Math.cos(la) + 1e-9), -1, 1)); if (hour > 12) az = TAU - az; return az;
  }
  const TW = [[0, 2.6], [-6, 0.53], [-12, -2.1], [-18, -3.2]];
  function surfaceLux(el, moon) {
    const d = el * 180 / PI; let sun;
    if (d >= 0) sun = 400 + 1.2e5 * Math.pow(Math.sin(el), 1.25);
    else if (d <= -18) sun = Math.pow(10, -3.2);
    else { let k = 0; while (d < TW[k + 1][0]) k++; const f = (d - TW[k][0]) / (TW[k + 1][0] - TW[k][0]); sun = Math.pow(10, lerp(TW[k][1], TW[k + 1][1], f)); }
    const night = 0.0015 + 0.25 * moon * Math.pow(Math.max(0, Math.sin(-el)), 0.7);
    return { sun, night, total: sun + night };
  }
  const WB = [0.25, 0.45, 0.30];
  function lightAt(z, lux0, turb) { z = Math.max(0, z); return lux0 * (WB[0] * Math.exp(-P.Kd[0] * turb * z) + WB[1] * Math.exp(-P.Kd[1] * turb * z) + WB[2] * Math.exp(-P.Kd[2] * turb * z)); }
  function tempAt(z, set) { return P.Tdeep + (P.Tsurf + set.dT - P.Tdeep) / (1 + Math.exp((z - P.zTherm) / P.wTherm)); }
  function salAt(z, set) { return P.sal + set.dS + 0.25 * z / (z + 120); }
  function o2At(z) { return 100 + 18 * Math.exp(-Math.pow((z - 32) / 22, 2)) - 26 * (1 - Math.exp(-z / 260)); }
  function dayness(el) { return sstep(-6, 6, el * 180 / PI); }
  function preyAt(z, el, set) {
    const g = (c, w) => Math.exp(-Math.pow((z - c) / w, 2)), zm = lerp(24, 400, dayness(el));
    return set.prey * (22 + 800 * (0.34 * g(78, 34) + 0.66 * g(zm, lerp(26, 95, dayness(el))))) * sstep(0, 3, z);
  }

  /* complete elliptic integrals by the arithmetic-geometric mean */
  function ellipKE(m, out) {
    let a = 1, b = Math.sqrt(1 - m), c2 = m, sum = 0.5 * c2, pw = 0.5;
    for (let i = 0; i < 6; i++) { const an = 0.5 * (a + b), c = 0.5 * (a - b); b = Math.sqrt(a * b); a = an; pw *= 2; sum += pw * c * c; if (c < 1e-8) break; }
    out[0] = PI / (2 * a); out[1] = out[0] * (1 - sum);
  }

  /* ---------------- the animal ---------------- */
  function make(opts) {
    opts = opts || {};
    const R = rng32(opts.seed || 7), gauss = () => { let u = 0; while (u < 1e-9) u = R(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * R()); };
    const set = { dT: 0, dS: 0, prey: 1, turb: 1, moon: 0.85, hold: false, flow: 0 };
    const S = {
      set, tm: 0, te: 0, hour0: opts.hour === undefined ? 20.2 : opts.hour, hour: 0, day: 0,
      p: [0, -(opts.depth === undefined ? 16 : opts.depth), 0], pm: [0, 0, 0], v: [0, 0, 0],
      a: [0.25, 0.94, 0.2], e1: [1, 0, 0], e2: [0, 0, 1],
      D: opts.D || 0.072, Ls: 0, alive: true, deadFor: 0,
      /* nerves and muscle */
      pace: new Float32Array(NRHO), paceW: new Float32Array(NRHO), leader: -1, lastFire: -9, period: 1, fired: [], pulses: 0,
      tArr: new Float32Array(NSEC).fill(1e9), tOff: new Float32Array(NSEC).fill(-1), act: new Float32Array(NSEC), amp: new Float32Array(NSEC).fill(1),
      q: new Float32Array(NSEC), qd: new Float32Array(NSEC), hist: new Float32Array(NSEC * HN), hAt: 0, hAcc: 0,
      qm: 0, qmd: 0, wave: { t0: -9, th: 0 }, dnn: [],
      /* water */
      rings: [], gamAcc: 0, gamRec: 0, wasUp: false, gStop: 0,
      thrust: 0, thrustRow: 0, thrustRecap: 0, thrustJet: 0, drag: 0, speed: 0, Re: 0, um: 0,
      /* physiology (carbon, mg) */
      Cs: 0, Rv: 0, G: 0, pouch: new Float32Array(NSEC), resp: 0, ingest: 0, assimRate: 0, growth: 0,
      health: 1, arousal: 0, hunger: 0.5, ext: 0.8, lum: 1, dark: 1, lumGate: 0, stims: [], mucus: 0,
      eaten: 0, caught: 0, bolus: [], egest: 0,
      T: 0, sal: 0, o2: 0, lux: 0, lux0: 0, sunEl: 0, sunAz: 0, preyDens: 0, drive: [0, 1, 0], bias: [0, 0, 0], dv: 0, wander: R() * TAU,
      stress: { temp: 0, salt: 0, food: 0, o2: 0 },
      /* cycle statistics */
      cyc: { dist: 0, work: 0, t0: 0, speed: 0, cot: 0, froude: 0, n: 0, useful: 0, coast: 0, coastShare: 0, T: 1, stride: 0 },
      ev: []
    };
    for (let i = 0; i < NRHO; i++) { S.paceW[i] = 0.80 + 0.16 * R(); S.pace[i] = R(); }
    /* size */
    function wetOf(D) { const c = D * 100; return 0.13 * c * c * c; }                 /* g wet mass from diameter (calibrated to 288 g at 13 cm) */
    function carbonOf(D) { return 6.8 * wetOf(D); }                                   /* mg C, carbon is 0.68 % of wet mass */
    S.Cs = 0.8 * carbonOf(S.D); S.Rv = 0.2 * carbonOf(S.D) * (opts.cond === undefined ? 0.85 : opts.cond); S.G = 0.3 * 0.04 * carbonOf(S.D);
    function resize() { S.D = Math.cbrt(S.Cs / (0.8 * 6.8 * 0.13)) / 100; S.Ls = S.D / (2 * R_REST); }
    resize();
    const env = { el: 0 };

    /* chains: eight tentacles and four oral arms, in the frame of still water */
    const X = new Float32Array(NCH * CN * 3), Xp = new Float32Array(NCH * CN * 3), segL = new Float32Array(NCH), root = new Float32Array(NCH * 3);
    const chN = i => i < NTENT ? TN : AN;
    function bodyPt(th, r, y, out, o) { const c = Math.cos(th) * r, s = Math.sin(th) * r, a = S.a, e1 = S.e1, e2 = S.e2; out[o] = S.pm[0] + a[0] * y + e1[0] * c + e2[0] * s; out[o + 1] = S.pm[1] + a[1] * y + e1[1] * c + e2[1] * s; out[o + 2] = S.pm[2] + a[2] * y + e1[2] * c + e2[2] * s; }
    function qSec(j, delay) { const x = clamp(delay / HDT, 0, HN - 2), k = x | 0, f = x - k, a = (S.hAt - 1 - k + 2 * HN) % HN, b = (a - 1 + HN) % HN; return S.hist[j * HN + a] * (1 - f) + S.hist[j * HN + b] * f; }
    function qAt(th, delay) { /* periodic Catmull-Rom across the sixteen sectors */
      const x = ((th / TAU) % 1 + 1) % 1 * NSEC, j = Math.floor(x), f = x - j, q0 = qSec((j + NSEC - 1) % NSEC, delay), q1 = qSec(j % NSEC, delay), q2 = qSec((j + 1) % NSEC, delay), q3 = qSec((j + 2) % NSEC, delay);
      return 0.5 * ((2 * q1) + (-q0 + q2) * f + (2 * q0 - 5 * q1 + 4 * q2 - q3) * f * f + (-q0 + 3 * q1 - 3 * q2 + q3) * f * f * f);
    }
    function actAt(th) { const x = ((th / TAU) % 1 + 1) % 1 * NSEC, j = Math.floor(x), f = x - j; return S.act[j % NSEC] * (1 - f) + S.act[(j + 1) % NSEC] * f; }
    function rootOf(i, out, o) {
      if (i < NTENT) { const th = (i + 0.5) * TAU / NTENT, q = qAt(th, P.lag * 0.93); bodyPt(th, tab(TAB.rT, q) * S.Ls, (tab(TAB.yT, q) + ORIGIN) * S.Ls, out, o); }
      else { const th = (i - NTENT + 0.5) * TAU / NARM; bodyPt(th, 0.07 * S.Ls, (tab(TAB.y0s, S.qm) + ORIGIN - 0.50) * S.Ls, out, o); }
    }
    function initChains() {
      for (let i = 0; i < NCH; i++) { rootOf(i, root, i * 3); const n = chN(i), L = (i < NTENT ? 2.8 * S.ext : 2.1) * S.D / (n - 1); segL[i] = L;
        for (let k = 0; k < CN; k++) { const o = (i * CN + k) * 3; X[o] = root[i * 3] - S.a[0] * L * k + (R() - 0.5) * 1e-3; X[o + 1] = root[i * 3 + 1] - S.a[1] * L * k; X[o + 2] = root[i * 3 + 2] - S.a[2] * L * k + (R() - 0.5) * 1e-3; Xp[o] = X[o]; Xp[o + 1] = X[o + 1]; Xp[o + 2] = X[o + 2]; } }
    }
    const KE = [0, 0], uw = [0, 0, 0], ua = [0, 0, 0], ub = [0, 0, 0], off = (opts && opts.off) || [0, 0, 0];
    /* slow eddies in the water, a setting: a few long waves of sideways flow, each across its own direction of travel, so no water piles up */
    const EDD = [[2.1, 0.5, 1.2, 0.6, 0.21, 1], [-1.9, 1.1, -3.6, 1.7, 0.16, 0.8], [4.4, -0.9, 3.3, 3.1, 0.3, 0.55], [-6.8, 2.6, 8.2, 4.4, 0.42, 0.3], [9.5, 1.5, -11.2, 0.9, 0.55, 0.2]].map(m => {
      const k = [m[0], m[1], m[2]], e = Math.abs(m[1]) > 2 ? [1, 0, 0] : [0, 1, 0]; let d = [k[1] * e[2] - k[2] * e[1], k[2] * e[0] - k[0] * e[2], k[0] * e[1] - k[1] * e[0]]; const n = Math.hypot(d[0], d[1], d[2]); return { k, d: [d[0] / n, d[1] / n, d[2] / n], ph: m[3], om: m[4], a: m[5] }; });
    function amb(x, y, z, out) {
      let ux = 0, uy = 0, uz = 0; const f = set.flow;
      if (f > 0) { x += off[0]; y += off[1]; z += off[2]; for (let i = 0; i < EDD.length; i++) { const m = EDD[i], s = Math.sin(m.k[0] * x + m.k[1] * y + m.k[2] * z + m.om * S.tm + m.ph) * m.a * 0.016 * f; ux += m.d[0] * s; uy += m.d[1] * s * 0.5; uz += m.d[2] * s; } }
      out[0] = ux; out[1] = uy; out[2] = uz;
    }
    function ringVel(x, y, z, out) {
      let ux = 0, uy = 0, uz = 0;
      for (let k = 0; k < S.rings.length; k++) {
        const g = S.rings[k], dx = x - g.x, dy = y - g.y, dz = z - g.z, zc = dx * g.nx + dy * g.ny + dz * g.nz;
        let rx = dx - zc * g.nx, ry = dy - zc * g.ny, rz = dz - zc * g.nz; const rho = Math.sqrt(rx * rx + ry * ry + rz * rz);
        const d2 = rho * rho + zc * zc; if (d2 > 36 * g.R * g.R) continue;
        const A = (g.R + rho) * (g.R + rho) + zc * zc, B = (g.R - rho) * (g.R - rho) + zc * zc + g.c * g.c, m = Math.min(0.999999, 4 * g.R * rho / (A + g.c * g.c));
        ellipKE(m, KE); const sA = Math.sqrt(A), k0 = g.G / (TAU * sA);
        const uzc = k0 * (KE[0] + (g.R * g.R - rho * rho - zc * zc) / B * KE[1]);
        const ur = rho > 1e-6 ? -k0 * zc / rho * (KE[0] - (g.R * g.R + rho * rho + zc * zc) / B * KE[1]) : 0;
        if (rho > 1e-6) { rx /= rho; ry /= rho; rz /= rho; }
        ux += uzc * g.nx + ur * rx; uy += uzc * g.ny + ur * ry; uz += uzc * g.nz + ur * rz;
      }
      out[0] = ux; out[1] = uy; out[2] = uz;
    }
    function stepChains(h) {
      const bc = [0, 0, 0]; bodyPt(0, 0, (ORIGIN - 0.36) * S.Ls, bc, 0); const br = tab(TAB.rMax, S.qm) * S.Ls * 0.98, kdA = 1 - Math.exp(-h / 0.22), kdT = 1 - Math.exp(-h / 0.5);
      for (let i = 0; i < NCH; i++) {
        const n = chN(i), tent = i < NTENT, want = (tent ? 2.8 * S.ext : 2.1) * S.D / (n - 1); segL[i] += (want - segL[i]) * (1 - Math.exp(-h / 2.5));
        rootOf(i, root, i * 3); const o0 = i * CN * 3; X[o0] = root[i * 3]; X[o0 + 1] = root[i * 3 + 1]; X[o0 + 2] = root[i * 3 + 2];
        const sinkV = tent ? 0.0035 : 0.0022, th = tent ? (i + 0.5) * TAU / NTENT : (i - NTENT + 0.5) * TAU / NARM, cs = Math.cos(th), sn = Math.sin(th);
        for (let k = 1; k < n; k++) {
          const o = o0 + k * 3; let vx = (X[o] - Xp[o]) / h, vy = (X[o + 1] - Xp[o + 1]) / h, vz = (X[o + 2] - Xp[o + 2]) / h;
          ringVel(X[o], X[o + 1], X[o + 2], uw);
          /* a thread does not follow every eddy: it feels the wake softened, and never faster than a gentle current */
          { const lim = tent ? 0.012 : 0.02, g = tent ? 0.4 : 0.7, m = Math.hypot(uw[0], uw[1], uw[2]) * g, f = m > lim ? g * lim / m : g; uw[0] *= f; uw[1] *= f; uw[2] *= f; }
          const kd = tent ? kdT : kdA; amb(X[o], X[o + 1], X[o + 2], ua); uw[0] += ua[0]; uw[1] += ua[1]; uw[2] += ua[2];
          /* a little stiffness near the root holds the arms and tentacles to their own compass point */
          const st = (tent ? 0.012 : 0.02) * Math.exp(-k / (tent ? 3 : 5)), ox = (S.e1[0] * cs + S.e2[0] * sn) * (tent ? 0.5 : 0.25) - S.a[0], oy = (S.e1[1] * cs + S.e2[1] * sn) * (tent ? 0.5 : 0.25) - S.a[1], oz = (S.e1[2] * cs + S.e2[2] * sn) * (tent ? 0.5 : 0.25) - S.a[2];
          vx += (uw[0] + ox * st - vx) * kd; vy += (uw[1] - sinkV + oy * st - vy) * kd; vz += (uw[2] + oz * st - vz) * kd;
          Xp[o] = X[o]; Xp[o + 1] = X[o + 1]; Xp[o + 2] = X[o + 2]; X[o] += vx * h; X[o + 1] += vy * h; X[o + 2] += vz * h;
        }
        { const b = tent ? 0.025 : 0.02; for (let k = 1; k < n - 1; k++) { const o = o0 + k * 3; for (let c = 0; c < 3; c++) X[o + c] += b * (0.5 * (X[o - 3 + c] + X[o + 3 + c]) - X[o + c]); } } /* bending stiffness: kinks ease out */
        for (let k = 1; k < n; k++) { /* follow the leader: each node keeps its distance from the one before */
          const o = o0 + k * 3, b = o - 3; let dx = X[o] - X[b], dy = X[o + 1] - X[b + 1], dz = X[o + 2] - X[b + 2]; const d = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1e-9, f = segL[i] / d;
          X[o] = X[b] + dx * f; X[o + 1] = X[b + 1] + dy * f; X[o + 2] = X[b + 2] + dz * f;
          if (k > 1) { dx = X[o] - bc[0]; dy = X[o + 1] - bc[1]; dz = X[o + 2] - bc[2]; const dd = Math.sqrt(dx * dx + dy * dy + dz * dz); if (dd < br && dd > 1e-6) { const g = br / dd; X[o] = bc[0] + dx * g; X[o + 1] = bc[1] + dy * g; X[o + 2] = bc[2] + dz * g; } }
        }
      }
    }

    /* prey and drifting particles */
    const lite = !!(opts && opts.lite), NPY = lite ? 0 : P.NPREY, NTRC = lite ? 0 : P.NTR;   /* a companion in a swarm is drawn and swims, but its food is not counted */
    const prey = { n: NPY, x: new Float32Array(NPY), y: new Float32Array(NPY), z: new Float32Array(NPY), vx: new Float32Array(NPY), vy: new Float32Array(NPY), vz: new Float32Array(NPY), on: new Uint8Array(NPY), hop: new Float32Array(NPY), active: 0 };
    const tr = { n: NTRC, x: new Float32Array(NTRC), y: new Float32Array(NTRC), z: new Float32Array(NTRC), ux: new Float32Array(NTRC), uy: new Float32Array(NTRC), uz: new Float32Array(NTRC), sp: new Float32Array(NTRC), glow: new Float32Array(NTRC), sink: new Float32Array(NTRC) };
    function seedParticles() {
      for (let i = 0; i < prey.n; i++) { prey.x[i] = S.pm[0] + (R() - 0.5) * P.BOX; prey.y[i] = S.pm[1] + (R() - 0.5) * P.BOX; prey.z[i] = S.pm[2] + (R() - 0.5) * P.BOX; prey.on[i] = 0; prey.hop[i] = R() * 3; }
      for (let i = 0; i < tr.n; i++) { tr.x[i] = (R() - 0.5) * P.TRBOX; tr.y[i] = (R() - 0.5) * P.TRBOX; tr.z[i] = (R() - 0.5) * P.TRBOX; tr.sink[i] = 0.0003 + 0.0011 * R(); }
    }
    function poisson(l) { if (l > 30) return Math.max(0, Math.round(l + Math.sqrt(l) * gauss())); const L = Math.exp(-l); let k = 0, p = 1; do { k++; p *= R(); } while (p > L); return k - 1; }
    const feedPatch = { t: 0 };
    function stepPrey(dtm, W) {
      const B = P.BOX, hb = B / 2, want = Math.min(prey.n, Math.round((S.preyDens * (1 + 5 * sstep(0, 1, feedPatch.t))) * B * B * B)); feedPatch.t = Math.max(0, feedPatch.t - dtm * W / 240);
      prey.active = want; /* contacts are counted along the real-time path; in time-lapse each contact stands for W of them */
      const sx = S.v[0] * dtm, sy = S.v[1] * dtm, sz = S.v[2] * dtm, sweep = Math.sqrt(sx * sx + sy * sy + sz * sz);
      const reach = (2.5 * S.D + 0.02), reach2 = (reach + sweep) * (reach + sweep), full = S.G >= gutMax() || !S.alive;
      for (let i = 0; i < prey.n; i++) {
        if (i >= want) { prey.on[i] = 0; continue; }
        if (!prey.on[i]) { prey.on[i] = 1; prey.x[i] = S.pm[0] + (R() - 0.5) * B; prey.y[i] = S.pm[1] + (R() - 0.5) * B; prey.z[i] = S.pm[2] + (R() - 0.5) * B; }
        /* cruise and hop */
        prey.hop[i] -= dtm; if (prey.hop[i] < 0) { prey.hop[i] = 0.4 + 2.6 * R(); const s = 0.004 + 0.01 * R(), a = R() * TAU, u = R() * 2 - 1, c = Math.sqrt(1 - u * u); prey.vx[i] = s * c * Math.cos(a); prey.vy[i] = s * u + 0.001; prey.vz[i] = s * c * Math.sin(a); }
        const k = Math.exp(-dtm / 0.35); prey.vx[i] *= k; prey.vy[i] *= k; prey.vz[i] *= k;
        let rx = prey.x[i] - S.pm[0], ry = prey.y[i] - S.pm[1], rz = prey.z[i] - S.pm[2]; const d2 = rx * rx + ry * ry + rz * rz;
        let ax = 0, ay = 0, az = 0;
        if (d2 < 0.09) { ringVel(prey.x[i], prey.y[i], prey.z[i], uw); ax = uw[0]; ay = uw[1]; az = uw[2]; }
        if (set.flow > 0) { amb(prey.x[i], prey.y[i], prey.z[i], ua); ax += ua[0]; ay += ua[1]; az += ua[2]; }
        prey.x[i] += (prey.vx[i] + ax) * dtm; prey.y[i] += (prey.vy[i] + ay) * dtm; prey.z[i] += (prey.vz[i] + az) * dtm;
        /* capture: the path of this animal past the tentacles and arms during the step */
        if (!full && d2 < reach2) {
          rx = prey.x[i] - S.pm[0]; ry = prey.y[i] - S.pm[1]; rz = prey.z[i] - S.pm[2];
          const L2 = sweep * sweep; let hit = -1, hk = 0;
          for (let c = 0; c < NCH && hit < 0; c++) { const n = chN(c), rc = c < NTENT ? 0.003 : 0.005, o0 = c * CN * 3;
            for (let kk = 1; kk < n; kk++) { const o = o0 + kk * 3, nx = X[o] - S.pm[0] - rx, ny = X[o + 1] - S.pm[1] - ry, nz = X[o + 2] - S.pm[2] - rz;
              /* the prey moves by -sweep relative to the node: distance from node to that segment */
              let t = L2 > 1e-12 ? (nx * sx + ny * sy + nz * sz) / L2 : 0; t = clamp(t, 0, 1); const ex = nx - sx * t, ey = ny - sy * t, ez = nz - sz * t;
              if (ex * ex + ey * ey + ez * ez < rc * rc) { hit = c; hk = kk; break; } } }
          if (hit >= 0) {
            S.ev.push({ type: 'sting', chain: hit, node: hk });
            const pc = P.pCatch * (hit < NTENT ? 0.6 + 0.4 * S.ext : 1), got = W <= 1 ? (R() < pc ? 1 : 0) : poisson(pc * W);
            if (got > 0 && S.bolus.length < 40) { S.bolus.push({ c: hit, u: hk, stage: hit < NTENT ? 0 : 2, C: P.preyC * (0.5 + R()) * got, n: got, w: 0 }); S.caught += got; S.dnn.push({ t0: S.tm, chain: hit, node: hk }); if (S.dnn.length > 6) S.dnn.shift(); S.ev.push({ type: 'catch', chain: hit, node: hk }); prey.on[i] = 0; continue; }
            else { const s = 0.25; prey.vx[i] = (R() - 0.5) * s; prey.vy[i] = (R() - 0.5) * s; prey.vz[i] = (R() - 0.5) * s; prey.hop[i] = 0.5; } /* an escape jump */
          }
        }
        /* wrap about the medusa */
        if (prey.x[i] - S.pm[0] > hb) { prey.x[i] -= B; } else if (prey.x[i] - S.pm[0] < -hb) { prey.x[i] += B; }
        if (prey.y[i] - S.pm[1] > hb) { prey.y[i] -= B; } else if (prey.y[i] - S.pm[1] < -hb) { prey.y[i] += B; }
        if (prey.z[i] - S.pm[2] > hb) { prey.z[i] -= B; } else if (prey.z[i] - S.pm[2] < -hb) { prey.z[i] += B; }
      }
    }
    function stepTracers(dtm, W) {
      const B = P.TRBOX, hb = B / 2, sx = S.v[0] * dtm, sy = S.v[1] * dtm, sz = S.v[2] * dtm, night = S.lumGate;
      amb(S.pm[0], S.pm[1], S.pm[2], ub);
      for (let i = 0; i < tr.n; i++) { /* held relative to the medusa */
        ringVel(S.pm[0] + tr.x[i], S.pm[1] + tr.y[i], S.pm[2] + tr.z[i], uw); const sp = Math.sqrt(uw[0] * uw[0] + uw[1] * uw[1] + uw[2] * uw[2]);
        tr.sp[i] += (sp - tr.sp[i]) * 0.3; tr.ux[i] = uw[0]; tr.uy[i] = uw[1]; tr.uz[i] = uw[2]; tr.glow[i] = Math.max(tr.glow[i] * Math.exp(-dtm / 0.35), (i % 5 === 0 && sp > 0.03) ? night * Math.min(1, (sp - 0.03) * 30) : 0);
        if (set.flow > 0) { amb(S.pm[0] + tr.x[i], S.pm[1] + tr.y[i], S.pm[2] + tr.z[i], ua); tr.x[i] += (ua[0] - ub[0]) * dtm; tr.y[i] += (ua[1] - ub[1]) * dtm; tr.z[i] += (ua[2] - ub[2]) * dtm; }
        tr.x[i] += uw[0] * dtm - sx; tr.y[i] += (uw[1] - tr.sink[i]) * dtm - sy; tr.z[i] += uw[2] * dtm - sz;
        if (tr.x[i] > hb) tr.x[i] -= B; else if (tr.x[i] < -hb) tr.x[i] += B; if (tr.y[i] > hb) tr.y[i] -= B; else if (tr.y[i] < -hb) tr.y[i] += B; if (tr.z[i] > hb) tr.z[i] -= B; else if (tr.z[i] < -hb) tr.z[i] += B;
      }
    }

    function gutMax() { return 0.04 * (S.Cs + S.Rv); }
    function fTemp(T) { return clamp((T - 6) / (P.Tf0 - 6), 0, 1.3) * sstep(7.5, 11.5, T) * (1 - 0.75 * sstep(26, 30.5, T)); }

    /* what the animal is trying to do: keep to its band of light, find food, stay off the surface */
    function behave(dte) {
      const z = -S.p[1], L = Math.max(1e-9, S.lux), hungry = S.hunger;
      let dv = 0;
      const hi = P.isoHi * (1 + 3 * hungry * hungry), lo = P.isoLo;
      if (L > hi) dv = -clamp(Math.log10(L / hi) * 0.9, 0, 1); else if (L < lo) dv = clamp(Math.log10(lo / L) * 0.9, 0, 1);
      else dv = 0.16 + 0.55 * (0.5 - Math.log(L / lo) / Math.log(hi / lo));   /* inside the band: settle near its middle, and make up for sinking */
      if (S.T > 26.5) dv = Math.min(dv, -0.6 * sstep(26.5, 28.5, S.T));
      if (z < 3.5) dv = Math.min(dv, -sstep(3.5, 1.0, z));
      if (z > 480) dv = Math.max(dv, sstep(480, 520, z));
      /* a setting: stay near the top and rise and fall gently, as animals met by divers in daylight do */
      if (set.hold) dv = clamp(0.1 + (z - (4.8 + 1.4 * Math.sin(S.tm * TAU / 420))) / 1.5, -0.8, 0.8);
      S.dv = dv;
      S.wander += gauss() * Math.sqrt(Math.min(dte, 60)) * 0.045;
      const hz = Math.sqrt(Math.max(0, 1 - dv * dv)) * 0.9 + 0.1, d = S.drive; d[0] = Math.cos(S.wander) * hz + S.bias[0]; d[1] = dv + S.bias[1]; d[2] = Math.sin(S.wander) * hz + S.bias[2];
      const n = Math.hypot(d[0], d[1], d[2]) || 1; d[0] /= n; d[1] /= n; d[2] /= n;
    }

    function physiology(dte) {
      const z = -S.p[1]; S.hour = (S.hour0 + S.te / 3600) % 24; S.day = Math.floor((S.hour0 + S.te / 3600) / 24);
      env.el = S.sunEl = sunElevation(S.hour, P.doy, P.lat); S.sunAz = sunAzimuth(S.hour, P.doy, P.lat);
      const sl = surfaceLux(env.el, set.moon); S.lux0 = sl.total; S.lux = lightAt(z, sl.total, set.turb);
      S.T = tempAt(z, set); S.sal = salAt(z, set); S.o2 = o2At(z); S.preyDens = preyAt(z, env.el, set);
      const Ct = S.Cs + S.Rv, day = dte / 86400, Cnom = carbonOf(S.D), cond = S.Rv / (0.2 * Cnom);
      if (!S.alive) { S.deadFor += dte; S.resp = 0; S.assimRate = 0; return; }
      /* gut: first-order digestion, a fixed share assimilated */
      const fd = Math.pow(P.Q10, (S.T - 20) / 10), dig = S.G * (1 - Math.exp(-P.kDig * Math.min(fd, 1.6) * dte)); S.G -= dig; S.egest += dig * (1 - P.assim);
      S.assimRate = dte > 0 ? dig * P.assim / day : 0;                                            /* mg C per day */
      /* respiration: mass to the 0.93, Q10 2.25, more when pulsing hard */
      const actv = clamp(S.period > 0 ? (1 / S.period) / P.f0 : 0, 0, 2.2);
      S.resp = P.resp20 * Ct * Math.pow(Ct / 300, P.respExp - 1) * fd * (0.72 + 0.28 * actv);       /* mg C per day */
      S.Rv += dig * P.assim - S.resp * day;
      /* growth from surplus, shrinkage from want */
      S.growth = 0;
      if (cond > 1) { const g = P.growMax * Math.min(1, cond - 1) * fTemp(S.T) * S.Cs * day; S.Cs += g; S.Rv -= g / 0.75; S.growth = g / day; }
      if (S.Rv < 0) { S.Cs += S.Rv; S.growth = S.Rv / day; S.Rv = 0; }
      if (cond < 0.5) { const c = 0.05 * (0.5 - cond) / 0.5 * S.Cs * day; S.Cs -= c; S.Rv += c * 0.9; S.growth -= c / day; }
      resize();
      /* the sixteen gastric pouches fill from the stomach and empty into the tissue */
      const cs = clamp(S.G / gutMax(), 0, 1.2), mix = 1 - Math.exp(-dte / 900), ab = Math.exp(-dte / 5400);
      for (let j = 0; j < NSEC; j++) S.pouch[j] = (S.pouch[j] + (cs - S.pouch[j]) * mix * (0.7 + 0.3 * Math.sin(j * 2.4 + 1))) * ab + 0;
      S.hunger = clamp(1 - 0.6 * cs - 0.4 * clamp(cond, 0, 1), 0, 1) ;
      /* stress and health */
      const st = S.stress; st.temp = sstep(27, 31, S.T) + sstep(10.5, 7, S.T); st.salt = sstep(39.5, 43, S.sal) + sstep(33, 27, S.sal); st.food = sstep(0.2, 0, cond); st.o2 = sstep(40, 15, S.o2);
      const load = st.temp + st.salt + 0.6 * st.food + st.o2;
      S.health = clamp(S.health + (load > 0.05 ? -load / (2.5 * 86400) : (1 - S.health) / (1.5 * 86400)) * dte + (S.Cs < 0.12 * carbonOf(0.072) ? -dte / 43200 : 0), 0, 1);
      if (S.health <= 0) { S.alive = false; S.ev.push({ type: 'death' }); }
      /* luminescence: only at night, only dark-adapted, and it tires */
      S.dark += ((S.lux < 1 ? 1 : 0) - S.dark) * (1 - Math.exp(-dte / (S.lux < 1 ? 480 : 120)));
      S.lumGate = (1 - dayness(env.el)) * S.dark; S.lum += (1 - S.lum) * (1 - Math.exp(-dte / 1500));
      S.mucus *= Math.exp(-dte / 2400);
      S.arousal *= Math.exp(-dte / 25);
      const wantExt = S.arousal > 0.3 ? 0.35 : 0.55 + 0.45 * S.hunger; S.ext += (wantExt - S.ext) * (1 - Math.exp(-dte / 20));
      /* food on its way to the mouth */
      S.ingest *= Math.exp(-dte / 1800);
      for (let i = S.bolus.length - 1; i >= 0; i--) { const b = S.bolus[i];
        if (b.stage === 0) { b.u -= dte * TN / 70; if (b.u <= 0.6) { b.stage = 1; b.w = 0; b.from = b.c; b.c = NTENT + (Math.floor(((b.c + 0.5) / NTENT) * NARM) % NARM); b.u = AN * 0.45; } }
        else if (b.stage === 1) { b.w += dte / 25; if (b.w >= 1) b.stage = 2; }
        else { b.u -= dte * AN / 150; if (b.u <= 0) { if (S.G < gutMax()) { S.G += b.C; S.eaten += b.n; S.ingest += b.C / 1800 * 86400; S.ev.push({ type: 'swallow' }); S.bolus.splice(i, 1); } else b.u = 0; } }
      }
      behave(dte);
    }

    /* one mechanical sub-step */
    function mech(h, W) {
      const t = S.tm, alive = S.alive;
      /* steering: the error between where the crown points and where the animal wants to go, in the body's own frame */
      const a = S.a, d = S.drive, dot = d[0] * a[0] + d[1] * a[1] + d[2] * a[2]; let ex = d[0] - dot * a[0], ey = d[1] - dot * a[1], ez = d[2] - dot * a[2];
      let mag = Math.hypot(ex, ey, ez); if (dot < 0) mag = 1; mag = clamp(mag * 1.4, 0, 1);
      const b1 = ex * S.e1[0] + ey * S.e1[1] + ez * S.e1[2], b2 = ex * S.e2[0] + ey * S.e2[1] + ez * S.e2[2], psi = Math.atan2(b2, b1);
      /* eight pacemakers race; the first to fire sets off the motor net and resets the rest (Horridge 1959) */
      const f = alive ? P.f0 * fTemp(S.T) * Math.pow(0.072 / S.D, 0.45) * (0.82 + 0.22 * S.hunger + 0.9 * S.arousal) * (1 - 0.15 * sstep(1, 1000, S.lux)) * (0.35 + 0.65 * S.health) : 0;
      S.fNow = f;
      let fire = -1;
      for (let i = 0; i < NRHO; i++) { const th = i * TAU / NRHO; S.pace[i] += h * f * S.paceW[i] * (1 + P.gPace * mag * Math.cos(th - psi)) * 1.06 + 0.035 * Math.sqrt(h) * gauss() * (f > 0 ? 1 : 0); if (S.pace[i] >= 1 && fire < 0) fire = i; }
      if (fire >= 0 && t - S.lastFire > 0.28) {
        S.period = lerp(S.period, t - S.lastFire, S.lastFire < 0 ? 1 : 0.5); if (S.period > 6) S.period = 6; S.lastFire = t; S.leader = fire; S.pulses++; S.fired.push({ t, i: fire }); if (S.fired.length > 80) S.fired.shift();
        const th0 = fire * TAU / NRHO, rm = tab(TAB.rM, S.qm) * S.Ls; S.wave.t0 = t; S.wave.th = th0;
        for (let i = 0; i < NRHO; i++) S.pace[i] = 0.04 * R();
        for (let j = 0; j < NSEC; j++) { const thj = j * TAU / NSEC; let dth = Math.abs(thj - th0) % TAU; if (dth > PI) dth = TAU - dth; S.tArr[j] = t + dth * rm / P.vMNN; S.amp[j] = 1 - P.gAmp * mag * Math.cos(thj - psi); }
        S.ev.push({ type: 'pulse', leader: fire });
      } else if (fire >= 0) S.pace[fire] = 0.9;
      /* muscle: a volley switches the coronal muscle on for one twitch; the bell is a damped spring it pulls against */
      let qm = 0, qmd = 0, sx = 0, sy = 0;
      for (let j = 0; j < NSEC; j++) {
        if (t >= S.tArr[j]) { S.tOff[j] = S.tArr[j] + P.twitch; S.tArr[j] = 1e9; }
        const g = t < S.tOff[j] ? 1 : 0; S.act[j] += (g - S.act[j]) * (1 - Math.exp(-h / (g ? 0.04 : 0.11)));
        const l = (j + NSEC - 1) % NSEC, r = (j + 1) % NSEC, acc = P.w0 * P.w0 * (P.Fm * S.amp[j] * S.act[j] - S.q[j]) - 2 * P.zeta * P.w0 * S.qd[j] + 60 * (S.q[l] + S.q[r] - 2 * S.q[j]);
        S.qd[j] += acc * h;
      }
      for (let j = 0; j < NSEC; j++) { S.q[j] += S.qd[j] * h; qm += S.q[j]; qmd += S.qd[j]; const up = Math.max(0, S.qd[j]), th = j * TAU / NSEC; sx += up * Math.cos(th); sy += up * Math.sin(th); }
      qm /= NSEC; qmd /= NSEC; S.qm = qm; S.qmd = qmd;
      S.hAcc += h; while (S.hAcc >= HDT) { S.hAcc -= HDT; for (let j = 0; j < NSEC; j++) S.hist[j * HN + S.hAt] = S.q[j]; S.hAt = (S.hAt + 1) % HN; }
      /* water: the margin sweeps, sheds circulation at half the square of its speed, and the ring's impulse is the thrust */
      const Ls = S.Ls, rM = tab(TAB.rM, qm) * Ls, rMax = tab(TAB.rMax, qm) * Ls, hgt = -tab(TAB.yM, qm) * Ls;
      const um = Math.hypot(dtab(TAB.rM, qm), dtab(TAB.yM, qm)) * Ls * qmd; S.um = um;
      const dG = 0.5 * um * um, Aring = PI * rM * rM, Trow = P.rho * Aring * dG;
      const dV = dtab(TAB.V, qm) * Ls * Ls * Ls * qmd; S.thrustJet = P.rho / Aring * dV * dV * (dV < 0 ? 1 : -1);    /* Daniel's jet estimate, for comparison only */
      let T = 0;
      if (qmd > 0) { T = Trow; S.gamAcc += dG * h; S.wasUp = true; }
      else { T = -P.recov * Trow; S.gamRec += dG * h;
        if (S.wasUp) { S.wasUp = false; /* the power stroke is over: its starting ring leaves the margin */
          if (S.gamAcc > 1e-6) { const yM = (tab(TAB.yM, qm) + ORIGIN) * Ls; S.rings.push({ x: S.pm[0] + a[0] * (yM - 0.15 * Ls), y: S.pm[1] + a[1] * (yM - 0.15 * Ls), z: S.pm[2] + a[2] * (yM - 0.15 * Ls), nx: -a[0], ny: -a[1], nz: -a[2], R: rM * 1.05, G: S.gamAcc, G0: S.gamAcc, c: 0.16 * rM, age: 0, stop: false }); if (S.rings.length > 7) S.rings.shift(); }
          S.gamAcc = 0; S.gamRec = 0; S.stopRing = null; closeCycle(); } }
      /* the stopping ring forms under the bell as it refills, and pushes on the subumbrella (Gemmell et al. 2013) */
      if (qmd <= 0 && S.gamRec > 2e-6) {
        if (!S.stopRing) { S.stopRing = { x: 0, y: 0, z: 0, nx: 0, ny: 0, nz: 0, R: rM * 0.8, G: 0, G0: 0, c: 0.2 * rM, age: 0, stop: true }; S.rings.push(S.stopRing); }
        const g = S.stopRing, yS = (tab(TAB.yM, qm) + ORIGIN + 0.18) * Ls; g.x = S.pm[0] + a[0] * yS; g.y = S.pm[1] + a[1] * yS; g.z = S.pm[2] + a[2] * yS; g.nx = a[0]; g.ny = a[1]; g.nz = a[2]; g.R = rM * 0.78; g.G = Math.max(g.G, S.gamRec); g.G0 = g.G;
      }
      let Trec = 0; if (S.stopRing) { const g = S.stopRing; Trec = P.kRecap * P.rho * PI * g.R * g.R * g.G / 0.9 * Math.exp(-g.age / 0.9); }
      if (!alive) { T = 0; Trec = 0; }
      S.thrustRow = T; S.thrustRecap = Trec; S.thrust = T + Trec;
      /* the body: thrust along the crown, drag against the motion, a little weight */
      const m = wetOf(S.D) / 1000, alpha = lamb(hgt, rMax), sp = Math.hypot(S.v[0], S.v[1], S.v[2]), Re = sp * 2 * rMax / P.nu, Cd = 24 / Math.pow(Math.max(Re, 1), 0.7) + 0.42, Sx = PI * rMax * rMax;
      const kD = 0.5 * P.rho * Cd * Sx * sp, me = m * (1 + alpha), gw = 9.81 * P.sink * (alive ? 1 : 3) * m;
      S.drag = kD * sp; S.Re = Re; S.speed = sp; S.alpha = alpha;
      for (let k = 0; k < 3; k++) { const F = S.thrust * a[k] - (k === 1 ? gw : 0); S.v[k] = (S.v[k] + F / me * h) / (1 + kD / me * h); }
      if (-S.p[1] < 0.35 && S.v[1] > 0) S.v[1] *= 0.8;
      amb(S.pm[0], S.pm[1], S.pm[2], ub);   /* the eddies carry the animal, its wake and everything near it */
      for (let k = 0; k < 3; k++) { S.p[k] += S.v[k] * h * W; S.pm[k] += (S.v[k] + ub[k]) * h; }
      if (set.flow > 0) for (const g of S.rings) { amb(g.x, g.y, g.z, ua); g.x += ua[0] * h; g.y += ua[1] * h; g.z += ua[2] * h; }
      if (S.p[1] > -0.3) S.p[1] = -0.3;
      S.cyc.dist += (S.v[0] * a[0] + S.v[1] * a[1] + S.v[2] * a[2]) * h; S.cyc.work += Math.abs(Trow) * Math.abs(um) * 0.5 * h; S.cyc.useful += Math.max(0, S.thrust * (S.v[0] * a[0] + S.v[1] * a[1] + S.v[2] * a[2])) * h; if (qmd <= 0 && S.act[0] < 0.2) S.cyc.coast += (S.v[0] * a[0] + S.v[1] * a[1] + S.v[2] * a[2]) * h;
      /* turning: the side that pushes harder swings the crown away from itself (Gemmell et al. 2015) */
      const nrm = 1 / NSEC, tx = -(sx * S.e1[0] + sy * S.e2[0]) * nrm, ty = -(sx * S.e1[1] + sy * S.e2[1]) * nrm, tz = -(sx * S.e1[2] + sy * S.e2[2]) * nrm;
      a[0] += (P.Kturn * tx) * h; a[1] += (P.Kturn * ty + (alive ? 0 : 0)) * h; a[2] += P.Kturn * tz * h;
      let n = Math.hypot(a[0], a[1], a[2]); a[0] /= n; a[1] /= n; a[2] /= n;
      const e1 = S.e1, e2 = S.e2; let dd = e1[0] * a[0] + e1[1] * a[1] + e1[2] * a[2]; e1[0] -= dd * a[0]; e1[1] -= dd * a[1]; e1[2] -= dd * a[2]; n = Math.hypot(e1[0], e1[1], e1[2]); e1[0] /= n; e1[1] /= n; e1[2] /= n;
      e2[0] = a[1] * e1[2] - a[2] * e1[1]; e2[1] = a[2] * e1[0] - a[0] * e1[2]; e2[2] = a[0] * e1[1] - a[1] * e1[0];
      /* rings drift under their own induction and fade */
      for (let i = S.rings.length - 1; i >= 0; i--) { const g = S.rings[i]; g.age += h;
        if (g.stop) { g.G = g.G0 * Math.exp(-Math.max(0, g.age - 0.0) / 0.9) * (g === S.stopRing ? 1 : 1); if (g !== S.stopRing) g.G0 *= Math.exp(-h / 0.35); if (g.G < 2e-6 && g !== S.stopRing) S.rings.splice(i, 1); continue; }
        g.c = Math.sqrt(g.c * g.c + 4 * 4e-5 * h); g.G = g.G0 * Math.exp(-g.age / 3.2); g.R += 0.004 * h;
        const U = g.G / (4 * PI * g.R) * (Math.log(8 * g.R / g.c) - 0.25); g.x += g.nx * U * h; g.y += g.ny * U * h; g.z += g.nz * U * h;
        if (g.age > 9 || g.G < 4e-6) S.rings.splice(i, 1); }
      stepChains(h);
      S.tm += h;
    }
    /* added mass of an oblate spheroid moving along its axis (Lamb 1932) */
    function lamb(hgt, r) { const ca = clamp(0.5 * hgt / r, 0.08, 0.98), e = Math.sqrt(1 - ca * ca), g = 2 / (e * e) * (1 - Math.sqrt(1 - e * e) * Math.asin(e) / e); return g / (2 - g); }
    function closeCycle() {
      const c = S.cyc, T = S.tm - c.t0; if (T > 0.2 && T < 8) { c.speed = c.dist / T; const m = wetOf(S.D) / 1000; c.cot = c.dist > 1e-5 ? (c.work + c.useful) / (m * c.dist) : 0; c.froude = c.work + c.useful > 1e-12 ? c.useful / (c.useful + c.work) : 0; c.coastShare = c.dist > 1e-6 ? c.coast / c.dist : 0; c.n++; c.T = T; c.stride = c.dist; }
      c.dist = 0; c.work = 0; c.useful = 0; c.coast = 0; c.t0 = S.tm;
    }

    let acc = 0;
    function step(dtm, W) {
      W = W || 1; S.ev.length = 0; acc += Math.min(dtm, 0.1); const h = 1 / 120; let n = 0;
      while (acc >= h && n < 14) { mech(h, W); acc -= h; n++; }
      const dm = n * h; if (!n) return;
      const dte = dm * W; S.te += dte; const Rv0 = S.Rv, Cs0 = S.Cs, G0 = S.G; physiology(dte); if (lite) { S.Rv = Rv0; S.Cs = Cs0; S.G = G0; } else { stepPrey(dm, W); stepTracers(dm, W); }
    }
    /* a touch: local glow for a light one, the whole bell for a firm one, and an escape */
    function touch(th, s, strength) {
      strength = strength === undefined ? 1 : strength; if (!S.alive) return 0;
      const out = strength * S.lumGate * S.lum; S.lum = Math.max(0, S.lum - 0.22 * strength); S.arousal = Math.min(1.2, S.arousal + 0.9 * strength); S.mucus = Math.min(1, S.mucus + 0.5 * out);
      S.stims.push({ th, s, t0: S.tm, amp: out, wide: strength > 0.6 ? 1 : 0 }); if (S.stims.length > 4) S.stims.shift();
      S.dnn.push({ t0: S.tm, chain: -1, th, s }); if (S.dnn.length > 6) S.dnn.shift();
      S.ev.push({ type: 'touch', amp: out }); return out;
    }
    function feed() { feedPatch.t = 1; }
    physiology(0); for (let i = 0; i < HN; i++) { for (let j = 0; j < NSEC; j++) S.hist[j * HN + i] = 0; }
    initChains(); seedParticles();
    return { off, S, set, step, touch, feed, qAt, actAt, X, prey, tr, ringVel, chN, gutMax, wetOf, carbonOf, bodyPt, env: z => ({ T: tempAt(z, set), sal: salAt(z, set), o2: o2At(z), lux: lightAt(z, S.lux0, set.turb), prey: preyAt(z, env.el, set) }) };
  }
  return { P, make, bellColumn, mkCol, phiOf, thick, tab, dtab, TAB, sunElevation, sunAzimuth, surfaceLux, lightAt, dayness, ellipKE, rng32, clamp, lerp, sstep,
    NSEC, NRHO, NPF, SMAX, NTENT, NARM, TN, AN, NCH, CN, ORIGIN, R_REST, TAU };
})();
if (typeof module !== 'undefined') module.exports = JM;
