/* The clay on the wheel: a small, stated model. One unit is 10 cm.
   The pot is a stack of rings: outer radius ro, inner radius ri (0 where solid), off-centre e, at heights j*DY.
   Volume is conserved: whatever a touch frees or takes, the rim rises or falls to pay for it.
   A touch is a meeting of two precisions. The hand's is its pressure; the clay's is its firmness (thick and dry is firm,
   thin and wet is soft). Each turn the clay moves a fraction K = hand / (hand + clay) of the way to the hand:
   the Kalman gain, and exactly a precision-weighted average: new = (clay*old + hand*target) / (clay + hand).
   In CRR's terms each turn of contact is one occasion: the wall is re-seeded as m' = q*m + (1-q)*Phi with q = 1-K.
   The balance shown on screen is Omega = hand / clay = K / (1-K): 1 is matched weight, above is heavy, below is light.
   C counts every change the clay has been through; C* is the net change; S = C - C* >= 0 is the surplus,
   the overworking, and it tires the clay. A teaching model: plausible to a potter, not a simulation of real clay. */
(function (root) {
  const DY = .02, M = 220, clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  /* What each lump 'wants'. Real clay wants nothing: this is put into the model so that the meeting has two sides.
     A touch that goes the clay's way meets less resistance. A touch against it meets more, and leaves a strain that
     stays in the wall and shows later, on the wheel or in the kiln. */
  const WANTS = {
    bowl: { name: 'a wide bowl', H: 1.6, r: u => .8 + .52 * Math.pow(clamp(u, 0, 1), 1.15) },
    jar: { name: 'a round jar', H: 2.3, r: u => .74 + .38 * Math.sin(Math.PI * Math.pow(clamp(u, 0, 1), .85)) },
    bottle: { name: 'a tall bottle', H: 3.1, r: u => { u = clamp(u, 0, 1); return .7 + .32 * Math.sin(Math.PI * Math.pow(u, .7)) * (1 - .5 * u) - .08 * u; } }
  };
  function create(seed, wantKey) {
    let s0 = (seed || 1) >>> 0; const rnd = () => { s0 = (s0 + 0x6D2B79F5) >>> 0; let t = s0; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const P = { DY, M, ro: new Float32Array(M), ri: new Float32Array(M), e: new Float32Array(M), ph: new Float32Array(M), ring: new Float32Array(M), stress: new Float32Array(M), ro0: new Float32Array(M), pro: new Float32Array(M), pri: new Float32Array(M), cro: new Float32Array(M), cri: new Float32Array(M),
      strain: new Float32Array(M), want: WANTS[wantKey] || WANTS[['bowl', 'jar', 'bottle'][(seed || 1) % 3]], wantKey: wantKey || ['bowl', 'jar', 'bottle'][(seed || 1) % 3], withNow: 0, H: 1.2, V0: 0, wet: .64, C: 0, rev: 0, floor: .16, collapsed: false, collapseAt: -1, why: '', hole: false, cut: false, over: 0, K: 0, gap: 0, firm: 0, press: 0, F: 0, jolt: 0, t: 0 };
    for (let j = 0; j < M; j++) { const y = j * DY, u = Math.min(1, y / 1.3); P.ro[j] = .98 * Math.pow(1 - u * u, .42) * (1 + .05 * Math.sin(y * 9)); P.e[j] = .1 + .05 * rnd(); P.ph[j] = y * 1.4; P.ro0[j] = y < 1.2 ? P.ro[j] : 0; P.pro[j] = P.ro0[j]; }
    P.n = () => Math.min(M - 1, Math.ceil(P.H / DY));
    const area = j => P.ro[j] * P.ro[j] - P.ri[j] * P.ri[j];
    P.volume = () => { let v = 0; const n = Math.floor(P.H / DY); for (let j = 0; j < n; j++) v += area(j); v += area(Math.min(n, M - 1)) * (P.H / DY - n); return v * Math.PI * DY; };
    P.V0 = P.volume();
    function conserve() { // find the height at which the clay we have is used up
      const n0 = P.n(); for (let j = n0; j < M; j++) { P.ro[j] = Math.max(P.ro[n0 - 1], .3); P.ri[j] = P.ri[n0 - 1]; P.e[j] = P.e[n0 - 1]; P.ph[j] = P.ph[n0 - 1]; P.ring[j] = P.ring[n0 - 1]; }
      let v = P.V0 / (Math.PI * DY), j = 0; while (j < M - 1 && v > area(j) && area(j) > 1e-5) { v -= area(j); j++; }
      const target = (j + clamp(v / Math.max(area(j), 1e-5), 0, 1)) * DY; P.H += clamp(target - P.H, -.04, .04); }
    P.firmAt = j => { const t = P.ri[j] > 0 ? P.ro[j] - P.ri[j] : Math.min(P.ro[j], 1); return Math.max(.02, (t / .25) * (1.45 - P.wet) * (1 - .55 * P.over)); };
    /* C: every change each ring has been through. C*: its net change. S = C - C* >= 0 ring by ring (the triangle inequality). */
    function tally() { let C = 0, net = 0; for (let j = 0; j < M; j++) { const live = j * DY < P.H, a = live ? P.ro[j] : 0, b = live ? P.ri[j] : 0; P.cro[j] += Math.abs(a - P.pro[j]); P.cri[j] += Math.abs(b - P.pri[j]); P.pro[j] = a; P.pri[j] = b; C += P.cro[j] + P.cri[j]; net += Math.abs(a - P.ro0[j]) + b; } P.C = C * DY; P.Cstar = net * DY; P.S = Math.max(0, P.C - P.Cstar); }
    P.surplus = () => P.S || 0;
    P.omega = () => P.K / Math.max(1e-6, 1 - P.K);
    P.bump = a => { const n = P.n(); for (let j = Math.floor(n * .35); j < n; j++) P.e[j] += a * (j / n); };
    P.wobble = () => { const n = P.n(); let s = 0; for (let j = 0; j < n; j++) s += P.e[j]; return s / n; };
    P.depth = () => { const n = P.n(); let d = 0; for (let j = n - 1; j >= 0 && P.ri[j] > 0; j--) d += DY; return d; };
    P.wantR = j => P.want.r(j * DY / P.want.H);
    P.strained = () => { const n = P.n(); let s = 0; for (let j = 0; j < n; j++) s = Math.max(s, P.strain[j]); return s; };
    P.fit = () => { const n = P.n(); let d = 0, c = 0; for (let j = 4; j < n; j++) if (P.ri[j] > 0) { d += Math.abs(P.ro[j] - P.wantR(j)); c++; } return c ? clamp(1 - (d / c) / .45 - Math.abs(P.H - P.want.H) / 2.2, 0, 1) : 0; };
    P.thin = () => { const n = P.n(); let t = 9; for (let j = 0; j < n; j++) if (P.ri[j] > 0) t = Math.min(t, P.ro[j] - P.ri[j]); return t; };
    P.water = () => { P.wet = clamp(P.wet + .14, 0, 1); };
    P.release = p => { if (p > .45) { const n = P.n(); for (let j = 0; j < n; j++) P.e[j] += p * .07; P.jolt = 1; } };
    function fail(j, why) { if (!P.collapsed) { P.collapsed = true; P.collapseAt = j; P.why = why; } }
    /* hand: { on, type: 'out' | 'in' | 'top', y, R, vy, vR }.  w is the wheel in turns a second. */
    P.step = (dt, w, hand) => {
      P.t += dt; const dth = w * dt; P.rev += dth; P.jolt = Math.max(0, P.jolt - dt * 1.5); let n = P.n();
      P.K = 0; P.gap = 0; P.press = 0; P.firm = 0; let F = 0;
      if (P.collapsed) { P.fall = (P.fall || 0) + dt; if (P.fall < 1.3) { const jc = Math.max(4, P.collapseAt); for (let j = jc; j < n; j++) { const k = (j - jc) / Math.max(1, n - jc); P.ro[j] = Math.min(1.9, P.ro[j] * (1 + 1.1 * dt * (.4 + k))); P.ri[j] = Math.min(P.ro[j] - .03, P.ri[j] * (1 + 1.3 * dt * (.4 + k))); P.e[j] = Math.min(.5, P.e[j] + dt * .35); } P.H = Math.max(jc * DY + .14, P.H - dt * 1.4 * (P.H - jc * DY)); } return; }
      if (P.cut) return;
      if (hand && hand.on && w > .05) {
        const rate = 1 - Math.exp(-dth * 1.7), share = K => 1 - Math.pow(1 - Math.min(K, .97), dth), mv = Math.abs(hand.vy || 0) + Math.abs(hand.vR || 0), still = Math.exp(-mv * 3), jh = clamp(Math.round(hand.y / DY), 0, n - 1);
        if (hand.type === 'hold') { // two hands round the form: weight spent only on steadying, none on reshaping
          const wgt = clamp(hand.weight, 0, 1), firm = P.firmAt(jh); P.press = wgt; P.firm = firm; P.K = 2.5 * wgt / (2.5 * wgt + firm); P.touch = wgt; P.withNow *= .9;
          for (let j = 0; j < n; j++) { const dq = (j * DY - hand.y) / .7; P.e[j] -= Math.max(0, P.e[j] - .004) * wgt * still * rate * 2.4 * Math.exp(-dq * dq / 2); }
        } else if (hand.type === 'top') { // opening: a thumb goes down through the middle and makes an inside
          const p = clamp((P.H - hand.y) / .25, 0, 1), Rw = clamp(hand.R, .2, .7); P.press = p; P.firm = P.firmAt(n - 1); P.K = 2.5 * p / (2.5 * p + .6);
          for (let j = Math.max(0, Math.floor(hand.y / DY)); j < n; j++) { const want = Math.min(Rw, P.ro[j] - .09); if (want > P.ri[j]) { const d = (want - P.ri[j]) * share(P.K); P.ri[j] += d; P.ro[j] += d * .35; } P.e[j] -= P.e[j] * p * still * rate * .4; }
          if (hand.y < .07) P.hole = true; P.floor = Math.min(P.floor > 0 && P.depth() > 0 ? P.floor : 9, Math.max(.03, hand.y));
          if (P.depth() > 0) P.floor = Math.max(.03, Math.min(P.floor, hand.y));
        } else {
          for (let j = Math.max(0, jh - 46); j < Math.min(n, jh + 47); j++) {
            const hollow = P.ri[j] > 0 && j * DY >= P.floor, dyh = (j * DY - hand.y) / (hollow ? .2 : .42), wj = Math.exp(-dyh * dyh / 2);   // on a solid lump the whole palm is on the clay
            if (hand.type === 'in' && !hollow) continue;
            const pen = hand.type === 'out' ? P.ro[j] - hand.R : hand.R - P.ri[j]; if (pen <= 0) continue;
            const p = clamp(pen / .3, 0, 1) * wj; let firm = P.firmAt(j), along = 0;
            if (hollow) { const pull = hand.type === 'out' && (hand.vy || 0) > .12, gapW = P.wantR(j) - P.ro[j]; along = pull ? (P.H < P.want.H - .04 ? 1 : -1) : Math.abs(gapW) < .05 ? 0 : (hand.type === 'out' ? -1 : 1) * Math.sign(gapW); firm *= along > 0 ? .6 : along < 0 ? 1.9 : 1; }
            const K = 2.5 * p / (2.5 * p + firm), d = pen * share(K); if (along < 0) P.strain[j] = Math.min(1.5, P.strain[j] - along * d * 5);
            if (wj > .97) { P.K = K; P.gap = pen; P.press = p; P.firm = firm; P.withNow += (along - P.withNow) * Math.min(1, rate * 3); } F += .5 * 2.5 * p * pen * pen;
            if (hand.type === 'out') { if (hollow && (hand.vy || 0) > .12) { P.ro[j] -= Math.min(d, Math.max(0, P.ro[j] - P.ri[j] - .01)); } else if (hollow) { const dd = Math.min(d, Math.max(0, P.ri[j] - .08)); P.ro[j] -= dd; P.ri[j] -= dd * .92; } else P.ro[j] -= Math.min(d, Math.max(0, P.ro[j] - .16)); }
            else { const A = area(j); P.ri[j] += d; P.ro[j] = Math.sqrt(P.ri[j] * P.ri[j] + A); }
            P.ring[j] += (p - P.ring[j]) * rate * .6;
            P.e[j] += mv * p * dt * .22;
          }
          if (P.depth() < .03) for (let k = 0; k < 2; k++) for (let j = 1; j < n - 1; j++) P.ro[j] += ((P.ro[j - 1] + P.ro[j + 1]) / 2 - P.ro[j]) * Math.min(.5, rate * 1.2);   // wet clay under a palm smooths itself
          // a still hand is a fixed point: once a turn the high side meets it, and gives way a little. A moving hand teaches nothing.
          const jc = clamp(Math.round(hand.y / DY), 0, n - 1), touch = clamp(((hand.type === 'out' ? P.ro[jc] - hand.R : hand.R - P.ri[jc]) + .04) / .1, 0, 1); P.touch = touch; for (let j = 0; j < n; j++) { const dq = (j * DY - hand.y) / .55; P.e[j] -= Math.max(0, P.e[j] - .004) * touch * still * rate * 2.4 * Math.exp(-dq * dq / 2); }
        }
        P.wet = clamp(P.wet - .005 * dth * P.press, 0, 1);
      }
      // what the clay does on its own: the wheel throws anything off-centre further out, opens thin walls, and gravity waits
      const w2 = w * w; let above = 0;
      for (let j = n - 1; j >= 0; j--) {
        const firm = P.firmAt(j), hollow = P.ri[j] > 0 && j * DY >= P.floor; above += area(j) * DY;
        P.e[j] += P.e[j] * w2 * .012 * dt / (.4 + firm); if (j > 0) P.e[j] += Math.max(0, P.e[j - 1] - P.e[j]) * dt * 3; if (j > 0 && j < n - 1) P.e[j] += ((P.e[j - 1] + P.e[j + 1]) / 2 - P.e[j]) * dt * 2;
        P.e[j] = clamp(P.e[j], 0, .6);
        if (hollow) { const up = j * DY / Math.max(P.H, .1), fl = w2 * P.ro[j] * .0035 * up * up / firm * dt, A = area(j); P.ri[j] += fl; P.ro[j] = Math.sqrt(P.ri[j] * P.ri[j] + A);
          const t = P.ro[j] - P.ri[j], st = P.strain[j] * .3 + above * .9 / (t * (P.ro[j] + P.ri[j]) * (1.55 - P.wet * 1.25) * (1 - .6 * P.over)) * .11 + P.e[j] * w2 * .09 + Math.max(0, P.ro[j] - 1.45) * w2 * .08;
          P.stress[j] += (st - P.stress[j]) * Math.min(1, dt * 4); if (t < .035) fail(j, P.press > .3 ? 'hard' : 'thin'); else if (P.stress[j] > 1) fail(j, P.strain[j] > .75 ? 'forced' : P.e[j] * w2 * .09 > .5 ? 'wobble' : P.press > .5 ? 'hard' : P.wet > .82 ? 'wet' : w > 3.4 ? 'fast' : P.over > .75 ? 'tired' : 'thin');
        } else { P.stress[j] = Math.min(.95, P.e[j] * w2 * .05); if (P.e[j] * w2 > 5.5 && P.ro[j] > .3) fail(Math.max(4, j - 10), 'wobble'); }
        F += .5 * 6 * P.e[j] * P.e[j] * DY * 20;
      }
      P.wet = clamp(P.wet - .004 * dt, 0, 1); conserve(); tally(); P.over = clamp(P.S / 3.4, 0, 1); P.F += (F - P.F) * Math.min(1, dt * 6);
    };
    P.cutFree = () => { P.cut = true; };
    return P;
  }
  const api = { create, DY, M, WANTS };
  if (typeof module === 'object' && module.exports) module.exports = api; else root.PotModel = api;
})(typeof window !== 'undefined' ? window : globalThis);
